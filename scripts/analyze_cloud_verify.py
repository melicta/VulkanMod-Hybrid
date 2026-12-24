#!/usr/bin/env python3
"""Pure-stdlib PNG & log analyzer for VulkanMod cloud verification runs.

Usage:
    python3 scripts/analyze_cloud_verify.py <verify_dir>
    python3 scripts/analyze_cloud_verify.py --inspect-dir <png_dir>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import struct
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TARGET_PASSES = ("ATMO_LUTS", "CLOUD_MARCH", "CLOUD_RESOLVE", "DIRECT_LIGHT", "CLOUDS_FOG")
VVL_RE = re.compile(
    r"(Validation Error|VUID-[A-Za-z0-9_\-]+|doesn't match the VkImageView|does not match the VkImageView)"
)
SHUTDOWN_VVL_RE = re.compile(r"VUID-vkDestroyDevice-device-05137")
BENCH_LINE_RE = re.compile(r"\[Bench:([^\]]+)\]\s*(.*)")
FPS_AVG_RE = re.compile(r"\bFPS_avg=([0-9]+(?:\.[0-9]+)?)")
FPS_FALLBACK_RE = re.compile(r"\bFPS=([0-9]+(?:\.[0-9]+)?)")
PASS_TIME_RE = re.compile(r"\b([A-Z0-9_]+)=([0-9]+(?:\.[0-9]+)?)ms\b")


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_8bit(path: Path) -> Tuple[int, int, int, List[bytearray]]:
    """Decode an 8-bit RGB or RGBA non-interlaced PNG with filter types 0..4."""
    data = path.read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path}: invalid PNG signature")

    offset = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    interlace = 0
    idat_chunks: List[bytes] = []

    while offset < len(data):
        if offset + 8 > len(data):
            break
        length, chunk_type = struct.unpack(">I4s", data[offset : offset + 8])
        offset += 8
        chunk_data = data[offset : offset + length]
        offset += length + 4  # skip CRC

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, compression, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if compression != 0 or flt != 0:
                raise ValueError(f"{path}: unsupported compression/filter method")
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if bit_depth != 8:
        raise ValueError(f"{path}: only 8-bit PNG supported (got {bit_depth}-bit)")
    if color_type == 2:
        bpp = 3  # RGB
    elif color_type == 6:
        bpp = 4  # RGBA
    else:
        raise ValueError(f"{path}: only RGB/RGBA PNG supported (color_type={color_type})")
    if interlace != 0:
        raise ValueError(f"{path}: interlaced PNG not supported")
    if width <= 0 or height <= 0:
        raise ValueError(f"{path}: invalid dimensions {width}x{height}")

    raw = zlib.decompress(b"".join(idat_chunks))
    stride = width * bpp
    expected_len = height * (stride + 1)
    if len(raw) < expected_len:
        raise ValueError(f"{path}: truncated IDAT payload ({len(raw)} < {expected_len})")

    rows: List[bytearray] = []
    prev_row = bytearray(stride)
    pos = 0

    for _ in range(height):
        flt_type = raw[pos]
        pos += 1
        cur = bytearray(raw[pos : pos + stride])
        pos += stride

        if flt_type == 0:
            pass
        elif flt_type == 1:
            # Sub
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif flt_type == 2:
            # Up
            for i in range(stride):
                cur[i] = (cur[i] + prev_row[i]) & 0xFF
        elif flt_type == 3:
            # Average
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                cur[i] = (cur[i] + ((left + up) >> 1)) & 0xFF
        elif flt_type == 4:
            # Paeth
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"{path}: unsupported PNG filter type {flt_type}")

        rows.append(cur)
        prev_row = cur

    return width, height, bpp, rows


def _luma(r: float, g: float, b: float) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def analyze_png(path: Path) -> Dict[str, object]:
    width, height, bpp, rows = decode_png_8bit(path)
    inv255 = 1.0 / 255.0

    # Sample stride keeps 3440x1440 analysis fast while preserving accurate statistics.
    x_step = 4 if width >= 2000 else (2 if width >= 1000 else 1)
    y_step_sky = 4 if height >= 1000 else (2 if height >= 500 else 1)
    y_step_full = 4 if height >= 1000 else (2 if height >= 500 else 1)

    sky_end = max(1, int(height * 0.45))
    hz_start = max(0, min(height - 1, int(height * 0.40)))
    hz_end = max(hz_start + 1, min(height, int(height * 0.55)))

    sky_lums: List[float] = []
    sum_r = 0.0
    sum_b = 0.0
    clipped = 0
    total_sky = 0

    for y in range(0, sky_end, y_step_sky):
        row = rows[y]
        for x in range(0, width, x_step):
            off = x * bpp
            r = row[off] * inv255
            g = row[off + 1] * inv255
            b = row[off + 2] * inv255
            lum = _luma(r, g, b)
            sky_lums.append(lum)
            sum_r += r
            sum_b += b
            if max(r, g, b) > 0.96:
                clipped += 1
            total_sky += 1

    sky_lums.sort()
    mean_lum = sum(sky_lums) / total_sky if total_sky else 0.0
    median_lum = _percentile(sky_lums, 0.5)
    p95_lum = _percentile(sky_lums, 0.95)
    clipped_pct = (100.0 * clipped / total_sky) if total_sky else 0.0
    contrast_std = statistics.pstdev(sky_lums) if len(sky_lums) > 1 else 0.0
    mean_r = sum_r / total_sky if total_sky else 0.0
    mean_b = sum_b / total_sky if total_sky else 0.0
    rb_ratio = (mean_r / mean_b) if mean_b > 1e-6 else (999.0 if mean_r > 1e-6 else 1.0)

    # Horizon jump: max row-to-row mean-luminance delta across 40%..55% height.
    prev_row_lum: Optional[float] = None
    horizon_jump = 0.0
    for y in range(hz_start, hz_end):
        row = rows[y]
        rsum = 0.0
        cnt = 0
        for x in range(0, width, x_step):
            off = x * bpp
            rsum += _luma(row[off] * inv255, row[off + 1] * inv255, row[off + 2] * inv255)
            cnt += 1
        cur_row_lum = rsum / cnt if cnt else 0.0
        if prev_row_lum is not None:
            delta = abs(cur_row_lum - prev_row_lum)
            if delta > horizon_jump:
                horizon_jump = delta
        prev_row_lum = cur_row_lum

    # Full-frame mean luminance (used for cave_leak invariant).
    full_sum = 0.0
    full_cnt = 0
    for y in range(0, height, y_step_full):
        row = rows[y]
        for x in range(0, width, x_step):
            off = x * bpp
            full_sum += _luma(row[off] * inv255, row[off + 1] * inv255, row[off + 2] * inv255)
            full_cnt += 1
    full_mean_lum = full_sum / full_cnt if full_cnt else 0.0

    return {
        "file": path.name,
        "width": width,
        "height": height,
        "bpp": bpp,
        "mean_lum": round(mean_lum, 5),
        "median_lum": round(median_lum, 5),
        "p95_lum": round(p95_lum, 5),
        "clipped_pct": round(clipped_pct, 3),
        "contrast_std": round(contrast_std, 5),
        "rb_ratio": round(rb_ratio, 4),
        "horizon_jump": round(horizon_jump, 5),
        "full_mean_lum": round(full_mean_lum, 5),
    }


def parse_log(path: Path) -> Dict[str, object]:
    text = path.read_text(encoding="utf-8", errors="replace")
    vvl_errors = 0
    shutdown_vvl_leaks = 0
    for line in text.splitlines():
        if SHUTDOWN_VVL_RE.search(line):
            shutdown_vvl_leaks += 1
        elif VVL_RE.search(line):
            vvl_errors += 1

    fps: Optional[float] = None
    passes: Dict[str, float] = {}

    bench_lines = BENCH_LINE_RE.findall(text)
    if bench_lines:
        _, payload = bench_lines[-1]
        m_fps = FPS_AVG_RE.search(payload)
        if m_fps:
            fps = float(m_fps.group(1))
        for pname, pval in PASS_TIME_RE.findall(payload):
            if pname in TARGET_PASSES:
                passes[pname] = float(pval)

    if fps is None:
        m_all = FPS_FALLBACK_RE.findall(text)
        if m_all:
            fps = float(m_all[-1])

    if not passes:
        for pname, pval in PASS_TIME_RE.findall(text):
            if pname in TARGET_PASSES:
                passes[pname] = float(pval)

    return {
        "file": path.name,
        "vvl_errors": vvl_errors,
        "shutdown_vvl_leaks": shutdown_vvl_leaks,
        "fps": round(fps, 2) if fps is not None else None,
        "passes_ms": {k: round(v, 3) for k, v in passes.items()},
    }


def try_generate_contact_sheet(png_paths: List[Path], out_path: Path) -> bool:
    try:
        from PIL import Image, ImageDraw  # type: ignore
    except Exception:
        return False

    if not png_paths:
        return False

    thumb_w, thumb_h = 640, 268
    cols = min(3, len(png_paths))
    rows = (len(png_paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 24)), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)

    for idx, p in enumerate(png_paths):
        r = idx // cols
        c = idx % cols
        x0 = c * thumb_w
        y0 = r * (thumb_h + 24)
        try:
            with Image.open(p) as im:
                im = im.convert("RGB").resize((thumb_w, thumb_h))
                sheet.paste(im, (x0, y0 + 24))
            draw.text((x0 + 8, y0 + 5), p.stem, fill=(230, 234, 240))
        except Exception:
            draw.text((x0 + 8, y0 + 5), f"{p.stem} (load err)", fill=(255, 110, 110))

    sheet.save(out_path)
    return True


def format_summary_table(images: Dict[str, Dict[str, object]], logs: Dict[str, Dict[str, object]]) -> str:
    header = (
        f"| {'Scene':<22} | {'mean':>6} | {'med':>6} | {'p95':>6} | {'clip%':>6} | "
        f"{'std':>6} | {'R/B':>6} | {'hzJmp':>6} | {'full':>6} | {'FPS':>6} | {'VVL':>4} |"
    )
    sep = (
        f"|{'-' * 24}|{'-' * 8}|{'-' * 8}|{'-' * 8}|{'-' * 8}|"
        f"{'-' * 8}|{'-' * 8}|{'-' * 8}|{'-' * 8}|{'-' * 8}|{'-' * 6}|"
    )
    lines = [header, sep]
    all_keys = sorted(set(images.keys()) | set(logs.keys()))
    for k in all_keys:
        im = images.get(k, {})
        lg = logs.get(k, {})
        fps_str = f"{lg['fps']:.1f}" if lg.get("fps") is not None else "-"
        vvl_str = str(lg["vvl_errors"]) if "vvl_errors" in lg else "-"
        lines.append(
            f"| {k:<22} | "
            f"{im.get('mean_lum', float('nan')):>6.3f} | "
            f"{im.get('median_lum', float('nan')):>6.3f} | "
            f"{im.get('p95_lum', float('nan')):>6.3f} | "
            f"{im.get('clipped_pct', float('nan')):>6.2f} | "
            f"{im.get('contrast_std', float('nan')):>6.3f} | "
            f"{im.get('rb_ratio', float('nan')):>6.3f} | "
            f"{im.get('horizon_jump', float('nan')):>6.3f} | "
            f"{im.get('full_mean_lum', float('nan')):>6.4f} | "
            f"{fps_str:>6} | "
            f"{vvl_str:>4} |"
        )
    return "\n".join(lines)


def evaluate_checks(
    images: Dict[str, Dict[str, object]],
    logs: Dict[str, Dict[str, object]],
) -> List[Dict[str, object]]:
    checks: List[Dict[str, object]] = []

    def add(name: str, passed: Optional[bool], detail: str) -> None:
        checks.append({"name": name, "status": "SKIP" if passed is None else ("PASS" if passed else "FAIL"), "detail": detail})

    # 1. Runtime VVL errors == 0 (shutdown-only VUID-vkDestroyDevice-device-05137 tracked separately)
    if logs:
        total_vvl = sum(int(v.get("vvl_errors", 0)) for v in logs.values())
        total_shutdown_leaks = sum(int(v.get("shutdown_vvl_leaks", 0)) for v in logs.values())
        add(
            "vvl_zero_errors",
            total_vvl == 0,
            f"total_vvl_errors={total_vvl}, shutdown_vvl_leaks={total_shutdown_leaks}",
        )
    else:
        add("vvl_zero_errors", None, "no logs found")

    # 2. Monotonic sky brightness: clear > rain > thunder
    if all(k in images for k in ("cloud_ref_clear", "cloud_ref_rain", "cloud_ref_thunder")):
        c = float(images["cloud_ref_clear"]["mean_lum"])
        r = float(images["cloud_ref_rain"]["mean_lum"])
        t = float(images["cloud_ref_thunder"]["mean_lum"])
        add(
            "brightness_ordering_clear_gt_rain_gt_thunder",
            (c > r > t),
            f"clear={c:.4f}, rain={r:.4f}, thunder={t:.4f}",
        )
    else:
        add("brightness_ordering_clear_gt_rain_gt_thunder", None, "missing one or more cloud_ref_* screenshots")

    # 3. Rain clipped < 1.0%
    if "cloud_ref_rain" in images:
        clip = float(images["cloud_ref_rain"]["clipped_pct"])
        add("rain_clipped_lt_1pct", clip < 1.0, f"clipped_pct={clip:.3f}%")
    else:
        add("rain_clipped_lt_1pct", None, "missing cloud_ref_rain.png")

    # 4. Thunder clipped < 1.0%
    if "cloud_ref_thunder" in images:
        clip = float(images["cloud_ref_thunder"]["clipped_pct"])
        add("thunder_clipped_lt_1pct", clip < 1.0, f"clipped_pct={clip:.3f}%")
    else:
        add("thunder_clipped_lt_1pct", None, "missing cloud_ref_thunder.png")

    # 5. Forest FPS >= 70
    forest_log = logs.get("forest")
    if forest_log and forest_log.get("fps") is not None:
        fps = float(forest_log["fps"])
        add("forest_fps_ge_70", fps >= 70.0, f"fps={fps:.2f}")
    else:
        add("forest_fps_ge_70", None, "missing forest FPS log")

    # 6. Cave leak: 4x4 sunlit roof skylight behind camera, 0% warm glowstone leak through 1-block stone wall
    if "cave_leak" in images:
        rb = float(images["cave_leak"]["rb_ratio"])
        fm = float(images["cave_leak"]["full_mean_lum"])
        add(
            "cave_leak_no_warm_wall_leak",
            (rb < 1.05 and fm < 0.16),
            f"rb_ratio={rb:.4f}, full_mean_lum={fm:.5f}",
        )
    else:
        add("cave_leak_no_warm_wall_leak", None, "missing cave_leak.png")

    return checks


def inspect_dir(png_dir: Path) -> int:
    if not png_dir.is_dir():
        print(f"ERROR: directory not found: {png_dir}", file=sys.stderr)
        return 2

    png_files = sorted(png_dir.glob("*.png"))
    if not png_files:
        print(f"No PNG files found in {png_dir}")
        return 0

    images: Dict[str, Dict[str, object]] = {}
    for p in png_files:
        try:
            images[p.stem] = analyze_png(p)
        except Exception as exc:
            print(f"WARN: failed to analyze {p.name}: {exc}", file=sys.stderr)

    print(f"### Inspect: {png_dir}")
    print(format_summary_table(images, {}))
    return 0


def analyze_verify_dir(verify_dir: Path) -> int:
    if not verify_dir.is_dir():
        print(f"ERROR: verify directory not found: {verify_dir}", file=sys.stderr)
        return 2

    shots_dir = verify_dir / "screenshots"
    logs_dir = verify_dir / "logs"

    images: Dict[str, Dict[str, object]] = {}
    png_paths = sorted(shots_dir.glob("*.png")) if shots_dir.is_dir() else []
    for p in png_paths:
        try:
            images[p.stem] = analyze_png(p)
        except Exception as exc:
            print(f"WARN: failed to analyze {p.name}: {exc}", file=sys.stderr)

    logs: Dict[str, Dict[str, object]] = {}
    log_paths = sorted(logs_dir.glob("*.log")) if logs_dir.is_dir() else []
    for lp in log_paths:
        try:
            logs[lp.stem] = parse_log(lp)
        except Exception as exc:
            print(f"WARN: failed to parse {lp.name}: {exc}", file=sys.stderr)

    checks = evaluate_checks(images, logs)
    contact_sheet_created = try_generate_contact_sheet(png_paths, verify_dir / "contact_sheet.png")

    metrics = {
        "verify_dir": str(verify_dir),
        "images": images,
        "logs": logs,
        "checks": checks,
        "contact_sheet": str(verify_dir / "contact_sheet.png") if contact_sheet_created else None,
    }
    (verify_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # Build markdown report
    md_lines = [
        "# Cloud Verification Report",
        "",
        f"Directory: `{verify_dir}`",
        "",
        "## Automated Checks",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for chk in checks:
        md_lines.append(f"| `{chk['name']}` | **{chk['status']}** | {chk['detail']} |")

    md_lines.extend([
        "",
        "## Per-Scene Metrics",
        "",
        format_summary_table(images, logs),
        "",
        "## GPU Pass Timings (ms)",
        "",
        "| Scene | ATMO_LUTS | CLOUD_MARCH | CLOUD_RESOLVE | DIRECT_LIGHT | CLOUDS_FOG |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for k in sorted(logs.keys()):
        pm = logs[k].get("passes_ms", {})
        if isinstance(pm, dict) and pm:
            vals = [f"{pm[p]:.2f}" if p in pm else "-" for p in TARGET_PASSES]
            md_lines.append(f"| {k} | " + " | ".join(vals) + " |")

    if contact_sheet_created:
        md_lines.extend(["", "Contact sheet generated: `contact_sheet.png`", ""])

    report_text = "\n".join(md_lines) + "\n"
    (verify_dir / "report.md").write_text(report_text, encoding="utf-8")

    print(report_text)
    failed = [c for c in checks if c["status"] == "FAIL"]
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze VulkanMod cloud verification screenshots & logs.")
    parser.add_argument("verify_dir", nargs="?", type=Path, help="Verification output dir with screenshots/ and logs/")
    parser.add_argument("--inspect-dir", type=Path, help="Analyze an arbitrary directory of PNG files")
    args = parser.parse_args()

    if args.inspect_dir is not None:
        return inspect_dir(args.inspect_dir)
    if args.verify_dir is not None:
        return analyze_verify_dir(args.verify_dir)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
