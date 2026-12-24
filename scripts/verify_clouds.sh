#!/usr/bin/env bash
set -euo pipefail

# Sequential cloud & atmosphere verification harness for VulkanMod Hybrid Path Tracer.
# Usage:
#   scripts/verify_clouds.sh [--quick] [--skip-build] [--skip-vvl] [--world <name>] [--out-dir <dir>]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="full"
SKIP_BUILD=0
SKIP_VVL=0
BENCH_WORLD="HybridBench"
OUT_DIR="$REPO_ROOT/run/cloud_verify"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)
      MODE="quick"
      shift
      ;;
    --full)
      MODE="full"
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --skip-vvl)
      SKIP_VVL=1
      shift
      ;;
    --world)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --world requires a save name argument" >&2
        exit 2
      fi
      BENCH_WORLD="$2"
      shift 2
      ;;
    --out-dir)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --out-dir requires a path argument" >&2
        exit 2
      fi
      OUT_DIR="$2"
      shift 2
      ;;
    -h|--help)
      cat <<EOF
Usage: $(basename "$0") [--quick|--full] [--skip-build] [--skip-vvl] [--world <name>] [--out-dir <dir>]

Options:
  --quick       Capture 10 core cloud/sky/perf/cave scenes
  --full        Capture all 18 verification scenes (default)
  --skip-build  Skip ./gradlew build step
  --skip-vvl    Skip Vulkan Validation Layers check
  --world       Singleplayer save name for -Dvulkanmod.hybrid.autoLoadWorld (default: HybridBench)
  --out-dir     Output directory (default: ./run/cloud_verify)
EOF
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$OUT_DIR/screenshots" "$OUT_DIR/logs"

# Auto-detect JDK 21-25 fallback only when JAVA_HOME is unset and default java >= 26
# (Gradle 9.2.1 Groovy compiler fails on Java 27 class file major version 71).
if [[ -z "${JAVA_HOME:-}" ]] && command -v java >/dev/null 2>&1; then
  java_ver_raw="$(java -version 2>&1 | head -n1 | sed -n 's/.*"\([0-9][0-9]*\).*/\1/p')"
  if [[ -n "$java_ver_raw" && "$java_ver_raw" -ge 26 ]]; then
    for cand in /usr/lib/jvm/java-21* /usr/lib/jvm/jdk-21* /usr/lib/jvm/temurin-21* /usr/lib/jvm/zulu-21* /usr/lib/jvm/java-25*; do
      if [[ -d "$cand" && -x "$cand/bin/java" ]]; then
        export JAVA_HOME="$cand"
        export PATH="$JAVA_HOME/bin:$PATH"
        echo "NOTE: Detected default Java $java_ver_raw; using JAVA_HOME=$JAVA_HOME"
        break
      fi
    done
  fi
fi

QUICK_SCENES=(
  cloud_ref_clear
  cloud_ref_rain
  cloud_ref_thunder
  sky_clear_sun
  sky_sunset_after_rain
  night_full_moon
  night_crescent_clouds
  cloud_cb_anvil
  forest
  cave_leak
)

FULL_EXTRA_SCENES=(
  sky_clear
  cloud_partly
  cloud_overcast
  weather_thunderstorm
  cloud_fast_wind
  cloud_flythrough
  nether
  end
)

if [[ "$MODE" == "quick" ]]; then
  SCENES=("${QUICK_SCENES[@]}")
else
  SCENES=("${QUICK_SCENES[@]}" "${FULL_EXTRA_SCENES[@]}")
fi

echo "=== VulkanMod Cloud Verification ($MODE: ${#SCENES[@]} scenes) ==="
echo "Output directory: $OUT_DIR"

# Step 1: GLSL validation with glslangValidator (optional if not installed)
BUILD_LOG="$OUT_DIR/logs/build.log"
: >"$BUILD_LOG"
echo
echo "--- Step 1: GLSL Validation ---"
if command -v glslangValidator >/dev/null 2>&1; then
  shader_count=0
  for f in src/main/resources/assets/vulkanmod/shaders/hybrid/*.{comp,vsh,fsh}; do
    [[ -f "$f" ]] || continue
    case "$f" in
      *.comp) stage=comp ;;
      *.vsh)  stage=vert ;;
      *.fsh)  stage=frag ;;
      *)      continue ;;
    esac
    glslangValidator -V --target-env vulkan1.2 -S "$stage" \
      -Isrc/main/resources/assets/vulkanmod/shaders/include \
      -o /dev/null "$f" 2>&1 | tee -a "$BUILD_LOG"
    shader_count=$((shader_count + 1))
  done
  echo "OK: Validated $shader_count hybrid shaders with glslangValidator." | tee -a "$BUILD_LOG"
else
  echo "NOTE: glslangValidator not installed; skipping standalone GLSL check (SpirvCompiler JUnit test covers compilation in Step 2)." | tee -a "$BUILD_LOG"
fi

# Step 2: Gradle build & JUnit 5 tests
echo
echo "--- Step 2: Build & JUnit 5 Tests ---"
if [[ "$SKIP_BUILD" -eq 1 ]]; then
  echo "SKIPPED (--skip-build)" | tee -a "$BUILD_LOG"
else
  ./gradlew --console=plain build 2>&1 | tee -a "$BUILD_LOG"
fi

# Step 3: Vulkan Validation Layers check
echo
echo "--- Step 3: Vulkan Validation Layers (showcase) ---"
if [[ "$SKIP_VVL" -eq 1 ]]; then
  echo "SKIPPED (--skip-vvl)"
else
  vvl_png="$(realpath -m "$OUT_DIR/screenshots/vvl_showcase.png")"
  vvl_log="$OUT_DIR/logs/vvl_showcase.log"
  echo "Running VVL showcase -> $vvl_log"
  ./gradlew --console=plain runClient \
    -Dvulkanmod.hybrid.autoLoadWorld="$BENCH_WORLD" \
    -Dvulkanmod.validation=true \
    -Dvulkanmod.hybrid=true \
    -Dvulkanmod.hybrid.scale=0.5 \
    -Dvulkanmod.hybrid.upscaler=fsr3 \
    -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
    -Dvulkanmod.hybrid.benchScene=showcase \
    -Dvulkanmod.hybrid.benchLogFrames=true \
    -Dvulkanmod.hybrid.profileAtmoDetail=true \
    -Dvulkanmod.hybrid.autoScreenshot="$vvl_png" \
    -Dvulkanmod.hybrid.autoScreenshotFrames=180 \
    -Dvulkanmod.hybrid.autoQuit=true \
    >"$vvl_log" 2>&1
  echo "Finished VVL showcase."
fi

# Step 4: Sequential scene captures (never run two runClient instances concurrently!)
echo
echo "--- Step 4: Capturing ${#SCENES[@]} Scenes ---"
idx=0
total=${#SCENES[@]}
for scene in "${SCENES[@]}"; do
  idx=$((idx + 1))
  png_path="$(realpath -m "$OUT_DIR/screenshots/${scene}.png")"
  log_path="$OUT_DIR/logs/${scene}.log"
  echo "[$idx/$total] Capturing '$scene' -> $png_path"
  ./gradlew --console=plain runClient \
    -Dvulkanmod.hybrid.autoLoadWorld="$BENCH_WORLD" \
    -Dvulkanmod.validation=false \
    -Dvulkanmod.hybrid=true \
    -Dvulkanmod.hybrid.scale=0.5 \
    -Dvulkanmod.hybrid.upscaler=fsr3 \
    -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
    -Dvulkanmod.hybrid.benchScene="$scene" \
    -Dvulkanmod.hybrid.benchLogFrames=true \
    -Dvulkanmod.hybrid.profileAtmoDetail=true \
    -Dvulkanmod.hybrid.autoScreenshot="$png_path" \
    -Dvulkanmod.hybrid.autoScreenshotFrames=200 \
    -Dvulkanmod.hybrid.autoQuit=true \
    >"$log_path" 2>&1
done

# Step 5: Analyze screenshots & logs
echo
echo "--- Step 5: Analyzing Results ---"
python3 "$REPO_ROOT/scripts/analyze_cloud_verify.py" "$OUT_DIR"

echo
echo "=== Verification complete: $OUT_DIR/report.md ==="
