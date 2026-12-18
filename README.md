# VulkanMod Hybrid Path Tracer

> An experimental fork of [VulkanMod](https://github.com/xCollateral/VulkanMod) that renders Minecraft with a hybrid path tracer — no `VK_KHR_ray_tracing_pipeline`, no RT cores required.

The renderer rasterizes the world into a half-resolution G-buffer, then does the expensive lighting work in compute shaders: a toroidal `128³` voxel grid, ReSTIR DI for emissive blocks, one-bounce IRC and half-res diffuse GI traced with DDA, SVGF denoising, NUBIS-style clouds, froxel fog, a dedicated translucent pass, and a single upscale to native resolution with FSR 3.1.4 or DLSS 3. The final image goes through bloom and AgX tonemapping.

![license](https://img.shields.io/badge/license-LGPL--3.0-blue)
![minecraft](https://img.shields.io/badge/minecraft-1.21.11-green)

**Status:** work in progress. The target is 70+ FPS at 3440×1440 on an RTX 2070 Super, and the project is developed against Minecraft 1.21.11 on the `hybrid-path-tracer` branch. Expect rough edges, missing edge cases, and occasional visual artifacts.

## Features

- **Half-res G-buffer** (`0.5` scale by default, e.g. `1720×720` → `3440×1440`) with albedo, normal + material + skylight, motion vectors, emissive and depth.
- **Voxel world** — `128³` toroidal grid with 8 voxel types. Fences, slabs, torches and other partial blocks store a `1/16`-precision AABB packed into 24 bits, so they cost no extra VRAM.
- **Light grid** — `64×32×64` cells, up to 15 emitters per cell, rebuilt only when the world signature changes.
- **Direct lighting** — ReSTIR DI over emissive blocks plus 7×7 tent PCF sun shadows from a `4096²` shadow map. An optional colored shadow map lets stained glass tint shadows.
- **Global illumination** — one-bounce IRC in the voxel grid and half-res diffuse GI with screen-space tracing, both sampled through the same voxel DDA.
- **SVGF denoiser** — temporal accumulation and three à-trous passes at render resolution.
- **Volumetrics** — half-res NUBIS-like clouds and froxel fog, including underwater absorption and caustics.
- **Translucent pass** — water refraction, stained glass tinting, ice/slime volumetric absorption and Nether portal glow, rendered on top of the opaque HDR buffer.
- **Upscaling** — FSR 3.1.4 by default, DLSS 3 optional, bilinear fallback.
- **Tonemapping** — 3-level bloom and AgX, with the HUD drawn at native resolution.
- **Debug views** — albedo, normals, motion, emissive, shadow, voxel occupancy, GI and sun.

## Requirements

| Component | Version / note |
| --- | --- |
| Minecraft | `1.21.11` |
| Fabric Loader | `0.18.4` or newer |
| Fabric API | `0.140.0+1.21.11` |
| Java | 21 |
| GPU | Vulkan 1.2+ capable. RT cores are **not** required |
| OS | Linux x86_64 for the bundled native upscaler. Other platforms need the native library rebuilt |
| DLSS | NVIDIA RTX GPU with a recent driver (optional) |

## Quick start

### Build the mod

Gradle needs a JDK 21 or newer. Point `JAVA_HOME` at it if your default JDK is older:

```bash
JAVA_HOME=/path/to/jdk-21 ./gradlew build
```

The jar ends up in `build/libs/`. Drop it into `.minecraft/mods` together with Fabric Loader and Fabric API.

### Run from source

```bash
./gradlew runClient \
  -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 \
  -Dvulkanmod.hybrid.upscaler=fsr3
```

Without `-Dvulkanmod.hybrid=true` you get stock VulkanMod. All `-Dvulkanmod.*` properties are forwarded to every `JavaExec` task by `build.gradle`, so the same flags work for `runClient` and for a packaged jar.

## Configuration

| Flag | Default | Description |
| --- | --- | --- |
| `-Dvulkanmod.hybrid=true` | `false` | Enables the hybrid renderer |
| `-Dvulkanmod.hybrid.scale=<f>` | `0.5` | Render scale in `[0.25, 1.0]` |
| `-Dvulkanmod.hybrid.upscaler=<m>` | `fsr3` | `fsr3`, `dlss`/`dlss3`, `none`/`off`/`bilinear` |
| `-Dvulkanmod.hybrid.dlssPreset=<p>` | `auto` | `auto`, `c`, `e`, `f`, `j`, `k` |
| `-Dvulkanmod.hybrid.sharpness=<f>` | `0.2` | Upscaler sharpness in `[0.0, 1.0]` |
| `-Dvulkanmod.hybrid.debugView=<v>` | `lit` | `lit`, `quad`, `albedo`, `normal`, `motion`, `emissive`, `shadow`, `voxel`, `gi`, `sun` |
| `-Dvulkanmod.validation=true` | `false` | Enables Vulkan validation layers |
| `-Dvulkanmod.hybrid.benchScene=<s>` | none | Builds a benchmark scene and removes the FPS cap |
| `-Dvulkanmod.hybrid.testWindowSize=WxH` | none | Forces a borderless window of the given size |
| `-Dvulkanmod.hybrid.autoScreenshot=<path>` | none | Saves a screenshot after a fixed number of frames |
| `-Dvulkanmod.hybrid.autoQuit=true` | `false` | Quits after the last screenshot and benchmark printout |
| `-Dvulkanmod.hybrid.benchLogFrames=true` | `false` | Logs per-frame timings, average FPS and 1% low |

The complete list — including DLSS library paths, camera overrides, screenshot bursts and the isolated step-1 compute test — is in the architecture document linked below. At runtime the DLSS backend looks for `libnvidia-ngx-dlss.so*` in the directory given by `-Dvulkanmod.hybrid.dlssLibDir=`, `./natives/dlss`, and the `VULKANMOD_DLSS_LIB_DIR` environment variable.

## How it works

1. Camera matrices are jittered with a Halton(2,3) sequence and the voxel grid / light grid are updated.
2. A `4096²` sun shadow map is rendered (culling disabled so cave ceilings cast shadows), optionally with a colored shadow map.
3. The opaque world is rasterized into the half-res MRT G-buffer. Translucent geometry is skipped here.
4. ReSTIR DI and direct lighting run at render resolution; sun shadows use 7×7 tent PCF.
5. IRC updates a quarter of the air voxels per frame, then half-res diffuse GI is traced and prefiltered.
6. SVGF temporally accumulates and denoises the combined direct + indirect signal.
7. Half-res clouds and froxel fog are injected, marched and composited.
8. The translucent pass draws water, stained glass, gel and portals on top of the opaque HDR buffer.
9. FSR 3.1.4 (or DLSS 3) upscales to native resolution; bloom and AgX tonemapping finish the frame.
10. The HUD and debug views are drawn at native resolution.

The full breakdown — buffer layouts, bit packing, shader invariants and the entity MRT wrapper — is in [HYBRID_PATH_TRACER_ARCHITECTURE.md](HYBRID_PATH_TRACER_ARCHITECTURE.md) (written in Russian).

## Benchmarks

`HybridBenchmarkHelper` can build a reproducible scene on demand. Available scenes: `showcase`, `underwater`, `cave`, `cave_far`, `cave_leak`, `partial`, `sunroom`, `hall`, `night`, `forest`, `day`.

```bash
./gradlew runClient \
  -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 \
  -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=forest \
  -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/bench_forest.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=200 \
  -Dvulkanmod.hybrid.autoQuit=true
```

Add `-Dvulkanmod.hybrid.testDayTime=1000` (or `6000`, `11400`, `12000`, `18000`) to pin the time of day.

## Building the native upscaler

The hybrid pipeline needs a small native library that wraps AMD FidelityFX FSR 3.1.4 and, optionally, NVIDIA DLSS. A prebuilt Linux x86_64 binary is committed at `src/main/resources/natives/linux-x64/libvulkanmod_upscaler.so`, so you only need this step if you change the C++ code or build on another platform.

Prerequisites:

- CMake 3.21+ and Ninja
- JDK 21 (JNI headers)
- FidelityFX SDK, `volk` and the DLSS SDK in a single directory tree
- Python 3 (used by the FidelityFX shader compiler wrapper)

The CMake script looks for those SDKs in `RADIANTE_EXTERN_DIR`, which defaults to `../../../Radiante/native/extern` relative to `native/upscaler`. Override it if your SDKs live elsewhere:

```bash
cmake -S native/upscaler -B native/upscaler/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRADIANTE_EXTERN_DIR=/path/to/extern
cmake --build native/upscaler/build
```

The build copies `libvulkanmod_upscaler.so` into `src/main/resources/natives/linux-x64/` automatically. Note that the DLSS SDK static library is linked at build time, so the DLSS SDK is required even if you only intend to use FSR.

## Known limitations

- The entity/block-entity MRT wrapper derives normals from `dFdx`/`dFdy`, so models get flat per-triangle normals and no normal maps. Motion vectors are camera-only, which can leave a slight ghost on fast-moving mobs.
- That wrapper patches vanilla shader source with string replacements. A Minecraft update that changes the shader sources will break it until the patterns are updated.
- The bundled native upscaler is Linux x86_64 only. `-Dvulkanmod.hybrid.upscaler=none` avoids loading it, but other platforms are untested.
- Rebuilding the native library requires the proprietary DLSS SDK plus external FidelityFX and volk checkouts.
- There is no hardware ray tracing, so reflections and off-screen lighting are approximations.
- The `voxel` debug view has a known LightGrid stride bug. It only affects the debug visualization, not the lighting shaders.

## License

This fork is distributed under the **GNU Lesser General Public License v3.0**, the same license as upstream VulkanMod. See [LICENSE](LICENSE).

Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits

- [VulkanMod](https://github.com/xCollateral/VulkanMod) by Collateral and contributors — the renderer this fork is built on.
- [AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) for FSR 3.1.4.
- [NVIDIA DLSS SDK](https://developer.nvidia.com/rtx) for the optional DLSS backend.
- [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers).
