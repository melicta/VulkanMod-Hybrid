# VulkanMod Hybrid Path Tracer

> An experimental fork of [VulkanMod](https://github.com/xCollateral/VulkanMod) that renders Minecraft with a hybrid path tracer — no `VK_KHR_ray_tracing_pipeline`, no RT cores required.

The renderer rasterizes the world into a half-resolution G-buffer, then does the expensive lighting work in compute shaders: a toroidal `128³` voxel grid, 2-cascade amortized `D16_UNORM` shadow maps, ReSTIR DI for emissive blocks, one-bounce IRC and half-res diffuse GI traced with DDA, SVGF denoising, NUBIS-style clouds, `128×64×64` froxel fog, near-field block fog with underwater god-rays, a single-pass dual-source translucent pass, and a single upscale to native resolution with FSR 3.1.4 or DLSS 3. The final image goes through 5-pass bloom, adaptive exposure, and AgX tonemapping directly to the swapchain.

![license](https://img.shields.io/badge/license-LGPL--3.0-blue)
![minecraft](https://img.shields.io/badge/minecraft-1.21.11-green)

**Status:** work in progress (`4823b58`). The target is 70+ FPS at 3440×1440 on an RTX 2070 Super, and the project is developed against Minecraft 1.21.11 on the `hybrid-path-tracer` branch. Expect rough edges, missing edge cases, and occasional visual artifacts.

## Features

- **Half-res G-buffer** (`0.5` scale by default, e.g. `1720×720` → `3440×1440`) with albedo, normal + 14 material IDs + skylight, motion vectors, emissive and depth.
- **2-cascade shadow maps (`D16_UNORM`)** — `4096²` near cascade (configurable `1024..8192`) + `2048²` amortized far cascade (every 4th frame) + conditional `1024²` colored shadow map for stained glass, with depth-only solid terrain and instanced entity/block-entity proxies.
- **Voxel world** — `128³` toroidal grid with 8 voxel types (plus `2×2×2` octant masks `vtype = 8` and water-tagged `vtype = 3`). Fences, slabs, torches and other partial blocks store a `1/16`-precision AABB packed into 24 bits, so they cost no extra VRAM.
- **Light grid** — `64×32×64` cells, up to 15 emitters per cell (`71` explicit emissive color overrides), rebuilt only when the world signature changes.
- **Direct lighting** — ReSTIR DI over emissive blocks plus `5×5` tent PCF near sun shadows (`textureGather`) and `3×3` far-cascade PCF.
- **Global illumination** — one-bounce IRC in the voxel grid and half-res diffuse GI with screen-space tracing, both sampled through the same voxel DDA.
- **SVGF denoiser** — temporal accumulation and three à-trous passes (`step = 1, 2, 5`) at render resolution.
- **Volumetrics & block fog** — half-res NUBIS-like clouds, `128×64×64` froxel fog, and a world-anchored `128×64×128` near-field block-fog volume (`B10G11R11`) with underwater absorption, caustics, and god-rays.
- **Translucent pass** — single-pass dual-source blended water refraction, stained glass tinting, ice/slime/honey volumetric absorption, and Nether portal glow on top of the opaque HDR buffer.
- **Upscaling** — pure-FOSS FSR 3.1.4 core upscaler by default, optional separate DLSS 3 `dlopen` plugin, bilinear fallback, and an `R8_UNORM` reactive mask (including moving-entity disocclusion wake rejection).
- **Post-processing** — 5-pass bloom (`bloom_downsample` / `bloom_upsample`), GPU-owned adaptive exposure (`exposure_adapt.comp`), and AgX tonemapping via `tonemap_present.fsh`, with the HUD drawn at native resolution.
- **In-game UI** — Path Tracing settings page at `Options -> Path Tracing`, persisted in `vulkanmod_settings.json` and overridable with `-Dvulkanmod.hybrid.*` flags.
- **Dimensions** — Overworld, Nether, and End lighting/fog/exposure support.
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

Most path-tracing settings can be changed in-game under **`Options -> Path Tracing`** (stored in `vulkanmod_settings.json`). Any `-Dvulkanmod.hybrid.*` JVM flag overrides the saved config value at startup.

| Flag | Default | Description |
| --- | --- | --- |
| `-Dvulkanmod.hybrid=true` | `false` | Enables the hybrid renderer |
| `-Dvulkanmod.hybrid.scale=<f>` | `0.5` | Render scale in `[0.25, 1.0]` |
| `-Dvulkanmod.hybrid.shadowResolution=<n>` | `4096` | Near shadow map resolution in `[1024, 8192]` |
| `-Dvulkanmod.hybrid.upscaler=<m>` | `fsr3` | `fsr3`, `dlss`/`dlss3`, `none`/`off`/`bilinear` |
| `-Dvulkanmod.hybrid.dlssPreset=<p>` | `auto` | `auto`, `c`, `e`, `f`, `j`, `k` |
| `-Dvulkanmod.hybrid.dlssPluginPath=<path>` | none | Path to optional externally built `libvulkanmod_dlss_plugin.so` |
| `-Dvulkanmod.hybrid.nativeLibPath=<path>` | none | Explicit path to `libvulkanmod_upscaler.so` |
| `-Dvulkanmod.hybrid.ngxDebugLogging=true` | `false` | Enables verbose NVIDIA NGX debug logging in the optional DLSS plugin |
| `-Dvulkanmod.hybrid.sharpness=<f>` | `0.2` | Upscaler sharpness in `[0.0, 1.0]` |
| `-Dvulkanmod.hybrid.blockFog=<bool>` | `true` | Enables the world-anchored near-field block-light volumetric field |
| `-Dvulkanmod.hybrid.blockFogCalibration=<f>` | `40.0` | Global calibration scalar for block-fog in-scatter radiance in `[0, 1024]` |
| `-Dvulkanmod.hybrid.debugView=<v>` | `lit` | `lit`, `quad`, `albedo`, `normal`, `motion`, `emissive`, `shadow`, `voxel`, `gi`, `sun` |
| `-Dvulkanmod.validation=true` | `false` | Enables Vulkan validation layers |
| `-Dvulkanmod.hybrid.benchScene=<s>` | none | Builds a benchmark scene and removes the FPS cap |
| `-Dvulkanmod.hybrid.testWindowSize=WxH` | none | Forces a borderless window of the given size |
| `-Dvulkanmod.hybrid.autoScreenshot=<path>` | none | Saves a screenshot after a fixed number of frames |
| `-Dvulkanmod.hybrid.autoQuit=true` | `false` | Quits after the last screenshot and benchmark printout |
| `-Dvulkanmod.hybrid.benchLogFrames=true` | `false` | Logs per-frame timings (`14` profiler passes), average FPS and 1% low |

The complete list — including camera overrides and screenshot bursts — is in the architecture document linked below. Optional DLSS support requires building the separate `libvulkanmod_dlss_plugin.so` plugin (see below) and providing your own NVIDIA NGX runtime via `-Dvulkanmod.hybrid.dlssLibDir=` or the `VULKANMOD_DLSS_LIB_DIR` environment variable, plus `-Dvulkanmod.hybrid.dlssPluginPath=` to point at the plugin `.so`.

## How it works

1. Camera matrices are jittered with a Halton(2,3) sequence, nearby moving entities are tracked (`32` max), and the voxel grid / light grid are updated.
2. A 2-cascade `D16_UNORM` sun shadow map is rendered (`4096²` near + `2048²` amortized far, culling disabled for solid cave ceilings), optionally with a `1024²` colored shadow map.
3. The opaque world is rasterized into the half-res MRT G-buffer. Translucent geometry is skipped here.
4. Overlapped compute Windows A/B run ReSTIR DI, IRC (1/4 air voxels/frame), `128×64×64` froxel inject/raymarch, block fog update/march, cloud raymarch, and direct lighting (`5×5` tent PCF near + `3×3` far).
5. Half-res diffuse GI is traced and prefiltered, then SVGF temporally accumulates and runs three à-trous passes (`1, 2, 5`).
6. Volumetric composite combines opaque lighting, fog, and block fog while writing `depthR32f` and the initial reactive alpha.
7. The single-pass dual-source translucent pass draws water, stained glass, gel and portals onto the opaque HDR buffer.
8. `extract_reactive.comp` produces the `R8_UNORM` reactive mask and FSR 3.1.4 (or DLSS 3) upscales to native resolution.
9. `PostProcessManager` runs 5-pass bloom, adaptive exposure, and AgX tonemapping via `tonemap_present.fsh`, then the HUD and debug views are drawn at native resolution.

The full breakdown — buffer layouts, bit packing, shader invariants, and the entity MRT wrapper — is in [HYBRID_PATH_TRACER_ARCHITECTURE.md](HYBRID_PATH_TRACER_ARCHITECTURE.md). Concise contributor/agent guardrails are in [AGENTS.md](AGENTS.md).

## Benchmarks

`HybridBenchmarkHelper` supports 14 reproducible scenes: `showcase`, `underwater`, `cave`, `cave_far`, `cave_leak`, `partial`, `sunroom`, `hall`, `night`, `forest`, `day`, `nether`, `end`, and `death_respawn`.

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

The core native library (`libvulkanmod_upscaler.so`) is **pure FOSS** (AMD FidelityFX FSR 3.1.4 + `volk`, LGPL-3.0 + MIT) and contains **no proprietary NVIDIA DLSS SDK code**. When `native/upscaler/build/libvulkanmod_upscaler.so` exists at build time, Gradle bundles it into the mod JAR under `natives/linux-x64/`. You can also override its path at runtime with `-Dvulkanmod.hybrid.nativeLibPath=<path>`.

Prerequisites for the pure-FOSS core library:

- CMake 3.21+ and Ninja
- JDK 21 (JNI headers)
- FidelityFX SDK and `volk` in a single directory tree
- Python 3 (used by the FidelityFX shader compiler wrapper)

The CMake script looks for those SDKs in `RADIANTE_EXTERN_DIR`, which defaults to `../../../Radiante/native/extern` relative to `native/upscaler`. Override it if your SDKs live elsewhere:

```bash
cmake -S native/upscaler -B native/upscaler/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRADIANTE_EXTERN_DIR=/path/to/extern
cmake --build native/upscaler/build
```

The optional NVIDIA DLSS backend is isolated in a **separate `dlopen` plugin** (`libvulkanmod_dlss_plugin.so`) that is **never** bundled in the mod JAR. To build it yourself (requires your own copy of the proprietary NVIDIA DLSS SDK under `RADIANTE_EXTERN_DIR`):

```bash
cmake -S native/upscaler -B native/upscaler/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVULKANMOD_BUILD_DLSS_PLUGIN=ON \
  -DRADIANTE_EXTERN_DIR=/path/to/extern
cmake --build native/upscaler/build
```

Load it at runtime with `-Dvulkanmod.hybrid.upscaler=dlss -Dvulkanmod.hybrid.dlssPluginPath=/path/to/libvulkanmod_dlss_plugin.so` (and `-Dvulkanmod.hybrid.dlssLibDir=/path/to/ngx` if the NGX runtime is not on the default driver search path).

## Tests

Run the 5 JUnit 5 test classes (`HybridConfigTest`, `VoxelSectionDataTest`, `ParamWriterTest`, `GpuPassProfilerMathTest`, `ShaderContractTest`) and full build with:

```bash
JAVA_HOME=/path/to/jdk-21 ./gradlew test build
```

## Known limitations

- The entity/block-entity MRT wrapper derives normals from `dFdx`/`dFdy`, so models get flat per-triangle normals and no normal maps. Reactive mask wake rejection mitigates ghosting on moving mobs.
- That wrapper patches vanilla shader source with string replacements. A Minecraft update that changes the shader sources will break it until the patterns are updated.
- The native upscaler build targets Linux x86_64. `-Dvulkanmod.hybrid.upscaler=none` avoids loading it, but other platforms are untested.
- Rebuilding the pure-FOSS core library requires external FidelityFX and `volk` checkouts. Building the optional `libvulkanmod_dlss_plugin.so` plugin additionally requires the proprietary NVIDIA DLSS SDK.
- There is no hardware ray tracing, so reflections and off-screen lighting are approximations.

## License

This fork is distributed under the **GNU Lesser General Public License v3.0**, the same license as upstream VulkanMod. See [LICENSE](LICENSE).

Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits

- [VulkanMod](https://github.com/xCollateral/VulkanMod) by Collateral and contributors — the renderer this fork is built on.
- [AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) for FSR 3.1.4.
- [NVIDIA DLSS SDK](https://developer.nvidia.com/rtx) for the optional DLSS backend.
- [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers).
