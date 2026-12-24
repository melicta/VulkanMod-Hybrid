# VulkanMod Hybrid Path Tracer — Full Technical Documentation for Developers and AI Agents

> **Purpose of this document:** an exhaustive architecture and low-level reference for the hybrid path tracer built on a `VulkanMod` fork (Minecraft `1.21.11`, branch `hybrid-path-tracer`). It is written so that an agent with zero prior context can immediately understand every pass, buffer format, bit packing, workaround for Mojang/Vulkan/NGX limitations, pitfalls, and verification commands.
>
> **Current status (pre-release):** Implemented on Minecraft `1.21.11` with `Options -> Path Tracing` UI backed by `Config`/`vulkanmod_settings.json` (enabled by default, live ON/OFF runtime toggle via `Renderer.scheduleHybridToggle`), cross-platform pure-FOSS FSR 3.1.4 core upscaler (`libvulkanmod_upscaler.so` / `vulkanmod_upscaler.dll`) with optional external DLSS dynamic plugin (`libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll`, auto-discovered from `config/vulkanmod/dlss/`), 2-cascade amortized `D16_UNORM` CSM (`4096²` near + `2048²` far), optional Vulkan RT acceleration (`rt/*`: BLAS/TLAS, `SHaRC` radiance cache, half-res `Hi-Z SSR`/`RT` specular reflections), Hillaire 2020 physical sky/atmosphere/lunar/aerial-perspective LUTs (`atmosphere/AtmosphereManager`, `atmosphere/CelestialState`), 2D dynamic weather ROM + 3D macro-voxel DF volumetric clouds + amortized `512²` Beer Shadow Map (`atmosphere/WeatherSimulationManager`, `VolumetricManager`), overlapped compute Windows A/B, single-pass dual-source translucent blending (`VTextureSelector` slots `0..14` / `16`) + `R8_UNORM` FSR reactive mask (with moving-entity disocclusion wake), post-upscale GPU-driven rain/splashes/ripples (`RainParticleManager`), `PostProcessManager` (5-pass Bloom + `exposure_adapt` + `tonemap_present.fsh`), `2×2×2` partial octant voxel mask (`vtype = 8`), canonical GLSL parameter headers (`shaders/include/hybrid/`), disk-backed `PIPELINE_CACHE`, and Overworld/Nether/End dimension support. For a concise agent guardrail checklist and development rules, see [AGENTS.md](AGENTS.md).

---

## 1. Overview, repository layout and invariants

### Targets and hardware profile
- **Target:** `70+ FPS` at `3440×1440` on an NVIDIA RTX 2070 Super (without using `VK_KHR_ray_tracing_pipeline` / RT cores).
- **Render pipeline:** rasterized G-Buffer at reduced resolution (`RENDER_SCALE = 0.5`, i.e. `1720×720` for `3440×1440`) + 2-cascade `D16_UNORM` CSM (`4096²` near + `2048²` amortized far + conditional `1024²` colored) + optional Vulkan RT BLAS/TLAS (`RtAccelerationManager`) + `128³` toroidal voxel grid (including `2×2×2` octant masks `vtype = 8` and water-tagged `vtype = 3`) + `LightGrid` (`15` lights/cell) + Pre-Window A 1a/1b (`atmo_skyview`, `weather_sim`, `cloud_macro_update`, amortized `512²` `cloud_shadow_bsm`, `atmo_env_oct`) + overlapped compute **Windows A/B** (`ReSTIR DI`, `3D IRC`, `128×64×64` `Froxel` inject/raymarch, `BlockFogManager`, `SHaRC`, split `cloud_raymarch` / `cloud_temporal_resolve`, `atmo_aerial_lut`, `Hi-Z` / `spec_tile_classify`) + half-res `Diffuse GI DDA` + `SVGF` (steps `{1, 2, 5}`) + half-res `rt_specular_half` / `specular_denoise` + fused `volumetric_composite.comp` (`hdrColor` + reactive alpha + `depthR32f` + sky/cloud `gMotion`) + single-pass dual-source blended Forward-Lit `Translucent` pass + `R8_UNORM` reactive mask + single temporal upscale (`UpscalerManager`: pure-FOSS `FSR 3.1.4` core by default, optional separate `dlopen` `DLSS 3` plugin, or `upscale_fallback.comp`) + post-upscale GPU `RainParticleManager` (`rain_sim.comp` + indirect streak/splash draws onto `upscaledHdr`) + `PostProcessManager` (5-pass `Bloom` + `exposure_adapt.comp` + `tonemap_present.fsh`) + native HUD at `3440×1440`.

### Git branches and directory boundaries
- **Working repository:** this `VulkanMod` fork.
  - Upstream: `origin -> https://github.com/xCollateral/VulkanMod.git` (branch `dev`, base commit `087ef24`).
  - Hybrid development: branch `hybrid-path-tracer` (`75c7c07` → `8e74490`, 93 commits).
  - `.gitignore` excludes `native/upscaler/build*/`, `hybrid_ngx_cache/`, and `cache/`. When `native/upscaler/build/libvulkanmod_upscaler.so` or `native/upscaler/build-win64/vulkanmod_upscaler.dll` exist, `build.gradle` conditionally bundles them under `natives/linux-x64/` and `natives/windows-x64/` inside the mod JAR (never the proprietary DLSS plugin).
  - `native/upscaler/third_party/vulkan-headers` is pinned as a gitlink (`160000`) to `KhronosGroup/Vulkan-Headers` (see `.gitmodules`).
- **DO NOT MODIFY:** the sibling `Radiante/` checkout — it is **read-only** and used by `native/upscaler/CMakeLists.txt` as the source of external SDKs (`FidelityFX-SDK`, `volk`, `DLSS`).

### Build, JDK and CLI flag forwarding
- **Toolchain:** Fabric Loom `1.14-SNAPSHOT`, Minecraft `1.21.11`, Mojang official mappings, Fabric Loader `0.18.4`, Fabric API `0.140.0+1.21.11`, Java `21` (`options.release = 21`), LWJGL `3.3.3` (`vulkan`, `vma`, `shaderc`, `spvc`), JOML `1.10.4`, Gradle `9.2.1`.
- **Required JDK for Gradle:** JDK 21 or newer.
- **Propagating `-Dvulkanmod.*` flags (`build.gradle`):** every Gradle system property starting with `vulkanmod.` is automatically forwarded to all `JavaExec` tasks (including `./gradlew runClient`).
- **Shader & header layout:** **`63`** hybrid shaders under `src/main/resources/assets/vulkanmod/shaders/hybrid/` (`41` `.comp`, `11` `.vsh`, `11` `.fsh`; `cloud_halfres.comp` has been deleted) + **`16`** shared headers under `src/main/resources/assets/vulkanmod/shaders/include/hybrid/` (`atmosphere.glsl`, `atmosphere_physical.glsl`, `clouds_common.glsl`, `common.glsl`, `light_common.glsl`, `params.glsl`, `rain_common.glsl`, `rain_ripples.glsl`, `rt_common.glsl`, `rt_hit_fetch.glsl`, `sharc_common.glsl`, `specular_common.glsl`, `terrain_vertex.glsl`, `translucent_water_optics.glsl`, `translucent_water_waves.glsl`, `voxel_geom.glsl`).

### Complete list of CLI flags (`HybridConfig`, `Vulkan`)
| Flag | Default | Purpose |
| --- | --- | --- |
| `-Dvulkanmod.hybrid=<bool>` | `true` | Enables the hybrid renderer (`Config.hybridEnabled = true`, live-toggleable via `Options -> Path Tracing`) |
| `-Dvulkanmod.validation=true` | `false` | Enables Vulkan Validation Layers (`Vulkan.ENABLE_VALIDATION_LAYERS`) |
| `-Dvulkanmod.hybrid.scale=<f>` | `0.5` | Render scale `[0.25, 1.0]` (`0.5` = `1720×720` at `3440×1440`) |
| `-Dvulkanmod.hybrid.shadowResolution=<n>` | `4096` | Near shadow map resolution clamped to `[1024, 8192]` |
| `-Dvulkanmod.hybrid.upscaler=<m>` | `fsr3` | `fsr3`, `dlss` (`dlss3`), `none` (`off`/`bilinear`) |
| `-Dvulkanmod.hybrid.dlssPreset=<p>` | `auto` | `auto`, `c`, `e`, `f`, `j`, `k` |
| `-Dvulkanmod.hybrid.dlssLibDir=<path>` | `""` (auto) | Extra search path for `libnvidia-ngx-dlss.so*` / `nvngx_dlss.dll` (falls back to `vulkanmod_settings.json`, `VULKANMOD_DLSS_LIB_DIR`, plugin parent dir, and `config/vulkanmod/dlss/`) |
| `-Dvulkanmod.hybrid.dlssPluginPath=<path>` | `""` (auto) | Path to optional externally built `libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll` (falls back to `vulkanmod_settings.json`, `VULKANMOD_DLSS_PLUGIN_PATH`, and `config/vulkanmod/dlss/`, `config/vulkanmod/`, `mods/`, `natives/`) |
| `-Dvulkanmod.hybrid.nativeLibPath=<path>` | `""` | Explicit path to the pure-FOSS `libvulkanmod_upscaler.so` / `vulkanmod_upscaler.dll` |
| `-Dvulkanmod.hybrid.ngxDebugLogging=true` | `false` | Enables verbose NVIDIA NGX debug logging in the optional DLSS plugin |
| `-Dvulkanmod.hybrid.sharpness=<f>` | `0.2` | Upscaler sharpness `[0.0, 1.0]` |
| `-Dvulkanmod.hybrid.jitter=<bool>` | `upscaler != none` | Halton(2,3) subpixel projection jitter |
| `-Dvulkanmod.hybrid.blockFog=<bool>` | `true` | World-anchored near-field block-light volumetric field (`BlockFogManager`); `false` skips both block-fog passes and contributes zero |
| `-Dvulkanmod.hybrid.blockFogCalibration=<f>` | `40.0` | Global calibration scalar for block-fog in-scatter radiance (`[0, 1024]`) |
| `-Dvulkanmod.hybrid.cloudQuality=<q>` | `balanced` | `HybridConfig.CloudQuality`: `performance` (`1/4`, `40` steps), `balanced` (`1/2` checker, `56` steps), `high` (`1/1` checker, `64` steps) |
| `-Dvulkanmod.hybrid.dynamicWeather=<bool>` | `true` | Enables 2D dynamic weather ROM evolution (`weather_sim.comp`) |
| `-Dvulkanmod.hybrid.cloudCoverageBias=<f>` | `0.0` | Cloud coverage bias (`[-0.5, 0.5]`) |
| `-Dvulkanmod.hybrid.sunAngularScale=<f>` | `1.8` | Solar angular radius multiplier (`[1.0, 3.0]`) |
| `-Dvulkanmod.hybrid.cloudShadows=<bool>` | `true` | Enables amortized `512²` Beer Shadow Map (`cloud_shadow_bsm.comp`) |
| `-Dvulkanmod.hybrid.atmoAsync=<bool>` | `false` | Optional async-compute flag for atmosphere work |
| `-Dvulkanmod.hybrid.testMoonPhase=<n>` | `-1` | Overrides lunar phase `[0..7]` (`-1` = auto from `Math.floorDiv(dayTime, 24000L) & 7L`) |
| `-Dvulkanmod.hybrid.testCloudCoverage=<f>` | `-1.0` | Overrides mean cloud coverage `[0, 1]` |
| `-Dvulkanmod.hybrid.testCloudType=<f>` | `-1.0` | Overrides cloud type `[0, 1]` |
| `-Dvulkanmod.hybrid.testWindSpeed=<f>` | `-1.0` | Overrides wind speed m/s `[0, 50]` |
| `-Dvulkanmod.hybrid.testRain=<f>` / `testThunder=<f>` | `-1.0` | Overrides MC rain / thunder intensity `[0, 1]` |
| `-Dvulkanmod.hybrid.gpuRain=<bool>` / `rainSplashes=<bool>` / `rainDensity=<f>` | `true`/`true`/`1.0` | GPU-driven rain streaks, splashes, and density (`[0.25, 1.5]`) |
| `-Dvulkanmod.hybrid.rtMode=<m>` | `hybrid` | `off`, `hybrid`, `full` (Vulkan RT shadows/GI/reflections when HW-supported) |
| `-Dvulkanmod.hybrid.rtRadius=<n>` | `12` | TLAS/BLAS chunk radius `[6, 20]` |
| `-Dvulkanmod.hybrid.rtPositionFetch=<bool>` / `rtOmm=<m>` / `rtAsyncBuild=<bool>` | `true`/`auto`/`false` | RT position fetch, opacity micromaps, async BLAS builds |
| `-Dvulkanmod.hybrid.rtSpecular=<bool>` / `rtSharc=<bool>` / `rtRainPuddles=<bool>` | `true`/`true`/`true` | Half-res SSR/RT specular, SHaRC radiance cache, 4-zone rain puddles |
| `-Dvulkanmod.hybrid.profileAtmoDetail=true` | `false` | Enables opt-in `CLOUD_MARCH` and `CLOUD_RESOLVE` timestamps inside `DIRECT_LIGHT` |
| `-Dvulkanmod.hybrid.debugView=<v>` | `lit` | `lit(0)`, `quad(1)`, `albedo(2)`, `normal(3)`, `motion(4)`, `emissive(5)`, `shadow(6)`, `voxel(7)`, `gi(8)`, `sun(9)` |
| `-Dvulkanmod.hybrid.testWindowSize=WxH` | unset | Forces a borderless window of the requested size (e.g. `3440x1440`) |
| `-Dvulkanmod.hybrid.benchScene=<s>` | `""` | Auto-builds a test scene (`HybridBenchmarkHelper`) + disables VSync + raises the FPS cap |
| `-Dvulkanmod.hybrid.benchLogFrames=true` | `false` | Verbose per-frame logging and FPS / `1% low` statistics |
| `-Dvulkanmod.hybrid.testPitch=<f>` / `testYaw=<f>` | `NaN` | Overrides camera angles on top of the scene |
| `-Dvulkanmod.hybrid.testDayTime=<long>` | `-1` | Hard-pins time of day (overrides the scene's `lockedDayTime`) |
| `-Dvulkanmod.hybrid.autoScreenshot=<path>` | `""` | Screenshot path (plus `autoScreenshotFrames`, default `180`) |
| `-Dvulkanmod.hybrid.autoScreenshot2=<path>` | `""` | Second screenshot (`autoScreenshotFrames2`, default `+10`) |
| `-Dvulkanmod.hybrid.autoScreenshotBurst=N:prefix` | `""` | Burst of `N` (`1..16`) consecutive frames `prefix_00.png`.. |
| `-Dvulkanmod.hybrid.autoQuit=true` | `false` | Quits automatically after the last screenshot and benchmark printout |

Environment variable: `ENABLE_VULKAN_RENDERDOC_CAPTURE=1` enables debug markers and RenderDoc capture support in `Vulkan.java`.

---

## 2. Core Vulkan infrastructure and extensions

### Extensions and features (`Vulkan.java`, `DeviceManager.java`, `SwapChain.java`)
- **Required device extensions:** `VK_KHR_dynamic_rendering`, `VK_KHR_synchronization2`, `VK_KHR_swapchain`.
- **Conditional extensions and features when `DeviceManager.hybridSupported`:**
  - `DeviceManager.supportsHybrid(Device)` checks `shaderStorageImageExtendedFormats` and `shaderFloat16`. GPUs lacking these features are not rejected at startup; instead `HybridConfig.ENABLED` falls back to `false` and the UI toggle is disabled.
  - On hybrid-capable GPUs, all hybrid Vulkan features and upscaler extensions are enabled at device creation regardless of whether `HybridConfig.ENABLED` starts `true` or `false`, enabling live runtime toggling (`Renderer.scheduleHybridToggle` → `applyPendingHybridToggle()` at the frame boundary in `Renderer.beginFrame()`).
  - `VkPhysicalDeviceSynchronization2FeaturesKHR.synchronization2 = true` (`pNext` chain).
  - `independentBlend = true` — **critical** for the MRT G-Buffer (different blend state and `colorWriteMask` for `location 0` and `1..3`).
  - `shaderStorageImageWriteWithoutFormat`, `shaderStorageImageExtendedFormats`, `shaderInt16`, `shaderFloat16` (checked in `DeviceManager`).
  - `dualSrcBlend` (optional, required for single-pass dual-source translucent blending; constrained to `maxFragmentDualSrcAttachments == 1`).
  - When `UPSCALER_MODE != NONE`: adds `VK_KHR_push_descriptor`, plus the extensions reported by `NativeUpscaler.getRequiredInstanceExtensions` / `getRequiredDeviceExtensions`.
  - When `UPSCALER_MODE == DLSS`: enables `bufferDeviceAddress`.
- **VMA (`Vulkan.createVma`):** `preferredLargeHeapBlockSize = 32 MiB` to reduce fragmentation for large 3D buffers.
- **SwapChain:** adds `VK_IMAGE_USAGE_TRANSFER_SRC_BIT` and `VK_IMAGE_USAGE_TRANSFER_DST_BIT` for copies/screenshots.

### `VulkanImage` and 3D textures (`MemoryManager.java`, `VulkanImage.java`)
- Added support for `depth > 1` (`VK_IMAGE_TYPE_3D`, `VK_IMAGE_VIEW_TYPE_3D`, `VulkanImage.builder(w, h, d)`).
- Extended `formatSize` table: `B8G8R8A8_UNORM/SRGB`, `R32_UINT`, `R32_SINT`, `R16G16_SFLOAT` (4 bytes), and `R32G32B32A32_SFLOAT` (16 bytes).
- **Sync2 batching:** `VulkanImage.batchTransitionCompute(...)` and `transitionLayout2(...)` emit `VkImageMemoryBarrier2KHR` via `vkCmdPipelineBarrier2KHR` (`KHRSynchronization2`) and update `currentLayout` automatically.
- **Pitfall:** after calling `NativeUpscaler.dispatch(...)`, Java's `currentLayout` tracker does not know about transitions performed inside FFX/NGX — so `UpscalerManager` explicitly sets `VK_IMAGE_LAYOUT_GENERAL` before transitioning back to `SHADER_READ_ONLY_OPTIMAL`. Do not allow hidden `image.readOnlyLayout()` transitions onto `ImageUploadHelper` during active dynamic rendering.

### `Pipeline`, `ComputePipeline`, `GraphicsPipeline`, `DescriptorSets`, `SpirvCompiler`, `GpuPassProfiler`
- **`PipelineState.targetSignature`:** the `VkPipeline` cache key includes the render target signature:
  - `0` — regular Swapchain / `MainPass` (or GUI);
  - `1` — `MrtGbuffer` (`4` color attachments + `D32_SFLOAT`);
  - `2` — `ShadowMap` (`0` color attachments + `D16_UNORM`, or `ColoredShadowMap` with `explicitMrt`).
- **`Pipeline` (`PIPELINE_CACHE`):** disk-backed `VkPipelineCache` shared across `GraphicsPipeline` and `ComputePipeline`.
- **`GraphicsPipeline`:** supports `explicitMrt` (`colorAttachmentFormats`, `depthAttachmentFormat`), `mrtFragShaderModule` for world entities when `targetSignature == 1`, dual-source color blending (`VK_BLEND_FACTOR_SRC1_COLOR`), and a `VK_FORMAT_R32_UINT` vertex attribute (`GENERIC UINT x1`) for `ELEMENT_PACKED_ATTR`.
- **`ComputePipeline` & `StorageBuffer` / `StorageBufferDescriptor`:** unified builder for compute pipelines (`.comp` → SPIR-V via `SpirvCompiler` / Shaderc `VK12`), sorts descriptors by binding, supports `StorageBuffer`, `StorageImage`, `CombinedImageSampler`, `UBO`, `PushConstants`.
- **`SpirvCompiler`:** JAR-safe classpath `getResourceAsStream` `#include` loader (search root `/assets/vulkanmod/shaders/include`), returning structured error results instead of throwing exceptions across native C callbacks.
- **`DescriptorSets`:** maintains an immutable per-slot cache for compute pipelines where `pipeline.buffers.isEmpty()`, achieving **0 `vkUpdateDescriptorSets`/frame** in steady state.
- **`PerFrameParamBuffer` & `ParamWriter`:** typed per-frame SSBO writers validated against exact `PARAMS_BYTES` constants via `.finish(PARAMS_BYTES)`, cross-checked by `ParamWriterTest` and `ShaderContractTest`.
- **`GpuPassProfiler`:** **`21` timestamp passes** (`FRAME_TOTAL`, `GBUFFER`, `SHADOW_MAP`, `VOXEL_UPLOAD`, `LIGHT_GRID`, `RT_AS_BUILD`, `ATMO_LUTS`, `DIRECT_LIGHT`, `IRC_UPDATE`, `DIFFUSE_GI`, `SVGF_DENOISE`, `RT_SPECULAR`, `CLOUDS_FOG`, `CLOUD_MARCH`, `CLOUD_RESOLVE`, `BLOCK_FOG`, `TRANSLUCENT`, `RAIN_SIM`, `RAIN_RENDER`, `UPSCALER`, `TONEMAP_HUD` → **`42` queries per in-flight frame**). `ATMO_LUTS` strictly wraps Pre-Window A 1a + 1b outside `DIRECT_LIGHT`; `CLOUD_MARCH` and `CLOUD_RESOLVE` are opt-in via `-Dvulkanmod.hybrid.profileAtmoDetail=true`. Reads `vkGetQueryPoolResults` **without `VK_QUERY_RESULT_WAIT_BIT`**, accumulates up to `4096` wall-frame samples for `FPS_avg`, `1% low` (`p99`), and the `F3` summary (`DebugEntrySystemSpecsM`).

### Modular helper classes (`net.vulkanmod.vulkan.hybrid`)
- **`EnvironmentState`:** owns `DIM_OVERWORLD/NETHER/END`, `FOG_NONE/WATER/LAVA/POWDER_SNOW/BLINDNESS/DARKNESS`, `getDimensionMode(Level)`, `getFogMode(Minecraft)`, `getNightVisionScale(Minecraft)`, and `readEnvFogColor(int, float[])`.
- **`FrameLightingContext`:** reusable zero-allocation per-frame context carrying dimensions, camera/jitter deltas, matrices, biome temp/humidity, `CelestialState` reference, and environment state across passes.
- **`atmosphere/CelestialState`:** single source of truth for Sun/Moon ephemeris, continuous lunar phase illumination (`(int) (Math.floorDiv(dayTime, 24000L) & 7L)` because MC `1.21.11` removed `Level.getMoonPhase()`), 12-step Hillaire analytic sea-level transmittance, smooth `smoothDayTime` PLL, and clamped shadow-light direction.
- **`atmosphere/AtmosphereManager` (`PARAMS_BYTES = 512`):** owns `lunarMap2D` (`256²` `R8G8B8A8_UNORM`), dirty-rebuilt `transmittanceLUT` (`256×64` `RGBA16F`) and `multiScatLUT` (`32²` `RGBA16F`), per-frame `skyViewLUT` (`192×108` `RGBA16F`), `skyCloudEnvLUT` (`64×32` `RGBA16F` octahedral sky/cloud env), and `aerialPerspectiveLUT` (`32³` `RGBA16F` frustum volume).
- **`atmosphere/WeatherSimulationManager` (`PARAMS_BYTES = 176`):** owns one-time cloud noise LUTs (`cloudShapeNoise3D` `128³`, `cloudDetailNoise3D` `64³`, `curlNoise2D` `128²`, `cirrusNoise2D` `256²` — all `R8G8B8A8_UNORM`), ping-ponged 2D weather ROM (`weatherMap[0/1]`, `weatherDyn[0/1]`, `256²` `RGBA16F`, `16384 m` domain), 3D macro-voxel profile + chamfer DF (`cloudMacroVol[0/1]`, `128×32×128` `R8G8B8A8_UNORM`, `32 m` cells, `Y ∈ [220, 860]`), `cloudMacroSupermask` (`32×8×32` `R8_UNORM`), and zero-alloc CPU wind/storm/4-slot lightning flash pool.
- **`rt/*`:** Vulkan RT subsystem (`RtCapabilities`, `RtAccelerationManager`, `SectionBlasPool`, `SectionVertexMetaBuffer`, `ColoredGlassBlasBuffer`, `TlasBuilder`, `RtSpecularManager` [`PARAMS_BYTES = 384`], `SharcRadianceCache` [`PARAMS_BYTES = 256`]).
- **`RainParticleManager` (`PARAMS_BYTES = 608`) & `RainPhysicsModel`:** GPU-driven rain simulation (`rain_sim.comp`: `32,768` rain drops + `4,096` ring-buffered splashes + `144 KB` world-space ripple grid + `128×128` precipitation heightmap) and vertexless indirect draws (`rain_streak`, `rain_splash_drop`, `rain_splash_jet`, `rain_splash_sub`) onto native-res `upscaledHdr`.
- **`MovingEntityTracker`:** tracks up to **`MAX_TRACKED_ENTITIES = 32`** moving entities within `48 m` across frames with zero steady-state heap allocations for per-entity motion vectors.
- **`PostProcessManager` (`PARAMS_BYTES = 48`):** owns `exposureStateBuffer`, `bloomMip0..2` / `bloomUp1..0`, `exposure_adapt.comp`, `bloom_downsample.comp`, `bloom_upsample.comp`, and `tonemap_present.fsh`.
- **`HybridScreenshotHelper`:** encapsulates screenshot scheduling, swapchain copy recording, PNG saving, and auto-quit handling.

---

## 3. Vertex formats, G-Buffer, 3D voxels and `LightGrid`

### Vertex format `COMPRESSED_TERRAIN_HYBRID` (`20` bytes instead of `16`)
Files: `CustomVertexFormat.java`, `VertexBuilder.java`, `TerrainBufferBuilder.java`, `TerrainBuilder.java`, `BlockRenderer.java`, `FluidRenderer.java`.

| Offset | Field | Type / Format | Contents |
| --- | --- | --- | --- |
| `0..5` | `Position.xyz` | `3 × INT16` | `short(pos * 2048 - 4 * 2048)` |
| `6..7` | `Position.a` | `INT16` | Packed light; smooth 8-bit sky light `skyLightNorm = clamp(float((uint(Position.a) >> 8) & 0xFFu) * (1.0 / 240.0), 0.0, 1.0)` (`_hybridSkyLight` is intentionally unused in the primary fragment shader) |
| `8..11` | `UV0` | `2 × UINT16` | `u * 32768`, `v * 32768` |
| `12..15` | `PackedColor` | `UINT32` | RGBA8888 (biome tint / quad color) |
| `16..19` | `PackedAttr` | `UINT32` | `0..23`: normal `Snorm8×3`; `24..27`: `materialId (1..14)`; `28..31`: `lightEmission (0..15)` |

**Material identifiers (`HybridConfig.MAT_*`, 14 IDs):**
- `1` = `MAT_SOLID` (regular opaque and partial blocks)
- `2` = `MAT_LEAVES` (`BlockTags.LEAVES`)
- `3` = `MAT_WATER` (`FluidTags.WATER`)
- `4` = `MAT_EMISSIVE` (generic emissive / lava)
- `5` = `MAT_FOLIAGE` (non-occluding flowers, saplings, crops, grass, vines)
- `6` = `MAT_STAINED_GLASS` (`StainedGlassBlock`, `StainedGlassPaneBlock`, `TINTED_GLASS`)
- `7` = `MAT_TRANSLUCENT_GEL` (`ICE`, `FROSTED_ICE`, translucent gel)
- `8` = `MAT_ENTITY` (world entities tagged by `VkGpuDevice.buildMrtFragmentShader`)
- `9` = `MAT_SLIME` (`SLIME_BLOCK`)
- `10` = `MAT_HONEY` (`HONEY_BLOCK`)
- `11` = `MAT_EMISSIVE_WARM`
- `12` = `MAT_EMISSIVE_WARM_FOLIAGE`
- `13` = `MAT_EMISSIVE_CYAN`
- `14` = `MAT_EMISSIVE_PURPLE`

### `MrtGbuffer` layout (render-res, `VK_KHR_dynamic_rendering`)
- `gAlbedo` (`R8G8B8A8_UNORM`): `.rgb` = sRGB albedo × `vertexColor`, `.a` = alpha × `fadeFactor`.
- `gNormalMat[0/1]` (`R16G16B16A16_SFLOAT`, ping-ponged for `extract_reactive.comp` disocclusion wake):
  - `.rgb` = unit world normal `[-1, 1]`;
  - `.a` = **`float(materialId) + clamp(skyLightNorm, 0.0, 1.0) * (15.0 / 16.0)`** — `floor(nm.a + 0.001)` yields `matId` (`1..15`, `0` = particles), `fract(nm.a) * (16.0 / 15.0)` yields `skyLight ∈ [0, 1]`.
- `gMotion` (`R16G16_SFLOAT`, **`VK_IMAGE_USAGE_STORAGE_BIT` enabled when supported**): `currUV - prevUV` from unjittered clip coordinates; reprojection is `prevUV = currUV - gMotion.xy`. `volumetric_composite.comp` writes unjittered sky/cloud motion directly via `outMotion` (`rg16f`).
- `gEmissive` (`R16G16B16A16_SFLOAT`):
  - `.rgb` = texture-modulated linear HDR emission;
  - `.a` = `emissionStrength ∈ [0, 1]`.
- `gDepth` (`D32_SFLOAT`).

### 3D voxel volume (`128×128×128`) and sub-voxel AABB / water-tag packing
Files: `BuildTask.java`, `VoxelSectionData.java`, `VoxelBlockClassifier.java`, `VoxelWorldManager.java`, `voxel_upload_section.comp`, `voxel_supermask.comp`, `shaders/include/hybrid/voxel_geom.glsl`.
- The `128³` voxel window is toroidally anchored to `16×16×16` sections (`originSec = floorDiv(camBlock - 56, 16)`). At most `32` non-empty sections are uploaded per frame (`MAX_BATCH_SECTIONS = 128`).
- **Voxel types (`vtype`, bits `28..31`):**
  `0 = AIR`, `1 = SOLID`, `2 = LEAVES`, `3 = TRANSPARENT` (water, clear glass, grass/flowers without collision), `4 = EMISSIVE`, `5 = PARTIAL` (fences, snow, slabs, stairs, carpets, chests, doors), `6 = PARTIAL_EMISSIVE` (torches, wall torches, lanterns, candles, Nether portal, end rods, amethyst), `7 = COLORED_GLASS` (stained and tinted glass), `8 = PARTIAL_OCTANT` (`2×2×2` 8-bit octant occupancy mask for complex partial shapes such as stairs).
- **Zero-extra-VRAM packing in `uVoxelOccupancy` (`R32_UINT`):**
  - Color is read from `uVoxelAlbedoEmit` (`R8G8B8A8_UNORM`, linear RGB + `emission/15`).
  - For `vtype == 5`, `6`, or `8`: `occVal = (packed & 0xFF000000u) | (aabb24 & 0x00FFFFFFu)` (`1/16`-block quantized AABB with `FULL_AABB = 0x00FFF000`, or 8-bit octant mask for `vtype == 8`).
  - For `vtype == 3` (`TRANSPARENT`): `VoxelBlockClassifier` tags water as `FULL_AABB | 1`; `voxel_upload_section.comp` writes `occVal = (packed & 0xFF000000u) | (aabb24 & 1u)`; shaders test water via `isVoxelWaterOcc(occ)` in `voxel_geom.glsl`.
  - `Blocks.LIGHT` is classified as `vtype == 3u` with `em > 0`. Enclosed 6-neighbor lava voxels are culled during upload.
- **Explicit emitter overrides & fog profiles (`VoxelBlockClassifier`):**
  - **`71`** explicit entries in `EMISSIVE_COLOR_OVERRIDES` (including lava, glowstone, sea lantern, shroomlight, froglights, portals, candles, copper bulbs, sculk blocks, etc.).
  - **`29`** explicit entries in `FOG_PROFILES` (plus lava via `isLava` and candles via `AbstractCandleBlock`).
  - `Blocks.SNOW` / `SNOW_BLOCK` → `0xF2F6FC`; `Blocks.GRASS_BLOCK` blended `55%` toward dirt `0x79553A`.
- **`uVoxelSupermask` (`32³`, `4×4×4` bricks):**
  - `bits 0..8`: bitmask of present `vtype`s (`bit 0` = any non-air except `vtype == 3u`, `bit 8` = `VOXEL_TYPE_PARTIAL_OCTANT`); `bits 16..` (`nonAirCount << 16u`): count of non-empty voxels (`0..64`).

### `LightGrid` (`64×32×64` toroidal cells of `2×2×2` blocks, `8 MB` SSBO)
Files: `LightGridManager.java`, `light_grid_build.comp`.
- Covers `128×64×128` blocks; gathers up to `MAX_EMISSIVE_LIGHTS = 4096` sources in 2 rings (`< 40 m` first, then farther ones). `LightGridManager` distance-sorts `activeEmissiveSections` so Nether lava oceans do not starve nearby torches.
- **16 `uint`s (`64` bytes) per cell:** `cells[base + 0] = count (0..15)`, `cells[base + 1..15]` = indices of the top **15** lights (sorted by `power / (dist² + 0.5)`).
- Rebuilt only when an `FNV-1a` signature changes (cell position or emitter-section revisions); costs `0.00 ms` in static scenes.

---

## 4. Exact frame pipeline

1. **Camera matrices, jitter & entity tracking (`GameRendererMixin`, `HybridWorldRenderer`, `MovingEntityTracker`):**
   - `saveUnjitteredAndApplyJitter`: saves `currUnjitteredProj` and applies a 16-point Halton(2,3) sequence (`translateLocal(-(jx*2)/W, +(jy*2)/H, 0)`).
   - `MovingEntityTracker.update(...)`: tracks up to `32` moving entities near the camera.
   - `FrameLightingContext` collects frame dimensions, camera deltas, matrices, and `EnvironmentState` metadata once per frame.
2. **Updating `VoxelWorldManager` and `LightGridManager`:**
   - Dispatch `voxel_upload_section.comp` → `VkMemoryBarrier2` → `voxel_supermask.comp` → `SHADER_READ_ONLY`.
   - When the signature changes — dispatch `light_grid_build.comp` `(16, 8, 16)` → `VkMemoryBarrier2`.
3. **Pass 3 — 2-Cascade `ShadowMap` (`D16_UNORM`, `shadowSampler` = `CLAMP_TO_EDGE`/`NEAREST`, `atlasCutoutSampler` = `REPEAT`):**
   - **Near cascade:** `4096×4096` (default, `-Dvulkanmod.hybrid.shadowResolution` `[1024, 8192]`), `SHADOW_DISTANCE = 64.0`, asymmetric depth range **`SHADOW_Z_NEAR = -192.0` .. `SHADOW_Z_FAR = 112.0` (range `304`)**.
   - **Far cascade:** `2048×2048`, `FAR_DISTANCE = 256.0` (`FAR_Z_NEAR = -320.0`, `FAR_Z_FAR = 160.0`), amortized every 4th frame (`(farFrameCounter & 3) == 0` or `farCamOffset.lengthSquared() > 64.0f`).
   - **64-block snapped hysteresis anchor** (updated when `> 128 m` away), constant `up = (0, 0, 1)`, `smoothDayTime` driven by `System.nanoTime()`.
   - `SOLID` renders with depth-only **`shadow_terrain_solid.vsh`** and **`VRenderSystem.disableCull()`** (cave ceilings and interior walls cast shadows); `CUTOUT` uses backface culling (`shadow_terrain.fsh`). Entities and BlockEntities cast shadows via instanced **`shadow_proxy.vsh`**.
   - **Conditional `ColoredShadowMap` (`1024×1024`, `R8G8B8A8_UNORM`):** only runs if sections with `hasColoredGlass` exist within shadow range.
   - Dimension mode is resolved by **`EnvironmentState.getDimensionMode()`**, checking `Level.NETHER` / `hasCeiling()` and `Level.END` before `hasSkyLight()`.
4. **Pass 4 — `MrtGbuffer` (render-res `1720×720`):**
   - Vanilla `FrameGraphBuilder.execute(...)` renders `SOLID`, `CUTOUT`, `Entities`, `BlockEntities`, and the sky. **`TRANSLUCENT` is skipped** in `LevelRendererMixin.renderSectionLayer`.
5. **Pre-Window A (`ATMO_LUTS`) & Overlapped compute Windows A & B (`HybridWorldRenderer`, `AtmosphereManager`, `WeatherSimulationManager`, `DirectLightManager`, `GiManager`, `VolumetricManager`, `BlockFogManager`, `RtSpecularManager`, `SharcRadianceCache`):**
   - **Pre-Window A 1a (`ATMO_LUTS`):** `atmo_skyview.comp` (plus dirty-rebuilt `atmo_transmittance.comp` / `atmo_multiscat.comp` on turbidity/ground-albedo change), `weather_sim.comp` (full `256×256` dispatch avoids stale ping-pong quadrants), and `cloud_macro_update.comp` (`128×32×128` dispatch recomputing active `1/16` tile and forwarding others).
   - **Pre-Window A 1b (`ATMO_LUTS`):** `cloud_shadow_bsm.comp` (amortized `1/4`-tile `512²` `RGBA16F` Beer Shadow Map; `.r = frontDepthM`, `.g = totalOpticalDepth`, `.b = meanSigma`, **`.a = baseTransmittance` ∈ `[0.08, 1.0]`**; full rebuild on anchor move or `dot(sun, lastSun) < 0.998`), and `atmo_env_oct.comp` (leaves `skyCloudEnvLUT` in `GENERAL` so it piggybacks onto Window A's pre-barrier with `readInFragment = true` at zero extra barrier cost).
   - **Window A** (1 batched `VulkanImage.batchTransitionCompute` pre-barrier, no barriers between dispatches): `restir_di_temporal.comp`, `irc_update.comp`, `froxel_inject.comp`, `block_fog_volume_update.comp` (when active), `sharc_update.comp` (when RT+SHaRC active), `cloud_raymarch.comp` (optional `CLOUD_MARCH` timing), `atmo_aerial_lut.comp` (Overworld only), and `hiz_build_p1.comp` + `spec_tile_classify.comp` (when specular active). `ircVolume` stays in `GENERAL` so `irc_update` spans both windows.
   - **Window B** (1 batched barrier between A and B): `direct_lighting.comp`, `froxel_raymarch.comp`, `block_fog_march.comp` (when active), `cloud_temporal_resolve.comp` (optional `CLOUD_RESOLVE` timing), `sharc_resolve.comp` (when RT+SHaRC active), and `hiz_build_p2.comp` (when specular active), followed by a single post-Window B batched barrier with `readInFragment = true` for `ircVolume`, `froxelAccum`, `aerialPerspectiveLUT`, `outCloud`, `outCloudMeta`, and `skyCloudEnvLUT`.
   - `restir_di_temporal.comp` (`DirectLightParams = 448 B`, including `mat4 cloudShadowVP` @ `368` and `vec4 cloudShadowBounds` @ `432`): per `LightGrid` cell, temporal reuse `prevM <= 16.0`, using `prevUV = uv - motion + vec2(currJx - prevJx, currJy - prevJy) / vec2(size)`. Stores `resState[0/1/Tmp]` (**`R16G16B16A16_UINT`**, fixed-point `Q8.8` anchored to `lightGridOriginBlock - 64`, reprojected via `prevLightGridOriginDelta`), `resStats` (`R32G32_UINT`), and `distHistory` (`R32_SFLOAT`).
   - `direct_lighting.comp`: 2 spatial ReSTIR neighbours, 1 Voxel DDA ray (`96` steps) with `vec3 transmittance` (`startVoxel` skipped), **`5×5` tent PCF** (via 9 tiled `2×2` `textureGather` calls) for the near cascade, **`3×3` far PCF** (`sampleShadowFar3x3`) using `shadowVP_far` / `farShadowCamOffset`, and Beer Shadow Map transmittance attenuation. Outputs `blockIrradiance` + `sunIrradiance` (`B10G11R11_UFLOAT_PACK32`).
6. **Pass 6 — `GiManager` (`GiParams = 352 B`):**
   - `irc_update.comp` (`128³`, `8×8×4`, checkerboard `1/4` air voxels/frame): `ircVolume` (`R16G16B16A16_SFLOAT`) stores `vec4(0.0)` for solids and `vec4(rad, 1.0)` for air.
   - `diffuse_gi_dda.comp` (half-res → `giDiffuseHalf`, `B10G11R11_UFLOAT_PACK32`): reads `sunIrradiance`, `blockIrradiance`, `ircVolume`, and `skyCloudEnvLUT`; 2 stratified QMC rays, 6 SST steps + 64 Voxel DDA steps starting at **`t = 0.06`**, `sampleIrcAirOnly` at the hit point (plus SHaRC / RT fallback when enabled).
   - `gi_prefilter.comp`: `5×5` bilateral prefilter at half res → `giPrefilteredHalf` (`B10G11R11_UFLOAT_PACK32`).
   - *(Note: `specular_hybrid.comp`, `step1_test.comp`, and `cloud_halfres.comp` have been removed.)*
7. **Pass 7 — `SvgfDenoiserManager` (`PARAMS_BYTES = 128`, render-res) + `RtSpecularManager` (`PARAMS_BYTES = 384`, half-res):**
   - `svgf_temporal.comp`: bilateral GI upsample + sum with `directIrradiance` (demodulated SVGF), `5×5 stride-2` variance clamp using **`R32G32_SFLOAT` moments**.
   - `svgf_atrous.comp`: `3` iterations **`{1, 2, 5}`** through **1 unified compute pipeline** with 16 B push constant `ivec4(w, h, stepSize, 0)`, bindings `0..3`, and `shared f16vec4 sNormMat[100]`.
   - `rt_specular_half.comp` → `specular_denoise.comp` (when active): Hi-Z SSR with hardware-RT or voxel DDA fallback + temporal variance denoising (`specularRawHalf`, `specularHistory[0/1]`, `specularMoments[0/1]`).
8. **Pass 8 — `VolumetricManager` (`PARAMS_BYTES = 544`) + `AtmosphereManager` (`512 B`) + `WeatherSimulationManager` (`176 B`) + `BlockFogManager`:**
   - **Volumetric clouds (split Window A/B, replacing `cloud_halfres.comp`):** `cloud_raymarch.comp` writes `cloudRawCurr` (`RGBA16F`) and `cloudAuxCurr` (`RG16F`); `cloud_temporal_resolve.comp` writes `cloudHistory[0/1]` (`RGBA16F`) and `cloudMeta[0/1]` (`RGBA16F`). Targets scale dynamically with `HybridConfig.CloudQuality` (`PERFORMANCE`: `1/4`, `40` steps; `BALANCED`: `1/2` checker, `56` steps; `HIGH`: `1/1` checker, `64` steps).
   - `froxel_inject.comp` + `froxel_raymarch.comp`: **`128×64×64`** froxel grid (`FROXEL_NEAR = 0.5`, `FROXEL_FAR = 320.0`), quadratic depth, sun shadow + far cascade + BSM + voxel/RT fallback, ambient sky haze via `skyCloudEnvLUT`, underwater density `0.020`. No `LightGrid` scattering (moved to `BlockFogManager`).
   - **`BlockFogManager`:**
     - `block_fog_volume_update.comp`: `128×64×128` cells of `0.5` blocks (`±32` XZ, `±16` Y) in **`B10G11R11_UFLOAT_PACK32`** (`GENERAL`) + `R32_UINT` metadata image, updating `1/16` of world cells/frame in place using deterministic top-4 `LightGrid` emitters, `R3` sub-cell jitter, EMA `0.25`, and `tanh` compression.
     - `block_fog_march.comp` (half res → `BlockFogManager.halfFog`, `R16G16B16A16_SFLOAT` with `.a = tEnd`): deterministic `16`-step midpoint quadrature up to `min(sceneDepth, 32)` blocks, `BLOCK_FOG_CALIBRATION = 40.0` in air, underwater **`UNDERWATER_CALIBRATION = 0.85`** (with underwater god-rays stopped cleanly at the water surface).
     - `-Dvulkanmod.hybrid.blockFog=false` skips both passes and contributes zero.
   - `volumetric_composite.comp`: combines opaque `hdrColor` (Overworld `ambientIrr = 0.005`, isolated Nether/End floors via `dimMode`), applies Hillaire `skyViewLUT` / `lunarMap2D` / clouds / gated `aerialPerspectiveLUT` / `skyCloudEnvLUT` sheen, froxel fog + depth-aware `2×2` upsampled block fog, **writes `depthR32f` directly** (replacing the deleted `depth_to_r32f.comp`), **writes unjittered sky/cloud `gMotion`**, and writes **FSR3 reactive alpha** (`0.55` for `matId == 8u`, `0.0` for static opaque) to `hdrColor.a`.
9. **Pass 9 — `TranslucentPassManager` (`renderWidth × renderHeight`, onto `hdrColor`):**
   - Snapshots `hdrColor → hdrOpaqueBg` (no `depthOpaqueCopy`).
   - Renders `TerrainRenderType.TRANSLUCENT` in a **single pass using dual-source blending** (`VK_BLEND_FACTOR_ONE`, `VK_BLEND_FACTOR_SRC1_COLOR`, writing HDR rgb + reactive alpha in `outHdrAdd.a`) with `depthTest = LEQUAL`, `depthWrite = false`.
   - Binds **`VTextureSelector` slots `0..14`** (ceiling `VTextureSelector.SIZE = 16`): `1=hdrOpaqueBg`, `2=gDepth`, `3=shadowDepth`, `4=coloredShadow`, `5=ircVolume`, `6=froxelAccum`, `7=cloudShapeNoise3D`, `8=uVoxelOccupancy`, `9=blockFogHalf`, `10=uVoxelAlbedoEmit`, `11=blockFogVolume`, `12=skyCloudEnvLUT`, `13=aerialPerspectiveLUT`, `14=beerShadowMap`.
   - `terrain_translucent.fsh` imports modularized headers `translucent_water_waves.glsl` and `translucent_water_optics.glsl`.
   - `TranslucentUB` carries `TranslucentSunDir4.w` (`isUnderwater`), `TranslucentRenderSize4.w` (`eyeSkyLight`), `TranslucentEnvFog4`, `TranslucentEnvMeta4`, `TranslucentBlockFog4` (`xyz = blockFogAnchor`, `w = calibration`), and `TranslucentTlasOffset4`.
10. **Pass 10 — `UpscalerManager.upscale` (`1720×720 → 3440×1440`):**
    - `extract_reactive.comp`: outputs `R8_UNORM` reactive mask from `hdrColor.a`, boosting `matId == 8u` to `0.65` and disoccluded entity wakes (where `prevNormalMat` had `matId == 8u` in a `+` neighborhood) to `0.88`.
    - `FSR3` (default, `libvulkanmod_upscaler.so`): consumes `depthR32f` produced by `volumetric_composite.comp`.
    - `DLSS` (optional external `dlopen` plugin `libvulkanmod_dlss_plugin.so`): dispatches NGX in `GENERAL` layout.
    - `NONE` / fallback: `upscale_fallback.comp` (bilinear, uses `UpscalerManager.PARAMS_BYTES = 48`).
11. **Pass 10b — `RainParticleManager` (`PARAMS_BYTES = 608`, post-upscale onto `upscaledHdr`):**
    - `RAIN_SIM`: `rain_sim.comp` simulates up to `32,768` rain drops across 3 LOD shells + `4,096` ring-buffered splashes + `144 KB` world-space ripple grid against a `128×128` precipitation heightmap + `uVoxelOccupancy`, writing four `VkDrawIndirectCommand` structs. Uses `WeatherSimulationManager` wind/storm state when active.
    - `RAIN_RENDER`: single depthless dynamic rendering pass with four vertexless indirect draws (`rain_streak`, `rain_splash_drop`, `rain_splash_jet`, `rain_splash_sub`) using jitter-aligned `gDepth` visibility.
12. **Pass 11 — `PostProcessManager` (`PARAMS_BYTES = 48`):**
    - **5-pass Bloom** (`bloomMip0..2` downsample + `bloomUp1..0` tent upsample on `B10G11R11_UFLOAT_PACK32`) via **2 unified pipelines** (`bloom_downsample.comp`, `bloom_upsample.comp`).
    - `exposure_adapt.comp`: FPS-independent EMA into GPU-owned `exposureStateBuffer` (reset only via `pendingExposureReset`, never CPU-written in flight). Overworld `maxExp = mix(1.30, 2.35, isDay)`, Nether `1.65`, End `1.80`.
    - **`tonemap_present.fsh`** (fullscreen fragment shader directly to the Swapchain, replacing the deleted `tonemap.comp` / `ldrDisplay`): `hdr + bloom * 0.11` → `clamp(exp, 0.75, 2.35) * 1.15` → **AgX** → handles SRGB swapchains via `swapchainFlags.x`.
13. **Pass 12 — native HUD / Debug:** drawn directly over the Swapchain at `3440×1440`.

---

## 5. MRT wrapper for Entities / BlockEntities / Particles (`VkGpuDevice`, `GraphicsPipeline`)

Vanilla MC 1.21.11 shaders declare a single `out vec4 fragColor;` and have no MRT outputs.

### Implementation (`VkGpuDevice.java`)
1. When compiling any eligible vanilla `RenderPipeline`:
   - **Base module (`fragShaderModule`):** patched via `injectHybridCamKeepAlive` so the `HYBRID_ENTITY_CAM_UBO` layout matches the MRT module. Used when `targetSignature == 0` (GUI, menus, inventory).
   - **MRT module (`mrtFragShaderModule`):** generated by `buildMrtFragmentShader` (for `state.targetSignature == 1`):
     - Upgrades `#version 330 → 450`, includes `HYBRID_ENTITY_CAM_UBO`, disables vanilla lightmap shading and fog.
     - Computes geometric triangle normals from `normalize(cross(dFdx(_camRel), dFdy(_camRel)))` (**hoisted before any `discard`**).
     - Fills all 4 MRT outputs (`_mrtAlbedo`, `_mrtNormalMat` with `matId = 1u`, `4u`, `8u` for entities, or `0u` for particles, `_mrtMotion`, `_mrtEmissive`). Blended MRT passes force `writeExtraMrt = false` and `depthWriteEnable(false)`.

### Known limitations
- **Flat per-triangle normals:** `dFdx`/`dFdy` cannot preserve smooth normals or normal maps; subpixel triangles fall back to `(0, 1, 0)`.
- **Entity motion mitigation:** `MovingEntityTracker` tracks up to 32 nearby entities and `volumetric_composite.comp` / `extract_reactive.comp` mark entities (`0.55`/`0.65`) and disoccluded wakes (`0.88`) reactive for FSR 3.
- **Fragility of string substitution across Minecraft updates:** relies on vanilla GLSL signatures (`"out vec4 fragColor;"`, `"color *= lightMapColor;"`, `"#version 330"`, `void main() {`, `apply_fog(...)`).

---

## 6. Native upscaler `native/upscaler/` (pure-FOSS FSR 3.1.4 core + optional DLSS dynamic plugin)

Files: `native/upscaler/CMakeLists.txt`, `cmake/ffx_sc_wrapper.py`, `src/{upscaler_jni,fsr3_backend,dlss_backend,dlss_plugin,ffx_provider_minimal}.{cpp,hpp}`, `src/dlss_plugin_api.h`, `src/upscaler_types.hpp`, `src/volk_loader_util.hpp`, `NativeUpscaler.java`, `UpscalerManager.java`.

- **Core library (`libvulkanmod_upscaler.so` on Linux x64 / `vulkanmod_upscaler.dll` on Windows x64):** Pure FOSS (AMD FidelityFX FSR 3.1.4 + `volk`, LGPL-3.0 + MIT). Conditionally bundled into the mod JAR under `natives/linux-x64/` and `natives/windows-x64/` when built; extracted with SHA-256 content caching to `<gameDir>/cache/vulkanmod/natives/<platform>/` to avoid Windows DLL file-locking issues. Override via `-Dvulkanmod.hybrid.nativeLibPath=<path>`.
- **Optional DLSS plugin (`libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll`):** Built only with `-DVULKANMOD_BUILD_DLSS_PLUGIN=ON` and **never** bundled in the JAR. Loaded via `dlopen` (Linux) or `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)` (Windows) when `upscaler=dlss`. Plugin path & runtime library directory (`libnvidia-ngx-dlss.so*` / `nvngx_dlss.dll`) are resolved in order: CLI `-D` → `vulkanmod_settings.json` → env vars (`VULKANMOD_DLSS_PLUGIN_PATH` / `VULKANMOD_DLSS_LIB_DIR`) → auto-discovery in `config/vulkanmod/dlss/`, `config/vulkanmod/`, `mods/`, `natives/`. Plugin ABI version: `VKMOD_DLSS_PLUGIN_ABI_VERSION = 2u` with `struct_size` validation.

### Commands to build the native libraries

**Linux x86_64:**
```bash
# Pure-FOSS FSR 3.1.4 core
cmake -S native/upscaler -B native/upscaler/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build native/upscaler/build

# Optional external DLSS plugin (requires your own NVIDIA DLSS SDK)
cmake -S native/upscaler -B native/upscaler/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DVULKANMOD_BUILD_DLSS_PLUGIN=ON
cmake --build native/upscaler/build
```

**Windows x86_64 (MSVC, from `x64 Native Tools Command Prompt for VS 2022`):**
```bat
REM Pure-FOSS FSR 3.1.4 core (auto-fetches volk + FidelityFX-SDK v1.1.4)
cmake -S native/upscaler -B native/upscaler/build-win64 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DVULKANMOD_FETCH_DEPS=ON
cmake --build native/upscaler/build-win64

REM Optional external DLSS plugin (links nvsdk_ngx_s.lib with matching /MT runtime)
cmake -S native/upscaler -B native/upscaler/build-win64 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DVULKANMOD_FETCH_DEPS=ON ^
  -DVULKANMOD_BUILD_DLSS_PLUGIN=ON -DVULKANMOD_DLSS_DIR=C:\path\to\DLSS
cmake --build native/upscaler/build-win64
```
On Windows, copy both `vulkanmod_dlss_plugin.dll` and `nvngx_dlss.dll` (from `DLSS\lib\Windows_x86_64\rel\`) into `.minecraft\config\vulkanmod\dlss\`.

### Key notes and pitfalls
1. **4 MiB large-stack worker for DLSS (`dlss_backend.cpp`, `runOnLargeStack`):** NGX calls overflow the default 1 MiB thread stack; a dedicated 4 MiB worker thread (`pthread_create` on Linux, `CreateThread` with `STACK_SIZE_PARAM_IS_A_RESERVATION` on Windows) runs init/create/resize/destroy calls.
2. **DLSS presets (`v310.9.16`):** `Preset C = 3` is selected for `"auto"` when `libnvidia-ngx-dlss.so.3.*` (Linux) or `nvngx_dlss.dll` with file version `3.x` where `x < 10` (Windows `GetFileVersionInfoW`) is found (else `E`), with fallback to `Default`.
3. **CMake shader compiler (`FidelityFX_SC`):** On Linux, `ffx_sc_wrapper.py` groups repeated `-DKEY=VAL` defines as `-DKEY={v1,v2,...}` for `FidelityFX_SC`. On Windows, `CMakeLists.txt` invokes `FidelityFX_SC.exe` directly.
4. **Vulkan format and layout contracts:**
   - **FSR 3** reads `depthR32f` (`R32_SFLOAT`, written directly by `volumetric_composite.comp`) and `reactiveMask` (`R8_UNORM`, written by `extract_reactive.comp`) in `SHADER_READ_ONLY_OPTIMAL`.
   - **DLSS** requires `hdrColor`, `gDepth`, `gMotion`, and `output` in `VK_IMAGE_LAYOUT_GENERAL`; `UpscalerManager` manually syncs `setCurrentLayout(GENERAL)` after dispatch.
   - **Infinite far plane & jitter:** passes `cameraNear = 0.05f`, `cameraFar = Float.MAX_VALUE`, `mvScale = (-renderWidth, -renderHeight)`, `jitter = (-currJitterX, -currJitterY)`.

---

## 7. Critical math invariants, optimizations and known nuances

1. **Vulkan viewport inverted along Y (`y = height, height = -height`):**
   - `ndc → uv`: `vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)`
   - `uv → ndc`: `vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0)`
   - Verified temporal jitter UV delta sign: `prevUV = uv - motion + vec2(currJx - prevJx, currJy - prevJy) / vec2(size)`.
2. **Infinite far plane (`GameRendererMixin`):**
   - `@Redirect` only overrides `getDepthFar()` **inside `getProjectionMatrix`**; `getDepthFar()` itself stays finite.
   - Sky ray reconstruction must sample **`z = 0.0` and `z = 0.5`**, never `z = 1.0` (`w == 0 → NaN`).
3. **Shadow stability and cave isolation (`ShadowMap.java`, `EnvironmentState.java`):**
   - `smoothDayTime` advances via `System.nanoTime()` (decoupled from 20 Hz `partialTick`).
   - **64-block snapped hysteresis anchor** (updated when `> 128 m` away) eliminates float32 drift.
   - **`disableCull()`** on `SOLID` (depth-only `shadow_terrain_solid.vsh`) is required for self-shadowing cave ceilings and interior walls.
   - **Depth bias** scales with **`SHADOW_Z_RANGE = 304`** (`-192..112`); recalculate bias in `direct_lighting.comp` and `evalSunShadowFast` if changed.
4. **IRC and Diffuse GI cleanliness:**
   - Solid blocks in IRC store `alpha = 0.0` (`sampleIrcAirOnly` divides by `ircVal.a`) — prevents 1-block wall leaks.
   - `Diffuse GI DDA` starts at **`t = 0.06`**, not at the end of SST (`1.45`).
   - `traceVoxelVisibility` skips `vCoord == startVoxel`.
5. **Float32 precision errors far from spawn:** water waves and cloud noise are wrapped relative to `camPos mod 64.0` / `mod 1024.0`.
6. **Resolved debug-view bug:** `gbuffer_debug.fsh:sampleLightGridCount` uses stride `cells[cellFlat * 16u]`.
7. **Porting checklist for Minecraft `26.1.2`:**
   - Adapt mixins (`LevelRendererMixin`, `GameRendererMixin`, `WindowMixin`, `DebugEntrySystemSpecsM`) and `BuildTask` / `WorldRenderer` / `FogType`.
   - Verify `VkGpuDevice.buildMrtFragmentShader` against updated vanilla GLSL.

---

## 8. Verification and benchmark reproduction commands

Canonical parameter block sizes (`shaders/include/hybrid/params.glsl` ↔ Java `PARAMS_BYTES`):
- `DirectLightManager.PARAMS_BYTES = 448` (`mat4 cloudShadowVP` @ `368`, `vec4 cloudShadowBounds` @ `432`)
- `GiManager.PARAMS_BYTES = 352`
- `VolumetricManager.PARAMS_BYTES = 544`
- `SvgfDenoiserManager.PARAMS_BYTES = 128`
- `PostProcessManager.PARAMS_BYTES = 48` / `UpscalerManager.PARAMS_BYTES = 48`
- `RtSpecularManager.PARAMS_BYTES = 384`
- `SharcRadianceCache.PARAMS_BYTES = 256`
- `RainParticleManager.PARAMS_BYTES = 608`
- `AtmosphereManager.PARAMS_BYTES = 512`
- `WeatherSimulationManager.PARAMS_BYTES = 176`

All commands are run from the repository root (`VulkanMod`):

```bash
# 1. Validate all 63 hybrid GLSL shaders (41 .comp, 11 .vsh, 11 .fsh; + 16 headers in include/hybrid/; 0 errors, no stray .spv)
for f in src/main/resources/assets/vulkanmod/shaders/hybrid/*.{comp,vsh,fsh}; do
  case "$f" in
    *.comp) stage=comp ;;
    *.vsh)  stage=vert ;;
    *.fsh)  stage=frag ;;
  esac
  glslangValidator -V --target-env vulkan1.2 -S "$stage" \
    -Isrc/main/resources/assets/vulkanmod/shaders/include \
    -o /dev/null "$f" || exit 1
done

# 2. Build the mod & run all 9 JUnit 5 test classes
#    (CelestialStateTest, GpuPassProfilerMathTest, HybridConfigTest, ParamWriterTest,
#     RainPhysicsTest, RtTransformMathTest, ShaderContractTest, VoxelSectionDataTest, WeatherPhysicsTest)
./gradlew --console=plain build

# 3. Run with Vulkan Validation Layers (e.g. showcase or cave_far scene)
./gradlew --console=plain runClient \
  -Dvulkanmod.validation=true \
  -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 \
  -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=showcase \
  -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/verify_showcase.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=180 \
  -Dvulkanmod.hybrid.autoQuit=true

# 4. Measure FPS at 3440x1440 (FSR 3.1.4, validation off) for a given scene
# Available benchScene values (29):
#   Original (14):  showcase, underwater, cave_far, cave_leak, cave, partial, sunroom, hall,
#                   night, forest, day, nether, end, death_respawn
#   Rain (5):       rain_normal, rain_heavy, rain_storm, rain_shelter, rain_motion
#   Sky/Cloud (10): sky_clear, cloud_partly, cloud_overcast, cloud_cb_anvil,
#                   weather_thunderstorm, sky_sunset_after_rain, night_full_moon,
#                   night_crescent_clouds, cloud_fast_wind, cloud_flythrough
# To override time of day add: -Dvulkanmod.hybrid.testDayTime=1000 (or 6000 / 11400 / 12000 / 18000)
./gradlew --console=plain runClient \
  -Dvulkanmod.validation=false \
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
