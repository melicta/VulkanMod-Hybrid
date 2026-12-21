# VulkanMod Hybrid Path Tracer — Full Technical Documentation for Developers and AI Agents

> **Purpose of this document:** an exhaustive architecture and low-level reference for the hybrid path tracer built on a `VulkanMod` fork (Minecraft `1.21.11`, branch `hybrid-path-tracer`). It is written so that an agent with zero prior context can immediately understand every pass, buffer format, bit packing, workaround for Mojang/Vulkan/NGX limitations, pitfalls, and verification commands.
>
> **Current status (pre-release, `HEAD = b6f8aa2`):** Implemented on Minecraft `1.21.11` with `Options -> Path Tracing` UI backed by `Config`/`vulkanmod_settings.json`, pure-FOSS FSR 3.1.4 core upscaler (`libvulkanmod_upscaler.so`) with optional external DLSS `dlopen` plugin (`libvulkanmod_dlss_plugin.so`), overlapped compute Windows A/B, single-pass dual-source translucent blending + `R8_UNORM` FSR reactive mask, `2×2×2` partial octant voxel mask (`vtype = 8`), disk-backed `PIPELINE_CACHE`, and Overworld/Nether/End dimension support. The `gbuffer_debug.fsh` LightGrid stride bug (`8u` -> `16u`) is fixed. For a concise agent guardrail checklist (format contracts, occupied UBO slots, overlap invariants, and pitfalls), see [AGENTS.md](AGENTS.md).

---

## 1. Overview, repository layout and invariants

### Targets and hardware profile
- **Target:** `70+ FPS` at `3440×1440` on an NVIDIA RTX 2070 Super (without using `VK_KHR_ray_tracing_pipeline` / RT cores).
- **Render pipeline:** rasterized G-Buffer at reduced resolution (`RENDER_SCALE = 0.5`, i.e. `1720×720` for `3440×1440`) + `4096×4096` shadow map + `128³` toroidal voxel grid (including `2×2×2` octant masks `vtype = 8`) + `LightGrid` (`15` lights/cell) + overlapped compute **Windows A/B** (`ReSTIR DI`, `3D IRC`, `Froxel` inject/raymarch, `BlockFogManager`, `NUBIS` clouds) + half-res `Diffuse GI DDA` + `SVGF` + single-pass dual-source blended Forward-Lit `Translucent` pass + `R8_UNORM` reactive mask + a single temporal upscale (pure-FOSS `FSR 3.1.4` core by default, optional separate `dlopen` `DLSS 3` plugin) + `Bloom` + `AgX Tonemap` + native HUD at `3440×1440`. Includes Overworld, Nether, and End dimension support, disk-backed `PIPELINE_CACHE`, and an in-game `Options -> Path Tracing` UI.

### Git branches and directory boundaries
- **Working repository:** this `VulkanMod` fork.
  - Upstream: `origin -> https://github.com/xCollateral/VulkanMod.git` (branch `dev`, base commit `087ef24`).
  - Hybrid development: branch `hybrid-path-tracer` (`75c7c07` → `b6f8aa2`, 78 commits).
  - `.gitignore` excludes `native/upscaler/build*/`, `hybrid_ngx_cache/`, and `cache/`. When `native/upscaler/build/libvulkanmod_upscaler.so` exists, `build.gradle` conditionally bundles it under `natives/linux-x64/` inside the mod JAR (never `libvulkanmod_dlss_plugin.so`).
  - `native/upscaler/third_party/vulkan-headers` is pinned as a gitlink (`160000`) to `KhronosGroup/Vulkan-Headers` (see `.gitmodules`).
- **DO NOT MODIFY:** the sibling `Radiante/` checkout — it is **read-only** and used by `native/upscaler/CMakeLists.txt` as the source of external SDKs (`FidelityFX-SDK`, `volk`, `DLSS`).

### Build, JDK and CLI flag forwarding
- **Toolchain:** Fabric Loom `1.14-SNAPSHOT`, Minecraft `1.21.11`, Mojang official mappings, Fabric Loader `0.18.4`, Fabric API `0.140.0+1.21.11`, Java `21` (`options.release = 21`), LWJGL `3.3.3` (`vulkan`, `vma`, `shaderc`, `spvc`), JOML `1.10.4`, Gradle `9.2.1`.
- **Required JDK for Gradle:** a JDK 21 or newer (the development setup used a JDK 25 install via `JAVA_HOME`).
- **Propagating `-Dvulkanmod.*` flags (`build.gradle:82-89`):** every Gradle system property starting with `vulkanmod.` is automatically forwarded to all `JavaExec` tasks (including `./gradlew runClient`).

### Complete list of CLI flags (`HybridConfig`, `Vulkan`)
| Flag | Default | Purpose |
| --- | --- | --- |
| `-Dvulkanmod.hybrid=true` | `false` | Enables the hybrid renderer (without the flag you get stock VulkanMod) |
| `-Dvulkanmod.validation=true` | `false` | Enables Vulkan Validation Layers (`Vulkan.ENABLE_VALIDATION_LAYERS`) |
| `-Dvulkanmod.hybrid.scale=<f>` | `0.5` | Render scale `[0.25, 1.0]` (`0.5` = `1720×720` at `3440×1440`) |
| `-Dvulkanmod.hybrid.upscaler=<m>` | `fsr3` | `fsr3`, `dlss` (`dlss3`), `none` (`off`/`bilinear`) |
| `-Dvulkanmod.hybrid.dlssPreset=<p>` | `auto` | `auto`, `c`, `e`, `f`, `j`, `k` |
| `-Dvulkanmod.hybrid.dlssLibDir=<path>` | `""` | Extra search path for `libnvidia-ngx-dlss.so*` |
| `-Dvulkanmod.hybrid.dlssPluginPath=<path>` | `""` | Path to optional externally built `libvulkanmod_dlss_plugin.so` (`-DVULKANMOD_BUILD_DLSS_PLUGIN=ON`) |
| `-Dvulkanmod.hybrid.nativeLibPath=<path>` | `""` | Explicit path to the pure-FOSS `libvulkanmod_upscaler.so` |
| `-Dvulkanmod.hybrid.ngxDebugLogging=true` | `false` | Enables verbose NVIDIA NGX debug logging in the optional DLSS plugin |
| `-Dvulkanmod.hybrid.sharpness=<f>` | `0.2` | Upscaler sharpness `[0.0, 1.0]` |
| `-Dvulkanmod.hybrid.jitter=<bool>` | `upscaler != none` | Halton(2,3) subpixel projection jitter |
| `-Dvulkanmod.hybrid.blockFog=<bool>` | `true` | World-anchored near-field block-light volumetric field (`BlockFogManager`); `false` skips both block-fog passes and contributes zero |
| `-Dvulkanmod.hybrid.blockFogCalibration=<f>` | `40.0` | Global calibration scalar for block-fog in-scatter radiance (`[0, 1024]`) |
| `-Dvulkanmod.hybrid.debugView=<v>` | `lit` | `lit(0)`, `quad(1)`, `albedo(2)`, `normal(3)`, `motion(4)`, `emissive(5)`, `shadow(6)`, `voxel(7)`, `gi(8)`, `sun(9)` |
| `-Dvulkanmod.hybrid.testWindowSize=WxH` | unset | Forces a borderless window of the requested size (e.g. `3440x1440`) |
| `-Dvulkanmod.hybrid.benchScene=<s>` | `""` | Auto-builds a test scene (`HybridBenchmarkHelper`) + disables VSync + raises the FPS cap to `>= 260` |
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
- **Conditional extensions and features when `HybridConfig.ENABLED`:**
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
- **`transitionLayout2(...)`:** layout transitions via `VkImageMemoryBarrier2KHR` + `vkCmdPipelineBarrier2KHR` (`KHRSynchronization2`), updating `this.currentLayout` automatically.
- **Pitfall:** `ImageUploadHelper` inside `VulkanImage.transitionImageLayout(...)` checks `getBoundRenderPass() != null || isMrtBound()`. And after calling the native `NativeUpscaler.dispatch(...)`, Java's `currentLayout` tracker does not know about the transitions performed inside FFX/NGX — so `UpscalerManager` explicitly calls `setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL)` before transitioning back to `SHADER_READ_ONLY_OPTIMAL`.

### `Pipeline`, `ComputePipeline`, `GraphicsPipeline`, `PipelineState`, `DescriptorSets`
- **`PipelineState.targetSignature`:** the `VkPipeline` cache key includes the render target signature:
  - `0` — regular Swapchain / `MainPass` (or GUI);
  - `1` — `MrtGbuffer` (`4` color attachments + `D32_SFLOAT`);
  - `2` — `ShadowMap` (`0` color attachments + `D32_SFLOAT`, or `ColoredShadowMap` with `explicitMrt`).
- **`Pipeline` (`PIPELINE_CACHE`):** disk-backed `VkPipelineCache` shared across `GraphicsPipeline` and `ComputePipeline` to speed up subsequent launches.
- **`GraphicsPipeline`:** supports `explicitMrt` (`colorAttachmentFormats`, `depthAttachmentFormat`), `mrtFragShaderModule` for world entities when `targetSignature == 1`, dual-source color blending (`VK_BLEND_FACTOR_SRC1_COLOR`), and a `VK_FORMAT_R32_UINT` vertex attribute (`GENERIC UINT x1`) for `ELEMENT_PACKED_ATTR`.
- **`ComputePipeline` & `StorageBuffer` / `StorageBufferDescriptor`:** unified builder for compute pipelines (`.comp` → SPIR-V via `SpirvCompiler` / Shaderc `VK12`), sorts descriptors by binding, supports `StorageBuffer`, `StorageImage`, `CombinedImageSampler`, `UBO`, `PushConstants`.
- **`GpuPassProfiler`:** 13 timestamp passes (`FRAME_TOTAL`, `GBUFFER`, `SHADOW_MAP`, `VOXEL_UPLOAD`, `LIGHT_GRID`, `DIRECT_LIGHT`, `IRC_UPDATE`, `DIFFUSE_GI`, `SVGF_DENOISE`, `CLOUDS_FOG`, `BLOCK_FOG`, `UPSCALER`, `TONEMAP_HUD` → `26` queries per in-flight frame). Reads `vkGetQueryPoolResults` **without `VK_QUERY_RESULT_WAIT_BIT`**, accumulates up to `4096` wall-frame samples to compute `FPS_avg`, `1% low` (`p99`), and the `F3` line (`DebugEntrySystemSpecsM`).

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
| `16..19` | `PackedAttr` | `UINT32` | `0..23`: normal `Snorm8×3`; `24..27`: `materialId (1..7)`; `28..31`: `lightEmission (0..15)` |

**Material identifiers (`HybridConfig.MAT_*`, `TerrainBuilder.classifyBlockGeometryAttributes(BlockState)` / `classifyFluidAttributes(FluidState)` backed by flat `BlockState`/`FluidState` caches with epoch invalidation):**
- `1` = `MAT_SOLID` (regular opaque and partial blocks)
- `2` = `MAT_LEAVES` (`BlockTags.LEAVES`)
- `3` = `MAT_WATER` (`FluidTags.WATER`)
- `4` = `MAT_EMISSIVE` (`lightEmission > 0` or lava; for `FRAPI` emissive quads `BlockRenderer.endRenderQuad` temporarily forces `0xF4`, then restores it)
- `5` = `MAT_FOLIAGE` (non-occluding flowers, saplings, crops, grass, vines)
- `6` = `MAT_STAINED_GLASS` (`StainedGlassBlock`, `StainedGlassPaneBlock`, `TINTED_GLASS`)
- `7` = `MAT_TRANSLUCENT_GEL` (`ICE`, `FROSTED_ICE`, `SLIME_BLOCK`, `HONEY_BLOCK`)

### `MrtGbuffer` layout (render-res, `VK_KHR_dynamic_rendering`)
- `gAlbedo` (`R8G8B8A8_UNORM`): `.rgb` = sRGB albedo × `vertexColor`, `.a` = alpha × `fadeFactor`.
- `gNormalMat` (`R16G16B16A16_SFLOAT`):
  - `.rgb` = unit world normal `[-1, 1]`;
  - `.a` = **`float(materialId) + clamp(skyLightNorm, 0.0, 1.0) * (15.0 / 16.0)`** — `floor(nm.a + 0.001)` yields `matId`, `fract(nm.a) * (16.0 / 15.0)` yields `skyLight ∈ [0, 1]`.
- `gMotion` (`R16G16_SFLOAT`): `currUV - prevUV` from unjittered clip coordinates; reprojection is `prevUV = currUV - gMotion.xy`.
- `gEmissive` (`R16G16B16A16_SFLOAT`):
  - `.rgb` = `albedoLin * (emissionStrength * (0.70 + 1.15 * albedoLuma) * 1.90)` where `albedoLin = pow(max(albedo.rgb, 0), 2.2)` (texture-modulated linear HDR emission that does not blow out detail);
  - `.a` = `emissionStrength ∈ [0, 1]`.
- `gDepth` (`D32_SFLOAT`).

### 3D voxel volume (`128×128×128`) and sub-voxel AABB trick
Files: `BuildTask.java`, `VoxelSectionData.java`, `VoxelBlockClassifier.java`, `VoxelWorldManager.java`, `voxel_upload_section.comp`, `voxel_supermask.comp`.
- The `128³` voxel window is toroidally anchored to `16×16×16` sections (`originSec = floorDiv(camBlock - 56, 16)`). At most `32` non-empty sections are uploaded per frame (`MAX_BATCH_SECTIONS = 128`).
- **Voxel types (`vtype`, bits `28..31`):**
  `0 = AIR`, `1 = SOLID`, `2 = LEAVES`, `3 = TRANSPARENT` (water, clear glass, grass/flowers without collision), `4 = EMISSIVE`, `5 = PARTIAL` (fences, snow, slabs, stairs, carpets, chests, doors), `6 = PARTIAL_EMISSIVE` (torches, wall torches, lanterns, candles, Nether portal, end rods, amethyst), `7 = COLORED_GLASS` (stained and tinted glass), `8 = PARTIAL_OCTANT` (`VoxelSectionData.VOXEL_TYPE_PARTIAL_OCTANT`: compact `2×2×2` 8-bit octant occupancy mask for complex partial shapes such as stairs).
- **Zero-extra-VRAM trick for non-full blocks:**
  - The color of every voxel is read from `uVoxelAlbedoEmit` (`R8G8B8A8_UNORM`, linear RGB + `emission/15`), so bits `0..23` of `uVoxelOccupancy` (`R32_UINT`) are never read for full blocks.
  - For `vtype == 5` or `6`, the CPU (`VoxelBlockClassifier`) computes `state.getShape(region, pos).bounds()` and quantizes the `AABB` to exactly **`1/16` block** (`[minX, minY, minZ, maxX-1, maxY-1, maxZ-1]`, `4` bits per component = `24` bits, `FULL_AABB = 0x00FFF000`); `voxel_upload_section.comp` writes:
    - into `uVoxelAlbedoEmit` (`rgba8` / `R8G8B8A8_UNORM`) — linear RGB + `emission / 15.0`;
    - into `uVoxelOccupancy` — `(packed & 0xFF000000u) | (aabb24 & 0x00FFFFFFu)`.
  - `Blocks.LIGHT` is classified as `vtype == 3u` with `em > 0` (accepted in `VoxelBlockClassifier` and `restir_di_temporal.comp`). Enclosed 6-neighbor lava voxels are culled during upload.
  - Voxel tracers (`direct_lighting`, `diffuse_gi_dda`, `irc_update`, `specular_hybrid`) run a fast slab test `intersectSubVoxelAabb` only when hitting `vtype == 5` (or `6` for the GI bounce), with no extra memory reads.
- **Sub-voxel flame coordinates (`packedEmissives`):**
  - In the `meta` word (`int`), bits `16..28` store the `(subX, subY, subZ)` offset and the `hasSub` flag (`fx/fz ∈ [0.18, 0.82]`, `fy = minY + (maxY - minY) * 0.68`). `LightGridManager` places `EmissiveLight.posAndRadius.xyz` exactly at the center of the flame/lamp.
- **Explicit emitter colors and forest balancing (`VoxelBlockClassifier`):**
  - `41` explicit overrides in `EMISSIVE_COLOR_OVERRIDES`, including `Blocks.NETHER_PORTAL = 0xB828FF`, `END_PORTAL = 0x283880`, `END_GATEWAY = 0x402080`, all colored candles, froglights, soul sources (the portal's `MapColor` is `0`, which without an override produced the yellow fallback `0xFFCC77`).
  - `Blocks.SNOW` / `SNOW_BLOCK` → `0xF2F6FC`.
  - `Blocks.GRASS_BLOCK` is blended `55%` toward dirt `0x79553A`, so grass-block sides don't tint GI green in forests.
- **`uVoxelSupermask` (`32³`, `4×4×4` bricks):**
  - `bits 0..8`: bitmask of present `vtype`s (`bit 0` = any non-air except `vtype == 3u`, `bit 8` = `VOXEL_TYPE_PARTIAL_OCTANT`); `bits 16..` (`nonAirCount << 16u`): count of non-empty voxels (`0..64`).

### `LightGrid` (`64×32×64` toroidal cells of `2×2×2` blocks, `8 MB` SSBO)
Files: `LightGridManager.java`, `light_grid_build.comp`.
- Covers `128×64×128` blocks; gathers up to `MAX_EMISSIVE_LIGHTS = 4096` sources in 2 rings (`< 40 m` first, then farther ones). `LightGridManager` distance-sorts `activeEmissiveSections` so Nether lava oceans do not starve nearby torches.
- **16 `uint`s (`64` bytes) per cell:** `cells[base + 0] = count (0..15)`, `cells[base + 1..15]` = indices of the top **15** lights (sorted by `power / (dist² + 0.5)`).
- Rebuilt only when an `FNV-1a` signature changes (cell position or emitter-section revisions); costs `0.00 ms` in static scenes.

---

## 4. Exact frame pipeline

1. **Camera matrices and jitter (`GameRendererMixin` + `HybridWorldRenderer`):**
   - `saveUnjitteredAndApplyJitter`: saves `currUnjitteredProj`, offsets the projection matrix by a 16-point Halton(2,3) sequence (`translateLocal(-(jx*2)/W, +(jy*2)/H, 0)`).
   - `updateCameraMatrices`: computes `currUnjitteredVP`, `currJitteredVP`, `invCurrMVP`, and a double-precision `cameraDelta`.
2. **Updating `VoxelWorldManager` and `LightGridManager`:**
   - Dispatch `voxel_upload_section.comp` → `VkMemoryBarrier2` → `voxel_supermask.comp` → `SHADER_READ_ONLY`.
   - When the signature changes — dispatch `light_grid_build.comp` `(16, 8, 16)` → `VkMemoryBarrier2`.
3. **Pass 3 — `ShadowMap` (`4096×4096`, `D32_SFLOAT`, `NEAREST` sampler, `±96 m` XZ, `±256 m` Z):**
   - Renders `SOLID` (with **`VRenderSystem.disableCull()`**, so cave ceilings and interior walls cast shadows) and `CUTOUT` (with backface culling), using `buildShadowBatchesDirect` without camera frustum culling, constant `up = (0, 0, 1)`, and exact oblique `minCasterTopY`. Entities and BlockEntities cast shadows via instanced `shadow_proxy.vsh`.
   - `ShadowMap.getDimensionMode()` checks `Level.NETHER` / `hasCeiling()` and `Level.END` **before** `hasSkyLight()` (MC `1.21.11` sets `has_skylight: true` on `minecraft:the_end`).
   - `shadow_terrain.fsh`: samples `textureLod(..., 0.0).a < AlphaCutout` for crisp foliage gaps.
   - **Conditional `ColoredShadowMap` (`1024×1024`, `R8G8B8A8_UNORM`):** only runs if sections with `hasColoredGlass` exist within shadow range. Clears to `(1,1,1,1)`, multiplicative blend `(ZERO, SRC_COLOR)`, depth disabled, discards where `gl_FragCoord.z > mapZ + 0.0004` against `OpaqueShadowMap`, and writes `mix(1.0, pow(tex.rgb, 2.2), clamp(tex.a * 1.15, 0.28, 0.90))`.
4. **Pass 4 — `MrtGbuffer` (render-res `1720×720`):**
   - Vanilla `FrameGraphBuilder.execute(...)` renders `SOLID`, `CUTOUT`, `Entities`, `BlockEntities`, and the sky. **`TRANSLUCENT` is skipped** in `LevelRendererMixin.renderSectionLayer`.
5. **Overlapped compute Windows A & B (`HybridWorldRenderer`, `DirectLightManager`, `GiManager`, `VolumetricManager`, `BlockFogManager`):**
   - **Window A** (one batched `VulkanImage.batchTransitionCompute` pre-barrier, no barriers between dispatches): runs `restir_di_temporal.comp`, `irc_update.comp`, `froxel_inject.comp`, `block_fog_volume_update.comp` (when active), and `cloud_halfres.comp` in parallel. `ircVolume` stays in `GENERAL` so `irc_update` overlaps across both windows.
   - **Window B** (one batched barrier between A and B): runs `direct_lighting.comp`, `froxel_raymarch.comp`, and `block_fog_march.comp` (when active) in parallel, followed by a single post-Window B batched barrier with `readInFragment = true` for `ircVolume` and `froxelAccum`.
   - `restir_di_temporal.comp`: per `LightGrid` cell (exact iteration for `<= 4` lights; 4 uniform samples weighted by `count` for `> 4`), temporal reuse `prevM <= 16.0`, using verified temporal jitter UV delta `prevUV = uv - motion + vec2(currJx - prevJx, currJy - prevJy) / vec2(size)` (passed in `voxelCamOffset.w` / `lightGridCamOffset.w`). Stores reservoir state in `resState[0/1/Tmp]` (**`R16G16B16A16_UINT`**, fixed-point **`Q8.8`** anchored to `lightGridOriginBlock - 64` and reprojected via `prevLightGridOriginDelta`), `resStats` in `R32G32_UINT`, and `distHistory` in `R32_SFLOAT`. On bright days with `skyLight > 0.60` the lamp radius is limited to `18 m` (instead of `48 m`).
   - `direct_lighting.comp`: 2 spatial ReSTIR neighbours (`(-5,3)`, `(4,-6)` with rotation), then **1 Voxel DDA ray (`96` steps)** with `vec3 transmittance` (leaves `* 0.45`, colored glass `* mix(1, col, 0.82)`, `startVoxel` is always skipped for partial blocks!) + visibility-before-store + **7×7 tent PCF** sun sampling (`dx,dy ∈ [-3, 3]`) with bias scaled to `SHADOW_Z_RANGE=256` (`0.00045*(1-ndotl)..0.00012`) × `ColoredShadowMap`. Outputs: `blockIrradiance` + `sunIrradiance` (both **`B10G11R11_UFLOAT_PACK32`**).
6. **Pass 6 — `GiManager`:**
   - `irc_update.comp` (`128³`, `8×8×4`, checkerboard updates of `1/4` of air voxels per frame): `ircVolume` stays **`R16G16B16A16_SFLOAT`** — solid voxels store `vec4(0.0)`, air stores `vec4(rad, 1.0)`. `2` spherical rays of `24` DDA steps; at the hit point it evaluates `directSun + evalLightGridDirect` (4 samples from up to 15 lights, 18 visibility steps) `+ prevBounce * 0.78 + emitGlow`, EMA `alpha = 0.05`.
   - `diffuse_gi_dda.comp` (half-res `giWidth × giHeight`, outputs **`B10G11R11_UFLOAT_PACK32`** `giDiffuseHalf`): reads both `sunIrradiance` and `blockIrradiance` plus `ircVolume`; `2` stratified QMC rays (32-frame R2 + spatial blue-noise; for leaves `14%` of rays are terminated as `-N`), **6 SST steps** (`0.12..1.45`) + **64 Voxel DDA steps with `t = 0.06`** (starts from zero, not from `1.45`!) + `sampleIrcAirOnly` at the hit point.
   - `gi_prefilter.comp`: `5×5` bilateral prefilter at half res into `giPrefilteredHalf` (**`B10G11R11_UFLOAT_PACK32`**).
   - `specular_hybrid.comp` (render-res): only for water outside the new translucent pass (for opaque base `matId != 3` it writes `0` immediately).
7. **Pass 7 — `SvgfDenoiserManager` (render-res):**
   - `svgf_temporal.comp`: bilateral GI upsampling + sum with `directIrradiance` (all lighting before multiplying by albedo — **demodulated SVGF**), `5×5 stride-2` variance clamp using **`R32G32_SFLOAT` moments** (must stay `RG32F` to avoid variance overflow), accumulation up to `64` frames (`minAlpha = 0.015` in static scenes).
   - `svgf_atrous.comp`: `3` iterations `{1, 2, 4}` executed through **1 unified compute pipeline** with 16-byte push constant `ivec4(width, height, stepSize, 0)`, bindings `0..3`, and `shared f16vec4 sNormMat[100]` → result ends up in `atrous[1]`.
8. **Pass 8 — `VolumetricManager` (+ `BlockFogManager`):**
   - `cloud_halfres.comp`: NUBIS-like layer `Y ∈ [150, 215]`, 10 IGN steps, 3 octaves of 3D noise (`coverage = 0.49`), 2 self-shadow samples toward the sun, dual-lobe HG + silver lining, temporal reprojection `0.14`, early-out if all 4 pixels are opaque.
   - `froxel_inject.comp` (`128×64×128`) + `froxel_raymarch.comp`: quadratic depth up to `320 m`, sun shadow with an 8-step voxel fallback near the `ShadowMap` edge, ambient sky haze and the height density profile. In **underwater mode (`FogType.WATER`)**: `density = 0.020`, turquoise scattering. **No `LightGrid` scattering** — block-light scattering was removed from the froxel path and lives in the world-anchored block-fog field below (never counted twice).
   - **World-anchored near-field block-light field (`BlockFogManager`):**
     - `block_fog_volume_update.comp`: `128×64×128` cells of `0.5` blocks (`±32` XZ, `±16` Y) in a **`B10G11R11_UFLOAT_PACK32`** (`r11f_g11f_b10f`) `GENERAL` 3D image plus an in-place `R32_UINT` metadata image. Texel index is `worldCell & (extent-1)`, so the field is anchored to world cells and never reprojects with the camera. Every frame exactly `1/16` of the world cells (selected by `hash(worldCell) & 15 == frame & 15`, not by screen space) are re-evaluated: the 4 dominant `LightGrid` emitters (deterministic top-4 by `power * fogStrength / (d² + 0.65) * window`) are attenuated with the surface falloff `color * (power*0.25*fogStrength)/(d²+0.65)`, multiplied by a smooth per-emitter scatter window using that block's fog radius (no 45-block halo radius) and a voxel visibility/transmittance DDA (reusing the `direct_lighting.comp` conventions: supermask brick skipping, leaves `×0.45`, colored-glass tint `mix(1, albedo, 0.82)`, opaque/sub-voxel AABB blocking). Per-emitter `(fogStrength, fogRadius)` comes from the block's fog profile, packed into the 3-int emissive triple and mirrored into a per-frame `EmissiveFogBuf` by `LightGridManager`; the `EmissiveLight`/`EmissiveLightsBuf` layout is untouched, so direct lighting, GI and surface-light behavior stay unchanged. Strong/hero emitters get the main halo (lava `1.0`/`18` blocks, beacon `1.25`/`24`, glowstone `0.9`/`16`, sea lantern/shroomlight/frog lights/campfires/portals/anchors etc. `0.5..0.85`, radius `12..16`), medium accents are dimmer (jack o'lantern, end rod, crying obsidian, magma block), small sources keep a subtle halo (torches/soul torches `0.20`/`10`, lanterns, candles `0.15`/`8`, redstone lamp/torches), and unlisted emissive blocks get `0`/`0` (no volumetric contribution). Every cell is evaluated (no inside-solid gating: the visibility trace handles walls/emitters and the march terminates at scene depth). Each update samples one deterministic sub-cell point from an `R3` low-discrepancy sequence seeded by the stable world-cell hash and the update round (`frame / 16`), offset within `±0.5` cells (`±0.25` blocks) of the cell center, and accumulates it with a per-cell EMA (`0.25`); same one visibility evaluation per candidate (no extra DDA cost). The result is smoothly compressed toward the `6.0` asymptote with `tanh(lum / 6)` (no flat clamp plateau). The metadata word stores a 24-bit world-cell hash + 8-bit frame stamp, so a reassigned texel (camera movement), a teleport (volume cleared) or a stale cell replaces its history instead of blending it. Updates happen in place (no ping-pong, no full-volume copy).
     - `block_fog_march.comp` (half res `giWidth × giHeight`, outputs `BlockFogManager.halfFog` which **MUST stay `RGBA16F`** so `.a` holds `tEnd`): reconstructs the ray from the jittered camera matrices, terminates at `min(sceneDepth, 32)` blocks, deterministic `16`-step midpoint quadrature (`(i + 0.5) / 16`, no hash dither/noise), hardware trilinear + `REPEAT` sampling of the volume, Beer-Lambert transmittance with the same density profile as the froxel fog (`0.00065 + 0.0014 * exp(-max(worldY-62, 0) * 0.045)` in air; `0.020` underwater with a `0.5` calibration multiplier). Source is `field * density * (1/4π) * calibration` with one global calibration scalar (`BLOCK_FOG_CALIBRATION`, default `40.0`). Output RGB is additive in-scattered radiance, alpha is the marched distance `tEnd`. No spatial filter, temporal noise or fixed screen-space dither pattern.
     - `-Dvulkanmod.hybrid.blockFog=false` skips both passes and contributes zero.
   - `volumetric_composite.comp`: combines opaque `hdrColor = albedoLinear * (sun + denoised + ambientIrr) + specular + emissive` (keeping Overworld `dimMode == 0` at `ambientIrr = 0.005` with 0% cave leaks, while Nether/End use isolated `dimMode`-gated ambient floors and horizon fog), then applies froxel fog; underwater it applies Beer-Lambert absorption (`exp(-vec3(0.18, 0.055, 0.03) * dist)`), above water a smooth horizon fade past `> 210 m`. Finally it adds the half-res block-fog radiance through a depth-aware `2×2` upsample (4 `texelFetch`es + depth weights from the stored marched distance vs full-res `gDepth`, so background glow does not bleed over foreground silhouettes). **MUST output `vec4(hdr, 0.0)`** so `hdrColor.a` carries reactive mask `0.0` for opaque pixels. The block-fog add is never attenuated by the far/ambient fog.
9. **Pass 9 — `TranslucentPassManager` (`renderWidth × renderHeight`, onto `hdrColor`):**
   - Copies `hdrColor → hdrOpaqueBg` and `gDepth → depthOpaqueCopy`.
   - Renders `TerrainRenderType.TRANSLUCENT` in a **single pass using dual-source blending** (`VK_BLEND_FACTOR_ONE`, `VK_BLEND_FACTOR_SRC1_COLOR`, writing HDR rgb + reactive alpha in `outHdrAdd.a`) with `depthTest = LEQUAL`, `depthWrite = false` on top of `hdrColor` (dimension-aware via `TranslucentEnvMeta4.x` for Overworld/Nether/End):
     - When colored glass is present (`shadowMap.hasColoredShadow()`), it runs in **2 sub-passes**: first non-glass (`water`, `gel`, `portal`), then `hdrColor` is re-snapshotted into `hdrOpaqueBg` and only `MAT_STAINED_GLASS` is drawn on top (so stained glass tints water and portals behind it as well).
     - `MAT_WATER`: animated normal (mod-1024), screen-space refraction with depth rejection, Beer-Lambert by water thickness, sun caustics on the floor, Fresnel `0.02..1.0` + sky/`IRC` reflections.
     - `MAT_STAINED_GLASS`: colored background filtering + Fresnel + scattering.
     - `MAT_TRANSLUCENT_GEL` (ice, slime, honey): volumetric absorption by thickness + surface `Sun + LightGrid + IRC` + specular highlight.
     - `MAT_EMISSIVE` (Nether portal): linear `portalGlow = texLin * (2.60 + 1.40 * luma)`.
10. **Pass 10 — `UpscalerManager.upscale` (`1720×720 → 3440×1440`):**
    - `FSR3` (default, pure-FOSS core `libvulkanmod_upscaler.so`): converts `gDepth` → `depthR32f`, extracts the `R8_UNORM` reactive mask via `extract_reactive.comp`, and dispatches `FFX FSR 3.1.4`.
    - `DLSS` (optional external `dlopen` plugin `libvulkanmod_dlss_plugin.so`): moves inputs to `GENERAL`, dispatches NGX.
    - `NONE` / fallback: `upscale_fallback.comp` (bilinear).
11. **Pass 11 — `UpscalerManager.tonemap`:**
    - 3-level Bloom downsample (`renderW/2`, `1/4`, `1/8`, threshold `0.9..1.1` + Karis weight) + 2-level tent upsample through **2 unified pipelines** (`bloom_downsample.comp`, `bloom_upsample.comp`) on **`B10G11R11_UFLOAT_PACK32`** targets.
    - `exposure_adapt.comp` (16×16 shared reduction, FPS-independent EMA; `maxExp = mix(1.30, 2.35, isDay)` in Overworld, `1.65` in Nether, `1.80` in End; avoids exposure drop in caves).
    - `tonemap.comp`: `hdr + bloom * 0.11` → exposure `clamp(exp, 0.75, 2.35) * 1.15` → **AgX** (`[-12.4739, 4.0261]`, 6th-degree polynomial) → handles SRGB swapchains via `swapchainFlags.x` → `ldrDisplay (R8G8B8A8_UNORM)`.
12. **Pass 12 — final output to `SwapChain`:** `gbuffer_debug` draws a fullscreen triangle over the Swapchain, then the native HUD/UI/Debug is rendered at `3440×1440`.

---

## 5. MRT wrapper hack for Entities / BlockEntities / Particles (`VkGpuDevice`, `GraphicsPipeline`)

Vanilla MC 1.21.11 shaders declare a single `out vec4 fragColor;` and have no MRT outputs. Without a wrapper, `MrtGbuffer` left `gNormalMat` at `0` (`matId = 0`), so mobs were rendered without lighting or shadows.

### Implementation (`VkGpuDevice.java:378-631`)
1. When compiling any vanilla `RenderPipeline` (if the `.fsh` contains `out vec4 fragColor;` and the path contains none of `gui`, `blit`, `sky`, `stars`, `cloud`, `water_mask`, `outline`, `sunrise`, `sunset`, `moon`, `sun`, `panorama`, `lightmap`, `animate_sprite`):
   - **Base module (`fragShaderModule`):** patched via `injectHybridCamKeepAlive` (adds `HYBRID_ENTITY_CAM_UBO` and a dummy condition in `main()` so the SPIR-V compiler cannot strip this UBO and the descriptor layout matches the second module!). Used when `targetSignature == 0` (GUI, menus, inventory).
   - **MRT module (`mrtFragShaderModule`):** generated by `buildMrtFragmentShader` (only for `state.targetSignature == 1`!):
     - Upgrades `#version 330 → 450`.
     - Includes `HYBRID_ENTITY_CAM_UBO` (`InvCurrMVP`, `CurrUnjitteredVP`, `PrevUnjitteredVP`, `HybridCamDelta4`, `HybridRenderSize4`).
     - Disables vanilla lightmap shading (`color *= lightMapColor;` → noop) and fog (`#define apply_fog(...)`).
     - Computes geometric triangle normals from derivatives `normalize(cross(dFdx(_camRel), dFdy(_camRel)))` (**hoisted before any `discard`** to avoid undefined derivatives in discarded lanes), flipped toward the camera.
     - Fills all 4 MRT outputs (`_mrtAlbedo`, `_mrtNormalMat` with `matId=1`, `4`, or `0u` for particles, `_mrtMotion`, `_mrtEmissive`), while `GraphicsPipeline` sets `colorWriteMask = 0xF` for slots `1..3` when `mrtFragShaderModule != 0 && state.targetSignature == 1`. Blended MRT passes force `writeExtraMrt = false` and `depthWriteEnable(false)`.

### Known limitations and pitfalls of this wrapper
- **Flat per-triangle normals:** `dFdx`/`dFdy` cannot preserve smooth normals or normal maps; on subpixel triangles it falls back to `(0, 1, 0)`.
- **Camera-only motion vectors:** moving mobs and particles do not provide per-pixel delta motion, so SVGF/FSR3 may show slight ghosting on fast movement.
- **Fragility of string substitution across Minecraft updates (important for Step 8B / `26.1.2`!):** the wrapper relies on exact strings `"out vec4 fragColor;"`, `"color *= lightMapColor;"`, `"#version 330"`, `void main() {`, and the `apply_fog(...)` macro. If MC `26.1.2` changes the shader source signatures, `buildMrtFragmentShader` and `injectHybridCamKeepAlive` must be updated for the new GLSL.
- **Descriptor linkage:** both modules share one `VkPipelineLayout`; the binding order after compiling the second `SpirvPipeline` must match the first.

---

## 6. Native upscaler `native/upscaler/` (pure-FOSS FSR 3.1.4 core + optional DLSS `dlopen` plugin)

Files: `native/upscaler/CMakeLists.txt`, `cmake/ffx_sc_wrapper.py`, `src/{upscaler_jni,fsr3_backend,dlss_backend,ffx_provider_minimal}.*`, `NativeUpscaler.java`, `UpscalerManager.java`.

- **Core library (`libvulkanmod_upscaler.so`):** Pure FOSS (AMD FidelityFX FSR 3.1.4 + `volk`, LGPL-3.0 + MIT). Contains **no** proprietary NVIDIA DLSS SDK code. Conditionally bundled into the mod JAR by `build.gradle` when `native/upscaler/build/libvulkanmod_upscaler.so` exists; override at runtime via `-Dvulkanmod.hybrid.nativeLibPath=<path>`.
- **Optional DLSS plugin (`libvulkanmod_dlss_plugin.so`):** Built only with `-DVULKANMOD_BUILD_DLSS_PLUGIN=ON` and **never** bundled in the mod JAR. Loaded dynamically via `dlopen` when `-Dvulkanmod.hybrid.upscaler=dlss` and `-Dvulkanmod.hybrid.dlssPluginPath=<path>` are set.

### Command to rebuild the `.so`
```bash
# Pure-FOSS FSR 3.1.4 core
cmake -S native/upscaler -B native/upscaler/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build native/upscaler/build

# Optional external DLSS plugin (requires your own NVIDIA DLSS SDK)
cmake -S native/upscaler -B native/upscaler/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DVULKANMOD_BUILD_DLSS_PLUGIN=ON
cmake --build native/upscaler/build
```

### Key hacks and pitfalls
1. **4 MiB `pthread` stack workaround for DLSS (`dlss_backend.cpp`, `runOnLargeStack`):** NVIDIA NGX (`Init`, `CreateFeature`, extension queries) overflows the default 1 MiB JVM/Linux thread stack → `SIGSEGV`. Instead of requiring `-Xss4m` on game launch, the C++ code spawns a dedicated `pthread` with `pthread_attr_setstacksize(..., 4 MiB)` for these calls and waits via `pthread_join`.
2. **DLSS presets in SDK `v310.9.16`:**
   - In the `nvsdk_ngx_defs.h` headers the `Preset_A..D` enums were removed, while `J/K` (Transformer, ~7.6 ms on RTX 2070 Super) are 2× heavier than the old CNN model.
   - `dlss_backend.cpp` hardcodes `Preset C = 3` and for `"auto"` picks `C` (if `libnvidia-ngx-dlss.so.3.*` is found) or `E`, and automatically falls back to `Default` if the driver rejects it.
3. **CMake dependency on `ffx_sc_wrapper.py`:** CMake mangles repeated `-DKEY=VAL` defines for `FidelityFX_SC`; the Python wrapper groups them as `-DKEY={v1,v2,...}`.
4. **Vulkan format and layout contracts:**
   - **FSR 3** does not accept `VK_FORMAT_D32_SFLOAT` directly in this path without a copy → `depth_to_r32f.comp` blits it into `R32_SFLOAT`, inputs in `SHADER_READ_ONLY_OPTIMAL`.
   - **DLSS** requires `hdrColor`, `gDepth`, `gMotion`, and `output` in **`VK_IMAGE_LAYOUT_GENERAL`**. After the JNI `UpscalerManager` call, Java manually updates `setCurrentLayout(GENERAL)` and transitions them back to `SHADER_READ_ONLY_OPTIMAL`.
   - **Infinite far plane & jitter:** passes `cameraNear = 0.05f`, `cameraFar = Float.MAX_VALUE`, `mvScale = (-renderWidth, -renderHeight)`, `jitter = (-currJitterX, -currJitterY)`.

---

## 7. Critical math invariants, optimizations and known nuances

1. **Vulkan viewport inverted along Y (`y = height, height = -height`):**
   - Used in `MrtGbuffer`, `ShadowMap`, and `TranslucentPassManager`.
   - **Shader rules:**
     - `ndc → uv`: `vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)`
     - `uv → ndc`: `vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0)`
   - That is why the Y jitter in `HybridWorldRenderer` has a `+` sign and the upscaler's `mvScale.y` is negative (`-renderHeight`).
2. **Infinite far plane (`GameRendererMixin.getDepthFar -> POSITIVE_INFINITY`):**
   - At `z = 1.0`, the `invCurrMVP` matrix yields `w = 0` → `NaN/Inf`.
   - Any sky ray reconstruction must sample **`z = 0.0` and `z = 0.5`**, never `z = 1.0`!
3. **Eliminating shadow shimmer and cave artifacts (`ShadowMap.java`):**
   - **Decoupled from the 20 Hz `partialTick`:** `updateShadowMatrix` advances `smoothDayTime` using `System.nanoTime()` (`dtSec * 20.0`), removing 20 Hz shadow-edge sawtooth/vibration.
   - **256-block local anchor (`anchor = floor(cam / 256) * 256`):** keeps sun rotation from multiplying large world `X/Z` coordinates by float32 error.
   - **Sunrise/sunset:** the direction does not flip `180°` in bright sun — intensity passes through `0.0` at the horizon (`sunFade`/`moonFade`), with a minimum sun elevation of `sunDirection.y >= 0.14`.
   - **`disableCull()`** in `ShadowMap` is required for self-shadowing cave ceilings and interior walls.
   - **Depth bias** scales with `SHADOW_Z_RANGE` (`256`): if you change `SHADOW_Z_RANGE`, recalculate the bias in `direct_lighting.comp` and `evalSunShadowFast`, otherwise increasing the Z range makes shadows leak through 1-block walls.
4. **IRC and Diffuse GI cleanliness (`irc_update.comp`, `diffuse_gi_dda.comp`, `direct_lighting.comp`):**
   - Solid blocks in IRC have `alpha = 0.0` (`sampleIrcAirOnly` divides by `ircVal.a`) — no light leaks through 1-block walls.
   - `Diffuse GI DDA` must start at **`0.06`**, not at the end of SST (`1.45`), otherwise walls closer than `1.45 m` outside the screen are skipped.
   - `traceVoxelVisibility` must skip `vCoord == startVoxel`, otherwise snow/fences/slabs self-shadow inside their own voxel.
5. **Float32 precision errors far from spawn:** water waves and cloud noise are tied to `camPos mod 64.0` (`worldPhase`) and `mod 1024.0`.
6. **Resolved debug-view bug:** `gbuffer_debug.fsh:sampleLightGridCount` now uses the correct stride `cells[cellFlat * 16u]`, matching all production lighting shaders (`restir_di_temporal`, `direct_lighting`, `diffuse_gi_dda`, `irc_update`, `block_fog_volume_update`, `terrain_translucent`).
7. **Porting checklist for Minecraft `26.1.2` (Step 8B):**
   - Adapt the mixins (`LevelRendererMixin`, `GameRendererMixin`, `WindowMixin`, `DebugEntrySystemSpecsM`) and `BuildTask` / `WorldRenderer` / `FogType`.
   - Verify `VkGpuDevice.buildMrtFragmentShader` against the new vanilla `26.1.2` shader GLSL (`entity`, `block_entity`, `particles`).

---

## 8. Verification and benchmark reproduction commands

All commands are run from the repository root (`VulkanMod`):

```bash
# 1. Validate all hybrid GLSL shaders (must report 0 errors)
for f in src/main/resources/assets/vulkanmod/shaders/hybrid/*.{comp,vsh,fsh}; do
  glslangValidator -V --target-env vulkan1.2 "$f" || exit 1
done

# 2. Build the mod
JAVA_HOME=/path/to/jdk-21 ./gradlew --console=plain build

# 3. Run with Vulkan Validation Layers (e.g. showcase or cave_far scene)
JAVA_HOME=/path/to/jdk-21 ./gradlew --console=plain runClient \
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
# Available benchScene values: showcase, underwater, cave_far, cave_leak, cave, partial, sunroom, hall, night, forest, day, nether, end, death_respawn
# To override time of day add: -Dvulkanmod.hybrid.testDayTime=1000 (or 6000 / 11400 / 12000 / 18000)
JAVA_HOME=/path/to/jdk-21 ./gradlew --console=plain runClient \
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
