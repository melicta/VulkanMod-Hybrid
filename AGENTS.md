# AGENTS.md — VulkanMod Hybrid Path Tracer Guardrails

> Read this first before changing lighting, shaders, Vulkan barriers, formats, or native upscaler code.
> Deep reference: [HYBRID_PATH_TRACER_ARCHITECTURE.md](HYBRID_PATH_TRACER_ARCHITECTURE.md).

## 1. Repo Scope & Hard Rules

- **Project:** VulkanMod fork for **Minecraft `1.21.11`**, branch `hybrid-path-tracer` (synced at `b6f8aa2`, 78 commits over `75c7c07`).
- **Performance target:** `70+ FPS @ 3440×1440` on RTX 2070 Super (`RENDER_SCALE = 0.5` → `1720×720` internal).
- **Upscalers:** Pure-FOSS AMD FSR 3.1.4 core (`libvulkanmod_upscaler.so`, default). Optional external `dlopen` DLSS plugin (`libvulkanmod_dlss_plugin.so`, built only with `-DVULKANMOD_BUILD_DLSS_PLUGIN=ON`, **never** bundled in the JAR).
- **Hard constraints:**
  - **NEVER** edit the sibling `Radiante/` checkout (read-only external SDK source).
  - **NEVER** delete `native/upscaler/build/`.
  - **NEVER** run two `./gradlew runClient` instances concurrently (shared `run/` world lock & GPU contention).
  - **ALWAYS** commit with `git commit --no-gpg-sign`.
  - **NEVER** break the Overworld (`dimMode == 0`) **0% cave light-leak invariant** (`benchScene=cave_leak`).
  - CLI `-Dvulkanmod.hybrid.*` flags override `vulkanmod_settings.json` (`Options -> Path Tracing` UI).

## 2. Lighting Pipeline & Zero-Cost Performance Guardrails

```text
ShadowMap 4096² (+ conditional ColoredShadowMap 1024² + instanced shadow_proxy.vsh)
  → MrtGbuffer (1720×720: gAlbedo, gNormalMat, gMotion, gEmissive, gDepth)
  → Window A (1 batched pre-barrier, NO barriers between dispatches):
      restir_di_temporal.comp | irc_update.comp | froxel_inject.comp
      | block_fog_volume_update.comp | cloud_halfres.comp
  → Window B (1 batched barrier between A and B; ircVolume stays GENERAL):
      direct_lighting.comp | froxel_raymarch.comp | block_fog_march.comp
  → Post-Window B batched barrier (readInFragment = true for ircVolume & froxelAccum)
  → diffuse_gi_dda.comp (half-res) → gi_prefilter.comp (half-res) → specular_hybrid.comp
  → svgf_temporal.comp → 3× svgf_atrous.comp (step = 1, 2, 4 via 1 unified pipeline)
  → volumetric_composite.comp (writes hdrColor + reactive alpha = 0.0 for opaque)
  → TranslucentPassManager (single-pass dual-source blend, 2 sub-passes if colored glass)
  → extract_reactive.comp (R8_UNORM) + FSR3/DLSS upscale (→ 3440×1440)
  → 2-pipeline Bloom (bloom_downsample/upsample) + exposure_adapt.comp + AgX tonemap.comp + HUD
```

- **Window A / B overlap invariants (`HybridWorldRenderer.java`):**
  - `irc_update.comp` stays in `VK_IMAGE_LAYOUT_GENERAL` and spans **both** Window A and Window B.
  - `diffuse_gi_dda.comp` reads **`sunIrradiance`**, **`blockIrradiance`**, **and `ircVolume`**.
  - The post-Window B batched barrier **MUST** pass `readInFragment = true` for `ircVolume` and `froxelAccum` because `TranslucentPassManager` samples them in the fragment stage.
  - **DO NOT** insert barriers between dispatches inside Window A or Window B, and do not reorder passes carelessly — doing so forfeits the `-19%..-26%` GPU wall-time gain.
- **How to improve lighting WITHOUT increasing GPU/CPU cost:**
  - Prefer BRDF / phase function / weighting / reprojection / reservoir math fixes, reusing already-bound textures/SSBOs, or redistributing existing sample budgets.
  - Avoid adding new compute passes, new full-res raymarches, extra A-Trous/Bloom passes, or widening `B10G11R11_UFLOAT_PACK32` targets to `RGBA16F`.
  - Always compare steady-state per-pass timings via `GpuPassProfiler` (`-Dvulkanmod.hybrid.benchLogFrames=true`).

## 3. Non-Negotiable Format, Alpha & Bit-Packing Contracts

| Resource | Exact Format | Critical Contract |
| --- | --- | --- |
| `gAlbedo` | `R8G8B8A8_UNORM` | `.rgb` = sRGB albedo × vertex color; `.a` = alpha × fade |
| `gNormalMat` | `R16G16B16A16_SFLOAT` | `.rgb` = unit world normal; `.a = float(matId) + clamp(skyLightNorm, 0, 1) * (15/16)` |
| `gMotion` | `R16G16_SFLOAT` | Unjittered `currUV - prevUV` (`prevUV = currUV - gMotion.xy`) |
| `gEmissive` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** (`.a = emissionStrength`) |
| `uVoxelOccupancy` | `R32_UINT` (`128³`) | bits `28..31` = `vtype 0..8`; bits `0..23` = 1/16 sub-voxel AABB (`vtype 5/6`) or `2×2×2` octant mask (`vtype 8 = PARTIAL_OCTANT`) |
| `uVoxelAlbedoEmit` | `R8G8B8A8_UNORM` (`128³`) | Linear RGB + `emission / 15.0` (NOT `RGBA16F`) |
| `uVoxelSupermask` | `R32_UINT` (`32³`) | bits `0..8` = present `vtype` mask (`bit 0` = any non-air except `vtype 3`, `bit 8` = `PARTIAL_OCTANT`); **`nonAirCount << 16u`** (NOT `<< 8u`) |
| `blockIrradiance`, `sunIrradiance`, `giDiffuseHalf`, `giPrefilteredHalf`, `blockFogVolume`, `bloomMip0..2/Up0..1` | `B10G11R11_UFLOAT_PACK32` | Unsigned float — **always sanitize NaN/Inf/negatives before `imageStore`** |
| `resState[0/1/Tmp]` | `R16G16B16A16_UINT` | Fixed-point **`Q8.8`** anchored to `lightGridOriginBlock - 64`, compensated via `prevLightGridOriginDelta` (NOT `RGBA32F`) |
| `resStats[0/1/Tmp]` | `R32G32_UINT` | Packed ReSTIR DI stats |
| `distHistory[0/1]` | `R32_SFLOAT` | Camera distance history |
| `ircVolume` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** — solid voxels store `alpha = 0.0`; `sampleIrcAirOnly` divides by `.a` to stop 1-block wall leaks |
| `BlockFogManager.halfFog` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** — `.a` stores marched distance `min(sceneDepth, 32.0)` for depth-aware `2×2` upsample in `volumetric_composite.comp` |
| `SvgfDenoiserManager.moments[0/1]` | `R32G32_SFLOAT` | **MUST stay `RG32F`** (never downgrade to `RG16F`, prevents variance overflow). `svgf_atrous.comp` uses 16 B push constant `ivec4(w, h, stepSize, 0)`, bindings `0..3`, `shared f16vec4 sNormMat[100]` |
| `hdrColor` | `R16G16B16A16_SFLOAT` | **`.a` carries the FSR3 reactive mask!** `volumetric_composite.comp` **MUST** write `vec4(hdr, 0.0)` for opaque pixels; `TranslucentPassManager` writes reactive alpha via dual-source blend; `extract_reactive.comp` outputs `R8_UNORM` |
| `Position.a` (vertex) | `INT16` | Smooth 8-bit skyLight: `clamp(float((uint(Position.a) >> 8) & 0xFFu) / 240.0, 0.0, 1.0)` (NOT 4-bit `>> 12 & 0xF`). `_hybridSkyLight` is intentionally unused in primary FS |

## 4. Occupied Packed UBO / SSBO Slots (DO NOT OVERWRITE)

| Buffer (size) | Offset | Field | Meaning |
| --- | --- | --- | --- |
| `DirectLightParams` (`272 B`) | `188` | `voxelCamOffset.w` | `jitterDeltaX` |
| `DirectLightParams` (`272 B`) | `204` | `lightGridCamOffset.w` | `jitterDeltaY` |
| `DirectLightParams` (`272 B`) | `256` | `prevLightGridOriginDelta` | Origin shift delta for `Q8.8` `resState` reprojection |
| `GiParams` (`336 B`) | `268` | `worldPhase.w` | `dimMode + clamp(nightVisionScale, 0, 1) * 0.5` |
| `GiParams` (`336 B`) | `320` | `originSecDelta` | Toroidal voxel section origin shift |
| `VolumetricParams` (`448 B`) | `364` | `voxelOriginMod.w` | `dimMode \| (fogMode << 4) \| (cloudsEnabled ? 0x100 : 0)` |
| `VolumetricParams` (`448 B`) | `416` | `blockFogParams.x` | `BLOCK_FOG_CALIBRATION` (default `40.0`) |
| `VolumetricParams` (`448 B`) | `432` | `envFogColorAndStrength` | `.rgb = shaderFogColor`, `.w = nightVisionScale` |
| `UpscalerParams` (`48 B`) | `32..44` | `swapchainFlags` | `ivec4(isSrgbSwapchain, hasSkyLight, dimMode, 0)` |
| `TranslucentUB` | — | `TranslucentSunDir4.w` | `isUnderwater` (Snell's window) |
| `TranslucentUB` | — | `TranslucentEnvFog4` | `(rgb, nightVisionScale)` |
| `TranslucentUB` | — | `TranslucentEnvMeta4` | `(dimMode, fogMode, hasSkyLight, renderDistBlocks)` |

## 5. Math, Shadow, Voxel, Dimension & Vulkan Pitfalls

- **Inverted-Y Vulkan viewport (`y = height, height = -height`):**
  - `ndc → uv`: `(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)`.
  - **Verified temporal jitter UV delta sign:** `prevUV = uv - motion + vec2(currJx - prevJx, currJy - prevJy) / vec2(size)` (positive `+` sign because `ndcJitter = (-2*jx/W, +2*jy/H)`).
- **Infinite far plane:** `@Redirect getProjectionMatrix` produces `+Inf` far plane while `getDepthFar()` stays finite.
  - `depth >= 0.999999` is sky. Reconstruct sky rays using `z = 0.0` and `z = 0.5` — **never `z = 1.0`** (`w == 0 → NaN`).
- **Shadows (`ShadowMap.java`):**
  - `ShadowMap.depthImage` uses **`NEAREST`** sampling.
  - `SOLID` renders with `disableCull()` (cave ceilings/interior walls must cast shadows); `CUTOUT` uses backface cull.
  - Constant `up = (0, 0, 1)`, exact oblique `minCasterTopY`, `smoothDayTime` driven by `System.nanoTime()`.
  - Depth bias is scaled to `SHADOW_Z_RANGE = 256`; rescale bias in `direct_lighting.comp` and `evalSunShadowFast` if changed.
  - Entities & BlockEntities cast shadows via instanced `shadow_proxy.vsh`.
- **Dimensions & Cave Leak Isolation:**
  - MC `1.21.11` sets `has_skylight: true` on `minecraft:the_end`! `ShadowMap.getDimensionMode()` **MUST** check `Level.NETHER` / `hasCeiling()` and `Level.END` **before** `hasSkyLight()`.
  - Overworld (`dimMode == 0`) keeps `ambientIrr = 0.005`, exposure `maxExp = mix(1.30, 2.35, isDay)`, and **0% cave light leaks**.
  - Nether (`dimMode == 1`, `maxExp = 1.65`) and End (`dimMode == 2`, `maxExp = 1.80`) ambient floors and horizon fog stay strictly isolated by `dimMode`.
- **Voxel DDA & `LightGrid`:**
  - `traceVoxelVisibility` **MUST** skip `startVoxel` (prevents snow/fences/slabs self-shadowing).
  - `diffuse_gi_dda.comp` **MUST** start voxel DDA at `t = 0.06` (NOT end of SST `1.45`, or adjacent off-screen walls are skipped).
  - `Blocks.LIGHT` is classified as `vtype == 3u` with `em > 0` (accepted by `VoxelBlockClassifier` / `restir_di_temporal`).
  - Enclosed 6-neighbor lava voxels are culled; `LightGridManager` **distance-sorts** `activeEmissiveSections` so Nether lava oceans don't starve nearby torches.
- **Vulkan / MRT / Lifecycle:**
  - `maxFragmentDualSrcAttachments == 1`: translucent pass binds only 1 color attachment (`hdrColor`).
  - Blended MRT passes force `writeExtraMrt = false` and `depthWriteEnable(false)` (`GraphicsPipeline.java`).
  - Particles emit `_matId = 0u`; `dFdx/dFdy` in `VkGpuDevice.buildMrtFragmentShader` **MUST** execute before `discard`.
  - Required device features checked in `DeviceManager`: `shaderStorageImageExtendedFormats`, `shaderFloat16` (plus `dualSrcBlend` for translucent pass).
  - Re-entrant `runTick(false)` (`setScreenAndShow` on death/portal) closes the active `VkCommandBuffer` (`!Renderer.isRecording()`); guarded in `MinecraftMixin.beginRender()` and `HybridWorldRenderer.beginShadowAndGbuffer()`.
  - Dimension changes / teleports reset volumes via `VoxelWorldManager.pendingVolumeClear = true` and `LightGridManager.clearedOnce = false`.

## 6. Verification & Benchmark Commands

```bash
# 1. Validate all 38 hybrid GLSL shaders (must report 0 errors)
for f in src/main/resources/assets/vulkanmod/shaders/hybrid/*.{comp,vsh,fsh}; do
  glslangValidator -V --target-env vulkan1.2 "$f" || exit 1
done

# 2. Build mod & run JUnit 5 tests (HybridConfigTest)
./gradlew --console=plain build

# 3. Vulkan Validation Layers check (0 VVL errors)
./gradlew --console=plain runClient \
  -Dvulkanmod.validation=true -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=showcase -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/verify.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=180 -Dvulkanmod.hybrid.autoQuit=true

# 4. Steady-state perf + visual check (validation off; never run two runClient instances at once)
# Valid benchScene values:
#   showcase, forest, day, night, hall, sunroom, cave, cave_far,
#   cave_leak, partial, underwater, nether, end, death_respawn
./gradlew --console=plain runClient \
  -Dvulkanmod.validation=false -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=forest -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/bench_forest.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=200 -Dvulkanmod.hybrid.autoQuit=true
```
