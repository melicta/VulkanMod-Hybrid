# Implementation Plan for a Hybrid Vulkan Path Tracer on top of `VulkanMod` (`1.21.11` → `26.1.2`)

> **Status (2026-12):** Steps 0–7 are implemented on Minecraft `1.21.11` (branch `hybrid-path-tracer`) with several refinements beyond this original plan:
> - **Shadow map:** `4096×4096` (`D32_SFLOAT`, `±96 m` XZ / `±256 m` Z) + conditional `1024×1024` colored shadow map for stained glass.
> - **Voxelization:** `128³` toroidal grid including `2×2×2` octant mask (`vtype = 8`) for complex partial blocks.
> - **Compute overlap:** Overlapped Windows A/B batching `ReSTIR DI`, `IRC`, `Froxel`, `BlockFogManager`, and `NUBIS` clouds with minimal barriers.
> - **Translucent pass:** Single-pass dual-source blending (`VK_BLEND_FACTOR_ONE`, `VK_BLEND_FACTOR_SRC1_COLOR`) + `R8_UNORM` reactive mask for FSR 3.1.4.
> - **Upscaler split:** Pure-FOSS `libvulkanmod_upscaler.so` (FSR 3.1.4 + `volk`) with **no** proprietary DLSS SDK code; optional DLSS 3 isolated in an external `dlopen` plugin (`libvulkanmod_dlss_plugin.so`, `-DVULKANMOD_BUILD_DLSS_PLUGIN=ON`).
> - **Tonemapping:** 3-level bloom + **AgX** tonemap + exposure adaptation (not ACES).
> - **Infrastructure & UX:** Disk-backed `PIPELINE_CACHE`, Overworld/Nether/End support, `Config`/`Options -> Path Tracing` UI, JUnit 5 unit tests, and CI shader validation.
> - **Remaining:** Port to Minecraft `26.1.2` (Step 8B) and ongoing performance/visual tuning.
>
> See [HYBRID_PATH_TRACER_ARCHITECTURE.md](HYBRID_PATH_TRACER_ARCHITECTURE.md) for the exact as-built technical reference.

> **Goal:** **70+ FPS avg** (and **≥ 60–70 FPS** in dense forest) on an **NVIDIA RTX 2070 Super (Turing, SM 7.5, 8 GB VRAM)** at **`3440×1440`** with **ONE honest upscale `1720×720 → 3440×1440`** (no double blurry scaling `FSR 1 + DLSS`), volumetric clouds, volumetric fog, and **complete elimination of "floating" shadows from distant glowing stone / lamps**.
> **Base:** a fork of [VulkanMod](https://github.com/xCollateral/VulkanMod) (branch `dev`, Minecraft **`1.21.11`**, Java 21 / LWJGL 3.3.3 Vulkan + `lwjgl-shaderc` + `lwjgl-spvc`). Once the `1.21.11` build is stable and reaches ≥ 70 FPS, port it to **`26.1.2`** (`26.1.2` sources are not in public Git, so starting from `1.21.11` saves weeks of base-build debugging).

---

## 0. Why this will deliver 70+ FPS (architectural estimate for `14.29 ms`)

In experiments with `Radiante` (`VK_KHR_ray_tracing_pipeline` + `NRD + DLSS`), an honest `1720×720 → 3440×1440` setup reached only `~35 FPS` for two reasons:
1. The primary ray through the RT pipeline (`world.rgen` + `.rchit`) cost **`~13–15 ms`**.
2. The `NRD` (`~5 ms`) + `DLSS SR` (`~7.6 ms`, because SDK 310.9.16 defaults to the heavy **Transformer model `J/K`** unless a CNN preset is requested) pair consumed another **`~12.6 ms`**.

The new architecture on **`VulkanMod`** removes both bottlenecks:

| Pass | Resolution / format | How it works | GPU budget (RTX 2070S) |
|---|---|---|---|
| **G-Buffer (raster)** | `1720×720` (MRT + Depth) | Classic `VulkanMod` rendering of chunks/entities/water | **`~1.5–2.0 ms`** |
| **Shadow Map (sun)** | `1024×1024` (`D16`/`D32`) | Rasterized shadows around the camera (±64 blocks) | **`~0.8–1.2 ms`** |
| **Voxelization + Light List** | `128×128×128` + section buffer | Built on the CPU while meshing sections in `BuildTask.java`! | **`~0.1 ms`** (upload) |
| **Direct lighting (NEE + ReSTIR DI)** | `1720×720` (`compute`) | Light Grid + ReSTIR DI + Voxel DDA shadow to glowing stone | **`~1.4–1.8 ms`** |
| **Secondary GI + 3D `IRC`** | `860×360` + `128³` (`compute`) | 6-step SST + Voxel DDA (`voxel_supermask`) + trilinear `IRC` | **`~0.8–1.2 ms`** |
| **Lightweight SVGF denoiser** | `1720×720` (`compute`) | Reprojection by `gMotion` + 3 `à-trous` passes (no `NRD`) | **`~1.0–1.4 ms`** |
| **Clouds + Froxel fog** | `860×360` + `128×64×128` | Half-res `NUBIS` clouds (8–10 steps) + 8-step froxel fog | **`~0.3–0.5 ms`** |
| **Single upscale** | `1720×720 → 3440×1440` | **Option A (primary):** `FSR 3.1` (~2.5–3.5 ms)<br>**Option B:** `DLSS 3 CNN` (`Preset C/E`, ~2.5–4.0 ms) | **`~2.5–4.0 ms`** |
| **ToneMapping + HUD** | `3440×1440` | 3-level bloom + AgX + vanilla HUD on top without upscaling | **`~0.5–0.7 ms`** |
| **TOTAL** | **`1720×720 → 3440×1440`** | **1 upscale, no blur, no RT overhead** | **`~9.0–12.8 ms` (78–110 FPS)** |

---

## 1. Rules for the implementer (Arch Linux + Gradle environment)

- **Working directory:** the repository root.
- **Tools in the repository:** `VulkanMod` uses Gradle `9.2.1`, Java 21 target. If Gradle 9 has trouble with a newer system JDK, explicitly set `JAVA_HOME` to a JDK 21 or newer install.
- **Shaders in `VulkanMod`:** compiled on the fly via `lwjgl-shaderc` ([SpirvCompiler.java](src/main/java/net/vulkanmod/vulkan/shader/SpirvCompiler.java)), which **already supports `ShaderKind.COMPUTE_SHADER` (`VK_SHADER_STAGE_COMPUTE_BIT`)**.
- **No RT extensions (`BLAS/TLAS`/`VK_KHR_ray_tracing_pipeline`):** all GI and emissive-block shadows run on ordinary **Vulkan Compute Shaders + `128×128×128` 3D voxels**! This guarantees performance even in dense forest without `any-hit` stalls.
- **Validation:** after every major task, enable/check `Vulkan.ENABLE_VALIDATION_LAYERS = true` (at least for one run) so barrier/layout errors under `VK_KHR_synchronization2` do not accumulate.

---

## 2. Step-by-step implementation plan

### Step 0. Base build, launch and GPU profiler in `VulkanMod` (`1.21.11`)
**Goal:** verify that vanilla `VulkanMod` builds and runs on the RTX 2070 Super, and add accurate per-pass GPU timestamps.

1. Verify `./gradlew build` and `./gradlew runClient` (with `XDG_RUNTIME_DIR=/run/user/1000`, `WAYLAND_DISPLAY=wayland-1`, `DISPLAY=:0`).
2. Add a `GpuPassProfiler` class under `net/vulkanmod/vulkan/` based on `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`) + `vkGetPhysicalDeviceProperties().limits.timestampPeriod`:
   - Time each new pass (`Gbuffer`, `ShadowMap`, `VoxelUpload`, `LightGrid`, `DirectLight`, `IrcUpdate`, `DiffuseGI`, `SvgfDenoise`, `CloudsFog`, `Upscaler`, `ToneMapHud`).
   - Print per-pass timings to the log/F3 overlay every 60 frames (so every stage shows exact milliseconds instead of guesswork).
3. **Step 0 check:** stock `VulkanMod` launches at `3440×1440` and prints the exact base frame render time.

---

### Step 1. Vulkan infrastructure: `ComputePipeline`, 3D textures and MRT `G-Buffer`
**Goal:** add the missing base Vulkan primitives in `net.vulkanmod.vulkan`.

1. **Extend [VulkanImage.java](src/main/java/net/vulkanmod/vulkan/texture/VulkanImage.java):**
   - Add an `int depth` field and support for `VK_IMAGE_TYPE_3D` / `VK_IMAGE_VIEW_TYPE_3D` in `Builder`, `createImage`, and `createImageView` (currently `VK_IMAGE_VIEW_TYPE_2D` is hardcoded).
   - Add a convenience method `transitionLayout2(MemoryStack, VkCommandBuffer, long srcStage, long srcAccess, long dstStage, long dstAccess, int oldLayout, int newLayout)` using `VkImageMemoryBarrier2` (`VK_KHR_synchronization2` is already required in [Vulkan.java](src/main/java/net/vulkanmod/vulkan/Vulkan.java#L67-L69)).
2. **Create `net/vulkanmod/vulkan/shader/ComputePipeline.java` (subclass of [Pipeline.java](src/main/java/net/vulkanmod/vulkan/shader/Pipeline.java)):**
   - Compile `.csh` / `.comp` via `SpirvCompiler.compileShader(..., ShaderKind.COMPUTE_SHADER)`.
   - Support both `UBO`/`SSBO` (`VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`) and `STORAGE_IMAGE` + `COMBINED_IMAGE_SAMPLER` ([ImageDescriptor.java](src/main/java/net/vulkanmod/vulkan/shader/descriptor/ImageDescriptor.java#L49-L50) already includes `VK_SHADER_STAGE_COMPUTE_BIT`).
   - Method `dispatch(VkCommandBuffer cmd, int gx, int gy, int gz, int frameIndex)`: bind `VK_PIPELINE_BIND_POINT_COMPUTE`, push constants if present, `vkCmdDispatch`.
3. **Add `SSBO` support to `Pipeline` / `MemoryManager`:**
   - Add `StorageBufferDescriptor` (`VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`) under `net/vulkanmod/vulkan/shader/descriptor/` for `LightGrid` / `ReSTIR` / `EmissiveLights`.
4. **Create `net/vulkanmod/vulkan/framebuffer/MrtGbuffer.java`:**
   - Uses `VK_KHR_dynamic_rendering` (`VkRenderingInfo` + array of `VkRenderingAttachmentInfo`, since `Vulkan.DYNAMIC_RENDERING = true`) to render at **`renderWidth × renderHeight`** (default `0.5×` = `1720×720`):
     - `gAlbedo` (`VK_FORMAT_R8G8B8A8_UNORM`): RGB = albedo (with biome/leaf tint), A = alpha / translucency flag.
     - `gNormalMat` (`VK_FORMAT_R16G16B16A16_SFLOAT`): `.xyz` = world normal (or Oct-encoded `.xy`), `.z` = roughness, `.w` = materialID / skylight / lightmap.
     - `gMotion` (`VK_FORMAT_R16G16_SFLOAT`): screen-space motion vector `currUv - prevUv` (in pixels or NDC, consistent with SVGF + FSR 2 + DLSS).
     - `gEmissive` (`VK_FORMAT_R16G16B16A16_SFLOAT`): self-emission of glowing stone/lava/torches/enchanting tables.
     - `gDepth` (`VK_FORMAT_D32_SFLOAT`): hardware depth (sky = `1.0` / far; used by SST, SVGF, FSR 2, DLSS).
5. **Step 1 check:**
   - A simple test `compute` shader fills a texture with a gradient and blits it to the swapchain with no Vulkan validation errors (`ENABLE_VALIDATION_LAYERS = true`).

---

### Step 2. Moving world rendering to the `G-Buffer` (`1720×720`), `Motion Vectors` and `Shadow Map` (`1024×1024`)
**Goal:** render world geometry, foliage, entities and water into the MRT `G-Buffer` + `Shadow Map` in `≤ 3.2 ms`.

1. **Extend the chunk vertex format ([CustomVertexFormat.java](src/main/java/net/vulkanmod/render/vertex/CustomVertexFormat.java)):**
   - Currently `COMPRESSED_TERRAIN` passes `Position (ivec4)`, `UV0 (uvec2)`, `PackedColor (uint)` but **no normal or material flags**!
   - Pack `Normal` (3 bytes `snorm8` / 6-bit normal/quad index) + `MaterialFlags` (`SOLID`, `LEAVES`, `WATER`, `EMISSIVE`, `FOLIAGE`) into a compact `uint` (`ELEMENT_PACKED_ATTR`), or use `TERRAIN` / add one attribute to `COMPRESSED_TERRAIN` and the corresponding output in [BlockRenderer](src/main/java/net/vulkanmod/render/chunk/build/renderer/BlockRenderer.java) / `TerrainBuilder`.
2. **Update G-Buffer shaders ([terrain.vsh](src/main/resources/assets/vulkanmod/shaders/basic/terrain/terrain.vsh), `terrain.fsh`, `entities`, `clouds`):**
   - Compute `currClip = MVP * vec4(worldPos, 1.0)` and `prevClip = prevMVP * vec4(worldPos + cameraDelta, 1.0)` → write `gMotion = (currNdc - prevNdc) * 0.5 * renderSize` in the fragment shader.
   - When **Subpixel Halton Jitter** is enabled (`jitter` added to `projectionMatrix`, required for `FSR 2` and `DLSS`!), also pass the `unjittered` projection so `gMotion` stays jitter-free!
   - Keep `alpha-test` (`discard` when `alpha < AlphaCutout`) for cutout foliage/grass in the G-Buffer — foreground foliage stays crisp while costing a normal raster pass.
3. **Add the `Shadow Map` pass (`1024×1024`, `D16_UNORM` or `D32_SFLOAT`):**
   - Orthographic sun/moon matrix covering ±64 blocks around the camera with **texel snapping**, so shadows do not swim when the camera moves.
   - Render only nearby sections within `shadowDistance = 64.0` plus nearby entities via a lightweight `shadow_terrain.vsh/fsh` (with `alpha cutout` for foliage).
4. **Separate world and HUD in [Renderer.java](src/main/java/net/vulkanmod/vulkan/Renderer.java):**
   - Render the world (in the `1720×720` `MrtGbuffer`) separately from vanilla GUI/HUD/screen, which draw **on top of the final image directly in the native `3440×1440` `SwapChain`**.
5. **Step 2 check:**
   - In a test debug mode, display `gAlbedo`, `gNormal`, `gMotion`, and `ShadowMap`. Verify with `GpuPassProfiler`: `G-Buffer + ShadowMap <= 3.5 ms` in forest and buildings.

---

### Step 3. Zero-RT voxelization `128×128×128` and CPU emissive catalogue (`BuildTask.java`)
**Goal:** get an instant 3D voxel grid and light-source list **with no `rayQuery` / `BLAS/TLAS` at all**, for `~0.1 ms` GPU.

1. **Collect section data in [BuildTask.java](src/main/java/net/vulkanmod/render/chunk/build/task/BuildTask.java#L102-L130):**
   - `BuildTask.compile()` already iterates over all `16×16×16` blocks via `this.region.getBlockState(blockPos)`.
   - Inside that loop on `TaskDispatcher` workers, build for each `RenderSection`:
     - `int[4096] voxelData` (or `byte[4096]` + `short[4096]`):
       - type: `0 = AIR`, `1 = SOLID`, `2 = LEAVES` (`blockState.is(BlockTags.LEAVES)`), `3 = TRANSPARENT` (glass/water), `4 = EMISSIVE`;
       - quantized RGB albedo (from the average block sprite texture / `MapColor` / atlas cache at startup) + emission level (`blockState.getLightEmission()`).
     - `List<EmissiveBlock>` (only blocks with `lightEmission > 0` or lava/glowing stone/lantern/torch): compact record `(worldX, worldY, worldZ, packedRGB, intensity)`.
2. **GPU buffers and synchronization on camera movement:**
   - Toroidal 3D textures (`address_mode = VK_SAMPLER_ADDRESS_MODE_REPEAT`, `128×128×128`, ±64 blocks around the camera):
     - `voxel_occupancy` (`VK_FORMAT_R32_UINT`)
     - `voxel_albedo_emit` (`VK_FORMAT_R16G16B16A16_SFLOAT`)
     - `voxel_supermask` (`VK_FORMAT_R32_UINT`, `32×32×32` — skips empty `4×4×4` bricks, generated by the `voxel_supermask.comp` compute shader only when changed/moved)
   - Upload to the GPU **only** changed or newly entered `16×16×16` sections in `[-64, 63]^3` via `StagingBuffer` + `voxel_upload_section.comp` (`~0.05–0.1 ms`!).
3. **3D light-source grid (`LightGrid` SSBO, `64×32×64` cells of 2×2×2 blocks):**
   - Similar to `light_grid.glsl` from the Radiante shader tree: stores up to 7 most significant glowing blocks per 2-block cell + visibility feedback (updated by `light_grid_resolve.comp`).
4. **Step 3 check:**
   - Debug view raymarching `voxel_occupancy` shows the whole world (including tree canopies and glowing stone) with no FPS drop and `VoxelUpload <= 0.2 ms`.

---

### Step 4. Direct lighting `direct_lighting.comp` (`Shadow Map` + `NEE ReSTIR DI` — distant glowing stone fix)
**Goal:** clean direct sunlight and glowing-stone/lamp lighting at `1720×720` in `≤ 1.8 ms`, completely eliminating "floating" shadows.

1. **Sunlight (from the `1024×1024` `Shadow Map`):**
   - 4-tap PCF (with blue-noise rotation, denoised later by SVGF in Step 5).
   - For foliage pixels (`LEAVES` flag in `gNormalMat`): two-sided translucency (`translucentBackLight`), so forest trees glow nicely when backlit without expensive rays.
2. **Block light (`NEE + ReSTIR DI` over `LightGrid` and `Voxel DDA`, `1720×720`):**
   - **Key difference from `iterationRP`:** instead of casting a random hemisphere ray (which almost always misses a distant glowing block), each pixel picks a light source **deliberately**:
     1. Read candidates from `LightGrid` (or the nearest section `EmissiveBlock` + a random candidate) — fast early-out if there are no nearby sources!
     2. In bright daylight on open ground (`lightmapSky` or `ShadowMap` shows strong light), distant weak torches can be culled (`> 16 m`). At night and indoors — full radius up to `48–64 m`!
     3. Run a **1-step ReSTIR DI pass** (combine the current candidate with the reservoir reprojected via `gMotion` from the previous frame + 2–3 spatial neighbours within 8 px).
     4. Check visibility to the chosen glowing block with a **fast single-ray `Voxel DDA` (`traceVoxelVisibility`)** over `voxel_occupancy` + `voxel_supermask`!
   - **Result:** on a 30 m indoor wall and at night outdoors, direct light and shadows from glowing stone hit **exactly where they should** — no "floating blobs" or "waves".

---

### Step 5. Secondary GI (`860×360` Voxel DDA + `3D IRC`) and fast `SVGF` denoiser (`~2.2 ms`)
**Goal:** soft multi-bounce lighting (color bleeding) + clean denoise in `~2.2 ms` (instead of `5 ms` for `NRD` and `36 px` blur for `iterationRP`).

1. **Port proven GLSL passes from `radiante-hybrid`:**
   - `irc_update.comp` (`128×128×128`, 1/4 of voxels per frame, EMA accumulation + trilinear read with `filter = linear`).
   - `diffuse_gi_dda.comp` (`860×360` half-res: 6 Screen-Space Tracing steps on `gDepth` for contact AO in corners + up to 36–48 `Voxel DDA` steps via `voxel_supermask` + trilinear `IRC`).
   - `specular_hybrid.comp` (`1720×720`: for `roughness < 0.35` — 8 SST steps + `Voxel DDA`; for matte surfaces ≥ 0.35 — quick `sky + IRC` lookup, no heavy rays).
2. **Write a lightweight compute denoiser `svgf_denoise.comp` (at `1720×720`, NO `NRD`):**
   - Works in **demodulated space** (`irradiance = totalLight / max(gAlbedo, 0.05)`) so textures are not blurred!
   - **Pass 1 (`svgf_temporal.comp`):** reproject the previous frame via `gMotion`, reject disocclusions by depth (`gDepth`) and normal (`gNormalMat`), accumulate history up to `24–32` frames, and track local variance (`moments`).
   - **Passes 2–4 (`svgf_atrous.comp`, exactly 3 iterations with step `1, 2, 4` px — not 8 passes up to 36 px like `iterationRP`!):** edge-stopping weights by normal, depth and variance. Time: **`~1.0–1.4 ms`** instead of `5 ms` for `NRD`!
   - After denoising, multiply by `gAlbedo` again and add `gEmissive`.

---

### Step 6. Half-res volumetric clouds and froxel fog (`~0.4 ms`)
1. `cloud_halfres.comp` (`860×360`): early-out for non-sky pixels (`gDepth < 1.0` across the 2×2 quad — costs ~0.05 ms in forest!), 8–10 `NUBIS` steps with blue-noise jitter + temporal reprojection.
2. `froxel_fog.comp` (`128×64×128`): 8 volume steps sampling sun shadows from the `Shadow Map` + block light from `LightGrid` → composite into `HDR Color` (`1720×720`) before the upscaler!

---

### Step 7. Single upscaler `1720×720 → 3440×1440` (`FSR 3` primary + optional `DLSS 3 CNN`) and `ToneMapping + HUD`
**Goal:** crisp `3440×1440` image in exactly **one** upscale pass, with no blur.

1. **Build a pure-FOSS native core `native/upscaler/` (`CMake` -> `libvulkanmod_upscaler.so`) plus an optional external DLSS plugin:**
   - **Option A (primary fast upscaler, pure FOSS) — AMD FidelityFX FSR 3.1.4 (Vulkan backend + `R8_UNORM` reactive mask):**
     - Takes `VkImage` (`HDR Color 1720×720`, `gDepth 1720×720`, `gMotion 1720×720`, `reactiveMask`), plus `jitter`, `reset`, `near/far/fov`.
     - Outputs sharp `3440×1440` HDR in `~2.5–3.5 ms` (no heavy Transformer). Contains no proprietary DLSS SDK code.
   - **Option B (optional external `dlopen` plugin, `-DVULKANMOD_BUILD_DLSS_PLUGIN=ON`) — `libvulkanmod_dlss_plugin.so` for NVIDIA DLSS Super Resolution:**
     - Never bundled in the mod JAR; loaded at runtime via `-Dvulkanmod.hybrid.dlssPluginPath=<path>`.
     - **Critical:** in DLSS SDK **4 / v310.9.16**, the old CNN presets `A–D` were removed and the default is the heavy Transformer (`~7.6 ms` on an RTX 2070 Super!). So the plugin explicitly requests CNN presets (`C`/`E`) and falls back to `Default` if rejected by the driver.
     - **SIGSEGV protection on Linux (no `-Xss4m` requirement):** run all `NVSDK_NGX_VULKAN_GetFeature*Requirements`, `Init`, and `Create` calls in C++ on a dedicated worker `pthread` with a **`4 MiB` stack (`pthread_attr_setstacksize`)** — the game never crashes on the default 1 MB JVM stack!
     - Forward instance/device extensions from `NVSDK_NGX_VULKAN_GetFeature*ExtensionRequirements` into [Vulkan.java](src/main/java/net/vulkanmod/vulkan/Vulkan.java) at startup.
2. **Final output to `SwapChain` (`3440×1440`):**
   - `tonemap.comp` (`HDR 3440×1440 → sRGB SwapChain`): **AgX** tonemapping + exposure adaptation + 3-level bloom.
   - Draw vanilla HUD, chat, text and crosshair on top of the `SwapChain` at native `3440×1440`.

---

### Step 8. Benchmarks on RTX 2070 Super (`3440×1440`) and port to Minecraft `26.1.2`
1. **Measurements on `1.21.11` (via `GpuPassProfiler`) on 4 reference scenes (`1720×720 → 3440×1440`, no double upscale):**
   - Large hall with glowing stone (15–35 m): verify **no "floating" shadows or waves** + `avg FPS >= 70`.
   - Night in open terrain with distant light sources.
   - Dense forest (13–16 chunks): verify `avg FPS >= 60–70` and `1% low >= 50`.
   - Daytime field + water + clouds + fog: **A/B compare `FSR 3` vs `DLSS 3 CNN (`Preset C` / `E`)`** for upscale pass milliseconds and image quality.
2. **Port to `Minecraft 26.1.2`:**
   - Only after the `1.21.11` version reliably delivers 70+ FPS and a clean image, port this clean `VulkanMod` fork from `1.21.11` to **`26.1.2`** Gradle/mappings/mixins (following the MC 26.x renderer changes already validated in the project).
