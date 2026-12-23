# Анализ и план внедрения аппаратных RT-ядер в VulkanMod Hybrid Path Tracer

> **Целевой профиль (Приоритет №1):** **NVIDIA Turing (GeForce RTX 2070 Super, 8 GB VRAM, 40 RT Cores 1-го поколения)**, целевая производительность **70+ FPS @ 3440×1440** (`RENDER_SCALE = 0.5` → внутреннее разрешение `1720×720` = `1.24M` px; half-res `860×360` = `309.6K` px).
> **Совместимость и масштабирование:** автоматическое ускорение на Ampere / Ada / Blackwell (RTX 30/40/50) и AMD RDNA 2/3/4 (с опциональным HW `VK_EXT_opacity_micromap` там, где он ускорен аппаратно), плюс безупречный fallback на существующий DDA-путь для GPU без RT-ядер.
> **Статус документа:** Перепроверено по исходному коду ветки `hybrid-path-tracer` и спецификации Vulkan 1.2 / Khronos RT.

---

## 1. Executive Summary

1. **API — строго `VK_KHR_ray_query` (inline RT), а НЕ `VK_KHR_ray_tracing_pipeline`.**
   - Использует те же аппаратные RT-ядра / Ray Accelerators, но не требует Shader Binding Table (SBT), переключения bind-point и переписывания конвейера.
   - Напрямую встраивается в уже оптимизированные **Window A / Window B** ([HybridWorldRenderer.java](src/main/java/net/vulkanmod/vulkan/hybrid/HybridWorldRenderer.java)), сохраняя выигрыш `-19%..-26%` GPU wall-time от перекрытия compute-проходов.
2. **Структура ускорения — Zero-Copy Per-Section Triangle BLAS, а НЕ процедурные AABB / кирпичи.**
   - Существующий формат `COMPRESSED_TERRAIN_HYBRID` ([CustomVertexFormat.java](src/main/java/net/vulkanmod/render/vertex/CustomVertexFormat.java), stride `20 B`) хранит позиции в виде `4 × INT16` (`pos * 2048 - 8192`), что **побитово совместимо с `VK_FORMAT_R16G16B16A16_SNORM`**.
   - Треугольные BLAS (`VK_GEOMETRY_TYPE_TRIANGLES_KHR`) с `VK_GEOMETRY_OPAQUE_BIT_KHR` дают **100% аппаратный обход BVH + Ray-Triangle + TerminateOnFirstHit внутри RT-ядер** без возвратов в SM (в отличие от AABB-кирпичей вроде *BrickTrace*, которые на Turing создают RT Core ↔ SM roundtrips и не разгружают CUDA-ядра).
3. **Гибридная модель данных:**
   - Сохраняем `128³` `voxelOccupancy` / `voxelAlbedoEmit` / `LightGrid` / `IRC` для мгновенных `O(1)` проверок воды (`isVoxelWaterOcc`), тумана (`BlockFog`) и дешёвого zero-atlas hit-shading внутри `±64 м`.
   - RT-ядра заменяют программные DDA-лучи и расширяют освещение, GI и отражения на **`192–256 м`**.
4. **Принцип «Turing-First»:**
   - Отключаем по умолчанию программную эмуляцию `VK_EXT_opacity_micromap` на Turing (включается только на HW-OMM архитектурах Ada+ / современных RDNA).
   - Используем двухэтапный аппаратный `cullMask` fast-path без `any-hit` циклов для листвы и витражей.
   - Жёстко контролируем VGPR / register pressure в фрагментных и compute-шейдерах и агрессивно используем **BLAS Compaction** для экономии VRAM и повышения hit-rate L2-кэша.

```text
Текущий путь (0% нагрузки на RT-ядра, 100% на SM ALU + TEX/L1):
  ShadowMap (4096² + 2048²/4f + 1024²)
  → MrtGbuffer (1720×720)
  → Window A: restir_di_temporal | irc_update (DDA) | froxel_inject (40x raw) | block_fog_vol (4x48 DDA) | cloud_halfres
  → Window B: direct_lighting (96+48 DDA) | froxel_raymarch | block_fog_march
  → diffuse_gi_dda (SST6 + 48+16 DDA) → gi_prefilter → SVGF → volumetric_composite
  → TranslucentPass (SSR 43 + 24 DDA + 4×28 DDA, без supermask) → Upscaler → PostFX

Целевой гибридный RT-путь (Turing-First, параллельная работа SM + 40 RT Cores):
  [computeQueue / Async] Section BLAS Build + 2-frame Deferred Compaction (Zero-Copy SNORM)
  [graphicsQueue]        Ring-buffered TLAS Rebuild (64-block anchor, 0x01/0x02/0x04/0x08)
  → Near CSM 2048² (только в RT_MODE=HYBRID; 0 мс в RT_MODE=FULL на HW-OMM GPU)
  → MrtGbuffer (1720×720)
  → Window A: restir_di_temporal | irc_update [RT] | froxel_inject [RT] | block_fog_vol [RT] | cloud_halfres
  → Window B: direct_lighting [RT] | froxel_raymarch | block_fog_march
  → diffuse_gi_dda [SST6 → RT + BDA>64m] → gi_prefilter → SVGF
  → [Phase 4A] rt_specular_half (860×360, masked glossy/wet)
  → volumetric_composite (+ RT specular)
  → TranslucentPass (SSR → loop-free RT rayQuery) → Upscaler → PostFX
```

---

## 2. Результаты детальной перепроверки первичного отчёта (Audit & Corrections Log)

При построчной проверке исходников VulkanMod и спецификации Vulkan подтверждены ключевые решения и выявлены **8 критических уточнений / багов**, учтённых в плане:

### 2.1. Подтверждена математическая точность Zero-Copy `VK_FORMAT_R16G16B16A16_SNORM`
- **Факт в коде:** в [VertexBuilder.java](src/main/java/net/vulkanmod/render/vertex/VertexBuilder.java) (`CompressedVertexBuilder`, стр. 104–112) и `HybridCompressedVertexBuilder` (stride = `20` байт):
  - байты `0..5`: `sX, sY, sZ = (short)(pos * 2048.0f - 8192.0f)` (`POS_OFFSET = -4.0f`, `POS_CONV_MUL = 2048.0f`);
  - байты `6..7`: упакованный свет `Position.a` (`INT16`);
  - байты `8..19`: `UV0` (`4 B`), `Color` (`4 B`), `PackedAttr` (`4 B`: normal `0..23`, `matId 24..27`, `emission 28..31`).
- **Контракт Vulkan Spec (`VkAccelerationStructureGeometryTrianglesDataKHR`):** для 4-компонентного формата `VK_FORMAT_R16G16B16A16_SNORM` билдер BVH читает **только `(R, G, B)`**, **полностью игнорируя 4-й компонент (`Position.a`)**, и сдвигается по `vertexStride = 20`.
- **Проверка диапазона без клампинга `-32768`:** для всех координат внутри секции `pos ∈ [-4, +19.999]`, `s ∈ [-16384, +32766]`. Значение `-32768` никогда не достигается, поэтому аппаратное декодирование `s / 32767.0` строго линейно и битово точно.
- **Точная `VkTransformMatrixKHR` (3×4) для инстанса секции в TLAS:**
  $$\text{scale} = \frac{32767.0}{2048.0} = 15.99951171875, \qquad \text{translate} = (\text{secOrigin} + 4.0 - \text{tlasAnchor})$$
- **Обязательное условие:** TLAS использует **64-блоковый snapped local anchor** (по аналогии с [ShadowMap.java](src/main/java/net/vulkanmod/vulkan/hybrid/ShadowMap.java)), а в шейдерах `rayOriginTlas = camRelPos + tlasCamOffset.xyz`, чтобы исключить потерю точности FP32 вдали от спавна.
- *Runtime-проверка обязательна:* `vkGetPhysicalDeviceFormatProperties(physicalDevice, VK_FORMAT_R16G16B16A16_SNORM)` должен содержать флаг `VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR` (поддерживается на всех Turing/Ampere/Ada/Blackwell и RDNA 2/3/4).

### 2.2. Найден реальный баг в `SpirvCompiler.java:70`
- **Текущий код ([SpirvCompiler.java](src/main/java/net/vulkanmod/vulkan/shader/SpirvCompiler.java#L70)):**
  ```java
  shaderc_compile_options_set_target_env(opts, shaderc_env_version_vulkan_1_2, VK12.VK_API_VERSION_1_2);
  ```
  Во второй параметр (`target`, ожидает `shaderc_target_env_vulkan`) по ошибке передан enum версии `shaderc_env_version_vulkan_1_2`!
- **Исправление (Фаза 0):**
  ```java
  shaderc_compile_options_set_target_env(opts, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
  shaderc_compile_options_set_target_spirv(opts, shaderc_spirv_version_1_5);
  ```
  Без этого `#extension GL_EXT_ray_query : require` (требует SPIR-V 1.4+) может компилироваться некорректно или падать с ошибкой `shaderc`.

### 2.3. Исправление по `COLORED_GLASS` (`TerrainRenderType.TRANSLUCENT`)
- В первичном отчёте предполагалось, что витражи лежат отдельно, но в [DrawBuffers.java](src/main/java/net/vulkanmod/render/chunk/buffer/DrawBuffers.java) **вода, лёд, слизь, мёд, порталы и цветное стекло смешаны в одном `AreaBuffer` типа `TRANSLUCENT`** (с сортируемым `!buffer.autoIndices` индексным буфером).
- **Скорректированный дизайн:**
  - `SOLID` (`cullMask = 0x01`) и `CUTOUT` (`cullMask = 0x02`) — **100% Zero-Copy** с существующим статическим `QuadsIndexBuffer` (`UINT16` для `<= 65536` вершин, иначе `quadsIntIndexBuffer` `UINT32` из [AutoIndexBuffer.java](src/main/java/net/vulkanmod/vulkan/memory/buffer/index/AutoIndexBuffer.java)).
  - `COLORED_GLASS` (`cullMask = 0x04`) — при `BuildTask` / `DrawBuffers.upload` выделяем только квады с `matId == MAT_STAINED_GLASS (6)` (лишь для `< 1%` секций, где `vox.hasColoredGlass() == true`) в компактный отдельный буфер и строим из него лёгкий BLAS.

### 2.4. Исправление по `VK_EXT_opacity_micromap` (OMM) на Turing
- Драйвер NVIDIA `525+` действительно **экспонирует** `VK_EXT_opacity_micromap` на Turing (RTX 2070 Super), однако у Turing **нет аппаратного OMM-движка** — расширение выполняется через программную эмуляцию на шейдерных ядрах и часто работает медленнее/менее предсказуемо, чем без него.
- **Политика «Turing-First»:**
  - Автоматически включать OMM **только** на архитектурах с аппаратным OMM (Ada RTX 40+, Blackwell RTX 50+, и RDNA 3+/4 с HW OMM; переопределение через `-Dvulkanmod.hybrid.rtOmm=auto|on|off`). На Turing по умолчанию **OFF**.
  - **Turing Cutout Fast-Path (0 any-hit, 0 texture fetches):**
    - Не-окклюдящий `MAT_FOLIAGE` (цветы, трава, посевы — аналог `vtype == 3`) вообще **не включаем** в RT BLAS.
    - Листву (`MAT_LEAVES`) помещаем в `cullMask = 0x02` и собираем **с флагом `VK_GEOMETRY_OPAQUE_BIT_KHR`**.
    - Двухэтапный полностью аппаратный запрос:
      1. Ray 1 (`0x01 | 0x08`, `Opaque | TerminateOnFirstHit`) → при попадании сразу `vec3(0.0)`.
      2. Ray 2 (`0x02`, `Opaque | TerminateOnFirstHit`, запускается только если Ray 1 не попал) → мягкое затухание `0.45` (или 2-шаговое `0.45²`), что воспроизводит текущую модель `vtype == 2` на максимальной скорости RT-ядер Turing!
    - Структурный cutout (двери, люки, железные решётки) остаётся геометрически точным.

### 2.5. Уточнение по `VK_KHR_ray_tracing_position_fetch` (`ALLOW_DATA_ACCESS_KHR`) на Turing
- Поддерживается на Turing (драйвер `525+/531+`). Флаг `VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR` немного увеличивает некомпактный BLAS, но **обязательно комбинируется с `ALLOW_COMPACTION_BIT_KHR`** (возвращает 30–50% памяти).
- Позволяет получать точную геометрическую нормаль (`normalize(cross(p1 - p0, p2 - p0))`) **без чтения вершинного буфера** для попаданий внутри `±64 м` (где цвет и эмиссия берутся из `voxelAlbedoEmit`). Для дальних попаданий (`> 64 м`) `SectionVertexMetaBuf` (BDA) даёт `PackedAttr` + `UV0` + `PackedColor`.
- Выносим под флаг `-Dvulkanmod.hybrid.rtPositionFetch=true|false` для A/B-профилирования на вашей RTX 2070 Super (если на Turing окажется выгоднее читать `PackedAttr` напрямую через BDA, можно переключить одной настройкой).

### 2.6. Критический catch по воде и `MrtGbuffer` (исправление архитектуры Фазы 1)
- **Факт в коде:** `MrtGbuffer` намеренно **пропускает `TRANSLUCENT`** (`LevelRendererMixin.renderSectionLayer`). Следовательно, **до запуска `TranslucentPassManager` глубины и нормалей воды не существует!**
- Невозможно запустить half-res compute-проход отражений воды *перед* `TranslucentPassManager` без дополнительного прохода растеризации воды.
- **Скорректированный оптимальный дизайн:**
  - В **Фазе 1** сохраняем однопроходный `terrain_translucent.fsh` (dual-source blend), заменяя тяжёлые неакселерированные циклы `traceWaterVoxelRefl` (24 шага без supermask) и `traceWaterVoxelVis` (до `4×28 = 112` шагов без supermask) на **ультра-лёгкие, безытерационные (`Opaque | TerminateOnFirstHit`, без `while(rayQueryProceedEXT)` и без BDA)** вызовы `rayQueryEXT` строго внутри веток `if (ssr.a < 0.99)` / `if (ggx > 0.001)`. Удаление живых переменных циклов DDA (`tMax`, `tDelta`, `voxel`, `stepDir`) удерживает давление на регистры VGPR на прежнем или **более низком** уровне!
  - В **Фазе 4A** непрозрачные глянцевые отражения (`rt_specular_half.comp`, `860×360`) читают готовый `MrtGbuffer` напрямую — **0 дополнительных геометрических проходов**.

### 2.7. Синхронизация `UploadManager` (`transferQueue`), `computeQueue` и `AreaBuffer.reallocate()`
- `UploadManager` ([UploadManager.java](src/main/java/net/vulkanmod/render/chunk/buffer/UploadManager.java)) записывает загрузки в `transferQueue` и синхронизируется по fence до начала кадра.
- **`AreaBuffer.reallocate()`** не инвалидирует уже собранные BLAS (по спецификации Vulkan собранный BLAS самодостаточен и не хранит указатель на `VertexBuffer`). Обновлять нужно только 1 запись `uint64` `vertexAddr` в таблице `SectionVertexMetaBuf` (если BDA-чтение вершин используется в Фазах 2 / 4).
- Для выноса сборки BLAS и compaction на уже существующую, но простаивающую **`DeviceManager.computeQueue`** ([DeviceManager.java](src/main/java/net/vulkanmod/vulkan/device/DeviceManager.java)):
  - На RT-буферах (или только для `staging/scratch/BLAS pool`) задаём `VK_SHARING_MODE_CONCURRENT` с `[graphicsFamily, computeFamily]` (на NVIDIA/AMD это не имеет штрафа для буферов и убирает лишние queue ownership transfers).
  - Синхронизацию `computeQueue → graphicsQueue` делаем через **`timelineSemaphore`** (Vulkan 1.2 core).
  - **Поэтапный запуск:** в **Фазе 0a** собираем BLAS синхронно на `graphicsQueue` (жёсткий кап `8` BLAS/кадр = `< 0.2 мс`) для чистой отладки VVL без гонок; в **Фазе 0b** включаем асинхронный offload на `computeQueue` с перекрытием с `GBUFFER` / `UPSCALER`.

### 2.8. Инварианты кодовой базы (`DescriptorSets`, `ShaderContractTest`, `cave_leak`, non-RT fallback)
- **0 `vkUpdateDescriptorSets`/кадр:** создаём ring-буфер из `framesNum` фиксированных handle `VkAccelerationStructureKHR` (TLAS перестраивается in-place; переаллокация только при росте вместимости инстансов). В `DescriptorSets.CachedSet` добавляем массив `long[] asHandles` для трекинга поколения/handle AS.
- **Инвариант `0% cave_leak`:** на **всех** инстансах террейна в TLAS обязательно выставляем **`VK_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR`** (и НЕ передаём `gl_RayFlagsCullBackFacingTrianglesEXT` в `rayQuery`), чтобы односторонние потолки пещер (нормаль вниз) надёжно блокировали лучи вверх — полный аналог `disableCull()` в `ShadowMap.java`.
- **Fallback и компиляция:** шейдеры собираются в два варианта через `#define HYBRID_USE_RT 0` / `1` (в не-RT варианте вообще не эмитятся SPIR-V capability `RayQueryKHR`). Обе ветки валидируются `glslangValidator`.
- Все изменения UBO/SSBO отражаются в [params.glsl](src/main/resources/assets/vulkanmod/shaders/include/hybrid/params.glsl), `PARAMS_BYTES`, `ParamWriter.finish(...)` и [ShaderContractTest.java](src/test/java/net/vulkanmod/vulkan/hybrid/ShaderContractTest.java), а перед записью в `B10G11R11_UFLOAT_PACK32` сохраняется `sanitizeRgb` / `sanitizeFloat`.

---

## 3. Аудит текущих узких мест, VRAM-бюджет и матрица возможностей GPU

### 3.1. Текущий бюджет программных лучей и выборок (`3440×1440`, internal `1720×720`)

| Проход / Шейдер | Потоков / Разрешение | Текущие трассы / выборки | Узкое место на Turing (SM / TEX / VRAM) |
| --- | --- | --- | --- |
| `direct_lighting.comp` | `1720×720` (`1.24M`) | 1 `traceVoxelVisibility` (**до 96 шагов DDA** + sub-voxel) + 9 `textureGather` + 9 `texelFetch` (граница каскадов) + до 48 шагов `isSunBlockedInVoxels` | Высокая дивергенция длин лучей, thrashing 3D-текстуры `voxelOccupancy`, нет теней от мобов от факелов |
| `diffuse_gi_dda.comp` | `860×360` (`309.6K`) | 6 шагов `SST` + **до 48 шагов DDA** + **до 16 шагов `traceWinVisibility`** + 1 `shadowMap` + 1 `inIrc` | Случайные направления полусферы рвут L1/L2 кэш; **жёсткий обрыв GI на ±64 м** |
| `irc_update.comp` | `128³/4` (`524K`, ~80–150K актив.) | 1 сферический луч **до 24 шагов DDA** + **до 16 шагов `traceWinVisibility`** + `shadowMap` | Конкуренция за 3D TEX-блоки внутри Window A/B |
| `terrain_translucent.fsh` | Forward full-res | Вода: **43 `GDepth` (SSR)** + **24 шага DDA (без supermask)** + **до `4×28 = 112` шагов DDA (без supermask)** + 8 `BlockFog` + `2×4` `ShadowMap` | Самый тяжёлый фрагментный шейдер; плохие off-screen отражения; нет отражений на льду/стекле |
| `block_fog_volume_update.comp` | `128×64×128/16` (`65.5K`) | До **4 лучей × 48 шагов DDA** = до `262K` лучей/кадр | Высокая нагрузка в Незере / залах с факелами внутри Window A |
| `froxel_inject.comp` | `128×64×64` (`524K`) | `shadowMap` + `shadowMapFar` + 12 шагов `evalVoxelSunFallback` + **до 40 сырых `texelFetch` вверх** (`evalCeilingSkyFactor`, без supermask) | Затенённые и подводные froxel-ы массово читают 3D-текстуру без кирпичного ускорения |
| `ShadowMap.java` | `4096²` + `2048²/4f` + `1024²` | Двойная растеризация мира (`SOLID` `disableCull`, `CUTOUT`, `512` proxy) | Fillrate, CPU draw-batching, cascade seam, 4-frame lag, ~44 МБ VRAM |

### 3.2. VRAM-бюджет на RTX 2070 Super (8 GB)

| Ресурс | Текущий | С RT (Фазы 0–2) | С RT (Фаза 3 Hybrid) | С RT (Фаза 3 Full) |
| --- | --- | --- | --- | --- |
| G-Buffer, SVGF, GI, Volumetrics, IRC, Upscaler | ~0.85–1.10 GB | ~0.85–1.10 GB | ~0.85–1.10 GB | ~0.85–1.10 GB |
| `ShadowMap` (`4096²` D16 + `2048²` D16 + `1024²` RGBA8) | **44 MB** | 44 MB | **8 MB** (`2048²` only) | **0 MB** |
| Compacted Section BLAS (`radius = 12` чанков, ~2,500 секций / ~3.5M триангл.) | — | **110–160 MB** | 110–160 MB | 110–160 MB |
| Ring TLAS (`framesNum` буферов, до 4096 инстансов) + Scratch Pool | — | **20–28 MB** | 20–28 MB | 20–28 MB |
| `SectionVertexMetaBuf` + `COLORED_GLASS` mini-BLAS buffer | — | **4–8 MB** | 4–8 MB | 4–8 MB |
| Half-res RT Specular (`rt_specular_half`, Фаза 4A) | — | — | **4–6 MB** | 4–6 MB |
| **Итого доп. VRAM (net)** | `0 MB` | **+134..+196 MB** | **+102..+166 MB** | **+94..+158 MB** |
| **Общее потребление (из 8192 MB)** | `~1.0–1.2 GB` | `~1.15–1.35 GB` | `~1.1–1.3 GB` | `~1.1–1.3 GB` |

*(Вывод: на 8 GB RTX 2070 Super запас по VRAM колоссальный даже при увеличении `rtRadius` до 16 чанков.)*

### 3.3. Матрица аппаратных Vulkan RT-возможностей (приоритет — Turing)

| Расширение / Feature | Статус в плане | Turing (RTX 2070S) | Ampere (RTX 30) | Ada / Blackwell (RTX 40/50) | AMD RDNA 2 / 3 / 4 |
| --- | --- | --- | --- | --- | --- |
| `VK_KHR_acceleration_structure` | Обязательно | HW | HW | HW | HW |
| `VK_KHR_ray_query` | Обязательно | HW (40 RT Gen 1) | HW (Gen 2) | HW (Gen 3/4) | HW (Ray Accel.) |
| `VK_KHR_deferred_host_operations` | Обязательно | Треб. спеки | Треб. спеки | Треб. спеки | Треб. спеки |
| `bufferDeviceAddress` (VK 1.2) | Обязательно | HW | HW | HW | HW |
| `timelineSemaphore` (VK 1.2) | Обязательно (0b) | HW | HW | HW | HW |
| `VK_FORMAT_R16G16B16A16_SNORM` AS VB | Обяз. runtime check | Поддерживается | Поддерживается | Поддерживается | Поддерживается |
| `VK_KHR_ray_tracing_position_fetch` | Опц. (реком., флаг) | Поддерж. (driver 525+) | HW | HW | Поддерж. |
| `VK_KHR_ray_tracing_maintenance1` | Опц. (реком.) | Поддерж. | Поддерж. | Поддерж. | Поддерж. |
| `VK_EXT_opacity_micromap` (OMM) | Авто только HW-OMM | **OFF** (SW-эмуляция!) | **OFF** (SW-эмуляция) | **ON** (HW OMM engine) | Auto по драйверу/поколению |

---

## 4. Детальный план реализации ВСЕХ фаз (Фаза 0 → Фаза 4)

### Фаза 0 (0a + 0b) — Инфраструктура Vulkan RT, Zero-Copy BLAS, Compaction, Ring-TLAS и Async Compute

**Цель и приоритет для Turing:** построить надёжный, zero-copy фундамент с 0 VVL-ошибок, 0 `vkUpdateDescriptorSets`/кадр, 0% `cave_leak` и компактным footprint BLAS (экономия L2-кэша и VRAM на RTX 2070 Super).

#### Затрагиваемые и новые файлы
- **Исправление и расширение ядра:**
  - [SpirvCompiler.java](src/main/java/net/vulkanmod/vulkan/shader/SpirvCompiler.java): исправить баг стр. 70 (`shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2` + `shaderc_spirv_version_1_5`), добавить API передачи препроцессорных макросов (`HYBRID_USE_RT=0/1`, `HYBRID_RT_POSITION_FETCH=0/1`, `HYBRID_RT_OMM=0/1`).
  - [Device.java](src/main/java/net/vulkanmod/vulkan/device/Device.java): добавить query-структуры `VkPhysicalDeviceAccelerationStructureFeaturesKHR`, `VkPhysicalDeviceRayQueryFeaturesKHR`, `VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR`, `VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR`, `VkPhysicalDeviceOpacityMicromapFeaturesEXT`, `VkPhysicalDeviceAccelerationStructurePropertiesKHR`.
  - [DeviceManager.java](src/main/java/net/vulkanmod/vulkan/device/DeviceManager.java): добавить `rayQuerySupported`, `rtPositionFetchSupported`, `rtMaintenance1Supported`, `rtOmmHardwarePreferred` (авто-эвристика: OFF на Turing/Ampere `vendor==0x10DE`, проверку по `deviceName`/архитектурным флагам или явному CLI override), `rtSnormVertexSupported` (через `vkGetPhysicalDeviceFormatProperties`). Включать `bufferDeviceAddressEnabled = true` и `timelineSemaphore = true` при `rayQuerySupported` (не только при DLSS).
  - [VertexBuffer.java](src/main/java/net/vulkanmod/vulkan/memory/buffer/VertexBuffer.java), [IndexBuffer.java](src/main/java/net/vulkanmod/vulkan/memory/buffer/IndexBuffer.java), [AutoIndexBuffer.java](src/main/java/net/vulkanmod/vulkan/memory/buffer/index/AutoIndexBuffer.java): при `rayQuerySupported` добавлять `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` (+ `VK_SHARING_MODE_CONCURRENT` `[graphicsFamily, computeFamily]` для Фазы 0b).
  - [Pipeline.java](src/main/java/net/vulkanmod/vulkan/shader/Pipeline.java), [ComputePipeline.java](src/main/java/net/vulkanmod/vulkan/shader/ComputePipeline.java), [GraphicsPipeline.java](src/main/java/net/vulkanmod/vulkan/shader/GraphicsPipeline.java), [DescriptorSets.java](src/main/java/net/vulkanmod/vulkan/shader/DescriptorSets.java): новый `AccelerationStructureDescriptor` (`VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`, `VkWriteDescriptorSetAccelerationStructureKHR` в `pNext`), пул `VkDescriptorPoolSize`, поле `long[] asHandles` в `DescriptorSets.CachedSet` для сохранения **0 `vkUpdateDescriptorSets`/кадр**.
  - [HybridConfig.java](src/main/java/net/vulkanmod/vulkan/hybrid/HybridConfig.java): добавить `RtMode` (`OFF`, `HYBRID`, `FULL`), `RT_RADIUS_CHUNKS` (default `12`, `[6, 20]`), `RT_POSITION_FETCH` (default `true`), `RT_OMM_MODE` (`AUTO`, `ON`, `OFF`), `RT_ASYNC_BUILD` (default `true` после 0b); CLI флаги `-Dvulkanmod.hybrid.rtMode`, `-Dvulkanmod.hybrid.rtRadius`, `-Dvulkanmod.hybrid.rtPositionFetch`, `-Dvulkanmod.hybrid.rtOmm`, `-Dvulkanmod.hybrid.rtAsyncBuild`.
  - [GpuPassProfiler.java](src/main/java/net/vulkanmod/vulkan/GpuPassProfiler.java): добавить `Pass.RT_AS_BUILD`.
- **Новый пакет `net.vulkanmod.vulkan.hybrid.rt`:**
  - `RtAccelerationManager.java` — главный координатор жизненного цикла (`init`, `update`, `resetWorldState`, `recreateForFrames`, `cleanUp`, `getCurrentTlasHandle`, `getTlasCamOffset`).
  - `SectionBlasPool.java` — VMA sub-allocator (блоки по `64 MiB` с `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`), переиспользуемый `16 MiB` scratch buffer (выравнивание по `minAccelerationStructureScratchOffsetAlignment`), ring-буфер `VkQueryPool(VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)`, очередь отложенной компактификации через 2 кадра (без CPU-stall!).
  - `TlasBuilder.java` — 64-блоковый anchor, ring-буфер из `framesNum` фиксированных `VkAccelerationStructureKHR` + `instanceBuffer` (`HOST_MEM` / mapped, `64 B` на инстанс), единый shared BLAS единичного куба `[0,1]³` для мобов/BlockEntity (`0x08`, до `64` инстансов из `MovingEntityTracker`/`ShadowMap`).
  - `ColoredGlassBlasBuffer.java` — компактный экстрактор квадов `matId == MAT_STAINED_GLASS (6)` (вызывается только когда `vox.hasColoredGlass() == true`).
- **Хуки жизненного цикла:** `DrawBuffers.upload()` / `RenderSection.reset()` / `ChunkArea.releaseBuffers()` помечают секцию dirty/freed в lock-free очереди `RtAccelerationManager` (при `AreaBuffer.reallocate()` обновляется только запись `vertexAddr` в таблице для Фаз 2/4). Хук в `HybridWorldRenderer.endGbufferAndComposite()` (до Window A) и в `Renderer.applyPendingHybridToggle()`.

#### Этапы 0a и 0b
- **Фаза 0a (Sync Bring-Up на `graphicsQueue`):** лимит `8` BLAS build/кадр (приоритет по квадрату расстояния до камеры) + `16` compactions/кадр + полный rebuild TLAS (`~0.12–0.25 мс`). Цель: 0 VVL ошибок, проверка `cave_leak` и памяти.
- **Фаза 0b (Async Compute на `DeviceManager.computeQueue`):** выносим BLAS build и compaction на `computeQueue`, синхронизируем через `timelineSemaphore` (Wait перед Window A на `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR`, Signal после compaction; перенос TLAS-сборки остаётся в начале `graphicsQueue` или также на `computeQueue` в зависимости от замера). На Turing это полностью прячет стоимость стриминга новых чанков за `GBUFFER` и `UPSCALER`.

#### Ключевые параметры BLAS / TLAS
- Флаги BLAS: `PREFER_FAST_TRACE_BIT_KHR | ALLOW_COMPACTION_BIT_KHR` (+ `ALLOW_DATA_ACCESS_KHR` при `RT_POSITION_FETCH`).
- Флаги геометрии: `SOLID (0x01)` → `VK_GEOMETRY_OPAQUE_BIT_KHR`; `LEAVES (0x02)` → `VK_GEOMETRY_OPAQUE_BIT_KHR` (на Turing/без OMM) либо без `OPAQUE` с attached OMM (на Ada+/HW OMM); `COLORED_GLASS (0x04)` → `NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR`.
- Флаги инстансов террейна: **`VK_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR`** (обязательно для `0% cave_leak`!).
- Флаги TLAS: `PREFER_FAST_TRACE_BIT_KHR` (полный rebuild каждый кадр, без refit — для 2,000–4,000 инстансов быстрее и качественнее BVH).
- Sync2 барьер после сборки TLAS:
  - `srcStage = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR`, `srcAccess = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR`
  - `dstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR`, `dstAccess = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR`.

#### Критерии приёмки Фазы 0
- `glslangValidator` зелёный, `./gradlew --console=plain build` зелёный (включая новый `RtTransformMathTest` на точность `R16G16B16A16_SNORM`).
- `runClient -Dvulkanmod.validation=true -Dvulkanmod.hybrid.rtMode=hybrid`: **0 VVL ошибок**.
- Лог `GpuPassProfiler`: `RT_AS_BUILD <= 0.25 мс` в steady-state (после загрузки чанков).
- Режим `rtMode=off` работает идентично базовой ветке.

---

### Фаза 1 — Quick Win: RT Block-Light Visibility + RT Water/Glass/Ice Reflections & Glints

**Цель и приоритет для Turing:** немедленно разгрузить SM TEX/ALU в самых «горячих» проходах (`direct_lighting.comp`, `block_fog_volume_update.comp`, `terrain_translucent.fsh`), получив чистый прирост FPS и резкий скачок качества теней/отражений без увеличения регистрового давления.

#### Изменяемые файлы
- GLSL:
  - Новый заголовок `shaders/include/hybrid/rt_common.glsl`: общие inline-хелперы `rtTraceShadowOpaque`, `rtTraceShadowTransmittance`, `rtTraceClosestOpaque`, константы `RT_MASK_SOLID (0x01)`, `RT_MASK_LEAVES (0x02)`, `RT_MASK_GLASS (0x04)`, `RT_MASK_ENTITY (0x08)`.
  - `shaders/include/hybrid/params.glsl`: добавить `vec4 tlasCamOffset` (`.w = rtFlags` bitfield: `bit 0 = rtActive`, `bit 1 = hasPositionFetch`, `bit 2 = hasColoredGlass`, `bit 3 = hasOmm`) в `HYBRID_DIRECT_LIGHT_PARAMS_FIELDS` (`352 → 368 B`) и `HYBRID_VOLUMETRIC_PARAMS_FIELDS` (`528 → 544 B`). Обновить `DirectLightManager.PARAMS_BYTES`, `VolumetricManager.PARAMS_BYTES`, `TranslucentUB` (`TranslucentTlasOffset4`, `TranslucentRtFlags4`) и `ShaderContractTest`.
  - [direct_lighting.comp](src/main/resources/assets/vulkanmod/shaders/hybrid/direct_lighting.comp) (`#if HYBRID_USE_RT`)
  - [block_fog_volume_update.comp](src/main/resources/assets/vulkanmod/shaders/hybrid/block_fog_volume_update.comp) (`#if HYBRID_USE_RT`)
  - [terrain_translucent.fsh](src/main/resources/assets/vulkanmod/shaders/hybrid/terrain_translucent.fsh) (`#if HYBRID_USE_RT`)
- Java: `DirectLightManager.java`, `VolumetricManager.java`, `BlockFogManager.java`, `TranslucentPassManager.java` (привязка `tlas` AS-дескриптора и передача `tlasCamOffset`/`rtFlags`).

#### Алгоритм и Turing-оптимизации
1. **`direct_lighting.comp` (`1720×720`):**
   - Заменяем 96-шаговый `traceVoxelVisibility` на двухэтапный hardware `rayQuery`:
     - **Этап 1 (95% отсечений):** `rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 0x01u | 0x08u, orig, 0.04, dir, tMax)` → `0` возвратов в SM. Если hit → `return vec3(0.0)`.
     - **Этап 2 (только если Этап 1 чист):** проверяем `0x02u` (листва, `Opaque | TerminateOnFirstHit` → `T *= 0.45`, или HW OMM на Ada+), и если `hasColoredGlass` (`(rtFlags & 4u) != 0`), один запрос по `0x04u` с окрашиванием через `voxelAlbedoEmit` в точке попадания (`hitT`) — **нулевое чтение атласа!**
   - Заменяем 48-шаговый `isSunBlockedInVoxels` (вызывается для `skyLight <= 0.01`) на 1 запрос `0x01u | 0x08u` с `Opaque | TerminateOnFirstHit`.
2. **`block_fog_volume_update.comp` (`65.5K × до 4 лучей` в Window A):**
   - Заменяем 48-шаговый `traceVoxelVisibility` на тот же двухэтапный `rtTraceShadowTransmittance` (разгружает TEX-блоки Window A).
3. **`terrain_translucent.fsh` (вода + лёд + витражи):**
   - *Строго сохраняем однопроходный dual-source blend и не раздуваем VGPR!*
   - Заменяем `traceWaterVoxelRefl` (24 шага без supermask) внутри `if (ssr.a < 0.99)` на 1 безытерационный `rayQuery` (`tMax = 192.0`, `0x01u | 0x02u | 0x08u`, `gl_RayFlagsOpaqueEXT`) → в пределах `±64 м` читаем `VoxelAlbedoEmit` + `sampleIrcAirOnly` (настоящее освещённое отражение!), за `64 м` — мягкий градиент с небом/туманом до готовности `SectionVertexMetaBuf` в Фазе 2.
   - Заменяем `traceWaterVoxelVis` (до `4×28` шагов без supermask) внутри `evalWaterLightGridSpec` на 1 `rayQuery` (`0x01u | 0x08u`, `Opaque | TerminateOnFirstHit`).
   - Добавляем лёгкое RT-отражение для `MAT_TRANSLUCENT_GEL` (лёд) и `MAT_STAINED_GLASS` только при косом угле (`fresnel > 0.14`, отсекает дешёвые фронтальные пиксели).

#### Ожидаемый эффект и верификация
- **RTX 2070 Super (`3440×1440`):** **`+0.5 .. +1.8 мс` (ускорение)** в сценах `hall`, `night`, `cave`, `nether`, `showcase`, `underwater`.
- **Качество:** тени от факелов/лавы/порталов учитывают ступени, заборы, сундуки, двери и **мобов**; отражения воды/льда/стекла уходят до `192 м` вместо 24 кубов.
- **Проверка:** `glslangValidator` (оба варианта `HYBRID_USE_RT=0/1`), `./gradlew build`, VVL 0 ошибок, `benchScene=cave_leak` (0% утечек), A/B `GpuPassProfiler` (`DIRECT_LIGHT`, `TRANSLUCENT`) на `hall`, `night`, `showcase`, `forest`, `underwater`.

---

### Фаза 2 — Гибридный GI (`SST 6 шагов → RT Core`) и RT `irc_update.comp` (снятие лимита ±64 м)

**Цель и приоритет для Turing:** убрать главный источник 3D-cache thrashing (`diffuse_gi_dda.comp` и `irc_update.comp`), снять жёсткий потолок `±64 м` для GI и выжать максимум параллельной работы RT-ядер и ALU SM внутри Window A/B.

#### Новые и изменяемые файлы
- Java: `SectionVertexMetaBuffer.java` (в `hybrid/rt/`) — компактный SSBO (`ChunkArea` / `sectionSlot → uint64 vertexDeviceAddr, uint firstVertex, ivec3 sectionOrigin`), обновляемый при `DrawBuffers.upload()` и **`AreaBuffer.reallocate()`** (никаких перестроений BLAS при реаллокации!).
- GLSL:
  - `shaders/include/hybrid/params.glsl`: добавить `tlasCamOffset` + `rtFlags` в `HYBRID_GI_PARAMS_FIELDS` (`336 → 352 B`), обновить `GiManager.PARAMS_BYTES` и `ShaderContractTest`.
  - [diffuse_gi_dda.comp](src/main/resources/assets/vulkanmod/shaders/hybrid/diffuse_gi_dda.comp) (`#if HYBRID_USE_RT`)
  - [irc_update.comp](src/main/resources/assets/vulkanmod/shaders/hybrid/irc_update.comp) (`#if HYBRID_USE_RT`)
  - Добавить `GL_EXT_buffer_reference2` + `GL_EXT_ray_tracing_position_fetch` (под `#if HYBRID_RT_POSITION_FETCH`).

#### Алгоритм и Turing-оптимизации
1. **`diffuse_gi_dda.comp` (`860×360`, `309.6K` лучей):**
   - **Сохраняем 6-шаговый `SST` (`< 1.45 м`)** — ультрабыстрые ближние отскоки в L1 screen-space кэше, разгружают RT-ядра от коротких лучей!
   - При промахе `SST` → **1 аппаратный `rayQuery`** (`tMin = 0.06`, `tMax = rtRadiusBlocks`, `cullMask = 0x01u | 0x02u | 0x08u`, `Opaque`).
   - **Hit-shading (двухскоростной):**
     - Нормаль: через `rayQueryGetIntersectionTriangleVertexPositionsEXT` (`cross(p1 - p0, p2 - p0)`, разворот по `-rayDir`), без чтения `AreaBuffer`. (При `RT_POSITION_FETCH=0` — чтение 3×`PackedAttr` через BDA.)
     - Если hit **внутри `±64 м`**: быстрый `texelFetch(voxelAlbedoEmit)` + `sampleIrcAirOnly` + `shadowMap` (**0 обращений к атласу!**).
     - Если hit **за `±64 м`**: 1 BDA-чтение вершины (по `instanceCustomIndexEXT` + `primitiveIndexEXT` + барицентрикам) → `PackedColor` + `textureLod(atlas, uv, 4.0)` + `sunDir` видимость (в Фазе 3 — через `rayQuery`, пока через far shadow).
   - Вторичный луч к `LightGrid` (`traceWinVisibility`, 16 шагов) заменяем на 1 `rayQuery` (`0x01u | 0x08u`, `Opaque | TerminateOnFirstHit`).
2. **`irc_update.comp` (`128³/4`, перекрытие Window A и B в `GENERAL`):**
   - Заменяем 24-шаговый `traceIrcRay` + 16-шаговый `traceWinVisibility` на `rayQuery`!
   - Сохраняем поглощение воды (если стартовый воксель/луч пересекает `isVoxelWaterOcc`, применяем `vec3(0.45, 0.72, 0.84)` — проверка `O(1)` по соседней ячейке или флагу).
   - В Window A/B `irc_update` перестаёт конкурировать за 3D-текстурные юниты с `froxel_inject`, `cloud_halfres` и `block_fog_march`.

#### Ожидаемый эффект и верификация
- **RTX 2070 Super:** **`0.0 .. +0.7 мс`** в Window A/B + GI (при заметно меньшем шуме вдали).
- **RTX 30/40/50:** **`+0.8 .. +1.8 мс`**.
- **Качество:** реальный GI от гор, замков и светящихся построек на **`192–256 м`**, исчезают скачки яркости на границе ±64м, точные отскоки от лестниц/заборов/полублоков.
- **Бонус:** также обновляем hit-shading воды за `±64 м` в `terrain_translucent.fsh` через ту же лёгкую `SectionVertexMetaBuf` таблицу (горы/замки в отражениях получают реальный цвет).
- **Проверка:** `cave_leak` (0%), `cave_far`, `day`, `sunroom`, `forest`, `nether`, `end`, VVL 0 ошибок.

---

### Фаза 3 — Разгрузка `ShadowMap` (CSM) и `froxel_inject.comp`

**Цель и приоритет для Turing:** получить **крупнейший чистый выигрыш по FPS (`+1.0 .. +2.0 мс`) и VRAM (`-36 MB`) именно на RTX 2070 Super**, убрав тяжёлую часть CSM и дорогие программные проверки в `froxel_inject.comp`, при сохранении отдельного режима `RT_MODE = FULL` для GPU с аппаратным OMM.

#### Режим 3A — `RT_MODE = HYBRID` (По умолчанию для Turing / RTX 2070 Super)
- **Что удаляем / сжимаем:**
  1. **Полностью отключаем Far Cascade (`2048²` D16)**: `-8 МБ VRAM`, `0` дальних shadow draws, нет 4-кадрового лага и cascade seam!
  2. **Полностью отключаем `ColoredShadowMap` (`1024²` RGBA8)**: `-4 МБ VRAM`, `0` colored shadow passes! Цветные тени от витражей теперь даёт быстрый `rayQuery` только по `cullMask = 0x04u` (при `hasColoredGlassInRange`), причём на всю дальность видимости.
  3. **Снижаем Near CSM** с `4096²` → **`2048²`** (или настраиваемо): `-24 МБ VRAM`, **в 4× меньше fillrate** в `SHADOW_MAP`! Ближняя листва и 1-tap выборки в `froxel`/`irc`/`gi` остаются дешёвыми.
  4. **В `direct_lighting.comp`:** за `64 м` (`edgeDist >= 1.0`) вместо `sampleShadowFar3x3` (9 `texelFetch`) пускаем **1 когерентный солнечный `rayQuery`** (`0x01u | 0x02u | 0x08u`, `Opaque | TerminateOnFirstHit` — все лучи летят параллельно `sunDir`, поэтому hit-rate BVH-кэша максимальный!).
  5. **В `froxel_inject.comp`:** заменяем **40-шаговый сырой `evalCeilingSkyFactor`** и **12-шаговый `evalVoxelSunFallback`** на 1 вертикальный `rayQuery` вверх (`0x01u`, `Opaque | TerminateOnFirstHit`, `tMax = 64.0`) + 1 `rayQuery` по `sunDir` при выходе за near CSM.

#### Режим 3B — `RT_MODE = FULL` (Полный снос CSM; auto на Ada+/HW OMM, opt-in на Turing)
- **Полностью пропускаем `ShadowMap` pass** (`0.0 мс` GPU, `0` CPU draw-batching, **`-44 МБ VRAM`**).
- В `direct_lighting.comp`: 1 когерентный солнечный `rayQuery` на каждый освещённый пиксель (`dot(N, sunDir) > 0`), с лёгким Blue-Noise cone jitter `~0.5°` (физически точная мягкая полутень солнца, зависящая от расстояния до окклюдера!), фильтруемый лёгким temporal+bilateral проходом (или через существующий SVGF).
- **Листва:** на Ada+/HW-OMM — аппаратный `VK_EXT_opacity_micromap` (16×16 альфа-маски текстур листвы строятся 1 раз при загрузке ресурспака!). На Turing (без HW OMM) — fallback: `0x02` opaque дальше `24 м`, стохастический dither вблизи `<= 24 м`.
- **Froxels / IRC / GI:** `froxel_inject.comp` использует temporal stagger (1/2 или 1/4 обновления per-slice `rayQuery`), `irc_update` и `diffuse_gi_dda` — короткий солнечный `rayQuery`.

#### Ожидаемый эффект и верификация
- **RTX 2070 Super (`RT_MODE = HYBRID`):** **`+1.0 .. +2.0 мс` чистого прироста** (`SHADOW_MAP` в ~2–3× быстрее + уходят 40 raw-выборок в `froxel_inject` + 9 far PCF taps в `direct_lighting`), `-36 МБ VRAM`.
- **RTX 4070+ (`RT_MODE = FULL` + HW OMM):** **`+2.0 .. +3.5 мс`**, `-44 МБ VRAM`, полное отсутствие shadow acne / peter-panning / texel crawl.
- **Проверка:** `forest`, `day`, `showcase`, `cave_leak` (0%), `cave_far`, `sunroom`, `underwater`.

---

### Фаза 4 — Next-Gen качество в бюджете 70+ FPS (RT Specular + SHaRC)

**Цель и приоритет для Turing:** потратить **сэкономленные в Фазах 1–3 миллисекунды** на качественный скачок до уровня *Minecraft RTX / Full Path Tracing*, удерживая **70+ FPS @ 3440×1440**.

#### Фаза 4A — Half-Res Masked RT Specular Reflections (`rt_specular_half.comp`)
- **Сейчас в проекте:** непрозрачные поверхности на 100% Lambertian diffuse — зеркальных отражений нет вообще.
- **Архитектура:**
  - Новый compute-проход `rt_specular_half.comp` (`860×360`, запускается **после SVGF**, читает `MrtGbuffer` напрямую — 0 доп. геометрии!).
  - **Маскирование (ключ к скорости на Turing):** таблица шероховатости/металличности (маппинг по `matId` + опциональный wetness во время дождя; позже — LabPBR `_s` атлас без расширения `MrtGbuffer`). Лучи пускаются **только на глянцевых / металлических / рудных / полированных / мокрых пикселях** (`roughness < 0.65`) — обычно `< 25%` экрана (`< 80K` лучей/кадр → **`0.25–0.55 мс` на RTX 2070 Super**!).
  - **Гибрид `SSR → RT Core`:** для гладких поверхностей пробуем короткий SSR, при промахе — 1 `rayQuery` (`tMax = 160.0`) с тем же быстрым hit-shading (`voxelAlbedoEmit` + `inIrc` внутри `±64 м`, `SectionVertexMetaBuf` + `textureLod(4.0)` за `64 м`).
  - Лёгкий 1-проходный temporal + bilateral `specular_denoise.comp` (half-res, `< 0.15 мс`) → композитинг в `volumetric_composite.comp` + запись reactive mask для FSR3/DLSS (`hdrColor.a`), чтобы движущиеся отражения не оставляли шлейфов!

#### Фаза 4B — Эволюция `IRC → SHaRC` (Spatial-Hashed Radiance Cache)
- **Ограничение текущего `IRC`:** фиксированный `128³` 3D-объём (`16 МБ`, ровно `±64 м`, одинаковый шаг `1 блок` везде).
- **Архитектура `SHaRC` (подход NVIDIA):**
  - Open-addressing hash SSBO (`<= 16 МБ`, ~`1M` слотов по `16 B`: `vec3` накопленной radiance + `uint` weight/frame/hashTag).
  - **Адаптивный LOD размера ячейки по расстоянию от камеры:** `0.5 м` (0..24 м) → `1.0 м` (24..64 м) → `2.0 м` (64..128 м) → `4.0 м` (128..256 м)!
  - Обновляется разреженными RT-пробами с экспоненциальным EMA (заменяет `irc_update.comp` в Window A/B).
  - **Результат:** настоящий **multi-bounce GI на всю дальность прорисовки `256+ м`** при том же или меньшем расходе VRAM и GPU-времени (`~0.5–0.9 мс`).

---

## 5. Сводная таблица всех фаз и KPI

| Фаза | Содержание | Ожидаемая дельта на RTX 2070S (Turing) | Ожидаемая дельта на RTX 4070+ / RDNA3+ | Net VRAM | Визуальный эффект | Риск |
| --- | --- | --- | --- | --- | --- | --- |
| **Фаза 0a** | `SpirvCompiler` fix + `DeviceManager` RT + Zero-Copy `SNORM` BLAS + Compaction + Ring-TLAS (`graphicsQueue`, cap 8/f) | `-0.15 .. -0.25 мс` | `-0.08 .. -0.15 мс` | `+134..+196 MB` | Фундамент (0% `cave_leak`) | Средний |
| **Фаза 0b** | Вынос BLAS Build + Compaction на **`computeQueue`** (`timelineSemaphore`, overlap с `GBUFFER`/`UPSCALER`) | `~0.0 мс` доп. (скрыт стриминг) | `~0.0 мс` | `+0 MB` | Убирает статтеры при подгрузке чанков | Средний |
| **Фаза 1** | **Quick Win:** RT `traceVoxelVisibility` (`direct_lighting`, `block_fog_vol`) + loop-free RT отражения/блики воды/льда/стекла (`terrain_translucent`) | **`+0.5 .. +1.8 мс` (быстрее!)** | **`+1.0 .. +2.5 мс`** | `+0 MB` | Тени от факелов (заборы/ступени/мобы), отражения воды до `192 м` | Низкий–Средний |
| **Фаза 2** | **GI & IRC:** `SST (6) → RT` (`diffuse_gi_dda`) + RT `irc_update` (Window A/B) + `SectionVertexMetaBuf` (BDA `> 64 м`) | **`0.0 .. +0.7 мс`** | **`+0.8 .. +1.8 мс`** | `+4..+8 MB` | GI работает до `256 м`, меньше шума SVGF, точные отскоки от partial-блоков | Средний |
| **Фаза 3** | **Разгрузка CSM:** Turing `HYBRID` (убираем Far `2048²` + `Colored` + 40-tap `froxel`, Near → `2048²`); Ada+ `FULL` (снос CSM + HW OMM) | **`+1.0 .. +2.0 мс` (HYBRID!)** | **`+2.0 .. +3.5 мс` (FULL+OMM!)** | **`-36..-44 MB`** | Нет cascade seam/4-frame lag; цветные тени на всю дальность; 0% `cave_leak` | Средний |
| **Фаза 4A** | Half-res masked **RT Specular Reflections** (`rt_specular_half.comp` + `specular_denoise.comp` + LabPBR hook) | `-0.4 .. -0.7 мс` *(покрыто Фазами 1–3!)* | `-0.15 .. -0.35 мс` | `+4..+6 MB` | Отражения на рудах, металлах, полированных и мокрых блоках | Средний |
| **Фаза 4B** | Эволюция **`IRC → SHaRC`** (distance-adaptive spatial hash cache на `256+ м`) | `~0.0 .. +0.3 мс` | `+0.2 .. +0.5 мс` | `0 MB` (≤16 MB) | Multi-bounce GI на весь горизонт прорисовки | Средний–Высокий |
| **Итого (0–3)** | — | **`+1.4 .. +4.3 мс` (ускорение!)** | **`+3.7 .. +7.7 мс`** | **`+102..+166 MB`** | Ускорение + скачок качества | — |
| **Итого (0–4)** | — | **`+1.0 .. +3.6 мс` + Specular/SHaRC** | **`+3.5 .. +7.8 мс`** | **`+106..+172 MB`** | Уровень *Minecraft RTX* @ **70+ FPS** | — |

---

## 6. Правила верификации, профилирования и отката

На каждой фазе обязательны 4 проверки до коммита (`git commit --no-gpg-sign`):
1. **Шейдеры (обе ветки `HYBRID_USE_RT=0` и `1`):**
   ```bash
   for rt in 0 1; do
     for f in src/main/resources/assets/vulkanmod/shaders/hybrid/*.{comp,vsh,fsh}; do
       case "$f" in *.comp) s=comp;; *.vsh) s=vert;; *.fsh) s=frag;; esac
       glslangValidator -V --target-env vulkan1.2 -S "$s" \
         -DHYBRID_USE_RT="$rt" \
         -Isrc/main/resources/assets/vulkanmod/shaders/include \
         -o /dev/null "$f" || exit 1
     done
   done
   ```
2. **Сборка и JUnit 5 тесты** (в т.ч. `ShaderContractTest`, `ParamWriterTest`, `RtTransformMathTest`):
   ```bash
   ./gradlew --console=plain build
   ```
3. **Vulkan Validation Layers (0 ошибок):**
   ```bash
   ./gradlew --console=plain runClient \
     -Dvulkanmod.validation=true -Dvulkanmod.hybrid=true -Dvulkanmod.hybrid.rtMode=hybrid \
     -Dvulkanmod.hybrid.scale=0.5 -Dvulkanmod.hybrid.upscaler=fsr3 \
     -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
     -Dvulkanmod.hybrid.benchScene=cave_leak -Dvulkanmod.hybrid.benchLogFrames=true \
     -Dvulkanmod.hybrid.autoScreenshot=/tmp/verify_rt_cave_leak.png \
     -Dvulkanmod.hybrid.autoScreenshotFrames=180 -Dvulkanmod.hybrid.autoQuit=true
   ```
4. **A/B бенчмарк `GpuPassProfiler`** (`rtMode=off` vs `rtMode=hybrid` vs `rtMode=full`, validation=false) на сценах:
   - `forest` (листва / Turing OMM-off fast-path),
   - `hall`, `night`, `nether` (ReSTIR DI / BlockFog / RT block-light shadows),
   - `showcase`, `underwater` (вода / отражения / блики),
   - `cave_leak`, `cave_far` (инвариант 0% утечек света).

**Мгновенный откат / переключение:** настройка `Options -> Path Tracing -> Ray Tracing: Off / Hybrid / Full` (через `Renderer.scheduleHybridToggle` на границе кадра) и CLI `-Dvulkanmod.hybrid.rtMode=off|hybrid|full`.

---

## 7. Чеклист антипаттернов (чего НЕ делать на Turing)

1. Не переводить G-Buffer на primary ray tracing.
2. Не использовать `VK_KHR_ray_tracing_pipeline` / SBT (вместо `VK_KHR_ray_query`).
3. Не строить 1×1×1 или 4×4×4 procedural AABB BLAS как основную структуру мира (SM roundtrips).
4. Не включать `VK_EXT_opacity_micromap` на Turing по умолчанию (software emulation медленнее двухэтапного `cullMask`).
5. Не забывать `VK_INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR` на инстансах террейна (`0% cave_leak`).
6. Не выкидывать `128³` `voxelOccupancy` / `voxelAlbedoEmit` / `LightGrid` до завершения Фазы 4.
7. Не добавлять `while(rayQueryProceedEXT)` циклы с выборкой текстурного атласа в `terrain_translucent.fsh` на Turing.
8. Не забывать обновлять `params.glsl`, `PARAMS_BYTES`, `ShaderContractTest` и `sanitizeRgb` для `B10G11R11` в том же коммите.
