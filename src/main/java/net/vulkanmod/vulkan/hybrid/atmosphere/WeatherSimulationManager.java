package net.vulkanmod.vulkan.hybrid.atmosphere;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LightningBolt;
import net.vulkanmod.vulkan.hybrid.EnvironmentState;
import net.vulkanmod.vulkan.hybrid.FrameLightingContext;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridResourceUtil;
import net.vulkanmod.vulkan.hybrid.ParamWriter;
import net.vulkanmod.vulkan.hybrid.PerFrameParamBuffer;
import net.vulkanmod.vulkan.hybrid.RainPhysicsModel;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Vector2f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.util.Arrays;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Phase 2 volumetric cloud noise, 2D dynamic weather simulation, and 3D macro-voxel
 * distance-field manager (Nubis³-adapted):
 * <ul>
 *     <li>One-time procedural 3D/2D noise LUTs ({@code cloud_noise_init.comp},
 *         {@code cloud_noise_init_2d.comp})</li>
 *     <li>Amortized 1/4-quadrant 2D semi-Lagrangian weather ROM ({@code weather_sim.comp})</li>
 *     <li>Amortized 1/16-tile 3D macro-voxel profile + chamfer DF + brick supermask
 *         ({@code cloud_macro_update.comp})</li>
 *     <li>Zero-allocation CPU wind, storm, coverage, and 4-slot lightning flash pool</li>
 * </ul>
 * All compute pipelines use SSBO + image bindings + push constants only (no UBOs) so
 * {@code DescriptorSets.useComputeCache = true} remains active with zero descriptor churn.
 */
public class WeatherSimulationManager {

    public static final int PARAMS_BYTES = 176;

    public static final int SHAPE_DIM = 128;
    public static final int DETAIL_DIM = 64;
    public static final int CURL_DIM = 128;
    public static final int CIRRUS_DIM = 256;
    public static final int WEATHER_DIM = 256;
    public static final int MACRO_XZ = 128;
    public static final int MACRO_Y = 32;
    public static final int SUPERMASK_XZ = 32;
    public static final int SUPERMASK_Y = 8;

    public static final float WEATHER_DOMAIN_M = 16384.0f;
    public static final float MACRO_ORIGIN_Y = 220.0f;
    public static final float MACRO_HEIGHT_M = 640.0f;
    public static final float MACRO_CELL_M = 32.0f;

    public static final int MAX_LIGHTNING_SLOTS = 4;

    private static final float WEATHER_TEXEL_M = WEATHER_DOMAIN_M / WEATHER_DIM;
    private static final int MACRO_CELL_BLOCK = (int) MACRO_CELL_M;
    private static final int MACRO_HALF_EXTENT_M = (MACRO_XZ / 2) * MACRO_CELL_BLOCK;
    private static final int MACRO_SNAP_THRESHOLD_M = 128;
    private static final int WEATHER_HALF_EXTENT_M = (int) (WEATHER_DOMAIN_M * 0.5f);
    private static final float LIGHTNING_DECAY_TAU_SEC = 0.28f;
    private static final float LIGHTNING_SNAP_EPS = 0.005f;
    private static final float WIND_VEER_COS = 0.9659258f; // cos(15 deg)
    private static final float WIND_VEER_SIN = 0.2588190f; // sin(15 deg)

    // Static noise LUTs (initialized once)
    private VulkanImage cloudShapeNoise3D;
    private VulkanImage cloudDetailNoise3D;
    private VulkanImage curlNoise2D;
    private VulkanImage cirrusNoise2D;

    // Dynamic ping-pong weather maps & 3D macro-voxel volume + supermask
    private final VulkanImage[] weatherMap = new VulkanImage[2];
    private final VulkanImage[] weatherDyn = new VulkanImage[2];
    private final VulkanImage[] cloudMacroVol = new VulkanImage[2];
    private VulkanImage cloudMacroSupermask;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    // Pipelines & descriptors (zero UBOs)
    private ComputePipeline noise3dInitPipeline;
    private ImageDescriptor noise3dOutDesc;

    private ComputePipeline noise2dInitPipeline;
    private ImageDescriptor noise2dOutDesc;

    private ComputePipeline weatherSimPipeline;
    private StorageBufferDescriptor weatherParamsDesc;
    private ImageDescriptor weatherPrevMapDesc;
    private ImageDescriptor weatherPrevDynDesc;
    private ImageDescriptor weatherCurlDesc;
    private ImageDescriptor weatherOutMapDesc;
    private ImageDescriptor weatherOutDynDesc;

    private ComputePipeline macroUpdatePipeline;
    private StorageBufferDescriptor macroParamsDesc;
    private ImageDescriptor macroWeatherMapDesc;
    private ImageDescriptor macroWeatherDynDesc;
    private ImageDescriptor macroPrevVolDesc;
    private ImageDescriptor macroOutVolDesc;
    private ImageDescriptor macroOutSupermaskDesc;

    // Pre-allocated zero-alloc barrier batches
    private final VulkanImage[] noiseInitBatch = new VulkanImage[4];
    private final VulkanImage[] allDynamicBatch = new VulkanImage[7];
    private final VulkanImage[] weatherRead3 = new VulkanImage[3];
    private final VulkanImage[] weatherWrite2 = new VulkanImage[2];
    private final VulkanImage[] macroRead3 = new VulkanImage[3];
    private final VulkanImage[] macroWrite2 = new VulkanImage[2];
    private final VulkanImage[] macroPostRead2 = new VulkanImage[2];

    // Pre-allocated math scratch
    private final Vector2f scratchWind = new Vector2f();
    private final Vector2f scratchShear = new Vector2f();

    // Simulation state
    private boolean noisesReady = false;
    private boolean historyInitialized = false;
    private boolean pendingFullReset = true;
    private boolean thisFrameFullReset = true;
    private boolean activeThisFrame = false;

    private int writeIdx = 0;
    private int frameCounter = 0;

    private int macroOriginBlockX = 0;
    private int macroOriginBlockZ = 0;
    private float weatherOriginX = 0.0f;
    private float weatherOriginZ = 0.0f;
    private boolean hasAnchors = false;

    private float localWindX = 0.0f;
    private float localWindZ = 0.0f;
    private double cloudAdvectX = 0.0;
    private double cloudAdvectZ = 0.0;
    private float localStormStrength = 0.0f;
    private float meanCloudCoverage = 0.36f;

    // 4-slot lightning flash pool (zero allocations)
    private final float[] lightningCamRelX = new float[MAX_LIGHTNING_SLOTS];
    private final float[] lightningCamRelY = new float[MAX_LIGHTNING_SLOTS];
    private final float[] lightningCamRelZ = new float[MAX_LIGHTNING_SLOTS];
    private final float[] lightningIntensity = new float[MAX_LIGHTNING_SLOTS];
    private final int[] lightningEntityId = new int[MAX_LIGHTNING_SLOTS];
    private double prevLightningCamX = 0.0;
    private double prevLightningCamY = 0.0;
    private double prevLightningCamZ = 0.0;
    private boolean hasPrevLightningCam = false;
    private float proceduralFlashTimer = 3.0f;
    private int proceduralFlashCounter = 1;

    public void init(int framesNum) {
        cleanUp();
        createImages();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid WeatherParams", PARAMS_BYTES, framesNum);
        createPipelines();
        refreshBatches();
    }

    private void createImages() {
        this.cloudShapeNoise3D = HybridResourceUtil.createComputeTarget3D(
                "Hybrid CloudShapeNoise3D", SHAPE_DIM, SHAPE_DIM, SHAPE_DIM, VK_FORMAT_R8G8B8A8_UNORM, true, false);
        this.cloudDetailNoise3D = HybridResourceUtil.createComputeTarget3D(
                "Hybrid CloudDetailNoise3D", DETAIL_DIM, DETAIL_DIM, DETAIL_DIM, VK_FORMAT_R8G8B8A8_UNORM, true, false);
        this.curlNoise2D = HybridResourceUtil.createComputeTarget2D(
                "Hybrid CloudCurlNoise2D", CURL_DIM, CURL_DIM, VK_FORMAT_R8G8B8A8_UNORM, true, false);
        this.cirrusNoise2D = HybridResourceUtil.createComputeTarget2D(
                "Hybrid CloudCirrusNoise2D", CIRRUS_DIM, CIRRUS_DIM, VK_FORMAT_R8G8B8A8_UNORM, true, false);

        for (int i = 0; i < 2; i++) {
            this.weatherMap[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid WeatherMap_" + i, WEATHER_DIM, WEATHER_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, false);
            this.weatherDyn[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid WeatherDyn_" + i, WEATHER_DIM, WEATHER_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, false);
            this.cloudMacroVol[i] = HybridResourceUtil.createComputeTarget3D(
                    "Hybrid CloudMacroVol_" + i, MACRO_XZ, MACRO_Y, MACRO_XZ, VK_FORMAT_R8G8B8A8_UNORM, true, false);
        }

        this.cloudMacroSupermask = HybridResourceUtil.createComputeTarget3D(
                "Hybrid CloudMacroSupermask", SUPERMASK_XZ, SUPERMASK_Y, SUPERMASK_XZ, VK_FORMAT_R8_UNORM, false, false);
    }

    private void createPipelines() {
        this.noise3dOutDesc = new ImageDescriptor(0, "image3D", "outCloudNoise", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.noise3dInitPipeline = ComputePipeline.builder("cloud_noise_init")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_noise_init.comp")
                .addImageDescriptor(this.noise3dOutDesc)
                .setPushConstantSize(16)
                .build();

        this.noise2dOutDesc = new ImageDescriptor(0, "image2D", "outNoise2D", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.noise2dInitPipeline = ComputePipeline.builder("cloud_noise_init_2d")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_noise_init_2d.comp")
                .addImageDescriptor(this.noise2dOutDesc)
                .setPushConstantSize(16)
                .build();

        this.weatherParamsDesc = new StorageBufferDescriptor(0, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.weatherPrevMapDesc = new ImageDescriptor(1, "sampler2D", "prevWeatherMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.weatherPrevDynDesc = new ImageDescriptor(2, "sampler2D", "prevWeatherDyn", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.weatherCurlDesc = new ImageDescriptor(3, "sampler2D", "curlNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.weatherOutMapDesc = new ImageDescriptor(4, "image2D", "outWeatherMap", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.weatherOutDynDesc = new ImageDescriptor(5, "image2D", "outWeatherDyn", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.weatherSimPipeline = ComputePipeline.builder("weather_sim")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/weather_sim.comp")
                .addStorageBuffer(this.weatherParamsDesc)
                .addImageDescriptor(this.weatherPrevMapDesc)
                .addImageDescriptor(this.weatherPrevDynDesc)
                .addImageDescriptor(this.weatherCurlDesc)
                .addImageDescriptor(this.weatherOutMapDesc)
                .addImageDescriptor(this.weatherOutDynDesc)
                .build();

        this.macroParamsDesc = new StorageBufferDescriptor(0, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.macroWeatherMapDesc = new ImageDescriptor(1, "sampler2D", "weatherMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.macroWeatherDynDesc = new ImageDescriptor(2, "sampler2D", "weatherDyn", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.macroPrevVolDesc = new ImageDescriptor(3, "sampler3D", "prevMacroVol", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.macroOutVolDesc = new ImageDescriptor(4, "image3D", "outMacroVol", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.macroOutSupermaskDesc = new ImageDescriptor(5, "image3D", "outMacroSupermask", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.macroUpdatePipeline = ComputePipeline.builder("cloud_macro_update")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_macro_update.comp")
                .addStorageBuffer(this.macroParamsDesc)
                .addImageDescriptor(this.macroWeatherMapDesc)
                .addImageDescriptor(this.macroWeatherDynDesc)
                .addImageDescriptor(this.macroPrevVolDesc)
                .addImageDescriptor(this.macroOutVolDesc)
                .addImageDescriptor(this.macroOutSupermaskDesc)
                .build();
    }

    private void refreshBatches() {
        this.noiseInitBatch[0] = this.cloudShapeNoise3D;
        this.noiseInitBatch[1] = this.cloudDetailNoise3D;
        this.noiseInitBatch[2] = this.curlNoise2D;
        this.noiseInitBatch[3] = this.cirrusNoise2D;

        this.allDynamicBatch[0] = this.weatherMap[0];
        this.allDynamicBatch[1] = this.weatherMap[1];
        this.allDynamicBatch[2] = this.weatherDyn[0];
        this.allDynamicBatch[3] = this.weatherDyn[1];
        this.allDynamicBatch[4] = this.cloudMacroVol[0];
        this.allDynamicBatch[5] = this.cloudMacroVol[1];
        this.allDynamicBatch[6] = this.cloudMacroSupermask;
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid WeatherParams", PARAMS_BYTES, newFramesNum);
        }
    }

    public void resetHistory() {
        this.historyInitialized = false;
        this.pendingFullReset = true;
        this.hasAnchors = false;
        this.frameCounter = 0;
        this.cloudAdvectX = 0.0;
        this.cloudAdvectZ = 0.0;
        clearLightningPool();
    }

    public void cleanUp() {
        this.noise3dInitPipeline = HybridResourceUtil.cleanUpPipeline(this.noise3dInitPipeline);
        this.noise2dInitPipeline = HybridResourceUtil.cleanUpPipeline(this.noise2dInitPipeline);
        this.weatherSimPipeline = HybridResourceUtil.cleanUpPipeline(this.weatherSimPipeline);
        this.macroUpdatePipeline = HybridResourceUtil.cleanUpPipeline(this.macroUpdatePipeline);

        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }

        this.cloudShapeNoise3D = HybridResourceUtil.freeImage(this.cloudShapeNoise3D);
        this.cloudDetailNoise3D = HybridResourceUtil.freeImage(this.cloudDetailNoise3D);
        this.curlNoise2D = HybridResourceUtil.freeImage(this.curlNoise2D);
        this.cirrusNoise2D = HybridResourceUtil.freeImage(this.cirrusNoise2D);
        for (int i = 0; i < 2; i++) {
            this.weatherMap[i] = HybridResourceUtil.freeImage(this.weatherMap[i]);
            this.weatherDyn[i] = HybridResourceUtil.freeImage(this.weatherDyn[i]);
            this.cloudMacroVol[i] = HybridResourceUtil.freeImage(this.cloudMacroVol[i]);
        }
        this.cloudMacroSupermask = HybridResourceUtil.freeImage(this.cloudMacroSupermask);
        refreshBatches();

        this.noisesReady = false;
        this.historyInitialized = false;
        this.pendingFullReset = true;
        this.thisFrameFullReset = true;
        this.activeThisFrame = false;
        this.writeIdx = 0;
        this.frameCounter = 0;
        this.hasAnchors = false;
        this.localWindX = 0.0f;
        this.localWindZ = 0.0f;
        this.cloudAdvectX = 0.0;
        this.cloudAdvectZ = 0.0;
        this.localStormStrength = 0.0f;
        this.meanCloudCoverage = 0.36f;
        clearLightningPool();
    }

    /**
     * Initializes static noise LUTs once, handles toroidal anchor updates, and writes
     * {@code WeatherParams} ({@value #PARAMS_BYTES} B) for {@code frameIndex}.
     *
     * @return {@code true} when {@link #dispatchPreWindowASim} should run this frame (Overworld only);
     *         {@code false} when skipped (all images are transitioned to {@code SHADER_READ_ONLY_OPTIMAL}).
     */
    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            FrameLightingContext ctx,
            double camX, double camY, double camZ,
            float timeSec, float dtSec,
            boolean cameraCut,
            float testCoverage,
            float testCloudType,
            float testWindSpeed
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || ctx == null || !isReady()) {
            this.activeThisFrame = false;
            return false;
        }

        if (cmd != null && !this.noisesReady) {
            try (MemoryStack stack = stackPush()) {
                initStaticNoises(stack, cmd, frameIndex);
            }
        }

        if (ctx.dimMode != EnvironmentState.DIM_OVERWORLD) {
            if (cmd != null) {
                try (MemoryStack stack = stackPush()) {
                    VulkanImage.batchTransitionToShaderRead(stack, cmd, this.allDynamicBatch);
                }
            }
            this.localWindX = 0.0f;
            this.localWindZ = 0.0f;
            this.localStormStrength = 0.0f;
            this.meanCloudCoverage = 0.0f;
            clearLightningPool();
            this.activeThisFrame = false;
            return false;
        }

        float safeDt = (cameraCut || !Float.isFinite(dtSec) || dtSec <= 0.0f)
                ? 0.016f
                : Math.clamp(dtSec, 0.0005f, 0.05f);
        float safeTime = Float.isFinite(timeSec) ? timeSec : 0.0f;

        boolean forceFullReset = !this.historyInitialized || cameraCut || this.pendingFullReset || !this.hasAnchors;

        int snappedWeatherOriginX = Math.floorDiv((int) Math.floor(camX), MACRO_CELL_BLOCK) * MACRO_CELL_BLOCK - WEATHER_HALF_EXTENT_M;
        int snappedWeatherOriginZ = Math.floorDiv((int) Math.floor(camZ), MACRO_CELL_BLOCK) * MACRO_CELL_BLOCK - WEATHER_HALF_EXTENT_M;
        int targetMacroOriginX = Math.floorDiv((int) Math.floor(camX), MACRO_CELL_BLOCK) * MACRO_CELL_BLOCK - MACRO_HALF_EXTENT_M;
        int targetMacroOriginZ = Math.floorDiv((int) Math.floor(camZ), MACRO_CELL_BLOCK) * MACRO_CELL_BLOCK - MACRO_HALF_EXTENT_M;

        float weatherDeltaTexX = 0.0f;
        float weatherDeltaTexZ = 0.0f;
        boolean macroSnapped = false;

        if (forceFullReset) {
            this.weatherOriginX = snappedWeatherOriginX;
            this.weatherOriginZ = snappedWeatherOriginZ;
            this.macroOriginBlockX = targetMacroOriginX;
            this.macroOriginBlockZ = targetMacroOriginZ;
            this.hasAnchors = true;
        } else {
            double wShiftX = snappedWeatherOriginX - (double) this.weatherOriginX;
            double wShiftZ = snappedWeatherOriginZ - (double) this.weatherOriginZ;
            if (Math.abs(wShiftX) >= WEATHER_HALF_EXTENT_M || Math.abs(wShiftZ) >= WEATHER_HALF_EXTENT_M) {
                forceFullReset = true;
                this.weatherOriginX = snappedWeatherOriginX;
                this.weatherOriginZ = snappedWeatherOriginZ;
                this.macroOriginBlockX = targetMacroOriginX;
                this.macroOriginBlockZ = targetMacroOriginZ;
            } else {
                weatherDeltaTexX = wrapToroidalShift(wShiftX, WEATHER_TEXEL_M);
                weatherDeltaTexZ = wrapToroidalShift(wShiftZ, WEATHER_TEXEL_M);
                this.weatherOriginX = snappedWeatherOriginX;
                this.weatherOriginZ = snappedWeatherOriginZ;

                int dMacroX = targetMacroOriginX - this.macroOriginBlockX;
                int dMacroZ = targetMacroOriginZ - this.macroOriginBlockZ;
                if (Math.abs(dMacroX) >= MACRO_SNAP_THRESHOLD_M || Math.abs(dMacroZ) >= MACRO_SNAP_THRESHOLD_M) {
                    this.macroOriginBlockX = targetMacroOriginX;
                    this.macroOriginBlockZ = targetMacroOriginZ;
                    macroSnapped = true;
                }
            }
        }

        float rain = clamp01(ctx.rainLevel);
        float thunder = clamp01(ctx.thunderLevel);
        float targetStorm = RainPhysicsModel.computeStormStrength(rain, thunder);
        computeTargetWind(safeTime, rain, thunder, testWindSpeed, this.scratchWind);

        float windLerp = forceFullReset ? 1.0f : (1.0f - (float) Math.exp(-safeDt * 0.65f));
        this.localWindX += (this.scratchWind.x - this.localWindX) * windLerp;
        this.localWindZ += (this.scratchWind.y - this.localWindZ) * windLerp;
        this.localStormStrength += (targetStorm - this.localStormStrength) * windLerp;
        if (!forceFullReset) {
            this.cloudAdvectX += (double) this.localWindX * (double) safeDt;
            this.cloudAdvectZ += (double) this.localWindZ * (double) safeDt;
        }

        float cape = clamp01(this.localStormStrength * 0.85f + rain * 0.25f + (ctx.biomeTemperature > 0.65f ? 0.15f : 0.0f));
        computeVerticalShear(this.localWindX, this.localWindZ, cape, this.scratchShear);

        float coverageBias = HybridConfig.CLOUD_COVERAGE_BIAS;
        this.meanCloudCoverage = estimateMeanCoverage(rain, thunder, coverageBias, testCoverage);

        float camModX = (float) (camX - Math.floor(camX / WEATHER_DOMAIN_M) * WEATHER_DOMAIN_M);
        float camModZ = (float) (camZ - Math.floor(camZ / WEATHER_DOMAIN_M) * WEATHER_DOMAIN_M);
        float macroCellY = MACRO_HEIGHT_M / MACRO_Y;
        float nearRelaxRate = 0.35f;
        float farRelaxRate = 0.32f;
        float dissipRate = 0.06f;
        int weatherQuad = this.frameCounter & 3;
        int macroTile = this.frameCounter & 15;
        this.thisFrameFullReset = forceFullReset;

        int resetMask = (forceFullReset ? 1 : 0) | (macroSnapped ? 2 : 0);

        this.paramWriter.reset(paramsBuf)
                // offset 0: simTimeAndDt (timeSec, dt, weatherOriginX, weatherOriginZ)
                .putVec4(safeTime, safeDt, this.weatherOriginX, this.weatherOriginZ)
                // offset 16: originDeltaAndMacroY (deltaTexelsXZ, macroOriginY, macroHeightM)
                .putVec4(weatherDeltaTexX, weatherDeltaTexZ, MACRO_ORIGIN_Y, MACRO_HEIGHT_M)
                // offset 32: mcWeatherTargets (rain, thunder, biomeTemp, biomeHum)
                .putVec4(rain, thunder, clamp01(ctx.biomeTemperature), clamp01(ctx.biomeHumidity))
                // offset 48: windBaseAndShear (windXZ, shearXZ)
                .putVec4(this.localWindX, this.localWindZ, this.scratchShear.x, this.scratchShear.y)
                // offset 64: userOverrides (coverageBias, testCoverage, testCloudType, dynamicEnabled)
                .putVec4(coverageBias, testCoverage, testCloudType, HybridConfig.DYNAMIC_WEATHER_ENABLED ? 1.0f : 0.0f)
                // offset 80: camPosLocal (camLocalXYZ, testWindSpeed)
                .putVec4(camModX, (float) camY, camModZ, testWindSpeed)
                // offset 96: simSliceInfo (weatherQuad, macroTile, resetMask, frameCounter)
                .putIVec4(weatherQuad, macroTile, resetMask, this.frameCounter)
                // offset 112: gridDims (weatherDim, macroXZ, macroY, supermaskXZ)
                .putIVec4(WEATHER_DIM, MACRO_XZ, MACRO_Y, SUPERMASK_XZ)
                // offset 128: macroAnchorXZ (macroOriginBlockXZ, cellXZ, cellY)
                .putVec4((float) this.macroOriginBlockX, (float) this.macroOriginBlockZ, MACRO_CELL_M, macroCellY)
                // offset 144: attractorWeights (nearRelaxRate, farRelaxRate, capeTarget, dissipRate)
                .putVec4(nearRelaxRate, farRelaxRate, cape, dissipRate)
                // offset 160: cloudAdvectXZ (cumulusAdvectXZ, cirrusAdvectXZ)
                .putVec4((float) this.cloudAdvectX, (float) this.cloudAdvectZ,
                        (float) (this.cloudAdvectX * 1.45), (float) (this.cloudAdvectZ * 1.45))
                .finish(PARAMS_BYTES);

        this.activeThisFrame = true;
        return true;
    }

    private void initStaticNoises(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        VulkanImage.batchTransitionToCompute(stack, cmd, null, this.noiseInitBatch);

        this.noise3dOutDesc.setImage(this.cloudShapeNoise3D);
        this.noise3dInitPipeline.bind(cmd, frameIndex);
        this.noise3dInitPipeline.pushConstantsInt4(cmd, 0, SHAPE_DIM, 0, 0);
        this.noise3dInitPipeline.dispatch(cmd,
                HybridResourceUtil.divUp(SHAPE_DIM, 8),
                HybridResourceUtil.divUp(SHAPE_DIM, 8),
                HybridResourceUtil.divUp(SHAPE_DIM, 8));

        this.noise3dOutDesc.setImage(this.cloudDetailNoise3D);
        this.noise3dInitPipeline.bind(cmd, frameIndex);
        this.noise3dInitPipeline.pushConstantsInt4(cmd, 1, DETAIL_DIM, 0, 0);
        this.noise3dInitPipeline.dispatch(cmd,
                HybridResourceUtil.divUp(DETAIL_DIM, 8),
                HybridResourceUtil.divUp(DETAIL_DIM, 8),
                HybridResourceUtil.divUp(DETAIL_DIM, 8));

        this.noise2dOutDesc.setImage(this.curlNoise2D);
        this.noise2dInitPipeline.bind(cmd, frameIndex);
        this.noise2dInitPipeline.pushConstantsInt4(cmd, 0, CURL_DIM, 0, 0);
        this.noise2dInitPipeline.dispatch(cmd,
                HybridResourceUtil.divUp(CURL_DIM, 8),
                HybridResourceUtil.divUp(CURL_DIM, 8), 1);

        this.noise2dOutDesc.setImage(this.cirrusNoise2D);
        this.noise2dInitPipeline.bind(cmd, frameIndex);
        this.noise2dInitPipeline.pushConstantsInt4(cmd, 1, CIRRUS_DIM, 0, 0);
        this.noise2dInitPipeline.dispatch(cmd,
                HybridResourceUtil.divUp(CIRRUS_DIM, 8),
                HybridResourceUtil.divUp(CIRRUS_DIM, 8), 1);

        VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.noiseInitBatch);
        this.noisesReady = true;
    }

    /**
     * Dispatches amortized 2D weather simulation and 3D macro-voxel profile/DF/supermask update
     * prior to Window A. Flips ping-pong indices after dispatch and transitions newly written
     * macro outputs to {@code SHADER_READ_ONLY_OPTIMAL}.
     */
    public void dispatchPreWindowASim(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || !isReady()) {
            return;
        }

        int curr = this.writeIdx;
        int prev = 1 - curr;

        // 1. Weather 2D simulation (1/4 quadrant or full 32x32x1 on reset)
        this.weatherRead3[0] = this.weatherMap[prev];
        this.weatherRead3[1] = this.weatherDyn[prev];
        this.weatherRead3[2] = this.curlNoise2D;
        this.weatherWrite2[0] = this.weatherMap[curr];
        this.weatherWrite2[1] = this.weatherDyn[curr];
        VulkanImage.batchTransitionToCompute(stack, cmd, this.weatherRead3, this.weatherWrite2);

        this.weatherParamsDesc.setBuffer(paramsBuf);
        this.weatherPrevMapDesc.setImage(this.weatherMap[prev]);
        this.weatherPrevDynDesc.setImage(this.weatherDyn[prev]);
        this.weatherCurlDesc.setImage(this.curlNoise2D);
        this.weatherOutMapDesc.setImage(this.weatherMap[curr]);
        this.weatherOutDynDesc.setImage(this.weatherDyn[curr]);
        // Full 256x256 dispatch avoids stale ping-pong quadrants (<0.02ms on Turing).
        this.weatherSimPipeline.dispatch(cmd, frameIndex, 32, 32, 1);

        // 2. Single batched barrier between weather_sim and cloud_macro_update
        this.macroRead3[0] = this.weatherMap[curr];
        this.macroRead3[1] = this.weatherDyn[curr];
        this.macroRead3[2] = this.cloudMacroVol[prev];
        this.macroWrite2[0] = this.cloudMacroVol[curr];
        this.macroWrite2[1] = this.cloudMacroSupermask;
        VulkanImage.batchTransitionToCompute(stack, cmd, this.macroRead3, this.macroWrite2);

        // 3. Macro-voxel 3D update (1/16 tile or full 16x8x16 on reset)
        this.macroParamsDesc.setBuffer(paramsBuf);
        this.macroWeatherMapDesc.setImage(this.weatherMap[curr]);
        this.macroWeatherDynDesc.setImage(this.weatherDyn[curr]);
        this.macroPrevVolDesc.setImage(this.cloudMacroVol[prev]);
        this.macroOutVolDesc.setImage(this.cloudMacroVol[curr]);
        this.macroOutSupermaskDesc.setImage(this.cloudMacroSupermask);
        // Full 128x32x128 dispatch; shader recomputes only the active 1/16 tile and forwards others.
        this.macroUpdatePipeline.dispatch(cmd, frameIndex, 16, 8, 16);

        // 4. Transition macro outputs for sampling & flip ping-pong index
        this.macroPostRead2[0] = this.cloudMacroVol[curr];
        this.macroPostRead2[1] = this.cloudMacroSupermask;
        VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.macroPostRead2);

        this.writeIdx = prev;
        this.historyInitialized = true;
        this.pendingFullReset = false;
        this.thisFrameFullReset = false;
        this.frameCounter++;
    }

    /**
     * Decays existing flashes, tracks live {@link LightningBolt} entities, and emits deterministic
     * procedural intracloud flashes inside distant cumulonimbus decks during strong storms.
     */
    public void updateLightning(ClientLevel level, double camX, double camY, double camZ, float dtSec, float thunderLevel) {
        float safeDt = (Float.isFinite(dtSec) && dtSec > 0.0f) ? dtSec : 0.0f;
        float thunder = clamp01(thunderLevel);

        float camDx = this.hasPrevLightningCam ? (float) (camX - this.prevLightningCamX) : 0.0f;
        float camDy = this.hasPrevLightningCam ? (float) (camY - this.prevLightningCamY) : 0.0f;
        float camDz = this.hasPrevLightningCam ? (float) (camZ - this.prevLightningCamZ) : 0.0f;
        this.prevLightningCamX = camX;
        this.prevLightningCamY = camY;
        this.prevLightningCamZ = camZ;
        this.hasPrevLightningCam = true;

        for (int i = 0; i < MAX_LIGHTNING_SLOTS; i++) {
            float decayed = decayLightningIntensity(this.lightningIntensity[i], safeDt);
            this.lightningIntensity[i] = decayed;
            if (decayed > 0.0f) {
                this.lightningCamRelX[i] -= camDx;
                this.lightningCamRelY[i] -= camDy;
                this.lightningCamRelZ[i] -= camDz;
            } else {
                this.lightningEntityId[i] = -1;
            }
        }

        if (level != null && thunder > 0.01f) {
            for (Entity entity : level.entitiesForRendering()) {
                if (entity instanceof LightningBolt bolt) {
                    int slot = findOrAllocateLightningSlot(bolt.getId());
                    this.lightningEntityId[slot] = bolt.getId();
                    this.lightningCamRelX[slot] = (float) (bolt.getX() - camX);
                    this.lightningCamRelY[slot] = (float) (bolt.getY() - camY + 12.0);
                    this.lightningCamRelZ[slot] = (float) (bolt.getZ() - camZ);
                    this.lightningIntensity[slot] = 1.0f;
                }
            }
        }

        if (thunder > 0.3f) {
            this.proceduralFlashTimer -= safeDt;
            if (this.proceduralFlashTimer <= 0.0f) {
                int slot = findWeakestLightningSlot();
                int seed = this.proceduralFlashCounter++;
                float h0 = hash01(seed * 73 + 11);
                float h1 = hash01(seed * 137 + 29);
                float h2 = hash01(seed * 251 + 47);
                float h3 = hash01(seed * 389 + 61);

                float angle = h0 * (float) (Math.PI * 2.0);
                float dist = 220.0f + h1 * 520.0f;
                float flashWorldY = MACRO_ORIGIN_Y + 180.0f + h2 * 260.0f;
                this.lightningEntityId[slot] = -1;
                this.lightningCamRelX[slot] = (float) Math.cos(angle) * dist;
                this.lightningCamRelY[slot] = flashWorldY - (float) camY;
                this.lightningCamRelZ[slot] = (float) Math.sin(angle) * dist;
                this.lightningIntensity[slot] = 0.72f + h3 * 0.28f;

                float tNorm = clamp01((thunder - 0.3f) / 0.7f);
                float baseInterval = 7.5f + (2.2f - 7.5f) * tNorm;
                float jitter = 0.65f + 0.70f * hash01(seed * 521 + 83);
                this.proceduralFlashTimer = baseInterval * jitter;
            }
        } else if (this.proceduralFlashTimer < 1.5f) {
            this.proceduralFlashTimer = 1.5f;
        }
    }

    private int findOrAllocateLightningSlot(int entityId) {
        for (int i = 0; i < MAX_LIGHTNING_SLOTS; i++) {
            if (this.lightningEntityId[i] == entityId) {
                return i;
            }
        }
        return findWeakestLightningSlot();
    }

    private int findWeakestLightningSlot() {
        int best = 0;
        float minInt = this.lightningIntensity[0];
        for (int i = 1; i < MAX_LIGHTNING_SLOTS; i++) {
            if (this.lightningIntensity[i] < minInt) {
                minInt = this.lightningIntensity[i];
                best = i;
            }
        }
        return best;
    }

    private void clearLightningPool() {
        Arrays.fill(this.lightningCamRelX, 0.0f);
        Arrays.fill(this.lightningCamRelY, 0.0f);
        Arrays.fill(this.lightningCamRelZ, 0.0f);
        Arrays.fill(this.lightningIntensity, 0.0f);
        Arrays.fill(this.lightningEntityId, -1);
        this.hasPrevLightningCam = false;
        this.proceduralFlashTimer = 3.0f;
    }

    // ---- Pure static weather physics helpers (unit-tested by WeatherPhysicsTest) ----

    /**
     * Computes target horizontal wind vector (m/s) by reusing {@link RainPhysicsModel}
     * wind speed and drifting angle helpers. Non-negative {@code windSpeedOverride} overrides
     * the physical speed magnitude.
     */
    public static void computeTargetWind(
            float animTimeSec,
            float rainLevel,
            float thunderLevel,
            float windSpeedOverride,
            Vector2f out
    ) {
        float safeTime = Float.isFinite(animTimeSec) ? animTimeSec : 0.0f;
        float rain = clamp01(rainLevel);
        float thunder = clamp01(thunderLevel);
        float storm = RainPhysicsModel.computeStormStrength(rain, thunder);
        float angle = RainPhysicsModel.windAngleRad(safeTime, storm);
        float speed = (Float.isFinite(windSpeedOverride) && windSpeedOverride >= 0.0f)
                ? windSpeedOverride
                : RainPhysicsModel.baseWindSpeed(rain, thunder);
        out.set((float) Math.cos(angle) * speed, (float) Math.sin(angle) * speed);
    }

    /**
     * Computes upper-level vertical wind shear vector (m/s) from base wind and convective
     * instability ({@code cape} in {@code [0, 1]}), veering slightly clockwise with height.
     */
    public static void computeVerticalShear(float windX, float windZ, float cape, Vector2f out) {
        float wx = Float.isFinite(windX) ? windX : 0.0f;
        float wz = Float.isFinite(windZ) ? windZ : 0.0f;
        float c = clamp01(cape);
        float scale = 0.28f + 0.35f * c;
        float sx = (wx * WIND_VEER_COS - wz * WIND_VEER_SIN) * scale;
        float sz = (wx * WIND_VEER_SIN + wz * WIND_VEER_COS) * scale;
        out.set(sx, sz);
    }

    /**
     * Exponentially decays lightning flash intensity with time constant {@code 0.28 s},
     * clamping to {@code [0, 1]} and snapping values below {@code 0.005} to {@code 0}.
     */
    public static float decayLightningIntensity(float intensity, float dtSec) {
        if (!Float.isFinite(intensity) || intensity <= 0.0f) {
            return 0.0f;
        }
        float clamped = Math.min(1.0f, intensity);
        float safeDt = (Float.isFinite(dtSec) && dtSec > 0.0f) ? dtSec : 0.0f;
        float next = clamped * (float) Math.exp(-safeDt / LIGHTNING_DECAY_TAU_SEC);
        return next < LIGHTNING_SNAP_EPS ? 0.0f : next;
    }

    /**
     * Converts a world-space displacement (meters) into a signed, shortest-path toroidal
     * shift in texels over the {@value #WEATHER_DIM}-texel weather domain.
     */
    public static float wrapToroidalShift(double deltaM, float texelSizeM) {
        if (!Double.isFinite(deltaM) || !Float.isFinite(texelSizeM) || texelSizeM <= 0.0f) {
            return 0.0f;
        }
        double texels = deltaM / texelSizeM;
        double wrapped = texels - Math.floor(texels / WEATHER_DIM) * WEATHER_DIM;
        if (wrapped > WEATHER_DIM * 0.5) {
            wrapped -= WEATHER_DIM;
        }
        return (float) wrapped;
    }

    /**
     * Estimates mean cloud coverage in {@code [0, 1]} from MC rain/thunder state, user bias,
     * and optional non-negative {@code testCoverage} override.
     */
    public static float estimateMeanCoverage(
            float rainLevel,
            float thunderLevel,
            float coverageBias,
            float testCoverage
    ) {
        if (Float.isFinite(testCoverage) && testCoverage >= 0.0f) {
            return clamp01(testCoverage);
        }
        float r = clamp01(rainLevel);
        float t = clamp01(thunderLevel);
        float bias = Float.isFinite(coverageBias) ? coverageBias : 0.0f;
        float base = 0.36f + r * 0.49f + t * 0.10f * (0.4f + 0.6f * r);
        return clamp01(base + bias);
    }

    private static float hash01(int x) {
        int h = x * 0x27d4eb2d;
        h = (h ^ (h >>> 15)) * 0x165667b1;
        h ^= (h >>> 13);
        return (h & 0x00FFFFFF) * (1.0f / 16777216.0f);
    }

    private static float clamp01(float v) {
        if (!Float.isFinite(v)) {
            return 0.0f;
        }
        return Math.max(0.0f, Math.min(1.0f, v));
    }

    // ---- Getters ----

    private int currReadIdx() {
        return 1 - this.writeIdx;
    }

    public StorageBuffer getParamsBuffer(int frameIndex) {
        return this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
    }

    public VulkanImage getCloudShapeNoise3D() {
        return this.cloudShapeNoise3D;
    }

    public VulkanImage getCloudDetailNoise3D() {
        return this.cloudDetailNoise3D;
    }

    public VulkanImage getCurlNoise2D() {
        return this.curlNoise2D;
    }

    public VulkanImage getCirrusNoise2D() {
        return this.cirrusNoise2D;
    }

    public VulkanImage getCurrWeatherMap() {
        return this.weatherMap[currReadIdx()];
    }

    public VulkanImage getCurrWeatherDyn() {
        return this.weatherDyn[currReadIdx()];
    }

    public VulkanImage getCurrMacroVol() {
        return this.cloudMacroVol[currReadIdx()];
    }

    public VulkanImage getMacroSupermask() {
        return this.cloudMacroSupermask;
    }

    public float getLocalWindX() {
        return this.localWindX;
    }

    public float getLocalWindZ() {
        return this.localWindZ;
    }

    public float getLocalStormStrength() {
        return this.localStormStrength;
    }

    public float getMeanCloudCoverage() {
        return this.meanCloudCoverage;
    }

    public float getLightningCamRelX(int i) {
        return this.lightningCamRelX[i];
    }

    public float getLightningCamRelY(int i) {
        return this.lightningCamRelY[i];
    }

    public float getLightningCamRelZ(int i) {
        return this.lightningCamRelZ[i];
    }

    public float getLightningIntensity(int i) {
        return this.lightningIntensity[i];
    }

    public int getMacroOriginBlockX() {
        return this.macroOriginBlockX;
    }

    public int getMacroOriginBlockZ() {
        return this.macroOriginBlockZ;
    }

    public float getWeatherOriginX() {
        return this.weatherOriginX;
    }

    public float getWeatherOriginZ() {
        return this.weatherOriginZ;
    }

    public boolean isReady() {
        return this.paramsBuffers != null
                && this.cloudShapeNoise3D != null
                && this.cloudDetailNoise3D != null
                && this.curlNoise2D != null
                && this.cirrusNoise2D != null
                && this.weatherMap[0] != null
                && this.weatherMap[1] != null
                && this.weatherDyn[0] != null
                && this.weatherDyn[1] != null
                && this.cloudMacroVol[0] != null
                && this.cloudMacroVol[1] != null
                && this.cloudMacroSupermask != null
                && this.noise3dInitPipeline != null
                && this.noise2dInitPipeline != null
                && this.weatherSimPipeline != null
                && this.macroUpdatePipeline != null;
    }

    public boolean isActiveThisFrame() {
        return this.activeThisFrame;
    }
}
