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
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Vector2f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.util.Arrays;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Photon v1.4-inspired continuous 3-axis weather model, pure-FOSS GPU cloud noise LUTs,
 * local radial-distorted coverage map target, and 4-slot lightning flash pool:
 * <ul>
 *     <li>One-time 3D non-inverted F1 Worley noise LUTs ({@code worleyBubbly3D},
 *         {@code worleySwirley3D}, {@code 64³ R8_UNORM}) via {@code cloud_noise_init.comp}</li>
 *     <li>One-time 2D multi-channel cloud + Blue Noise LUT ({@code cloudNoise2D},
 *         {@code 512² RGBA8_UNORM}) via {@code cloud_noise_init_2d.comp}</li>
 *     <li>Per-frame {@code cloudCoverageMap} ({@code 512² R16_SFLOAT}) written by unified
 *         {@code cloud_prep.comp} alongside {@code beerShadowMap}</li>
 *     <li>Zero-allocation CPU 3-axis weather (temperature, humidity, wind) → multi-layer
 *         {@link CloudsParams} + drift-free world-space cloud coordinates &amp; advection</li>
 * </ul>
 * All compute pipelines use SSBO + image bindings + push constants only (zero UBOs) so
 * {@code DescriptorSets.useComputeCache = true} remains active with zero descriptor churn.
 */
public class WeatherSimulationManager {

    public static final int PARAMS_BYTES = 256;

    // Legacy domain constants kept for Rain/Volumetric/WeatherPhysicsTest compatibility
    public static final int WEATHER_DIM = 256;
    public static final float WEATHER_DOMAIN_M = 16384.0f;
    public static final float MACRO_ORIGIN_Y = 260.0f;
    public static final float MACRO_HEIGHT_M = 960.0f;

    // Photon-scale cloud geometry constants (1 MC block = CLOUDS_SCALE cloud meters)
    public static final float CLOUDS_SCALE = 10.0f;
    public static final float CLOUD_SEA_LEVEL_Y = 63.0f;
    public static final float CLOUD_PLANET_RADIUS_M = 6_360_000.0f;

    public static final float CUMULUS_ALT_M = 1200.0f;
    public static final float CUMULUS_THICK_M = 1200.0f;
    public static final float ALTO_ALT_M = 3200.0f;
    public static final float ALTO_THICK_M = 480.0f;
    public static final float CONGESTUS_ALT_M = 400.0f;
    public static final float CONGESTUS_THICK_M = 12800.0f;
    public static final float CIRRUS_ALT_M = 6000.0f;
    public static final float CIRRUS_THICK_M = 1500.0f;

    public static final int WORLEY_DIM = 64;
    public static final int NOISE2D_DIM = 512;
    public static final int COVERAGE_MAP_DIM = 512;

    public static final int MAX_LIGHTNING_SLOTS = 4;

    private static final double CLOUD_WRAP_BLOCKS = 400_000.0;
    private static final double CLOUD_WRAP_M = CLOUD_WRAP_BLOCKS * CLOUDS_SCALE;
    private static final double PHI = 1.6180339887498948;

    private static final float LIGHTNING_DECAY_TAU_SEC = 0.28f;
    private static final float LIGHTNING_SNAP_EPS = 0.005f;
    private static final float WIND_VEER_COS = 0.9659258f; // cos(15 deg)
    private static final float WIND_VEER_SIN = 0.2588190f; // sin(15 deg)

    private static final float DEG_TO_RAD = (float) (Math.PI / 180.0);
    private static final float L0_BASE_WIND_MPS = 25.0f;
    private static final float L1_BASE_WIND_MPS = 25.0f;
    private static final float L2_BASE_WIND_MPS = 40.0f;
    private static final float CONG_BASE_WIND_MPS = 20.0f;

    /**
     * Pure CPU-computed multi-layer cloud shaping &amp; optics parameters (zero-alloc mutable struct).
     */
    public static final class CloudsParams {
        public float temperature;
        public float humidity;
        public float wind;
        public float dayFactor;

        public float l0CovMin;
        public float l0CovMax;
        public float l0StratusBlend;
        public float l0AltitudeScale;

        public float l0Detail0;
        public float l0Detail1;
        public float l0EdgeSharp0;
        public float l0EdgeSharp1;

        public float l0Extinction;
        public float l0Scattering;
        public float l0Shadow;
        public float crepuscularAmount;

        public float l1CovMin;
        public float l1CovMax;
        public float l1StratusBlend;
        public float congestusBlend;

        public float cirrusAmount;
        public float cirrocumulusAmount;
        public float noctilucentAmount;
    }

    // Static pure-FOSS procedural noise LUTs (initialized once)
    private VulkanImage worleyBubbly3D;
    private VulkanImage worleySwirley3D;
    private VulkanImage cloudNoise2D;

    // Per-frame coverage map written by cloud_prep.comp
    private VulkanImage cloudCoverageMap;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private final CloudsParams cloudsParams = new CloudsParams();

    // One-time noise init pipelines (zero UBOs)
    private ComputePipeline noise3dInitPipeline;
    private ImageDescriptor noise3dOutDesc;

    private ComputePipeline noise2dInitPipeline;
    private ImageDescriptor noise2dOutDesc;

    // Pre-allocated zero-alloc barrier batches
    private final VulkanImage[] noiseInitBatch = new VulkanImage[3];
    private final VulkanImage[] coverageBatch1 = new VulkanImage[1];

    // Pre-allocated math scratch
    private final Vector2f scratchWind = new Vector2f();

    // Simulation state
    private boolean noisesReady = false;
    private boolean activeThisFrame = false;
    private int frameCounter = 0;

    private double weatherClockSec = 0.0;
    private double advectL0X = 0.0;
    private double advectL0Z = 0.0;
    private double advectL1X = 0.0;
    private double advectL1Z = 0.0;
    private double advectL2X = 0.0;
    private double advectL2Z = 0.0;
    private double advectCongX = 0.0;
    private double advectCongZ = 0.0;

    private float localWindX = 0.0f;
    private float localWindZ = 0.0f;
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
        this.worleyBubbly3D = HybridResourceUtil.createComputeTarget3D(
                "Hybrid WorleyBubbly3D", WORLEY_DIM, WORLEY_DIM, WORLEY_DIM, VK_FORMAT_R8_UNORM, true, false);
        this.worleySwirley3D = HybridResourceUtil.createComputeTarget3D(
                "Hybrid WorleySwirley3D", WORLEY_DIM, WORLEY_DIM, WORLEY_DIM, VK_FORMAT_R8_UNORM, true, false);
        this.cloudNoise2D = HybridResourceUtil.createComputeTarget2D(
                "Hybrid CloudNoise2D", NOISE2D_DIM, NOISE2D_DIM, VK_FORMAT_R8G8B8A8_UNORM, true, false);
        this.cloudCoverageMap = HybridResourceUtil.createComputeTarget2D(
                "Hybrid CloudCoverageMap", COVERAGE_MAP_DIM, COVERAGE_MAP_DIM, VK_FORMAT_R16_SFLOAT, true, true);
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
    }

    private void refreshBatches() {
        this.noiseInitBatch[0] = this.worleyBubbly3D;
        this.noiseInitBatch[1] = this.worleySwirley3D;
        this.noiseInitBatch[2] = this.cloudNoise2D;
        this.coverageBatch1[0] = this.cloudCoverageMap;
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid WeatherParams", PARAMS_BYTES, newFramesNum);
        }
    }

    public void resetHistory() {
        this.frameCounter = 0;
        clearLightningPool();
    }

    public void cleanUp() {
        this.noise3dInitPipeline = HybridResourceUtil.cleanUpPipeline(this.noise3dInitPipeline);
        this.noise2dInitPipeline = HybridResourceUtil.cleanUpPipeline(this.noise2dInitPipeline);

        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }

        this.worleyBubbly3D = HybridResourceUtil.freeImage(this.worleyBubbly3D);
        this.worleySwirley3D = HybridResourceUtil.freeImage(this.worleySwirley3D);
        this.cloudNoise2D = HybridResourceUtil.freeImage(this.cloudNoise2D);
        this.cloudCoverageMap = HybridResourceUtil.freeImage(this.cloudCoverageMap);
        refreshBatches();

        this.noisesReady = false;
        this.activeThisFrame = false;
        this.frameCounter = 0;
        this.weatherClockSec = 0.0;
        this.advectL0X = 0.0;
        this.advectL0Z = 0.0;
        this.advectL1X = 0.0;
        this.advectL1Z = 0.0;
        this.advectL2X = 0.0;
        this.advectL2Z = 0.0;
        this.advectCongX = 0.0;
        this.advectCongZ = 0.0;
        this.localWindX = 0.0f;
        this.localWindZ = 0.0f;
        this.localStormStrength = 0.0f;
        this.meanCloudCoverage = 0.36f;
        clearLightningPool();
    }

    /**
     * Backward-compatible overload without explicit celestial state.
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
        return prepareParams(
                cmd, frameIndex, ctx, null,
                camX, camY, camZ, timeSec, dtSec, cameraCut,
                testCoverage, testCloudType, testWindSpeed
        );
    }

    /**
     * Initializes static noise LUTs once, evaluates the 3-axis Photon weather model, integrates
     * drift-free per-layer cloud advection, and writes {@code WeatherParams} ({@value #PARAMS_BYTES} B).
     *
     * @return {@code true} when cloud prep &amp; marching should run this frame (Overworld only).
     */
    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            FrameLightingContext ctx,
            CelestialState celestial,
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
                    VulkanImage.batchTransitionToShaderRead(stack, cmd, this.coverageBatch1);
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

        float safeDt = (cameraCut || !Float.isFinite(dtSec) || dtSec < 0.0f)
                ? (1.0f / 60.0f)
                : Math.clamp(dtSec, 0.0f, 0.05f);
        float safeTime = Float.isFinite(timeSec) ? timeSec : 0.0f;

        if (!cameraCut) {
            this.weatherClockSec += safeDt;
        }

        float rain = clamp01(ctx.rainLevel);
        float thunder = clamp01(ctx.thunderLevel);
        float targetStorm = RainPhysicsModel.computeStormStrength(rain, thunder);
        computeTargetWind(safeTime, rain, thunder, testWindSpeed, this.scratchWind);

        float windLerp = (this.frameCounter == 0 || cameraCut) ? 1.0f : (1.0f - (float) Math.exp(-safeDt * 0.65f));
        this.localWindX += (this.scratchWind.x - this.localWindX) * windLerp;
        this.localWindZ += (this.scratchWind.y - this.localWindZ) * windLerp;
        this.localStormStrength += (targetStorm - this.localStormStrength) * windLerp;

        float sunElev = (celestial != null) ? celestial.getSunElevation() : ctx.rawSunElevation;
        double smoothDayTime = (celestial != null) ? celestial.getSmoothDayTime() : 3500.0;
        long worldDay = (long) Math.floor(smoothDayTime / 24000.0);

        evaluatePhotonWeather(
                smoothDayTime / 20.0,
                worldDay,
                sunElev,
                ctx.biomeTemperature,
                ctx.biomeHumidity,
                rain,
                thunder,
                HybridConfig.CLOUD_COVERAGE_BIAS,
                HybridConfig.DYNAMIC_WEATHER_ENABLED,
                testCoverage,
                testCloudType,
                this.cloudsParams
        );

        // Per-layer wind vectors in cloud-space meters/sec (angled slightly with altitude for Coriolis veer)
        float baseAngle = 30.0f * DEG_TO_RAD + 0.15f * (float) Math.sin(this.weatherClockSec * 0.0021);
        float windSpeedScale = (Float.isFinite(testWindSpeed) && testWindSpeed >= 0.0f)
                ? Math.clamp(testWindSpeed / 10.0f, 0.0f, 5.0f)
                : (0.75f + 0.65f * this.cloudsParams.wind + 0.35f * rain + 0.35f * thunder);

        float wL0x = (float) Math.cos(baseAngle) * L0_BASE_WIND_MPS * windSpeedScale;
        float wL0z = (float) Math.sin(baseAngle) * L0_BASE_WIND_MPS * windSpeedScale;
        float wL1x = (float) Math.cos(baseAngle + 30.0f * DEG_TO_RAD) * L1_BASE_WIND_MPS * windSpeedScale;
        float wL1z = (float) Math.sin(baseAngle + 30.0f * DEG_TO_RAD) * L1_BASE_WIND_MPS * windSpeedScale;
        float wL2x = (float) Math.cos(baseAngle + 60.0f * DEG_TO_RAD) * L2_BASE_WIND_MPS * windSpeedScale;
        float wL2z = (float) Math.sin(baseAngle + 60.0f * DEG_TO_RAD) * L2_BASE_WIND_MPS * windSpeedScale;
        float wCx = (float) Math.cos(baseAngle) * CONG_BASE_WIND_MPS * windSpeedScale;
        float wCz = (float) Math.sin(baseAngle) * CONG_BASE_WIND_MPS * windSpeedScale;

        if (!cameraCut) {
            this.advectL0X = wrapCentered(this.advectL0X + (double) wL0x * safeDt, CLOUD_WRAP_M);
            this.advectL0Z = wrapCentered(this.advectL0Z + (double) wL0z * safeDt, CLOUD_WRAP_M);
            this.advectL1X = wrapCentered(this.advectL1X + (double) wL1x * safeDt, CLOUD_WRAP_M);
            this.advectL1Z = wrapCentered(this.advectL1Z + (double) wL1z * safeDt, CLOUD_WRAP_M);
            this.advectL2X = wrapCentered(this.advectL2X + (double) wL2x * safeDt, CLOUD_WRAP_M);
            this.advectL2Z = wrapCentered(this.advectL2Z + (double) wL2z * safeDt, CLOUD_WRAP_M);
            this.advectCongX = wrapCentered(this.advectCongX + (double) wCx * safeDt, CLOUD_WRAP_M);
            this.advectCongZ = wrapCentered(this.advectCongZ + (double) wCz * safeDt, CLOUD_WRAP_M);
        }

        // Exact drift-free cloud-space camera coordinates
        double wrappedCamX = wrapCentered(camX, CLOUD_WRAP_BLOCKS);
        double wrappedCamZ = wrapCentered(camZ, CLOUD_WRAP_BLOCKS);
        float camCloudX = (float) (wrappedCamX * CLOUDS_SCALE);
        float camCloudY = CLOUD_PLANET_RADIUS_M + (float) ((camY - CLOUD_SEA_LEVEL_Y) * CLOUDS_SCALE);
        float camCloudZ = (float) (wrappedCamZ * CLOUDS_SCALE);

        this.meanCloudCoverage = (testCoverage >= 0.0f)
                ? clamp01(testCoverage)
                : clamp01(0.35f * this.cloudsParams.l0CovMin + 0.65f * this.cloudsParams.l0CovMax);

        CloudsParams cp = this.cloudsParams;
        int weatherFlags = (HybridConfig.DYNAMIC_WEATHER_ENABLED ? 1 : 0)
                | (HybridConfig.CLOUD_QUALITY != null && HybridConfig.CLOUD_QUALITY.enableCongestus ? 2 : 0)
                | (cp.l0CovMax > 1.0e-4f ? 4 : 0)
                | (cp.l1CovMax > 1.0e-4f ? 8 : 0);

        this.paramWriter.reset(paramsBuf)
                // offset 0: simTimeAndDt (timeSec, dtSec, rain, thunder)
                .putVec4(safeTime, safeDt, rain, thunder)
                // offset 16: camCloudPosAndScale (camCloudXYZ, CLOUDS_SCALE)
                .putVec4(camCloudX, camCloudY, camCloudZ, CLOUDS_SCALE)
                // offset 32: windL0AndL1XZ (cloud-space m/s)
                .putVec4(wL0x, wL0z, wL1x, wL1z)
                // offset 48: windL2AndCongestusXZ (cloud-space m/s)
                .putVec4(wL2x, wL2z, wCx, wCz)
                // offset 64: advectL0AndL1XZ (cloud-space m)
                .putVec4((float) this.advectL0X, (float) this.advectL0Z, (float) this.advectL1X, (float) this.advectL1Z)
                // offset 80: advectL2AndCongestusXZ (cloud-space m)
                .putVec4((float) this.advectL2X, (float) this.advectL2Z, (float) this.advectCongX, (float) this.advectCongZ)
                // offset 96: weatherAxesAndDay (temperature, humidity, wind, dayFactor)
                .putVec4(cp.temperature, cp.humidity, cp.wind, cp.dayFactor)
                // offset 112: l0CoverageAndBlend (covMin, covMax, stratusBlend, altitudeScale)
                .putVec4(cp.l0CovMin, cp.l0CovMax, cp.l0StratusBlend, cp.l0AltitudeScale)
                // offset 128: l0DetailAndSharp (detail0, detail1, edgeSharp0, edgeSharp1)
                .putVec4(cp.l0Detail0, cp.l0Detail1, cp.l0EdgeSharp0, cp.l0EdgeSharp1)
                // offset 144: l0OpticsAndShadow (extCoeff, scatCoeff, l0Shadow, crepuscularAmount)
                .putVec4(cp.l0Extinction, cp.l0Scattering, cp.l0Shadow, cp.crepuscularAmount)
                // offset 160: l1Params (l1CovMin, l1CovMax, l1StratusBlend, congestusBlend)
                .putVec4(cp.l1CovMin, cp.l1CovMax, cp.l1StratusBlend, cp.congestusBlend)
                // offset 176: highCloudAmounts (cirrusAmount, cirrocumulusAmount, noctilucentAmount, meanCoverage)
                .putVec4(cp.cirrusAmount, cp.cirrocumulusAmount, cp.noctilucentAmount, this.meanCloudCoverage)
                // offset 192: windBaseAndStorm (worldWindXZ, localStorm, camWorldY)
                .putVec4(this.localWindX, this.localWindZ, this.localStormStrength, (float) camY)
                // offset 208: layerRadiiM (cuBaseR, cuThick, acBaseR, acThick)
                .putVec4(CLOUD_PLANET_RADIUS_M + CUMULUS_ALT_M, CUMULUS_THICK_M,
                        CLOUD_PLANET_RADIUS_M + ALTO_ALT_M, ALTO_THICK_M)
                // offset 224: highRadiiM (congBaseR, congThick, cirrusR, cirrusThick)
                .putVec4(CLOUD_PLANET_RADIUS_M + CONGESTUS_ALT_M, CONGESTUS_THICK_M,
                        CLOUD_PLANET_RADIUS_M + CIRRUS_ALT_M, CIRRUS_THICK_M)
                // offset 240: weatherFlagsAndFrame (flags, frameCounter, coverageMapDim, 0)
                .putIVec4(weatherFlags, this.frameCounter, COVERAGE_MAP_DIM, 0)
                .finish(PARAMS_BYTES);

        this.frameCounter++;
        this.activeThisFrame = true;
        return true;
    }

    private void initStaticNoises(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        VulkanImage.batchTransitionToCompute(stack, cmd, null, this.noiseInitBatch);

        this.noise3dOutDesc.setImage(this.worleyBubbly3D);
        this.noise3dInitPipeline.bind(cmd, frameIndex);
        this.noise3dInitPipeline.pushConstantsInt4(cmd, 0, WORLEY_DIM, 0, 0);
        this.noise3dInitPipeline.dispatch(cmd,
                HybridResourceUtil.divUp(WORLEY_DIM, 8),
                HybridResourceUtil.divUp(WORLEY_DIM, 8),
                HybridResourceUtil.divUp(WORLEY_DIM, 8));

        this.noise3dOutDesc.setImage(this.worleySwirley3D);
        this.noise3dInitPipeline.bind(cmd, frameIndex);
        this.noise3dInitPipeline.pushConstantsInt4(cmd, 1, WORLEY_DIM, 0, 0);
        this.noise3dInitPipeline.dispatch(cmd,
                HybridResourceUtil.divUp(WORLEY_DIM, 8),
                HybridResourceUtil.divUp(WORLEY_DIM, 8),
                HybridResourceUtil.divUp(WORLEY_DIM, 8));

        this.noise2dOutDesc.setImage(this.cloudNoise2D);
        this.noise2dInitPipeline.bind(cmd, frameIndex);
        this.noise2dInitPipeline.pushConstantsInt4(cmd, 0, NOISE2D_DIM, 0, 0);
        this.noise2dInitPipeline.dispatch(cmd,
                HybridResourceUtil.divUp(NOISE2D_DIM, 8),
                HybridResourceUtil.divUp(NOISE2D_DIM, 8), 1);

        VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.noiseInitBatch);
        this.noisesReady = true;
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
                float dist = 260.0f + h1 * 640.0f;
                float flashWorldY = 220.0f + h2 * 180.0f;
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

    // ---- Pure static Photon 3-axis weather model (unit-tested by WeatherPhysicsTest) ----

    /**
     * Evaluates the continuous 3-axis Photon v1.4 weather model and maps it onto multi-layer
     * cloud shaping, coverage, optical extinction/albedo, and crepuscular ray parameters.
     */
    public static void evaluatePhotonWeather(
            double worldAgeSec,
            long worldDay,
            float sunElev,
            float biomeTemp,
            float biomeHum,
            float rainLevel,
            float thunderLevel,
            float coverageBias,
            boolean dynamicEnabled,
            float testCoverage,
            float testCloudType,
            CloudsParams out
    ) {
        double safeAge = Double.isFinite(worldAgeSec) ? worldAgeSec : 0.0;
        float safeSunElev = Float.isFinite(sunElev) ? sunElev : 0.5f;
        float rain = clamp01(rainLevel);
        float thunder = clamp01(thunderLevel);
        float bTemp = clamp01(Float.isFinite(biomeTemp) ? biomeTemp : 0.5f);
        float bHum = clamp01(Float.isFinite(biomeHum) ? biomeHum : 0.5f);
        float bias = Float.isFinite(coverageBias) ? coverageBias : 0.0f;

        float dayFactor = smoothstep(-0.08f, 0.14f, safeSunElev);
        float timeSunrise = (float) Math.exp(-90.0 * (safeSunElev - 0.02) * (safeSunElev - 0.02));
        float timeMidnight = smoothstep(-0.05f, -0.35f, safeSunElev);

        // 1. 3-axis continuous weather curves (Photon weather/core.glsl)
        float temp;
        float hum;
        float wind;
        if (dynamicEnabled) {
            temp = lerp(0.0f, 1.0f, noise1D(safeAge * (0.37 * PHI / 600.0) + 2.5));
            hum = lerp(0.22f, 0.78f, noise1D(safeAge * (0.37 * PHI / 600.0) + 46.618));
            wind = lerp(0.05f, 0.95f, noise1D(safeAge * (0.50 * PHI / 600.0) + 83.236));
        } else {
            temp = 0.55f;
            hum = 0.45f;
            wind = 0.40f;
        }

        // Time-of-day & biome nudges
        temp -= 0.16f * timeSunrise + 0.18f * timeMidnight;
        temp *= 1.0f + (bTemp - 0.6f) * 0.10f;
        hum *= 1.0f + (bHum + 0.2f) * 0.10f;

        // Rain pushes humidity up and cools air toward Nimbostratus; thunder keeps convective energy
        hum = clamp01(hum + rain * 0.95f + thunder * 0.25f);
        wind = clamp01(wind + 0.33f * rain + 0.30f * thunder);
        temp = clamp01(temp - 0.22f * rain * (1.0f - 0.5f * thunder));

        out.temperature = temp;
        out.humidity = hum;
        out.wind = wind;
        out.dayFactor = dayFactor;

        // 2. Layer 0 Cumulus / Stratocumulus / Stratus / Nimbostratus blend
        float stBlend = dampen(linearStep(0.5f, 1.0f, 1.0f - temp)) * dampen(1.0f - wind);
        float rainStratusTarget = rain * (1.0f - 0.52f * thunder);
        stBlend = lerp(stBlend, 0.52f, clamp01(rainStratusTarget));

        // 3. Layer 0 coverage (Photon formula + cohesive overcast for rain/thunder)
        float tempW = 1.0f - 0.15f * linearStep(0.6f, 1.0f, temp);
        float humW = 0.40f * hum + 0.50f * hum * hum;
        float varScale = 0.10f + 0.10f * wind;
        float covBase = tempW * humW + 0.30f * stBlend * stBlend + bias;
        float covMin = clamp01(covBase - 0.10f * varScale);
        float covMax = clamp01(covBase + 1.00f * varScale);

        // Cohesive overcast deck under Rain / Thunder (eliminates blue sky holes during storms)
        if (rain > 0.0f) {
            covMin = lerp(covMin, 0.72f, smoothstep(0.10f, 0.95f, rain));
            covMax = lerp(covMax, 0.98f, smoothstep(0.05f, 0.85f, rain));
        }
        if (thunder > 0.0f) {
            covMin = lerp(covMin, 0.82f, smoothstep(0.10f, 0.85f, thunder));
            covMax = lerp(covMax, 1.00f, smoothstep(0.05f, 0.70f, thunder));
        }

        // 4. Layer 1 Altocumulus / Altostratus
        float l1StBlend = cubicSmooth(linearStep(0.5f, 0.66f, 1.0f - temp));
        float acScale = (0.5f * linearStep(0.4f, 1.0f, hum) + 0.5f)
                * linearStep(0.4f, 0.66f, wind)
                * linearStep(1.0f, 0.8f, temp);
        float l1AcMin = acScale * 0.5f;
        float l1AcMax = acScale * 1.5f;
        float l1As = linearStep(0.25f, 0.45f, wind * hum);
        float l1CovMin = clamp01(lerp(l1AcMin, l1As, l1StBlend));
        float l1CovMax = clamp01(lerp(l1AcMax, l1As, l1StBlend));
        float stormL1 = clamp01(Math.max(rain * 0.90f, thunder * 0.95f));
        if (stormL1 > 0.01f) {
            l1CovMin = lerp(l1CovMin, 0.74f, smoothstep(0.15f, 0.85f, stormL1));
            l1CovMax = lerp(l1CovMax, 0.96f, smoothstep(0.10f, 0.80f, stormL1));
            l1StBlend = Math.max(l1StBlend, 0.70f * stormL1);
        }

        // 5. Distant Cumulus Congestus
        float l0HighCov = linearStep(0.45f, 0.50f, covMin * 0.66f + covMax * 0.33f);
        float congBase = clamp01(1.5f * dampen(dampen(
                linearStep(0.5f, 1.0f, temp) * linearStep(0.3f, 0.9f, hum) * wind * wind))
                * (1.0f - l0HighCov));
        float congThunderBoost = smoothstep(0.25f, 0.90f, thunder) * 0.65f;
        float congBlend = clamp01(Math.max(congBase, congThunderBoost));

        // 6. High-altitude planar ice clouds (Cirrus, Cirrocumulus, Noctilucent)
        float ciTempW = 0.6f - 0.4f * sqr(linearStep(0.5f, 0.9f, temp))
                + 0.4f * (1.0f - linearStep(0.0f, 0.2f, temp));
        float ciHumW = 1.0f - 0.5f * linearStep(0.5f, 0.75f, hum);
        float cirrusAmt = clamp01(0.55f * ciTempW * ciHumW) * (1.0f - smoothstep(0.35f, 0.75f, rain));
        float ccTempW = 1.0f - 0.3f * linearStep(0.5f, 1.0f, temp);
        float ccHumW = 0.5f + 0.5f * linearStep(0.4f, 1.0f, hum);
        float ccWindW = (float) Math.pow(wind, 1.5);
        float cirrocumAmt = clamp01(0.75f * dampen(ccTempW * ccHumW * ccWindW)) * (1.0f - smoothstep(0.35f, 0.75f, rain));

        float nlcRand = hash01((int) (worldDay * 1973L + 37L));
        float nlcIntensity = dampen(linearStep(0.72f, 1.0f, nlcRand));
        float nlcAmt = nlcIntensity * (1.0f - smoothstep(0.20f, 0.60f, rain));

        // 7. Apply explicit test / benchmark overrides
        if (Float.isFinite(testCloudType) && testCloudType >= 0.0f) {
            float ct = clamp01(testCloudType);
            if (ct <= 0.65f) {
                stBlend = clamp01(1.0f - ct / 0.65f);
            } else {
                stBlend = 0.0f;
                congBlend = clamp01(Math.max(congBlend, (ct - 0.65f) / 0.35f));
            }
        }

        if (Float.isFinite(testCoverage) && testCoverage >= 0.0f) {
            float tc = clamp01(testCoverage);
            if (tc <= 0.005f) {
                covMin = 0.0f;
                covMax = 0.0f;
                l1CovMin = 0.0f;
                l1CovMax = 0.0f;
                congBlend = 0.0f;
                cirrusAmt = 0.0f;
                cirrocumAmt = 0.0f;
                nlcAmt = 0.0f;
            } else {
                covMin = clamp01(tc - 0.18f * (1.0f - tc));
                covMax = clamp01(tc + 0.22f * (1.0f - tc));
            }
        }

        // 8. Detail weights, edge sharpening, altitude scale
        float windTorn = linearStep(0.66f, 0.90f, wind) * (1.0f - stBlend);
        float detail0 = lerp(0.35f * (1.0f + 0.45f * windTorn), 0.11f, stBlend * stBlend);
        float detail1 = lerp(0.40f * (1.0f + 0.45f * windTorn), 0.14f, stBlend);

        float sharp0 = lerp(4.2f, 2.8f, stBlend * stBlend);
        float sharp1 = lerp(14.5f, 9.0f, stBlend * stBlend);

        float covMeanWeighted = 0.25f * covMin + 0.75f * covMax;
        float dynThick = Math.max(
                lerp(0.55f, 1.0f, smoothstep(0.40f, 0.60f, covMeanWeighted)),
                smoothstep(0.15f, 0.75f, thunder)
        );
        float altitudeScale = 0.8f / (dynThick * CUMULUS_THICK_M);

        // 9. Optical coefficients & inter-layer shadow (dramatic darkening for Rain & Thunder!)
        float l1Shadow = linearStep(0.70f, 1.0f, (0.25f * l1CovMin + 0.75f * l1CovMax) * (1.0f + l1StBlend))
                * dampen(dayFactor);
        float l0Shadow = clamp01(Math.max(l1Shadow, rain * 0.45f + thunder * 0.40f));

        float extCoeff = lerp(0.05f, 0.10f, smoothstep(0.0f, 0.30f, Math.abs(safeSunElev)));
        extCoeff *= (1.0f - 0.30f * rain);
        extCoeff *= (1.0f - 0.45f * l0Shadow);
        extCoeff *= (1.0f - 0.35f * stBlend);
        extCoeff = Math.clamp(extCoeff, 0.025f, 0.11f);

        // Single-scattering albedo drops from 1.0 (white cumulus) -> 0.64 (rain) -> ~0.54 (thunder)
        float albedo = lerp(1.0f, 0.64f, rain) * lerp(1.0f, 0.84f, thunder);
        float scatCoeff = extCoeff * albedo;

        // 10. Crepuscular rays (strongest in humid partly-to-mostly cloudy skies)
        float crep = dampen(clamp01(2.0f * hum))
                * linearStep(0.38f, 0.68f, (1.0f + 0.2f * stBlend * stBlend) * (0.66f * covMin + 0.33f * covMax) + 0.09f * l1CovMax)
                * (1.0f - smoothstep(0.70f, 0.98f, rain));

        out.l0CovMin = covMin;
        out.l0CovMax = covMax;
        out.l0StratusBlend = stBlend;
        out.l0AltitudeScale = altitudeScale;
        out.l0Detail0 = detail0;
        out.l0Detail1 = detail1;
        out.l0EdgeSharp0 = sharp0;
        out.l0EdgeSharp1 = sharp1;
        out.l0Extinction = extCoeff;
        out.l0Scattering = scatCoeff;
        out.l0Shadow = l0Shadow;
        out.crepuscularAmount = clamp01(crep);
        out.l1CovMin = l1CovMin;
        out.l1CovMax = l1CovMax;
        out.l1StratusBlend = l1StBlend;
        out.congestusBlend = congBlend;
        out.cirrusAmount = cirrusAmt;
        out.cirrocumulusAmount = cirrocumAmt;
        out.noctilucentAmount = nlcAmt;
    }

    // ---- Legacy static weather physics helpers (unit-tested by WeatherPhysicsTest) ----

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

    public static void computeVerticalShear(float windX, float windZ, float cape, Vector2f out) {
        float wx = Float.isFinite(windX) ? windX : 0.0f;
        float wz = Float.isFinite(windZ) ? windZ : 0.0f;
        float c = clamp01(cape);
        float scale = 0.28f + 0.35f * c;
        float sx = (wx * WIND_VEER_COS - wz * WIND_VEER_SIN) * scale;
        float sz = (wx * WIND_VEER_SIN + wz * WIND_VEER_COS) * scale;
        out.set(sx, sz);
    }

    public static float decayLightningIntensity(float intensity, float dtSec) {
        if (!Float.isFinite(intensity) || intensity <= 0.0f) {
            return 0.0f;
        }
        float clamped = Math.min(1.0f, intensity);
        float safeDt = (Float.isFinite(dtSec) && dtSec > 0.0f) ? dtSec : 0.0f;
        float next = clamped * (float) Math.exp(-safeDt / LIGHTNING_DECAY_TAU_SEC);
        return next < LIGHTNING_SNAP_EPS ? 0.0f : next;
    }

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

    private static float noise1D(double x) {
        long i = (long) Math.floor(x);
        float f = (float) (x - i);
        float u = f * f * (3.0f - 2.0f * f);
        float a = hash01((int) (i * 374761393L));
        float b = hash01((int) ((i + 1L) * 374761393L));
        return lerp(a, b, u);
    }

    /**
     * Wraps {@code value} into {@code [-period/2, +period/2)} continuously across {@code 0.0}.
     * Returns {@code 0.0} for non-finite inputs or non-positive periods.
     */
    public static double wrapCentered(double value, double period) {
        if (!Double.isFinite(value) || !Double.isFinite(period) || period <= 0.0) {
            return 0.0;
        }
        return value - Math.floor(value / period + 0.5) * period;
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

    private static float lerp(float a, float b, float t) {
        return a + (b - a) * t;
    }

    private static float linearStep(float e0, float e1, float x) {
        return clamp01((x - e0) / (e1 - e0));
    }

    private static float smoothstep(float e0, float e1, float x) {
        float t = linearStep(e0, e1, x);
        return t * t * (3.0f - 2.0f * t);
    }

    private static float cubicSmooth(float x) {
        float c = clamp01(x);
        return c * c * (3.0f - 2.0f * c);
    }

    private static float dampen(float x) {
        float c = clamp01(x);
        return c * (2.0f - c);
    }

    private static float sqr(float x) {
        return x * x;
    }

    // ---- Getters ----

    public StorageBuffer getParamsBuffer(int frameIndex) {
        return this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
    }

    public VulkanImage getWorleyBubbly3D() {
        return this.worleyBubbly3D;
    }

    public VulkanImage getWorleySwirley3D() {
        return this.worleySwirley3D;
    }

    public VulkanImage getCloudNoise2D() {
        return this.cloudNoise2D;
    }

    public VulkanImage getCloudCoverageMap() {
        return this.cloudCoverageMap;
    }

    public CloudsParams getCloudsParams() {
        return this.cloudsParams;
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

    public boolean isReady() {
        return this.paramsBuffers != null
                && this.worleyBubbly3D != null
                && this.worleySwirley3D != null
                && this.cloudNoise2D != null
                && this.cloudCoverageMap != null
                && this.noise3dInitPipeline != null
                && this.noise2dInitPipeline != null;
    }

    public boolean isActiveThisFrame() {
        return this.activeThisFrame;
    }
}
