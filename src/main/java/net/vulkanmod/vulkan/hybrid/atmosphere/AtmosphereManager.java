package net.vulkanmod.vulkan.hybrid.atmosphere;

import net.minecraft.client.Minecraft;
import net.vulkanmod.vulkan.hybrid.EnvironmentState;
import net.vulkanmod.vulkan.hybrid.FrameLightingContext;
import net.vulkanmod.vulkan.hybrid.HybridResourceUtil;
import net.vulkanmod.vulkan.hybrid.ParamWriter;
import net.vulkanmod.vulkan.hybrid.PerFrameParamBuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Physical sky/atmosphere LUT manager (Hillaire 2020 parameterization):
 * <ul>
 *     <li>One-time procedural lunar albedo/normal map ({@code atmo_lunar_init.comp})</li>
 *     <li>Dirty-rebuilt transmittance ({@code atmo_transmittance.comp}) and multi-scattering
 *         ({@code atmo_multiscat.comp}) LUTs</li>
 *     <li>Per-frame sky-view ({@code atmo_skyview.comp}) and octahedral sky/cloud environment
 *         ({@code atmo_env_oct.comp}) LUTs run pre-Window A</li>
 *     <li>Per-frame camera-frustum aerial perspective volume ({@code atmo_aerial_lut.comp})
 *         run inside Window A</li>
 * </ul>
 * All compute pipelines use SSBO + image bindings only (no UBOs) so
 * {@code DescriptorSets.useComputeCache = true} remains active with zero descriptor churn.
 */
public class AtmosphereManager {

    public static final int PARAMS_BYTES = 512;

    public static final int LUNAR_MAP_DIM = 256;
    public static final int TRANSMITTANCE_W = 256;
    public static final int TRANSMITTANCE_H = 64;
    public static final int MULTISCAT_DIM = 32;
    public static final int SKYVIEW_W = 192;
    public static final int SKYVIEW_H = 108;
    public static final int ENV_OCT_W = 64;
    public static final int ENV_OCT_H = 32;
    public static final int AERIAL_DIM = 32;

    // Exoatmospheric radiance constants tuned so Hillaire sky integration sits in HDR exposure range.
    // Phase 4 can refine these against reference captures.
    public static final float SUN_RADIANCE_SCALE = 16.0f;
    public static final float MOON_RADIANCE_SCALE = 1.6f;

    private static final float TURBIDITY_REBUILD_EPS = 0.02f;
    private static final float GROUND_ALBEDO_REBUILD_EPS = 0.05f;

    private VulkanImage lunarMap2D;
    private VulkanImage transmittanceLUT;
    private VulkanImage multiScatLUT;
    private VulkanImage skyViewLUT;
    private VulkanImage skyCloudEnvLUT;
    private VulkanImage aerialPerspectiveLUT;
    private VulkanImage dummyWhiteBsm;
    private VulkanImage dummyZeroCoverage;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private final Matrix4f identityMat = new Matrix4f();

    private ComputePipeline lunarInitPipeline;
    private ImageDescriptor lunarOutDesc;

    private ComputePipeline transmittancePipeline;
    private StorageBufferDescriptor transParamsDesc;
    private ImageDescriptor transOutDesc;

    private ComputePipeline multiScatPipeline;
    private StorageBufferDescriptor msParamsDesc;
    private ImageDescriptor msTransDesc;
    private ImageDescriptor msOutDesc;

    private ComputePipeline skyViewPipeline;
    private StorageBufferDescriptor svParamsDesc;
    private ImageDescriptor svTransDesc;
    private ImageDescriptor svMultiScatDesc;
    private ImageDescriptor svOutDesc;

    private ComputePipeline envOctPipeline;
    private StorageBufferDescriptor envParamsDesc;
    private StorageBufferDescriptor envWeatherParamsDesc;
    private ImageDescriptor envSkyViewDesc;
    private ImageDescriptor envOutDesc;
    private ImageDescriptor envCoverageDesc;
    private ImageDescriptor envNoise2DDesc;
    private ImageDescriptor envTransDesc;

    private ComputePipeline aerialLutPipeline;
    private StorageBufferDescriptor aerialParamsDesc;
    private ImageDescriptor aerialTransDesc;
    private ImageDescriptor aerialMultiScatDesc;
    private ImageDescriptor aerialOutDesc;

    // Pre-allocated zero-alloc barrier batches and fallback scratch
    private final VulkanImage[] write1 = new VulkanImage[1];
    private final VulkanImage[] read1 = new VulkanImage[1];
    private final VulkanImage[] read2 = new VulkanImage[2];
    private final VulkanImage[] read4 = new VulkanImage[4];
    private final VulkanImage[] allLutsBatch = new VulkanImage[5];
    private final Vector3f fallbackSunDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f fallbackMoonDir = new Vector3f(0.0f, -1.0f, 0.0f);
    private final Vector3f fallbackRight = new Vector3f(1.0f, 0.0f, 0.0f);
    private final Vector3f fallbackUp = new Vector3f(0.0f, 1.0f, 0.0f);

    private boolean lutsInitialized = false;
    private boolean lunarMapInitialized = false;
    private boolean dummyBsmCleared = false;
    private boolean dummyZeroCovCleared = false;
    private boolean dirtyTransAndMs = true;
    private boolean activeThisFrame = false;

    private float lastBuiltTurbidity = -1.0f;
    private float lastGroundR = -1.0f;
    private float lastGroundG = -1.0f;
    private float lastGroundB = -1.0f;

    private float pendingTurbidity = 1.0f;
    private float pendingGroundR = 0.14f;
    private float pendingGroundG = 0.22f;
    private float pendingGroundB = 0.09f;

    private int frameCounter = 0;

    public void init(int framesNum) {
        cleanUp();
        createImages();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid AtmosphereParams", PARAMS_BYTES, framesNum);
        createPipelines();
        refreshAllLutsBatch();
    }

    private void createImages() {
        this.lunarMap2D = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoLunarMap", LUNAR_MAP_DIM, LUNAR_MAP_DIM, VK_FORMAT_R8G8B8A8_UNORM, true, true);
        this.transmittanceLUT = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoTransmittance", TRANSMITTANCE_W, TRANSMITTANCE_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.multiScatLUT = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoMultiScat", MULTISCAT_DIM, MULTISCAT_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.skyViewLUT = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoSkyView", SKYVIEW_W, SKYVIEW_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.skyCloudEnvLUT = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoSkyCloudEnv", ENV_OCT_W, ENV_OCT_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.aerialPerspectiveLUT = HybridResourceUtil.createComputeTarget3D(
                "Hybrid AtmoAerialPerspective", AERIAL_DIM, AERIAL_DIM, AERIAL_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.dummyWhiteBsm = VulkanImage.builder(1, 1)
                .setName("Hybrid AtmoDummyWhiteBsm")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
        this.dummyZeroCoverage = VulkanImage.builder(1, 1)
                .setName("Hybrid AtmoDummyZeroCoverage")
                .setFormat(VK_FORMAT_R16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    private void createPipelines() {
        this.lunarOutDesc = new ImageDescriptor(0, "image2D", "outLunarMap", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.lunarInitPipeline = ComputePipeline.builder("atmo_lunar_init")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_lunar_init.comp")
                .addImageDescriptor(this.lunarOutDesc)
                .build();

        this.transParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.transOutDesc = new ImageDescriptor(1, "image2D", "outTransmittance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.transmittancePipeline = ComputePipeline.builder("atmo_transmittance")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_transmittance.comp")
                .addStorageBuffer(this.transParamsDesc)
                .addImageDescriptor(this.transOutDesc)
                .build();

        this.msParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.msTransDesc = new ImageDescriptor(1, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.msOutDesc = new ImageDescriptor(2, "image2D", "outMultiScat", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.multiScatPipeline = ComputePipeline.builder("atmo_multiscat")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_multiscat.comp")
                .addStorageBuffer(this.msParamsDesc)
                .addImageDescriptor(this.msTransDesc)
                .addImageDescriptor(this.msOutDesc)
                .build();

        this.svParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.svTransDesc = new ImageDescriptor(1, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.svMultiScatDesc = new ImageDescriptor(2, "sampler2D", "multiScatLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.svOutDesc = new ImageDescriptor(3, "image2D", "outSkyView", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.skyViewPipeline = ComputePipeline.builder("atmo_skyview")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_skyview.comp")
                .addStorageBuffer(this.svParamsDesc)
                .addImageDescriptor(this.svTransDesc)
                .addImageDescriptor(this.svMultiScatDesc)
                .addImageDescriptor(this.svOutDesc)
                .build();

        this.envParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.envWeatherParamsDesc = new StorageBufferDescriptor(1, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.envSkyViewDesc = new ImageDescriptor(2, "sampler2D", "skyViewLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envOutDesc = new ImageDescriptor(3, "image2D", "outSkyCloudEnv", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.envCoverageDesc = new ImageDescriptor(4, "sampler2D", "cloudCoverageMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envNoise2DDesc = new ImageDescriptor(5, "sampler2D", "cloudNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envTransDesc = new ImageDescriptor(6, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envOctPipeline = ComputePipeline.builder("atmo_env_oct")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_env_oct.comp")
                .addStorageBuffer(this.envParamsDesc)
                .addStorageBuffer(this.envWeatherParamsDesc)
                .addImageDescriptor(this.envSkyViewDesc)
                .addImageDescriptor(this.envOutDesc)
                .addImageDescriptor(this.envCoverageDesc)
                .addImageDescriptor(this.envNoise2DDesc)
                .addImageDescriptor(this.envTransDesc)
                .build();

        this.aerialParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.aerialTransDesc = new ImageDescriptor(1, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aerialMultiScatDesc = new ImageDescriptor(2, "sampler2D", "multiScatLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aerialOutDesc = new ImageDescriptor(3, "image3D", "outAerialPerspective", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.aerialLutPipeline = ComputePipeline.builder("atmo_aerial_lut")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_aerial_lut.comp")
                .addStorageBuffer(this.aerialParamsDesc)
                .addImageDescriptor(this.aerialTransDesc)
                .addImageDescriptor(this.aerialMultiScatDesc)
                .addImageDescriptor(this.aerialOutDesc)
                .build();
    }

    private void refreshAllLutsBatch() {
        this.allLutsBatch[0] = this.transmittanceLUT;
        this.allLutsBatch[1] = this.multiScatLUT;
        this.allLutsBatch[2] = this.skyViewLUT;
        this.allLutsBatch[3] = this.skyCloudEnvLUT;
        this.allLutsBatch[4] = this.aerialPerspectiveLUT;
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid AtmosphereParams", PARAMS_BYTES, newFramesNum);
        }
    }

    public void resetHistory() {
        this.dirtyTransAndMs = true;
        this.frameCounter = 0;
    }

    public void cleanUp() {
        this.lunarInitPipeline = HybridResourceUtil.cleanUpPipeline(this.lunarInitPipeline);
        this.transmittancePipeline = HybridResourceUtil.cleanUpPipeline(this.transmittancePipeline);
        this.multiScatPipeline = HybridResourceUtil.cleanUpPipeline(this.multiScatPipeline);
        this.skyViewPipeline = HybridResourceUtil.cleanUpPipeline(this.skyViewPipeline);
        this.envOctPipeline = HybridResourceUtil.cleanUpPipeline(this.envOctPipeline);
        this.aerialLutPipeline = HybridResourceUtil.cleanUpPipeline(this.aerialLutPipeline);

        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }

        this.lunarMap2D = HybridResourceUtil.freeImage(this.lunarMap2D);
        this.transmittanceLUT = HybridResourceUtil.freeImage(this.transmittanceLUT);
        this.multiScatLUT = HybridResourceUtil.freeImage(this.multiScatLUT);
        this.skyViewLUT = HybridResourceUtil.freeImage(this.skyViewLUT);
        this.skyCloudEnvLUT = HybridResourceUtil.freeImage(this.skyCloudEnvLUT);
        this.aerialPerspectiveLUT = HybridResourceUtil.freeImage(this.aerialPerspectiveLUT);
        this.dummyWhiteBsm = HybridResourceUtil.freeImage(this.dummyWhiteBsm);
        this.dummyZeroCoverage = HybridResourceUtil.freeImage(this.dummyZeroCoverage);
        refreshAllLutsBatch();

        this.lutsInitialized = false;
        this.lunarMapInitialized = false;
        this.dummyBsmCleared = false;
        this.dummyZeroCovCleared = false;
        this.dirtyTransAndMs = true;
        this.activeThisFrame = false;
        this.lastBuiltTurbidity = -1.0f;
        this.lastGroundR = -1.0f;
        this.lastGroundG = -1.0f;
        this.lastGroundB = -1.0f;
        this.frameCounter = 0;
    }

    /**
     * Backward-compatible overload without weather/BSM inputs.
     */
    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            FrameLightingContext ctx,
            CelestialState celestial,
            Matrix4f invCurrUnjitteredVP,
            Matrix4f currUnjitteredVP,
            Matrix4f prevUnjitteredVP,
            double camX, double camY, double camZ,
            float timeSec,
            boolean cloudsEnabled
    ) {
        return prepareParams(
                cmd, frameIndex, ctx, celestial,
                invCurrUnjitteredVP, currUnjitteredVP, prevUnjitteredVP,
                camX, camY, camZ, timeSec, cloudsEnabled,
                null, null, 0.0f, 0.0f, 1536.0f, false
        );
    }

    /**
     * Packs {@code AtmosphereParams} for {@code frameIndex}, performs one-time initialization
     * for {@code dummyWhiteBsm}, {@code dummyZeroCoverage}, and {@code lunarMap2D}, and determines
     * whether per-frame LUT dispatches should run (Overworld only).
     *
     * @return {@code true} when the caller should invoke {@link #dispatchPreWindowASky},
     *         {@link #dispatchPreWindowAEnv}, and {@link #dispatchAerialWindowA} this frame;
     *         {@code false} when skipped (all LUTs are guaranteed to be in
     *         {@code SHADER_READ_ONLY_OPTIMAL} with valid params).
     */
    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            FrameLightingContext ctx,
            CelestialState celestial,
            Matrix4f invCurrUnjitteredVP,
            Matrix4f currUnjitteredVP,
            Matrix4f prevUnjitteredVP,
            double camX, double camY, double camZ,
            float timeSec,
            boolean cloudsEnabled,
            WeatherSimulationManager weatherMgr,
            Matrix4f cloudShadowVP,
            float bsmOriginX,
            float bsmOriginZ,
            float bsmHalfExtentM,
            boolean bsmActive
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || ctx == null || !isReady()) {
            this.activeThisFrame = false;
            return false;
        }

        Vector3f sunDir;
        float sunElev;
        Vector3f moonDir;
        float moonPhaseAngleRad;
        Vector3f moonRight;
        float moonAngRadius;
        Vector3f moonUp;
        float sunAngRadius;
        Vector3f moonSunLightDir;
        float moonPhaseFactor;
        float turbidity;
        float earthshine;
        float rain;
        float thunder;

        if (celestial != null) {
            sunDir = celestial.getVisualSunDir();
            sunElev = celestial.getSunElevation();
            moonDir = celestial.getVisualMoonDir();
            moonPhaseAngleRad = celestial.getMoonPhaseAngleRad();
            moonRight = celestial.getMoonRight();
            moonAngRadius = celestial.getMoonAngularRadiusRad();
            moonUp = celestial.getMoonUp();
            sunAngRadius = celestial.getSunAngularRadiusRad();
            moonSunLightDir = celestial.getMoonSunLightDir();
            moonPhaseFactor = celestial.getMoonPhaseFactor();
            turbidity = celestial.getMieTurbidity();
            earthshine = celestial.getEarthshineIntensity();
            rain = celestial.getRainLevel();
            thunder = celestial.getThunderLevel();
        } else {
            this.fallbackSunDir.set(ctx.sunDirX, ctx.sunDirY, ctx.sunDirZ);
            if (this.fallbackSunDir.lengthSquared() < 1.0e-6f) {
                this.fallbackSunDir.set(0.0f, 1.0f, 0.0f);
            } else {
                this.fallbackSunDir.normalize();
            }
            sunDir = this.fallbackSunDir;
            sunElev = ctx.rawSunElevation;
            this.fallbackMoonDir.set(-sunDir.x, -sunDir.y, -sunDir.z);
            moonDir = this.fallbackMoonDir;
            moonPhaseAngleRad = 0.0f;
            moonRight = this.fallbackRight;
            moonAngRadius = 0.025f;
            moonUp = this.fallbackUp;
            sunAngRadius = 0.0175f;
            moonSunLightDir = sunDir;
            moonPhaseFactor = 0.5f;
            turbidity = 1.0f;
            earthshine = 0.04f;
            rain = ctx.rainLevel;
            thunder = ctx.thunderLevel;
        }

        float temp = ctx.biomeTemperature;
        float hum = ctx.biomeHumidity;
        float snowW = smoothstep(0.25f, 0.05f, temp);
        float desertW = smoothstep(0.75f, 0.95f, temp) * smoothstep(0.30f, 0.12f, hum);
        float groundR = lerp(0.15f, 0.26f, desertW);
        float groundG = lerp(0.16f, 0.23f, desertW);
        float groundB = lerp(0.18f, 0.19f, desertW);
        groundR = lerp(groundR, 0.58f, snowW);
        groundG = lerp(groundG, 0.62f, snowW);
        groundB = lerp(groundB, 0.68f, snowW);

        float camAltitudeKm = Math.max(0.05f, ((float) camY - 62.0f) * 0.001f + 0.20f);
        float cloudCover = (weatherMgr != null)
                ? weatherMgr.getMeanCloudCoverage()
                : (rain * 0.65f + thunder * 0.30f);
        float overcast = clamp01(rain * 0.45f + thunder * 0.45f);
        boolean weatherActive = (weatherMgr != null && weatherMgr.isActiveThisFrame());
        int atmoFlags = (cloudsEnabled ? 1 : 0)
                | (bsmActive ? 2 : 0)
                | (weatherActive ? 4 : 0);

        this.pendingTurbidity = turbidity;
        this.pendingGroundR = groundR;
        this.pendingGroundG = groundG;
        this.pendingGroundB = groundB;

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrUnjitteredVP
                .putMat4(invCurrUnjitteredVP != null ? invCurrUnjitteredVP : this.identityMat)
                // offset 64: currUnjitteredVP
                .putMat4(currUnjitteredVP != null ? currUnjitteredVP : this.identityMat)
                // offset 128: prevUnjitteredVP
                .putMat4(prevUnjitteredVP != null ? prevUnjitteredVP : this.identityMat)
                // offset 192: cloudShadowVP
                .putMat4(cloudShadowVP != null ? cloudShadowVP : this.identityMat)
                // offset 256: visualSunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, sunElev)
                // offset 272: visualMoonDirAndPhase
                .putVec4(moonDir.x, moonDir.y, moonDir.z, moonPhaseAngleRad)
                // offset 288: moonRightAndScale
                .putVec4(moonRight.x, moonRight.y, moonRight.z, moonAngRadius)
                // offset 304: moonUpAndSunRadius
                .putVec4(moonUp.x, moonUp.y, moonUp.z, sunAngRadius)
                // offset 320: moonSunLightDirAndInt
                .putVec4(moonSunLightDir.x, moonSunLightDir.y, moonSunLightDir.z, moonPhaseFactor)
                // offset 336: sunRadianceAndTurb
                .putVec4(
                        SUN_RADIANCE_SCALE * 1.0f,
                        SUN_RADIANCE_SCALE * 0.985f,
                        SUN_RADIANCE_SCALE * 0.955f,
                        turbidity)
                // offset 352: moonRadianceAndEarth (base un-phased lunar radiance; phase is in moonSunLightDirAndInt.w)
                .putVec4(
                        MOON_RADIANCE_SCALE * 0.85f,
                        MOON_RADIANCE_SCALE * 0.92f,
                        MOON_RADIANCE_SCALE * 1.0f,
                        earthshine)
                // offset 368: camWorldPosAndTime (mod-4096 XZ avoids float32 precision drift far from spawn)
                .putVec4(
                        (float) (camX - Math.floor(camX / 4096.0) * 4096.0),
                        (float) camY,
                        (float) (camZ - Math.floor(camZ / 4096.0) * 4096.0),
                        timeSec)
                // offset 384: groundAlbedoAndPlanetH
                .putVec4(groundR, groundG, groundB, camAltitudeKm)
                // offset 400: weatherGlobal
                .putVec4(rain, thunder, cloudCover, overcast)
                // offset 416: cloudShadowBounds
                .putVec4(bsmOriginX, bsmOriginZ, bsmHalfExtentM, bsmActive ? 1.0f : 0.0f);
        // offset 432..495: lightning0..3
        for (int i = 0; i < 4; i++) {
            if (weatherMgr != null) {
                this.paramWriter.putVec4(
                        weatherMgr.getLightningCamRelX(i),
                        weatherMgr.getLightningCamRelY(i),
                        weatherMgr.getLightningCamRelZ(i),
                        weatherMgr.getLightningIntensity(i));
            } else {
                this.paramWriter.putVec4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        // offset 496: atmoFlagsAndFrame
        this.paramWriter
                .putIVec4(ctx.dimMode, atmoFlags, this.frameCounter, AERIAL_DIM)
                .finish(PARAMS_BYTES);

        Minecraft mc = Minecraft.getInstance();
        if (mc == null || !mc.isPaused()) {
            this.frameCounter++;
        }

        if (cmd != null && (!this.dummyBsmCleared || !this.dummyZeroCovCleared || !this.lunarMapInitialized)) {
            try (MemoryStack stack = stackPush()) {
                initOneTimeResources(stack, cmd, frameIndex);
            }
        }

        if (ctx.dimMode != EnvironmentState.DIM_OVERWORLD) {
            if (cmd != null) {
                try (MemoryStack stack = stackPush()) {
                    if (!this.lutsInitialized) {
                        this.dirtyTransAndMs = true;
                        dispatchPreWindowA(stack, cmd, frameIndex);
                        this.write1[0] = this.aerialPerspectiveLUT;
                        VulkanImage.batchTransitionToCompute(stack, cmd, null, this.write1);
                        dispatchAerialWindowA(cmd, frameIndex);
                    }
                    ensureAllLutsReadable(stack, cmd);
                }
            }
            this.activeThisFrame = false;
            return false;
        }

        if (!this.lutsInitialized
                || Math.abs(turbidity - this.lastBuiltTurbidity) > TURBIDITY_REBUILD_EPS
                || Math.abs(groundR - this.lastGroundR) > GROUND_ALBEDO_REBUILD_EPS
                || Math.abs(groundG - this.lastGroundG) > GROUND_ALBEDO_REBUILD_EPS
                || Math.abs(groundB - this.lastGroundB) > GROUND_ALBEDO_REBUILD_EPS) {
            this.dirtyTransAndMs = true;
        }

        this.activeThisFrame = true;
        return true;
    }

    private void initOneTimeResources(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        if (!this.dummyBsmCleared && this.dummyWhiteBsm != null) {
            this.dummyWhiteBsm.transitionImageLayout(stack, cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkClearColorValue clear = VkClearColorValue.calloc(stack);
            clear.float32(0, 1.0f);
            clear.float32(1, 1.0f);
            clear.float32(2, 1.0f);
            clear.float32(3, 1.0f);
            VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
            range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);
            vkCmdClearColorImage(cmd, this.dummyWhiteBsm.getId(),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clear, range);
            this.write1[0] = this.dummyWhiteBsm;
            VulkanImage.batchTransitionToShaderRead(stack, cmd, this.write1);
            this.dummyBsmCleared = true;
        }

        if (!this.dummyZeroCovCleared && this.dummyZeroCoverage != null) {
            this.dummyZeroCoverage.transitionImageLayout(stack, cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkClearColorValue clear = VkClearColorValue.calloc(stack);
            clear.float32(0, 0.0f);
            clear.float32(1, 0.0f);
            clear.float32(2, 0.0f);
            clear.float32(3, 0.0f);
            VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
            range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);
            vkCmdClearColorImage(cmd, this.dummyZeroCoverage.getId(),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clear, range);
            this.write1[0] = this.dummyZeroCoverage;
            VulkanImage.batchTransitionToShaderRead(stack, cmd, this.write1);
            this.dummyZeroCovCleared = true;
        }

        if (!this.lunarMapInitialized && this.lunarMap2D != null && this.lunarInitPipeline != null) {
            this.write1[0] = this.lunarMap2D;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.write1);
            this.lunarOutDesc.setImage(this.lunarMap2D);
            this.lunarInitPipeline.dispatch(cmd, frameIndex,
                    HybridResourceUtil.divUp(LUNAR_MAP_DIM, 8),
                    HybridResourceUtil.divUp(LUNAR_MAP_DIM, 8), 1);
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.write1);
            this.lunarMapInitialized = true;
        }
    }

    /**
     * Backward-compatible wrapper dispatching both {@link #dispatchPreWindowASky} and
     * {@link #dispatchPreWindowAEnv} with no weather/BSM inputs.
     */
    public void dispatchPreWindowA(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        dispatchPreWindowASky(stack, cmd, frameIndex);
        dispatchPreWindowAEnv(stack, cmd, frameIndex, null, this.dummyWhiteBsm);
    }

    /**
     * Sub-batch 1a: rebuilds dirty transmittance/multi-scattering LUTs and updates sky-view LUT
     * prior to Window A. Leaves {@code skyViewLUT} in {@code SHADER_READ_ONLY_OPTIMAL}.
     */
    public void dispatchPreWindowASky(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || !isReady()) {
            return;
        }

        if (this.dirtyTransAndMs) {
            this.write1[0] = this.transmittanceLUT;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.write1);
            this.transParamsDesc.setBuffer(paramsBuf);
            this.transOutDesc.setImage(this.transmittanceLUT);
            this.transmittancePipeline.dispatch(cmd, frameIndex,
                    HybridResourceUtil.divUp(TRANSMITTANCE_W, 8),
                    HybridResourceUtil.divUp(TRANSMITTANCE_H, 8), 1);

            this.read1[0] = this.transmittanceLUT;
            this.write1[0] = this.multiScatLUT;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.read1, this.write1);
            this.msParamsDesc.setBuffer(paramsBuf);
            this.msTransDesc.setImage(this.transmittanceLUT);
            this.msOutDesc.setImage(this.multiScatLUT);
            this.multiScatPipeline.dispatch(cmd, frameIndex, MULTISCAT_DIM, MULTISCAT_DIM, 1);

            this.lutsInitialized = true;
            this.dirtyTransAndMs = false;
            this.lastBuiltTurbidity = this.pendingTurbidity;
            this.lastGroundR = this.pendingGroundR;
            this.lastGroundG = this.pendingGroundG;
            this.lastGroundB = this.pendingGroundB;
        }

        this.read2[0] = this.transmittanceLUT;
        this.read2[1] = this.multiScatLUT;
        this.write1[0] = this.skyViewLUT;
        VulkanImage.batchTransitionToCompute(stack, cmd, this.read2, this.write1);
        this.svParamsDesc.setBuffer(paramsBuf);
        this.svTransDesc.setImage(this.transmittanceLUT);
        this.svMultiScatDesc.setImage(this.multiScatLUT);
        this.svOutDesc.setImage(this.skyViewLUT);
        this.skyViewPipeline.dispatch(cmd, frameIndex,
                HybridResourceUtil.divUp(SKYVIEW_W, 8),
                HybridResourceUtil.divUp(SKYVIEW_H, 8), 1);

        this.read1[0] = this.skyViewLUT;
        VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.read1);
    }

    /**
     * Sub-batch 1b: updates the octahedral sky/cloud environment LUT ({@code atmo_env_oct.comp})
     * using {@code skyViewLUT}, {@code WeatherParams}, {@code cloudCoverageMap}, {@code cloudNoise2D},
     * and Beer shadow map. Leaves {@code skyCloudEnvLUT} in {@code GENERAL} so the caller's existing
     * Window A pre-barrier transitions it into {@code SHADER_READ_ONLY_OPTIMAL} with
     * {@code readInFragment = true} at zero extra cost.
     */
    public void dispatchPreWindowAEnv(
            MemoryStack stack,
            VkCommandBuffer cmd,
            int frameIndex,
            WeatherSimulationManager weatherMgr,
            VulkanImage beerShadowMap
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || !isReady()) {
            return;
        }

        StorageBuffer weatherParamsBuf = (weatherMgr != null && weatherMgr.getParamsBuffer(frameIndex) != null)
                ? weatherMgr.getParamsBuffer(frameIndex)
                : paramsBuf;
        VulkanImage covMap = (weatherMgr != null && weatherMgr.getCloudCoverageMap() != null)
                ? weatherMgr.getCloudCoverageMap()
                : this.dummyZeroCoverage;
        VulkanImage noise2D = (weatherMgr != null && weatherMgr.getCloudNoise2D() != null)
                ? weatherMgr.getCloudNoise2D()
                : this.dummyWhiteBsm;
        VulkanImage bsm = (beerShadowMap != null) ? beerShadowMap : this.dummyWhiteBsm;

        this.read4[0] = this.skyViewLUT;
        this.read4[1] = covMap;
        this.read4[2] = noise2D;
        this.read4[3] = bsm;
        this.write1[0] = this.skyCloudEnvLUT;
        // readInFragment = true keeps skyViewLUT, cloudCoverageMap, and beerShadowMap visible to terrain_translucent.fsh.
        VulkanImage.batchTransitionCompute(stack, cmd, this.read4, this.write1, null, true);

        this.envParamsDesc.setBuffer(paramsBuf);
        this.envWeatherParamsDesc.setBuffer(weatherParamsBuf);
        this.envSkyViewDesc.setImage(this.skyViewLUT);
        this.envOutDesc.setImage(this.skyCloudEnvLUT);
        this.envCoverageDesc.setImage(covMap);
        this.envNoise2DDesc.setImage(noise2D);
        this.envTransDesc.setImage(this.transmittanceLUT);
        this.envOctPipeline.dispatch(cmd, frameIndex,
                HybridResourceUtil.divUp(ENV_OCT_W, 8),
                HybridResourceUtil.divUp(ENV_OCT_H, 8), 1);
    }

    /**
     * Dispatches the camera-frustum aerial perspective volume LUT inside Window A.
     * Caller owns {@code aerialPerspectiveLUT} layout transitions via Window A write batch
     * and post-Window B read batch.
     */
    public void dispatchAerialWindowA(VkCommandBuffer cmd, int frameIndex) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || this.aerialLutPipeline == null) {
            return;
        }
        this.aerialParamsDesc.setBuffer(paramsBuf);
        this.aerialTransDesc.setImage(this.transmittanceLUT);
        this.aerialMultiScatDesc.setImage(this.multiScatLUT);
        this.aerialOutDesc.setImage(this.aerialPerspectiveLUT);
        this.aerialLutPipeline.dispatch(cmd, frameIndex,
                HybridResourceUtil.divUp(AERIAL_DIM, 8),
                HybridResourceUtil.divUp(AERIAL_DIM, 8), 1);
    }

    /**
     * Ensures all atmosphere LUTs are in {@code SHADER_READ_ONLY_OPTIMAL} (no-op for images
     * already in that layout). Used for non-Overworld dimensions and first-frame fallback.
     */
    public void ensureAllLutsReadable(MemoryStack stack, VkCommandBuffer cmd) {
        VulkanImage.batchTransitionToShaderRead(stack, cmd, this.allLutsBatch);
    }

    public StorageBuffer getParamsBuffer(int frameIndex) {
        return this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
    }

    public VulkanImage getLunarMap2D() {
        return this.lunarMap2D;
    }

    public VulkanImage getTransmittanceLUT() {
        return this.transmittanceLUT;
    }

    public VulkanImage getMultiScatLUT() {
        return this.multiScatLUT;
    }

    public VulkanImage getSkyViewLUT() {
        return this.skyViewLUT;
    }

    public VulkanImage getSkyCloudEnvLUT() {
        return this.skyCloudEnvLUT;
    }

    public VulkanImage getAerialPerspectiveLUT() {
        return this.aerialPerspectiveLUT;
    }

    public VulkanImage getDummyWhiteBsm() {
        return this.dummyWhiteBsm;
    }

    public boolean isReady() {
        return this.paramsBuffers != null
                && this.lunarMap2D != null
                && this.transmittanceLUT != null
                && this.multiScatLUT != null
                && this.skyViewLUT != null
                && this.skyCloudEnvLUT != null
                && this.aerialPerspectiveLUT != null
                && this.dummyWhiteBsm != null
                && this.dummyZeroCoverage != null
                && this.lunarInitPipeline != null
                && this.transmittancePipeline != null
                && this.multiScatPipeline != null
                && this.skyViewPipeline != null
                && this.envOctPipeline != null
                && this.aerialLutPipeline != null;
    }

    public boolean isActiveThisFrame() {
        return this.activeThisFrame;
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

    private static float smoothstep(float edge0, float edge1, float x) {
        if (!Float.isFinite(x) || edge0 == edge1) {
            return 0.0f;
        }
        float t = clamp01((x - edge0) / (edge1 - edge0));
        return t * t * (3.0f - 2.0f * t);
    }
}
