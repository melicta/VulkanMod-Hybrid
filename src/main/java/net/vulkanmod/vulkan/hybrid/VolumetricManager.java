package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.CloudStatus;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 6 volumetric atmosphere &amp; clouds manager:
 * <ul>
 *     <li>Amortized {@code 512x512} Beer Shadow Map ({@code cloud_shadow_bsm.comp})</li>
 *     <li>Split Window A/B volumetric clouds ({@code cloud_raymarch.comp} +
 *         {@code cloud_temporal_resolve.comp}) with dynamic {@link HybridConfig.CloudQuality} sizing</li>
 *     <li>{@code 128x64x64} froxel volumetric fog ({@code froxel_inject.comp} + {@code froxel_raymarch.comp})
 *         with directional sun god-rays, ambient sky haze and the height density profile</li>
 *     <li>World-anchored near-field block-light volume ({@link BlockFogManager})</li>
 *     <li>Full-render-res HDR composition ({@code volumetric_composite.comp}) -> {@code hdrColor}
 *         (+ fused {@code depthR32f} and sky/cloud {@code gMotion})</li>
 * </ul>
 */
public class VolumetricManager {

    private static final int FROXEL_X = 128;
    private static final int FROXEL_Y = 64;
    private static final int FROXEL_Z = 64;
    private static final float FROXEL_NEAR = 0.5f;
    private static final float FROXEL_FAR = 320.0f;
    private static final float CLOUD_BOTTOM_Y = WeatherSimulationManager.MACRO_ORIGIN_Y;
    private static final float CLOUD_TOP_Y = WeatherSimulationManager.MACRO_ORIGIN_Y + WeatherSimulationManager.MACRO_HEIGHT_M;

    public static final int BSM_DIM = 512;
    public static final float BSM_HALF_EXTENT_M = 1536.0f;
    private static final float BSM_ANCHOR_SNAP_M = 64.0f;
    private static final float BSM_REF_Y = 540.0f;
    private static final float BSM_Z_RANGE = 2560.0f;
    private static final float BSM_SUN_DOT_REBUILD = 0.998f;
    private static final float BSM_MIN_LIGHT_Y = 0.14f;

    // VolumetricParams std430 size: 3 mat4 (192) + 6 vec4 (96) + 3 ivec4 (48) + vec4 (16) + ivec4 (16)
    // + block-fog tail: ivec4 (16) + 3 vec4 (48) + envFogColorAndStrength vec4 (16)
    // + far shadow cascade: mat4 shadowVP_far (64) + vec4 farShadowCamOffset (16) + vec4 tlasCamOffset (16) = 544 bytes
    public static final int PARAMS_BYTES = 544;

    private int renderWidth;
    private int renderHeight;
    private int giWidth;
    private int giHeight;
    private int cloudTargetW;
    private int cloudTargetH;
    private int cloudRawW;
    private int cloudRawH;
    private HybridConfig.CloudQuality allocatedCloudQuality = HybridConfig.CloudQuality.BALANCED;

    // Cloud targets (dynamic CloudQuality sizing)
    private VulkanImage cloudRawCurr;
    private VulkanImage cloudAuxCurr;
    private final VulkanImage[] cloudHistory = new VulkanImage[2];
    private final VulkanImage[] cloudMeta = new VulkanImage[2];
    private VulkanImage beerShadowMap;
    private boolean bsmInitialized = false;

    // Froxel & HDR targets
    private final VulkanImage[] froxelRaw = new VulkanImage[2];
    private VulkanImage froxelAccum;
    private VulkanImage hdrColor;

    // Fallback dummy resources (lazy, cleared once)
    private VulkanImage dummyDepthR32f;
    private VulkanImage dummySpecular;
    private boolean dummySpecularCleared = false;
    private VulkanImage dummyMotionOut;
    private VulkanImage dummyWhite2D;
    private boolean dummyWhite2DCleared = false;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private FrameLightingContext frameContext;
    private BlockFogManager blockFog;

    // Pre-allocated Beer Shadow Map ortho state (camera-relative, XZ snapped to 64m)
    private final Matrix4f cloudShadowVP = new Matrix4f();
    private final Matrix4f bsmView = new Matrix4f();
    private final Matrix4f bsmProj = new Matrix4f();
    private final Vector3f bsmLightDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f lastBsmSunDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private double bsmOriginX = 0.0;
    private double bsmOriginZ = 0.0;
    private float bsmHalfExtentM = BSM_HALF_EXTENT_M;
    private int bsmTileIdx = 0;
    private boolean bsmForceFull = true;
    private boolean hasBsmAnchor = false;
    private boolean bsmActive = false;

    // Absolute camera position in 0.5-block cells (block-fog world anchoring, double precision in Java)
    private int camCellX;
    private int camCellY;
    private int camCellZ;
    private float camFracCellX;
    private float camFracCellY;
    private float camFracCellZ;

    // cloud_shadow_bsm.comp (16 B PC, bindings 0..9)
    private ComputePipeline bsmPipeline;
    private StorageBufferDescriptor bVolParamsDesc;
    private StorageBufferDescriptor bAtmoParamsDesc;
    private StorageBufferDescriptor bWeatherParamsDesc;
    private ImageDescriptor bMacroVolDesc;
    private ImageDescriptor bWeatherMapDesc;
    private ImageDescriptor bWeatherDynDesc;
    private ImageDescriptor bShapeNoiseDesc;
    private ImageDescriptor bDetailNoiseDesc;
    private ImageDescriptor bCurlNoiseDesc;
    private ImageDescriptor bOutBsmDesc;

    // cloud_raymarch.comp (16 B PC, bindings 0..16)
    private ComputePipeline cloudRaymarchPipeline;
    private StorageBufferDescriptor crVolParamsDesc;
    private StorageBufferDescriptor crAtmoParamsDesc;
    private StorageBufferDescriptor crWeatherParamsDesc;
    private ImageDescriptor crDepthDesc;
    private ImageDescriptor crMacroVolDesc;
    private ImageDescriptor crMacroSupermaskDesc;
    private ImageDescriptor crWeatherMapDesc;
    private ImageDescriptor crWeatherDynDesc;
    private ImageDescriptor crShapeNoiseDesc;
    private ImageDescriptor crDetailNoiseDesc;
    private ImageDescriptor crCurlNoiseDesc;
    private ImageDescriptor crCirrusNoiseDesc;
    private ImageDescriptor crSkyViewDesc;
    private ImageDescriptor crTransDesc;
    private ImageDescriptor crBsmDesc;
    private ImageDescriptor crOutRawDesc;
    private ImageDescriptor crOutAuxDesc;

    // cloud_temporal_resolve.comp (16 B PC, bindings 0..10)
    private ComputePipeline cloudResolvePipeline;
    private StorageBufferDescriptor ctVolParamsDesc;
    private StorageBufferDescriptor ctAtmoParamsDesc;
    private StorageBufferDescriptor ctWeatherParamsDesc;
    private ImageDescriptor ctDepthDesc;
    private ImageDescriptor ctInRawDesc;
    private ImageDescriptor ctInAuxDesc;
    private ImageDescriptor ctInResolvedPrevDesc;
    private ImageDescriptor ctInMetaPrevDesc;
    private ImageDescriptor ctWeatherDynDesc;
    private ImageDescriptor ctOutResolvedDesc;
    private ImageDescriptor ctOutMetaDesc;

    // froxel_inject.comp
    private ComputePipeline froxelInjectPipeline;
    private StorageBufferDescriptor fParamsDesc;
    private ImageDescriptor fShadowDesc;
    private ImageDescriptor fInFroxelDesc;
    private ImageDescriptor fOutFroxelDesc;
    private ImageDescriptor fVoxelOccDesc;
    private ImageDescriptor fShadowFarDesc;
    private AccelerationStructureDescriptor fTlasDesc;
    private ImageDescriptor fBeerShadowDesc;
    private ImageDescriptor fSkyCloudEnvDesc;
    private StorageBufferDescriptor fAtmoParamsDesc;
    private boolean froxelPipelineRtEnabled = false;

    // froxel_raymarch.comp
    private ComputePipeline froxelRaymarchPipeline;
    private StorageBufferDescriptor rParamsDesc;
    private ImageDescriptor rInFroxelRawDesc;
    private ImageDescriptor rOutFroxelAccumDesc;

    // volumetric_composite.comp (bindings 0..23)
    private ComputePipeline compositePipeline;
    private StorageBufferDescriptor mParamsDesc;
    private ImageDescriptor mDepthDesc;
    private ImageDescriptor mAlbedoDesc;
    private ImageDescriptor mNormalDesc;
    private ImageDescriptor mEmissiveDesc;
    private ImageDescriptor mSunDesc;
    private ImageDescriptor mDenoisedDesc;
    private ImageDescriptor mOutDepthR32fDesc;
    private ImageDescriptor mCloudDesc;
    private ImageDescriptor mFroxelAccumDesc;
    private ImageDescriptor mBlockFogDesc;
    private ImageDescriptor mVoxelOccDesc;
    private ImageDescriptor mSpecularDesc;
    private StorageBufferDescriptor mRippleGridDesc;
    private ImageDescriptor mSkyViewDesc;
    private ImageDescriptor mTransDesc;
    private ImageDescriptor mAerialDesc;
    private ImageDescriptor mLunarDesc;
    private StorageBufferDescriptor mAtmoParamsDesc;
    private ImageDescriptor mSkyCloudEnvDesc;
    private ImageDescriptor mOutMotionDesc;
    private ImageDescriptor mCloudMetaDesc;
    private ImageDescriptor mWeatherDynDesc;
    private ImageDescriptor mOutHdrDesc;

    // Pre-allocated zero-alloc barrier batches
    private final VulkanImage[] compositeWriteBatch = new VulkanImage[3];
    private final VulkanImage[] finalReadBatch = new VulkanImage[3];
    private final VulkanImage[] singleImageBatch = new VulkanImage[1];

    private int ping = 0;
    private int lastCurrPing = 0;
    private int frameCounter = 0;
    private boolean hasHistory = false;
    private boolean prevUnderwater = false;
    private int prevDimensionMode = EnvironmentState.DIM_OVERWORLD;
    private int prevFogMode = EnvironmentState.FOG_NONE;
    private boolean prevCloudsEnabled = true;
    private boolean pendingUnderwater = false;
    private int pendingDimensionMode = EnvironmentState.DIM_OVERWORLD;
    private int pendingFogMode = EnvironmentState.FOG_NONE;
    private boolean pendingCloudsEnabled = true;
    private boolean rippleGridActive = false;
    private float rainLevel = 0.0f;
    private final float[] envFogRgbScratch = new float[3];

    public void setRainRippleState(boolean rippleGridActive, float rainLevel) {
        this.rippleGridActive = rippleGridActive;
        this.rainLevel = Math.clamp(rainLevel, 0.0f, 1.0f);
    }

    public void setFrameContext(FrameLightingContext ctx) {
        this.frameContext = ctx;
    }

    public void init(int renderWidth, int renderHeight, int framesNum) {
        updateDimensions(renderWidth, renderHeight);
        createFroxelImages();
        createBsmImage();
        createScreenTargets();
        allocateParamsBuffers(framesNum);
        createPipelines();

        this.blockFog = new BlockFogManager();
        this.blockFog.init(this.renderWidth, this.renderHeight, framesNum);
    }

    private void updateDimensions(int w, int h) {
        this.renderWidth = Math.max(1, w);
        this.renderHeight = Math.max(1, h);
        this.giWidth = Math.max(1, this.renderWidth / 2);
        this.giHeight = Math.max(1, this.renderHeight / 2);
        updateCloudDimensions();
    }

    private void updateCloudDimensions() {
        HybridConfig.CloudQuality q = HybridConfig.CLOUD_QUALITY != null
                ? HybridConfig.CLOUD_QUALITY
                : HybridConfig.CloudQuality.BALANCED;
        this.allocatedCloudQuality = q;
        int targetW = Math.max(2, HybridResourceUtil.divUp(this.renderWidth, q.scaleDiv));
        int targetH = Math.max(2, HybridResourceUtil.divUp(this.renderHeight, q.scaleDiv));
        if (q.useCheckerboard) {
            targetW = (targetW + 1) & ~1;
            targetH = (targetH + 1) & ~1;
        }
        this.cloudTargetW = targetW;
        this.cloudTargetH = targetH;
        this.cloudRawW = q.useCheckerboard ? (targetW / 2) : targetW;
        this.cloudRawH = q.useCheckerboard ? (targetH / 2) : targetH;
    }

    private void createFroxelImages() {
        for (int i = 0; i < 2; i++) {
            this.froxelRaw[i] = HybridResourceUtil.createComputeTarget3D(
                    "Hybrid FroxelRaw_" + i, FROXEL_X, FROXEL_Y, FROXEL_Z, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        }
        this.froxelAccum = HybridResourceUtil.createComputeTarget3D(
                "Hybrid FroxelAccum", FROXEL_X, FROXEL_Y, FROXEL_Z, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
    }

    private void createBsmImage() {
        this.beerShadowMap = VulkanImage.builder(BSM_DIM, BSM_DIM)
                .setName("Hybrid CloudBeerShadowMap")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
        this.bsmInitialized = false;
        this.bsmForceFull = true;
        this.hasBsmAnchor = false;
        this.bsmTileIdx = 0;
    }

    private void createCloudTargets() {
        this.cloudRawCurr = HybridResourceUtil.createComputeTarget2D(
                "Hybrid CloudRawCurr", this.cloudRawW, this.cloudRawH, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.cloudAuxCurr = HybridResourceUtil.createComputeTarget2D(
                "Hybrid CloudAuxCurr", this.cloudRawW, this.cloudRawH, VK_FORMAT_R16G16_SFLOAT, false, true);
        for (int i = 0; i < 2; i++) {
            this.cloudHistory[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid CloudResolved_" + i, this.cloudTargetW, this.cloudTargetH, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
            this.cloudMeta[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid CloudMeta_" + i, this.cloudTargetW, this.cloudTargetH, VK_FORMAT_R16G16_SFLOAT, true, true);
        }
        this.ping = 0;
        this.lastCurrPing = 0;
        this.hasHistory = false;
    }

    private void createScreenTargets() {
        createCloudTargets();
        this.hdrColor = VulkanImage.builder(this.renderWidth, this.renderHeight)
                .setName("Hybrid HdrColor")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid VolumetricParams", PARAMS_BYTES, framesNum);
    }

    private void createPipelines() {
        // 1. cloud_shadow_bsm.comp (16 B PC, bindings 0..9)
        this.bVolParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.bAtmoParamsDesc = new StorageBufferDescriptor(1, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.bWeatherParamsDesc = new StorageBufferDescriptor(2, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.bMacroVolDesc = new ImageDescriptor(3, "sampler3D", "cloudMacroVol", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bWeatherMapDesc = new ImageDescriptor(4, "sampler2D", "weatherMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bWeatherDynDesc = new ImageDescriptor(5, "sampler2D", "weatherDyn", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bShapeNoiseDesc = new ImageDescriptor(6, "sampler3D", "cloudShapeNoise3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bDetailNoiseDesc = new ImageDescriptor(7, "sampler3D", "cloudDetailNoise3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bCurlNoiseDesc = new ImageDescriptor(8, "sampler2D", "curlNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bOutBsmDesc = new ImageDescriptor(9, "image2D", "outBeerShadowMap", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.bsmPipeline = ComputePipeline.builder("cloud_shadow_bsm")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_shadow_bsm.comp")
                .setPushConstantSize(16)
                .addStorageBuffer(this.bVolParamsDesc)
                .addStorageBuffer(this.bAtmoParamsDesc)
                .addStorageBuffer(this.bWeatherParamsDesc)
                .addImageDescriptor(this.bMacroVolDesc)
                .addImageDescriptor(this.bWeatherMapDesc)
                .addImageDescriptor(this.bWeatherDynDesc)
                .addImageDescriptor(this.bShapeNoiseDesc)
                .addImageDescriptor(this.bDetailNoiseDesc)
                .addImageDescriptor(this.bCurlNoiseDesc)
                .addImageDescriptor(this.bOutBsmDesc)
                .build();

        // 2. cloud_raymarch.comp (16 B PC, bindings 0..16)
        this.crVolParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.crAtmoParamsDesc = new StorageBufferDescriptor(1, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.crWeatherParamsDesc = new StorageBufferDescriptor(2, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.crDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crMacroVolDesc = new ImageDescriptor(4, "sampler3D", "cloudMacroVol", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crMacroSupermaskDesc = new ImageDescriptor(5, "sampler3D", "cloudMacroSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crWeatherMapDesc = new ImageDescriptor(6, "sampler2D", "weatherMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crWeatherDynDesc = new ImageDescriptor(7, "sampler2D", "weatherDyn", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crShapeNoiseDesc = new ImageDescriptor(8, "sampler3D", "cloudShapeNoise3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crDetailNoiseDesc = new ImageDescriptor(9, "sampler3D", "cloudDetailNoise3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crCurlNoiseDesc = new ImageDescriptor(10, "sampler2D", "curlNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crCirrusNoiseDesc = new ImageDescriptor(11, "sampler2D", "cirrusNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crSkyViewDesc = new ImageDescriptor(12, "sampler2D", "skyViewLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crTransDesc = new ImageDescriptor(13, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crBsmDesc = new ImageDescriptor(14, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crOutRawDesc = new ImageDescriptor(15, "image2D", "outCloudRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.crOutAuxDesc = new ImageDescriptor(16, "image2D", "outCloudAux", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.cloudRaymarchPipeline = ComputePipeline.builder("cloud_raymarch")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_raymarch.comp")
                .setPushConstantSize(16)
                .addStorageBuffer(this.crVolParamsDesc)
                .addStorageBuffer(this.crAtmoParamsDesc)
                .addStorageBuffer(this.crWeatherParamsDesc)
                .addImageDescriptor(this.crDepthDesc)
                .addImageDescriptor(this.crMacroVolDesc)
                .addImageDescriptor(this.crMacroSupermaskDesc)
                .addImageDescriptor(this.crWeatherMapDesc)
                .addImageDescriptor(this.crWeatherDynDesc)
                .addImageDescriptor(this.crShapeNoiseDesc)
                .addImageDescriptor(this.crDetailNoiseDesc)
                .addImageDescriptor(this.crCurlNoiseDesc)
                .addImageDescriptor(this.crCirrusNoiseDesc)
                .addImageDescriptor(this.crSkyViewDesc)
                .addImageDescriptor(this.crTransDesc)
                .addImageDescriptor(this.crBsmDesc)
                .addImageDescriptor(this.crOutRawDesc)
                .addImageDescriptor(this.crOutAuxDesc)
                .build();

        // 3. cloud_temporal_resolve.comp (16 B PC, bindings 0..10)
        this.ctVolParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.ctAtmoParamsDesc = new StorageBufferDescriptor(1, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.ctWeatherParamsDesc = new StorageBufferDescriptor(2, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.ctDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctInRawDesc = new ImageDescriptor(4, "sampler2D", "inCloudRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctInAuxDesc = new ImageDescriptor(5, "sampler2D", "inCloudAux", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctInResolvedPrevDesc = new ImageDescriptor(6, "sampler2D", "inCloudResolvedPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctInMetaPrevDesc = new ImageDescriptor(7, "sampler2D", "inCloudMetaPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctWeatherDynDesc = new ImageDescriptor(8, "sampler2D", "weatherDyn", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctOutResolvedDesc = new ImageDescriptor(9, "image2D", "outCloudResolved", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.ctOutMetaDesc = new ImageDescriptor(10, "image2D", "outCloudMeta", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.cloudResolvePipeline = ComputePipeline.builder("cloud_temporal_resolve")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_temporal_resolve.comp")
                .setPushConstantSize(16)
                .addStorageBuffer(this.ctVolParamsDesc)
                .addStorageBuffer(this.ctAtmoParamsDesc)
                .addStorageBuffer(this.ctWeatherParamsDesc)
                .addImageDescriptor(this.ctDepthDesc)
                .addImageDescriptor(this.ctInRawDesc)
                .addImageDescriptor(this.ctInAuxDesc)
                .addImageDescriptor(this.ctInResolvedPrevDesc)
                .addImageDescriptor(this.ctInMetaPrevDesc)
                .addImageDescriptor(this.ctWeatherDynDesc)
                .addImageDescriptor(this.ctOutResolvedDesc)
                .addImageDescriptor(this.ctOutMetaDesc)
                .build();

        buildFroxelInjectPipeline();

        this.rParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rInFroxelRawDesc = new ImageDescriptor(1, "sampler3D", "inFroxelRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rOutFroxelAccumDesc = new ImageDescriptor(2, "image3D", "outFroxelAccum", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.froxelRaymarchPipeline = ComputePipeline.builder("froxel_raymarch")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/froxel_raymarch.comp")
                .addStorageBuffer(this.rParamsDesc)
                .addImageDescriptor(this.rInFroxelRawDesc)
                .addImageDescriptor(this.rOutFroxelAccumDesc)
                .build();

        this.mParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.mDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mAlbedoDesc = new ImageDescriptor(2, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mNormalDesc = new ImageDescriptor(3, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mEmissiveDesc = new ImageDescriptor(4, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mSunDesc = new ImageDescriptor(5, "sampler2D", "sunIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mDenoisedDesc = new ImageDescriptor(6, "sampler2D", "denoisedIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mOutDepthR32fDesc = new ImageDescriptor(7, "image2D", "outDepthR32f", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.mCloudDesc = new ImageDescriptor(8, "sampler2D", "cloudHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mFroxelAccumDesc = new ImageDescriptor(9, "sampler3D", "froxelAccum", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mBlockFogDesc = new ImageDescriptor(11, "sampler2D", "blockFogHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mVoxelOccDesc = new ImageDescriptor(12, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mSpecularDesc = new ImageDescriptor(13, "sampler2D", "specularHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mRippleGridDesc = new StorageBufferDescriptor(14, "RainRippleGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.mSkyViewDesc = new ImageDescriptor(15, "sampler2D", "skyViewLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mTransDesc = new ImageDescriptor(16, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mAerialDesc = new ImageDescriptor(17, "sampler3D", "aerialPerspectiveLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mLunarDesc = new ImageDescriptor(18, "sampler2D", "lunarMap2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mAtmoParamsDesc = new StorageBufferDescriptor(19, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.mSkyCloudEnvDesc = new ImageDescriptor(20, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mOutMotionDesc = new ImageDescriptor(21, "image2D", "outMotion", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.mCloudMetaDesc = new ImageDescriptor(22, "sampler2D", "cloudMeta", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mWeatherDynDesc = new ImageDescriptor(23, "sampler2D", "weatherDyn", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mOutHdrDesc = new ImageDescriptor(10, "image2D", "outHdrColor", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.compositePipeline = ComputePipeline.builder("volumetric_composite")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/volumetric_composite.comp")
                .addStorageBuffer(this.mParamsDesc)
                .addImageDescriptor(this.mDepthDesc)
                .addImageDescriptor(this.mAlbedoDesc)
                .addImageDescriptor(this.mNormalDesc)
                .addImageDescriptor(this.mEmissiveDesc)
                .addImageDescriptor(this.mSunDesc)
                .addImageDescriptor(this.mDenoisedDesc)
                .addImageDescriptor(this.mOutDepthR32fDesc)
                .addImageDescriptor(this.mCloudDesc)
                .addImageDescriptor(this.mFroxelAccumDesc)
                .addImageDescriptor(this.mBlockFogDesc)
                .addImageDescriptor(this.mVoxelOccDesc)
                .addImageDescriptor(this.mSpecularDesc)
                .addStorageBuffer(this.mRippleGridDesc)
                .addImageDescriptor(this.mSkyViewDesc)
                .addImageDescriptor(this.mTransDesc)
                .addImageDescriptor(this.mAerialDesc)
                .addImageDescriptor(this.mLunarDesc)
                .addStorageBuffer(this.mAtmoParamsDesc)
                .addImageDescriptor(this.mSkyCloudEnvDesc)
                .addImageDescriptor(this.mOutMotionDesc)
                .addImageDescriptor(this.mCloudMetaDesc)
                .addImageDescriptor(this.mWeatherDynDesc)
                .addImageDescriptor(this.mOutHdrDesc)
                .build();
    }

    private void buildFroxelInjectPipeline() {
        this.froxelInjectPipeline = HybridResourceUtil.cleanUpPipeline(this.froxelInjectPipeline);
        boolean useRt = HybridConfig.isRtActive();
        this.froxelPipelineRtEnabled = useRt;

        this.fParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fShadowDesc = new ImageDescriptor(1, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fInFroxelDesc = new ImageDescriptor(2, "sampler3D", "inFroxelPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fOutFroxelDesc = new ImageDescriptor(3, "image3D", "outFroxelRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.fVoxelOccDesc = new ImageDescriptor(4, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fShadowFarDesc = new ImageDescriptor(5, "sampler2D", "shadowMapFar", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fBeerShadowDesc = new ImageDescriptor(7, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fSkyCloudEnvDesc = new ImageDescriptor(8, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fAtmoParamsDesc = new StorageBufferDescriptor(9, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);

        ComputePipeline.Builder builder = ComputePipeline.builder("froxel_inject")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/froxel_inject.comp")
                .addStorageBuffer(this.fParamsDesc)
                .addImageDescriptor(this.fShadowDesc)
                .addImageDescriptor(this.fInFroxelDesc)
                .addImageDescriptor(this.fOutFroxelDesc)
                .addImageDescriptor(this.fVoxelOccDesc)
                .addImageDescriptor(this.fShadowFarDesc)
                .addImageDescriptor(this.fBeerShadowDesc)
                .addImageDescriptor(this.fSkyCloudEnvDesc)
                .addStorageBuffer(this.fAtmoParamsDesc);
        if (useRt) {
            this.fTlasDesc = new AccelerationStructureDescriptor(6, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addAccelerationStructure(this.fTlasDesc);
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "1"));
        } else {
            this.fTlasDesc = null;
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "0"));
        }
        this.froxelInjectPipeline = builder.build();
    }

    public void resize(int newRenderWidth, int newRenderHeight) {
        int w = Math.max(1, newRenderWidth);
        int h = Math.max(1, newRenderHeight);
        if (w == this.renderWidth && h == this.renderHeight) {
            return;
        }
        freeScreenTargets();
        updateDimensions(w, h);
        createScreenTargets();
        if (this.blockFog != null) {
            this.blockFog.resize(this.renderWidth, this.renderHeight);
        }
    }

    /**
     * Recreates ONLY the cloud screen targets when {@link HybridConfig#CLOUD_QUALITY} changes,
     * leaving froxel buffers, {@code beerShadowMap}, {@code hdrColor}, and {@code blockFog} intact.
     */
    public void resizeClouds() {
        freeCloudTargets();
        updateCloudDimensions();
        createCloudTargets();
        this.bsmForceFull = true;
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.blockFog != null) {
            this.blockFog.recreateForFrames(newFramesNum);
        }
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            allocateParamsBuffers(newFramesNum);
        }
    }

    public void resetHistory() {
        this.hasHistory = false;
        this.prevUnderwater = false;
        this.prevDimensionMode = EnvironmentState.DIM_OVERWORLD;
        this.prevFogMode = EnvironmentState.FOG_NONE;
        this.prevCloudsEnabled = true;
        this.ping = 0;
        this.lastCurrPing = 0;
        this.frameCounter = 0;
        this.bsmForceFull = true;
        this.hasBsmAnchor = false;
        this.bsmTileIdx = 0;
        if (this.blockFog != null) {
            this.blockFog.resetHistory();
        }
    }

    /**
     * Computes the snapped camera-relative Beer Shadow Map orthographic VP matrix prior to
     * {@link AtmosphereManager#prepareParams}.
     */
    public void updateCloudShadowParams(double camX, double camY, double camZ, ShadowMap shadowMap) {
        Minecraft mc = Minecraft.getInstance();
        int dimMode = (this.frameContext != null)
                ? this.frameContext.dimMode
                : EnvironmentState.getDimensionMode(mc != null ? mc.level : null);
        boolean hasSkyLight = (dimMode == EnvironmentState.DIM_OVERWORLD);
        boolean cloudsEnabled = hasSkyLight && (mc == null || mc.options == null || mc.options.getCloudsType() != CloudStatus.OFF);

        this.bsmHalfExtentM = BSM_HALF_EXTENT_M;
        if (!HybridConfig.CLOUD_SHADOWS_ENABLED || !hasSkyLight || !cloudsEnabled || shadowMap == null) {
            this.bsmActive = false;
            this.cloudShadowVP.identity();
            return;
        }

        Vector3f srcDir = shadowMap.getSunDirection();
        if (srcDir != null) {
            this.bsmLightDir.set(srcDir);
        } else {
            this.bsmLightDir.set(0.0f, 1.0f, 0.0f);
        }
        float lenSq = this.bsmLightDir.lengthSquared();
        if (!Float.isFinite(lenSq) || lenSq < 1.0e-6f) {
            this.bsmLightDir.set(0.0f, 1.0f, 0.0f);
        } else {
            this.bsmLightDir.mul((float) (1.0 / Math.sqrt(lenSq)));
        }
        if (this.bsmLightDir.y < BSM_MIN_LIGHT_Y) {
            this.bsmLightDir.y = BSM_MIN_LIGHT_Y;
            this.bsmLightDir.normalize();
        }

        double snapX = Math.floor(camX / BSM_ANCHOR_SNAP_M) * BSM_ANCHOR_SNAP_M;
        double snapZ = Math.floor(camZ / BSM_ANCHOR_SNAP_M) * BSM_ANCHOR_SNAP_M;
        boolean anchorMoved = !this.hasBsmAnchor
                || Math.abs(snapX - this.bsmOriginX) > 128.0
                || Math.abs(snapZ - this.bsmOriginZ) > 128.0;
        boolean sunChanged = !this.hasBsmAnchor
                || this.bsmLightDir.dot(this.lastBsmSunDir) < BSM_SUN_DOT_REBUILD;

        if (anchorMoved || sunChanged) {
            this.bsmOriginX = snapX;
            this.bsmOriginZ = snapZ;
            this.lastBsmSunDir.set(this.bsmLightDir);
            this.bsmForceFull = true;
            this.hasBsmAnchor = true;
        }

        float anchorRelX = (float) (this.bsmOriginX - camX);
        float anchorRelY = (float) (BSM_REF_Y - camY);
        float anchorRelZ = (float) (this.bsmOriginZ - camZ);

        // Matches ShadowMap convention: constant up=(0,0,1), zZeroToOne=true for Vulkan [0,1] depth.
        this.bsmView.identity()
                .lookAlong(-this.bsmLightDir.x, -this.bsmLightDir.y, -this.bsmLightDir.z, 0.0f, 0.0f, 1.0f)
                .translate(-anchorRelX, -anchorRelY, -anchorRelZ);
        this.bsmProj.identity()
                .orthoSymmetric(2.0f * BSM_HALF_EXTENT_M, 2.0f * BSM_HALF_EXTENT_M, -BSM_Z_RANGE, BSM_Z_RANGE, true);
        this.bsmProj.mul(this.bsmView, this.cloudShadowVP);
        this.bsmActive = true;
    }

    /**
     * Writes {@code VolumetricParams} for this frame, handles history invalidations, ensures
     * {@code beerShadowMap} is initialized to valid transmittance, and runs
     * {@link BlockFogManager#prepareClearIfNeeded}.
     */
    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float timeSec,
            boolean cameraCut,
            float eyeSkyLight
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }

        Minecraft mc = Minecraft.getInstance();
        int dimMode;
        int fogMode;
        float nightVisionScale;
        float renderDistanceBlocks;
        float envR;
        float envG;
        float envB;
        if (this.frameContext != null) {
            dimMode = this.frameContext.dimMode;
            fogMode = this.frameContext.fogMode;
            nightVisionScale = this.frameContext.nightVisionScale;
            envR = this.frameContext.envFogRgb[0];
            envG = this.frameContext.envFogRgb[1];
            envB = this.frameContext.envFogRgb[2];
            renderDistanceBlocks = this.frameContext.renderDistanceBlocks;
        } else {
            ClientLevel level = mc != null ? mc.level : null;
            dimMode = EnvironmentState.getDimensionMode(level);
            fogMode = EnvironmentState.getFogMode(mc);
            nightVisionScale = EnvironmentState.getNightVisionScale(mc);
            EnvironmentState.readEnvFogColor(dimMode, this.envFogRgbScratch);
            envR = this.envFogRgbScratch[0];
            envG = this.envFogRgbScratch[1];
            envB = this.envFogRgbScratch[2];
            renderDistanceBlocks = (mc != null && mc.options != null)
                    ? (mc.options.getEffectiveRenderDistance() * 16.0f)
                    : 256.0f;
        }
        boolean hasSkyLight = (dimMode == EnvironmentState.DIM_OVERWORLD);
        boolean isUnderwater = (this.frameContext != null)
                ? this.frameContext.isUnderwater
                : EnvironmentState.isCameraInWater(mc);
        boolean cloudsEnabled = hasSkyLight && (mc == null || mc.options == null || mc.options.getCloudsType() != CloudStatus.OFF);

        if (cameraCut || isUnderwater != this.prevUnderwater
                || dimMode != this.prevDimensionMode
                || fogMode != this.prevFogMode
                || cloudsEnabled != this.prevCloudsEnabled) {
            this.hasHistory = false;
            this.bsmForceFull = true;
        }

        this.pendingUnderwater = isUnderwater;
        this.pendingDimensionMode = dimMode;
        this.pendingFogMode = fogMode;
        this.pendingCloudsEnabled = cloudsEnabled;

        updateCameraCells(camX, camY, camZ);

        writeParams(paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager,
                invCurrMVP, prevUnjitteredVP, cameraDelta,
                camX, camY, camZ, timeSec, isUnderwater, dimMode, fogMode, cloudsEnabled,
                nightVisionScale, eyeSkyLight, renderDistanceBlocks, envR, envG, envB);

        if (cmd != null && (!this.bsmInitialized || !this.dummyWhite2DCleared)) {
            try (MemoryStack stack = stackPush()) {
                if (!this.bsmInitialized && this.beerShadowMap != null) {
                    clearImageToWhiteTransmittance(stack, cmd, this.beerShadowMap);
                    this.bsmInitialized = true;
                }
                if (!this.dummyWhite2DCleared && this.dummyWhite2D != null) {
                    clearImageToWhiteTransmittance(stack, cmd, this.dummyWhite2D);
                    this.dummyWhite2DCleared = true;
                }
            }
        }

        if (this.blockFog != null) {
            this.blockFog.prepareClearIfNeeded(cmd, this.camCellX, this.camCellY, this.camCellZ);
        }
        return true;
    }

    /**
     * Pre-Window A sub-batch 1b: updates the amortized {@code 512x512} cloud Beer Shadow Map.
     * Leaves {@code beerShadowMap} in {@code SHADER_READ_ONLY_OPTIMAL} for {@code atmo_env_oct.comp}
     * and all Window A/B consumers.
     */
    public void dispatchCloudShadowBsm(
            MemoryStack stack,
            VkCommandBuffer cmd,
            int frameIndex,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr
    ) {
        if (!this.bsmActive || this.beerShadowMap == null || this.bsmPipeline == null
                || weatherMgr == null || !weatherMgr.isReady()
                || atmoMgr == null || !atmoMgr.isReady()) {
            return;
        }
        StorageBuffer volBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        StorageBuffer atmoBuf = atmoMgr.getParamsBuffer(frameIndex);
        StorageBuffer weatherBuf = weatherMgr.getParamsBuffer(frameIndex);
        if (volBuf == null || atmoBuf == null || weatherBuf == null) {
            return;
        }

        this.singleImageBatch[0] = this.beerShadowMap;
        VulkanImage.batchTransitionToCompute(stack, cmd, null, this.singleImageBatch);

        this.bVolParamsDesc.setBuffer(volBuf);
        this.bAtmoParamsDesc.setBuffer(atmoBuf);
        this.bWeatherParamsDesc.setBuffer(weatherBuf);
        this.bMacroVolDesc.setImage(weatherMgr.getCurrMacroVol());
        this.bWeatherMapDesc.setImage(weatherMgr.getCurrWeatherMap());
        this.bWeatherDynDesc.setImage(weatherMgr.getCurrWeatherDyn());
        this.bShapeNoiseDesc.setImage(weatherMgr.getCloudShapeNoise3D());
        this.bDetailNoiseDesc.setImage(weatherMgr.getCloudDetailNoise3D());
        this.bCurlNoiseDesc.setImage(weatherMgr.getCurlNoise2D());
        this.bOutBsmDesc.setImage(this.beerShadowMap);

        int fullFlag = this.bsmForceFull ? 1 : 0;
        int tileDim = this.bsmForceFull ? BSM_DIM : (BSM_DIM / 2);
        int gx = HybridResourceUtil.divUp(tileDim, 8);
        int gy = HybridResourceUtil.divUp(tileDim, 8);

        this.bsmPipeline.bind(cmd, frameIndex);
        this.bsmPipeline.pushConstantsInt4(cmd, this.bsmTileIdx, fullFlag, BSM_DIM, 0);
        this.bsmPipeline.dispatch(cmd, gx, gy, 1);

        VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.singleImageBatch);

        this.bsmForceFull = false;
        this.bsmTileIdx = (this.bsmTileIdx + 1) & 3;
    }

    /**
     * Window A: dispatches volumetric cloud raymarching into {@code cloudRawCurr} &amp;
     * {@code cloudAuxCurr}. Caller owns layout transitions via Window A/B batches.
     */
    public void dispatchCloudRaymarchWindowA(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr
    ) {
        if (this.cloudRaymarchPipeline == null || gbuffer == null
                || weatherMgr == null || !weatherMgr.isReady()
                || atmoMgr == null || !atmoMgr.isReady()) {
            return;
        }
        StorageBuffer volBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        StorageBuffer atmoBuf = atmoMgr.getParamsBuffer(frameIndex);
        StorageBuffer weatherBuf = weatherMgr.getParamsBuffer(frameIndex);
        if (volBuf == null || atmoBuf == null || weatherBuf == null) {
            return;
        }

        VulkanImage bsmImg = (this.beerShadowMap != null) ? this.beerShadowMap : atmoMgr.getDummyWhiteBsm();

        this.crVolParamsDesc.setBuffer(volBuf);
        this.crAtmoParamsDesc.setBuffer(atmoBuf);
        this.crWeatherParamsDesc.setBuffer(weatherBuf);
        this.crDepthDesc.setImage(gbuffer.getDepth());
        this.crMacroVolDesc.setImage(weatherMgr.getCurrMacroVol());
        this.crMacroSupermaskDesc.setImage(weatherMgr.getMacroSupermask());
        this.crWeatherMapDesc.setImage(weatherMgr.getCurrWeatherMap());
        this.crWeatherDynDesc.setImage(weatherMgr.getCurrWeatherDyn());
        this.crShapeNoiseDesc.setImage(weatherMgr.getCloudShapeNoise3D());
        this.crDetailNoiseDesc.setImage(weatherMgr.getCloudDetailNoise3D());
        this.crCurlNoiseDesc.setImage(weatherMgr.getCurlNoise2D());
        this.crCirrusNoiseDesc.setImage(weatherMgr.getCirrusNoise2D());
        this.crSkyViewDesc.setImage(atmoMgr.getSkyViewLUT());
        this.crTransDesc.setImage(atmoMgr.getTransmittanceLUT());
        this.crBsmDesc.setImage(bsmImg);
        this.crOutRawDesc.setImage(this.cloudRawCurr);
        this.crOutAuxDesc.setImage(this.cloudAuxCurr);

        int gx = HybridResourceUtil.divUp(this.cloudRawW, 8);
        int gy = HybridResourceUtil.divUp(this.cloudRawH, 8);
        this.cloudRaymarchPipeline.bind(cmd, frameIndex);
        this.cloudRaymarchPipeline.pushConstantsInt4(
                cmd,
                this.cloudTargetW,
                this.cloudTargetH,
                this.allocatedCloudQuality.useCheckerboard ? 1 : 0,
                this.allocatedCloudQuality.maxSteps
        );
        this.cloudRaymarchPipeline.dispatch(cmd, gx, gy, 1);
    }

    /**
     * Window B: temporal resolve of {@code cloudRawCurr} + {@code cloudAuxCurr} with history into
     * {@code cloudHistory[ping]} &amp; {@code cloudMeta[ping]}. Caller owns layout transitions.
     */
    public void dispatchCloudResolveWindowB(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr
    ) {
        if (this.cloudResolvePipeline == null || gbuffer == null
                || weatherMgr == null || !weatherMgr.isReady()
                || atmoMgr == null || !atmoMgr.isReady()) {
            return;
        }
        StorageBuffer volBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        StorageBuffer atmoBuf = atmoMgr.getParamsBuffer(frameIndex);
        StorageBuffer weatherBuf = weatherMgr.getParamsBuffer(frameIndex);
        if (volBuf == null || atmoBuf == null || weatherBuf == null) {
            return;
        }

        int prevPing = 1 - this.ping;
        this.ctVolParamsDesc.setBuffer(volBuf);
        this.ctAtmoParamsDesc.setBuffer(atmoBuf);
        this.ctWeatherParamsDesc.setBuffer(weatherBuf);
        this.ctDepthDesc.setImage(gbuffer.getDepth());
        this.ctInRawDesc.setImage(this.cloudRawCurr);
        this.ctInAuxDesc.setImage(this.cloudAuxCurr);
        this.ctInResolvedPrevDesc.setImage(this.cloudHistory[prevPing]);
        this.ctInMetaPrevDesc.setImage(this.cloudMeta[prevPing]);
        this.ctWeatherDynDesc.setImage(weatherMgr.getCurrWeatherDyn());
        this.ctOutResolvedDesc.setImage(this.cloudHistory[this.ping]);
        this.ctOutMetaDesc.setImage(this.cloudMeta[this.ping]);

        int gx = HybridResourceUtil.divUp(this.cloudTargetW, 8);
        int gy = HybridResourceUtil.divUp(this.cloudTargetH, 8);
        this.cloudResolvePipeline.bind(cmd, frameIndex);
        this.cloudResolvePipeline.pushConstantsInt4(
                cmd,
                this.cloudTargetW,
                this.cloudTargetH,
                this.allocatedCloudQuality.useCheckerboard ? 1 : 0,
                this.hasHistory ? 1 : 0
        );
        this.cloudResolvePipeline.dispatch(cmd, gx, gy, 1);
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager
    ) {
        dispatchFroxelInject(cmd, frameIndex, shadowMap, voxelWorld, rtManager, null);
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager,
            AtmosphereManager atmoMgr
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null) {
            return;
        }
        int prevPing = 1 - this.ping;
        VulkanImage bsmImg = (this.beerShadowMap != null)
                ? this.beerShadowMap
                : (atmoMgr != null ? atmoMgr.getDummyWhiteBsm() : getOrCreateDummyWhite2D(cmd));
        VulkanImage skyEnvImg = (atmoMgr != null && atmoMgr.getSkyCloudEnvLUT() != null)
                ? atmoMgr.getSkyCloudEnvLUT()
                : getOrCreateDummyWhite2D(cmd);
        StorageBuffer atmoBuf = (atmoMgr != null && atmoMgr.getParamsBuffer(frameIndex) != null)
                ? atmoMgr.getParamsBuffer(frameIndex)
                : paramsBuf;

        this.fParamsDesc.setBuffer(paramsBuf);
        this.fShadowDesc.setImage(shadowMap.getDepthImage());
        this.fInFroxelDesc.setImage(this.froxelRaw[prevPing]);
        this.fOutFroxelDesc.setImage(this.froxelRaw[this.ping]);
        this.fVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.fShadowFarDesc.setImage(shadowMap.getFarDepthImage() != null ? shadowMap.getFarDepthImage() : shadowMap.getDepthImage());
        this.fBeerShadowDesc.setImage(bsmImg);
        this.fSkyCloudEnvDesc.setImage(skyEnvImg);
        this.fAtmoParamsDesc.setBuffer(atmoBuf);
        if (this.fTlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.fTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }

        this.froxelInjectPipeline.dispatch(cmd, frameIndex, FROXEL_X / 8, FROXEL_Y / 8, FROXEL_Z / 4);
    }

    public void dispatchBlockFogVolumeUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (this.blockFog != null && this.blockFog.isVolumeActive() && paramsBuf != null) {
            this.blockFog.dispatchVolumeUpdate(cmd, frameIndex, paramsBuf, voxelWorld, lightGrid, rtManager);
        }
    }

    public void rebuildPipelinesForRt() {
        if (this.froxelPipelineRtEnabled != HybridConfig.isRtActive()) {
            buildFroxelInjectPipeline();
        }
        if (this.blockFog != null) {
            this.blockFog.rebuildPipelinesForRt();
        }
    }

    public void dispatchFroxelRaymarch(VkCommandBuffer cmd, int frameIndex) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null) {
            return;
        }
        this.rParamsDesc.setBuffer(paramsBuf);
        this.rInFroxelRawDesc.setImage(this.froxelRaw[this.ping]);
        this.rOutFroxelAccumDesc.setImage(this.froxelAccum);

        this.froxelRaymarchPipeline.dispatch(cmd, frameIndex, FROXEL_X / 8, FROXEL_Y / 8, 1);
    }

    public void dispatchBlockFogHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld
    ) {
        dispatchBlockFogHalfMarch(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, null);
    }

    public void dispatchBlockFogHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmoMgr
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (this.blockFog != null && this.blockFog.isMarchReady() && paramsBuf != null) {
            this.blockFog.dispatchHalfMarch(
                    cmd, frameIndex, paramsBuf, gbuffer, shadowMap, this.froxelAccum, voxelWorld, atmoMgr, this.beerShadowMap);
        }
    }

    /**
     * Backward-compatible composite overload passing {@code null} {@link WeatherSimulationManager}.
     */
    public void dispatchComposite(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            VoxelWorldManager voxelWorld,
            VulkanImage depthR32f,
            VulkanImage specularHalf,
            StorageBuffer rippleGridBuf,
            AtmosphereManager atmosphereManager
    ) {
        dispatchComposite(
                cmd, frameIndex, gbuffer, directLight, svgf, voxelWorld,
                depthR32f, specularHalf, rippleGridBuf, atmosphereManager, null
        );
    }

    /**
     * Full-render-res HDR composition into {@code hdrColor} (+ fused {@code depthR32f} and
     * sky/cloud {@code gMotion} when supported).
     * Assumes {@code outCloud}, {@code outCloudMeta}, {@code froxelAccum}, and
     * {@code blockFog.halfFog} are already in {@code SHADER_READ_ONLY_OPTIMAL}.
     */
    public void dispatchComposite(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            VoxelWorldManager voxelWorld,
            VulkanImage depthR32f,
            VulkanImage specularHalf,
            StorageBuffer rippleGridBuf,
            AtmosphereManager atmosphereManager,
            WeatherSimulationManager weatherMgr
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || gbuffer == null || directLight == null || svgf == null || voxelWorld == null
                || atmosphereManager == null || !atmosphereManager.isReady()) {
            return;
        }
        StorageBuffer atmoParamsBuf = atmosphereManager.getParamsBuffer(frameIndex);
        if (atmoParamsBuf == null) {
            return;
        }

        VulkanImage outCloud = this.cloudHistory[this.ping];
        VulkanImage outCloudMeta = this.cloudMeta[this.ping];
        VulkanImage depthOut = (depthR32f != null) ? depthR32f : getOrCreateDummyDepthR32f();
        VulkanImage specTex = (specularHalf != null) ? specularHalf : getOrCreateDummySpecular(cmd);
        // Never bind hdrColor as both sampled blockFogHalf and storage outHdrColor.
        VulkanImage blockFogHalf = (this.blockFog != null && this.blockFog.getHalfFog() != null)
                ? this.blockFog.getHalfFog()
                : this.cloudHistory[0];
        boolean motionStorage = gbuffer.isMotionStorageSupported() && gbuffer.getMotion() != null;
        VulkanImage motionOut = motionStorage ? gbuffer.getMotion() : getOrCreateDummyMotionOut();
        VulkanImage weatherDynTex = (weatherMgr != null && weatherMgr.getCurrWeatherDyn() != null)
                ? weatherMgr.getCurrWeatherDyn()
                : getOrCreateDummyWhite2D(cmd);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.CLOUDS_FOG);
        Renderer.pushDebugSection("Hybrid_Volumetrics");

        try (MemoryStack stack = stackPush()) {
            this.compositeWriteBatch[0] = this.hdrColor;
            this.compositeWriteBatch[1] = depthOut;
            this.compositeWriteBatch[2] = motionStorage ? motionOut : null;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.compositeWriteBatch);

            this.mParamsDesc.setBuffer(paramsBuf);
            this.mDepthDesc.setImage(gbuffer.getDepth());
            this.mAlbedoDesc.setImage(gbuffer.getAlbedo());
            this.mNormalDesc.setImage(gbuffer.getNormalMat());
            this.mEmissiveDesc.setImage(gbuffer.getEmissive());
            this.mSunDesc.setImage(directLight.getSunIrradiance());
            this.mDenoisedDesc.setImage(svgf.getDenoisedIrradiance());
            this.mOutDepthR32fDesc.setImage(depthOut);
            this.mCloudDesc.setImage(outCloud);
            this.mFroxelAccumDesc.setImage(this.froxelAccum);
            this.mBlockFogDesc.setImage(blockFogHalf);
            this.mVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
            this.mSpecularDesc.setImage(specTex);
            this.mRippleGridDesc.setBuffer(rippleGridBuf != null ? rippleGridBuf : paramsBuf);
            this.mSkyViewDesc.setImage(atmosphereManager.getSkyViewLUT());
            this.mTransDesc.setImage(atmosphereManager.getTransmittanceLUT());
            this.mAerialDesc.setImage(atmosphereManager.getAerialPerspectiveLUT());
            this.mLunarDesc.setImage(atmosphereManager.getLunarMap2D());
            this.mAtmoParamsDesc.setBuffer(atmoParamsBuf);
            this.mSkyCloudEnvDesc.setImage(atmosphereManager.getSkyCloudEnvLUT());
            this.mOutMotionDesc.setImage(motionOut);
            this.mCloudMetaDesc.setImage(outCloudMeta);
            this.mWeatherDynDesc.setImage(weatherDynTex);
            this.mOutHdrDesc.setImage(this.hdrColor);

            int fullGx = HybridResourceUtil.divUp(this.renderWidth, 8);
            int fullGy = HybridResourceUtil.divUp(this.renderHeight, 8);
            this.compositePipeline.dispatch(cmd, frameIndex, fullGx, fullGy, 1);

            this.finalReadBatch[0] = this.hdrColor;
            this.finalReadBatch[1] = depthOut;
            this.finalReadBatch[2] = motionStorage ? motionOut : null;
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.finalReadBatch);
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.CLOUDS_FOG);

        int prevPing = 1 - this.ping;
        this.lastCurrPing = this.ping;
        this.ping = prevPing;
        this.hasHistory = true;
        this.prevUnderwater = this.pendingUnderwater;
        this.prevDimensionMode = this.pendingDimensionMode;
        this.prevFogMode = this.pendingFogMode;
        this.prevCloudsEnabled = this.pendingCloudsEnabled;
        this.frameCounter++;
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float timeSec,
            boolean isUnderwater,
            int dimMode,
            int fogMode,
            boolean cloudsEnabled,
            float nightVisionScale,
            float eyeSkyLight,
            float renderDistanceBlocks,
            float envR, float envG, float envB
    ) {
        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        Vector3f farOff = shadowMap.getFarCamOffset();
        int envFlags = (dimMode & 0xF) | ((fogMode & 0xF) << 4) | (cloudsEnabled ? 0x100 : 0);

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP, offset 64: prevUnjitteredVP, offset 128: shadowVP
                .putMat4(invCurrMVP)
                .putMat4(prevUnjitteredVP)
                .putMat4(shadowMap.getShadowVPMatrix())
                // offset 192: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 208: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 224: camWorldPosAndTime (mod-1024 XZ avoids float precision drift in procedural cloud noise)
                .putVec4(
                        (float) (camX - Math.floor(camX / 1024.0) * 1024.0),
                        (float) camY,
                        (float) (camZ - Math.floor(camZ / 1024.0) * 1024.0),
                        timeSec)
                // offset 240: lightGridCamOffset + activeLightCount
                .putVec4(
                        (float) (camX - lightGrid.getGridOriginBlockX()),
                        (float) (camY - lightGrid.getGridOriginBlockY()),
                        (float) (camZ - lightGrid.getGridOriginBlockZ()),
                        (float) lightGrid.getActiveLightCount())
                // offset 256: cameraDeltaAndNear
                .putVec4(cameraDelta.x, cameraDelta.y, cameraDelta.z, FROXEL_NEAR)
                // offset 272: fogParams (w = isUnderwater)
                .putVec4(FROXEL_FAR, CLOUD_BOTTOM_Y, CLOUD_TOP_Y, isUnderwater ? 1.0f : 0.0f)
                // offset 288: lightGridOriginCell + hasHistory
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        this.hasHistory ? 1 : 0)
                // offset 304: renderAndGiSize
                .putIVec4(this.renderWidth, this.renderHeight, this.giWidth, this.giHeight)
                // offset 320: froxelSize + frameCounter
                .putIVec4(FROXEL_X, FROXEL_Y, FROXEL_Z, this.frameCounter)
                // offset 336: voxelCamOffset (w = waterSurfaceY)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        this.frameContext != null ? this.frameContext.waterSurfaceY : (float) camY)
                // offset 352: voxelOriginMod (w = packed dimMode | (fogMode << 4) | (cloudsEnabled ? 0x100 : 0))
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        envFlags)
                // offset 368: blockFogCamCell (absolute 0.5-block cell of the camera, w = rippleGridActive)
                .putIVec4(this.camCellX, this.camCellY, this.camCellZ, this.rippleGridActive ? 1 : 0)
                // offset 384: blockFogAnchor (continuous volume texel space origin, cell units, w = rainLevel)
                .putVec4(
                        (float) (this.camCellX & (BlockFogManager.EXTENT_X - 1)) + this.camFracCellX,
                        (float) (this.camCellY & (BlockFogManager.EXTENT_Y - 1)) + this.camFracCellY,
                        (float) (this.camCellZ & (BlockFogManager.EXTENT_Z - 1)) + this.camFracCellZ,
                        this.rainLevel)
                // offset 400: blockFogFrac (camera position inside its 0.5-block cell; w = rainWetness)
                .putVec4(this.camFracCellX, this.camFracCellY, this.camFracCellZ,
                        this.frameContext != null ? this.frameContext.rainWetness : 0.0f)
                // offset 416: blockFogParams (x = calibration, y = enabled, z = renderDistanceBlocks, w = eyeSkyLight)
                .putVec4(
                        HybridConfig.BLOCK_FOG_CALIBRATION,
                        HybridConfig.BLOCK_FOG_ENABLED ? 1.0f : 0.0f,
                        renderDistanceBlocks,
                        eyeSkyLight)
                // offset 432: envFogColorAndStrength (rgb = VRenderSystem.shaderFogColor, w = nightVisionScale)
                .putVec4(envR, envG, envB, nightVisionScale)
                // offset 448: shadowVP_far
                .putMat4(shadowMap.getFarShadowVPMatrix())
                // offset 512: farShadowCamOffset (xyz = currCam - farCam, w = hasFarCascade)
                .putVec4(farOff.x, farOff.y, farOff.z, shadowMap.isFarCascadeActive() ? 1.0f : 0.0f)
                // offset 528: tlasCamOffset (xyz = currCam - tlasAnchor, w = float(rtFlags))
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        rtManager != null ? (float) rtManager.getRtFlags() : 0.0f)
                .finish(PARAMS_BYTES);
    }

    private void updateCameraCells(double camX, double camY, double camZ) {
        double cellX = Math.floor(camX * (double) (1.0f / BlockFogManager.CELL_SIZE));
        double cellY = Math.floor(camY * (double) (1.0f / BlockFogManager.CELL_SIZE));
        double cellZ = Math.floor(camZ * (double) (1.0f / BlockFogManager.CELL_SIZE));
        this.camCellX = (int) cellX;
        this.camCellY = (int) cellY;
        this.camCellZ = (int) cellZ;
        this.camFracCellX = (float) (camX * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellX);
        this.camFracCellY = (float) (camY * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellY);
        this.camFracCellZ = (float) (camZ * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellZ);
    }

    private void clearImageToWhiteTransmittance(MemoryStack stack, VkCommandBuffer cmd, VulkanImage img) {
        img.transitionImageLayout(stack, cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue clear = VkClearColorValue.calloc(stack);
        clear.float32(0, 0.0f);
        clear.float32(1, 0.0f);
        clear.float32(2, 0.0f);
        clear.float32(3, 1.0f);
        VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
        range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0)
                .levelCount(1)
                .baseArrayLayer(0)
                .layerCount(1);
        vkCmdClearColorImage(cmd, img.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clear, range);
        this.singleImageBatch[0] = img;
        VulkanImage.batchTransitionToShaderRead(stack, cmd, this.singleImageBatch);
    }

    private VulkanImage getOrCreateDummyDepthR32f() {
        if (this.dummyDepthR32f == null) {
            this.dummyDepthR32f = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid DummyDepthR32f", 1, 1, VK_FORMAT_R32_SFLOAT, false, true);
        }
        return this.dummyDepthR32f;
    }

    private VulkanImage getOrCreateDummyMotionOut() {
        if (this.dummyMotionOut == null) {
            this.dummyMotionOut = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid DummyMotionOut", 1, 1, VK_FORMAT_R16G16_SFLOAT, false, true);
        }
        return this.dummyMotionOut;
    }

    private VulkanImage getOrCreateDummyWhite2D(VkCommandBuffer cmd) {
        if (this.dummyWhite2D == null) {
            this.dummyWhite2D = VulkanImage.builder(1, 1)
                    .setName("Hybrid VolumetricDummyWhite2D")
                    .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .setLinearFiltering(true)
                    .setClamp(true)
                    .createVulkanImage();
            this.dummyWhite2DCleared = false;
        }
        if (!this.dummyWhite2DCleared && cmd != null) {
            try (MemoryStack stack = stackPush()) {
                clearImageToWhiteTransmittance(stack, cmd, this.dummyWhite2D);
            }
            this.dummyWhite2DCleared = true;
        }
        return this.dummyWhite2D;
    }

    private VulkanImage getOrCreateDummySpecular(VkCommandBuffer cmd) {
        if (this.dummySpecular == null) {
            this.dummySpecular = VulkanImage.builder(1, 1)
                    .setName("Hybrid DummySpecular")
                    .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .setLinearFiltering(false)
                    .setClamp(true)
                    .createVulkanImage();
            this.dummySpecularCleared = false;
        }
        if (!this.dummySpecularCleared && cmd != null) {
            try (MemoryStack stack = stackPush()) {
                this.dummySpecular.transitionImageLayout(stack, cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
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
                vkCmdClearColorImage(cmd, this.dummySpecular.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clear, range);
                this.singleImageBatch[0] = this.dummySpecular;
                VulkanImage.batchTransitionToShaderRead(stack, cmd, this.singleImageBatch);
            }
            this.dummySpecularCleared = true;
        }
        return this.dummySpecular;
    }

    private void freeCloudTargets() {
        this.cloudRawCurr = HybridResourceUtil.freeImage(this.cloudRawCurr);
        this.cloudAuxCurr = HybridResourceUtil.freeImage(this.cloudAuxCurr);
        for (int i = 0; i < 2; i++) {
            this.cloudHistory[i] = HybridResourceUtil.freeImage(this.cloudHistory[i]);
            this.cloudMeta[i] = HybridResourceUtil.freeImage(this.cloudMeta[i]);
        }
    }

    private void freeScreenTargets() {
        freeCloudTargets();
        this.hdrColor = HybridResourceUtil.freeImage(this.hdrColor);
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
    }

    public void cleanUp() {
        this.bsmPipeline = HybridResourceUtil.cleanUpPipeline(this.bsmPipeline);
        this.cloudRaymarchPipeline = HybridResourceUtil.cleanUpPipeline(this.cloudRaymarchPipeline);
        this.cloudResolvePipeline = HybridResourceUtil.cleanUpPipeline(this.cloudResolvePipeline);
        this.froxelInjectPipeline = HybridResourceUtil.cleanUpPipeline(this.froxelInjectPipeline);
        this.froxelRaymarchPipeline = HybridResourceUtil.cleanUpPipeline(this.froxelRaymarchPipeline);
        this.compositePipeline = HybridResourceUtil.cleanUpPipeline(this.compositePipeline);
        if (this.blockFog != null) {
            this.blockFog.cleanUp();
            this.blockFog = null;
        }
        freeParamsBuffers();
        freeScreenTargets();
        this.beerShadowMap = HybridResourceUtil.freeImage(this.beerShadowMap);
        this.bsmInitialized = false;
        for (int i = 0; i < 2; i++) {
            this.froxelRaw[i] = HybridResourceUtil.freeImage(this.froxelRaw[i]);
        }
        this.froxelAccum = HybridResourceUtil.freeImage(this.froxelAccum);
        this.dummyDepthR32f = HybridResourceUtil.freeImage(this.dummyDepthR32f);
        this.dummySpecular = HybridResourceUtil.freeImage(this.dummySpecular);
        this.dummySpecularCleared = false;
        this.dummyMotionOut = HybridResourceUtil.freeImage(this.dummyMotionOut);
        this.dummyWhite2D = HybridResourceUtil.freeImage(this.dummyWhite2D);
        this.dummyWhite2DCleared = false;
    }

    public VulkanImage getHdrColor() {
        return this.hdrColor;
    }

    public VulkanImage getCloudHalf() {
        return this.cloudHistory[this.lastCurrPing];
    }

    public VulkanImage getCloudRawCurr() {
        return this.cloudRawCurr;
    }

    public VulkanImage getCloudAuxCurr() {
        return this.cloudAuxCurr;
    }

    public VulkanImage getInCloudMetaActive() {
        return this.cloudMeta[1 - this.ping];
    }

    public VulkanImage getOutCloudMetaActive() {
        return this.cloudMeta[this.ping];
    }

    public VulkanImage getFroxelAccum() {
        return this.froxelAccum;
    }

    public VulkanImage getInCloudActive() {
        return this.cloudHistory[1 - this.ping];
    }

    public VulkanImage getOutCloudActive() {
        return this.cloudHistory[this.ping];
    }

    public VulkanImage getInFroxelActive() {
        return this.froxelRaw[1 - this.ping];
    }

    public VulkanImage getOutFroxelActive() {
        return this.froxelRaw[this.ping];
    }

    public VulkanImage getBeerShadowMap() {
        return this.beerShadowMap;
    }

    public Matrix4f getCloudShadowVP() {
        return this.cloudShadowVP;
    }

    public float getBsmOriginX() {
        return (float) this.bsmOriginX;
    }

    public float getBsmOriginZ() {
        return (float) this.bsmOriginZ;
    }

    public float getBsmHalfExtentM() {
        return this.bsmHalfExtentM;
    }

    public boolean isBsmActive() {
        return this.bsmActive;
    }

    public BlockFogManager getBlockFog() {
        return this.blockFog;
    }

    /**
     * Stub retained for legacy callers; cloud 3D noise is now owned by {@link WeatherSimulationManager}.
     */
    public VulkanImage getCloudNoise3D() {
        return null;
    }

    public float getBlockFogAnchorX() {
        return (float) (this.camCellX & (BlockFogManager.EXTENT_X - 1)) + this.camFracCellX;
    }

    public float getBlockFogAnchorY() {
        return (float) (this.camCellY & (BlockFogManager.EXTENT_Y - 1)) + this.camFracCellY;
    }

    public float getBlockFogAnchorZ() {
        return (float) (this.camCellZ & (BlockFogManager.EXTENT_Z - 1)) + this.camFracCellZ;
    }

    public VulkanImage getBlockFogVolume() {
        return (this.blockFog != null && this.blockFog.isVolumeActive())
                ? this.blockFog.getVolume()
                : this.froxelAccum;
    }

    public boolean isBlockFogVolumeActive() {
        return this.blockFog != null && this.blockFog.isVolumeActive();
    }

    public boolean isUnderwaterOverworld() {
        return this.pendingUnderwater && this.pendingDimensionMode == EnvironmentState.DIM_OVERWORLD;
    }
}
