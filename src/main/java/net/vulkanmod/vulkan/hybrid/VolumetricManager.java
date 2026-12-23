package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.CloudStatus;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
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
 * Step 6 volumetric atmosphere manager:
 * <ul>
 *     <li>Half-res volumetric NUBIS clouds ({@code cloud_halfres.comp}) with temporal sky reprojection</li>
 *     <li>{@code 128x64x64} froxel volumetric fog ({@code froxel_inject.comp} + {@code froxel_raymarch.comp})
 *         with directional sun god-rays, ambient sky haze and the height density profile</li>
 *     <li>World-anchored near-field block-light volume ({@link BlockFogManager})</li>
 *     <li>Full-render-res HDR composition ({@code volumetric_composite.comp}) -> {@code hdrColor}</li>
 * </ul>
 */
public class VolumetricManager {

    private static final int FROXEL_X = 128;
    private static final int FROXEL_Y = 64;
    private static final int FROXEL_Z = 64;
    private static final float FROXEL_NEAR = 0.5f;
    private static final float FROXEL_FAR = 320.0f;
    private static final float CLOUD_BOTTOM_Y = 150.0f;
    private static final float CLOUD_TOP_Y = 215.0f;
    private static final int CLOUD_NOISE_DIM = 64;

    // VolumetricParams std430 size: 3 mat4 (192) + 6 vec4 (96) + 3 ivec4 (48) + vec4 (16) + ivec4 (16)
    // + block-fog tail: ivec4 (16) + 3 vec4 (48) + envFogColorAndStrength vec4 (16)
    // + far shadow cascade: mat4 shadowVP_far (64) + vec4 farShadowCamOffset (16) + vec4 tlasCamOffset (16) = 544 bytes
    public static final int PARAMS_BYTES = 544;

    private int renderWidth;
    private int renderHeight;
    private int giWidth;
    private int giHeight;

    private final VulkanImage[] cloudHistory = new VulkanImage[2];
    private final VulkanImage[] froxelRaw = new VulkanImage[2];
    private VulkanImage froxelAccum;
    private VulkanImage hdrColor;
    private VulkanImage cloudNoise3D;
    private VulkanImage dummyDepthR32f;
    private VulkanImage dummySpecular;
    private boolean dummySpecularCleared = false;
    private boolean cloudNoiseReady = false;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private FrameLightingContext frameContext;
    private BlockFogManager blockFog;

    // Absolute camera position in 0.5-block cells (block-fog world anchoring, double precision in Java)
    private int camCellX;
    private int camCellY;
    private int camCellZ;
    private float camFracCellX;
    private float camFracCellY;
    private float camFracCellZ;

    private ComputePipeline cloudNoiseInitPipeline;
    private ImageDescriptor cnOutDesc;

    private ComputePipeline cloudPipeline;
    private StorageBufferDescriptor cParamsDesc;
    private ImageDescriptor cDepthDesc;
    private ImageDescriptor cInCloudDesc;
    private ImageDescriptor cOutCloudDesc;
    private ImageDescriptor cNoiseDesc;

    private ComputePipeline froxelInjectPipeline;
    private StorageBufferDescriptor fParamsDesc;
    private ImageDescriptor fShadowDesc;
    private ImageDescriptor fInFroxelDesc;
    private ImageDescriptor fOutFroxelDesc;
    private ImageDescriptor fVoxelOccDesc;
    private ImageDescriptor fShadowFarDesc;
    private AccelerationStructureDescriptor fTlasDesc;
    private boolean froxelPipelineRtEnabled = false;

    private ComputePipeline froxelRaymarchPipeline;
    private StorageBufferDescriptor rParamsDesc;
    private ImageDescriptor rInFroxelRawDesc;
    private ImageDescriptor rOutFroxelAccumDesc;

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
    private ImageDescriptor mOutHdrDesc;

    private final VulkanImage[] compositeWriteBatch = new VulkanImage[2];
    private final VulkanImage[] finalReadBatch = new VulkanImage[2];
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
        this.rainLevel = rainLevel;
    }

    public void setFrameContext(FrameLightingContext ctx) {
        this.frameContext = ctx;
    }

    public void init(int renderWidth, int renderHeight, int framesNum) {
        updateDimensions(renderWidth, renderHeight);
        createFroxelImages();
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
    }

    private void createFroxelImages() {
        for (int i = 0; i < 2; i++) {
            this.froxelRaw[i] = HybridResourceUtil.createComputeTarget3D(
                    "Hybrid FroxelRaw_" + i, FROXEL_X, FROXEL_Y, FROXEL_Z, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        }
        this.froxelAccum = HybridResourceUtil.createComputeTarget3D(
                "Hybrid FroxelAccum", FROXEL_X, FROXEL_Y, FROXEL_Z, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.cloudNoise3D = HybridResourceUtil.createComputeTarget3D(
                "Hybrid CloudNoise3D", CLOUD_NOISE_DIM, CLOUD_NOISE_DIM, CLOUD_NOISE_DIM, VK_FORMAT_R8G8B8A8_UNORM, true, false);
        this.cloudNoiseReady = false;
    }

    private void createScreenTargets() {
        for (int i = 0; i < 2; i++) {
            this.cloudHistory[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid CloudHalf_" + i, this.giWidth, this.giHeight, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        }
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
        this.ping = 0;
        this.lastCurrPing = 0;
        this.hasHistory = false;
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid VolumetricParams", PARAMS_BYTES, framesNum);
    }

    private void createPipelines() {
        this.cnOutDesc = new ImageDescriptor(0, "image3D", "outCloudNoise", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.cloudNoiseInitPipeline = ComputePipeline.builder("cloud_noise_init")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_noise_init.comp")
                .addImageDescriptor(this.cnOutDesc)
                .build();

        this.cParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.cDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.cInCloudDesc = new ImageDescriptor(2, "sampler2D", "inCloudHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.cOutCloudDesc = new ImageDescriptor(3, "image2D", "outCloudCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.cNoiseDesc = new ImageDescriptor(4, "sampler3D", "cloudNoise3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.cloudPipeline = ComputePipeline.builder("cloud_halfres")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_halfres.comp")
                .addStorageBuffer(this.cParamsDesc)
                .addImageDescriptor(this.cDepthDesc)
                .addImageDescriptor(this.cInCloudDesc)
                .addImageDescriptor(this.cOutCloudDesc)
                .addImageDescriptor(this.cNoiseDesc)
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

        ComputePipeline.Builder builder = ComputePipeline.builder("froxel_inject")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/froxel_inject.comp")
                .addStorageBuffer(this.fParamsDesc)
                .addImageDescriptor(this.fShadowDesc)
                .addImageDescriptor(this.fInFroxelDesc)
                .addImageDescriptor(this.fOutFroxelDesc)
                .addImageDescriptor(this.fVoxelOccDesc)
                .addImageDescriptor(this.fShadowFarDesc);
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
        if (this.blockFog != null) {
            this.blockFog.resetHistory();
        }
    }

    /**
     * Writes {@code VolumetricParams} for this frame, handles history invalidations, executes the
     * one-time 3D cloud noise LUT init if needed, and runs {@link BlockFogManager#prepareClearIfNeeded}.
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

        // 0. One-time 64^3 4-octave periodic cloud noise LUT initialization
        if (!this.cloudNoiseReady && this.cloudNoise3D != null && this.cloudNoiseInitPipeline != null) {
            try (MemoryStack stack = stackPush()) {
                this.singleImageBatch[0] = this.cloudNoise3D;
                VulkanImage.batchTransitionToCompute(stack, cmd, null, this.singleImageBatch);
                this.cnOutDesc.setImage(this.cloudNoise3D);
                int ng = CLOUD_NOISE_DIM / 8;
                this.cloudNoiseInitPipeline.dispatch(cmd, frameIndex, ng, ng, ng);
                VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.singleImageBatch);
            }
            this.cloudNoiseReady = true;
        }

        if (this.blockFog != null) {
            this.blockFog.prepareClearIfNeeded(cmd, this.camCellX, this.camCellY, this.camCellZ);
        }
        return true;
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null) {
            return;
        }
        int prevPing = 1 - this.ping;
        this.fParamsDesc.setBuffer(paramsBuf);
        this.fShadowDesc.setImage(shadowMap.getDepthImage());
        this.fInFroxelDesc.setImage(this.froxelRaw[prevPing]);
        this.fOutFroxelDesc.setImage(this.froxelRaw[this.ping]);
        this.fVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.fShadowFarDesc.setImage(shadowMap.getFarDepthImage() != null ? shadowMap.getFarDepthImage() : shadowMap.getDepthImage());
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

    public void dispatchCloudHalfres(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || gbuffer == null) {
            return;
        }
        int prevPing = 1 - this.ping;
        this.cParamsDesc.setBuffer(paramsBuf);
        this.cDepthDesc.setImage(gbuffer.getDepth());
        this.cInCloudDesc.setImage(this.cloudHistory[prevPing]);
        this.cOutCloudDesc.setImage(this.cloudHistory[this.ping]);
        this.cNoiseDesc.setImage(this.cloudNoise3D);

        int giGx = HybridResourceUtil.divUp(this.giWidth, 8);
        int giGy = HybridResourceUtil.divUp(this.giHeight, 8);
        this.cloudPipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);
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
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (this.blockFog != null && this.blockFog.isMarchReady() && paramsBuf != null) {
            this.blockFog.dispatchHalfMarch(cmd, frameIndex, paramsBuf, gbuffer, shadowMap, this.cloudNoise3D, voxelWorld);
        }
    }

    /**
     * Full-render-res HDR composition into {@code hdrColor} (+ fused {@code depth_to_r32f}).
     * Assumes {@code outCloud}, {@code froxelAccum}, and {@code blockFog.halfFog} are already in
     * {@code SHADER_READ_ONLY_OPTIMAL} (e.g. from the Post-Window B barrier).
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
            StorageBuffer rippleGridBuf
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || gbuffer == null || directLight == null || svgf == null || voxelWorld == null) {
            return;
        }

        VulkanImage outCloud = this.cloudHistory[this.ping];
        VulkanImage depthOut = (depthR32f != null) ? depthR32f : getOrCreateDummyDepthR32f();
        VulkanImage specTex = (specularHalf != null) ? specularHalf : getOrCreateDummySpecular(cmd);
        // Never bind hdrColor as both sampled blockFogHalf and storage outHdrColor.
        VulkanImage blockFogHalf = (this.blockFog != null && this.blockFog.getHalfFog() != null)
                ? this.blockFog.getHalfFog()
                : this.cloudHistory[0];

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.CLOUDS_FOG);
        Renderer.pushDebugSection("Hybrid_Volumetrics");

        try (MemoryStack stack = stackPush()) {
            this.compositeWriteBatch[0] = this.hdrColor;
            this.compositeWriteBatch[1] = depthOut;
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
            this.mOutHdrDesc.setImage(this.hdrColor);

            int fullGx = HybridResourceUtil.divUp(this.renderWidth, 8);
            int fullGy = HybridResourceUtil.divUp(this.renderHeight, 8);
            this.compositePipeline.dispatch(cmd, frameIndex, fullGx, fullGy, 1);

            this.finalReadBatch[0] = this.hdrColor;
            this.finalReadBatch[1] = depthOut;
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

    private VulkanImage getOrCreateDummyDepthR32f() {
        if (this.dummyDepthR32f == null) {
            this.dummyDepthR32f = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid DummyDepthR32f", 1, 1, VK_FORMAT_R32_SFLOAT, false, true);
        }
        return this.dummyDepthR32f;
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

    private void freeScreenTargets() {
        for (int i = 0; i < 2; i++) {
            this.cloudHistory[i] = HybridResourceUtil.freeImage(this.cloudHistory[i]);
        }
        this.hdrColor = HybridResourceUtil.freeImage(this.hdrColor);
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
    }

    public void cleanUp() {
        this.cloudNoiseInitPipeline = HybridResourceUtil.cleanUpPipeline(this.cloudNoiseInitPipeline);
        this.cloudPipeline = HybridResourceUtil.cleanUpPipeline(this.cloudPipeline);
        this.froxelInjectPipeline = HybridResourceUtil.cleanUpPipeline(this.froxelInjectPipeline);
        this.froxelRaymarchPipeline = HybridResourceUtil.cleanUpPipeline(this.froxelRaymarchPipeline);
        this.compositePipeline = HybridResourceUtil.cleanUpPipeline(this.compositePipeline);
        if (this.blockFog != null) {
            this.blockFog.cleanUp();
            this.blockFog = null;
        }
        freeParamsBuffers();
        freeScreenTargets();
        for (int i = 0; i < 2; i++) {
            this.froxelRaw[i] = HybridResourceUtil.freeImage(this.froxelRaw[i]);
        }
        this.froxelAccum = HybridResourceUtil.freeImage(this.froxelAccum);
        if (this.cloudNoise3D != null) {
            this.cloudNoise3D = HybridResourceUtil.freeImage(this.cloudNoise3D);
            this.cloudNoiseReady = false;
        }
        this.dummyDepthR32f = HybridResourceUtil.freeImage(this.dummyDepthR32f);
        this.dummySpecular = HybridResourceUtil.freeImage(this.dummySpecular);
        this.dummySpecularCleared = false;
    }

    public VulkanImage getHdrColor() {
        return this.hdrColor;
    }

    public VulkanImage getCloudHalf() {
        return this.cloudHistory[this.lastCurrPing];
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

    public BlockFogManager getBlockFog() {
        return this.blockFog;
    }

    public VulkanImage getCloudNoise3D() {
        return this.cloudNoise3D;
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
                : this.cloudNoise3D;
    }

    public boolean isBlockFogVolumeActive() {
        return this.blockFog != null && this.blockFog.isVolumeActive();
    }

    public boolean isUnderwaterOverworld() {
        return this.pendingUnderwater && this.pendingDimensionMode == EnvironmentState.DIM_OVERWORLD;
    }
}
