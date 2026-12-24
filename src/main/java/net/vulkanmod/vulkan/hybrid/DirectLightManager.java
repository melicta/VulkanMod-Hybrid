package net.vulkanmod.vulkan.hybrid;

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
import org.lwjgl.vulkan.VkCommandBuffer;

import java.util.Map;

import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 4 Direct Lighting manager: runs two-pass ReSTIR DI (temporal RIS + spatial reuse with
 * 1-ray Voxel DDA visibility over {@link LightGridManager}) plus 4-tap rotated Poisson PCF
 * directional sun/moon shadows and foliage translucency into demodulated {@code directIrradiance}.
 */
public class DirectLightManager {

    // DirectLightParams std430 size: 2 mat4 + 5 vec4 + 4 ivec4 (272) + mat4 shadowVP_far (64) + vec4 farShadowCamOffset (16) + vec4 tlasCamOffset (16) + mat4 cloudShadowVP (64) + vec4 cloudShadowBounds (16) = 448 bytes
    public static final int PARAMS_BYTES = 448;

    private int width;
    private int height;

    private VulkanImage blockIrradiance;
    private VulkanImage sunIrradiance;
    private final VulkanImage[] distHistory = new VulkanImage[2];
    private final VulkanImage[] resState = new VulkanImage[2];
    private final VulkanImage[] resStats = new VulkanImage[2];
    private VulkanImage resStateTmp;
    private VulkanImage resStatsTmp;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private ComputePipeline temporalPipeline;
    private StorageBufferDescriptor tParamsDesc;
    private StorageBufferDescriptor tLightsDesc;
    private StorageBufferDescriptor tLightGridDesc;
    private ImageDescriptor tDepthDesc;
    private ImageDescriptor tNormalDesc;
    private ImageDescriptor tMotionDesc;
    private ImageDescriptor tPrevDistDesc;
    private ImageDescriptor tPrevNormDesc;
    private ImageDescriptor tResStatePrevDesc;
    private ImageDescriptor tResStatsPrevDesc;
    private ImageDescriptor tResStateTmpDesc;
    private ImageDescriptor tResStatsTmpDesc;
    private ImageDescriptor tVoxelOccDesc;

    private ComputePipeline directPipeline;
    private StorageBufferDescriptor dParamsDesc;
    private ImageDescriptor dDepthDesc;
    private ImageDescriptor dNormalDesc;
    private ImageDescriptor dShadowDesc;
    private ImageDescriptor dVoxelOccDesc;
    private ImageDescriptor dVoxelMaskDesc;
    private ImageDescriptor dResStateTmpDesc;
    private ImageDescriptor dResStatsTmpDesc;
    private ImageDescriptor dOutDirectDesc;
    private ImageDescriptor dOutSunDesc;
    private ImageDescriptor dOutResStateCurrDesc;
    private ImageDescriptor dOutResStatsCurrDesc;
    private ImageDescriptor dOutPrevDistDesc;
    private ImageDescriptor dBeerShadowDesc;
    private ImageDescriptor dVoxelAlbedoDesc;
    private ImageDescriptor dColoredShadowDesc;
    private ImageDescriptor dShadowFarDesc;
    private AccelerationStructureDescriptor dTlasDesc;
    private boolean directPipelineRtEnabled = false;

    private int currPing = 0;
    private int lastPrevPing = 1;
    private int lastCurrPing = 0;
    private int frameCounter = 0;
    private boolean hasPrevHistory = false;
    private boolean prevHistoryValid = false;
    private int prevGridOriginBlockX, prevGridOriginBlockY, prevGridOriginBlockZ;

    private final Matrix4f cloudShadowVP = new Matrix4f();
    private float cloudShadowOriginX = 0.0f;
    private float cloudShadowOriginZ = 0.0f;
    private float cloudShadowHalfExtent = 0.0f;
    private boolean cloudShadowActive = false;

    public void init(int width, int height, int framesNum) {
        this.width = Math.max(1, width);
        this.height = Math.max(1, height);

        createImages();
        allocateParamsBuffers(framesNum);
        createPipelines();
    }

    private void createImages() {
        this.blockIrradiance = HybridResourceUtil.createComputeTarget2D("Hybrid BlockIrradiance", this.width, this.height, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, true);
        this.sunIrradiance = HybridResourceUtil.createComputeTarget2D("Hybrid SunIrradiance", this.width, this.height, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, true);
        this.distHistory[0] = HybridResourceUtil.createComputeTarget2D("Hybrid DistHistory_0", this.width, this.height, VK_FORMAT_R32_SFLOAT, false, true);
        this.distHistory[1] = HybridResourceUtil.createComputeTarget2D("Hybrid DistHistory_1", this.width, this.height, VK_FORMAT_R32_SFLOAT, false, true);
        this.resState[0] = HybridResourceUtil.createComputeTarget2D("Hybrid ResState_0", this.width, this.height, VK_FORMAT_R16G16B16A16_UINT, false, true);
        this.resState[1] = HybridResourceUtil.createComputeTarget2D("Hybrid ResState_1", this.width, this.height, VK_FORMAT_R16G16B16A16_UINT, false, true);
        this.resStats[0] = HybridResourceUtil.createComputeTarget2D("Hybrid ResStats_0", this.width, this.height, VK_FORMAT_R32G32_UINT, false, true);
        this.resStats[1] = HybridResourceUtil.createComputeTarget2D("Hybrid ResStats_1", this.width, this.height, VK_FORMAT_R32G32_UINT, false, true);
        this.resStateTmp = HybridResourceUtil.createComputeTarget2D("Hybrid ResState_Tmp", this.width, this.height, VK_FORMAT_R16G16B16A16_UINT, false, true);
        this.resStatsTmp = HybridResourceUtil.createComputeTarget2D("Hybrid ResStats_Tmp", this.width, this.height, VK_FORMAT_R32G32_UINT, false, true);
        this.currPing = 0;
        this.lastPrevPing = 1;
        this.lastCurrPing = 0;
        this.hasPrevHistory = false;
        this.prevHistoryValid = false;
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid DirectLightParams", PARAMS_BYTES, framesNum);
    }

    private void createPipelines() {
        this.tParamsDesc = new StorageBufferDescriptor(0, "DirectLightParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tMotionDesc = new ImageDescriptor(5, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevDistDesc = new ImageDescriptor(6, "sampler2D", "prevDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevNormDesc = new ImageDescriptor(7, "sampler2D", "prevNormalHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tResStatePrevDesc = new ImageDescriptor(8, "usampler2D", "resStatePrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tResStatsPrevDesc = new ImageDescriptor(9, "usampler2D", "resStatsPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tResStateTmpDesc = new ImageDescriptor(10, "uimage2D", "outResStateTmp", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tResStatsTmpDesc = new ImageDescriptor(11, "uimage2D", "outResStatsTmp", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tVoxelOccDesc = new ImageDescriptor(12, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.temporalPipeline = ComputePipeline.builder("restir_di_temporal")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/restir_di_temporal.comp")
                .addStorageBuffer(this.tParamsDesc)
                .addStorageBuffer(this.tLightsDesc)
                .addStorageBuffer(this.tLightGridDesc)
                .addImageDescriptor(this.tDepthDesc)
                .addImageDescriptor(this.tNormalDesc)
                .addImageDescriptor(this.tMotionDesc)
                .addImageDescriptor(this.tPrevDistDesc)
                .addImageDescriptor(this.tPrevNormDesc)
                .addImageDescriptor(this.tResStatePrevDesc)
                .addImageDescriptor(this.tResStatsPrevDesc)
                .addImageDescriptor(this.tResStateTmpDesc)
                .addImageDescriptor(this.tResStatsTmpDesc)
                .addImageDescriptor(this.tVoxelOccDesc)
                .build();

        this.dParamsDesc = new StorageBufferDescriptor(0, "DirectLightParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dShadowDesc = new ImageDescriptor(3, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dVoxelOccDesc = new ImageDescriptor(4, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dVoxelMaskDesc = new ImageDescriptor(5, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dResStateTmpDesc = new ImageDescriptor(6, "usampler2D", "resStateTmp", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dResStatsTmpDesc = new ImageDescriptor(7, "usampler2D", "resStatsTmp", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutDirectDesc = new ImageDescriptor(8, "image2D", "outBlockIrradiance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dOutResStateCurrDesc = new ImageDescriptor(9, "uimage2D", "outResStateCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dOutResStatsCurrDesc = new ImageDescriptor(10, "uimage2D", "outResStatsCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dOutPrevDistDesc = new ImageDescriptor(11, "image2D", "outPrevDistHistory", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dBeerShadowDesc = new ImageDescriptor(12, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutSunDesc = new ImageDescriptor(13, "image2D", "outSunIrradiance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dVoxelAlbedoDesc = new ImageDescriptor(14, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dColoredShadowDesc = new ImageDescriptor(15, "sampler2D", "coloredShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dShadowFarDesc = new ImageDescriptor(16, "sampler2D", "shadowMapFar", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        buildDirectPipeline();
    }

    private void buildDirectPipeline() {
        this.directPipeline = HybridResourceUtil.cleanUpPipeline(this.directPipeline);
        boolean useRt = HybridConfig.isRtActive();
        this.directPipelineRtEnabled = useRt;

        ComputePipeline.Builder builder = ComputePipeline.builder("direct_lighting")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/direct_lighting.comp")
                .addStorageBuffer(this.dParamsDesc)
                .addImageDescriptor(this.dDepthDesc)
                .addImageDescriptor(this.dNormalDesc)
                .addImageDescriptor(this.dShadowDesc)
                .addImageDescriptor(this.dVoxelOccDesc)
                .addImageDescriptor(this.dVoxelMaskDesc)
                .addImageDescriptor(this.dResStateTmpDesc)
                .addImageDescriptor(this.dResStatsTmpDesc)
                .addImageDescriptor(this.dOutDirectDesc)
                .addImageDescriptor(this.dOutResStateCurrDesc)
                .addImageDescriptor(this.dOutResStatsCurrDesc)
                .addImageDescriptor(this.dOutPrevDistDesc)
                .addImageDescriptor(this.dBeerShadowDesc)
                .addImageDescriptor(this.dOutSunDesc)
                .addImageDescriptor(this.dVoxelAlbedoDesc)
                .addImageDescriptor(this.dColoredShadowDesc)
                .addImageDescriptor(this.dShadowFarDesc);
        if (useRt) {
            this.dTlasDesc = new AccelerationStructureDescriptor(17, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addAccelerationStructure(this.dTlasDesc);
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "1"));
        } else {
            this.dTlasDesc = null;
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "0"));
        }
        this.directPipeline = builder.build();
    }

    public void rebuildPipelinesForRt() {
        if (this.directPipelineRtEnabled != HybridConfig.isRtActive()) {
            buildDirectPipeline();
        }
    }

    public void resize(int newWidth, int newHeight) {
        int w = Math.max(1, newWidth);
        int h = Math.max(1, newHeight);
        if (w == this.width && h == this.height) {
            return;
        }
        freeImages();
        this.width = w;
        this.height = h;
        createImages();
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            allocateParamsBuffers(newFramesNum);
        }
    }

    public void resetHistory() {
        this.hasPrevHistory = false;
    }

    public void setCloudShadowParams(Matrix4f vp, float originX, float originZ, float halfExtent, boolean active) {
        if (vp != null) {
            this.cloudShadowVP.set(vp);
        } else {
            this.cloudShadowVP.identity();
        }
        this.cloudShadowOriginX = originX;
        this.cloudShadowOriginZ = originZ;
        this.cloudShadowHalfExtent = halfExtent;
        this.cloudShadowActive = active && (vp != null);
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (this.blockIrradiance == null || this.sunIrradiance == null
                || paramsBuf == null
                || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        writeParams(paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager,
                invCurrMVP, cameraDelta, camX, camY, camZ, jitterDeltaX, jitterDeltaY);
        return true;
    }

    public void dispatchTemporal(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || gbuffer == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        int prevPing = 1 - this.currPing;
        int gx = HybridResourceUtil.divUp(this.width, 8);
        int gy = HybridResourceUtil.divUp(this.height, 8);

        this.tParamsDesc.setBuffer(paramsBuf);
        this.tLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.tLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.tDepthDesc.setImage(gbuffer.getDepth());
        this.tNormalDesc.setImage(gbuffer.getNormalMat());
        this.tMotionDesc.setImage(gbuffer.getMotion());
        this.tPrevDistDesc.setImage(this.distHistory[prevPing]);
        this.tPrevNormDesc.setImage(gbuffer.getPrevNormalMat());
        this.tResStatePrevDesc.setImage(this.resState[prevPing]);
        this.tResStatsPrevDesc.setImage(this.resStats[prevPing]);
        this.tResStateTmpDesc.setImage(this.resStateTmp);
        this.tResStatsTmpDesc.setImage(this.resStatsTmp);
        this.tVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());

        this.temporalPipeline.dispatch(cmd, frameIndex, gx, gy, 1);
    }

    public void dispatchDirectLighting(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager
    ) {
        dispatchDirectLighting(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, rtManager, null);
    }

    public void dispatchDirectLighting(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager,
            VulkanImage beerShadowMap
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || gbuffer == null || shadowMap == null || voxelWorld == null) {
            return;
        }
        int gx = HybridResourceUtil.divUp(this.width, 8);
        int gy = HybridResourceUtil.divUp(this.height, 8);

        this.dParamsDesc.setBuffer(paramsBuf);
        this.dDepthDesc.setImage(gbuffer.getDepth());
        this.dNormalDesc.setImage(gbuffer.getNormalMat());
        this.dShadowDesc.setImage(shadowMap.getDepthImage());
        this.dVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.dVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
        this.dResStateTmpDesc.setImage(this.resStateTmp);
        this.dResStatsTmpDesc.setImage(this.resStatsTmp);
        this.dOutDirectDesc.setImage(this.blockIrradiance);
        this.dOutResStateCurrDesc.setImage(this.resState[this.currPing]);
        this.dOutResStatsCurrDesc.setImage(this.resStats[this.currPing]);
        this.dOutPrevDistDesc.setImage(this.distHistory[this.currPing]);
        this.dBeerShadowDesc.setImage(beerShadowMap != null ? beerShadowMap : shadowMap.getDepthImage());
        this.dOutSunDesc.setImage(this.sunIrradiance);
        this.dVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.dColoredShadowDesc.setImage(shadowMap.getColoredShadowImage());
        this.dShadowFarDesc.setImage(shadowMap.getFarDepthImage() != null ? shadowMap.getFarDepthImage() : shadowMap.getDepthImage());
        if (this.dTlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.dTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }

        this.directPipeline.dispatch(cmd, frameIndex, gx, gy, 1);
    }

    public void commitFrame(LightGridManager lightGrid) {
        int prevPing = 1 - this.currPing;
        this.lastPrevPing = prevPing;
        this.lastCurrPing = this.currPing;
        this.prevHistoryValid = this.hasPrevHistory;
        this.currPing = prevPing;
        this.hasPrevHistory = true;
        if (lightGrid != null) {
            this.prevGridOriginBlockX = lightGrid.getGridOriginBlockX();
            this.prevGridOriginBlockY = lightGrid.getGridOriginBlockY();
            this.prevGridOriginBlockZ = lightGrid.getGridOriginBlockZ();
        }
        this.frameCounter++;
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY
    ) {
        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        Vector3f farOff = shadowMap.getFarCamOffset();

        int curOX = lightGrid.getGridOriginBlockX();
        int curOY = lightGrid.getGridOriginBlockY();
        int curOZ = lightGrid.getGridOriginBlockZ();
        int dGridX = this.hasPrevHistory ? (curOX - this.prevGridOriginBlockX) : 0;
        int dGridY = this.hasPrevHistory ? (curOY - this.prevGridOriginBlockY) : 0;
        int dGridZ = this.hasPrevHistory ? (curOZ - this.prevGridOriginBlockZ) : 0;

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP, offset 64: shadowVP
                .putMat4(invCurrMVP)
                .putMat4(shadowMap.getShadowVPMatrix())
                // offset 128: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 144: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 160: cameraDeltaAndLightCnt
                .putVec4(cameraDelta.x, cameraDelta.y, cameraDelta.z, (float) lightGrid.getActiveLightCount())
                // offset 176: voxelCamOffset (.w = jitterDeltaX)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        jitterDeltaX)
                // offset 192: lightGridCamOffset (.w = jitterDeltaY)
                .putVec4(
                        (float) (camX - curOX),
                        (float) (camY - curOY),
                        (float) (camZ - curOZ),
                        jitterDeltaY)
                // offset 208: voxelOriginMod + frameCounter
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        this.frameCounter)
                // offset 224: lightGridOriginCell + hasPrevHistory
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        this.hasPrevHistory ? 1 : 0)
                // offset 240: renderSize + shadowRes + hasColoredShadow
                .putIVec4(
                        this.width,
                        this.height,
                        shadowMap.getResolution(),
                        shadowMap.hasColoredShadow() ? 1 : 0)
                // offset 256: prevLightGridOriginDelta
                .putIVec4(dGridX, dGridY, dGridZ, 0)
                // offset 272: shadowVP_far
                .putMat4(shadowMap.getFarShadowVPMatrix())
                // offset 336: farShadowCamOffset (xyz = currCam - farCam, w = hasFarCascade)
                .putVec4(farOff.x, farOff.y, farOff.z, shadowMap.isFarCascadeActive() ? 1.0f : 0.0f)
                // offset 352: tlasCamOffset (xyz = currCam - tlasAnchor, w = float(rtFlags))
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        rtManager != null ? (float) rtManager.getRtFlags() : 0.0f)
                // offset 368: cloudShadowVP
                .putMat4(this.cloudShadowVP)
                // offset 432: cloudShadowBounds (originX, originZ, halfExtent, active)
                .putVec4(
                        this.cloudShadowOriginX,
                        this.cloudShadowOriginZ,
                        this.cloudShadowHalfExtent,
                        this.cloudShadowActive ? 1.0f : 0.0f)
                .finish(PARAMS_BYTES);
    }

    private void freeImages() {
        this.blockIrradiance = HybridResourceUtil.freeImage(this.blockIrradiance);
        this.sunIrradiance = HybridResourceUtil.freeImage(this.sunIrradiance);
        this.distHistory[0] = HybridResourceUtil.freeImage(this.distHistory[0]);
        this.distHistory[1] = HybridResourceUtil.freeImage(this.distHistory[1]);
        this.resState[0] = HybridResourceUtil.freeImage(this.resState[0]);
        this.resState[1] = HybridResourceUtil.freeImage(this.resState[1]);
        this.resStats[0] = HybridResourceUtil.freeImage(this.resStats[0]);
        this.resStats[1] = HybridResourceUtil.freeImage(this.resStats[1]);
        this.resStateTmp = HybridResourceUtil.freeImage(this.resStateTmp);
        this.resStatsTmp = HybridResourceUtil.freeImage(this.resStatsTmp);
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
    }

    public void cleanUp() {
        this.temporalPipeline = HybridResourceUtil.cleanUpPipeline(this.temporalPipeline);
        this.directPipeline = HybridResourceUtil.cleanUpPipeline(this.directPipeline);
        freeParamsBuffers();
        freeImages();
    }

    public VulkanImage getBlockIrradiance() {
        return this.blockIrradiance;
    }

    public VulkanImage getSunIrradiance() {
        return this.sunIrradiance;
    }

    public VulkanImage getPrevDistHistory() {
        return this.distHistory[this.lastPrevPing];
    }

    public VulkanImage getCurrDistHistory() {
        return this.distHistory[this.lastCurrPing];
    }

    public VulkanImage getResStateCurr() {
        return this.resState[this.lastCurrPing];
    }

    public VulkanImage getResStatsCurr() {
        return this.resStats[this.lastCurrPing];
    }

    public VulkanImage getPrevDistHistoryActive() {
        return this.distHistory[1 - this.currPing];
    }

    public VulkanImage getCurrDistHistoryActive() {
        return this.distHistory[this.currPing];
    }

    public VulkanImage getResStatePrevActive() {
        return this.resState[1 - this.currPing];
    }

    public VulkanImage getResStatsPrevActive() {
        return this.resStats[1 - this.currPing];
    }

    public VulkanImage getResStateCurrActive() {
        return this.resState[this.currPing];
    }

    public VulkanImage getResStatsCurrActive() {
        return this.resStats[this.currPing];
    }

    public VulkanImage getResStateTmp() {
        return this.resStateTmp;
    }

    public VulkanImage getResStatsTmp() {
        return this.resStatsTmp;
    }

    /** True once at least two frames have rendered without resize so prevDist/prevNormal hold frame N-1. */
    public boolean hasPrevFrameHistory() {
        return this.prevHistoryValid;
    }
}
