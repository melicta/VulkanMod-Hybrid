package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.FloatBuffer;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 4 Direct Lighting manager: runs two-pass ReSTIR DI (temporal RIS + spatial reuse with
 * 1-ray Voxel DDA visibility over {@link LightGridManager}) plus 4-tap rotated Poisson PCF
 * directional sun/moon shadows and foliage translucency into demodulated {@code directIrradiance}.
 */
public class DirectLightManager {

    // DirectLightParams std430 size: 2 mat4 + 5 vec4 + 4 ivec4 (272) + mat4 shadowVP_far (64) + vec4 farShadowCamOffset (16) = 352 bytes
    private static final int PARAMS_BYTES = 352;

    private int width;
    private int height;

    private VulkanImage blockIrradiance;
    private VulkanImage sunIrradiance;
    private final VulkanImage[] distHistory = new VulkanImage[2];
    private final VulkanImage[] resState = new VulkanImage[2];
    private final VulkanImage[] resStats = new VulkanImage[2];
    private VulkanImage resStateTmp;
    private VulkanImage resStatsTmp;

    private StorageBuffer[] paramsBuffers;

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
    private ImageDescriptor dVoxelAlbedoDesc;
    private ImageDescriptor dColoredShadowDesc;
    private ImageDescriptor dShadowFarDesc;

    private final VulkanImage[] temporalReadBatch = new VulkanImage[3];
    private final VulkanImage[] temporalWriteBatch = new VulkanImage[2];
    private final VulkanImage[] directReadBatch = new VulkanImage[2];
    private final VulkanImage[] directWriteBatch = new VulkanImage[5];

    private int currPing = 0;
    private int lastPrevPing = 1;
    private int lastCurrPing = 0;
    private int frameCounter = 0;
    private boolean hasPrevHistory = false;
    private boolean prevHistoryValid = false;
    private int prevGridOriginBlockX, prevGridOriginBlockY, prevGridOriginBlockZ;

    public void init(int width, int height, int framesNum) {
        this.width = Math.max(1, width);
        this.height = Math.max(1, height);

        createImages();
        allocateParamsBuffers(framesNum);
        createPipelines();
    }

    private void createImages() {
        this.blockIrradiance = createComputeTarget("Hybrid BlockIrradiance", VK_FORMAT_B10G11R11_UFLOAT_PACK32);
        this.sunIrradiance = createComputeTarget("Hybrid SunIrradiance", VK_FORMAT_B10G11R11_UFLOAT_PACK32);
        this.distHistory[0] = createComputeTarget("Hybrid DistHistory_0", VK_FORMAT_R32_SFLOAT);
        this.distHistory[1] = createComputeTarget("Hybrid DistHistory_1", VK_FORMAT_R32_SFLOAT);
        this.resState[0] = createComputeTarget("Hybrid ResState_0", VK_FORMAT_R16G16B16A16_UINT);
        this.resState[1] = createComputeTarget("Hybrid ResState_1", VK_FORMAT_R16G16B16A16_UINT);
        this.resStats[0] = createComputeTarget("Hybrid ResStats_0", VK_FORMAT_R32G32_UINT);
        this.resStats[1] = createComputeTarget("Hybrid ResStats_1", VK_FORMAT_R32G32_UINT);
        this.resStateTmp = createComputeTarget("Hybrid ResState_Tmp", VK_FORMAT_R16G16B16A16_UINT);
        this.resStatsTmp = createComputeTarget("Hybrid ResStats_Tmp", VK_FORMAT_R32G32_UINT);
        this.currPing = 0;
        this.lastPrevPing = 1;
        this.lastCurrPing = 0;
        this.hasPrevHistory = false;
        this.prevHistoryValid = false;
    }

    private VulkanImage createComputeTarget(String name, int format) {
        return VulkanImage.builder(this.width, this.height)
                .setName(name)
                .setFormat(format)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new StorageBuffer[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.paramsBuffers[i] = new StorageBuffer("Hybrid DirectLightParams_" + i, PARAMS_BYTES, MemoryTypes.HOST_MEM);
        }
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
        this.dOutSunDesc = new ImageDescriptor(13, "image2D", "outSunIrradiance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dVoxelAlbedoDesc = new ImageDescriptor(14, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dColoredShadowDesc = new ImageDescriptor(15, "sampler2D", "coloredShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dShadowFarDesc = new ImageDescriptor(16, "sampler2D", "shadowMapFar", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.directPipeline = ComputePipeline.builder("direct_lighting")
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
                .addImageDescriptor(this.dOutSunDesc)
                .addImageDescriptor(this.dVoxelAlbedoDesc)
                .addImageDescriptor(this.dColoredShadowDesc)
                .addImageDescriptor(this.dShadowFarDesc)
                .build();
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
        freeParamsBuffers();
        allocateParamsBuffers(newFramesNum);
    }

    public void resetHistory() {
        this.hasPrevHistory = false;
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            Matrix4f invCurrMVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY
    ) {
        if (this.blockIrradiance == null || this.sunIrradiance == null
                || this.paramsBuffers == null || frameIndex < 0 || frameIndex >= this.paramsBuffers.length
                || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        writeParams(this.paramsBuffers[frameIndex], shadowMap, voxelWorld, lightGrid,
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
        if (this.paramsBuffers == null || gbuffer == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        int prevPing = 1 - this.currPing;
        int gx = (this.width + 7) / 8;
        int gy = (this.height + 7) / 8;

        this.tParamsDesc.setBuffer(this.paramsBuffers[frameIndex]);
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
            VoxelWorldManager voxelWorld
    ) {
        if (this.paramsBuffers == null || gbuffer == null || shadowMap == null || voxelWorld == null) {
            return;
        }
        int gx = (this.width + 7) / 8;
        int gy = (this.height + 7) / 8;

        this.dParamsDesc.setBuffer(this.paramsBuffers[frameIndex]);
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
        this.dOutSunDesc.setImage(this.sunIrradiance);
        this.dVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.dColoredShadowDesc.setImage(shadowMap.getColoredShadowImage());
        this.dShadowFarDesc.setImage(shadowMap.getFarDepthImage() != null ? shadowMap.getFarDepthImage() : shadowMap.getDepthImage());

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

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            Matrix4f invCurrMVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY
    ) {
        if (gbuffer == null || !prepareParams(frameIndex, shadowMap, voxelWorld, lightGrid,
                invCurrMVP, cameraDelta, camX, camY, camZ, jitterDeltaX, jitterDeltaY)) {
            return;
        }

        int prevPing = 1 - this.currPing;
        VulkanImage prevDist = this.distHistory[prevPing];
        VulkanImage currDist = this.distHistory[this.currPing];
        VulkanImage resStatePrev = this.resState[prevPing];
        VulkanImage resStatsPrev = this.resStats[prevPing];
        VulkanImage resStateCurr = this.resState[this.currPing];
        VulkanImage resStatsCurr = this.resStats[this.currPing];

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.DIRECT_LIGHT);
        Renderer.pushDebugSection("Hybrid_DirectLight");

        try (MemoryStack stack = stackPush()) {
            this.temporalReadBatch[0] = prevDist;
            this.temporalReadBatch[1] = resStatePrev;
            this.temporalReadBatch[2] = resStatsPrev;
            this.temporalWriteBatch[0] = this.resStateTmp;
            this.temporalWriteBatch[1] = this.resStatsTmp;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.temporalReadBatch, this.temporalWriteBatch);

            dispatchTemporal(cmd, frameIndex, gbuffer, voxelWorld, lightGrid);

            this.directReadBatch[0] = this.resStateTmp;
            this.directReadBatch[1] = this.resStatsTmp;
            this.directWriteBatch[0] = this.blockIrradiance;
            this.directWriteBatch[1] = this.sunIrradiance;
            this.directWriteBatch[2] = resStateCurr;
            this.directWriteBatch[3] = resStatsCurr;
            this.directWriteBatch[4] = currDist;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.directReadBatch, this.directWriteBatch);

            dispatchDirectLighting(cmd, frameIndex, gbuffer, shadowMap, voxelWorld);

            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.directWriteBatch);
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.DIRECT_LIGHT);

        commitFrame(lightGrid);
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            Matrix4f invCurrMVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY
    ) {
        long ptr = paramsBuf.getDataPtr();
        FloatBuffer fb = MemoryUtil.memFloatBuffer(ptr, 32);
        invCurrMVP.get(0, fb);
        shadowMap.getShadowVPMatrix().get(16, fb);

        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();

        // offset 128: sunDirAndElev
        MemoryUtil.memPutFloat(ptr + 128L, sunDir.x);
        MemoryUtil.memPutFloat(ptr + 132L, sunDir.y);
        MemoryUtil.memPutFloat(ptr + 136L, sunDir.z);
        MemoryUtil.memPutFloat(ptr + 140L, shadowMap.getRawSunElevation());

        // offset 144: sunColorAndIntensity
        MemoryUtil.memPutFloat(ptr + 144L, sunColor.x);
        MemoryUtil.memPutFloat(ptr + 148L, sunColor.y);
        MemoryUtil.memPutFloat(ptr + 152L, sunColor.z);
        MemoryUtil.memPutFloat(ptr + 156L, shadowMap.getSunIntensity());

        // offset 160: cameraDeltaAndLightCnt
        MemoryUtil.memPutFloat(ptr + 160L, cameraDelta.x);
        MemoryUtil.memPutFloat(ptr + 164L, cameraDelta.y);
        MemoryUtil.memPutFloat(ptr + 168L, cameraDelta.z);
        MemoryUtil.memPutFloat(ptr + 172L, (float) lightGrid.getActiveLightCount());

        // offset 176: voxelCamOffset (.w = jitterDeltaX)
        MemoryUtil.memPutFloat(ptr + 176L, (float) (camX - voxelWorld.getOriginBlockX()));
        MemoryUtil.memPutFloat(ptr + 180L, (float) (camY - voxelWorld.getOriginBlockY()));
        MemoryUtil.memPutFloat(ptr + 184L, (float) (camZ - voxelWorld.getOriginBlockZ()));
        MemoryUtil.memPutFloat(ptr + 188L, jitterDeltaX);

        // offset 192: lightGridCamOffset (.w = jitterDeltaY)
        MemoryUtil.memPutFloat(ptr + 192L, (float) (camX - lightGrid.getGridOriginBlockX()));
        MemoryUtil.memPutFloat(ptr + 196L, (float) (camY - lightGrid.getGridOriginBlockY()));
        MemoryUtil.memPutFloat(ptr + 200L, (float) (camZ - lightGrid.getGridOriginBlockZ()));
        MemoryUtil.memPutFloat(ptr + 204L, jitterDeltaY);

        // offset 208: voxelOriginMod + frameCounter
        MemoryUtil.memPutInt(ptr + 208L, voxelWorld.getOriginBlockX() & 127);
        MemoryUtil.memPutInt(ptr + 212L, voxelWorld.getOriginBlockY() & 127);
        MemoryUtil.memPutInt(ptr + 216L, voxelWorld.getOriginBlockZ() & 127);
        MemoryUtil.memPutInt(ptr + 220L, this.frameCounter);

        // offset 224: lightGridOriginCell + hasPrevHistory
        MemoryUtil.memPutInt(ptr + 224L, lightGrid.getGridOriginCellX());
        MemoryUtil.memPutInt(ptr + 228L, lightGrid.getGridOriginCellY());
        MemoryUtil.memPutInt(ptr + 232L, lightGrid.getGridOriginCellZ());
        MemoryUtil.memPutInt(ptr + 236L, this.hasPrevHistory ? 1 : 0);

        // offset 240: renderSize + shadowRes + hasColoredShadow
        MemoryUtil.memPutInt(ptr + 240L, this.width);
        MemoryUtil.memPutInt(ptr + 244L, this.height);
        MemoryUtil.memPutInt(ptr + 248L, ShadowMap.RESOLUTION);
        MemoryUtil.memPutInt(ptr + 252L, shadowMap.hasColoredShadow() ? 1 : 0);

        // offset 256: prevLightGridOriginDelta
        int curOX = lightGrid.getGridOriginBlockX();
        int curOY = lightGrid.getGridOriginBlockY();
        int curOZ = lightGrid.getGridOriginBlockZ();
        if (this.hasPrevHistory) {
            MemoryUtil.memPutInt(ptr + 256L, curOX - this.prevGridOriginBlockX);
            MemoryUtil.memPutInt(ptr + 260L, curOY - this.prevGridOriginBlockY);
            MemoryUtil.memPutInt(ptr + 264L, curOZ - this.prevGridOriginBlockZ);
        } else {
            MemoryUtil.memPutInt(ptr + 256L, 0);
            MemoryUtil.memPutInt(ptr + 260L, 0);
            MemoryUtil.memPutInt(ptr + 264L, 0);
        }
        MemoryUtil.memPutInt(ptr + 268L, 0);

        // offset 272: shadowVP_far (64 bytes)
        FloatBuffer farFb = MemoryUtil.memFloatBuffer(ptr + 272L, 16);
        shadowMap.getFarShadowVPMatrix().get(0, farFb);

        // offset 336: farShadowCamOffset (xyz = currCam - farCam, w = hasFarCascade)
        Vector3f farOff = shadowMap.getFarCamOffset();
        MemoryUtil.memPutFloat(ptr + 336L, farOff.x);
        MemoryUtil.memPutFloat(ptr + 340L, farOff.y);
        MemoryUtil.memPutFloat(ptr + 344L, farOff.z);
        MemoryUtil.memPutFloat(ptr + 348L, shadowMap.isFarCascadeActive() ? 1.0f : 0.0f);
    }

    private void freeImages() {
        freeImage(this.blockIrradiance);
        this.blockIrradiance = null;
        freeImage(this.sunIrradiance);
        this.sunIrradiance = null;
        freeImage(this.distHistory[0]);
        this.distHistory[0] = null;
        freeImage(this.distHistory[1]);
        this.distHistory[1] = null;
        freeImage(this.resState[0]);
        this.resState[0] = null;
        freeImage(this.resState[1]);
        this.resState[1] = null;
        freeImage(this.resStats[0]);
        this.resStats[0] = null;
        freeImage(this.resStats[1]);
        this.resStats[1] = null;
        freeImage(this.resStateTmp);
        this.resStateTmp = null;
        freeImage(this.resStatsTmp);
        this.resStatsTmp = null;
    }

    private static void freeImage(VulkanImage image) {
        if (image != null) {
            image.free();
        }
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            for (StorageBuffer buf : this.paramsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.paramsBuffers = null;
        }
    }

    public void cleanUp() {
        if (this.temporalPipeline != null) {
            this.temporalPipeline.cleanUp();
            this.temporalPipeline = null;
        }
        if (this.directPipeline != null) {
            this.directPipeline.cleanUp();
            this.directPipeline = null;
        }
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
