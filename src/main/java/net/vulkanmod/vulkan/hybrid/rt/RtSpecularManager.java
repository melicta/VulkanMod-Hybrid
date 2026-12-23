package net.vulkanmod.vulkan.hybrid.rt;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.DirectLightManager;
import net.vulkanmod.vulkan.hybrid.EnvironmentState;
import net.vulkanmod.vulkan.hybrid.FrameLightingContext;
import net.vulkanmod.vulkan.hybrid.GiManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridResourceUtil;
import net.vulkanmod.vulkan.hybrid.LightGridManager;
import net.vulkanmod.vulkan.hybrid.ParamWriter;
import net.vulkanmod.vulkan.hybrid.PerFrameParamBuffer;
import net.vulkanmod.vulkan.hybrid.ShadowMap;
import net.vulkanmod.vulkan.hybrid.SvgfDenoiserManager;
import net.vulkanmod.vulkan.hybrid.VoxelWorldManager;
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
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Phase 4A half-resolution hardware-RT specular reflection pass and temporal/spatial denoiser:
 * <ul>
 *     <li>{@code rt_specular_half.comp}: traces glossy/wet/metal reflection rays via TLAS</li>
 *     <li>{@code specular_denoise.comp}: temporally accumulates &amp; filters {@code specularRawHalf}</li>
 * </ul>
 * Always maintains a 1x1 zeroed {@code dummyZero} fallback image in {@code SHADER_READ_ONLY_OPTIMAL}
 * so downstream {@code volumetric_composite.comp} keeps a fixed descriptor layout when disabled.
 */
public final class RtSpecularManager {

    // 2 mat4 (128) + 6 vec4 (96) + 3 ivec4 (48) + 1 vec4 (16) = 288 bytes (lockstep with HYBRID_SPECULAR_PARAMS_FIELDS)
    public static final int PARAMS_BYTES = 288;

    private int renderWidth;
    private int renderHeight;
    private int halfWidth;
    private int halfHeight;

    private VulkanImage specularRawHalf;
    private final VulkanImage[] specularHistory = new VulkanImage[2];
    private VulkanImage dummyZero;
    private boolean dummyZeroCleared = false;
    private boolean pendingHistoryClear = true;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private ComputePipeline tracePipeline;
    private StorageBufferDescriptor tParamsDesc;
    private StorageBufferDescriptor tLightsDesc;
    private StorageBufferDescriptor tLightGridDesc;
    private ImageDescriptor tDepthDesc;
    private ImageDescriptor tNormalDesc;
    private ImageDescriptor tAlbedoDesc;
    private ImageDescriptor tEmissiveDesc;
    private ImageDescriptor tSunIrrDesc;
    private ImageDescriptor tDenoisedIrrDesc;
    private ImageDescriptor tShadowDesc;
    private ImageDescriptor tVoxelOccDesc;
    private ImageDescriptor tVoxelAlbedoDesc;
    private ImageDescriptor tIrcDesc;
    private ImageDescriptor tOutSpecRawDesc;
    private AccelerationStructureDescriptor tTlasDesc;
    private StorageBufferDescriptor tSectionMetaDesc;
    private ImageDescriptor tBlockAtlasDesc;
    private StorageBufferDescriptor tSharcKeysDesc;
    private StorageBufferDescriptor tSharcResolvedDesc;

    private ComputePipeline denoisePipeline;
    private StorageBufferDescriptor dParamsDesc;
    private ImageDescriptor dDepthDesc;
    private ImageDescriptor dNormalDesc;
    private ImageDescriptor dPrevNormalDesc;
    private ImageDescriptor dMotionDesc;
    private ImageDescriptor dInSpecRawDesc;
    private ImageDescriptor dInSpecHistDesc;
    private ImageDescriptor dOutSpecHistDesc;

    private final VulkanImage[] traceWriteBatch = new VulkanImage[1];
    private final VulkanImage[] denoiseReadBatch = new VulkanImage[2];
    private final VulkanImage[] denoiseWriteBatch = new VulkanImage[1];
    private final VulkanImage[] finalReadBatch = new VulkanImage[1];
    private final VulkanImage[] clearReadBatch = new VulkanImage[2];
    private final VulkanImage[] dummyClearBatch = new VulkanImage[1];

    private boolean pipelinesActive = false;
    private boolean pipelinesPosFetch = false;
    private int histPing = 0;
    private int lastOutputPing = 0;
    private boolean hasHistory = false;
    private int prevDimMode = EnvironmentState.DIM_OVERWORLD;
    private int frameCounter = 0;

    public void init(int renderW, int renderH, int framesNum) {
        updateDimensions(renderW, renderH);
        this.dummyZero = createClearableTarget("Hybrid SpecDummyZero", 1, 1, false);
        this.dummyZeroCleared = false;

        createHalfTargets();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid SpecularParams", PARAMS_BYTES, framesNum);
        initDescriptors();

        if (HybridConfig.isRtSpecularActive()) {
            buildPipelines();
        }
    }

    private void updateDimensions(int renderW, int renderH) {
        this.renderWidth = Math.max(1, renderW);
        this.renderHeight = Math.max(1, renderH);
        this.halfWidth = Math.max(1, this.renderWidth / 2);
        this.halfHeight = Math.max(1, this.renderHeight / 2);
    }

    private void createHalfTargets() {
        this.specularRawHalf = HybridResourceUtil.createComputeTarget2D(
                "Hybrid SpecRawHalf", this.halfWidth, this.halfHeight, VK_FORMAT_R16G16B16A16_SFLOAT, false, true);
        for (int i = 0; i < 2; i++) {
            this.specularHistory[i] = createClearableTarget(
                    "Hybrid SpecHistory_" + i, this.halfWidth, this.halfHeight, true);
        }
        this.histPing = 0;
        this.lastOutputPing = 0;
        this.hasHistory = false;
        this.pendingHistoryClear = true;
    }

    private static VulkanImage createClearableTarget(String name, int width, int height, boolean linear) {
        return VulkanImage.builder(Math.max(1, width), Math.max(1, height))
                .setName(name)
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(linear)
                .setClamp(true)
                .createVulkanImage();
    }

    private void initDescriptors() {
        this.tParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tAlbedoDesc = new ImageDescriptor(5, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tEmissiveDesc = new ImageDescriptor(6, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tSunIrrDesc = new ImageDescriptor(7, "sampler2D", "sunIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tDenoisedIrrDesc = new ImageDescriptor(8, "sampler2D", "denoisedIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tShadowDesc = new ImageDescriptor(9, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tVoxelOccDesc = new ImageDescriptor(10, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tVoxelAlbedoDesc = new ImageDescriptor(11, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tIrcDesc = new ImageDescriptor(12, "sampler3D", "inIrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tOutSpecRawDesc = new ImageDescriptor(13, "image2D", "outSpecRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tTlasDesc = new AccelerationStructureDescriptor(14, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tSectionMetaDesc = new StorageBufferDescriptor(15, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tBlockAtlasDesc = new ImageDescriptor(16, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tSharcKeysDesc = new StorageBufferDescriptor(17, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tSharcResolvedDesc = new StorageBufferDescriptor(18, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.dParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dPrevNormalDesc = new ImageDescriptor(3, "sampler2D", "prevNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dMotionDesc = new ImageDescriptor(4, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dInSpecRawDesc = new ImageDescriptor(5, "sampler2D", "inSpecRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dInSpecHistDesc = new ImageDescriptor(6, "sampler2D", "inSpecHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutSpecHistDesc = new ImageDescriptor(7, "image2D", "outSpecHistory", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    }

    private void buildPipelines() {
        this.tracePipeline = HybridResourceUtil.cleanUpPipeline(this.tracePipeline);
        this.denoisePipeline = HybridResourceUtil.cleanUpPipeline(this.denoisePipeline);

        boolean usePosFetch = HybridConfig.useRtPositionFetch();
        this.pipelinesActive = true;
        this.pipelinesPosFetch = usePosFetch;

        this.tracePipeline = ComputePipeline.builder("rt_specular_half")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/rt_specular_half.comp")
                .setShaderDefines(Map.of(
                        "HYBRID_USE_RT", "1",
                        "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0"
                ))
                .addStorageBuffer(this.tParamsDesc)
                .addStorageBuffer(this.tLightsDesc)
                .addStorageBuffer(this.tLightGridDesc)
                .addImageDescriptor(this.tDepthDesc)
                .addImageDescriptor(this.tNormalDesc)
                .addImageDescriptor(this.tAlbedoDesc)
                .addImageDescriptor(this.tEmissiveDesc)
                .addImageDescriptor(this.tSunIrrDesc)
                .addImageDescriptor(this.tDenoisedIrrDesc)
                .addImageDescriptor(this.tShadowDesc)
                .addImageDescriptor(this.tVoxelOccDesc)
                .addImageDescriptor(this.tVoxelAlbedoDesc)
                .addImageDescriptor(this.tIrcDesc)
                .addImageDescriptor(this.tOutSpecRawDesc)
                .addAccelerationStructure(this.tTlasDesc)
                .addStorageBuffer(this.tSectionMetaDesc)
                .addImageDescriptor(this.tBlockAtlasDesc)
                .addStorageBuffer(this.tSharcKeysDesc)
                .addStorageBuffer(this.tSharcResolvedDesc)
                .build();

        this.denoisePipeline = ComputePipeline.builder("specular_denoise")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/specular_denoise.comp")
                .addStorageBuffer(this.dParamsDesc)
                .addImageDescriptor(this.dDepthDesc)
                .addImageDescriptor(this.dNormalDesc)
                .addImageDescriptor(this.dPrevNormalDesc)
                .addImageDescriptor(this.dMotionDesc)
                .addImageDescriptor(this.dInSpecRawDesc)
                .addImageDescriptor(this.dInSpecHistDesc)
                .addImageDescriptor(this.dOutSpecHistDesc)
                .build();
    }

    public void resize(int renderW, int renderH) {
        int w = Math.max(1, renderW);
        int h = Math.max(1, renderH);
        if (w == this.renderWidth && h == this.renderHeight) {
            return;
        }
        freeHalfTargets();
        updateDimensions(w, h);
        createHalfTargets();
    }

    public void recreateForFrames(int framesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(framesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid SpecularParams", PARAMS_BYTES, framesNum);
        }
    }

    public void rebuildPipelinesForRt() {
        boolean wantActive = HybridConfig.isRtSpecularActive();
        if (!wantActive) {
            if (this.pipelinesActive) {
                this.tracePipeline = HybridResourceUtil.cleanUpPipeline(this.tracePipeline);
                this.denoisePipeline = HybridResourceUtil.cleanUpPipeline(this.denoisePipeline);
                this.pipelinesActive = false;
                resetHistory();
            }
            return;
        }
        boolean wantPosFetch = HybridConfig.useRtPositionFetch();
        if (!this.pipelinesActive || this.pipelinesPosFetch != wantPosFetch) {
            buildPipelines();
            resetHistory();
        }
    }

    public void resetHistory() {
        this.histPing = 0;
        this.lastOutputPing = 0;
        this.hasHistory = false;
        this.pendingHistoryClear = true;
        this.frameCounter = 0;
    }

    public boolean isActive() {
        return this.pipelinesActive && HybridConfig.isRtSpecularActive();
    }

    public VulkanImage getDenoisedSpecular() {
        if (!isActive() || !this.hasHistory) {
            return this.dummyZero;
        }
        return this.specularHistory[this.lastOutputPing];
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            GiManager gi,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            FrameLightingContext ctx,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX,
            double camY,
            double camZ,
            float timeSec,
            float jitterDeltaX,
            float jitterDeltaY,
            boolean cameraCut
    ) {
        if (cmd == null) {
            return;
        }

        if (!this.dummyZeroCleared && this.dummyZero != null) {
            try (MemoryStack stack = stackPush()) {
                this.dummyClearBatch[0] = this.dummyZero;
                clearImagesToZero(cmd, stack, this.dummyClearBatch);
                VulkanImage.batchTransitionToShaderRead(stack, cmd, this.dummyClearBatch);
            }
            this.dummyZeroCleared = true;
        }

        if (!isActive() || this.tracePipeline == null || this.denoisePipeline == null || this.paramsBuffers == null
                || gbuffer == null || directLight == null || svgf == null || shadowMap == null
                || voxelWorld == null || lightGrid == null || gi == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }

        int dimMode = ctx != null ? ctx.dimMode : EnvironmentState.DIM_OVERWORLD;
        float rainWetness = ctx != null ? ctx.rainWetness : 0.0f;
        boolean hasSkyLight = ctx != null ? ctx.hasSkyLight : (dimMode == EnvironmentState.DIM_OVERWORLD);
        boolean isUnderwater = ctx != null && ctx.isUnderwater;
        float nightVision = ctx != null ? ctx.nightVisionScale : 0.0f;

        if (dimMode != this.prevDimMode) {
            this.prevDimMode = dimMode;
            this.hasHistory = false;
            this.pendingHistoryClear = true;
        }

        boolean validHistory = this.hasHistory && !cameraCut && !this.pendingHistoryClear;
        int writePing = this.histPing;
        int readPing = 1 - writePing;

        writeParams(
                paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager,
                invCurrMVP, currJitteredVP, camX, camY, camZ, timeSec,
                rainWetness, dimMode, validHistory, isUnderwater,
                jitterDeltaX, jitterDeltaY, hasSkyLight, nightVision
        );

        int gx = HybridResourceUtil.divUp(this.halfWidth, 8);
        int gy = HybridResourceUtil.divUp(this.halfHeight, 8);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.RT_SPECULAR);
        Renderer.pushDebugSection("Hybrid_RtSpecular");
        try (MemoryStack stack = stackPush()) {
            if (this.pendingHistoryClear) {
                this.clearReadBatch[0] = this.specularHistory[0];
                this.clearReadBatch[1] = this.specularHistory[1];
                clearImagesToZero(cmd, stack, this.clearReadBatch);
                VulkanImage.batchTransitionToShaderRead(stack, cmd, this.clearReadBatch);
                this.pendingHistoryClear = false;
            }

            // 1. Half-res RT specular trace
            this.traceWriteBatch[0] = this.specularRawHalf;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.traceWriteBatch);

            this.tParamsDesc.setBuffer(paramsBuf);
            this.tLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
            this.tLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
            this.tDepthDesc.setImage(gbuffer.getDepth());
            this.tNormalDesc.setImage(gbuffer.getNormalMat());
            this.tAlbedoDesc.setImage(gbuffer.getAlbedo());
            this.tEmissiveDesc.setImage(gbuffer.getEmissive());
            this.tSunIrrDesc.setImage(directLight.getSunIrradiance());
            this.tDenoisedIrrDesc.setImage(svgf.getDenoisedIrradiance());
            this.tShadowDesc.setImage(shadowMap.getDepthImage());
            this.tVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
            this.tVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
            this.tIrcDesc.setImage(gi.getIrcReadImage());
            this.tOutSpecRawDesc.setImage(this.specularRawHalf);

            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.tTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);

            StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
            this.tSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : lightGrid.getLightGridBuffer());
            this.tBlockAtlasDesc.setImage(resolveBlockAtlas(this.dummyZero));

            StorageBuffer sharcKeys = sharcCache != null ? sharcCache.getKeysBufferForRead() : null;
            StorageBuffer sharcResolved = sharcCache != null ? sharcCache.getResolvedBufferForRead() : null;
            this.tSharcKeysDesc.setBuffer(sharcKeys != null ? sharcKeys : lightGrid.getLightGridBuffer());
            this.tSharcResolvedDesc.setBuffer(sharcResolved != null ? sharcResolved : lightGrid.getLightGridBuffer());

            this.tracePipeline.dispatch(cmd, frameIndex, gx, gy, 1);

            // 2. Temporal + spatial specular denoise
            this.denoiseReadBatch[0] = this.specularRawHalf;
            this.denoiseReadBatch[1] = this.specularHistory[readPing];
            this.denoiseWriteBatch[0] = this.specularHistory[writePing];
            VulkanImage.batchTransitionToCompute(stack, cmd, this.denoiseReadBatch, this.denoiseWriteBatch);

            VulkanImage prevNormal = gbuffer.getPrevNormalMat();
            this.dParamsDesc.setBuffer(paramsBuf);
            this.dDepthDesc.setImage(gbuffer.getDepth());
            this.dNormalDesc.setImage(gbuffer.getNormalMat());
            this.dPrevNormalDesc.setImage(prevNormal != null ? prevNormal : gbuffer.getNormalMat());
            this.dMotionDesc.setImage(gbuffer.getMotion());
            this.dInSpecRawDesc.setImage(this.specularRawHalf);
            this.dInSpecHistDesc.setImage(this.specularHistory[readPing]);
            this.dOutSpecHistDesc.setImage(this.specularHistory[writePing]);

            this.denoisePipeline.dispatch(cmd, frameIndex, gx, gy, 1);

            this.finalReadBatch[0] = this.specularHistory[writePing];
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.finalReadBatch);
        } finally {
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.RT_SPECULAR);
        }

        this.lastOutputPing = writePing;
        this.histPing = readPing;
        this.hasHistory = true;
        this.frameCounter++;
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX,
            double camY,
            double camZ,
            float timeSec,
            float rainWetness,
            int dimMode,
            boolean validHistory,
            boolean isUnderwater,
            float jitterDeltaX,
            float jitterDeltaY,
            boolean hasSkyLight,
            float nightVision
    ) {
        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        int rtFlags = rtManager != null ? rtManager.getRtFlags() : 0;
        int packedFlags = (dimMode & 0xFF)
                | ((validHistory ? 1 : 0) << 8)
                | ((isUnderwater ? 1 : 0) << 9);

        float modX = (float) (camX - Math.floor(camX / 1024.0) * 1024.0);
        float modY = (float) (camY - Math.floor(camY / 1024.0) * 1024.0);
        float modZ = (float) (camZ - Math.floor(camZ / 1024.0) * 1024.0);

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP
                .putMat4(invCurrMVP)
                // offset 64: currJitteredVP
                .putMat4(currJitteredVP)
                // offset 128: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 144: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 160: voxelCamOffset (.w = rainWetness)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        rainWetness)
                // offset 176: lightGridCamOffset (.w = lightCount)
                .putVec4(
                        (float) (camX - lightGrid.getGridOriginBlockX()),
                        (float) (camY - lightGrid.getGridOriginBlockY()),
                        (float) (camZ - lightGrid.getGridOriginBlockZ()),
                        (float) lightGrid.getActiveLightCount())
                // offset 192: tlasCamOffset (.w = rtFlags)
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        (float) rtFlags)
                // offset 208: camWorldPosAndTime (.xyz = camWorldMod1024, .w = timeSec)
                .putVec4(modX, modY, modZ, timeSec)
                // offset 224: voxelOriginMod (.w = frameCounter)
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        this.frameCounter)
                // offset 240: lightGridOriginCell (.w = dimMode | (hasHistory << 8) | (isUnderwater << 9))
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        packedFlags)
                // offset 256: renderAndHalfSize
                .putIVec4(this.renderWidth, this.renderHeight, this.halfWidth, this.halfHeight)
                // offset 272: jitterDeltaAndEnv (.xy = jitterDelta, .z = hasSkyLight, .w = nightVision)
                .putVec4(jitterDeltaX, jitterDeltaY, hasSkyLight ? 1.0f : 0.0f, nightVision)
                .finish(PARAMS_BYTES);
    }

    private static void clearImagesToZero(VkCommandBuffer cmd, MemoryStack stack, VulkanImage[] images) {
        VkImageMemoryBarrier2KHR.Buffer barriers = VkImageMemoryBarrier2KHR.calloc(images.length, stack);
        for (int i = 0; i < images.length; i++) {
            VulkanImage img = images[i];
            int oldLayout = img.getCurrentLayout();
            long srcStage = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                    ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                    : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
            long srcAccess = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                    ? 0L
                    : (VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);

            VkImageMemoryBarrier2 b = barriers.get(i);
            b.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(srcStage)
                    .srcAccessMask(srcAccess)
                    .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .oldLayout(oldLayout)
                    .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .image(img.getId());
            b.subresourceRange()
                    .aspectMask(img.aspect)
                    .baseMipLevel(0)
                    .levelCount(VK_REMAINING_MIP_LEVELS)
                    .baseArrayLayer(0)
                    .layerCount(VK_REMAINING_ARRAY_LAYERS);
            img.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
        }
        VkDependencyInfoKHR depInfo = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pImageMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, depInfo);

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
        for (VulkanImage img : images) {
            vkCmdClearColorImage(cmd, img.getId(), VK_IMAGE_LAYOUT_GENERAL, clear, range);
        }
    }

    private static VulkanImage resolveBlockAtlas(VulkanImage fallback) {
        Minecraft mc = Minecraft.getInstance();
        if (mc != null && mc.getTextureManager() != null) {
            AbstractTexture atlasTex = mc.getTextureManager().getTexture(TextureAtlas.LOCATION_BLOCKS);
            if (atlasTex != null && atlasTex.getTextureView() != null
                    && atlasTex.getTextureView().texture() instanceof VkGpuTexture gpuTex) {
                VulkanImage img = gpuTex.getVulkanImage();
                if (img != null) {
                    return img;
                }
            }
        }
        return fallback;
    }

    private void freeHalfTargets() {
        this.specularRawHalf = HybridResourceUtil.freeImage(this.specularRawHalf);
        for (int i = 0; i < 2; i++) {
            this.specularHistory[i] = HybridResourceUtil.freeImage(this.specularHistory[i]);
        }
    }

    public void cleanUp() {
        this.tracePipeline = HybridResourceUtil.cleanUpPipeline(this.tracePipeline);
        this.denoisePipeline = HybridResourceUtil.cleanUpPipeline(this.denoisePipeline);
        this.pipelinesActive = false;
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        freeHalfTargets();
        this.dummyZero = HybridResourceUtil.freeImage(this.dummyZero);
        this.dummyZeroCleared = false;
    }
}
