package net.vulkanmod.vulkan.hybrid.rt;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.EnvironmentState;
import net.vulkanmod.vulkan.hybrid.FrameLightingContext;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridResourceUtil;
import net.vulkanmod.vulkan.hybrid.LightGridManager;
import net.vulkanmod.vulkan.hybrid.ParamWriter;
import net.vulkanmod.vulkan.hybrid.PerFrameParamBuffer;
import net.vulkanmod.vulkan.hybrid.ShadowMap;
import net.vulkanmod.vulkan.hybrid.VoxelWorldManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Phase 4B world-space SHaRC (Spatial Hash Radiance Cache) manager.
 *
 * <p>Maintains a fixed-capacity GPU hash table anchored to the TLAS 64-block anchor:
 * <ul>
 *     <li>{@code sharc_update.comp}: traces 64x64 probe rays/frame (8x8x1 groups) into the TLAS</li>
 *     <li>{@code sharc_resolve.comp}: resolves accumulated samples into {@code resolvedBuffer}</li>
 * </ul>
 * When inactive, exposes valid 16-byte zeroed dummy buffers so downstream readers
 * ({@code diffuse_gi_dda.comp}, {@code rt_specular_half.comp}) keep fixed descriptor layouts.
 */
public final class SharcRadianceCache {

    public static final int CAPACITY = 262144; // 1 << 18 (mask 0x3FFFF)
    public static final int PROBE_GRID = 64;   // 64x64 = 4,096 probes/frame (dispatch 8x8x1)
    public static final int RESOLVE_LOCAL_SIZE = 256;

    // 2 mat4 (128) + 5 vec4 (80) + 3 ivec4 (48) = 256 bytes (exact lockstep with HYBRID_SHARC_PARAMS_FIELDS)
    public static final int PARAMS_BYTES = 256;

    private static final long KEYS_BYTES = (long) CAPACITY * 8L;      // 2 MB
    private static final long ACCUM_BYTES = (long) CAPACITY * 16L;    // 4 MB
    private static final long RESOLVED_BYTES = (long) CAPACITY * 16L; // 4 MB
    private static final long DUMMY_BYTES = 16L;

    private StorageBuffer dummyKeysBuffer;
    private StorageBuffer dummyResolvedBuffer;
    private StorageBuffer dummyAtmoParamsBuffer;
    private boolean dummyCleared = false;

    private StorageBuffer keysBuffer;
    private StorageBuffer accumBuffer;
    private StorageBuffer resolvedBuffer;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private int framesNum = 0;

    private ComputePipeline updatePipeline;
    private StorageBufferDescriptor uParamsDesc;
    private StorageBufferDescriptor uLightsDesc;
    private StorageBufferDescriptor uLightGridDesc;
    private ImageDescriptor uDepthDesc;
    private ImageDescriptor uNormalDesc;
    private ImageDescriptor uShadowDesc;
    private ImageDescriptor uVoxelOccDesc;
    private ImageDescriptor uVoxelAlbedoDesc;
    private AccelerationStructureDescriptor uTlasDesc;
    private StorageBufferDescriptor uSectionMetaDesc;
    private ImageDescriptor uBlockAtlasDesc;
    private StorageBufferDescriptor uKeysDesc;
    private StorageBufferDescriptor uAccumDesc;
    private StorageBufferDescriptor uResolvedDesc;
    private ImageDescriptor uSkyCloudEnvDesc;
    private ImageDescriptor uBeerShadowDesc;
    private StorageBufferDescriptor uAtmoParamsDesc;

    private ComputePipeline resolvePipeline;
    private StorageBufferDescriptor rParamsDesc;
    private StorageBufferDescriptor rKeysDesc;
    private StorageBufferDescriptor rAccumDesc;
    private StorageBufferDescriptor rResolvedDesc;

    private boolean active = false;
    private boolean pipelinesPosFetch = false;
    private boolean hasAnchor = false;
    private double prevAnchorX = 0.0;
    private double prevAnchorY = 0.0;
    private double prevAnchorZ = 0.0;
    private boolean pendingClear = true;
    private boolean hasHistory = false;
    private int prevDimMode = EnvironmentState.DIM_OVERWORLD;
    private int frameCounter = 0;

    public void init(int framesNum) {
        cleanUp();
        this.framesNum = Math.max(0, framesNum);
        if (this.framesNum <= 0) {
            return;
        }

        this.dummyKeysBuffer = new StorageBuffer(
                "Hybrid SharcDummyKeys", DUMMY_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.dummyResolvedBuffer = new StorageBuffer(
                "Hybrid SharcDummyResolved", DUMMY_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.dummyAtmoParamsBuffer = new StorageBuffer(
                "Hybrid SharcDummyAtmoParams", AtmosphereManager.PARAMS_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.dummyCleared = false;

        this.paramsBuffers = new PerFrameParamBuffer("Hybrid SharcParams", PARAMS_BYTES, this.framesNum);
        initDescriptors();

        if (HybridConfig.isRtSharcActive()) {
            allocateActiveResources();
        }
    }

    private void initDescriptors() {
        this.uParamsDesc = new StorageBufferDescriptor(0, "SharcParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uShadowDesc = new ImageDescriptor(5, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uVoxelOccDesc = new ImageDescriptor(6, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uVoxelAlbedoDesc = new ImageDescriptor(7, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uTlasDesc = new AccelerationStructureDescriptor(8, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uSectionMetaDesc = new StorageBufferDescriptor(9, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uBlockAtlasDesc = new ImageDescriptor(10, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uKeysDesc = new StorageBufferDescriptor(11, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uAccumDesc = new StorageBufferDescriptor(12, "SharcAccumBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uResolvedDesc = new StorageBufferDescriptor(13, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uSkyCloudEnvDesc = new ImageDescriptor(14, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uBeerShadowDesc = new ImageDescriptor(15, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uAtmoParamsDesc = new StorageBufferDescriptor(16, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);

        this.rParamsDesc = new StorageBufferDescriptor(0, "SharcParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rKeysDesc = new StorageBufferDescriptor(1, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rAccumDesc = new StorageBufferDescriptor(2, "SharcAccumBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rResolvedDesc = new StorageBufferDescriptor(3, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
    }

    private void allocateActiveResources() {
        this.keysBuffer = new StorageBuffer(
                "Hybrid SharcKeys", KEYS_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.accumBuffer = new StorageBuffer(
                "Hybrid SharcAccum", ACCUM_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.resolvedBuffer = new StorageBuffer(
                "Hybrid SharcResolved", RESOLVED_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);

        buildPipelines();
        this.active = true;
        this.pendingClear = true;
        this.hasHistory = false;
        this.hasAnchor = false;
        this.frameCounter = 0;
    }

    private void buildPipelines() {
        this.updatePipeline = HybridResourceUtil.cleanUpPipeline(this.updatePipeline);
        this.resolvePipeline = HybridResourceUtil.cleanUpPipeline(this.resolvePipeline);

        boolean usePosFetch = HybridConfig.useRtPositionFetch();
        this.pipelinesPosFetch = usePosFetch;

        this.updatePipeline = ComputePipeline.builder("sharc_update")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/sharc_update.comp")
                .setShaderDefines(Map.of(
                        "HYBRID_USE_RT", "1",
                        "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0"
                ))
                .addStorageBuffer(this.uParamsDesc)
                .addStorageBuffer(this.uLightsDesc)
                .addStorageBuffer(this.uLightGridDesc)
                .addImageDescriptor(this.uDepthDesc)
                .addImageDescriptor(this.uNormalDesc)
                .addImageDescriptor(this.uShadowDesc)
                .addImageDescriptor(this.uVoxelOccDesc)
                .addImageDescriptor(this.uVoxelAlbedoDesc)
                .addAccelerationStructure(this.uTlasDesc)
                .addStorageBuffer(this.uSectionMetaDesc)
                .addImageDescriptor(this.uBlockAtlasDesc)
                .addStorageBuffer(this.uKeysDesc)
                .addStorageBuffer(this.uAccumDesc)
                .addStorageBuffer(this.uResolvedDesc)
                .addImageDescriptor(this.uSkyCloudEnvDesc)
                .addImageDescriptor(this.uBeerShadowDesc)
                .addStorageBuffer(this.uAtmoParamsDesc)
                .build();

        this.resolvePipeline = ComputePipeline.builder("sharc_resolve")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/sharc_resolve.comp")
                .addStorageBuffer(this.rParamsDesc)
                .addStorageBuffer(this.rKeysDesc)
                .addStorageBuffer(this.rAccumDesc)
                .addStorageBuffer(this.rResolvedDesc)
                .build();
    }

    private void freeActiveResources() {
        this.active = false;
        this.updatePipeline = HybridResourceUtil.cleanUpPipeline(this.updatePipeline);
        this.resolvePipeline = HybridResourceUtil.cleanUpPipeline(this.resolvePipeline);
        if (this.keysBuffer != null) {
            this.keysBuffer.scheduleFree();
            this.keysBuffer = null;
        }
        if (this.accumBuffer != null) {
            this.accumBuffer.scheduleFree();
            this.accumBuffer = null;
        }
        if (this.resolvedBuffer != null) {
            this.resolvedBuffer.scheduleFree();
            this.resolvedBuffer = null;
        }
        this.hasAnchor = false;
        this.hasHistory = false;
        this.pendingClear = true;
        this.frameCounter = 0;
    }

    public void recreateForFrames(int framesNum) {
        this.framesNum = Math.max(0, framesNum);
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(this.framesNum);
        } else if (this.framesNum > 0) {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid SharcParams", PARAMS_BYTES, this.framesNum);
        }
    }

    public void rebuildPipelinesForRt() {
        boolean wantActive = HybridConfig.isRtSharcActive();
        if (!wantActive) {
            if (this.active) {
                freeActiveResources();
            }
            return;
        }
        if (!this.active) {
            if (this.framesNum > 0) {
                allocateActiveResources();
            }
            return;
        }
        boolean wantPosFetch = HybridConfig.useRtPositionFetch();
        if (this.pipelinesPosFetch != wantPosFetch) {
            buildPipelines();
            resetHistory();
        }
    }

    public void resetHistory() {
        this.hasAnchor = false;
        this.hasHistory = false;
        this.pendingClear = true;
        this.frameCounter = 0;
    }

    public void updateAnchor(double anchorX, double anchorY, double anchorZ) {
        if (!this.hasAnchor
                || anchorX != this.prevAnchorX
                || anchorY != this.prevAnchorY
                || anchorZ != this.prevAnchorZ) {
            this.prevAnchorX = anchorX;
            this.prevAnchorY = anchorY;
            this.prevAnchorZ = anchorZ;
            this.hasAnchor = true;
            this.pendingClear = true;
            this.hasHistory = false;
        }
    }

    public void clearIfNeeded(VkCommandBuffer cmd) {
        if (cmd == null) {
            return;
        }
        boolean clearDummy = !this.dummyCleared
                && this.dummyKeysBuffer != null && this.dummyResolvedBuffer != null
                && this.dummyAtmoParamsBuffer != null;
        boolean clearActive = this.active && this.pendingClear
                && this.keysBuffer != null && this.accumBuffer != null && this.resolvedBuffer != null;
        if (clearDummy || clearActive) {
            try (MemoryStack stack = stackPush()) {
                if (clearActive) {
                    RtBufferUtil.barrierComputeToTransferWrite(stack, cmd);
                }
                if (clearDummy) {
                    vkCmdFillBuffer(cmd, this.dummyKeysBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                    vkCmdFillBuffer(cmd, this.dummyResolvedBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                    vkCmdFillBuffer(cmd, this.dummyAtmoParamsBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                    this.dummyCleared = true;
                }
                if (clearActive) {
                    vkCmdFillBuffer(cmd, this.keysBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                    vkCmdFillBuffer(cmd, this.accumBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                    vkCmdFillBuffer(cmd, this.resolvedBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                    this.pendingClear = false;
                    this.hasHistory = false;
                }
                RtBufferUtil.barrierTransferToComputeBuffer(stack, cmd);
                if (this.active && !clearActive) {
                    RtBufferUtil.barrierComputeToCompute(stack, cmd);
                }
            }
        } else if (this.active) {
            try (MemoryStack stack = stackPush()) {
                RtBufferUtil.barrierComputeToCompute(stack, cmd);
            }
        }
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            FrameLightingContext ctx,
            Matrix4f invCurrMVP,
            double camX,
            double camY,
            double camZ,
            int renderW,
            int renderH
    ) {
        if (!isActive() || this.paramsBuffers == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return false;
        }

        int dimMode = ctx != null ? ctx.dimMode : EnvironmentState.DIM_OVERWORLD;
        if (dimMode != this.prevDimMode) {
            this.prevDimMode = dimMode;
            this.pendingClear = true;
            this.hasHistory = false;
        }

        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        int rtFlags = rtManager != null ? rtManager.getRtFlags() : 0;
        int packedMeta = (dimMode & 0xFF) | ((this.hasHistory ? 1 : 0) << 8);

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP
                .putMat4(invCurrMVP)
                // offset 64: shadowVP
                .putMat4(shadowMap.getShadowVPMatrix())
                // offset 128: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 144: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 160: voxelCamOffset (w = 0)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        0.0f)
                // offset 176: lightGridCamOffset (w = activeLightCount)
                .putVec4(
                        (float) (camX - lightGrid.getGridOriginBlockX()),
                        (float) (camY - lightGrid.getGridOriginBlockY()),
                        (float) (camZ - lightGrid.getGridOriginBlockZ()),
                        (float) lightGrid.getActiveLightCount())
                // offset 192: tlasCamOffset (w = rtFlags)
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        (float) rtFlags)
                // offset 208: voxelOriginMod (w = frameCounter)
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        this.frameCounter)
                // offset 224: lightGridOriginCell (w = dimMode | (hasHistory << 8))
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        packedMeta)
                // offset 240: renderSize (.xy = renderSize, .zw = ivec2(64, 64))
                .putIVec4(Math.max(1, renderW), Math.max(1, renderH), PROBE_GRID, PROBE_GRID)
                .finish(PARAMS_BYTES);

        return true;
    }

    public void dispatchUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT
    ) {
        dispatchUpdate(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, rtManager, skyCloudEnvLUT, null, null);
    }

    public void dispatchUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        if (!isActive() || this.updatePipeline == null || this.paramsBuffers == null
                || gbuffer == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }
        StorageBuffer atmoBuf = (atmosphereManager != null && atmosphereManager.getParamsBuffer(frameIndex) != null)
                ? atmosphereManager.getParamsBuffer(frameIndex)
                : this.dummyAtmoParamsBuffer;
        VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                        ? atmosphereManager.getDummyWhiteBsm()
                        : shadowMap.getDepthImage());

        this.uParamsDesc.setBuffer(paramsBuf);
        this.uLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.uLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.uDepthDesc.setImage(gbuffer.getDepth());
        this.uNormalDesc.setImage(gbuffer.getNormalMat());
        this.uShadowDesc.setImage(shadowMap.getDepthImage());
        this.uVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.uVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
        long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
        this.uTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
        this.uSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : lightGrid.getLightGridBuffer());
        this.uBlockAtlasDesc.setImage(resolveBlockAtlas(gbuffer.getAlbedo()));
        this.uKeysDesc.setBuffer(this.keysBuffer);
        this.uAccumDesc.setBuffer(this.accumBuffer);
        this.uResolvedDesc.setBuffer(this.resolvedBuffer);
        this.uSkyCloudEnvDesc.setImage(skyCloudEnvLUT != null ? skyCloudEnvLUT : shadowMap.getDepthImage());
        this.uBeerShadowDesc.setImage(bsmImg);
        this.uAtmoParamsDesc.setBuffer(atmoBuf);

        this.updatePipeline.dispatch(cmd, frameIndex, PROBE_GRID / 8, PROBE_GRID / 8, 1);
    }

    public void recordUpdateToResolveBarrier(MemoryStack stack, VkCommandBuffer cmd) {
        if (!isActive() || cmd == null) {
            return;
        }
        RtBufferUtil.barrierComputeToCompute(stack, cmd);
    }

    public void dispatchResolve(VkCommandBuffer cmd, int frameIndex) {
        if (!isActive() || this.resolvePipeline == null || this.paramsBuffers == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }

        this.rParamsDesc.setBuffer(paramsBuf);
        this.rKeysDesc.setBuffer(this.keysBuffer);
        this.rAccumDesc.setBuffer(this.accumBuffer);
        this.rResolvedDesc.setBuffer(this.resolvedBuffer);

        this.resolvePipeline.dispatch(cmd, frameIndex, HybridResourceUtil.divUp(CAPACITY, RESOLVE_LOCAL_SIZE), 1, 1);
        this.hasHistory = true;
        this.frameCounter++;
    }

    public void recordResolveToReadBarrier(MemoryStack stack, VkCommandBuffer cmd) {
        if (!isActive() || cmd == null) {
            return;
        }
        RtBufferUtil.barrierComputeToCompute(stack, cmd);
    }

    public boolean isActive() {
        return this.active && HybridConfig.isRtSharcActive();
    }

    public StorageBuffer getKeysBufferForRead() {
        return (isActive() && this.keysBuffer != null) ? this.keysBuffer : this.dummyKeysBuffer;
    }

    public StorageBuffer getResolvedBufferForRead() {
        return (isActive() && this.resolvedBuffer != null) ? this.resolvedBuffer : this.dummyResolvedBuffer;
    }

    public void cleanUp() {
        freeActiveResources();
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        if (this.dummyKeysBuffer != null) {
            this.dummyKeysBuffer.scheduleFree();
            this.dummyKeysBuffer = null;
        }
        if (this.dummyResolvedBuffer != null) {
            this.dummyResolvedBuffer.scheduleFree();
            this.dummyResolvedBuffer = null;
        }
        if (this.dummyAtmoParamsBuffer != null) {
            this.dummyAtmoParamsBuffer.scheduleFree();
            this.dummyAtmoParamsBuffer = null;
        }
        this.dummyCleared = false;
        this.framesNum = 0;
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
}
