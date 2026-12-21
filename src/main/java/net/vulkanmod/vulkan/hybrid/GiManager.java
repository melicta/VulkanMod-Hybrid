package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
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
import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 5 indirect lighting manager:
 * <ul>
 *     <li>Toroidal 128x128x128 3D Irradiance Cache ({@code irc_update.comp}, 1/4 stride per frame)</li>
 *     <li>Half-res secondary Diffuse GI ({@code diffuse_gi_dda.comp}: 6-step SST + 40-step Voxel DDA + IRC)</li>
 * </ul>
 */
public class GiManager {

    private static final int IRC_DIM = HybridConfig.VOXEL_VOLUME_DIM;
    // 3 mat4 (192) + 5 vec4 (80) + 4 ivec4 (64) = 336 bytes
    private static final int PARAMS_BYTES = 336;

    private int renderWidth;
    private int renderHeight;
    private int giWidth;
    private int giHeight;

    private VulkanImage ircVolume;
    private VulkanImage giDiffuseHalf;
    private VulkanImage giPrefilteredHalf;

    private StorageBuffer[] paramsBuffers;
    private StorageBuffer[] prefilterParamsBuffers;

    private ComputePipeline ircPipeline;
    private StorageBufferDescriptor iParamsDesc;
    private StorageBufferDescriptor iLightsDesc;
    private StorageBufferDescriptor iLightGridDesc;
    private ImageDescriptor iVoxelOccDesc;
    private ImageDescriptor iVoxelAlbedoDesc;
    private ImageDescriptor iVoxelMaskDesc;
    private ImageDescriptor iShadowDesc;
    private ImageDescriptor iIoIrcDesc;

    private ComputePipeline diffusePipeline;
    private StorageBufferDescriptor gParamsDesc;
    private StorageBufferDescriptor gLightsDesc;
    private StorageBufferDescriptor gLightGridDesc;
    private ImageDescriptor gDepthDesc;
    private ImageDescriptor gNormalDesc;
    private ImageDescriptor gAlbedoDesc;
    private ImageDescriptor gEmissiveDesc;
    private ImageDescriptor gDirectDesc;
    private ImageDescriptor gBlockDirectDesc;
    private ImageDescriptor gShadowDesc;
    private ImageDescriptor gVoxelOccDesc;
    private ImageDescriptor gVoxelAlbedoDesc;
    private ImageDescriptor gVoxelMaskDesc;
    private ImageDescriptor gIrcDesc;
    private ImageDescriptor gOutGiDesc;

    private ComputePipeline prefilterPipeline;
    private StorageBufferDescriptor pParamsDesc;
    private ImageDescriptor pDepthDesc;
    private ImageDescriptor pNormalDesc;
    private ImageDescriptor pInGiDesc;
    private ImageDescriptor pOutGiPrefDesc;

    private final VulkanImage[] diffuseReadBatch = new VulkanImage[1];
    private final VulkanImage[] diffuseWriteBatch = new VulkanImage[1];
    private final VulkanImage[] prefilterReadBatch = new VulkanImage[1];
    private final VulkanImage[] prefilterWriteBatch = new VulkanImage[1];

    private int frameCounter = 0;
    private boolean hasIrcHistory = false;
    private int prevOriginSecX = 0;
    private int prevOriginSecY = 0;
    private int prevOriginSecZ = 0;
    private int prevDimensionMode = ShadowMap.DIM_OVERWORLD;

    private int pendingOriginSecX = 0;
    private int pendingOriginSecY = 0;
    private int pendingOriginSecZ = 0;
    private int pendingDimensionMode = ShadowMap.DIM_OVERWORLD;
    private boolean pendingIrcFullSweep = true;

    public void init(int renderWidth, int renderHeight, int framesNum) {
        updateDimensions(renderWidth, renderHeight);
        createIrcVolumes();
        createScreenTargets();
        allocateParamsBuffers(framesNum);
        createPipelines();
    }

    private void updateDimensions(int w, int h) {
        this.renderWidth = Math.max(1, w);
        this.renderHeight = Math.max(1, h);
        this.giWidth = Math.max(1, this.renderWidth / 2);
        this.giHeight = Math.max(1, this.renderHeight / 2);
    }

    private void createIrcVolumes() {
        this.ircVolume = VulkanImage.builder(IRC_DIM, IRC_DIM, IRC_DIM)
                .setName("Hybrid IrcVolume")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(true)
                .setClamp(false)
                .createVulkanImage();
        this.hasIrcHistory = false;
    }

    private void createScreenTargets() {
        this.giDiffuseHalf = VulkanImage.builder(this.giWidth, this.giHeight)
                .setName("Hybrid GiDiffuseHalf")
                .setFormat(VK_FORMAT_B10G11R11_UFLOAT_PACK32)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();

        this.giPrefilteredHalf = VulkanImage.builder(this.giWidth, this.giHeight)
                .setName("Hybrid GiPrefilteredHalf")
                .setFormat(VK_FORMAT_B10G11R11_UFLOAT_PACK32)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new StorageBuffer[framesNum];
        this.prefilterParamsBuffers = new StorageBuffer[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.paramsBuffers[i] = new StorageBuffer("Hybrid GiParams_" + i, PARAMS_BYTES, MemoryTypes.HOST_MEM);
            this.prefilterParamsBuffers[i] = new StorageBuffer("Hybrid GiPrefilterParams_" + i, 32, MemoryTypes.HOST_MEM);
        }
    }

    private void createPipelines() {
        this.iParamsDesc = new StorageBufferDescriptor(0, "GiParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.iLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.iLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.iVoxelOccDesc = new ImageDescriptor(3, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iVoxelAlbedoDesc = new ImageDescriptor(4, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iVoxelMaskDesc = new ImageDescriptor(5, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iShadowDesc = new ImageDescriptor(6, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iIoIrcDesc = new ImageDescriptor(8, "image3D", "ioIrc", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.ircPipeline = ComputePipeline.builder("irc_update")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/irc_update.comp")
                .addStorageBuffer(this.iParamsDesc)
                .addStorageBuffer(this.iLightsDesc)
                .addStorageBuffer(this.iLightGridDesc)
                .addImageDescriptor(this.iVoxelOccDesc)
                .addImageDescriptor(this.iVoxelAlbedoDesc)
                .addImageDescriptor(this.iVoxelMaskDesc)
                .addImageDescriptor(this.iShadowDesc)
                .addImageDescriptor(this.iIoIrcDesc)
                .build();

        this.gParamsDesc = new StorageBufferDescriptor(0, "GiParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gAlbedoDesc = new ImageDescriptor(5, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gEmissiveDesc = new ImageDescriptor(6, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gDirectDesc = new ImageDescriptor(7, "sampler2D", "directIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gBlockDirectDesc = new ImageDescriptor(14, "sampler2D", "blockIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gShadowDesc = new ImageDescriptor(8, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gVoxelOccDesc = new ImageDescriptor(9, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gVoxelAlbedoDesc = new ImageDescriptor(10, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gVoxelMaskDesc = new ImageDescriptor(11, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gIrcDesc = new ImageDescriptor(12, "sampler3D", "inIrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gOutGiDesc = new ImageDescriptor(13, "image2D", "outGiDiffuseHalf", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.diffusePipeline = ComputePipeline.builder("diffuse_gi_dda")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/diffuse_gi_dda.comp")
                .addStorageBuffer(this.gParamsDesc)
                .addStorageBuffer(this.gLightsDesc)
                .addStorageBuffer(this.gLightGridDesc)
                .addImageDescriptor(this.gDepthDesc)
                .addImageDescriptor(this.gNormalDesc)
                .addImageDescriptor(this.gAlbedoDesc)
                .addImageDescriptor(this.gEmissiveDesc)
                .addImageDescriptor(this.gDirectDesc)
                .addImageDescriptor(this.gBlockDirectDesc)
                .addImageDescriptor(this.gShadowDesc)
                .addImageDescriptor(this.gVoxelOccDesc)
                .addImageDescriptor(this.gVoxelAlbedoDesc)
                .addImageDescriptor(this.gVoxelMaskDesc)
                .addImageDescriptor(this.gIrcDesc)
                .addImageDescriptor(this.gOutGiDesc)
                .build();

        this.pParamsDesc = new StorageBufferDescriptor(0, "PrefilterParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pInGiDesc = new ImageDescriptor(3, "sampler2D", "inGiDiffuseHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pOutGiPrefDesc = new ImageDescriptor(4, "image2D", "outGiPrefilteredHalf", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.prefilterPipeline = ComputePipeline.builder("gi_prefilter")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/gi_prefilter.comp")
                .addStorageBuffer(this.pParamsDesc)
                .addImageDescriptor(this.pDepthDesc)
                .addImageDescriptor(this.pNormalDesc)
                .addImageDescriptor(this.pInGiDesc)
                .addImageDescriptor(this.pOutGiPrefDesc)
                .build();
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
    }

    public void recreateForFrames(int newFramesNum) {
        freeParamsBuffers();
        allocateParamsBuffers(newFramesNum);
    }

    public void resetHistory() {
        this.hasIrcHistory = false;
        this.prevOriginSecX = 0;
        this.prevOriginSecY = 0;
        this.prevOriginSecZ = 0;
        this.prevDimensionMode = ShadowMap.DIM_OVERWORLD;
        this.frameCounter = 0;
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX, double camY, double camZ,
            float timeSec
    ) {
        if (this.paramsBuffers == null || frameIndex < 0 || frameIndex >= this.paramsBuffers.length
                || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        Minecraft mc = Minecraft.getInstance();
        int dimMode = ShadowMap.getDimensionMode(mc != null ? mc.level : null);
        float nightVisionScale = ShadowMap.getNightVisionScale(mc);
        if (dimMode != this.prevDimensionMode) {
            this.hasIrcHistory = false;
        }

        writeParams(this.paramsBuffers[frameIndex], shadowMap, voxelWorld, lightGrid,
                invCurrMVP, currJitteredVP, camX, camY, camZ, timeSec, dimMode, nightVisionScale);

        int dSecX = this.hasIrcHistory ? (voxelWorld.getOriginSecX() - this.prevOriginSecX) : 0;
        int dSecY = this.hasIrcHistory ? (voxelWorld.getOriginSecY() - this.prevOriginSecY) : 0;
        int dSecZ = this.hasIrcHistory ? (voxelWorld.getOriginSecZ() - this.prevOriginSecZ) : 0;
        this.pendingIrcFullSweep = !this.hasIrcHistory || dSecX != 0 || dSecY != 0 || dSecZ != 0;
        this.pendingOriginSecX = voxelWorld.getOriginSecX();
        this.pendingOriginSecY = voxelWorld.getOriginSecY();
        this.pendingOriginSecZ = voxelWorld.getOriginSecZ();
        this.pendingDimensionMode = dimMode;
        return true;
    }

    public void dispatchIrcUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid
    ) {
        if (this.paramsBuffers == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        this.iParamsDesc.setBuffer(this.paramsBuffers[frameIndex]);
        this.iLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.iLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.iVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.iVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.iVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
        this.iShadowDesc.setImage(shadowMap.getDepthImage());
        this.iIoIrcDesc.setImage(this.ircVolume);

        int ircGz = this.pendingIrcFullSweep ? (IRC_DIM / 4) : (IRC_DIM / 16);
        this.ircPipeline.dispatch(cmd, frameIndex, IRC_DIM / 8, IRC_DIM / 8, ircGz);
    }

    /**
     * Dispatches half-res diffuse GI and bilateral prefilter. Caller must have already
     * transitioned {@code ircVolume}, {@code directIrradiance}, and {@code blockIrradiance} to
     * {@code SHADER_READ_ONLY_OPTIMAL} ({@code readInFragment = true} for {@code ircVolume}) and
     * {@code giDiffuseHalf} to {@code GENERAL}.
     */
    public void dispatchDiffuseAndPrefilter(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance
    ) {
        if (this.paramsBuffers == null || gbuffer == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.DIFFUSE_GI);
        Renderer.pushDebugSection("Hybrid_DiffuseGI");

        StorageBuffer paramsBuf = this.paramsBuffers[frameIndex];
        this.gParamsDesc.setBuffer(paramsBuf);
        this.gLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.gLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.gDepthDesc.setImage(gbuffer.getDepth());
        this.gNormalDesc.setImage(gbuffer.getNormalMat());
        this.gAlbedoDesc.setImage(gbuffer.getAlbedo());
        this.gEmissiveDesc.setImage(gbuffer.getEmissive());
        this.gDirectDesc.setImage(directIrradiance);
        this.gBlockDirectDesc.setImage(blockIrradiance);
        this.gShadowDesc.setImage(shadowMap.getDepthImage());
        this.gVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.gVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.gVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
        this.gIrcDesc.setImage(this.ircVolume);
        this.gOutGiDesc.setImage(this.giDiffuseHalf);

        int giGx = (this.giWidth + 7) / 8;
        int giGy = (this.giHeight + 7) / 8;
        this.diffusePipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);

        try (MemoryStack stack = stackPush()) {
            this.prefilterReadBatch[0] = this.giDiffuseHalf;
            this.prefilterWriteBatch[0] = this.giPrefilteredHalf;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.prefilterReadBatch, this.prefilterWriteBatch);

            StorageBuffer preBuf = this.prefilterParamsBuffers[frameIndex];
            long pPtr = preBuf.getDataPtr();
            MemoryUtil.memPutInt(pPtr, this.renderWidth);
            MemoryUtil.memPutInt(pPtr + 4L, this.renderHeight);
            MemoryUtil.memPutInt(pPtr + 8L, this.giWidth);
            MemoryUtil.memPutInt(pPtr + 12L, this.giHeight);
            MemoryUtil.memPutInt(pPtr + 16L, 0);
            MemoryUtil.memPutInt(pPtr + 20L, 0);
            MemoryUtil.memPutInt(pPtr + 24L, this.frameCounter);
            MemoryUtil.memPutInt(pPtr + 28L, 0);

            this.pParamsDesc.setBuffer(preBuf);
            this.pDepthDesc.setImage(gbuffer.getDepth());
            this.pNormalDesc.setImage(gbuffer.getNormalMat());
            this.pInGiDesc.setImage(this.giDiffuseHalf);
            this.pOutGiPrefDesc.setImage(this.giPrefilteredHalf);
            this.prefilterPipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);

            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.giPrefilteredHalf);
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.DIFFUSE_GI);

        this.prevOriginSecX = this.pendingOriginSecX;
        this.prevOriginSecY = this.pendingOriginSecY;
        this.prevOriginSecZ = this.pendingOriginSecZ;
        this.prevDimensionMode = this.pendingDimensionMode;
        this.hasIrcHistory = true;
        this.frameCounter++;
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX, double camY, double camZ,
            float timeSec
    ) {
        if (!prepareParams(frameIndex, shadowMap, voxelWorld, lightGrid,
                invCurrMVP, currJitteredVP, camX, camY, camZ, timeSec)) {
            return;
        }

        try (MemoryStack stack = stackPush()) {
            // 1. In-place toroidal 128^3 3D Irradiance Cache update (compact 1/4 dispatch in steady state)
            GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.IRC_UPDATE);
            Renderer.pushDebugSection("Hybrid_IrcUpdate");

            VulkanImage.batchTransitionToComputeReadWrite(stack, cmd, this.ircVolume);
            dispatchIrcUpdate(cmd, frameIndex, shadowMap, voxelWorld, lightGrid);

            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.IRC_UPDATE);

            // Keep fragment visibility on ircVolume (TranslucentPassManager samples it in fragment).
            this.diffuseReadBatch[0] = this.ircVolume;
            this.diffuseWriteBatch[0] = this.giDiffuseHalf;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.diffuseReadBatch, this.diffuseWriteBatch, true);
        }

        // 2. Half-res Diffuse GI + Bilateral Prefilter
        dispatchDiffuseAndPrefilter(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, directIrradiance, blockIrradiance);
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX, double camY, double camZ,
            float timeSec,
            int dimMode,
            float nightVisionScale
    ) {
        long ptr = paramsBuf.getDataPtr();
        FloatBuffer fb = MemoryUtil.memFloatBuffer(ptr, 48);
        invCurrMVP.get(0, fb);
        currJitteredVP.get(16, fb);
        shadowMap.getShadowVPMatrix().get(32, fb);

        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();

        // offset 192: sunDirAndElev
        MemoryUtil.memPutFloat(ptr + 192L, sunDir.x);
        MemoryUtil.memPutFloat(ptr + 196L, sunDir.y);
        MemoryUtil.memPutFloat(ptr + 200L, sunDir.z);
        MemoryUtil.memPutFloat(ptr + 204L, shadowMap.getRawSunElevation());

        // offset 208: sunColorAndIntensity
        MemoryUtil.memPutFloat(ptr + 208L, sunColor.x);
        MemoryUtil.memPutFloat(ptr + 212L, sunColor.y);
        MemoryUtil.memPutFloat(ptr + 216L, sunColor.z);
        MemoryUtil.memPutFloat(ptr + 220L, shadowMap.getSunIntensity());

        // offset 224: voxelCamOffset (w = worldTimeSec)
        MemoryUtil.memPutFloat(ptr + 224L, (float) (camX - voxelWorld.getOriginBlockX()));
        MemoryUtil.memPutFloat(ptr + 228L, (float) (camY - voxelWorld.getOriginBlockY()));
        MemoryUtil.memPutFloat(ptr + 232L, (float) (camZ - voxelWorld.getOriginBlockZ()));
        MemoryUtil.memPutFloat(ptr + 236L, timeSec);

        // offset 240: lightGridCamOffset (w = activeLightCount)
        MemoryUtil.memPutFloat(ptr + 240L, (float) (camX - lightGrid.getGridOriginBlockX()));
        MemoryUtil.memPutFloat(ptr + 244L, (float) (camY - lightGrid.getGridOriginBlockY()));
        MemoryUtil.memPutFloat(ptr + 248L, (float) (camZ - lightGrid.getGridOriginBlockZ()));
        MemoryUtil.memPutFloat(ptr + 252L, (float) lightGrid.getActiveLightCount());

        // offset 256: worldPhase (mod-64 world coords for ripple locking; w = dimMode + nightVisionScale * 0.5)
        MemoryUtil.memPutFloat(ptr + 256L, (float) (camX - Math.floor(camX / 64.0) * 64.0));
        MemoryUtil.memPutFloat(ptr + 260L, (float) (camY - Math.floor(camY / 64.0) * 64.0));
        MemoryUtil.memPutFloat(ptr + 264L, (float) (camZ - Math.floor(camZ / 64.0) * 64.0));
        MemoryUtil.memPutFloat(ptr + 268L, (float) dimMode + Math.clamp(nightVisionScale, 0.0f, 1.0f) * 0.5f);

        // offset 272: voxelOriginMod + frameCounter
        MemoryUtil.memPutInt(ptr + 272L, voxelWorld.getOriginBlockX() & 127);
        MemoryUtil.memPutInt(ptr + 276L, voxelWorld.getOriginBlockY() & 127);
        MemoryUtil.memPutInt(ptr + 280L, voxelWorld.getOriginBlockZ() & 127);
        MemoryUtil.memPutInt(ptr + 284L, this.frameCounter);

        // offset 288: lightGridOriginCell + hasIrcHistory
        MemoryUtil.memPutInt(ptr + 288L, lightGrid.getGridOriginCellX());
        MemoryUtil.memPutInt(ptr + 292L, lightGrid.getGridOriginCellY());
        MemoryUtil.memPutInt(ptr + 296L, lightGrid.getGridOriginCellZ());
        MemoryUtil.memPutInt(ptr + 300L, this.hasIrcHistory ? 1 : 0);

        // offset 304: renderAndGiSize
        MemoryUtil.memPutInt(ptr + 304L, this.renderWidth);
        MemoryUtil.memPutInt(ptr + 308L, this.renderHeight);
        MemoryUtil.memPutInt(ptr + 312L, this.giWidth);
        MemoryUtil.memPutInt(ptr + 316L, this.giHeight);

        // offset 320: originSecDelta
        int dSecX = this.hasIrcHistory ? (voxelWorld.getOriginSecX() - this.prevOriginSecX) : 0;
        int dSecY = this.hasIrcHistory ? (voxelWorld.getOriginSecY() - this.prevOriginSecY) : 0;
        int dSecZ = this.hasIrcHistory ? (voxelWorld.getOriginSecZ() - this.prevOriginSecZ) : 0;
        MemoryUtil.memPutInt(ptr + 320L, dSecX);
        MemoryUtil.memPutInt(ptr + 324L, dSecY);
        MemoryUtil.memPutInt(ptr + 328L, dSecZ);
        MemoryUtil.memPutInt(ptr + 332L, HybridConfig.SHADOW_RESOLUTION);
    }

    private void freeScreenTargets() {
        if (this.giDiffuseHalf != null) {
            this.giDiffuseHalf.free();
            this.giDiffuseHalf = null;
        }
        if (this.giPrefilteredHalf != null) {
            this.giPrefilteredHalf.free();
            this.giPrefilteredHalf = null;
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
        if (this.prefilterParamsBuffers != null) {
            for (StorageBuffer buf : this.prefilterParamsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.prefilterParamsBuffers = null;
        }
    }

    public void cleanUp() {
        if (this.ircPipeline != null) {
            this.ircPipeline.cleanUp();
            this.ircPipeline = null;
        }
        if (this.diffusePipeline != null) {
            this.diffusePipeline.cleanUp();
            this.diffusePipeline = null;
        }
        if (this.prefilterPipeline != null) {
            this.prefilterPipeline.cleanUp();
            this.prefilterPipeline = null;
        }
        freeParamsBuffers();
        freeScreenTargets();
        if (this.ircVolume != null) {
            this.ircVolume.free();
            this.ircVolume = null;
        }
    }

    public VulkanImage getGiDiffuseHalf() {
        return this.giDiffuseHalf;
    }

    public VulkanImage getGiPrefilteredHalf() {
        return this.giPrefilteredHalf;
    }

    public VulkanImage getIrcReadImage() {
        return this.ircVolume;
    }

    public int getGiWidth() {
        return this.giWidth;
    }

    public int getGiHeight() {
        return this.giHeight;
    }
}
