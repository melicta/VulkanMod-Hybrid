package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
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
import org.lwjgl.vulkan.VkBufferMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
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
    // 3 mat4 (192) + 5 vec4 (80) + 4 ivec4 (64) + vec4 tlasCamOffset (16) = 352 bytes
    public static final int PARAMS_BYTES = 352;
    private static final int PREFILTER_PARAMS_BYTES = 32;

    private int renderWidth;
    private int renderHeight;
    private int giWidth;
    private int giHeight;

    private VulkanImage ircVolume;
    private VulkanImage giDiffuseHalf;
    private VulkanImage giPrefilteredHalf;

    private PerFrameParamBuffer paramsBuffers;
    private PerFrameParamBuffer prefilterParamsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private FrameLightingContext frameContext;

    private ComputePipeline ircPipeline;
    private StorageBufferDescriptor iParamsDesc;
    private StorageBufferDescriptor iLightsDesc;
    private StorageBufferDescriptor iLightGridDesc;
    private ImageDescriptor iVoxelOccDesc;
    private ImageDescriptor iVoxelAlbedoDesc;
    private ImageDescriptor iVoxelMaskDesc;
    private ImageDescriptor iShadowDesc;
    private ImageDescriptor iIoIrcDesc;
    private ImageDescriptor iSkyCloudEnvDesc;
    private ImageDescriptor iBeerShadowDesc;
    private StorageBufferDescriptor iAtmoParamsDesc;
    private AccelerationStructureDescriptor iTlasDesc;
    private StorageBufferDescriptor iSectionMetaDesc;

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
    private ImageDescriptor gSkyCloudEnvDesc;
    private ImageDescriptor gBeerShadowDesc;
    private StorageBufferDescriptor gAtmoParamsDesc;
    private AccelerationStructureDescriptor gTlasDesc;
    private StorageBufferDescriptor gSectionMetaDesc;
    private ImageDescriptor gBlockAtlasDesc;
    private StorageBufferDescriptor gSharcKeysDesc;
    private StorageBufferDescriptor gSharcResolvedDesc;
    private boolean pipelinesRtEnabled = false;
    private boolean pipelinesPosFetchEnabled = false;

    private ComputePipeline prefilterPipeline;
    private StorageBufferDescriptor pParamsDesc;
    private ImageDescriptor pDepthDesc;
    private ImageDescriptor pNormalDesc;
    private ImageDescriptor pInGiDesc;
    private ImageDescriptor pOutGiPrefDesc;

    private final VulkanImage[] prefilterReadBatch = new VulkanImage[1];
    private final VulkanImage[] prefilterWriteBatch = new VulkanImage[1];

    private StorageBuffer dummyAtmoParams;
    private boolean dummyAtmoParamsCleared = false;

    private int frameCounter = 0;
    private boolean hasIrcHistory = false;
    private int prevOriginSecX = 0;
    private int prevOriginSecY = 0;
    private int prevOriginSecZ = 0;
    private int prevDimensionMode = EnvironmentState.DIM_OVERWORLD;

    private int pendingOriginSecX = 0;
    private int pendingOriginSecY = 0;
    private int pendingOriginSecZ = 0;
    private int pendingDimensionMode = EnvironmentState.DIM_OVERWORLD;
    private boolean pendingIrcFullSweep = true;

    public void setFrameContext(FrameLightingContext ctx) {
        this.frameContext = ctx;
    }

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
        this.ircVolume = HybridResourceUtil.createComputeTarget3D(
                "Hybrid IrcVolume", IRC_DIM, IRC_DIM, IRC_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, false);
        this.hasIrcHistory = false;
    }

    private void createScreenTargets() {
        this.giDiffuseHalf = HybridResourceUtil.createComputeTarget2D(
                "Hybrid GiDiffuseHalf", this.giWidth, this.giHeight, VK_FORMAT_B10G11R11_UFLOAT_PACK32, true, true);

        this.giPrefilteredHalf = HybridResourceUtil.createComputeTarget2D(
                "Hybrid GiPrefilteredHalf", this.giWidth, this.giHeight, VK_FORMAT_B10G11R11_UFLOAT_PACK32, true, true);
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid GiParams", PARAMS_BYTES, framesNum);
        this.prefilterParamsBuffers = new PerFrameParamBuffer("Hybrid GiPrefilterParams", PREFILTER_PARAMS_BYTES, framesNum);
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
        this.iSkyCloudEnvDesc = new ImageDescriptor(10, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iBeerShadowDesc = new ImageDescriptor(11, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iAtmoParamsDesc = new StorageBufferDescriptor(12, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        buildIrcPipeline();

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
        this.gSkyCloudEnvDesc = new ImageDescriptor(20, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gBeerShadowDesc = new ImageDescriptor(21, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gAtmoParamsDesc = new StorageBufferDescriptor(22, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        buildDiffusePipeline();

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

    private void buildIrcPipeline() {
        this.ircPipeline = HybridResourceUtil.cleanUpPipeline(this.ircPipeline);
        boolean useRt = HybridConfig.isRtActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        this.pipelinesRtEnabled = useRt;
        this.pipelinesPosFetchEnabled = usePosFetch;

        ComputePipeline.Builder builder = ComputePipeline.builder("irc_update")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/irc_update.comp")
                .addStorageBuffer(this.iParamsDesc)
                .addStorageBuffer(this.iLightsDesc)
                .addStorageBuffer(this.iLightGridDesc)
                .addImageDescriptor(this.iVoxelOccDesc)
                .addImageDescriptor(this.iVoxelAlbedoDesc)
                .addImageDescriptor(this.iVoxelMaskDesc)
                .addImageDescriptor(this.iShadowDesc)
                .addImageDescriptor(this.iIoIrcDesc)
                .addImageDescriptor(this.iSkyCloudEnvDesc)
                .addImageDescriptor(this.iBeerShadowDesc)
                .addStorageBuffer(this.iAtmoParamsDesc);
        if (useRt) {
            this.iTlasDesc = new AccelerationStructureDescriptor(7, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            this.iSectionMetaDesc = new StorageBufferDescriptor(9, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addAccelerationStructure(this.iTlasDesc);
            builder.addStorageBuffer(this.iSectionMetaDesc);
            builder.setShaderDefines(Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0"
            ));
        } else {
            this.iTlasDesc = null;
            this.iSectionMetaDesc = null;
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "0", "HYBRID_RT_POSITION_FETCH", "0"));
        }
        this.ircPipeline = builder.build();
    }

    private void buildDiffusePipeline() {
        this.diffusePipeline = HybridResourceUtil.cleanUpPipeline(this.diffusePipeline);
        boolean useRt = HybridConfig.isRtActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();

        ComputePipeline.Builder builder = ComputePipeline.builder("diffuse_gi_dda")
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
                .addImageDescriptor(this.gSkyCloudEnvDesc)
                .addImageDescriptor(this.gBeerShadowDesc)
                .addStorageBuffer(this.gAtmoParamsDesc);
        if (useRt) {
            this.gTlasDesc = new AccelerationStructureDescriptor(15, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            this.gSectionMetaDesc = new StorageBufferDescriptor(16, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            this.gBlockAtlasDesc = new ImageDescriptor(17, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            this.gSharcKeysDesc = new StorageBufferDescriptor(18, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            this.gSharcResolvedDesc = new StorageBufferDescriptor(19, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addAccelerationStructure(this.gTlasDesc);
            builder.addStorageBuffer(this.gSectionMetaDesc);
            builder.addImageDescriptor(this.gBlockAtlasDesc);
            builder.addStorageBuffer(this.gSharcKeysDesc);
            builder.addStorageBuffer(this.gSharcResolvedDesc);
            builder.setShaderDefines(Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0"
            ));
        } else {
            this.gTlasDesc = null;
            this.gSectionMetaDesc = null;
            this.gBlockAtlasDesc = null;
            this.gSharcKeysDesc = null;
            this.gSharcResolvedDesc = null;
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "0", "HYBRID_RT_POSITION_FETCH", "0"));
        }
        this.diffusePipeline = builder.build();
    }

    public void rebuildPipelinesForRt() {
        boolean wantRt = HybridConfig.isRtActive();
        boolean wantPosFetch = wantRt && HybridConfig.useRtPositionFetch();
        if (this.pipelinesRtEnabled != wantRt || this.pipelinesPosFetchEnabled != wantPosFetch) {
            buildIrcPipeline();
            buildDiffusePipeline();
        }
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
        if (this.paramsBuffers != null && this.prefilterParamsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
            this.prefilterParamsBuffers.recreateForFrames(newFramesNum);
        } else {
            freeParamsBuffers();
            allocateParamsBuffers(newFramesNum);
        }
    }

    public void resetHistory() {
        this.hasIrcHistory = false;
        this.prevOriginSecX = 0;
        this.prevOriginSecY = 0;
        this.prevOriginSecZ = 0;
        this.prevDimensionMode = EnvironmentState.DIM_OVERWORLD;
        this.frameCounter = 0;
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX, double camY, double camZ,
            float timeSec
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        int dimMode;
        float nightVisionScale;
        if (this.frameContext != null) {
            dimMode = this.frameContext.dimMode;
            nightVisionScale = this.frameContext.nightVisionScale;
        } else {
            Minecraft mc = Minecraft.getInstance();
            dimMode = EnvironmentState.getDimensionMode(mc != null ? mc.level : null);
            nightVisionScale = EnvironmentState.getNightVisionScale(mc);
        }
        if (dimMode != this.prevDimensionMode) {
            this.hasIrcHistory = false;
        }

        writeParams(paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager,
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
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT
    ) {
        dispatchIrcUpdate(cmd, frameIndex, shadowMap, voxelWorld, lightGrid, rtManager, skyCloudEnvLUT, null, null);
    }

    public void dispatchIrcUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        StorageBuffer atmoBuf = resolveAtmoParams(cmd, atmosphereManager, frameIndex);
        VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                        ? atmosphereManager.getDummyWhiteBsm()
                        : shadowMap.getDepthImage());
        this.iParamsDesc.setBuffer(paramsBuf);
        this.iLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.iLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.iVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.iVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.iVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
        this.iShadowDesc.setImage(shadowMap.getDepthImage());
        this.iIoIrcDesc.setImage(this.ircVolume);
        this.iSkyCloudEnvDesc.setImage(skyCloudEnvLUT != null ? skyCloudEnvLUT : shadowMap.getDepthImage());
        this.iBeerShadowDesc.setImage(bsmImg);
        this.iAtmoParamsDesc.setBuffer(atmoBuf);
        if (this.iTlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.iTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }
        if (this.iSectionMetaDesc != null) {
            StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
            this.iSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : lightGrid.getLightGridBuffer());
        }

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
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance,
            VulkanImage skyCloudEnvLUT
    ) {
        dispatchDiffuseAndPrefilter(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, rtManager,
                sharcCache, directIrradiance, blockIrradiance, skyCloudEnvLUT, null, null);
    }

    public void dispatchDiffuseAndPrefilter(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        StorageBuffer preBuf = this.prefilterParamsBuffers != null ? this.prefilterParamsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || preBuf == null || gbuffer == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        StorageBuffer atmoBuf = resolveAtmoParams(cmd, atmosphereManager, frameIndex);
        VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                        ? atmosphereManager.getDummyWhiteBsm()
                        : shadowMap.getDepthImage());

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.DIFFUSE_GI);
        Renderer.pushDebugSection("Hybrid_DiffuseGI");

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
        this.gSkyCloudEnvDesc.setImage(skyCloudEnvLUT != null ? skyCloudEnvLUT : shadowMap.getDepthImage());
        this.gBeerShadowDesc.setImage(bsmImg);
        this.gAtmoParamsDesc.setBuffer(atmoBuf);
        if (this.gTlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.gTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }
        if (this.gSectionMetaDesc != null) {
            StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
            this.gSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : lightGrid.getLightGridBuffer());
        }
        if (this.gBlockAtlasDesc != null) {
            VulkanImage atlasImg = null;
            Minecraft mc = Minecraft.getInstance();
            if (mc != null && mc.getTextureManager() != null) {
                AbstractTexture atlasTex = mc.getTextureManager().getTexture(TextureAtlas.LOCATION_BLOCKS);
                if (atlasTex != null && atlasTex.getTextureView() != null
                        && atlasTex.getTextureView().texture() instanceof VkGpuTexture gpuTex) {
                    atlasImg = gpuTex.getVulkanImage();
                }
            }
            this.gBlockAtlasDesc.setImage(atlasImg != null ? atlasImg : gbuffer.getAlbedo());
        }
        if (this.gSharcKeysDesc != null && this.gSharcResolvedDesc != null && sharcCache != null) {
            this.gSharcKeysDesc.setBuffer(sharcCache.getKeysBufferForRead());
            this.gSharcResolvedDesc.setBuffer(sharcCache.getResolvedBufferForRead());
        }

        int giGx = HybridResourceUtil.divUp(this.giWidth, 8);
        int giGy = HybridResourceUtil.divUp(this.giHeight, 8);
        this.diffusePipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);

        try (MemoryStack stack = stackPush()) {
            this.prefilterReadBatch[0] = this.giDiffuseHalf;
            this.prefilterWriteBatch[0] = this.giPrefilteredHalf;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.prefilterReadBatch, this.prefilterWriteBatch);

            this.paramWriter.reset(preBuf)
                    .putIVec4(this.renderWidth, this.renderHeight, this.giWidth, this.giHeight)
                    .putIVec4(0, 0, this.frameCounter, 0)
                    .finish(PREFILTER_PARAMS_BYTES);

            this.pParamsDesc.setBuffer(preBuf);
            this.pDepthDesc.setImage(gbuffer.getDepth());
            this.pNormalDesc.setImage(gbuffer.getNormalMat());
            this.pInGiDesc.setImage(this.giDiffuseHalf);
            this.pOutGiPrefDesc.setImage(this.giPrefilteredHalf);
            this.prefilterPipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);

            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.prefilterWriteBatch);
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

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX, double camY, double camZ,
            float timeSec,
            int dimMode,
            float nightVisionScale
    ) {
        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        int dSecX = this.hasIrcHistory ? (voxelWorld.getOriginSecX() - this.prevOriginSecX) : 0;
        int dSecY = this.hasIrcHistory ? (voxelWorld.getOriginSecY() - this.prevOriginSecY) : 0;
        int dSecZ = this.hasIrcHistory ? (voxelWorld.getOriginSecZ() - this.prevOriginSecZ) : 0;

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP, offset 64: currJitteredVP, offset 128: shadowVP
                .putMat4(invCurrMVP)
                .putMat4(currJitteredVP)
                .putMat4(shadowMap.getShadowVPMatrix())
                // offset 192: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 208: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 224: voxelCamOffset (w = worldTimeSec)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        timeSec)
                // offset 240: lightGridCamOffset (w = activeLightCount)
                .putVec4(
                        (float) (camX - lightGrid.getGridOriginBlockX()),
                        (float) (camY - lightGrid.getGridOriginBlockY()),
                        (float) (camZ - lightGrid.getGridOriginBlockZ()),
                        (float) lightGrid.getActiveLightCount())
                // offset 256: worldPhase (mod-64 world coords for ripple locking; w = dimMode + nightVisionScale * 0.5)
                .putVec4(
                        (float) (camX - Math.floor(camX / 64.0) * 64.0),
                        (float) (camY - Math.floor(camY / 64.0) * 64.0),
                        (float) (camZ - Math.floor(camZ / 64.0) * 64.0),
                        (float) dimMode + Math.clamp(nightVisionScale, 0.0f, 1.0f) * 0.5f)
                // offset 272: voxelOriginMod + frameCounter
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        this.frameCounter)
                // offset 288: lightGridOriginCell + hasIrcHistory
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        this.hasIrcHistory ? 1 : 0)
                // offset 304: renderAndGiSize
                .putIVec4(this.renderWidth, this.renderHeight, this.giWidth, this.giHeight)
                // offset 320: originSecDelta
                .putIVec4(dSecX, dSecY, dSecZ, shadowMap.getResolution())
                // offset 336: tlasCamOffset (xyz = currCam - tlasAnchor, w = float(rtFlags))
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        rtManager != null ? (float) rtManager.getRtFlags() : 0.0f)
                .finish(PARAMS_BYTES);
    }

    private void freeScreenTargets() {
        this.giDiffuseHalf = HybridResourceUtil.freeImage(this.giDiffuseHalf);
        this.giPrefilteredHalf = HybridResourceUtil.freeImage(this.giPrefilteredHalf);
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        if (this.prefilterParamsBuffers != null) {
            this.prefilterParamsBuffers.free();
            this.prefilterParamsBuffers = null;
        }
    }

    private StorageBuffer resolveAtmoParams(VkCommandBuffer cmd, AtmosphereManager atmosphereManager, int frameIndex) {
        if (atmosphereManager != null) {
            StorageBuffer buf = atmosphereManager.getParamsBuffer(frameIndex);
            if (buf != null) {
                return buf;
            }
        }
        if (this.dummyAtmoParams == null) {
            this.dummyAtmoParams = new StorageBuffer(
                    "Hybrid GiDummyAtmoParams", AtmosphereManager.PARAMS_BYTES,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
            this.dummyAtmoParamsCleared = false;
        }
        if (!this.dummyAtmoParamsCleared && cmd != null) {
            vkCmdFillBuffer(cmd, this.dummyAtmoParams.getId(), 0L, VK_WHOLE_SIZE, 0);
            try (MemoryStack stack = stackPush()) {
                VkBufferMemoryBarrier2KHR.Buffer b = VkBufferMemoryBarrier2KHR.calloc(1, stack);
                b.get(0)
                        .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                        .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                        .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                        .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                        .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                        .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .buffer(this.dummyAtmoParams.getId())
                        .offset(0L)
                        .size(VK_WHOLE_SIZE);
                VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                        .pBufferMemoryBarriers(b);
                vkCmdPipelineBarrier2KHR(cmd, dep);
            }
            this.dummyAtmoParamsCleared = true;
        }
        return this.dummyAtmoParams;
    }

    public void cleanUp() {
        this.ircPipeline = HybridResourceUtil.cleanUpPipeline(this.ircPipeline);
        this.diffusePipeline = HybridResourceUtil.cleanUpPipeline(this.diffusePipeline);
        this.prefilterPipeline = HybridResourceUtil.cleanUpPipeline(this.prefilterPipeline);
        freeParamsBuffers();
        freeScreenTargets();
        this.ircVolume = HybridResourceUtil.freeImage(this.ircVolume);
        if (this.dummyAtmoParams != null) {
            this.dummyAtmoParams.scheduleFree();
            this.dummyAtmoParams = null;
        }
        this.dummyAtmoParamsCleared = false;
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
