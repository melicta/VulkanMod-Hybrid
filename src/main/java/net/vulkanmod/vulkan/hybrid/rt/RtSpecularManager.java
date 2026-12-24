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
import org.lwjgl.vulkan.VkBufferMemoryBarrier2KHR;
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
 * Architecture B half-resolution hybrid specular reflection pipeline:
 * <ul>
 *     <li>{@code hiz_build_p1.comp} / {@code hiz_build_p2.comp}: 7-mip min-depth Hi-Z pyramid (mips 0..3 / 4..6)</li>
 *     <li>{@code spec_tile_classify.comp}: active 8x8 tile list &amp; indirect dispatch args</li>
 *     <li>{@code rt_specular_half.comp}: Hi-Z SSR with hardware-RT or voxel DDA fallback</li>
 *     <li>{@code specular_denoise.comp}: temporally accumulates &amp; filters {@code specularRawHalf} with variance moments</li>
 * </ul>
 * Always maintains a 1x1 zeroed {@code dummyZero} fallback image in {@code SHADER_READ_ONLY_OPTIMAL}
 * so downstream {@code volumetric_composite.comp} keeps a fixed descriptor layout when disabled.
 */
public final class RtSpecularManager {

    // 3 mat4 (192) + 7 vec4 (112) + 4 ivec4 (64) + 1 vec4 (16) = 384 bytes (lockstep with HYBRID_SPECULAR_PARAMS_FIELDS)
    public static final int PARAMS_BYTES = 384;
    private static final int HIZ_MIP_COUNT = 7;

    private int renderWidth;
    private int renderHeight;
    private int halfWidth;
    private int halfHeight;
    private int hizWidth;
    private int hizHeight;
    private int tileCountX;
    private int tileCountY;
    private int tileCount;

    private VulkanImage hizDepth;
    private VulkanImage specularRawHalf;
    private final VulkanImage[] specularHistory = new VulkanImage[2];
    private final VulkanImage[] specularMoments = new VulkanImage[2];
    private VulkanImage dummyZero;
    private StorageBuffer specTileList;
    private StorageBuffer specTileFlags;
    private StorageBuffer specIndirectArgs;
    private StorageBuffer dummyAtmoParams;
    private boolean dummyAtmoParamsCleared = false;
    private boolean indirectArgsInitialized = false;

    private boolean dummyZeroCleared = false;
    private boolean pendingHistoryClear = true;
    private boolean preparedThisFrame = false;
    private int pendingWritePing = 0;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private ComputePipeline hizP1Pipeline;
    private StorageBufferDescriptor h1ParamsDesc;
    private ImageDescriptor h1DepthDesc;
    private ImageDescriptor h1OutMip0Desc;
    private ImageDescriptor h1OutMip1Desc;
    private ImageDescriptor h1OutMip2Desc;
    private ImageDescriptor h1OutMip3Desc;

    private ComputePipeline hizP2Pipeline;
    private StorageBufferDescriptor h2ParamsDesc;
    private ImageDescriptor h2InMip3Desc;
    private ImageDescriptor h2OutMip4Desc;
    private ImageDescriptor h2OutMip5Desc;
    private ImageDescriptor h2OutMip6Desc;

    private ComputePipeline tileClassifyPipeline;
    private StorageBufferDescriptor tcParamsDesc;
    private ImageDescriptor tcDepthDesc;
    private ImageDescriptor tcNormalDesc;
    private ImageDescriptor tcAlbedoDesc;
    private ImageDescriptor tcVoxelOccDesc;
    private StorageBufferDescriptor tcTileListDesc;
    private StorageBufferDescriptor tcTileFlagsDesc;
    private StorageBufferDescriptor tcIndirectArgsDesc;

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
    private ImageDescriptor tSkyCloudEnvDesc;
    private ImageDescriptor tVoxelOccDesc;
    private ImageDescriptor tVoxelAlbedoDesc;
    private ImageDescriptor tIrcDesc;
    private ImageDescriptor tOutSpecRawDesc;
    private ImageDescriptor tHizDepthDesc;
    private ImageDescriptor tVoxelSupermaskDesc;
    private StorageBufferDescriptor tTileListDesc;
    private AccelerationStructureDescriptor tTlasDesc;
    private StorageBufferDescriptor tSectionMetaDesc;
    private ImageDescriptor tBlockAtlasDesc;
    private StorageBufferDescriptor tSharcKeysDesc;
    private StorageBufferDescriptor tSharcResolvedDesc;
    private ImageDescriptor tBeerShadowDesc;
    private StorageBufferDescriptor tAtmoParamsDesc;

    private ComputePipeline denoisePipeline;
    private StorageBufferDescriptor dParamsDesc;
    private ImageDescriptor dDepthDesc;
    private ImageDescriptor dNormalDesc;
    private ImageDescriptor dPrevNormalDesc;
    private ImageDescriptor dMotionDesc;
    private ImageDescriptor dInSpecRawDesc;
    private ImageDescriptor dInSpecHistDesc;
    private ImageDescriptor dOutSpecHistDesc;
    private ImageDescriptor dInSpecMomentsDesc;
    private ImageDescriptor dOutSpecMomentsDesc;
    private StorageBufferDescriptor dTileFlagsDesc;
    private ImageDescriptor dPrevDistDesc;

    private final VulkanImage[] traceWriteBatch = new VulkanImage[1];
    private final VulkanImage[] denoiseReadBatch = new VulkanImage[3];
    private final VulkanImage[] denoiseWriteBatch = new VulkanImage[2];
    private final VulkanImage[] finalReadBatch = new VulkanImage[2];
    private final VulkanImage[] clearReadBatch = new VulkanImage[4];
    private final VulkanImage[] dummyClearBatch = new VulkanImage[1];

    private boolean pipelinesActive = false;
    private boolean pipelinesUseRt = false;
    private boolean pipelinesPosFetch = false;
    private int histPing = 0;
    private int lastOutputPing = 0;
    private boolean hasHistory = false;
    private int prevDimMode = EnvironmentState.DIM_OVERWORLD;
    private int frameCounter = 0;

    public void init(int renderW, int renderH, int framesNum) {
        updateDimensions(renderW, renderH);
        this.dummyZero = createClearableTarget("Hybrid SpecDummyZero", 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        this.dummyZeroCleared = false;
        this.dummyAtmoParams = new StorageBuffer(
                "Hybrid SpecDummyAtmoParams", AtmosphereManager.PARAMS_BYTES,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.dummyAtmoParamsCleared = false;

        createHalfTargets();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid SpecularParams", PARAMS_BYTES, framesNum);
        initDescriptors();

        if (HybridConfig.isSpecularPassActive()) {
            buildPipelines();
        }
    }

    private void updateDimensions(int renderW, int renderH) {
        this.renderWidth = Math.max(1, renderW);
        this.renderHeight = Math.max(1, renderH);
        this.halfWidth = Math.max(1, this.renderWidth / 2);
        this.halfHeight = Math.max(1, this.renderHeight / 2);
        this.hizWidth = HybridResourceUtil.divUp(this.halfWidth, 64) * 64;
        this.hizHeight = HybridResourceUtil.divUp(this.halfHeight, 64) * 64;
        this.tileCountX = HybridResourceUtil.divUp(this.halfWidth, 8);
        this.tileCountY = HybridResourceUtil.divUp(this.halfHeight, 8);
        this.tileCount = this.tileCountX * this.tileCountY;
    }

    private void createHalfTargets() {
        this.hizDepth = VulkanImage.builder(this.hizWidth, this.hizHeight)
                .setName("Hybrid SpecHiZDepth")
                .setFormat(VK_FORMAT_R32_SFLOAT)
                .setMipLevels(HIZ_MIP_COUNT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
        this.specularRawHalf = HybridResourceUtil.createComputeTarget2D(
                "Hybrid SpecRawHalf", this.halfWidth, this.halfHeight, VK_FORMAT_R16G16B16A16_SFLOAT, false, true);
        for (int i = 0; i < 2; i++) {
            this.specularHistory[i] = createClearableTarget(
                    "Hybrid SpecHistory_" + i, this.halfWidth, this.halfHeight, VK_FORMAT_R16G16B16A16_SFLOAT, true);
            this.specularMoments[i] = createClearableTarget(
                    "Hybrid SpecMoments_" + i, this.halfWidth, this.halfHeight, VK_FORMAT_R16G16_SFLOAT, true);
        }
        long tileBytes = (long) Math.max(1, this.tileCount) * Integer.BYTES;
        this.specTileList = new StorageBuffer("Hybrid SpecTileList", tileBytes, MemoryTypes.GPU_MEM);
        this.specTileFlags = new StorageBuffer("Hybrid SpecTileFlags", tileBytes, MemoryTypes.GPU_MEM);
        this.specIndirectArgs = new StorageBuffer(
                "Hybrid SpecIndirectArgs", 16L,
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                MemoryTypes.GPU_MEM);
        this.indirectArgsInitialized = false;

        this.histPing = 0;
        this.lastOutputPing = 0;
        this.hasHistory = false;
        this.pendingHistoryClear = true;
        this.preparedThisFrame = false;
    }

    private static VulkanImage createClearableTarget(String name, int width, int height, int format, boolean linear) {
        return VulkanImage.builder(Math.max(1, width), Math.max(1, height))
                .setName(name)
                .setFormat(format)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(linear)
                .setClamp(true)
                .createVulkanImage();
    }

    private static ImageDescriptor createStorageMipDescriptor(int binding, String name, int mipLevel) {
        ImageDescriptor desc = new ImageDescriptor(binding, "image2D", name, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        desc.setMipLevel(mipLevel);
        return desc;
    }

    private void initDescriptors() {
        this.h1ParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.h1DepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.h1OutMip0Desc = createStorageMipDescriptor(2, "outMip0", 0);
        this.h1OutMip1Desc = createStorageMipDescriptor(3, "outMip1", 1);
        this.h1OutMip2Desc = createStorageMipDescriptor(4, "outMip2", 2);
        this.h1OutMip3Desc = createStorageMipDescriptor(5, "outMip3", 3);

        this.h2ParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.h2InMip3Desc = createStorageMipDescriptor(1, "inMip3", 3);
        this.h2OutMip4Desc = createStorageMipDescriptor(2, "outMip4", 4);
        this.h2OutMip5Desc = createStorageMipDescriptor(3, "outMip5", 5);
        this.h2OutMip6Desc = createStorageMipDescriptor(4, "outMip6", 6);

        this.tcParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tcDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tcNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tcAlbedoDesc = new ImageDescriptor(3, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tcVoxelOccDesc = new ImageDescriptor(4, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tcTileListDesc = new StorageBufferDescriptor(5, "SpecTileListBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tcTileFlagsDesc = new StorageBufferDescriptor(6, "SpecTileFlagsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tcIndirectArgsDesc = new StorageBufferDescriptor(7, "SpecIndirectArgsBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.tParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tAlbedoDesc = new ImageDescriptor(5, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tEmissiveDesc = new ImageDescriptor(6, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tSunIrrDesc = new ImageDescriptor(7, "sampler2D", "sunIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tDenoisedIrrDesc = new ImageDescriptor(8, "sampler2D", "denoisedIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tSkyCloudEnvDesc = new ImageDescriptor(9, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tVoxelOccDesc = new ImageDescriptor(10, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tVoxelAlbedoDesc = new ImageDescriptor(11, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tIrcDesc = new ImageDescriptor(12, "sampler3D", "inIrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tOutSpecRawDesc = new ImageDescriptor(13, "image2D", "outSpecRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tHizDepthDesc = new ImageDescriptor(14, "sampler2D", "hizDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tVoxelSupermaskDesc = new ImageDescriptor(15, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tTileListDesc = new StorageBufferDescriptor(16, "SpecTileListBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tTlasDesc = new AccelerationStructureDescriptor(17, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tSectionMetaDesc = new StorageBufferDescriptor(18, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tBlockAtlasDesc = new ImageDescriptor(19, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tSharcKeysDesc = new StorageBufferDescriptor(20, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tSharcResolvedDesc = new StorageBufferDescriptor(21, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tBeerShadowDesc = new ImageDescriptor(22, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tAtmoParamsDesc = new StorageBufferDescriptor(23, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);

        this.dParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dPrevNormalDesc = new ImageDescriptor(3, "sampler2D", "prevNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dMotionDesc = new ImageDescriptor(4, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dInSpecRawDesc = new ImageDescriptor(5, "sampler2D", "inSpecRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dInSpecHistDesc = new ImageDescriptor(6, "sampler2D", "inSpecHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutSpecHistDesc = new ImageDescriptor(7, "image2D", "outSpecHistory", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dInSpecMomentsDesc = new ImageDescriptor(8, "sampler2D", "inSpecMoments", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutSpecMomentsDesc = new ImageDescriptor(9, "image2D", "outSpecMoments", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dTileFlagsDesc = new StorageBufferDescriptor(10, "SpecTileFlagsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dPrevDistDesc = new ImageDescriptor(11, "sampler2D", "prevDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    }

    private void buildPipelines() {
        cleanUpAllPipelines();

        boolean useRt = HybridConfig.isRtSpecularActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        this.pipelinesActive = true;
        this.pipelinesUseRt = useRt;
        this.pipelinesPosFetch = usePosFetch;

        this.hizP1Pipeline = ComputePipeline.builder("hiz_build_p1")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/hiz_build_p1.comp")
                .addStorageBuffer(this.h1ParamsDesc)
                .addImageDescriptor(this.h1DepthDesc)
                .addImageDescriptor(this.h1OutMip0Desc)
                .addImageDescriptor(this.h1OutMip1Desc)
                .addImageDescriptor(this.h1OutMip2Desc)
                .addImageDescriptor(this.h1OutMip3Desc)
                .build();

        this.hizP2Pipeline = ComputePipeline.builder("hiz_build_p2")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/hiz_build_p2.comp")
                .addStorageBuffer(this.h2ParamsDesc)
                .addImageDescriptor(this.h2InMip3Desc)
                .addImageDescriptor(this.h2OutMip4Desc)
                .addImageDescriptor(this.h2OutMip5Desc)
                .addImageDescriptor(this.h2OutMip6Desc)
                .build();

        this.tileClassifyPipeline = ComputePipeline.builder("spec_tile_classify")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/spec_tile_classify.comp")
                .addStorageBuffer(this.tcParamsDesc)
                .addImageDescriptor(this.tcDepthDesc)
                .addImageDescriptor(this.tcNormalDesc)
                .addImageDescriptor(this.tcAlbedoDesc)
                .addImageDescriptor(this.tcVoxelOccDesc)
                .addStorageBuffer(this.tcTileListDesc)
                .addStorageBuffer(this.tcTileFlagsDesc)
                .addStorageBuffer(this.tcIndirectArgsDesc)
                .build();

        ComputePipeline.Builder traceBuilder = ComputePipeline.builder("rt_specular_half")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/rt_specular_half.comp")
                .setShaderDefines(useRt
                        ? Map.of(
                                "HYBRID_USE_RT", "1",
                                "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0")
                        : Map.of("HYBRID_USE_RT", "0"))
                .addStorageBuffer(this.tParamsDesc)
                .addStorageBuffer(this.tLightsDesc)
                .addStorageBuffer(this.tLightGridDesc)
                .addImageDescriptor(this.tDepthDesc)
                .addImageDescriptor(this.tNormalDesc)
                .addImageDescriptor(this.tAlbedoDesc)
                .addImageDescriptor(this.tEmissiveDesc)
                .addImageDescriptor(this.tSunIrrDesc)
                .addImageDescriptor(this.tDenoisedIrrDesc)
                .addImageDescriptor(this.tSkyCloudEnvDesc)
                .addImageDescriptor(this.tVoxelOccDesc)
                .addImageDescriptor(this.tVoxelAlbedoDesc)
                .addImageDescriptor(this.tIrcDesc)
                .addImageDescriptor(this.tOutSpecRawDesc)
                .addImageDescriptor(this.tHizDepthDesc)
                .addImageDescriptor(this.tVoxelSupermaskDesc)
                .addStorageBuffer(this.tTileListDesc)
                .addImageDescriptor(this.tBeerShadowDesc)
                .addStorageBuffer(this.tAtmoParamsDesc);

        if (useRt) {
            traceBuilder
                    .addAccelerationStructure(this.tTlasDesc)
                    .addStorageBuffer(this.tSectionMetaDesc)
                    .addImageDescriptor(this.tBlockAtlasDesc)
                    .addStorageBuffer(this.tSharcKeysDesc)
                    .addStorageBuffer(this.tSharcResolvedDesc);
        }
        this.tracePipeline = traceBuilder.build();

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
                .addImageDescriptor(this.dInSpecMomentsDesc)
                .addImageDescriptor(this.dOutSpecMomentsDesc)
                .addStorageBuffer(this.dTileFlagsDesc)
                .addImageDescriptor(this.dPrevDistDesc)
                .build();
    }

    private void cleanUpAllPipelines() {
        this.hizP1Pipeline = HybridResourceUtil.cleanUpPipeline(this.hizP1Pipeline);
        this.hizP2Pipeline = HybridResourceUtil.cleanUpPipeline(this.hizP2Pipeline);
        this.tileClassifyPipeline = HybridResourceUtil.cleanUpPipeline(this.tileClassifyPipeline);
        this.tracePipeline = HybridResourceUtil.cleanUpPipeline(this.tracePipeline);
        this.denoisePipeline = HybridResourceUtil.cleanUpPipeline(this.denoisePipeline);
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
        if (!HybridConfig.isSpecularPassActive()) {
            if (this.pipelinesActive) {
                cleanUpAllPipelines();
                this.pipelinesActive = false;
                this.pipelinesUseRt = false;
                this.pipelinesPosFetch = false;
                resetHistory();
            }
            return;
        }
        boolean wantUseRt = HybridConfig.isRtSpecularActive();
        boolean wantPosFetch = wantUseRt && HybridConfig.useRtPositionFetch();
        if (!this.pipelinesActive || this.pipelinesUseRt != wantUseRt || this.pipelinesPosFetch != wantPosFetch) {
            buildPipelines();
            resetHistory();
        }
    }

    public void resetHistory() {
        this.histPing = 0;
        this.lastOutputPing = 0;
        this.hasHistory = false;
        this.pendingHistoryClear = true;
        this.preparedThisFrame = false;
        this.frameCounter = 0;
    }

    public boolean isActive() {
        return this.pipelinesActive && HybridConfig.isSpecularPassActive();
    }

    public VulkanImage getHizDepth() {
        return this.hizDepth;
    }

    public VulkanImage getDenoisedSpecular() {
        if (!isActive() || !this.hasHistory) {
            return this.dummyZero;
        }
        return this.specularHistory[this.lastOutputPing];
    }

    public void ensureDummyZeroCleared(VkCommandBuffer cmd) {
        if (cmd == null) {
            return;
        }
        boolean clearDummyZero = !this.dummyZeroCleared && this.dummyZero != null;
        boolean clearDummyAtmo = !this.dummyAtmoParamsCleared && this.dummyAtmoParams != null;
        if (!clearDummyZero && !clearDummyAtmo) {
            return;
        }
        try (MemoryStack stack = stackPush()) {
            if (clearDummyZero) {
                this.dummyClearBatch[0] = this.dummyZero;
                clearImagesToZero(cmd, stack, this.dummyClearBatch);
                VulkanImage.batchTransitionToShaderRead(stack, cmd, this.dummyClearBatch);
                this.dummyZeroCleared = true;
            }
            if (clearDummyAtmo) {
                vkCmdFillBuffer(cmd, this.dummyAtmoParams.getId(), 0L, VK_WHOLE_SIZE, 0);
                RtBufferUtil.barrierTransferToComputeBuffer(stack, cmd);
                this.dummyAtmoParamsCleared = true;
            }
        }
    }

    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            FrameLightingContext ctx,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX,
            double camY,
            double camZ,
            float timeSec,
            float jitterDeltaX,
            float jitterDeltaY,
            boolean cameraCut
    ) {
        this.preparedThisFrame = false;
        if (cmd == null) {
            return false;
        }

        ensureDummyZeroCleared(cmd);

        if (!isActive()
                || this.hizP1Pipeline == null || this.hizP2Pipeline == null
                || this.tileClassifyPipeline == null || this.tracePipeline == null
                || this.denoisePipeline == null || this.paramsBuffers == null
                || this.hizDepth == null || this.specTileList == null
                || this.specTileFlags == null || this.specIndirectArgs == null
                || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }

        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return false;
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
        this.pendingWritePing = this.histPing;

        writeParams(
                paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager,
                invCurrMVP, currJitteredVP, prevUnjitteredVP, cameraDelta,
                camX, camY, camZ, timeSec,
                rainWetness, dimMode, validHistory, isUnderwater,
                jitterDeltaX, jitterDeltaY, hasSkyLight, nightVision
        );

        this.preparedThisFrame = true;
        return true;
    }

    public void recordPreWindowAFill(VkCommandBuffer cmd) {
        if (cmd == null || this.specIndirectArgs == null) {
            return;
        }
        if (this.indirectArgsInitialized) {
            try (MemoryStack stack = stackPush()) {
                VkBufferMemoryBarrier2KHR.Buffer b = VkBufferMemoryBarrier2KHR.calloc(1, stack);
                b.get(0)
                        .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                        .srcStageMask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                        .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                        .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                        .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                        .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .buffer(this.specIndirectArgs.getId())
                        .offset(0L)
                        .size(VK_WHOLE_SIZE);
                VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                        .pBufferMemoryBarriers(b);
                vkCmdPipelineBarrier2KHR(cmd, dep);
            }
        } else {
            vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 4L, 8L, 1);
            vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 12L, 4L, 0);
            this.indirectArgsInitialized = true;
        }
        vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 0L, 4L, 0);
    }

    public void recordWindowAPreBarrier(MemoryStack stack, VkCommandBuffer cmd) {
        if (cmd == null || this.specIndirectArgs == null || this.specTileList == null || this.specTileFlags == null) {
            return;
        }
        VkBufferMemoryBarrier2KHR.Buffer barriers = VkBufferMemoryBarrier2KHR.calloc(3, stack);
        barriers.get(0)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specIndirectArgs.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        barriers.get(1)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specTileList.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        barriers.get(2)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specTileFlags.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pBufferMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, dep);
    }

    public void dispatchWindowAPrep(VkCommandBuffer cmd, int frameIndex, MrtGbuffer gbuffer, VoxelWorldManager voxelWorld) {
        if (!this.preparedThisFrame || cmd == null || this.paramsBuffers == null
                || this.hizP1Pipeline == null || this.tileClassifyPipeline == null
                || gbuffer == null || voxelWorld == null || this.hizDepth == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }

        // 1. Hi-Z build pass 1 (mips 0..3)
        this.h1ParamsDesc.setBuffer(paramsBuf);
        this.h1DepthDesc.setImage(gbuffer.getDepth());
        this.h1OutMip0Desc.setImage(this.hizDepth);
        this.h1OutMip1Desc.setImage(this.hizDepth);
        this.h1OutMip2Desc.setImage(this.hizDepth);
        this.h1OutMip3Desc.setImage(this.hizDepth);
        this.hizP1Pipeline.dispatch(cmd, frameIndex, this.hizWidth / 8, this.hizHeight / 8, 1);

        // 2. Specular active tile classification + indirect dispatch args
        this.tcParamsDesc.setBuffer(paramsBuf);
        this.tcDepthDesc.setImage(gbuffer.getDepth());
        this.tcNormalDesc.setImage(gbuffer.getNormalMat());
        this.tcAlbedoDesc.setImage(gbuffer.getAlbedo());
        this.tcVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.tcTileListDesc.setBuffer(this.specTileList);
        this.tcTileFlagsDesc.setBuffer(this.specTileFlags);
        this.tcIndirectArgsDesc.setBuffer(this.specIndirectArgs);
        this.tileClassifyPipeline.dispatch(cmd, frameIndex, this.tileCountX, this.tileCountY, 1);
    }

    public void dispatchWindowBPrep(VkCommandBuffer cmd, int frameIndex) {
        if (!this.preparedThisFrame || cmd == null || this.paramsBuffers == null
                || this.hizP2Pipeline == null || this.hizDepth == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }

        // Hi-Z build pass 2 (read mip 3, write mips 4..6)
        this.h2ParamsDesc.setBuffer(paramsBuf);
        this.h2InMip3Desc.setImage(this.hizDepth);
        this.h2OutMip4Desc.setImage(this.hizDepth);
        this.h2OutMip5Desc.setImage(this.hizDepth);
        this.h2OutMip6Desc.setImage(this.hizDepth);
        this.hizP2Pipeline.dispatch(cmd, frameIndex, this.hizWidth / 64, this.hizHeight / 64, 1);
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
            VulkanImage skyCloudEnvLUT
    ) {
        render(cmd, frameIndex, gbuffer, directLight, svgf, shadowMap, voxelWorld, lightGrid,
                gi, rtManager, sharcCache, skyCloudEnvLUT, null, null);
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
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        if (!isActive() || !this.preparedThisFrame) {
            this.preparedThisFrame = false;
            return;
        }
        if (cmd == null || this.tracePipeline == null || this.denoisePipeline == null || this.paramsBuffers == null
                || gbuffer == null || directLight == null || svgf == null || shadowMap == null
                || voxelWorld == null || lightGrid == null || gi == null
                || this.hizDepth == null || this.specTileList == null
                || this.specTileFlags == null || this.specIndirectArgs == null) {
            this.preparedThisFrame = false;
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            this.preparedThisFrame = false;
            return;
        }

        int writePing = this.pendingWritePing;
        int readPing = 1 - writePing;

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.RT_SPECULAR);
        Renderer.pushDebugSection("Hybrid_RtSpecular");
        try (MemoryStack stack = stackPush()) {
            if (this.pendingHistoryClear) {
                this.clearReadBatch[0] = this.specularHistory[0];
                this.clearReadBatch[1] = this.specularHistory[1];
                this.clearReadBatch[2] = this.specularMoments[0];
                this.clearReadBatch[3] = this.specularMoments[1];
                clearImagesToZero(cmd, stack, this.clearReadBatch);
                VulkanImage.batchTransitionToShaderRead(stack, cmd, this.clearReadBatch);
                this.pendingHistoryClear = false;
            }

            // 1. Pre-trace barrier: specularRawHalf -> GENERAL, and Window A tile/indirect buffers -> read
            this.traceWriteBatch[0] = this.specularRawHalf;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.traceWriteBatch);

            VkBufferMemoryBarrier2KHR.Buffer bufBarriers = VkBufferMemoryBarrier2KHR.calloc(3, stack);
            bufBarriers.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.specIndirectArgs.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            bufBarriers.get(1)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.specTileList.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            bufBarriers.get(2)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.specTileFlags.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            VkDependencyInfoKHR bufDep = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pBufferMemoryBarriers(bufBarriers);
            vkCmdPipelineBarrier2KHR(cmd, bufDep);

            // 2. Half-res hybrid specular trace (indirect dispatch over active 8x8 tiles)
            this.tParamsDesc.setBuffer(paramsBuf);
            this.tLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
            this.tLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
            this.tDepthDesc.setImage(gbuffer.getDepth());
            this.tNormalDesc.setImage(gbuffer.getNormalMat());
            this.tAlbedoDesc.setImage(gbuffer.getAlbedo());
            this.tEmissiveDesc.setImage(gbuffer.getEmissive());
            this.tSunIrrDesc.setImage(directLight.getSunIrradiance());
            this.tDenoisedIrrDesc.setImage(svgf.getDenoisedIrradiance());
            this.tSkyCloudEnvDesc.setImage(skyCloudEnvLUT != null ? skyCloudEnvLUT : this.dummyZero);
            this.tVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
            this.tVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
            this.tIrcDesc.setImage(gi.getIrcReadImage());
            this.tOutSpecRawDesc.setImage(this.specularRawHalf);
            this.tHizDepthDesc.setImage(this.hizDepth);
            this.tVoxelSupermaskDesc.setImage(voxelWorld.getVoxelSupermask());
            this.tTileListDesc.setBuffer(this.specTileList);
            StorageBuffer atmoBuf = (atmosphereManager != null && atmosphereManager.getParamsBuffer(frameIndex) != null)
                    ? atmosphereManager.getParamsBuffer(frameIndex)
                    : this.dummyAtmoParams;
            VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                    : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                            ? atmosphereManager.getDummyWhiteBsm()
                            : this.dummyZero);
            this.tBeerShadowDesc.setImage(bsmImg);
            this.tAtmoParamsDesc.setBuffer(atmoBuf);

            if (this.pipelinesUseRt) {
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
            }

            this.tracePipeline.dispatchIndirect(cmd, frameIndex, this.specIndirectArgs.getId(), 0L);

            // 3. Temporal + spatial specular denoise with moments
            this.denoiseReadBatch[0] = this.specularRawHalf;
            this.denoiseReadBatch[1] = this.specularHistory[readPing];
            this.denoiseReadBatch[2] = this.specularMoments[readPing];
            this.denoiseWriteBatch[0] = this.specularHistory[writePing];
            this.denoiseWriteBatch[1] = this.specularMoments[writePing];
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
            this.dInSpecMomentsDesc.setImage(this.specularMoments[readPing]);
            this.dOutSpecMomentsDesc.setImage(this.specularMoments[writePing]);
            this.dTileFlagsDesc.setBuffer(this.specTileFlags);
            VulkanImage prevDist = directLight.getPrevDistHistory();
            VulkanImage currDist = directLight.getCurrDistHistory();
            this.dPrevDistDesc.setImage(prevDist != null ? prevDist : (currDist != null ? currDist : this.dummyZero));

            this.denoisePipeline.dispatch(cmd, frameIndex, this.tileCountX, this.tileCountY, 1);

            this.finalReadBatch[0] = this.specularHistory[writePing];
            this.finalReadBatch[1] = this.specularMoments[writePing];
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.finalReadBatch);
        } finally {
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.RT_SPECULAR);
            this.preparedThisFrame = false;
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
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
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

        int packedTileCounts = (this.tileCountX & 0xFFFF) | ((this.tileCountY & 0xFFFF) << 16);
        float dx = cameraDelta != null ? cameraDelta.x : 0.0f;
        float dy = cameraDelta != null ? cameraDelta.y : 0.0f;
        float dz = cameraDelta != null ? cameraDelta.z : 0.0f;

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
                // offset 288: prevUnjitteredVP
                .putMat4(prevUnjitteredVP)
                // offset 352: hizSizeAndFlags (hizW, hizH, mipCount, tileCountX | (tileCountY << 16))
                .putIVec4(this.hizWidth, this.hizHeight, HIZ_MIP_COUNT, packedTileCounts)
                // offset 368: cameraDeltaAndPad (.xyz = cameraDelta, .w = 1.0 indirect tile list active)
                .putVec4(dx, dy, dz, 1.0f)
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
        this.hizDepth = HybridResourceUtil.freeImage(this.hizDepth);
        this.specularRawHalf = HybridResourceUtil.freeImage(this.specularRawHalf);
        for (int i = 0; i < 2; i++) {
            this.specularHistory[i] = HybridResourceUtil.freeImage(this.specularHistory[i]);
            this.specularMoments[i] = HybridResourceUtil.freeImage(this.specularMoments[i]);
        }
        if (this.specTileList != null) {
            this.specTileList.scheduleFree();
            this.specTileList = null;
        }
        if (this.specTileFlags != null) {
            this.specTileFlags.scheduleFree();
            this.specTileFlags = null;
        }
        if (this.specIndirectArgs != null) {
            this.specIndirectArgs.scheduleFree();
            this.specIndirectArgs = null;
        }
        this.indirectArgsInitialized = false;
        this.preparedThisFrame = false;
    }

    public void cleanUp() {
        cleanUpAllPipelines();
        this.pipelinesActive = false;
        this.pipelinesUseRt = false;
        this.pipelinesPosFetch = false;
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        freeHalfTargets();
        this.dummyZero = HybridResourceUtil.freeImage(this.dummyZero);
        this.dummyZeroCleared = false;
        if (this.dummyAtmoParams != null) {
            this.dummyAtmoParams.scheduleFree();
            this.dummyAtmoParams = null;
        }
        this.dummyAtmoParamsCleared = false;
    }
}
