package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.TextureManager;
import net.vulkanmod.Initializer;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.render.shader.PipelineConfigs;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.Uniforms;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.MappedBuffer;

import java.util.List;
import java.util.Map;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageCopy;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdBeginRenderingKHR;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdEndRenderingKHR;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Forward-lit translucent terrain pass executed at render resolution on {@code hdrColor}
 * after opaque + volumetric lighting, handling water absorption/refraction/caustics,
 * stained glass colored transmission, ice/slime/honey gels, and Nether portals.
 */
public class TranslucentPassManager {

    private static final MappedBuffer sunDir4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer camTime4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer renderSize4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer envFog4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer envMeta4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer blockFog4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer tlasOffset4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer rainRipple4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer cloudShadowVPBuffer = new MappedBuffer(16 * Float.BYTES);
    private static final MappedBuffer cloudShadowBoundsBuffer = new MappedBuffer(4 * Float.BYTES);
    private final Matrix4f cloudShadowVP = new Matrix4f();
    private float cloudShadowOriginX = 0.0f;
    private float cloudShadowOriginZ = 0.0f;
    private float cloudShadowHalfExtent = 0.0f;
    private boolean cloudShadowActive = false;
    private final float[] envFogRgbScratch = new float[3];
    private final VulkanImage[] sampledBarrierBatch = new VulkanImage[13];
    private FrameLightingContext frameContext;

    private int width;
    private int height;

    private VulkanImage hdrOpaqueBg;
    private GraphicsPipeline translucentPipeline;
    private StorageBufferDescriptor lightsDesc;
    private StorageBufferDescriptor lightGridDesc;
    private StorageBufferDescriptor sectionMetaDesc;
    private StorageBufferDescriptor rippleGridDesc;
    private AccelerationStructureDescriptor tlasDesc;
    private boolean pipelineRtEnabled = false;
    private boolean pipelinePosFetchEnabled = false;
    private long translucentAtlasSampler = 0L;
    private boolean warnedNoDualSrc = false;

    public void setFrameContext(FrameLightingContext ctx) {
        this.frameContext = ctx;
    }

    public static void registerUniforms() {
        Uniforms.vec4f_uniformMap.put("TranslucentSunDir4", () -> sunDir4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentCamTime4", () -> camTime4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentRenderSize4", () -> renderSize4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentEnvFog4", () -> envFog4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentEnvMeta4", () -> envMeta4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentBlockFog4", () -> blockFog4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentTlasOffset4", () -> tlasOffset4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentRainRipple4", () -> rainRipple4Buffer);
        new Matrix4f().getToAddress(cloudShadowVPBuffer.ptr);
        putVec4(cloudShadowBoundsBuffer, 0.0f, 0.0f, 0.0f, 0.0f);
        Uniforms.mat4f_uniformMap.put("CloudShadowVP", () -> cloudShadowVPBuffer);
        Uniforms.vec4f_uniformMap.put("CloudShadowBounds", () -> cloudShadowBoundsBuffer);
    }

    public void init(int renderWidth, int renderHeight) {
        this.width = Math.max(1, renderWidth);
        this.height = Math.max(1, renderHeight);
        createTargets();
        createPipeline();
    }

    private void createTargets() {
        this.hdrOpaqueBg = VulkanImage.builder(this.width, this.height)
                .setName("Hybrid TranslucentOpaqueBg")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    private void createPipeline() {
        if (!DeviceManager.dualSrcBlendSupported) {
            if (!this.warnedNoDualSrc) {
                this.warnedNoDualSrc = true;
                Initializer.LOGGER.warn("[TranslucentPassManager] dualSrcBlend not supported; skipping dual-source translucent pass");
            }
            return;
        }
        PipelineConfig config = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "terrain_translucent")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "terrain_translucent")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_ALL_GRAPHICS)
                        .addUniform("mat4", "MVP")
                        .addUniform("mat4", "ShadowVP")
                        .addUniform("mat4", "InvCurrMVP")
                        .addUniform("vec4", "SunColorAndElev")
                        .addUniform("vec4", "TranslucentSunDir4")
                        .addUniform("vec4", "TranslucentCamTime4")
                        .addUniform("vec4", "TranslucentRenderSize4")
                        .addUniform("vec4", "VoxelCamOffset")
                        .addUniform("vec4", "VoxelOriginMod")
                        .addUniform("vec4", "LightGridCamOffset")
                        .addUniform("vec4", "LightGridOriginInfo")
                        .addUniform("mat4", "ModelViewMat")
                        .addUniform("vec4", "TranslucentEnvFog4")
                        .addUniform("vec4", "TranslucentEnvMeta4")
                        .addUniform("vec4", "TranslucentBlockFog4")
                        .addUniform("vec4", "TranslucentTlasOffset4")
                        .addUniform("vec4", "TranslucentRainRipple4")
                        .addUniform("mat4", "CloudShadowVP")
                        .addUniform("vec4", "CloudShadowBounds")
                        .build())
                .addUB(PipelineConfigs.TERRAIN_UB2)
                .setPushConstants(PipelineConfigs.TERRAIN_PC)
                .addImageDescriptor(3, "sampler2D", "Sampler0", 0)
                .addImageDescriptor(4, "sampler2D", "HdrOpaqueBg", 1)
                .addImageDescriptor(5, "sampler2D", "GDepth", 2)
                .addImageDescriptor(6, "sampler2D", "ShadowMap", 3)
                .addImageDescriptor(7, "sampler2D", "ColoredShadowMap", 4)
                .addImageDescriptor(8, "sampler3D", "InIrc", 5)
                .addImageDescriptor(11, "sampler3D", "FroxelAccum", 6)
                .addImageDescriptor(12, "sampler2D", "SkyViewLUT", 7)
                .addImageDescriptor(13, "usampler3D", "VoxelOccupancy", 8)
                .addImageDescriptor(14, "sampler2D", "BlockFogHalf", 9)
                .addImageDescriptor(15, "sampler3D", "VoxelAlbedoEmit", 10)
                .addImageDescriptor(16, "sampler3D", "BlockFogVolume", 11)
                .addImageDescriptor(20, "sampler2D", "SkyCloudEnvLUT", 12)
                .addImageDescriptor(21, "sampler3D", "AerialPerspectiveLUT", 13)
                .addImageDescriptor(22, "sampler2D", "BeerShadowMap", 14)
                .build();

        this.lightsDesc = new StorageBufferDescriptor(9, "EmissiveLightsBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.lightGridDesc = new StorageBufferDescriptor(10, "LightGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.rippleGridDesc = new StorageBufferDescriptor(19, "RainRippleGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        boolean useRt = HybridConfig.isRtActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        this.pipelineRtEnabled = useRt;
        this.pipelinePosFetchEnabled = usePosFetch;
        List<AccelerationStructureDescriptor> asList = null;
        Map<String, String> defines;
        StorageBufferDescriptor[] ssbos;
        if (useRt) {
            this.tlasDesc = new AccelerationStructureDescriptor(17, "tlas", VK_SHADER_STAGE_FRAGMENT_BIT);
            this.sectionMetaDesc = new StorageBufferDescriptor(18, "RtSectionMetaBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
            asList = List.of(this.tlasDesc);
            defines = Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0"
            );
            ssbos = new StorageBufferDescriptor[]{this.lightsDesc, this.lightGridDesc, this.sectionMetaDesc, this.rippleGridDesc};
        } else {
            this.tlasDesc = null;
            this.sectionMetaDesc = null;
            defines = Map.of("HYBRID_USE_RT", "0", "HYBRID_RT_POSITION_FETCH", "0");
            ssbos = new StorageBufferDescriptor[]{this.lightsDesc, this.lightGridDesc, this.rippleGridDesc};
        }

        this.translucentPipeline = PipelineManager.createHybridPipeline(
                "terrain_translucent",
                "hybrid",
                config,
                PipelineManager.getTerrainVertexFormat(),
                new int[]{VK_FORMAT_R16G16B16A16_SFLOAT},
                MrtGbuffer.DEPTH_FORMAT,
                asList,
                defines,
                ssbos
        );
        for (var desc : this.translucentPipeline.getImageDescriptors()) {
            if (desc.getBinding() == 5) {
                desc.setLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
            }
        }
    }

    public void rebuildPipelineForRt() {
        boolean wantRt = HybridConfig.isRtActive();
        boolean wantPosFetch = wantRt && HybridConfig.useRtPositionFetch();
        if (this.pipelineRtEnabled != wantRt || this.pipelinePosFetchEnabled != wantPosFetch) {
            this.translucentPipeline = HybridResourceUtil.cleanUpPipeline(this.translucentPipeline);
            createPipeline();
        }
    }

    public void resize(int newWidth, int newHeight) {
        int w = Math.max(1, newWidth);
        int h = Math.max(1, newHeight);
        if (w == this.width && h == this.height) {
            return;
        }
        freeTargets();
        this.width = w;
        this.height = h;
        createTargets();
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

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage hdrColor,
            VulkanImage froxelAccum,
            VulkanImage blockFogHalf,
            VulkanImage blockFogVolume,
            float blockFogAnchorX,
            float blockFogAnchorY,
            float blockFogAnchorZ,
            boolean blockFogVolumeActive,
            VoxelWorldManager voxelWorld,
            ShadowMap shadowMap,
            GiManager giManager,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f modelView,
            Matrix4f projection,
            double camX, double camY, double camZ,
            float timeSec,
            float eyeSkyLight,
            StorageBuffer rippleGridBuf,
            boolean rippleGridActive,
            float rainLevel,
            AtmosphereManager atmosphereManager
    ) {
        render(cmd, frameIndex, gbuffer, hdrColor, froxelAccum, blockFogHalf, blockFogVolume,
                blockFogAnchorX, blockFogAnchorY, blockFogAnchorZ, blockFogVolumeActive,
                voxelWorld, shadowMap, giManager, lightGrid, rtManager,
                modelView, projection, camX, camY, camZ, timeSec, eyeSkyLight,
                rippleGridBuf, rippleGridActive, rainLevel, atmosphereManager, null);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage hdrColor,
            VulkanImage froxelAccum,
            VulkanImage blockFogHalf,
            VulkanImage blockFogVolume,
            float blockFogAnchorX,
            float blockFogAnchorY,
            float blockFogAnchorZ,
            boolean blockFogVolumeActive,
            VoxelWorldManager voxelWorld,
            ShadowMap shadowMap,
            GiManager giManager,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f modelView,
            Matrix4f projection,
            double camX, double camY, double camZ,
            float timeSec,
            float eyeSkyLight,
            StorageBuffer rippleGridBuf,
            boolean rippleGridActive,
            float rainLevel,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        if (!DeviceManager.dualSrcBlendSupported) {
            if (!this.warnedNoDualSrc) {
                this.warnedNoDualSrc = true;
                Initializer.LOGGER.warn("[TranslucentPassManager] dualSrcBlend not supported; skipping dual-source translucent pass");
            }
            return;
        }
        if (this.translucentPipeline == null || hdrColor == null || gbuffer == null) {
            return;
        }
        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        if (worldRenderer == null || worldRenderer.getSectionGrid() == null) {
            return;
        }
        if (!worldRenderer.hasTranslucentSections()) {
            return;
        }

        boolean hasColoredShadow = shadowMap != null && shadowMap.hasColoredShadow();
        boolean effectiveRippleActive = rippleGridActive && (rippleGridBuf != null);
        updateUniformBuffers(shadowMap, hasColoredShadow, rtManager, camX, camY, camZ, timeSec, eyeSkyLight,
                blockFogAnchorX, blockFogAnchorY, blockFogAnchorZ, blockFogVolumeActive,
                effectiveRippleActive, rainLevel);

        Renderer renderer = Renderer.getInstance();
        renderer.endRenderPass(cmd);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.TRANSLUCENT);
        Renderer.pushDebugSection("Hybrid_Translucent");

        TextureManager textureManager = Minecraft.getInstance().getTextureManager();
        AbstractTexture atlasTexture = textureManager.getTexture(TextureAtlas.LOCATION_BLOCKS);
        var atlasTexView = atlasTexture.getTextureView();
        var atlasGpuTex = (VkGpuTexture) atlasTexView.texture();
        VulkanImage atlasImg = atlasGpuTex.getVulkanImage();
        long prevAtlasSampler = atlasImg.getSampler();

        try (MemoryStack stack = stackPush()) {
            // Transition sampled images before entering dynamic rendering (never inside vkCmdBeginRenderingKHR).
            transitionSampledImagesBeforeRendering(stack, cmd, atlasImg, shadowMap, giManager, froxelAccum, blockFogHalf, blockFogVolume, voxelWorld, atmosphereManager, beerShadowMap);

            // Single-pass dual-source blend (HDR rgb + reactive alpha in outHdrAdd.a).
            // Snapshot opaque HDR once before rendering for water screen-space refraction.
            copyImageToTarget(stack, cmd, hdrColor, this.hdrOpaqueBg);

            transitionDepthForReadOnlyTest(stack, cmd, gbuffer.getDepth());
            transitionColorForAttachment(stack, cmd, hdrColor);

            boolean prevDyn = renderer.isDynamicRenderingActive();
            beginHdrTranslucentRendering(stack, cmd, hdrColor, gbuffer.getDepth());
            try {
                bindTranslucentTexturesAndSsbos(frameIndex, gbuffer, froxelAccum, blockFogHalf, blockFogVolume, voxelWorld, shadowMap, giManager, lightGrid, rtManager, rippleGridBuf, atmosphereManager, beerShadowMap, atlasTexView, atlasImg);
                drawTranslucentGeometry(worldRenderer, camX, camY, camZ, modelView, projection);
            } finally {
                try {
                    vkCmdEndRenderingKHR(cmd);
                } finally {
                    renderer.setDynamicRenderingActive(prevDyn);
                }
            }

            // Restore hdrColor and gDepth to SHADER_READ_ONLY_OPTIMAL for UpscalerManager / Bloom.
            hdrColor.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
            gbuffer.getDepth().transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
        } finally {
            atlasImg.setSampler(prevAtlasSampler);
            VRenderSystem.enableCull();
            VRenderSystem.blendFuncSeparate(
                    VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO
            );
            GlStateManager._disableBlend();
            GlStateManager._depthMask(true);
            VkGlFramebuffer.resetBoundFramebuffer();
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.TRANSLUCENT);
        }
    }

    private void bindTranslucentTexturesAndSsbos(
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage froxelAccum,
            VulkanImage blockFogHalf,
            VulkanImage blockFogVolume,
            VoxelWorldManager voxelWorld,
            ShadowMap shadowMap,
            GiManager giManager,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            StorageBuffer rippleGridBuf,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            com.mojang.blaze3d.textures.GpuTextureView atlasTexView,
            VulkanImage atlasImg
    ) {
        this.lightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.lightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.rippleGridDesc.setBuffer(rippleGridBuf != null ? rippleGridBuf : lightGrid.getLightGridBuffer());
        if (this.tlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.tlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }
        if (this.sectionMetaDesc != null) {
            var metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
            this.sectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : lightGrid.getLightGridBuffer());
        }

        if (this.translucentAtlasSampler == 0L) {
            this.translucentAtlasSampler = SamplerManager.getSampler(true, false, 0, false, 0);
        }
        atlasImg.setSampler(this.translucentAtlasSampler);
        VRenderSystem.setShaderTexture(0, atlasTexView);
        VTextureSelector.bindShaderTextures(this.translucentPipeline);

        VTextureSelector.bindTexture(1, this.hdrOpaqueBg);
        VTextureSelector.bindTexture(2, gbuffer.getDepth());
        VTextureSelector.bindTexture(3, shadowMap.getDepthImage());
        VTextureSelector.bindTexture(4, shadowMap.getColoredShadowImage());
        VTextureSelector.bindTexture(5, giManager.getIrcReadImage());
        if (froxelAccum != null) {
            VTextureSelector.bindTexture(6, froxelAccum);
        }
        VulkanImage skyView = (atmosphereManager != null && atmosphereManager.getSkyViewLUT() != null)
                ? atmosphereManager.getSkyViewLUT()
                : this.hdrOpaqueBg;
        VTextureSelector.bindTexture(7, skyView);
        if (voxelWorld != null && voxelWorld.getVoxelOccupancy() != null) {
            VTextureSelector.bindTexture(8, voxelWorld.getVoxelOccupancy());
        }
        if (voxelWorld != null && voxelWorld.getVoxelAlbedoEmit() != null) {
            VTextureSelector.bindTexture(10, voxelWorld.getVoxelAlbedoEmit());
        }
        VTextureSelector.bindTexture(9, blockFogHalf != null ? blockFogHalf : this.hdrOpaqueBg);
        VulkanImage bfVol = blockFogVolume != null ? blockFogVolume : froxelAccum;
        if (bfVol != null) {
            VTextureSelector.bindTexture(11, bfVol);
        }
        VulkanImage skyEnv = (atmosphereManager != null && atmosphereManager.getSkyCloudEnvLUT() != null)
                ? atmosphereManager.getSkyCloudEnvLUT()
                : this.hdrOpaqueBg;
        VulkanImage aerialLut = (atmosphereManager != null && atmosphereManager.getAerialPerspectiveLUT() != null)
                ? atmosphereManager.getAerialPerspectiveLUT()
                : bfVol;
        VulkanImage bsm = beerShadowMap != null ? beerShadowMap
                : ((atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null)
                        ? atmosphereManager.getDummyWhiteBsm()
                        : this.hdrOpaqueBg);
        VTextureSelector.bindTexture(12, skyEnv);
        if (aerialLut != null) {
            VTextureSelector.bindTexture(13, aerialLut);
        }
        VTextureSelector.bindTexture(14, bsm);
    }

    private void drawTranslucentGeometry(
            WorldRenderer worldRenderer,
            double camX, double camY, double camZ,
            Matrix4f modelView, Matrix4f projection
    ) {
        GlStateManager._enableBlend();
        VRenderSystem.blendFuncSeparate(
                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC1_COLOR,
                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        );
        VRenderSystem.disableCull();
        VRenderSystem.glDepthFun(GL11.GL_LEQUAL);
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

        worldRenderer.renderHybridTranslucentPass(this.translucentPipeline, camX, camY, camZ, modelView, projection);
    }

    private void beginHdrTranslucentRendering(
            MemoryStack stack, VkCommandBuffer cmd, VulkanImage hdrColor, VulkanImage depthImage
    ) {
        VkRenderingAttachmentInfo.Buffer colorAtt = VkRenderingAttachmentInfo.calloc(1, stack);
        colorAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        colorAtt.imageView(hdrColor.getImageView());
        colorAtt.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        colorAtt.loadOp(VK_ATTACHMENT_LOAD_OP_LOAD);
        colorAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);

        VkRenderingAttachmentInfo depthAtt = VkRenderingAttachmentInfo.calloc(stack);
        depthAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        depthAtt.imageView(depthImage.getImageView());
        depthAtt.imageLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        depthAtt.loadOp(VK_ATTACHMENT_LOAD_OP_LOAD);
        depthAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(this.width, this.height);

        VkRenderingInfo info = VkRenderingInfo.calloc(stack);
        info.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        info.renderArea(renderArea);
        info.layerCount(1);
        info.pColorAttachments(colorAtt);
        info.pDepthAttachment(depthAtt);

        Renderer renderer = Renderer.getInstance();
        boolean prevDyn = renderer != null && renderer.isDynamicRenderingActive();
        vkCmdBeginRenderingKHR(cmd, info);
        if (renderer != null) {
            renderer.setDynamicRenderingActive(true);
        }

        boolean needsCleanup = true;
        try {
            VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
            viewport.x(0.0f);
            viewport.y(this.height);
            viewport.width(this.width);
            viewport.height(-this.height);
            viewport.minDepth(0.0f);
            viewport.maxDepth(1.0f);
            vkCmdSetViewport(cmd, 0, viewport);

            VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
            scissor.offset().set(0, 0);
            scissor.extent().set(this.width, this.height);
            vkCmdSetScissor(cmd, 0, scissor);
            needsCleanup = false;
        } finally {
            if (needsCleanup) {
                try {
                    vkCmdEndRenderingKHR(cmd);
                } finally {
                    if (renderer != null) {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
            }
        }
    }

    private void transitionSampledImagesBeforeRendering(
            MemoryStack stack, VkCommandBuffer cmd,
            VulkanImage atlasImg, ShadowMap shadowMap, GiManager giManager,
            VulkanImage froxelAccum, VulkanImage blockFogHalf, VulkanImage blockFogVolume,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager, VulkanImage beerShadowMap
    ) {
        VulkanImage[] batch = this.sampledBarrierBatch;
        batch[0] = atlasImg;
        batch[1] = shadowMap != null ? shadowMap.getDepthImage() : null;
        batch[2] = shadowMap != null ? shadowMap.getColoredShadowImage() : null;
        batch[3] = giManager != null ? giManager.getIrcReadImage() : null;
        batch[4] = froxelAccum;
        batch[5] = blockFogHalf;
        batch[6] = blockFogVolume;
        batch[7] = atmosphereManager != null ? atmosphereManager.getSkyViewLUT() : null;
        batch[8] = voxelWorld != null ? voxelWorld.getVoxelOccupancy() : null;
        batch[9] = voxelWorld != null ? voxelWorld.getVoxelAlbedoEmit() : null;
        batch[10] = atmosphereManager != null ? atmosphereManager.getSkyCloudEnvLUT() : null;
        batch[11] = atmosphereManager != null ? atmosphereManager.getAerialPerspectiveLUT() : null;
        batch[12] = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null ? atmosphereManager.getDummyWhiteBsm() : null);
        VulkanImage.batchTransitionToShaderRead(stack, cmd, batch);
    }

    private static void putVec4(MappedBuffer buf, float x, float y, float z, float w) {
        long p = buf.ptr;
        MemoryUtil.memPutFloat(p, x);
        MemoryUtil.memPutFloat(p + 4L, y);
        MemoryUtil.memPutFloat(p + 8L, z);
        MemoryUtil.memPutFloat(p + 12L, w);
    }

    private void updateUniformBuffers(
            ShadowMap shadowMap, boolean hasColoredGlass, RtAccelerationManager rtManager,
            double camX, double camY, double camZ, float timeSec, float eyeSkyLight,
            float blockFogAnchorX, float blockFogAnchorY, float blockFogAnchorZ, boolean blockFogVolumeActive,
            boolean rippleGridActive, float rainLevel
    ) {
        float sunX;
        float sunY;
        float sunZ;
        if (shadowMap != null) {
            Vector3f sunDir = shadowMap.getSunDirection();
            sunX = sunDir.x;
            sunY = sunDir.y;
            sunZ = sunDir.z;
        } else {
            sunX = 0.3f;
            sunY = 0.9f;
            sunZ = 0.2f;
        }

        int dimMode;
        int fogMode;
        float nightVisionScale;
        float envR;
        float envG;
        float envB;
        float renderDistBlocks;
        if (this.frameContext != null) {
            dimMode = this.frameContext.dimMode;
            fogMode = this.frameContext.fogMode;
            nightVisionScale = this.frameContext.nightVisionScale;
            envR = this.frameContext.envFogRgb[0];
            envG = this.frameContext.envFogRgb[1];
            envB = this.frameContext.envFogRgb[2];
            renderDistBlocks = this.frameContext.renderDistanceBlocks;
        } else {
            Minecraft mc = Minecraft.getInstance();
            ClientLevel level = mc != null ? mc.level : null;
            dimMode = EnvironmentState.getDimensionMode(level);
            fogMode = EnvironmentState.getFogMode(mc);
            nightVisionScale = EnvironmentState.getNightVisionScale(mc);
            EnvironmentState.readEnvFogColor(dimMode, this.envFogRgbScratch);
            envR = this.envFogRgbScratch[0];
            envG = this.envFogRgbScratch[1];
            envB = this.envFogRgbScratch[2];
            renderDistBlocks = (mc != null && mc.options != null)
                    ? (mc.options.getEffectiveRenderDistance() * 16.0f)
                    : 256.0f;
        }
        boolean hasSkyLight = (dimMode == EnvironmentState.DIM_OVERWORLD);
        boolean isUnderwater = (this.frameContext != null)
                ? this.frameContext.isUnderwater
                : EnvironmentState.isCameraInWater(Minecraft.getInstance());

        // Preserve Round 7.8 Snell's window flag in TranslucentSunDir4.w
        putVec4(sunDir4Buffer, sunX, sunY, sunZ, isUnderwater ? 1.0f : 0.0f);

        putVec4(camTime4Buffer,
                (float) (camX - Math.floor(camX / 1024.0) * 1024.0),
                (float) camY,
                (float) (camZ - Math.floor(camZ / 1024.0) * 1024.0),
                timeSec);

        putVec4(renderSize4Buffer,
                (float) this.width,
                (float) this.height,
                hasColoredGlass ? 1.0f : 0.0f,
                eyeSkyLight);

        putVec4(envFog4Buffer, envR, envG, envB, nightVisionScale);

        putVec4(envMeta4Buffer,
                (float) dimMode,
                (float) fogMode,
                hasSkyLight ? 1.0f : 0.0f,
                renderDistBlocks);

        putVec4(blockFog4Buffer,
                blockFogAnchorX,
                blockFogAnchorY,
                blockFogAnchorZ,
                blockFogVolumeActive ? HybridConfig.BLOCK_FOG_CALIBRATION : 0.0f);

        putVec4(tlasOffset4Buffer,
                rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                rtManager != null ? (float) rtManager.getRtFlags() : 0.0f);

        float visSunX = 0.0f;
        float visSunZ = 1.0f;
        if (shadowMap != null && shadowMap.getCelestialState() != null) {
            Vector3f visSun = shadowMap.getCelestialState().getVisualSunDir();
            visSunX = visSun.x;
            visSunZ = visSun.z;
        }
        putVec4(rainRipple4Buffer,
                rainLevel,
                rippleGridActive ? 1.0f : 0.0f,
                visSunX,
                visSunZ);

        this.cloudShadowVP.getToAddress(cloudShadowVPBuffer.ptr);
        putVec4(cloudShadowBoundsBuffer,
                this.cloudShadowOriginX,
                this.cloudShadowOriginZ,
                this.cloudShadowHalfExtent,
                this.cloudShadowActive ? 1.0f : 0.0f);
    }

    private void copyImageToTarget(MemoryStack stack, VkCommandBuffer cmd, VulkanImage src, VulkanImage dst) {
        int srcLayout = src.getCurrentLayout();
        if (srcLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            long srcStage;
            long srcAccess;
            if (srcLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
                srcStage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
                srcAccess = 0L;
            } else if (srcLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                srcStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
                srcAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR;
            } else if (srcLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR;
                srcAccess = VK_ACCESS_2_SHADER_READ_BIT_KHR;
            } else if (srcLayout == VK_IMAGE_LAYOUT_GENERAL) {
                srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                srcAccess = VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
            } else {
                srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR;
                srcAccess = VK_ACCESS_2_SHADER_READ_BIT_KHR;
            }
            src.transitionLayout2(
                    stack, cmd,
                    srcStage, srcAccess,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    srcLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
            );
        }

        int dstLayout = dst.getCurrentLayout();
        long dstSrcStage = dstLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR;
        long dstSrcAccess = dstLayout == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;
        dst.transitionLayout2(
                stack, cmd,
                dstSrcStage, dstSrcAccess,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                dstLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );

        VkImageCopy.Buffer region = VkImageCopy.calloc(1, stack);
        region.srcSubresource().aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
        region.srcSubresource().layerCount(1);
        region.dstSubresource().aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
        region.dstSubresource().layerCount(1);
        region.extent().set(this.width, this.height, 1);

        vkCmdCopyImage(
                cmd,
                src.getId(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                region
        );

        dst.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private static void transitionColorForAttachment(MemoryStack stack, VkCommandBuffer cmd, VulkanImage img) {
        int cur = img.getCurrentLayout();
        if (cur == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            return;
        }
        long srcStage;
        long srcAccess;
        if (cur == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            srcStage = VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR;
            srcAccess = VK_ACCESS_2_TRANSFER_READ_BIT_KHR;
        } else if (cur == VK_IMAGE_LAYOUT_GENERAL) {
            srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
            srcAccess = VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
        } else {
            srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR;
            srcAccess = VK_ACCESS_2_SHADER_READ_BIT_KHR;
        }
        img.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                cur, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );
    }

    private static void transitionDepthForReadOnlyTest(MemoryStack stack, VkCommandBuffer cmd, VulkanImage depth) {
        int cur = depth.getCurrentLayout();
        if (cur == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
            return;
        }
        long srcStage = cur == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR);
        long srcAccess = cur == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;
        depth.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                        | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR,
                cur, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
    }

    private void freeTargets() {
        if (this.hdrOpaqueBg != null) {
            this.hdrOpaqueBg.free();
            this.hdrOpaqueBg = null;
        }
    }

    public void cleanUp() {
        if (this.translucentPipeline != null) {
            this.translucentPipeline.cleanUp();
            this.translucentPipeline = null;
        }
        freeTargets();
    }
}
