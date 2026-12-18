package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.TextureManager;
import net.minecraft.util.Mth;
import net.vulkanmod.Initializer;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.render.chunk.ChunkArea;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.buffer.DrawBuffers;
import net.vulkanmod.render.chunk.util.StaticQueue;
import net.vulkanmod.render.shader.PipelineConfigs;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.memory.buffer.IndexBuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import java.util.Arrays;
import java.util.Set;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.KHRDynamicRendering.*;
import static org.lwjgl.vulkan.KHRSynchronization2.*;

/**
 * 1024x1024 texel-snapped directional shadow map covering +/-64 blocks around the camera.
 */
public class ShadowMap {

    public static final int RESOLUTION = HybridConfig.SHADOW_RESOLUTION;
    public static final int COLORED_RESOLUTION = 1024;
    public static final float DISTANCE = HybridConfig.SHADOW_DISTANCE;
    public static final int DEPTH_FORMAT = VK_FORMAT_D32_SFLOAT;
    public static final int COLORED_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;

    private static final float SHADOW_Z_RANGE = 256.0f;
    private static final long TICK_IDLE_THRESHOLD_NS = 250_000_000L;

    private static final MappedBuffer shadowVPBuffer = new MappedBuffer(16 * Float.BYTES);
    private static final MappedBuffer sunDirectionBuffer = new MappedBuffer(3 * Float.BYTES);

    private final Matrix4f shadowView = new Matrix4f();
    private final Matrix4f shadowProj = new Matrix4f();
    private final Matrix4f shadowVP = new Matrix4f();
    private final Vector3f sunDirection = new Vector3f(0.3f, 0.9f, 0.2f).normalize();
    private final Vector3f sunColor = new Vector3f(1.0f, 0.95f, 0.88f);
    private float rawSunElevation = 0.9f;
    private float sunIntensity = 3.0f;
    private long lastDayTime = Long.MIN_VALUE;
    private long lastDayTimeAdvanceNs = 0L;
    private long lastMatrixUpdateNs = 0L;
    private boolean daylightAdvancing = false;
    private double smoothDayTime = -1.0;

    private VulkanImage depthImage;
    private VulkanImage coloredShadowImage;
    private long shadowSampler;
    private long atlasCutoutSampler;
    private GraphicsPipeline shadowPipeline;
    private GraphicsPipeline coloredShadowPipeline;

    private StaticQueue<RenderSection>[] areaQueues = new StaticQueue[0];
    private StaticQueue<RenderSection>[] coloredAreaQueues = new StaticQueue[0];
    private ChunkArea[] activeAreas = new ChunkArea[256];
    private int activeAreaCount = 0;
    private boolean hasColoredGlassInRange = false;
    private boolean coloredClearedOnce = false;

    public void init() {
        this.depthImage = VulkanImage.builder(RESOLUTION, RESOLUTION)
                .setName("Hybrid ShadowMap")
                .setFormat(DEPTH_FORMAT)
                .setUsage(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();

        this.shadowSampler = SamplerManager.getSampler(true, false, 0, false, 0);
        this.atlasCutoutSampler = SamplerManager.getSampler(false, false, 0, false, 0);
        this.depthImage.setSampler(this.shadowSampler);

        PipelineConfig config = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "shadow_terrain")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "shadow_terrain")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_VERTEX_BIT)
                        .addUniform("mat4", "ShadowVP")
                        .build())
                .addUB(PipelineConfigs.TERRAIN_UB1)
                .addUB(PipelineConfigs.TERRAIN_UB2)
                .setPushConstants(PipelineConfigs.TERRAIN_PC)
                .addImageDescriptor(3, "sampler2D", "Sampler0", 0)
                .build();

        this.shadowPipeline = PipelineManager.createHybridPipeline(
                "shadow_terrain",
                "hybrid",
                config,
                PipelineManager.getTerrainVertexFormat(),
                new int[0],
                DEPTH_FORMAT
        );

        this.coloredShadowImage = VulkanImage.builder(COLORED_RESOLUTION, COLORED_RESOLUTION)
                .setName("Hybrid ColoredShadowMap")
                .setFormat(COLORED_FORMAT)
                .setUsage(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();

        PipelineConfig coloredConfig = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "shadow_colored")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "shadow_colored")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_VERTEX_BIT)
                        .addUniform("mat4", "ShadowVP")
                        .build())
                .addUB(PipelineConfigs.TERRAIN_UB2)
                .setPushConstants(PipelineConfigs.TERRAIN_PC)
                .addImageDescriptor(3, "sampler2D", "Sampler0", 0)
                .addImageDescriptor(4, "sampler2D", "OpaqueShadowMap", 1)
                .build();

        this.coloredShadowPipeline = PipelineManager.createHybridPipeline(
                "shadow_colored",
                "hybrid",
                coloredConfig,
                PipelineManager.getTerrainVertexFormat(),
                new int[]{COLORED_FORMAT},
                0
        );
    }

    public void render(ClientLevel level, double camX, double camY, double camZ, float partialTick) {
        if (this.depthImage == null || this.shadowPipeline == null || level == null) {
            return;
        }

        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        SectionGrid sectionGrid = worldRenderer.getSectionGrid();
        if (sectionGrid == null) {
            return;
        }

        updateShadowMatrix(level, camX, camY, camZ, partialTick);
        gatherVisibleSections(sectionGrid, camX, camY, camZ);

        Renderer renderer = Renderer.getInstance();
        VkCommandBuffer cmd = Renderer.getCommandBuffer();

        renderer.endRenderPass(cmd);
        renderer.setActiveTargetSignature(2);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.SHADOW_MAP);
        Renderer.pushDebugSection("Hybrid_ShadowMap");

        try (MemoryStack stack = stackPush()) {
            beginDynamicRendering(cmd, stack);
            drawShadowGeometry(renderer, cmd, camX, camY, camZ);
            vkCmdEndRenderingKHR(cmd);
            transitionToShaderRead(cmd, stack);

            if (this.hasColoredGlassInRange || !this.coloredClearedOnce) {
                beginColoredDynamicRendering(cmd, stack);
                if (this.hasColoredGlassInRange) {
                    drawColoredShadowGeometry(renderer, cmd, camX, camY, camZ);
                }
                vkCmdEndRenderingKHR(cmd);
                transitionColoredToShaderRead(cmd, stack);
                this.coloredClearedOnce = true;
            }
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.SHADOW_MAP);

        renderer.setActiveTargetSignature(0);
        clearAreaQueues();
    }

    private void updateShadowMatrix(ClientLevel level, double camX, double camY, double camZ, float partialTick) {
        // Advance smoothDayTime smoothly via wall-clock dt (20 ticks/sec) when daylight cycle is running,
        // eliminating 20Hz DeltaTracker partialTick phase jumps that vibrate shadow edges.
        long dayTime = level.getDayTime();
        long nowNs = System.nanoTime();
        double dtSec = this.lastMatrixUpdateNs != 0L
                ? Math.clamp((nowNs - this.lastMatrixUpdateNs) * 1.0e-9, 0.0, 0.1)
                : 0.0;
        this.lastMatrixUpdateNs = nowNs;

        if (this.lastDayTime == Long.MIN_VALUE) {
            this.lastDayTime = dayTime;
            this.lastDayTimeAdvanceNs = nowNs;
            this.daylightAdvancing = false;
            this.smoothDayTime = (double) dayTime;
        } else if (dayTime > this.lastDayTime && (dayTime - this.lastDayTime) <= 5L) {
            this.lastDayTime = dayTime;
            this.lastDayTimeAdvanceNs = nowNs;
            this.daylightAdvancing = true;
        } else if (dayTime != this.lastDayTime) {
            this.lastDayTime = dayTime;
            this.lastDayTimeAdvanceNs = nowNs;
            this.daylightAdvancing = false;
            this.smoothDayTime = (double) dayTime;
        } else if ((nowNs - this.lastDayTimeAdvanceNs) > TICK_IDLE_THRESHOLD_NS) {
            this.daylightAdvancing = false;
        }

        if (this.daylightAdvancing) {
            this.smoothDayTime += dtSec * 20.0;
            // Gently nudge toward level dayTime without causing tick steps
            double drift = ((double) dayTime + 0.5) - this.smoothDayTime;
            if (Math.abs(drift) > 4.0) {
                this.smoothDayTime = (double) dayTime;
            } else {
                this.smoothDayTime += drift * 0.02;
            }
        }
        double smoothDayTime = this.smoothDayTime;
        // Compute sun/moon direction in world space (0=sunrise/+X, 6000=noon/+Y, 12000=sunset/-X).
        double dayFraction = Mth.frac(smoothDayTime / 24000.0 - 0.25);
        double sunAngle = dayFraction * (Math.PI * 2.0);
        float rawX = (float) (-Math.sin(sunAngle));
        float rawY = (float) Math.cos(sunAngle);
        float rawZ = 0.22f;

        this.sunDirection.set(rawX, rawY, rawZ).normalize();
        this.rawSunElevation = this.sunDirection.y;

        if (this.rawSunElevation > 0.0f) {
            float elev = Mth.clamp(this.rawSunElevation, 0.0f, 1.0f);
            float warmBlend = Mth.clamp(elev / 0.35f, 0.0f, 1.0f);
            this.sunColor.set(
                    1.0f,
                    0.50f + 0.46f * warmBlend,
                    0.20f + 0.70f * warmBlend
            );
            float sunFadeT = Mth.clamp(this.rawSunElevation / 0.16f, 0.0f, 1.0f);
            float sunFade = sunFadeT * sunFadeT * (3.0f - 2.0f * sunFadeT);
            this.sunIntensity = 3.20f * sunFade;
        } else {
            this.sunColor.set(0.38f, 0.52f, 0.85f);
            float moonFadeT = Mth.clamp((-this.rawSunElevation) / 0.18f, 0.0f, 1.0f);
            float moonFade = moonFadeT * moonFadeT * (3.0f - 2.0f * moonFadeT);
            this.sunIntensity = 0.34f * moonFade;
            this.sunDirection.negate();
        }

        if (this.sunDirection.y < 0.14f) {
            this.sunDirection.y = 0.14f;
            this.sunDirection.normalize();
        }

        sunDirectionBuffer.buffer.asFloatBuffer()
                .put(0, this.sunDirection.x)
                .put(1, this.sunDirection.y)
                .put(2, this.sunDirection.z);

        float upX = 0.0f;
        float upY = 1.0f;
        float upZ = 0.0f;
        if (Math.abs(this.sunDirection.y) > 0.95f) {
            upY = 0.0f;
            upZ = 1.0f;
        }

        this.shadowView.identity().lookAlong(-this.sunDirection.x, -this.sunDirection.y, -this.sunDirection.z, upX, upY, upZ);

        // Snap the frustum center to shadow texel increments relative to a local 256-block grid anchor
        // so rotating sunDirection never multiplies large world coordinates into multi-texel grid sweeps.
        double anchorX = Math.floor(camX / 256.0) * 256.0;
        double anchorZ = Math.floor(camZ / 256.0) * 256.0;
        double relCamX = camX - anchorX;
        double relCamZ = camZ - anchorZ;
        double lightCamX = this.shadowView.m00() * relCamX + this.shadowView.m10() * camY + this.shadowView.m20() * relCamZ;
        double lightCamY = this.shadowView.m01() * relCamX + this.shadowView.m11() * camY + this.shadowView.m21() * relCamZ;

        double texelSize = (2.0 * DISTANCE) / RESOLUTION;
        float offsetX = (float) (lightCamX - Math.floor(lightCamX / texelSize) * texelSize);
        float offsetY = (float) (lightCamY - Math.floor(lightCamY / texelSize) * texelSize);

        this.shadowView.m30(offsetX);
        this.shadowView.m31(offsetY);
        this.shadowView.m32(0.0f);

        this.shadowProj.identity().orthoSymmetric(2.0f * DISTANCE, 2.0f * DISTANCE, -SHADOW_Z_RANGE, SHADOW_Z_RANGE, true);
        this.shadowProj.mul(this.shadowView, this.shadowVP);
        this.shadowVP.get(shadowVPBuffer.buffer.asFloatBuffer());
    }

    private void gatherVisibleSections(SectionGrid sectionGrid, double camX, double camY, double camZ) {
        int secRadius = (int) Math.ceil(DISTANCE / 16.0f) + 1;
        int maxRadius = Math.min(secRadius, (sectionGrid.getGridWidth() - 1) >> 1);
        int camSecX = Mth.floor(camX) >> 4;
        int camSecZ = Mth.floor(camZ) >> 4;
        int gridHeight = sectionGrid.getGridHeight();

        this.activeAreaCount = 0;

        this.hasColoredGlassInRange = false;
        for (int sx = camSecX - maxRadius; sx <= camSecX + maxRadius; sx++) {
            for (int sz = camSecZ - maxRadius; sz <= camSecZ + maxRadius; sz++) {
                for (int sy = 0; sy < gridHeight; sy++) {
                    RenderSection section = sectionGrid.getSectionAtSectionPos(sx, sy, sz);
                    if (section == null || section.isCompletelyEmpty()) {
                        continue;
                    }

                    // Coarse sphere/box check against shadow radius around camera.
                    double dx = (section.xOffset + 8.0) - camX;
                    double dy = (section.yOffset + 8.0) - camY;
                    double dz = (section.zOffset + 8.0) - camZ;
                    double maxRange = DISTANCE + 24.0;
                    if (Math.abs(dx) > maxRange || Math.abs(dz) > maxRange || Math.abs(dy) > SHADOW_Z_RANGE) {
                        continue;
                    }

                    ChunkArea area = section.getChunkArea();
                    if (area == null || !area.getDrawBuffers().isAllocated()) {
                        continue;
                    }

                    StaticQueue<RenderSection> queue = getQueueForArea(area);
                    if (queue.size() == 0) {
                        addActiveArea(area);
                    }
                    queue.add(section);

                    VoxelSectionData vox = section.getVoxelSectionData();
                    if (vox != null && vox.hasColoredGlass && area.getDrawBuffers().hasRenderType(TerrainRenderType.TRANSLUCENT)) {
                        getColoredQueueForArea(area).add(section);
                        this.hasColoredGlassInRange = true;
                    }
                }
            }
        }
    }

    private StaticQueue<RenderSection> getColoredQueueForArea(ChunkArea area) {
        if (area.index >= this.coloredAreaQueues.length) {
            int newSize = Math.max(area.index + 1, Math.max(64, this.coloredAreaQueues.length * 2));
            this.coloredAreaQueues = Arrays.copyOf(this.coloredAreaQueues, newSize);
        }
        StaticQueue<RenderSection> queue = this.coloredAreaQueues[area.index];
        if (queue == null) {
            queue = new StaticQueue<>(256);
            this.coloredAreaQueues[area.index] = queue;
        }
        return queue;
    }

    private StaticQueue<RenderSection> getQueueForArea(ChunkArea area) {
        if (area.index >= this.areaQueues.length) {
            int newSize = Math.max(area.index + 1, Math.max(64, this.areaQueues.length * 2));
            this.areaQueues = Arrays.copyOf(this.areaQueues, newSize);
        }
        StaticQueue<RenderSection> queue = this.areaQueues[area.index];
        if (queue == null) {
            queue = new StaticQueue<>(512);
            this.areaQueues[area.index] = queue;
        }
        return queue;
    }

    private void addActiveArea(ChunkArea area) {
        if (this.activeAreaCount >= this.activeAreas.length) {
            this.activeAreas = Arrays.copyOf(this.activeAreas, this.activeAreas.length * 2);
        }
        this.activeAreas[this.activeAreaCount++] = area;
    }

    private void clearAreaQueues() {
        for (int i = 0; i < this.activeAreaCount; i++) {
            ChunkArea area = this.activeAreas[i];
            if (area != null) {
                if (area.index < this.areaQueues.length && this.areaQueues[area.index] != null) {
                    this.areaQueues[area.index].clear();
                }
                if (area.index < this.coloredAreaQueues.length && this.coloredAreaQueues[area.index] != null) {
                    this.coloredAreaQueues[area.index].clear();
                }
            }
            this.activeAreas[i] = null;
        }
        this.activeAreaCount = 0;
    }

    private void beginDynamicRendering(VkCommandBuffer cmd, MemoryStack stack) {
        int currentLayout = this.depthImage.getCurrentLayout();
        if (currentLayout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
            long srcStage = currentLayout == VK_IMAGE_LAYOUT_UNDEFINED
                    ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                    : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
            long srcAccess = currentLayout == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;

            this.depthImage.transitionLayout2(
                    stack, cmd,
                    srcStage, srcAccess,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                    currentLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            );
        }

        VkRenderingAttachmentInfo depthAttachment = VkRenderingAttachmentInfo.calloc(stack);
        depthAttachment.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        depthAttachment.imageView(this.depthImage.getImageView());
        depthAttachment.imageLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        depthAttachment.loadOp(VK_ATTACHMENT_LOAD_OP_CLEAR);
        depthAttachment.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
        depthAttachment.clearValue().depthStencil().set(1.0f, 0);

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(RESOLUTION, RESOLUTION);

        VkRenderingInfo renderingInfo = VkRenderingInfo.calloc(stack);
        renderingInfo.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        renderingInfo.renderArea(renderArea);
        renderingInfo.layerCount(1);
        renderingInfo.pDepthAttachment(depthAttachment);

        vkCmdBeginRenderingKHR(cmd, renderingInfo);

        VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
        viewport.x(0.0f);
        viewport.y(RESOLUTION);
        viewport.width(RESOLUTION);
        viewport.height(-RESOLUTION);
        viewport.minDepth(0.0f);
        viewport.maxDepth(1.0f);
        vkCmdSetViewport(cmd, 0, viewport);

        VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
        scissor.offset().set(0, 0);
        scissor.extent().set(RESOLUTION, RESOLUTION);
        vkCmdSetScissor(cmd, 0, scissor);
    }

    private void drawShadowGeometry(Renderer renderer, VkCommandBuffer cmd, double camX, double camY, double camZ) {
        if (this.activeAreaCount == 0) {
            return;
        }

        // Configure graphics pipeline state compatible with depth-only shadow pass.
        // Disable backface culling so downward-facing cave ceilings and inward walls cast shadows.
        GlStateManager._disableBlend();
        VRenderSystem.disableCull();
        VRenderSystem.setDepthFun(VK_COMPARE_OP_LESS_OR_EQUAL);
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(true);
        GlStateManager._colorMask(false, false, false, false);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(org.lwjgl.opengl.GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(org.lwjgl.opengl.GL11.GL_FILL);

        renderer.bindGraphicsPipeline(this.shadowPipeline);

        TextureManager textureManager = Minecraft.getInstance().getTextureManager();
        AbstractTexture atlasTexture = textureManager.getTexture(TextureAtlas.LOCATION_BLOCKS);
        var texView = atlasTexture.getTextureView();
        var atlasGpuTex = (VkGpuTexture) texView.texture();
        VulkanImage atlasImage = atlasGpuTex.getVulkanImage();
        long prevAtlasSampler = atlasImage.getSampler();
        atlasImage.setSampler(this.atlasCutoutSampler);
        VRenderSystem.setShaderTexture(0, texView);
        VTextureSelector.bindShaderTextures(this.shadowPipeline);

        try {
            VRenderSystem.setTextureSize(texView.getWidth(0), texView.getHeight(0));

            IndexBuffer indexBuffer = Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer();
            Renderer.getDrawer().bindIndexBuffer(cmd, indexBuffer, indexBuffer.indexType.value);

            UBO sectionData = this.shadowPipeline.getUBO(2);
            sectionData.setUseGlobalBuffer(false);

            long currentTimeMs = System.currentTimeMillis();
            float fadeTime = Minecraft.getInstance().options.chunkSectionFadeInTime().get().floatValue();
            int fadeTimeMs = (int) (fadeTime * 1000);
            float fadeTimeInv = fadeTime > 0 ? 1.0f / (fadeTime * 1000.0f) : 1.0f;

            Set<TerrainRenderType> allowedRenderTypes = Initializer.CONFIG.uniqueOpaqueLayer
                    ? TerrainRenderType.COMPACT_RENDER_TYPES
                    : TerrainRenderType.SEMI_COMPACT_RENDER_TYPES;

            for (TerrainRenderType renderType : allowedRenderTypes) {
                if (renderType == TerrainRenderType.TRANSLUCENT || renderType == TerrainRenderType.TRIPWIRE) {
                    continue;
                }
                renderType.setCutoutUniform();

                for (int i = 0; i < this.activeAreaCount; i++) {
                    ChunkArea area = this.activeAreas[i];
                    DrawBuffers drawBuffers = area.getDrawBuffers();
                    if (!drawBuffers.hasRenderType(renderType)) {
                        continue;
                    }

                    StaticQueue<RenderSection> queue = this.areaQueues[area.index];
                    if (queue == null || queue.size() == 0) {
                        continue;
                    }

                    drawBuffers.bindBuffers(
                            cmd, this.shadowPipeline, renderType,
                            sectionData,
                            camX, camY, camZ,
                            currentTimeMs, fadeTimeMs, fadeTimeInv
                    );
                    renderer.uploadAndBindUBOs(this.shadowPipeline);
                    drawBuffers.buildShadowBatchesDirect(queue, renderType);
                }
            }

            VRenderSystem.setModelOffset(0.0f, 0.0f, 0.0f);
            renderer.pushConstants(this.shadowPipeline);
            VRenderSystem.colorMask(true, true, true, true);
            VkGlFramebuffer.resetBoundFramebuffer();
        } finally {
            atlasImage.setSampler(prevAtlasSampler);
            VRenderSystem.enableCull();
        }
    }

    private void transitionToShaderRead(VkCommandBuffer cmd, MemoryStack stack) {
        this.depthImage.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private void beginColoredDynamicRendering(VkCommandBuffer cmd, MemoryStack stack) {
        int currentLayout = this.coloredShadowImage.getCurrentLayout();
        if (currentLayout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            long srcStage = currentLayout == VK_IMAGE_LAYOUT_UNDEFINED
                    ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                    : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
            long srcAccess = currentLayout == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;
            this.coloredShadowImage.transitionLayout2(
                    stack, cmd,
                    srcStage, srcAccess,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    currentLayout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            );
        }

        VkRenderingAttachmentInfo.Buffer colorAttachment = VkRenderingAttachmentInfo.calloc(1, stack);
        colorAttachment.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        colorAttachment.imageView(this.coloredShadowImage.getImageView());
        colorAttachment.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        colorAttachment.loadOp(VK_ATTACHMENT_LOAD_OP_CLEAR);
        colorAttachment.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
        colorAttachment.clearValue().color().float32(0, 1.0f).float32(1, 1.0f).float32(2, 1.0f).float32(3, 1.0f);

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(COLORED_RESOLUTION, COLORED_RESOLUTION);

        VkRenderingInfo renderingInfo = VkRenderingInfo.calloc(stack);
        renderingInfo.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        renderingInfo.renderArea(renderArea);
        renderingInfo.layerCount(1);
        renderingInfo.pColorAttachments(colorAttachment);

        vkCmdBeginRenderingKHR(cmd, renderingInfo);

        VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
        viewport.x(0.0f);
        viewport.y(COLORED_RESOLUTION);
        viewport.width(COLORED_RESOLUTION);
        viewport.height(-COLORED_RESOLUTION);
        viewport.minDepth(0.0f);
        viewport.maxDepth(1.0f);
        vkCmdSetViewport(cmd, 0, viewport);

        VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
        scissor.offset().set(0, 0);
        scissor.extent().set(COLORED_RESOLUTION, COLORED_RESOLUTION);
        vkCmdSetScissor(cmd, 0, scissor);
    }

    private void drawColoredShadowGeometry(Renderer renderer, VkCommandBuffer cmd, double camX, double camY, double camZ) {
        if (this.coloredShadowPipeline == null || this.activeAreaCount == 0) {
            return;
        }

        GlStateManager._enableBlend();
        VRenderSystem.glBlendFuncSeparate(org.lwjgl.opengl.GL11.GL_ZERO, org.lwjgl.opengl.GL11.GL_SRC_COLOR,
                org.lwjgl.opengl.GL11.GL_ZERO, org.lwjgl.opengl.GL11.GL_ONE);
        VRenderSystem.disableCull();
        GlStateManager._disableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(org.lwjgl.opengl.GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(org.lwjgl.opengl.GL11.GL_FILL);

        renderer.bindGraphicsPipeline(this.coloredShadowPipeline);

        TextureManager textureManager = Minecraft.getInstance().getTextureManager();
        AbstractTexture atlasTexture = textureManager.getTexture(TextureAtlas.LOCATION_BLOCKS);
        var texView = atlasTexture.getTextureView();
        var atlasGpuTex = (VkGpuTexture) texView.texture();
        VulkanImage atlasImage = atlasGpuTex.getVulkanImage();
        long prevAtlasSampler = atlasImage.getSampler();
        atlasImage.setSampler(this.atlasCutoutSampler);
        VRenderSystem.setShaderTexture(0, texView);
        VTextureSelector.bindShaderTextures(this.coloredShadowPipeline);
        VTextureSelector.bindTexture(1, this.depthImage);

        try {
            IndexBuffer indexBuffer = Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer();
            Renderer.getDrawer().bindIndexBuffer(cmd, indexBuffer, indexBuffer.indexType.value);

            UBO sectionData = this.coloredShadowPipeline.getUBO(2);
            sectionData.setUseGlobalBuffer(false);

            long currentTimeMs = System.currentTimeMillis();
            float fadeTime = Minecraft.getInstance().options.chunkSectionFadeInTime().get().floatValue();
            int fadeTimeMs = (int) (fadeTime * 1000);
            float fadeTimeInv = fadeTime > 0 ? 1.0f / (fadeTime * 1000.0f) : 1.0f;

            for (int i = 0; i < this.activeAreaCount; i++) {
                ChunkArea area = this.activeAreas[i];
                if (area.index >= this.coloredAreaQueues.length) {
                    continue;
                }
                StaticQueue<RenderSection> queue = this.coloredAreaQueues[area.index];
                if (queue == null || queue.size() == 0) {
                    continue;
                }
                DrawBuffers drawBuffers = area.getDrawBuffers();
                if (!drawBuffers.hasRenderType(TerrainRenderType.TRANSLUCENT)) {
                    continue;
                }
                drawBuffers.bindBuffers(
                        cmd, this.coloredShadowPipeline, TerrainRenderType.TRANSLUCENT,
                        sectionData,
                        camX, camY, camZ,
                        currentTimeMs, fadeTimeMs, fadeTimeInv
                );
                renderer.uploadAndBindUBOs(this.coloredShadowPipeline);
                drawBuffers.buildShadowBatchesDirect(queue, TerrainRenderType.TRANSLUCENT);
            }

            VRenderSystem.setModelOffset(0.0f, 0.0f, 0.0f);
            renderer.pushConstants(this.coloredShadowPipeline);
        } finally {
            atlasImage.setSampler(prevAtlasSampler);
            GlStateManager._disableBlend();
            GlStateManager._enableDepthTest();
            GlStateManager._depthMask(true);
            VRenderSystem.enableCull();
            VkGlFramebuffer.resetBoundFramebuffer();
        }
    }

    private void transitionColoredToShaderRead(VkCommandBuffer cmd, MemoryStack stack) {
        this.coloredShadowImage.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    public void cleanUp() {
        if (this.shadowPipeline != null) {
            this.shadowPipeline.cleanUp();
            this.shadowPipeline = null;
        }
        if (this.coloredShadowPipeline != null) {
            this.coloredShadowPipeline.cleanUp();
            this.coloredShadowPipeline = null;
        }
        if (this.depthImage != null) {
            this.depthImage.free();
            this.depthImage = null;
        }
        if (this.coloredShadowImage != null) {
            this.coloredShadowImage.free();
            this.coloredShadowImage = null;
        }
        clearAreaQueues();
    }

    public VulkanImage getDepthImage() {
        return this.depthImage;
    }

    public VulkanImage getColoredShadowImage() {
        return this.coloredShadowImage;
    }

    public boolean hasColoredShadow() {
        return this.hasColoredGlassInRange;
    }

    public Matrix4f getShadowVPMatrix() {
        return this.shadowVP;
    }

    public Vector3f getSunDirection() {
        return this.sunDirection;
    }

    public Vector3f getSunColor() {
        return this.sunColor;
    }

    public float getSunIntensity() {
        return this.sunIntensity;
    }

    public float getRawSunElevation() {
        return this.rawSunElevation;
    }

    public static MappedBuffer getShadowVP() {
        return shadowVPBuffer;
    }

    public static MappedBuffer getSunDirectionUniform() {
        return sunDirectionBuffer;
    }
}
