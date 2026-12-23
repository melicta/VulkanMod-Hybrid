package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.TextureManager;
import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.AreaEffectCloud;
import net.minecraft.world.entity.Display;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.ExperienceOrb;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.ShulkerBoxBlock;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.shapes.VoxelShape;
import net.vulkanmod.Initializer;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.render.chunk.ChunkArea;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.buffer.DrawBuffers;
import net.vulkanmod.render.chunk.build.task.CompiledSection;
import net.vulkanmod.render.chunk.util.StaticQueue;
import net.vulkanmod.render.shader.PipelineConfigs;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.render.vertex.CustomVertexFormat;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.IndexBuffer;
import net.vulkanmod.vulkan.memory.buffer.IndirectBuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import java.util.Arrays;
import java.util.List;
import java.util.Set;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.KHRDynamicRendering.*;
import static org.lwjgl.vulkan.KHRSynchronization2.*;

/**
 * 2-cascade texel-snapped directional shadow map (4096^2 near D16_UNORM,
 * 2048^2 amortized far D16_UNORM, 1024^2 conditional colored).
 */
public class ShadowMap {

    public static final int FAR_RESOLUTION = 2048;
    public static final int COLORED_RESOLUTION = 1024;
    public static final float DISTANCE = HybridConfig.SHADOW_DISTANCE;
    public static final float FAR_DISTANCE = 256.0f;
    public static final int DEPTH_FORMAT = VK_FORMAT_D16_UNORM;
    public static final int COLORED_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
    private int resolution = HybridConfig.SHADOW_RESOLUTION;

    // Asymmetric light-space Z bounds: 192m toward +sunDirection catches mountains & cave roofs,
    // while 112m behind/below camera drops irrelevant far/underground sections and boosts D16 precision (4.6mm/ULP).
    private static final float SHADOW_Z_NEAR = -192.0f;
    private static final float SHADOW_Z_FAR = 112.0f;
    private static final float FAR_Z_NEAR = -320.0f;
    private static final float FAR_Z_FAR = 160.0f;
    private static final float SHADOW_SUN_STEP_COS = 0.9999968f; // cos(0.0025 rad) ~= 0.14 deg
    private static final long TICK_IDLE_THRESHOLD_NS = 250_000_000L;
    private static final int MAX_PROXIES = 512;
    private static final int PROXY_STRIDE_BYTES = 32; // vec4 minCamRel + vec4 maxCamRel
    private static final float ENTITY_PROXY_XZ_INSET = 0.045f;

    private static final MappedBuffer shadowVPBuffer = new MappedBuffer(16 * Float.BYTES);
    private static final MappedBuffer sunDirectionBuffer = new MappedBuffer(3 * Float.BYTES);

    private final Matrix4f shadowView = new Matrix4f();
    private final Matrix4f shadowProj = new Matrix4f();
    private final Matrix4f shadowVP = new Matrix4f();
    private final Matrix4f farShadowView = new Matrix4f();
    private final Matrix4f farShadowProj = new Matrix4f();
    private final Matrix4f farShadowVP = new Matrix4f();
    private final Vector3f sunDirection = new Vector3f(0.3f, 0.9f, 0.2f).normalize();
    private final Vector3f shadowSunDir = new Vector3f(0.3f, 0.9f, 0.2f).normalize();
    private boolean shadowSunInitialized = false;
    private boolean shadowSunStepped = true;
    private float prevShadowRawElevSign = 1.0f;
    private double anchorX, anchorY, anchorZ;
    private boolean hasAnchor = false;
    private double farCamX, farCamY, farCamZ;
    private final Vector3f farCamOffset = new Vector3f();
    private boolean farInitialized = false;
    private boolean farActive = false;
    private int farFrameCounter = 0;
    private final Vector3f sunColor = new Vector3f(1.0f, 0.95f, 0.88f);
    private float rawSunElevation = 0.9f;
    private float sunIntensity = 3.0f;
    private long lastDayTime = Long.MIN_VALUE;
    private long lastDayTimeAdvanceNs = 0L;
    private long lastMatrixUpdateNs = 0L;
    private boolean daylightAdvancing = false;
    private double smoothDayTime = 0.0;

    private VulkanImage depthImage;
    private VulkanImage farDepthImage;
    private VulkanImage coloredShadowImage;
    private long shadowSampler;
    private long atlasCutoutSampler;
    private GraphicsPipeline shadowPipeline;
    private GraphicsPipeline shadowSolidPipeline;
    private GraphicsPipeline shadowProxyPipeline;
    private StorageBufferDescriptor proxyBufferDesc;
    private StorageBuffer[] proxyBuffers;
    private GraphicsPipeline coloredShadowPipeline;
    private IndirectBuffer[] indirectBuffers;
    private IndirectBuffer[] farIndirectBuffers;

    private static final AABB EMPTY_AABB_SENTINEL = new AABB(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    private StaticQueue<RenderSection>[] areaQueues = new StaticQueue[0];
    private StaticQueue<RenderSection>[] coloredAreaQueues = new StaticQueue[0];
    private ChunkArea[] activeAreas = new ChunkArea[256];
    private int activeAreaCount = 0;
    private AABB[] beBoundsCache = new AABB[0];
    public static final int DIM_OVERWORLD = EnvironmentState.DIM_OVERWORLD;
    public static final int DIM_NETHER = EnvironmentState.DIM_NETHER;
    public static final int DIM_END = EnvironmentState.DIM_END;

    public static final int FOG_NONE = EnvironmentState.FOG_NONE;
    public static final int FOG_WATER = EnvironmentState.FOG_WATER;
    public static final int FOG_LAVA = EnvironmentState.FOG_LAVA;
    public static final int FOG_POWDER_SNOW = EnvironmentState.FOG_POWDER_SNOW;
    public static final int FOG_BLINDNESS = EnvironmentState.FOG_BLINDNESS;
    public static final int FOG_DARKNESS = EnvironmentState.FOG_DARKNESS;

    private boolean hasColoredGlassInRange = false;
    private boolean prevHasColoredGlass = false;
    private boolean coloredClearedOnce = false;
    private boolean skyLightActive = true;
    private boolean clearedForNoSky = false;
    private boolean bakedSkipFarAndColored = false;
    private boolean bakedSkipNear = false;
    private int lastProxyCount = 0;
    private long lastProxyDataPtr = 0L;

    public static int getDimensionMode(ClientLevel level) {
        return EnvironmentState.getDimensionMode(level);
    }

    public static int getFogMode(Minecraft mc) {
        return EnvironmentState.getFogMode(mc);
    }

    public static float getNightVisionScale(Minecraft mc) {
        return EnvironmentState.getNightVisionScale(mc);
    }

    public static void readEnvFogColor(int dimMode, float[] outRgb) {
        EnvironmentState.readEnvFogColor(dimMode, outRgb);
    }

    public void init() {
        this.resolution = Math.clamp(HybridConfig.SHADOW_RESOLUTION, 1024, 8192);
        boolean skipNear = HybridConfig.skipNearShadowMap();
        boolean skipFarColored = HybridConfig.skipFarAndColoredShadows();

        this.shadowSampler = SamplerManager.getSampler(true, false, 0, false, 0);
        this.atlasCutoutSampler = SamplerManager.getSampler(false, false, 0, false, 0);

        this.depthImage = createNearDepthImage(skipNear);
        this.farDepthImage = skipFarColored ? null : createFarDepthImage();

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

        // Depth-only opaque shadow pipeline (no fragment shader / no discard -> hardware fast-Z & Early-Z).
        PipelineConfig solidConfig = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "shadow_terrain_solid")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_VERTEX_BIT)
                        .addUniform("mat4", "ShadowVP")
                        .build())
                .addUB(PipelineConfigs.TERRAIN_UB2)
                .setPushConstants(PipelineConfigs.TERRAIN_PC)
                .build();

        this.shadowSolidPipeline = PipelineManager.createHybridPipeline(
                "shadow_terrain_solid",
                "hybrid",
                solidConfig,
                PipelineManager.getTerrainVertexFormat(),
                new int[0],
                DEPTH_FORMAT
        );

        // Depth-only instanced entity / block-entity proxy shadow pipeline.
        this.proxyBufferDesc = new StorageBufferDescriptor(1, "ShadowProxiesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        PipelineConfig proxyConfig = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "shadow_proxy")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_VERTEX_BIT)
                        .addUniform("mat4", "ShadowVP")
                        .build())
                .build();

        this.shadowProxyPipeline = PipelineManager.createHybridPipeline(
                "shadow_proxy",
                "hybrid",
                proxyConfig,
                CustomVertexFormat.NONE,
                new int[0],
                DEPTH_FORMAT,
                this.proxyBufferDesc
        );

        this.coloredShadowImage = createColoredShadowImage(skipFarColored);
        this.bakedSkipNear = skipNear;
        this.bakedSkipFarAndColored = skipFarColored;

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
        if (!Renderer.isRecording()) {
            return;
        }
        if (this.depthImage == null || this.shadowPipeline == null) {
            return;
        }

        boolean hasSkyLight = (level != null && getDimensionMode(level) == DIM_OVERWORLD);
        this.skyLightActive = hasSkyLight;
        if (!hasSkyLight) {
            this.sunColor.set(0.0f, 0.0f, 0.0f);
            this.sunIntensity = 0.0f;
            this.rawSunElevation = -1.0f;
            this.hasColoredGlassInRange = false;
            this.farActive = false;
            this.lastProxyCount = 0;
            this.lastProxyDataPtr = 0L;
            clearShadowImagesIfNeeded(!this.clearedForNoSky);
            this.clearedForNoSky = true;
            return;
        }
        this.clearedForNoSky = false;

        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        SectionGrid sectionGrid = worldRenderer.getSectionGrid();
        if (sectionGrid == null) {
            this.farActive = false;
            clearShadowImagesIfNeeded(false);
            return;
        }

        int levelMinY = level.getMinY();
        updateShadowMatrix(level, camX, camY, camZ, partialTick);
        if (this.bakedSkipNear) {
            this.farActive = false;
            this.hasColoredGlassInRange = false;
            this.prevHasColoredGlass = false;
            this.farCamOffset.zero();
            int frameIndex = Renderer.getCurrentFrame();
            int proxyCount = gatherShadowProxies(level, frameIndex, camX, camY, camZ, partialTick);
            StorageBuffer lastProxyBuf = (proxyCount > 0) ? getProxyBuffer(frameIndex) : null;
            this.lastProxyCount = (lastProxyBuf != null) ? proxyCount : 0;
            this.lastProxyDataPtr = (lastProxyBuf != null) ? lastProxyBuf.getDataPtr() : 0L;
            clearShadowImagesIfNeeded(false);
            return;
        }

        if (this.bakedSkipFarAndColored) {
            this.farActive = false;
            this.hasColoredGlassInRange = false;
            this.farCamOffset.zero();
        } else {
            this.farCamOffset.set((float) (camX - this.farCamX), (float) (camY - this.farCamY), (float) (camZ - this.farCamZ));
        }
        boolean refreshFar = !this.bakedSkipFarAndColored
                && this.farDepthImage != null
                && (!this.farInitialized
                    || this.shadowSunStepped
                    || (this.farFrameCounter & 3) == 0
                    || this.farCamOffset.lengthSquared() > 64.0f
                    || this.farDepthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
        this.farFrameCounter++;

        Renderer renderer = Renderer.getInstance();
        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        int frameIndex = Renderer.getCurrentFrame();

        renderer.endRenderPass(cmd);
        renderer.setActiveTargetSignature(2);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.SHADOW_MAP);
        Renderer.pushDebugSection("Hybrid_ShadowMap");
        try {
            // Cascade 1 (Far, amortized 2048^2, up to +-256m)
            if (refreshFar) {
                Minecraft mc = Minecraft.getInstance();
                float renderDistBlocks = (mc != null && mc.options != null)
                        ? mc.options.getEffectiveRenderDistance() * 16.0f
                        : FAR_DISTANCE;
                float farDist = Math.clamp(renderDistBlocks, 96.0f, FAR_DISTANCE);
                buildSnappedOrthoMatrix(this.shadowSunDir, camX, camY, camZ, farDist, FAR_RESOLUTION, FAR_Z_NEAR, FAR_Z_FAR,
                        this.farShadowView, this.farShadowProj, this.farShadowVP);
                this.farCamX = camX;
                this.farCamY = camY;
                this.farCamZ = camZ;
                this.farCamOffset.zero();
                this.farInitialized = true;
                this.farActive = true;

                gatherVisibleSectionsForFrustum(sectionGrid, levelMinY, camX, camY, camZ,
                        farDist, FAR_Z_NEAR, FAR_Z_FAR, this.farShadowView, this.farShadowVP, false);
                this.farShadowVP.getToAddress(shadowVPBuffer.ptr);
                try (MemoryStack stack = stackPush()) {
                    boolean prevDyn = renderer.isDynamicRenderingActive();
                    beginDepthDynamicRendering(cmd, stack, this.farDepthImage, this.farDepthImage.width);
                    try {
                        drawShadowGeometry(renderer, cmd, camX, camY, camZ, getFarIndirectBuffer(frameIndex));
                    } finally {
                        try {
                            vkCmdEndRenderingKHR(cmd);
                        } finally {
                            renderer.setDynamicRenderingActive(prevDyn);
                        }
                    }
                    transitionDepthToShaderRead(cmd, stack, this.farDepthImage);
                }
                clearAreaQueues();
                this.shadowVP.getToAddress(shadowVPBuffer.ptr);
            }

            // Cascade 0 (Near, every frame, 4096^2, +-64m)
            gatherVisibleSectionsForFrustum(sectionGrid, levelMinY, camX, camY, camZ,
                    DISTANCE, SHADOW_Z_NEAR, SHADOW_Z_FAR, this.shadowView, this.shadowVP, !this.bakedSkipFarAndColored);
            int proxyCount = gatherShadowProxies(level, frameIndex, camX, camY, camZ, partialTick);
            StorageBuffer lastProxyBuf = (proxyCount > 0) ? getProxyBuffer(frameIndex) : null;
            this.lastProxyCount = (lastProxyBuf != null) ? proxyCount : 0;
            this.lastProxyDataPtr = (lastProxyBuf != null) ? lastProxyBuf.getDataPtr() : 0L;

            try (MemoryStack stack = stackPush()) {
                boolean prevDyn = renderer.isDynamicRenderingActive();
                beginDepthDynamicRendering(cmd, stack, this.depthImage, this.depthImage.width);
                try {
                    drawShadowGeometry(renderer, cmd, camX, camY, camZ, getIndirectBuffer(frameIndex));
                    drawShadowProxies(renderer, cmd, frameIndex, proxyCount);
                } finally {
                    try {
                        vkCmdEndRenderingKHR(cmd);
                    } finally {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
                transitionDepthToShaderRead(cmd, stack, this.depthImage);

                if (this.bakedSkipFarAndColored) {
                    this.hasColoredGlassInRange = false;
                }
                boolean needColoredClear = this.bakedSkipFarAndColored
                        ? (!this.coloredClearedOnce
                            || (this.coloredShadowImage != null && this.coloredShadowImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED))
                        : (this.hasColoredGlassInRange
                            || this.prevHasColoredGlass
                            || !this.coloredClearedOnce
                            || (this.coloredShadowImage != null && this.coloredShadowImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED));
                if (needColoredClear && this.coloredShadowImage != null) {
                    prevDyn = renderer.isDynamicRenderingActive();
                    beginColoredDynamicRendering(cmd, stack);
                    try {
                        if (!this.bakedSkipFarAndColored && this.hasColoredGlassInRange) {
                            drawColoredShadowGeometry(renderer, cmd, camX, camY, camZ);
                        }
                    } finally {
                        try {
                            vkCmdEndRenderingKHR(cmd);
                        } finally {
                            renderer.setDynamicRenderingActive(prevDyn);
                        }
                    }
                    transitionColoredToShaderRead(cmd, stack);
                    this.coloredClearedOnce = true;
                }
                this.prevHasColoredGlass = !this.bakedSkipFarAndColored && this.hasColoredGlassInRange;
            }
        } finally {
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.SHADOW_MAP);
            renderer.setActiveTargetSignature(0);
            clearAreaQueues();
        }
    }

    public void resetTracking() {
        this.lastDayTime = Long.MIN_VALUE;
        this.lastDayTimeAdvanceNs = 0L;
        this.lastMatrixUpdateNs = 0L;
        this.daylightAdvancing = false;
        this.smoothDayTime = 0.0;
        this.shadowSunInitialized = false;
        this.shadowSunStepped = true;
        this.hasAnchor = false;
        this.farInitialized = false;
        this.farActive = false;
        this.farFrameCounter = 0;
        this.farCamOffset.zero();
        this.coloredClearedOnce = false;
        this.prevHasColoredGlass = false;
        this.hasColoredGlassInRange = false;
        this.skyLightActive = true;
        this.clearedForNoSky = false;
        this.lastProxyCount = 0;
        this.lastProxyDataPtr = 0L;
        Arrays.fill(this.beBoundsCache, null);
    }

    private void clearShadowImagesIfNeeded(boolean forceDepthClear) {
        boolean needDepthClear = this.depthImage != null
                && (forceDepthClear || this.depthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
        boolean needFarDepthClear = this.farDepthImage != null
                && (forceDepthClear || this.farDepthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
        boolean needColorClear = this.coloredShadowImage != null
                && (!this.coloredClearedOnce || this.coloredShadowImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
        if (!needDepthClear && !needFarDepthClear && !needColorClear) {
            return;
        }
        Renderer renderer = Renderer.getInstance();
        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        renderer.endRenderPass(cmd);
        renderer.setActiveTargetSignature(2);
        try (MemoryStack stack = stackPush()) {
            if (needDepthClear) {
                boolean prevDyn = renderer.isDynamicRenderingActive();
                beginDepthDynamicRendering(cmd, stack, this.depthImage, this.depthImage.width);
                try {
                    // Clear-only pass
                } finally {
                    try {
                        vkCmdEndRenderingKHR(cmd);
                    } finally {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
                transitionDepthToShaderRead(cmd, stack, this.depthImage);
            }
            if (needFarDepthClear) {
                boolean prevDyn = renderer.isDynamicRenderingActive();
                beginDepthDynamicRendering(cmd, stack, this.farDepthImage, this.farDepthImage.width);
                try {
                    // Clear-only pass
                } finally {
                    try {
                        vkCmdEndRenderingKHR(cmd);
                    } finally {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
                transitionDepthToShaderRead(cmd, stack, this.farDepthImage);
            }
            if (needColorClear) {
                boolean prevDyn = renderer.isDynamicRenderingActive();
                beginColoredDynamicRendering(cmd, stack);
                try {
                    // Clear-only pass
                } finally {
                    try {
                        vkCmdEndRenderingKHR(cmd);
                    } finally {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
                transitionColoredToShaderRead(cmd, stack);
                this.coloredClearedOnce = true;
                this.prevHasColoredGlass = false;
            }
        }
        renderer.setActiveTargetSignature(0);
    }

    private void updateShadowMatrix(ClientLevel level, double camX, double camY, double camZ, float partialTick) {
        // Advance smoothDayTime smoothly via wall-clock dt using an EMA-estimated TPS when daylight cycle
        // is running, eliminating 20Hz DeltaTracker partialTick phase jumps that vibrate shadow edges.
        long dayTime = level.getDayTime();
        long nowNs = System.nanoTime();
        double dtSec = this.lastMatrixUpdateNs != 0L
                ? Math.clamp((nowNs - this.lastMatrixUpdateNs) * 1.0e-9, 0.001, 0.5)
                : 0.0;
        this.lastMatrixUpdateNs = nowNs;

        boolean paused = Minecraft.getInstance().isPaused();

        if (this.lastDayTime == Long.MIN_VALUE) {
            this.lastDayTime = dayTime;
            this.lastDayTimeAdvanceNs = nowNs;
            this.daylightAdvancing = false;
            this.smoothDayTime = (double) dayTime;
        } else if (paused) {
            this.lastDayTimeAdvanceNs = nowNs;
            if (dayTime != this.lastDayTime) {
                this.lastDayTime = dayTime;
                this.smoothDayTime = (double) dayTime;
            }
        } else {
            long delta = dayTime - this.lastDayTime;
            if (delta > 0L && delta <= 2L) {
                this.lastDayTime = dayTime;
                this.lastDayTimeAdvanceNs = nowNs;
                this.daylightAdvancing = true;
            } else if (delta != 0L) {
                this.lastDayTime = dayTime;
                this.lastDayTimeAdvanceNs = nowNs;
                this.daylightAdvancing = false;
                this.smoothDayTime = (double) dayTime;
            } else if ((nowNs - this.lastDayTimeAdvanceNs) > TICK_IDLE_THRESHOLD_NS) {
                this.daylightAdvancing = false;
            }

            if (this.daylightAdvancing && dtSec > 0.0) {
                // Smooth nominal-20-TPS PLL without frame-quantized estimatedTps wobble or 20Hz hard clamping.
                this.smoothDayTime += dtSec * 20.0;
                double drift = ((double) dayTime + 0.5) - this.smoothDayTime;
                if (Math.abs(drift) > 20.0) {
                    this.smoothDayTime = (double) dayTime;
                } else {
                    double nudgeAlpha = 1.0 - Math.exp(-1.5 * dtSec);
                    this.smoothDayTime += drift * nudgeAlpha;
                }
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

        MemoryUtil.memPutFloat(sunDirectionBuffer.ptr, this.sunDirection.x);
        MemoryUtil.memPutFloat(sunDirectionBuffer.ptr + 4L, this.sunDirection.y);
        MemoryUtil.memPutFloat(sunDirectionBuffer.ptr + 8L, this.sunDirection.z);

        // Quantize shadow-map sun direction in ~0.14 deg steps while keeping sky sunDirection smooth,
        // so light-space texel snapping stays mathematically rock-solid between steps.
        float elevSign = this.rawSunElevation > 0.0f ? 1.0f : -1.0f;
        this.shadowSunStepped = !this.shadowSunInitialized
                || elevSign != this.prevShadowRawElevSign
                || this.shadowSunDir.dot(this.sunDirection) < SHADOW_SUN_STEP_COS;
        if (this.shadowSunStepped) {
            this.shadowSunDir.set(this.sunDirection);
            this.prevShadowRawElevSign = elevSign;
            this.shadowSunInitialized = true;
        }

        // Hysteresis local anchor (snapped to 64 blocks, only updated when > 128m away)
        // prevents world-origin lever arm from amplifying sun rotation errors at high coordinates.
        if (!this.hasAnchor
                || Math.abs(camX - this.anchorX) > 128.0
                || Math.abs(camY - this.anchorY) > 128.0
                || Math.abs(camZ - this.anchorZ) > 128.0) {
            this.anchorX = Math.floor(camX / 64.0) * 64.0;
            this.anchorY = Math.floor(camY / 64.0) * 64.0;
            this.anchorZ = Math.floor(camZ / 64.0) * 64.0;
            this.hasAnchor = true;
            this.farInitialized = false;
        }

        buildSnappedOrthoMatrix(this.shadowSunDir, camX, camY, camZ, DISTANCE, this.resolution, SHADOW_Z_NEAR, SHADOW_Z_FAR,
                this.shadowView, this.shadowProj, this.shadowVP);
        this.shadowVP.getToAddress(shadowVPBuffer.ptr);
    }

    private void buildSnappedOrthoMatrix(
            Vector3f sunDir, double camX, double camY, double camZ,
            float distance, int resolution, float zNear, float zFar,
            Matrix4f outView, Matrix4f outProj, Matrix4f outVP
    ) {
        final double upX = 0.0;
        final double upY = 0.0;
        final double upZ = 1.0;

        outView.identity().lookAlong(-sunDir.x, -sunDir.y, -sunDir.z, (float) upX, (float) upY, (float) upZ);

        double fx = -sunDir.x;
        double fy = -sunDir.y;
        double fz = -sunDir.z;
        double invFLen = 1.0 / Math.sqrt(fx * fx + fy * fy + fz * fz);
        fx *= invFLen;
        fy *= invFLen;
        fz *= invFLen;

        double rx = fy * upZ - fz * upY;
        double ry = fz * upX - fx * upZ;
        double rz = fx * upY - fy * upX;
        double invRLen = 1.0 / Math.sqrt(rx * rx + ry * ry + rz * rz);
        rx *= invRLen;
        ry *= invRLen;
        rz *= invRLen;

        double ux = ry * fz - rz * fy;
        double uy = rz * fx - rx * fz;
        double uz = rx * fy - ry * fx;

        double relCamX = camX - this.anchorX;
        double relCamY = camY - this.anchorY;
        double relCamZ = camZ - this.anchorZ;
        double rawLightX = rx * relCamX + ry * relCamY + rz * relCamZ;
        double rawLightY = ux * relCamX + uy * relCamY + uz * relCamZ;

        double texelSize = (2.0 * distance) / resolution;
        double snappedLightX = Math.floor(rawLightX / texelSize) * texelSize;
        double snappedLightY = Math.floor(rawLightY / texelSize) * texelSize;
        float offsetX = (float) (rawLightX - snappedLightX);
        float offsetY = (float) (rawLightY - snappedLightY);

        outView.m30(offsetX);
        outView.m31(offsetY);
        outView.m32(0.0f);

        outProj.identity().orthoSymmetric(2.0f * distance, 2.0f * distance, zNear, zFar, true);
        outProj.mul(outView, outVP);
    }

    private void gatherVisibleSectionsForFrustum(
            SectionGrid sectionGrid, int levelMinY,
            double camX, double camY, double camZ,
            float distance, float zNear, float zFar,
            Matrix4f viewMat, Matrix4f vpMat, boolean collectColored
    ) {
        int gridHalf = (sectionGrid.getGridWidth() - 1) >> 1;
        int camSecX = Mth.floor(camX) >> 4;
        int camSecZ = Mth.floor(camZ) >> 4;
        int gridHeight = sectionGrid.getGridHeight();

        final float vm00 = viewMat.m00(), vm01 = viewMat.m01(), vm02 = viewMat.m02();
        final float vm20 = viewMat.m20(), vm21 = viewMat.m21(), vm22 = viewMat.m22();
        final float halfSpanX = distance * (Math.abs(vm00) + Math.abs(vm01)) + 16.0f;
        final float halfSpanZ = distance * (Math.abs(vm20) + Math.abs(vm21)) + 16.0f;
        final float zMinX = Math.min(-zFar * vm02, -zNear * vm02);
        final float zMaxX = Math.max(-zFar * vm02, -zNear * vm02);
        final float zMinZ = Math.min(-zFar * vm22, -zNear * vm22);
        final float zMaxZ = Math.max(-zFar * vm22, -zNear * vm22);

        int minSecX = Math.max(camSecX - gridHalf, Mth.floor(camX - halfSpanX + zMinX) >> 4);
        int maxSecX = Math.min(camSecX + gridHalf, Mth.floor(camX + halfSpanX + zMaxX) >> 4);
        int minSecZ = Math.max(camSecZ - gridHalf, Mth.floor(camZ - halfSpanZ + zMinZ) >> 4);
        int maxSecZ = Math.min(camSecZ + gridHalf, Mth.floor(camZ + halfSpanZ + zMaxZ) >> 4);

        final float m00 = vpMat.m00(), m10 = vpMat.m10(), m20 = vpMat.m20(), m30 = vpMat.m30();
        final float m01 = vpMat.m01(), m11 = vpMat.m11(), m21 = vpMat.m21(), m31 = vpMat.m31();
        final float m02 = vpMat.m02(), m12 = vpMat.m12(), m22 = vpMat.m22(), m32 = vpMat.m32();
        final float ex = (Math.abs(m00) + Math.abs(m10) + Math.abs(m20)) * 8.0f + 0.001f;
        final float ey = (Math.abs(m01) + Math.abs(m11) + Math.abs(m21)) * 8.0f + 0.001f;
        final float ez = (Math.abs(m02) + Math.abs(m12) + Math.abs(m22)) * 8.0f + 0.001f;

        final double sinSunY = Math.abs(this.shadowSunDir.y);
        final double cosSunY = Math.sqrt(Math.max(0.0, 1.0 - sinSunY * sinSunY));
        final double minCasterTopY = camY - (distance * cosSunY + zFar * sinSunY) - 16.0;
        final int minSecY = Math.max(0, (Mth.floor(minCasterTopY) - levelMinY) >> 4);

        final int stepX = this.shadowSunDir.x >= 0.0f ? -1 : 1;
        final int startX = stepX < 0 ? maxSecX : minSecX;
        final int endX = stepX < 0 ? minSecX - 1 : maxSecX + 1;
        final int stepZ = this.shadowSunDir.z >= 0.0f ? -1 : 1;
        final int startZ = stepZ < 0 ? maxSecZ : minSecZ;
        final int endZ = stepZ < 0 ? minSecZ - 1 : maxSecZ + 1;

        this.activeAreaCount = 0;

        if (collectColored) {
            this.hasColoredGlassInRange = false;
        }
        for (int sx = startX; sx != endX; sx += stepX) {
            for (int sz = startZ; sz != endZ; sz += stepZ) {
                for (int sy = gridHeight - 1; sy >= minSecY; sy--) {
                    RenderSection section = sectionGrid.getSectionAtSectionPos(sx, sy, sz);
                    if (section == null || section.isCompletelyEmpty()
                            || (section.xOffset >> 4) != sx || (section.zOffset >> 4) != sz
                            || (section.yOffset + 16) < minCasterTopY) {
                        continue;
                    }

                    float dx = (float) ((section.xOffset + 8.0) - camX);
                    float dy = (float) ((section.yOffset + 8.0) - camY);
                    float dz = (float) ((section.zOffset + 8.0) - camZ);
                    float cx = m00 * dx + m10 * dy + m20 * dz + m30;
                    if (cx + ex < -1.0f || cx - ex > 1.0f) {
                        continue;
                    }
                    float cy = m01 * dx + m11 * dy + m21 * dz + m31;
                    if (cy + ey < -1.0f || cy - ey > 1.0f) {
                        continue;
                    }
                    float cz = m02 * dx + m12 * dy + m22 * dz + m32;
                    if (cz + ez < 0.0f || cz - ez > 1.0f) {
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

                    if (collectColored) {
                        VoxelSectionData vox = section.getVoxelSectionData();
                        if (vox != null && vox.hasColoredGlass && area.getDrawBuffers().hasRenderType(TerrainRenderType.TRANSLUCENT)) {
                            getColoredQueueForArea(area).add(section);
                            this.hasColoredGlassInRange = true;
                        }
                    }
                }
            }
        }

        final float sdx = this.shadowSunDir.x;
        final float sdy = this.shadowSunDir.y;
        final float sdz = this.shadowSunDir.z;
        for (int i = 1; i < this.activeAreaCount; i++) {
            ChunkArea key = this.activeAreas[i];
            var kp = key.getPosition();
            float keyProj = kp.x * sdx + kp.y * sdy + kp.z * sdz;
            int j = i - 1;
            while (j >= 0) {
                var jp = this.activeAreas[j].getPosition();
                if ((jp.x * sdx + jp.y * sdy + jp.z * sdz) >= keyProj) {
                    break;
                }
                this.activeAreas[j + 1] = this.activeAreas[j];
                j--;
            }
            this.activeAreas[j + 1] = key;
        }
    }

    private StaticQueue<RenderSection> getColoredQueueForArea(ChunkArea area) {
        if (area.index >= this.coloredAreaQueues.length) {
            int newSize = Math.max(area.index + 1, Math.max(64, this.coloredAreaQueues.length * 2));
            this.coloredAreaQueues = Arrays.copyOf(this.coloredAreaQueues, newSize);
        }
        StaticQueue<RenderSection> queue = this.coloredAreaQueues[area.index];
        if (queue == null) {
            queue = new StaticQueue<>(512);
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

    private void beginDepthDynamicRendering(VkCommandBuffer cmd, MemoryStack stack, VulkanImage target, int resolution) {
        int currentLayout = target.getCurrentLayout();
        long srcStage = currentLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;

        // LOAD_OP_CLEAR discards prior contents, so transition from UNDEFINED with srcAccess=0
        // to allow hardware fast-clear / ZCull metadata discard.
        target.transitionLayout2(
                stack, cmd,
                srcStage, 0L,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );

        VkRenderingAttachmentInfo depthAttachment = VkRenderingAttachmentInfo.calloc(stack);
        depthAttachment.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        depthAttachment.imageView(target.getImageView());
        depthAttachment.imageLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        depthAttachment.loadOp(VK_ATTACHMENT_LOAD_OP_CLEAR);
        depthAttachment.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
        depthAttachment.clearValue().depthStencil().set(1.0f, 0);

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(resolution, resolution);

        VkRenderingInfo renderingInfo = VkRenderingInfo.calloc(stack);
        renderingInfo.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        renderingInfo.renderArea(renderArea);
        renderingInfo.layerCount(1);
        renderingInfo.pDepthAttachment(depthAttachment);

        Renderer renderer = Renderer.getInstance();
        boolean prevDyn = renderer != null && renderer.isDynamicRenderingActive();
        vkCmdBeginRenderingKHR(cmd, renderingInfo);
        if (renderer != null) {
            renderer.setDynamicRenderingActive(true);
        }

        boolean needsCleanup = true;
        try {
            VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
            viewport.x(0.0f);
            viewport.y(resolution);
            viewport.width(resolution);
            viewport.height(-resolution);
            viewport.minDepth(0.0f);
            viewport.maxDepth(1.0f);
            vkCmdSetViewport(cmd, 0, viewport);

            VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
            scissor.offset().set(0, 0);
            scissor.extent().set(resolution, resolution);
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

    private void drawShadowGeometry(Renderer renderer, VkCommandBuffer cmd, double camX, double camY, double camZ, IndirectBuffer indirectBuffer) {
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
        VRenderSystem.colorMask(false, false, false, false);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(org.lwjgl.opengl.GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(org.lwjgl.opengl.GL11.GL_FILL);

        TextureManager textureManager = Minecraft.getInstance().getTextureManager();
        AbstractTexture atlasTexture = textureManager.getTexture(TextureAtlas.LOCATION_BLOCKS);
        var texView = atlasTexture.getTextureView();
        var atlasGpuTex = (VkGpuTexture) texView.texture();
        VulkanImage atlasImage = atlasGpuTex.getVulkanImage();
        long prevAtlasSampler = atlasImage.getSampler();
        atlasImage.setSampler(this.atlasCutoutSampler);
        VRenderSystem.setShaderTexture(0, texView);

        try {
            VRenderSystem.setTextureSize(texView.getWidth(0), texView.getHeight(0));

            var quadsIndexBuffer = Renderer.getDrawer().getQuadsIndexBuffer();
            IndexBuffer indexBuffer = quadsIndexBuffer.getIndexBuffer();
            Renderer.getDrawer().bindIndexBuffer(cmd, indexBuffer, indexBuffer.indexType.value);
            int maxAutoIndexCount = (int) (indexBuffer.getBufferSize() / indexBuffer.indexType.size);

            indirectBuffer.reset();

            long currentTimeMs = System.currentTimeMillis();
            float fadeTime = Minecraft.getInstance().options.chunkSectionFadeInTime().get().floatValue();
            int fadeTimeMs = (int) (fadeTime * 1000);
            float fadeTimeInv = fadeTime > 0 ? 1.0f / (fadeTime * 1000.0f) : 1.0f;

            Set<TerrainRenderType> allowedRenderTypes = TerrainRenderType.useCompactOpaqueLayer()
                    ? TerrainRenderType.COMPACT_RENDER_TYPES
                    : TerrainRenderType.SEMI_COMPACT_RENDER_TYPES;

            GraphicsPipeline activePipeline = null;
            for (TerrainRenderType renderType : allowedRenderTypes) {
                if (renderType == TerrainRenderType.TRANSLUCENT || renderType == TerrainRenderType.TRIPWIRE) {
                    continue;
                }
                renderType.setCutoutUniform();

                // Keep cull disabled for SOLID so downward-facing cave ceilings cast watertight shadows,
                // but enable hardware backface culling for CUTOUT (closed leaf cubes + double-sided grass/flowers)
                // to cut alpha-tested shadow fragment work nearly in half.
                if (renderType == TerrainRenderType.SOLID) {
                    VRenderSystem.disableCull();
                } else {
                    VRenderSystem.enableCull();
                }

                GraphicsPipeline targetPipeline = (renderType == TerrainRenderType.SOLID && this.shadowSolidPipeline != null)
                        ? this.shadowSolidPipeline
                        : this.shadowPipeline;
                if (targetPipeline != activePipeline) {
                    activePipeline = targetPipeline;
                    renderer.bindGraphicsPipeline(activePipeline);
                    if (activePipeline == this.shadowPipeline) {
                        VTextureSelector.bindShaderTextures(activePipeline);
                    }
                }
                UBO sectionData = activePipeline.getUBO(2);
                sectionData.setUseGlobalBuffer(false);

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
                            cmd, activePipeline, renderType,
                            sectionData,
                            camX, camY, camZ,
                            currentTimeMs, fadeTimeMs, fadeTimeInv
                    );
                    renderer.uploadAndBindUBOs(activePipeline);
                    drawBuffers.buildShadowBatchesIndirect(indirectBuffer, queue, renderType, maxAutoIndexCount);
                }
            }
            indirectBuffer.submitUploads();

            VRenderSystem.setModelOffset(0.0f, 0.0f, 0.0f);
            renderer.pushConstants(activePipeline != null ? activePipeline : this.shadowPipeline);
            VkGlFramebuffer.resetBoundFramebuffer();
        } finally {
            VRenderSystem.colorMask(true, true, true, true);
            atlasImage.setSampler(prevAtlasSampler);
            VRenderSystem.enableCull();
        }
    }

    private void transitionDepthToShaderRead(VkCommandBuffer cmd, MemoryStack stack, VulkanImage target) {
        target.transitionLayout2(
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
        long srcStage = currentLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
        this.coloredShadowImage.transitionLayout2(
                stack, cmd,
                srcStage, 0L,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );

        VkRenderingAttachmentInfo.Buffer colorAttachment = VkRenderingAttachmentInfo.calloc(1, stack);
        colorAttachment.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        colorAttachment.imageView(this.coloredShadowImage.getImageView());
        colorAttachment.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        colorAttachment.loadOp(VK_ATTACHMENT_LOAD_OP_CLEAR);
        colorAttachment.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
        colorAttachment.clearValue().color().float32(0, 1.0f).float32(1, 1.0f).float32(2, 1.0f).float32(3, 1.0f);

        int cw = this.coloredShadowImage.width;
        int ch = this.coloredShadowImage.height;

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(cw, ch);

        VkRenderingInfo renderingInfo = VkRenderingInfo.calloc(stack);
        renderingInfo.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        renderingInfo.renderArea(renderArea);
        renderingInfo.layerCount(1);
        renderingInfo.pColorAttachments(colorAttachment);

        Renderer renderer = Renderer.getInstance();
        boolean prevDyn = renderer != null && renderer.isDynamicRenderingActive();
        vkCmdBeginRenderingKHR(cmd, renderingInfo);
        if (renderer != null) {
            renderer.setDynamicRenderingActive(true);
        }

        boolean needsCleanup = true;
        try {
            VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
            viewport.x(0.0f);
            viewport.y(ch);
            viewport.width(cw);
            viewport.height(-ch);
            viewport.minDepth(0.0f);
            viewport.maxDepth(1.0f);
            vkCmdSetViewport(cmd, 0, viewport);

            VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
            scissor.offset().set(0, 0);
            scissor.extent().set(cw, ch);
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
            VRenderSystem.glBlendFuncSeparate(org.lwjgl.opengl.GL11.GL_SRC_ALPHA, org.lwjgl.opengl.GL11.GL_ONE_MINUS_SRC_ALPHA,
                    org.lwjgl.opengl.GL11.GL_ONE, org.lwjgl.opengl.GL11.GL_ZERO);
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

    private int gatherShadowProxies(ClientLevel level, int frameIndex, double camX, double camY, double camZ, float partialTick) {
        if (level == null || !this.skyLightActive || this.shadowProxyPipeline == null) {
            return 0;
        }
        StorageBuffer proxyBuf = getProxyBuffer(frameIndex);
        if (proxyBuf == null) {
            return 0;
        }
        long basePtr = proxyBuf.getDataPtr();
        final double maxDistSq = (double) DISTANCE * (double) DISTANCE;

        final float m00 = this.shadowVP.m00(), m10 = this.shadowVP.m10(), m20 = this.shadowVP.m20(), m30 = this.shadowVP.m30();
        final float m01 = this.shadowVP.m01(), m11 = this.shadowVP.m11(), m21 = this.shadowVP.m21(), m31 = this.shadowVP.m31();
        final float m02 = this.shadowVP.m02(), m12 = this.shadowVP.m12(), m22 = this.shadowVP.m22(), m32 = this.shadowVP.m32();
        final float absM00 = Math.abs(m00), absM10 = Math.abs(m10), absM20 = Math.abs(m20);
        final float absM01 = Math.abs(m01), absM11 = Math.abs(m11), absM21 = Math.abs(m21);
        final float absM02 = Math.abs(m02), absM12 = Math.abs(m12), absM22 = Math.abs(m22);

        int count = 0;

        Minecraft mc = Minecraft.getInstance();
        boolean firstPerson = mc != null && mc.options != null && mc.options.getCameraType().isFirstPerson();
        Entity cameraEntity = mc != null ? mc.getCameraEntity() : null;

        for (Entity entity : level.entitiesForRendering()) {
            if (count >= MAX_PROXIES) {
                break;
            }
            if (entity == null || entity.isRemoved() || entity.isInvisible()) {
                continue;
            }
            if (entity instanceof ExperienceOrb || entity instanceof AreaEffectCloud || entity instanceof Display) {
                continue;
            }
            if (firstPerson && entity == cameraEntity) {
                continue;
            }

            double ix = Mth.lerp(partialTick, entity.xo, entity.getX());
            double iy = Mth.lerp(partialTick, entity.yo, entity.getY());
            double iz = Mth.lerp(partialTick, entity.zo, entity.getZ());
            double dx = ix - camX;
            double dy = iy - camY;
            double dz = iz - camZ;
            if ((dx * dx + dy * dy + dz * dz) > maxDistSq) {
                continue;
            }

            AABB bb = entity.getBoundingBox();
            double shiftX = (ix - entity.getX()) - camX;
            double shiftY = (iy - entity.getY()) - camY;
            double shiftZ = (iz - entity.getZ()) - camZ;
            float minX = (float) (bb.minX + shiftX);
            float minY = (float) (bb.minY + shiftY);
            float minZ = (float) (bb.minZ + shiftZ);
            float maxX = (float) (bb.maxX + shiftX);
            float maxY = (float) (bb.maxY + shiftY);
            float maxZ = (float) (bb.maxZ + shiftZ);

            float wx = maxX - minX;
            float wz = maxZ - minZ;
            float insetX = Math.min(ENTITY_PROXY_XZ_INSET, wx * 0.35f);
            float insetZ = Math.min(ENTITY_PROXY_XZ_INSET, wz * 0.35f);
            minX += insetX;
            maxX -= insetX;
            minZ += insetZ;
            maxZ -= insetZ;

            if (writeProxyBoxIfVisible(basePtr, count, minX, minY, minZ, maxX, maxY, maxZ,
                    m00, m10, m20, m30, m01, m11, m21, m31, m02, m12, m22, m32,
                    absM00, absM10, absM20, absM01, absM11, absM21, absM02, absM12, absM22)) {
                count++;
            }
        }

        for (int i = 0; i < this.activeAreaCount && count < MAX_PROXIES; i++) {
            ChunkArea area = this.activeAreas[i];
            if (area == null || area.index >= this.areaQueues.length) {
                continue;
            }
            StaticQueue<RenderSection> queue = this.areaQueues[area.index];
            if (queue == null || queue.size() == 0) {
                continue;
            }
            for (RenderSection section : queue) {
                if (count >= MAX_PROXIES) {
                    break;
                }
                CompiledSection compiled = section.getCompiledSection();
                if (compiled == null || compiled == CompiledSection.UNCOMPILED) {
                    continue;
                }
                List<BlockEntity> blockEntities = compiled.getBlockEntities();
                for (BlockEntity be : blockEntities) {
                    if (count >= MAX_PROXIES) {
                        break;
                    }
                    if (be == null || be.isRemoved()) {
                        continue;
                    }
                    BlockPos pos = be.getBlockPos();
                    double dx = (pos.getX() + 0.5) - camX;
                    double dy = (pos.getY() + 0.5) - camY;
                    double dz = (pos.getZ() + 0.5) - camZ;
                    if ((dx * dx + dy * dy + dz * dz) > maxDistSq) {
                        continue;
                    }
                    BlockState state = be.getBlockState();
                    if (state.isSolidRender()) {
                        continue;
                    }
                    AABB bb = resolveBlockEntityBounds(level, pos, state);
                    if (bb == EMPTY_AABB_SENTINEL) {
                        continue;
                    }
                    double shiftX = pos.getX() - camX;
                    double shiftY = pos.getY() - camY;
                    double shiftZ = pos.getZ() - camZ;
                    float minX = (float) (bb.minX + shiftX);
                    float minY = (float) (bb.minY + shiftY);
                    float minZ = (float) (bb.minZ + shiftZ);
                    float maxX = (float) (bb.maxX + shiftX);
                    float maxY = (float) (bb.maxY + shiftY);
                    float maxZ = (float) (bb.maxZ + shiftZ);

                    if (writeProxyBoxIfVisible(basePtr, count, minX, minY, minZ, maxX, maxY, maxZ,
                            m00, m10, m20, m30, m01, m11, m21, m31, m02, m12, m22, m32,
                            absM00, absM10, absM20, absM01, absM11, absM21, absM02, absM12, absM22)) {
                        count++;
                    }
                }
            }
        }

        return count;
    }

    private static boolean writeProxyBoxIfVisible(
            long basePtr, int index,
            float minX, float minY, float minZ,
            float maxX, float maxY, float maxZ,
            float m00, float m10, float m20, float m30,
            float m01, float m11, float m21, float m31,
            float m02, float m12, float m22, float m32,
            float absM00, float absM10, float absM20,
            float absM01, float absM11, float absM21,
            float absM02, float absM12, float absM22
    ) {
        if (maxX <= minX || maxY <= minY || maxZ <= minZ) {
            return false;
        }
        float cx = 0.5f * (minX + maxX);
        float cy = 0.5f * (minY + maxY);
        float cz = 0.5f * (minZ + maxZ);
        float hx = 0.5f * (maxX - minX);
        float hy = 0.5f * (maxY - minY);
        float hz = 0.5f * (maxZ - minZ);

        float ndcX = m00 * cx + m10 * cy + m20 * cz + m30;
        float ex = absM00 * hx + absM10 * hy + absM20 * hz + 0.001f;
        if (ndcX + ex < -1.0f || ndcX - ex > 1.0f) {
            return false;
        }
        float ndcY = m01 * cx + m11 * cy + m21 * cz + m31;
        float ey = absM01 * hx + absM11 * hy + absM21 * hz + 0.001f;
        if (ndcY + ey < -1.0f || ndcY - ey > 1.0f) {
            return false;
        }
        float ndcZ = m02 * cx + m12 * cy + m22 * cz + m32;
        float ez = absM02 * hx + absM12 * hy + absM22 * hz + 0.001f;
        if (ndcZ + ez < 0.0f || ndcZ - ez > 1.0f) {
            return false;
        }

        long ptr = basePtr + (long) index * PROXY_STRIDE_BYTES;
        MemoryUtil.memPutFloat(ptr, minX);
        MemoryUtil.memPutFloat(ptr + 4L, minY);
        MemoryUtil.memPutFloat(ptr + 8L, minZ);
        MemoryUtil.memPutFloat(ptr + 12L, 0.0f);
        MemoryUtil.memPutFloat(ptr + 16L, maxX);
        MemoryUtil.memPutFloat(ptr + 20L, maxY);
        MemoryUtil.memPutFloat(ptr + 24L, maxZ);
        MemoryUtil.memPutFloat(ptr + 28L, 0.0f);
        return true;
    }

    private void drawShadowProxies(Renderer renderer, VkCommandBuffer cmd, int frameIndex, int proxyCount) {
        if (proxyCount <= 0 || this.shadowProxyPipeline == null || this.proxyBufferDesc == null) {
            return;
        }
        StorageBuffer proxyBuf = getProxyBuffer(frameIndex);
        if (proxyBuf == null) {
            return;
        }

        GlStateManager._disableBlend();
        VRenderSystem.enableCull();
        VRenderSystem.setDepthFun(VK_COMPARE_OP_LESS_OR_EQUAL);
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(true);
        VRenderSystem.colorMask(false, false, false, false);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(org.lwjgl.opengl.GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(org.lwjgl.opengl.GL11.GL_FILL);

        try {
            this.proxyBufferDesc.setBuffer(proxyBuf);
            renderer.bindGraphicsPipeline(this.shadowProxyPipeline);
            renderer.uploadAndBindUBOs(this.shadowProxyPipeline);
            vkCmdDraw(cmd, 36, proxyCount, 0, 0);
        } finally {
            VRenderSystem.colorMask(true, true, true, true);
        }
    }

    private StorageBuffer getProxyBuffer(int frameIndex) {
        int framesNum = Renderer.getFramesNum();
        if (framesNum <= 0 || frameIndex < 0 || frameIndex >= framesNum) {
            return null;
        }
        if (this.proxyBuffers == null || this.proxyBuffers.length != framesNum) {
            if (this.proxyBuffers != null) {
                for (StorageBuffer buf : this.proxyBuffers) {
                    if (buf != null) {
                        buf.scheduleFree();
                    }
                }
            }
            this.proxyBuffers = new StorageBuffer[framesNum];
            long bufferBytes = (long) MAX_PROXIES * PROXY_STRIDE_BYTES;
            for (int i = 0; i < framesNum; i++) {
                this.proxyBuffers[i] = new StorageBuffer("Hybrid ShadowProxies_" + i, bufferBytes, MemoryTypes.HOST_MEM);
            }
        }
        return this.proxyBuffers[frameIndex];
    }

    private AABB resolveBlockEntityBounds(ClientLevel level, BlockPos pos, BlockState state) {
        int stateId = Block.BLOCK_STATE_REGISTRY.getId(state);
        boolean canCache = stateId >= 0
                && !state.getBlock().hasDynamicShape()
                && !state.hasOffsetFunction()
                && !(state.getBlock() instanceof ShulkerBoxBlock);
        if (canCache) {
            if (stateId >= this.beBoundsCache.length) {
                int newLen = Math.max(Block.BLOCK_STATE_REGISTRY.size(), stateId + 1);
                this.beBoundsCache = Arrays.copyOf(this.beBoundsCache, newLen);
            }
            AABB cached = this.beBoundsCache[stateId];
            if (cached != null) {
                return cached;
            }
            VoxelShape shape = state.getShape(level, pos);
            AABB resolved = shape.isEmpty() ? EMPTY_AABB_SENTINEL : shape.bounds();
            this.beBoundsCache[stateId] = resolved;
            return resolved;
        }
        VoxelShape shape = state.getShape(level, pos);
        return shape.isEmpty() ? EMPTY_AABB_SENTINEL : shape.bounds();
    }

    private IndirectBuffer getIndirectBuffer(int frameIndex) {
        return getOrCreateIndirectBuffer(false, frameIndex);
    }

    private IndirectBuffer getFarIndirectBuffer(int frameIndex) {
        return getOrCreateIndirectBuffer(true, frameIndex);
    }

    private IndirectBuffer getOrCreateIndirectBuffer(boolean far, int frameIndex) {
        int framesNum = Renderer.getFramesNum();
        IndirectBuffer[] pool = far ? this.farIndirectBuffers : this.indirectBuffers;
        if (pool == null || pool.length != framesNum) {
            if (pool != null) {
                for (IndirectBuffer buf : pool) {
                    if (buf != null) {
                        buf.scheduleFree();
                    }
                }
            }
            pool = new IndirectBuffer[framesNum];
            for (int i = 0; i < framesNum; i++) {
                pool[i] = new IndirectBuffer(262144, MemoryTypes.HOST_MEM);
            }
            if (far) {
                this.farIndirectBuffers = pool;
            } else {
                this.indirectBuffers = pool;
            }
        }
        return pool[frameIndex];
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.farIndirectBuffers != null) {
            for (IndirectBuffer buf : this.farIndirectBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.farIndirectBuffers = null;
        }
        if (this.indirectBuffers != null) {
            for (IndirectBuffer buf : this.indirectBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.indirectBuffers = null;
        }
        if (this.proxyBuffers != null) {
            for (StorageBuffer buf : this.proxyBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.proxyBuffers = null;
        }
    }

    public void cleanUp() {
        if (this.farIndirectBuffers != null) {
            for (IndirectBuffer buf : this.farIndirectBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.farIndirectBuffers = null;
        }
        if (this.indirectBuffers != null) {
            for (IndirectBuffer buf : this.indirectBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.indirectBuffers = null;
        }
        if (this.proxyBuffers != null) {
            for (StorageBuffer buf : this.proxyBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.proxyBuffers = null;
        }
        if (this.shadowPipeline != null) {
            this.shadowPipeline.cleanUp();
            this.shadowPipeline = null;
        }
        if (this.shadowSolidPipeline != null) {
            this.shadowSolidPipeline.cleanUp();
            this.shadowSolidPipeline = null;
        }
        if (this.shadowProxyPipeline != null) {
            this.shadowProxyPipeline.cleanUp();
            this.shadowProxyPipeline = null;
        }
        this.proxyBufferDesc = null;
        if (this.coloredShadowPipeline != null) {
            this.coloredShadowPipeline.cleanUp();
            this.coloredShadowPipeline = null;
        }
        if (this.depthImage != null) {
            this.depthImage.free();
            this.depthImage = null;
        }
        if (this.farDepthImage != null) {
            this.farDepthImage.free();
            this.farDepthImage = null;
        }
        if (this.coloredShadowImage != null) {
            this.coloredShadowImage.free();
            this.coloredShadowImage = null;
        }
        clearAreaQueues();
        Arrays.fill(this.beBoundsCache, null);
    }

    public void syncResourcesForRtMode() {
        boolean wantSkipNear = HybridConfig.skipNearShadowMap();
        boolean wantSkipFarColored = HybridConfig.skipFarAndColoredShadows();
        if (this.shadowPipeline == null) {
            this.bakedSkipNear = wantSkipNear;
            this.bakedSkipFarAndColored = wantSkipFarColored;
            return;
        }
        if (wantSkipNear == this.bakedSkipNear && wantSkipFarColored == this.bakedSkipFarAndColored) {
            return;
        }

        if (wantSkipNear != this.bakedSkipNear || this.depthImage == null) {
            if (this.depthImage != null) {
                this.depthImage.free();
                this.depthImage = null;
            }
            this.depthImage = createNearDepthImage(wantSkipNear);
        }
        if (wantSkipFarColored != this.bakedSkipFarAndColored || (!wantSkipFarColored && this.farDepthImage == null)) {
            if (this.farDepthImage != null) {
                this.farDepthImage.free();
                this.farDepthImage = null;
            }
            if (!wantSkipFarColored) {
                this.farDepthImage = createFarDepthImage();
            }
        }
        if (wantSkipFarColored != this.bakedSkipFarAndColored || this.coloredShadowImage == null) {
            if (this.coloredShadowImage != null) {
                this.coloredShadowImage.free();
                this.coloredShadowImage = null;
            }
            this.coloredShadowImage = createColoredShadowImage(wantSkipFarColored);
        }

        this.bakedSkipNear = wantSkipNear;
        this.bakedSkipFarAndColored = wantSkipFarColored;
        resetTracking();

        String modeLabel = wantSkipNear
                ? "FULL-RT skip"
                : (wantSkipFarColored ? "HYBRID near-only" : "FULL CSM");
        Initializer.LOGGER.info(
                "[ShadowMap] Synced shadow resources for RT mode: {} (near={}x{}, far={}, colored={}x{})",
                modeLabel,
                this.depthImage != null ? this.depthImage.width : 0,
                this.depthImage != null ? this.depthImage.height : 0,
                this.farDepthImage != null ? (this.farDepthImage.width + "x" + this.farDepthImage.height) : "null",
                this.coloredShadowImage != null ? this.coloredShadowImage.width : 0,
                this.coloredShadowImage != null ? this.coloredShadowImage.height : 0
        );
    }

    public void resizeNearCascade(int newResolution) {
        int clamped = Math.clamp(newResolution, 1024, 8192);
        if (clamped == this.resolution && this.depthImage != null) {
            return;
        }
        this.resolution = clamped;
        if (this.bakedSkipNear) {
            return;
        }
        Vulkan.waitIdle();
        if (this.depthImage != null) {
            this.depthImage.free();
            this.depthImage = null;
        }
        this.depthImage = createNearDepthImage(false);
        resetTracking();
    }

    private VulkanImage createNearDepthImage(boolean skipNear) {
        int dim = skipNear ? 1 : this.resolution;
        VulkanImage image = VulkanImage.builder(dim, dim)
                .setName("Hybrid ShadowMap")
                .setFormat(DEPTH_FORMAT)
                .setUsage(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
        if (this.shadowSampler != VK_NULL_HANDLE) {
            image.setSampler(this.shadowSampler);
        }
        return image;
    }

    private VulkanImage createFarDepthImage() {
        VulkanImage image = VulkanImage.builder(FAR_RESOLUTION, FAR_RESOLUTION)
                .setName("Hybrid ShadowMapFar")
                .setFormat(DEPTH_FORMAT)
                .setUsage(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
        if (this.shadowSampler != VK_NULL_HANDLE) {
            image.setSampler(this.shadowSampler);
        }
        return image;
    }

    private VulkanImage createColoredShadowImage(boolean skipFarColored) {
        int dim = skipFarColored ? 1 : COLORED_RESOLUTION;
        return VulkanImage.builder(dim, dim)
                .setName("Hybrid ColoredShadowMap")
                .setFormat(COLORED_FORMAT)
                .setUsage(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    public int getResolution() {
        return this.resolution;
    }

    public VulkanImage getDepthImage() {
        return this.depthImage;
    }

    public VulkanImage getFarDepthImage() {
        return this.farDepthImage;
    }

    public Matrix4f getFarShadowVPMatrix() {
        return this.farShadowVP;
    }

    public Vector3f getFarCamOffset() {
        return this.farCamOffset;
    }

    public boolean isFarCascadeActive() {
        return this.farActive;
    }

    public VulkanImage getColoredShadowImage() {
        return this.coloredShadowImage;
    }

    public boolean hasColoredShadow() {
        return this.hasColoredGlassInRange;
    }

    public boolean isSkyLightActive() {
        return this.skyLightActive;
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

    public int getProxyCount() {
        return this.lastProxyCount;
    }

    public long getProxyDataPtr() {
        return this.lastProxyDataPtr;
    }
}
