package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import com.mojang.blaze3d.platform.NativeImage;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import net.minecraft.client.CameraType;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.phys.AABB;
import org.joml.Vector3d;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.vertex.CustomVertexFormat;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.Framebuffer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.framebuffer.SwapChain;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.Uniforms;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.ImageUtil;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.ColorUtil;
import net.vulkanmod.vulkan.util.MappedBuffer;
import net.vulkanmod.vulkan.util.VUtil;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Coordinates Step 2 hybrid rendering: texel-snapped directional {@link ShadowMap},
 * half-resolution {@link MrtGbuffer} world pass with Halton(2,3) projection jitter,
 * and fullscreen composite into the native {@link SwapChain} prior to HUD/GUI rendering.
 */
public class HybridWorldRenderer {

    private static final int HALTON_SEQUENCE_LENGTH = 16;

    private static final MappedBuffer currUnjitteredVPBuffer = new MappedBuffer(16 * Float.BYTES);
    private static final MappedBuffer prevUnjitteredVPBuffer = new MappedBuffer(16 * Float.BYTES);
    private static final MappedBuffer invCurrUnjitteredVPBuffer = new MappedBuffer(16 * Float.BYTES);
    private static final MappedBuffer invCurrMVPBuffer = new MappedBuffer(16 * Float.BYTES);
    private static final MappedBuffer cameraDeltaBuffer = new MappedBuffer(3 * Float.BYTES);
    private static final MappedBuffer renderSizeBuffer = new MappedBuffer(2 * Float.BYTES);
    private static final MappedBuffer voxelCamOffsetBuffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer voxelOriginModBuffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer lightGridCamOffsetBuffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer lightGridOriginInfoBuffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer sunColorAndElevBuffer = new MappedBuffer(4 * Float.BYTES);
    private static final int MAX_MOVING_ENTITIES = 32;
    private static final MappedBuffer hybridCamDelta4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer hybridRenderSize4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer hybridMovingEntityMetaBuffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer hybridMovingEntitiesBuffer = new MappedBuffer(MAX_MOVING_ENTITIES * 12 * Float.BYTES);

    private Int2ObjectOpenHashMap<Vector3d> prevEntityPositions = new Int2ObjectOpenHashMap<>();
    private Int2ObjectOpenHashMap<Vector3d> currEntityPositions = new Int2ObjectOpenHashMap<>();
    private final java.util.ArrayList<MovingEntityEntry> movingEntityEntries = new java.util.ArrayList<>(64);

    private static final class MovingEntityEntry {
        double dist2;
        float minX, minY, minZ;
        float maxX, maxY, maxZ;
        float dx, dy, dz;
    }

    private static HybridWorldRenderer instance;

    private final Matrix4f currUnjitteredProj = new Matrix4f();
    private final Matrix4f currJitteredProj = new Matrix4f();
    private final Matrix4f currModelView = new Matrix4f();
    private final Matrix4f currUnjitteredVP = new Matrix4f();
    private final Matrix4f currJitteredVP = new Matrix4f();
    private final Matrix4f prevUnjitteredVP = new Matrix4f();
    private final Matrix4f invCurrUnjitteredVP = new Matrix4f();
    private final Matrix4f invCurrMVP = new Matrix4f();
    private final Vector3f cameraDelta = new Vector3f();

    private MrtGbuffer mrtGbuffer;
    private ShadowMap shadowMap;
    private VoxelWorldManager voxelWorldManager;
    private LightGridManager lightGridManager;
    private DirectLightManager directLightManager;
    private GiManager giManager;
    private SvgfDenoiserManager svgfDenoiserManager;
    private VolumetricManager volumetricManager;
    private TranslucentPassManager translucentPassManager;
    private UpscalerManager upscalerManager;
    private GraphicsPipeline debugCompositePipeline;
    private StorageBufferDescriptor debugLightGridDesc;
    private GraphicsPipeline tonemapPresentPipeline;
    private StorageBufferDescriptor presentParamsDesc;
    private StorageBufferDescriptor presentExposureDesc;
    private int bakedCompositeColorFormat = VK_FORMAT_UNDEFINED;
    private int bakedCompositeDepthFormat = VK_FORMAT_UNDEFINED;

    private final VulkanImage[] windowAReadBatch = new VulkanImage[5];
    private final VulkanImage[] windowAWriteBatch = new VulkanImage[4];
    private final VulkanImage[] windowARwBatch = new VulkanImage[3];
    private final VulkanImage[] windowBReadBatch = new VulkanImage[4];
    private final VulkanImage[] windowBWriteBatch = new VulkanImage[7];
    private final VulkanImage[] postWindowBReadBatch = new VulkanImage[9];
    private final VulkanImage[] postWindowBWriteBatch = new VulkanImage[1];

    private int displayWidth;
    private int displayHeight;
    private int renderWidth;
    private int renderHeight;
    private float currJitterX = 0.0f;
    private float currJitterY = 0.0f;
    private float prevJitterX = 0.0f;
    private float prevJitterY = 0.0f;
    private int frameCounter = 0;
    private int worldFrameCounter = 0;

    private double prevCamX;
    private double prevCamY;
    private double prevCamZ;
    private double pendingCamX;
    private double pendingCamY;
    private double pendingCamZ;
    private final Vector3f prevForward = new Vector3f(0.0f, 0.0f, -1.0f);
    private final Vector3f currForward = new Vector3f(0.0f, 0.0f, -1.0f);
    private boolean hasPrevForward = false;
    private CameraType prevCameraType = null;
    private boolean pendingLevelReset = true;
    private volatile boolean pendingRenderScaleResize = false;
    private boolean frameWasFirst = true;
    private boolean hasPrevFrame = false;
    private long lastTimeNs = 0L;
    private double accumulatedTimeSec = 0.0;
    private final BlockPos.MutableBlockPos eyeBlockPos = new BlockPos.MutableBlockPos();
    private float smoothEyeSkyLight = 1.0f;
    private boolean hasSmoothEyeSkyLight = false;
    private boolean tonemapHudActive = false;
    private boolean screenshotCaptured = false;
    private boolean screenshot2Captured = false;
    private StorageBuffer screenshotStagingBuffer;
    private int screenshotWidth;
    private int screenshotHeight;
    private int screenshotFormat = VK_FORMAT_UNDEFINED;
    private String pendingScreenshotPath;
    private boolean pendingQuitAfterScreenshot = false;
    private int burstCapturedCount = 0;
    private int burstPendingIndex = -1;
    private StorageBuffer[] burstStagingBuffers;
    private int[] burstWidths;
    private int[] burstHeights;
    private int[] burstFormats;
    private long checkedTransferSrcSwapChainId = VK_NULL_HANDLE;
    private boolean swapChainSupportsTransferSrc = false;
    private boolean loggedUnsupportedTransferSrc = false;

    public static void registerUniforms() {
        Uniforms.mat4f_uniformMap.put("CurrUnjitteredVP", HybridWorldRenderer::getCurrUnjitteredVP);
        Uniforms.mat4f_uniformMap.put("PrevUnjitteredVP", HybridWorldRenderer::getPrevUnjitteredVP);
        Uniforms.mat4f_uniformMap.put("InvCurrUnjitteredVP", HybridWorldRenderer::getInvCurrUnjitteredVP);
        Uniforms.mat4f_uniformMap.put("InvCurrMVP", HybridWorldRenderer::getInvCurrMVP);
        Uniforms.mat4f_uniformMap.put("ShadowVP", ShadowMap::getShadowVP);
        Uniforms.vec3f_uniformMap.put("CameraDelta", HybridWorldRenderer::getCameraDelta);
        Uniforms.vec2f_uniformMap.put("RenderSize", HybridWorldRenderer::getRenderSize);
        Uniforms.vec4f_uniformMap.put("VoxelCamOffset", HybridWorldRenderer::getVoxelCamOffset);
        Uniforms.vec4f_uniformMap.put("VoxelOriginMod", HybridWorldRenderer::getVoxelOriginMod);
        Uniforms.vec4f_uniformMap.put("LightGridCamOffset", HybridWorldRenderer::getLightGridCamOffset);
        Uniforms.vec4f_uniformMap.put("LightGridOriginInfo", HybridWorldRenderer::getLightGridOriginInfo);
        Uniforms.vec4f_uniformMap.put("SunColorAndElev", HybridWorldRenderer::getSunColorAndElev);
        Uniforms.vec4f_uniformMap.put("HybridCamDelta4", () -> hybridCamDelta4Buffer);
        Uniforms.vec4f_uniformMap.put("HybridRenderSize4", () -> hybridRenderSize4Buffer);
        Uniforms.vec4f_uniformMap.put("HybridMovingEntityMeta", () -> hybridMovingEntityMetaBuffer);
        Uniforms.vec4f_uniformMap.put("HybridMovingEntities", () -> hybridMovingEntitiesBuffer);
        Uniforms.vec1i_uniformMap.put("HybridDebugView", () -> HybridConfig.DEBUG_VIEW.ordinal());
        TranslucentPassManager.registerUniforms();
    }

    public static HybridWorldRenderer getInstance() {
        return instance;
    }

    public void init() {
        instance = this;
        HybridConfig.logStartupConfig();

        SwapChain swapChain = Renderer.getInstance().getSwapChain();
        this.displayWidth = Math.max(1, swapChain.getWidth());
        this.displayHeight = Math.max(1, swapChain.getHeight());
        this.renderWidth = HybridConfig.computeRenderWidth(this.displayWidth);
        this.renderHeight = HybridConfig.computeRenderHeight(this.displayHeight);
        updateRenderSizeUniform();

        this.mrtGbuffer = new MrtGbuffer(this.renderWidth, this.renderHeight);
        this.shadowMap = new ShadowMap();
        this.shadowMap.init();

        this.voxelWorldManager = new VoxelWorldManager();
        this.voxelWorldManager.init(Renderer.getFramesNum());

        this.lightGridManager = new LightGridManager();
        this.lightGridManager.init(Renderer.getFramesNum());

        this.directLightManager = new DirectLightManager();
        this.directLightManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.giManager = new GiManager();
        this.giManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.svgfDenoiserManager = new SvgfDenoiserManager();
        this.svgfDenoiserManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.volumetricManager = new VolumetricManager();
        this.volumetricManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.translucentPassManager = new TranslucentPassManager();
        this.translucentPassManager.init(this.renderWidth, this.renderHeight);

        this.upscalerManager = new UpscalerManager();
        this.upscalerManager.init(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, Renderer.getFramesNum());

        createDebugCompositePipeline();
    }

    private void createDebugCompositePipeline() {
        if (this.debugCompositePipeline != null) {
            this.debugCompositePipeline.cleanUp();
            this.debugCompositePipeline = null;
        }
        if (this.tonemapPresentPipeline != null) {
            this.tonemapPresentPipeline.cleanUp();
            this.tonemapPresentPipeline = null;
        }

        Framebuffer mainFb = Renderer.getInstance().getMainPass().getMainFramebuffer();
        int colorFormat = mainFb.getFormat();
        int depthFormat = mainFb.getDepthFormat();

        PipelineConfig config = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "gbuffer_debug")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "gbuffer_debug")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_FRAGMENT_BIT)
                        .addUniform("int", "HybridDebugView")
                        .addUniform("mat4", "InvCurrUnjitteredVP")
                        .addUniform("vec4", "VoxelCamOffset")
                        .addUniform("vec4", "VoxelOriginMod")
                        .addUniform("vec4", "LightGridCamOffset")
                        .addUniform("vec4", "LightGridOriginInfo")
                        .addUniform("vec4", "SunColorAndElev")
                        .build())
                .addImageDescriptor(1, "sampler2D", "GAlbedo", 0)
                .addImageDescriptor(2, "sampler2D", "GNormalMat", 1)
                .addImageDescriptor(3, "sampler2D", "GMotion", 2)
                .addImageDescriptor(4, "sampler2D", "GEmissive", 3)
                .addImageDescriptor(5, "sampler2D", "GShadow", 4)
                .addImageDescriptor(6, "usampler3D", "VoxelOccupancy", 5)
                .addImageDescriptor(7, "sampler3D", "VoxelAlbedoEmit", 6)
                .addImageDescriptor(8, "usampler3D", "VoxelSupermask", 7)
                .addImageDescriptor(10, "sampler2D", "GDepth", 8)
                .addImageDescriptor(11, "sampler2D", "GDenoisedLight", 9)
                .addImageDescriptor(13, "sampler2D", "GGiHalf", 10)
                .addImageDescriptor(14, "sampler2D", "GSunLight", 11)
                .addImageDescriptor(15, "sampler2D", "GHdrColor", 12)
                .addImageDescriptor(16, "sampler2D", "GUpscaledHdr", 13)
                .build();

        this.debugLightGridDesc = new StorageBufferDescriptor(9, "LightGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);

        this.debugCompositePipeline = PipelineManager.createHybridPipeline(
                "gbuffer_debug",
                "hybrid",
                config,
                CustomVertexFormat.NONE,
                new int[]{colorFormat},
                depthFormat,
                this.debugLightGridDesc
        );

        // Lean 4-binding SwapChain tonemap pass for normal LIT mode: eliminates separate LDR intermediate
        // target and full-res write+readback bandwidth (-37.8 MiB/frame @ 3440x1440).
        PipelineConfig presentConfig = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "gbuffer_debug")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "tonemap_present")
                .addImageDescriptor(1, "sampler2D", "InUpscaledHdr", 0)
                .addImageDescriptor(2, "sampler2D", "InBloom", 1)
                .build();
        this.presentParamsDesc = new StorageBufferDescriptor(0, "TonemapParams", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.presentExposureDesc = new StorageBufferDescriptor(3, "ExposureState", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.tonemapPresentPipeline = PipelineManager.createHybridPipeline(
                "tonemap_present",
                "hybrid",
                presentConfig,
                CustomVertexFormat.NONE,
                new int[]{colorFormat},
                depthFormat,
                this.presentParamsDesc,
                this.presentExposureDesc
        );

        this.bakedCompositeColorFormat = colorFormat;
        this.bakedCompositeDepthFormat = depthFormat;
    }

    private void ensureCompositePipelinesMatchFormat() {
        Framebuffer mainFb = Renderer.getInstance().getMainPass().getMainFramebuffer();
        if (mainFb == null) {
            return;
        }
        int colorFormat = mainFb.getFormat();
        int depthFormat = mainFb.getDepthFormat();
        if (colorFormat == VK_FORMAT_UNDEFINED || depthFormat == VK_FORMAT_UNDEFINED) {
            return;
        }
        if (this.debugCompositePipeline == null || this.tonemapPresentPipeline == null
                || colorFormat != this.bakedCompositeColorFormat
                || depthFormat != this.bakedCompositeDepthFormat) {
            if (this.debugCompositePipeline != null || this.tonemapPresentPipeline != null) {
                vkDeviceWaitIdle(DeviceManager.vkDevice);
            }
            createDebugCompositePipeline();
        }
    }

    public void onLevelChanged(ClientLevel newLevel) {
        resetWorldState();
    }

    public void onAllChanged() {
        resetWorldState();
    }

    private void resetWorldState() {
        if (this.shadowMap != null) {
            this.shadowMap.resetTracking();
        }
        if (this.voxelWorldManager != null) {
            this.voxelWorldManager.resetTracking();
        }
        if (this.lightGridManager != null) {
            this.lightGridManager.resetTracking();
        }
        if (this.directLightManager != null) {
            this.directLightManager.resetHistory();
        }
        if (this.giManager != null) {
            this.giManager.resetHistory();
        }
        if (this.svgfDenoiserManager != null) {
            this.svgfDenoiserManager.resetHistory();
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.resetHistory();
        }
        this.prevEntityPositions.clear();
        this.currEntityPositions.clear();
        hybridMovingEntityMetaBuffer.buffer.asFloatBuffer().put(0, 0.0f);
        if (this.upscalerManager != null) {
            this.upscalerManager.requestReset(true);
        }
        this.hasPrevFrame = false;
        this.frameWasFirst = true;
        this.hasPrevForward = false;
        this.prevCameraType = null;
        this.pendingLevelReset = true;
        this.worldFrameCounter = 0;
        this.prevJitterX = 0.0f;
        this.prevJitterY = 0.0f;
        this.cameraDelta.zero();
        this.lastTimeNs = 0L;
        this.hasSmoothEyeSkyLight = false;
    }

    public void scheduleRenderScaleResize() {
        this.pendingRenderScaleResize = true;
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.shadowMap != null) {
            this.shadowMap.recreateForFrames(newFramesNum);
        }
        if (this.voxelWorldManager != null) {
            this.voxelWorldManager.recreateForFrames(newFramesNum);
        }
        if (this.lightGridManager != null) {
            this.lightGridManager.recreateForFrames(newFramesNum);
        }
        if (this.directLightManager != null) {
            this.directLightManager.recreateForFrames(newFramesNum);
        }
        if (this.giManager != null) {
            this.giManager.recreateForFrames(newFramesNum);
        }
        if (this.svgfDenoiserManager != null) {
            this.svgfDenoiserManager.recreateForFrames(newFramesNum);
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.recreateForFrames(newFramesNum);
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.recreateForFrames(newFramesNum);
        }
    }

    public void onResize(int swapWidth, int swapHeight) {
        if (swapWidth <= 0 || swapHeight <= 0) {
            return;
        }
        ensureCompositePipelinesMatchFormat();

        int newDisplayW = swapWidth;
        int newDisplayH = swapHeight;
        int newWidth = HybridConfig.computeRenderWidth(newDisplayW);
        int newHeight = HybridConfig.computeRenderHeight(newDisplayH);
        if (newWidth == this.renderWidth && newHeight == this.renderHeight
                && newDisplayW == this.displayWidth && newDisplayH == this.displayHeight) {
            return;
        }
        this.displayWidth = newDisplayW;
        this.displayHeight = newDisplayH;
        this.renderWidth = newWidth;
        this.renderHeight = newHeight;
        updateRenderSizeUniform();

        if (this.mrtGbuffer != null) {
            this.mrtGbuffer.resize(this.renderWidth, this.renderHeight);
        }
        if (this.directLightManager != null) {
            this.directLightManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.giManager != null) {
            this.giManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.svgfDenoiserManager != null) {
            this.svgfDenoiserManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.translucentPassManager != null) {
            this.translucentPassManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.resize(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight);
        }
        this.hasPrevFrame = false;
        this.frameWasFirst = true;
        this.hasPrevForward = false;
        this.pendingLevelReset = true;
        this.prevJitterX = this.currJitterX;
        this.prevJitterY = this.currJitterY;
    }

    /**
     * Saves the unjittered camera projection matrix and applies a 16-sample Halton(2,3)
     * subpixel offset directly to {@code proj} in-place for half-resolution G-Buffer jitter.
     */
    public void saveUnjitteredAndApplyJitter(Matrix4f proj) {
        this.currUnjitteredProj.set(proj);

        if (HybridConfig.JITTER_ENABLED) {
            int haltonIdx = (this.frameCounter % HALTON_SEQUENCE_LENGTH) + 1;
            float jitterPxX = halton(haltonIdx, 2) - 0.5f;
            float jitterPxY = halton(haltonIdx, 3) - 0.5f;

            // VulkanMod renders with inverted-Y viewport: positive screen-down jitterPxY corresponds to +ndcY.
            float ndcJitterX = -(jitterPxX * 2.0f) / Math.max(1, this.renderWidth);
            float ndcJitterY = +(jitterPxY * 2.0f) / Math.max(1, this.renderHeight);

            proj.translateLocal(ndcJitterX, ndcJitterY, 0.0f);
            this.currJitterX = jitterPxX;
            this.currJitterY = jitterPxY;
        } else {
            this.currJitterX = 0.0f;
            this.currJitterY = 0.0f;
        }
        this.currJitteredProj.set(proj);
    }

    /** Updates unjittered/jittered VP matrices, inverse matrices, and double-precision camera delta. */
    public void updateCameraMatrices(Matrix4f modelView, double camX, double camY, double camZ) {
        this.currModelView.set(modelView);
        this.currUnjitteredVP.set(this.currUnjitteredProj).mul(modelView);
        this.currJitteredVP.set(this.currJitteredProj).mul(modelView);
        this.currJitteredVP.invert(this.invCurrMVP);

        if (!this.hasPrevFrame) {
            this.frameWasFirst = true;
            this.prevUnjitteredVP.set(this.currUnjitteredVP);
            this.prevJitterX = this.currJitterX;
            this.prevJitterY = this.currJitterY;
            this.prevCamX = camX;
            this.prevCamY = camY;
            this.prevCamZ = camZ;
            this.hasPrevFrame = true;
        }

        this.pendingCamX = camX;
        this.pendingCamY = camY;
        this.pendingCamZ = camZ;

        this.currUnjitteredVP.get(currUnjitteredVPBuffer.buffer.asFloatBuffer());
        this.prevUnjitteredVP.get(prevUnjitteredVPBuffer.buffer.asFloatBuffer());
        this.invCurrMVP.get(invCurrMVPBuffer.buffer.asFloatBuffer());

        this.cameraDelta.set(
                (float) (camX - this.prevCamX),
                (float) (camY - this.prevCamY),
                (float) (camZ - this.prevCamZ)
        );
        cameraDeltaBuffer.buffer.asFloatBuffer()
                .put(0, this.cameraDelta.x)
                .put(1, this.cameraDelta.y)
                .put(2, this.cameraDelta.z);
        hybridCamDelta4Buffer.buffer.asFloatBuffer()
                .put(0, this.cameraDelta.x)
                .put(1, this.cameraDelta.y)
                .put(2, this.cameraDelta.z)
                .put(3, 0.0f);
        float invW = 1.0f / Math.max(1, this.renderWidth);
        float invH = 1.0f / Math.max(1, this.renderHeight);
        hybridRenderSize4Buffer.buffer.asFloatBuffer()
                .put(0, (float) this.renderWidth)
                .put(1, (float) this.renderHeight)
                .put(2, this.currJitterX * invW)
                .put(3, this.currJitterY * invH);
    }

    public void beginShadowAndGbuffer(ClientLevel level, double camX, double camY, double camZ, float partialTick) {
        Renderer renderer = Renderer.getInstance();
        if (!Renderer.isRecording()) {
            renderer.beginFrame();
            if (!Renderer.isRecording()) {
                return;
            }
        }
        SwapChain swapChain = renderer.getSwapChain();
        if (swapChain == null || !swapChain.hasImages()
                || swapChain.getWidth() <= 0 || swapChain.getHeight() <= 0) {
            return;
        }
        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        int frameIndex = Renderer.getCurrentFrame();

        renderer.endRenderPass(cmd);

        if (this.pendingRenderScaleResize) {
            this.pendingRenderScaleResize = false;
            Vulkan.waitIdle();
            onResize(swapChain.getWidth(), swapChain.getHeight());
        }

        if (this.renderWidth <= 0 || this.renderHeight <= 0
                || this.displayWidth <= 0 || this.displayHeight <= 0) {
            return;
        }

        if (this.voxelWorldManager != null) {
            this.voxelWorldManager.update(cmd, frameIndex, level, camX, camY, camZ);
        }
        if (this.lightGridManager != null) {
            this.lightGridManager.update(cmd, frameIndex, level, camX, camY, camZ);
        }
        updateWorldVolumeUniforms(camX, camY, camZ);
        updateMovingEntities(level, camX, camY, camZ, partialTick);

        if (this.shadowMap != null) {
            this.shadowMap.render(level, camX, camY, camZ, partialTick);
        }

        renderer.setHybridWorldPassActive(true);
        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.GBUFFER);
        renderer.beginMrtRenderPass(this.mrtGbuffer, true);

        Renderer.pushDebugSection("Hybrid_GBuffer");
    }

    private void updateMovingEntities(ClientLevel level, double camX, double camY, double camZ, float partialTick) {
        this.movingEntityEntries.clear();
        this.currEntityPositions.clear();
        if (level == null || !HybridConfig.ENABLED) {
            hybridMovingEntityMetaBuffer.buffer.asFloatBuffer().put(0, 0.0f);
            return;
        }
        final double maxDist2 = 48.0 * 48.0;
        for (Entity entity : level.entitiesForRendering()) {
            if (entity == null || entity.isRemoved()) {
                continue;
            }
            double ex = Mth.lerp(partialTick, entity.xo, entity.getX());
            double ey = Mth.lerp(partialTick, entity.yo, entity.getY());
            double ez = Mth.lerp(partialTick, entity.zo, entity.getZ());
            double rx = ex - camX;
            double ry = ey - camY;
            double rz = ez - camZ;
            double dist2 = rx * rx + ry * ry + rz * rz;
            if (dist2 > maxDist2) {
                continue;
            }
            int id = entity.getId();
            Vector3d currPos = new Vector3d(ex, ey, ez);
            this.currEntityPositions.put(id, currPos);

            Vector3d prevPos = this.prevEntityPositions.get(id);
            if (prevPos == null) {
                continue;
            }
            double dx = ex - prevPos.x;
            double dy = ey - prevPos.y;
            double dz = ez - prevPos.z;
            if (dx * dx + dy * dy + dz * dz < 1e-8) {
                continue;
            }
            AABB bb = entity.getBoundingBox();
            double bxOff = ex - entity.getX();
            double byOff = ey - entity.getY();
            double bzOff = ez - entity.getZ();
            MovingEntityEntry entry = new MovingEntityEntry();
            entry.dist2 = dist2;
            entry.minX = (float) (bb.minX + bxOff - camX - 0.25);
            entry.minY = (float) (bb.minY + byOff - camY - 0.25);
            entry.minZ = (float) (bb.minZ + bzOff - camZ - 0.25);
            entry.maxX = (float) (bb.maxX + bxOff - camX + 0.25);
            entry.maxY = (float) (bb.maxY + byOff - camY + 0.25);
            entry.maxZ = (float) (bb.maxZ + bzOff - camZ + 0.25);
            entry.dx = (float) dx;
            entry.dy = (float) dy;
            entry.dz = (float) dz;
            this.movingEntityEntries.add(entry);
        }

        if (this.movingEntityEntries.size() > MAX_MOVING_ENTITIES) {
            this.movingEntityEntries.sort(java.util.Comparator.comparingDouble(e -> e.dist2));
        }
        int count = Math.min(this.movingEntityEntries.size(), MAX_MOVING_ENTITIES);
        var fb = hybridMovingEntitiesBuffer.buffer.asFloatBuffer();
        for (int i = 0; i < count; i++) {
            MovingEntityEntry e = this.movingEntityEntries.get(i);
            int base = i * 12;
            fb.put(base, e.minX).put(base + 1, e.minY).put(base + 2, e.minZ).put(base + 3, 0.0f);
            fb.put(base + 4, e.maxX).put(base + 5, e.maxY).put(base + 6, e.maxZ).put(base + 7, 0.0f);
            fb.put(base + 8, e.dx).put(base + 9, e.dy).put(base + 10, e.dz).put(base + 11, 0.0f);
        }
        hybridMovingEntityMetaBuffer.buffer.asFloatBuffer()
                .put(0, (float) count)
                .put(1, 0.0f)
                .put(2, 0.0f)
                .put(3, 0.0f);

        Int2ObjectOpenHashMap<Vector3d> tmp = this.prevEntityPositions;
        this.prevEntityPositions = this.currEntityPositions;
        this.currEntityPositions = tmp;
    }

    private void updateWorldVolumeUniforms(double camX, double camY, double camZ) {
        this.currUnjitteredVP.invert(this.invCurrUnjitteredVP);
        this.invCurrUnjitteredVP.get(invCurrUnjitteredVPBuffer.buffer.asFloatBuffer());

        if (this.voxelWorldManager != null) {
            int vx = this.voxelWorldManager.getOriginBlockX();
            int vy = this.voxelWorldManager.getOriginBlockY();
            int vz = this.voxelWorldManager.getOriginBlockZ();
            voxelCamOffsetBuffer.buffer.asFloatBuffer()
                    .put(0, (float) (camX - vx))
                    .put(1, (float) (camY - vy))
                    .put(2, (float) (camZ - vz))
                    .put(3, 0.0f);
            voxelOriginModBuffer.buffer.asFloatBuffer()
                    .put(0, (float) (vx & 127))
                    .put(1, (float) (vy & 127))
                    .put(2, (float) (vz & 127))
                    .put(3, 0.0f);
        }

        if (this.lightGridManager != null) {
            int gx = this.lightGridManager.getGridOriginBlockX();
            int gy = this.lightGridManager.getGridOriginBlockY();
            int gz = this.lightGridManager.getGridOriginBlockZ();
            lightGridCamOffsetBuffer.buffer.asFloatBuffer()
                    .put(0, (float) (camX - gx))
                    .put(1, (float) (camY - gy))
                    .put(2, (float) (camZ - gz))
                    .put(3, 0.0f);
            lightGridOriginInfoBuffer.buffer.asFloatBuffer()
                    .put(0, (float) this.lightGridManager.getGridOriginCellX())
                    .put(1, (float) this.lightGridManager.getGridOriginCellY())
                    .put(2, (float) this.lightGridManager.getGridOriginCellZ())
                    .put(3, (float) this.lightGridManager.getActiveLightCount());
        }
    }

    public void endGbufferAndComposite() {
        Renderer renderer = Renderer.getInstance();
        if (!Renderer.isRecording()) {
            renderer.setHybridWorldPassActive(false);
            return;
        }
        if (!renderer.isHybridWorldPassActive()) {
            return;
        }

        Renderer.popDebugSection();

        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        renderer.endMrtPass(cmd);
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.GBUFFER);

        SwapChain swapChain = renderer.getSwapChain();
        if (swapChain == null || !swapChain.hasImages()
                || swapChain.getWidth() <= 0 || swapChain.getHeight() <= 0
                || this.renderWidth <= 0 || this.renderHeight <= 0
                || this.displayWidth <= 0 || this.displayHeight <= 0) {
            return;
        }

        try (MemoryStack stack = stackPush()) {
            this.mrtGbuffer.transitionToShaderRead(stack, cmd);
        }

        Minecraft mc = Minecraft.getInstance();
        CameraType currCameraType = (mc != null && mc.options != null) ? mc.options.getCameraType() : null;
        this.currForward.set(-this.currModelView.m02(), -this.currModelView.m12(), -this.currModelView.m22());
        float fwdLenSq = this.currForward.lengthSquared();
        boolean validForward = fwdLenSq > 1e-8f;
        if (validForward) {
            this.currForward.mul((float) (1.0 / Math.sqrt(fwdLenSq)));
        }
        boolean largeRotation = this.hasPrevForward && validForward
                && this.currForward.dot(this.prevForward) < 0.2f;
        boolean perspectiveChanged = this.prevCameraType != null && currCameraType != null
                && this.prevCameraType != currCameraType;
        boolean cameraCut = this.pendingLevelReset
                || this.frameWasFirst
                || !this.hasPrevFrame
                || (this.worldFrameCounter <= 2)
                || (this.cameraDelta.lengthSquared() > 64.0f)
                || largeRotation
                || perspectiveChanged;
        this.pendingLevelReset = false;
        this.frameWasFirst = false;

        if (cameraCut) {
            if (this.directLightManager != null) {
                this.directLightManager.resetHistory();
            }
            if (this.giManager != null) {
                this.giManager.resetHistory();
            }
            if (this.svgfDenoiserManager != null) {
                this.svgfDenoiserManager.resetHistory();
            }
            if (this.volumetricManager != null) {
                this.volumetricManager.resetHistory();
            }
            if (this.upscalerManager != null) {
                this.upscalerManager.requestReset(false);
            }
        }

        long nowNs = System.nanoTime();
        double dtSec = 0.0;
        if (this.lastTimeNs != 0L) {
            dtSec = Math.clamp((nowNs - this.lastTimeNs) * 1.0e-9, 0.0, 0.1);
            if (mc == null || !mc.isPaused()) {
                this.accumulatedTimeSec += dtSec;
            }
        }
        this.lastTimeNs = nowNs;
        float timeSec = (float) this.accumulatedTimeSec;

        ClientLevel level = mc != null ? mc.level : null;
        float targetEyeSky = 1.0f;
        if (level != null) {
            if (ShadowMap.getDimensionMode(level) != ShadowMap.DIM_OVERWORLD) {
                targetEyeSky = 0.0f;
            } else {
                this.eyeBlockPos.set(Mth.floor(this.pendingCamX), Mth.floor(this.pendingCamY), Mth.floor(this.pendingCamZ));
                targetEyeSky = Mth.clamp(level.getBrightness(LightLayer.SKY, this.eyeBlockPos) / 15.0f, 0.0f, 1.0f);
            }
        }
        if (cameraCut || !this.hasSmoothEyeSkyLight || dtSec <= 0.0) {
            this.smoothEyeSkyLight = targetEyeSky;
            this.hasSmoothEyeSkyLight = true;
        } else {
            float alpha = 1.0f - (float) Math.exp(-dtSec * 6.0);
            this.smoothEyeSkyLight = Mth.lerp(alpha, this.smoothEyeSkyLight, targetEyeSky);
        }

        int currentFrame = Renderer.getCurrentFrame();
        float jitterDeltaX = (this.hasPrevFrame && !cameraCut) ? (this.currJitterX - this.prevJitterX) : 0.0f;
        float jitterDeltaY = (this.hasPrevFrame && !cameraCut) ? (this.currJitterY - this.prevJitterY) : 0.0f;

        boolean pipelineReady = false;
        if (this.directLightManager != null && this.giManager != null && this.volumetricManager != null) {
            // 1. Prepare params & rare/one-time clears upfront (cloudNoiseInit + blockFog clear)
            boolean directReady = this.directLightManager.prepareParams(
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.invCurrMVP,
                    this.cameraDelta,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    jitterDeltaX, jitterDeltaY
            );
            boolean giReady = this.giManager.prepareParams(
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.invCurrMVP,
                    this.currJitteredVP,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec
            );
            boolean volReady = this.volumetricManager.prepareParams(
                    cmd,
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.invCurrMVP,
                    this.prevUnjitteredVP,
                    this.cameraDelta,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec,
                    cameraCut,
                    this.smoothEyeSkyLight
            );

            if (directReady && giReady && volReady) {
                pipelineReady = true;
                BlockFogManager blockFog = this.volumetricManager.getBlockFog();
                boolean bfActive = blockFog != null && blockFog.isVolumeActive();
                boolean bfMarchActive = bfActive
                        || (blockFog != null && blockFog.isMarchReady() && this.volumetricManager.isUnderwaterOverworld());

                // Overlapped compute Windows A & B bracketed as a single DIRECT_LIGHT timestamp
                // (no nested IRC_UPDATE / BLOCK_FOG timestamps inside the overlapped window).
                GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.DIRECT_LIGHT);
                Renderer.pushDebugSection("Hybrid_OverlapAB");

                try (MemoryStack stack = stackPush()) {
                    // 2. Window A: 1 batched pre-barrier, NO barriers between dispatches
                    this.windowAReadBatch[0] = this.directLightManager.getPrevDistHistoryActive();
                    this.windowAReadBatch[1] = this.directLightManager.getResStatePrevActive();
                    this.windowAReadBatch[2] = this.directLightManager.getResStatsPrevActive();
                    this.windowAReadBatch[3] = this.volumetricManager.getInFroxelActive();
                    this.windowAReadBatch[4] = this.volumetricManager.getInCloudActive();

                    this.windowAWriteBatch[0] = this.directLightManager.getResStateTmp();
                    this.windowAWriteBatch[1] = this.directLightManager.getResStatsTmp();
                    this.windowAWriteBatch[2] = this.volumetricManager.getOutFroxelActive();
                    this.windowAWriteBatch[3] = this.volumetricManager.getOutCloudActive();

                    this.windowARwBatch[0] = this.giManager.getIrcReadImage();
                    this.windowARwBatch[1] = bfActive ? blockFog.getVolume() : null;
                    this.windowARwBatch[2] = bfActive ? blockFog.getMeta() : null;

                    VulkanImage.batchTransitionCompute(stack, cmd,
                            this.windowAReadBatch, this.windowAWriteBatch, this.windowARwBatch, false);

                    this.directLightManager.dispatchTemporal(
                            cmd, currentFrame, this.mrtGbuffer, this.voxelWorldManager, this.lightGridManager);
                    this.giManager.dispatchIrcUpdate(
                            cmd, currentFrame, this.shadowMap, this.voxelWorldManager, this.lightGridManager);
                    this.volumetricManager.dispatchFroxelInject(
                            cmd, currentFrame, this.shadowMap, this.voxelWorldManager);
                    if (bfActive) {
                        this.volumetricManager.dispatchBlockFogVolumeUpdate(
                                cmd, currentFrame, this.voxelWorldManager, this.lightGridManager);
                    }
                    this.volumetricManager.dispatchCloudHalfres(cmd, currentFrame, this.mrtGbuffer);

                    // 3. Window B: 1 batched barrier between A and B.
                    // ircVolume stays in GENERAL so irc_update overlaps across BOTH Window A and B!
                    // outCloud also stays in GENERAL until post-Window B barrier.
                    this.windowBReadBatch[0] = this.directLightManager.getResStateTmp();
                    this.windowBReadBatch[1] = this.directLightManager.getResStatsTmp();
                    this.windowBReadBatch[2] = this.volumetricManager.getOutFroxelActive();
                    this.windowBReadBatch[3] = bfActive ? blockFog.getVolume() : null;

                    this.windowBWriteBatch[0] = this.directLightManager.getBlockIrradiance();
                    this.windowBWriteBatch[1] = this.directLightManager.getSunIrradiance();
                    this.windowBWriteBatch[2] = this.directLightManager.getResStateCurrActive();
                    this.windowBWriteBatch[3] = this.directLightManager.getResStatsCurrActive();
                    this.windowBWriteBatch[4] = this.directLightManager.getCurrDistHistoryActive();
                    this.windowBWriteBatch[5] = this.volumetricManager.getFroxelAccum();
                    this.windowBWriteBatch[6] = bfMarchActive ? blockFog.getHalfFog() : null;

                    VulkanImage.batchTransitionCompute(stack, cmd,
                            this.windowBReadBatch, this.windowBWriteBatch, null, true);

                    this.directLightManager.dispatchDirectLighting(
                            cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager);
                    this.volumetricManager.dispatchFroxelRaymarch(cmd, currentFrame);
                    if (bfMarchActive) {
                        this.volumetricManager.dispatchBlockFogHalfMarch(cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager);
                    }
                }

                Renderer.popDebugSection();
                GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.DIRECT_LIGHT);

                // Flip DirectLight history pointers before SVGF reads getCurrDistHistory()/getPrevDistHistory()
                this.directLightManager.commitFrame(this.lightGridManager);

                // 4. Post-Window B barrier (1 batched barrier, readInFragment = true for ircVolume & froxelAccum
                //    because TranslucentPassManager samples both in the fragment shader).
                try (MemoryStack stack = stackPush()) {
                    this.postWindowBReadBatch[0] = this.directLightManager.getBlockIrradiance();
                    this.postWindowBReadBatch[1] = this.directLightManager.getSunIrradiance();
                    this.postWindowBReadBatch[2] = this.directLightManager.getResStateCurr();
                    this.postWindowBReadBatch[3] = this.directLightManager.getResStatsCurr();
                    this.postWindowBReadBatch[4] = this.directLightManager.getCurrDistHistory();
                    this.postWindowBReadBatch[5] = this.giManager.getIrcReadImage();
                    this.postWindowBReadBatch[6] = this.volumetricManager.getFroxelAccum();
                    this.postWindowBReadBatch[7] = this.volumetricManager.getOutCloudActive();
                    this.postWindowBReadBatch[8] = (blockFog != null) ? blockFog.getHalfFog() : null;

                    this.postWindowBWriteBatch[0] = this.giManager.getGiDiffuseHalf();

                    VulkanImage.batchTransitionCompute(stack, cmd,
                            this.postWindowBReadBatch, this.postWindowBWriteBatch, null, true);
                }

                // Diffuse GI + prefilter reads sunIrradiance, blockIrradiance, and ircVolume
                this.giManager.dispatchDiffuseAndPrefilter(
                        cmd,
                        currentFrame,
                        this.mrtGbuffer,
                        this.shadowMap,
                        this.voxelWorldManager,
                        this.lightGridManager,
                        this.directLightManager.getSunIrradiance(),
                        this.directLightManager.getBlockIrradiance()
                );

                if (this.svgfDenoiserManager != null) {
                    this.svgfDenoiserManager.render(
                            cmd,
                            currentFrame,
                            this.mrtGbuffer,
                            this.directLightManager,
                            this.giManager,
                            this.invCurrMVP,
                            this.cameraDelta,
                            jitterDeltaX,
                            jitterDeltaY
                    );
                }

                if (this.svgfDenoiserManager != null) {
                    this.volumetricManager.dispatchComposite(
                            cmd,
                            currentFrame,
                            this.mrtGbuffer,
                            this.directLightManager,
                            this.svgfDenoiserManager,
                            this.upscalerManager != null ? this.upscalerManager.getDepthR32f() : null
                    );
                }
            }
        }

        if (this.shadowMap != null) {
            var sunColor = this.shadowMap.getSunColor();
            float intensity = this.shadowMap.getSunIntensity();
            sunColorAndElevBuffer.buffer.asFloatBuffer()
                    .put(0, sunColor.x * intensity)
                    .put(1, sunColor.y * intensity)
                    .put(2, sunColor.z * intensity)
                    .put(3, this.shadowMap.getRawSunElevation());
        }

        if (pipelineReady && this.translucentPassManager != null && this.volumetricManager != null) {
            this.translucentPassManager.render(
                    cmd,
                    currentFrame,
                    this.mrtGbuffer,
                    this.volumetricManager.getHdrColor(),
                    this.volumetricManager.getFroxelAccum(),
                    this.volumetricManager.getBlockFog() != null ? this.volumetricManager.getBlockFog().getHalfFog() : null,
                    this.volumetricManager.getBlockFogVolume(),
                    this.volumetricManager.getBlockFogAnchorX(),
                    this.volumetricManager.getBlockFogAnchorY(),
                    this.volumetricManager.getBlockFogAnchorZ(),
                    this.volumetricManager.isBlockFogVolumeActive(),
                    this.volumetricManager.getCloudNoise3D(),
                    this.voxelWorldManager,
                    this.shadowMap,
                    this.giManager,
                    this.lightGridManager,
                    this.currModelView,
                    this.currJitteredProj,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec,
                    this.smoothEyeSkyLight
            );
        }

        if (pipelineReady && this.upscalerManager != null && this.volumetricManager != null) {
            float fovVerticalRad = 2.0f * (float) Math.atan(1.0 / Math.max(1e-4, Math.abs(this.currUnjitteredProj.m11())));
            this.upscalerManager.upscale(
                    cmd,
                    currentFrame,
                    this.mrtGbuffer,
                    this.volumetricManager.getHdrColor(),
                    -this.currJitterX,
                    -this.currJitterY,
                    fovVerticalRad,
                    cameraCut
            );
        }

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.TONEMAP_HUD);
        this.tonemapHudActive = true;
        if (pipelineReady && this.upscalerManager != null && this.volumetricManager != null) {
            this.upscalerManager.tonemap(
                    cmd,
                    currentFrame,
                    this.volumetricManager.getHdrColor(),
                    this.shadowMap != null ? this.shadowMap.getRawSunElevation() : 0.0f,
                    cameraCut
            );
        }

        ensureCompositePipelinesMatchFormat();

        // Switch back to native SwapChain for final full-res composite / debug view and vanilla HUD/GUI.
        renderer.getMainPass().rebindMainTarget();

        if (pipelineReady) {
            Renderer.pushDebugSection("Hybrid_DebugComposite");

            drawDebugComposite(renderer, cmd);

            Renderer.popDebugSection();
        }

        this.prevUnjitteredVP.set(this.currUnjitteredVP);
        this.prevJitterX = this.currJitterX;
        this.prevJitterY = this.currJitterY;
        this.prevCamX = this.pendingCamX;
        this.prevCamY = this.pendingCamY;
        this.prevCamZ = this.pendingCamZ;
        if (validForward) {
            this.prevForward.set(this.currForward);
        }
        this.hasPrevForward = validForward;
        this.prevCameraType = currCameraType;
        this.frameCounter++;
        this.worldFrameCounter++;
    }

    private void drawDebugComposite(Renderer renderer, VkCommandBuffer cmd) {
        boolean useDirectTonemap = (HybridConfig.DEBUG_VIEW == HybridConfig.DebugView.LIT
                && this.tonemapPresentPipeline != null
                && this.upscalerManager != null);
        if (!useDirectTonemap && this.debugCompositePipeline == null) {
            return;
        }

        GlStateManager._disableBlend();
        GlStateManager._disableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        VRenderSystem.disableCull();
        VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

        if (useDirectTonemap) {
            int currentFrame = Renderer.getCurrentFrame();
            renderer.bindGraphicsPipeline(this.tonemapPresentPipeline);
            this.presentParamsDesc.setBuffer(this.upscalerManager.getParamsBuffer(currentFrame));
            this.presentExposureDesc.setBuffer(this.upscalerManager.getExposureStateBuffer());
            VTextureSelector.bindTexture(0, this.upscalerManager.getUpscaledHdr());
            VTextureSelector.bindTexture(1, this.upscalerManager.getBloomUp0());
            renderer.uploadAndBindUBOs(this.tonemapPresentPipeline);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        } else {
            renderer.bindGraphicsPipeline(this.debugCompositePipeline);

            VTextureSelector.bindTexture(0, this.mrtGbuffer.getAlbedo());
            VTextureSelector.bindTexture(1, this.mrtGbuffer.getNormalMat());
            VTextureSelector.bindTexture(2, this.mrtGbuffer.getMotion());
            VTextureSelector.bindTexture(3, this.mrtGbuffer.getEmissive());
            VTextureSelector.bindTexture(4, this.shadowMap.getDepthImage());
            VTextureSelector.bindTexture(5, this.voxelWorldManager.getVoxelOccupancy());
            VTextureSelector.bindTexture(6, this.voxelWorldManager.getVoxelAlbedoEmit());
            VTextureSelector.bindTexture(7, this.voxelWorldManager.getVoxelSupermask());
            VTextureSelector.bindTexture(8, this.mrtGbuffer.getDepth());
            VTextureSelector.bindTexture(9, this.svgfDenoiserManager.getDenoisedIrradiance());
            VTextureSelector.bindTexture(10, this.giManager.getGiPrefilteredHalf());
            VTextureSelector.bindTexture(11, this.directLightManager.getSunIrradiance());
            VTextureSelector.bindTexture(12, this.volumetricManager.getHdrColor());
            VTextureSelector.bindTexture(13, this.upscalerManager.getUpscaledHdr());
            this.debugLightGridDesc.setBuffer(this.lightGridManager.getLightGridBuffer());

            renderer.uploadAndBindUBOs(this.debugCompositePipeline);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }

        VRenderSystem.enableCull();
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(true);
    }

    public void finishTonemapHudProfile() {
        if (this.tonemapHudActive) {
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.TONEMAP_HUD);
            this.tonemapHudActive = false;
        }
    }

    private boolean supportsTransferSrc(SwapChain swapChain) {
        if (swapChain == null || !swapChain.hasImages()) {
            return false;
        }
        long id = swapChain.getId();
        if (id == VK_NULL_HANDLE) {
            return false;
        }
        if (id != this.checkedTransferSrcSwapChainId) {
            this.checkedTransferSrcSwapChainId = id;
            this.loggedUnsupportedTransferSrc = false;
            this.swapChainSupportsTransferSrc = false;
            try (MemoryStack stack = stackPush()) {
                var props = DeviceManager.querySurfaceProperties(DeviceManager.vkDevice.getPhysicalDevice(), stack);
                int supported = props.capabilities.supportedUsageFlags();
                this.swapChainSupportsTransferSrc = (supported & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
            } catch (Exception e) {
                Initializer.LOGGER.warn("[HybridConfig] Failed to query swapchain transfer_src support", e);
                this.swapChainSupportsTransferSrc = false;
            }
        }
        if (!this.swapChainSupportsTransferSrc && !this.loggedUnsupportedTransferSrc) {
            this.loggedUnsupportedTransferSrc = true;
            Initializer.LOGGER.warn("[HybridConfig] SwapChain does not support VK_IMAGE_USAGE_TRANSFER_SRC_BIT; skipping screenshot capture.");
        }
        return this.swapChainSupportsTransferSrc;
    }

    public boolean shouldCaptureScreenshot() {
        boolean burstDue = HybridConfig.AUTO_SCREENSHOT_BURST_COUNT > 0
                && !HybridConfig.AUTO_SCREENSHOT_BURST_PREFIX.isBlank()
                && this.burstCapturedCount < HybridConfig.AUTO_SCREENSHOT_BURST_COUNT
                && this.worldFrameCounter >= HybridConfig.AUTO_SCREENSHOT_FRAMES;
        boolean shot1Due = !burstDue
                && !this.screenshotCaptured
                && !HybridConfig.AUTO_SCREENSHOT.isBlank()
                && this.worldFrameCounter >= HybridConfig.AUTO_SCREENSHOT_FRAMES;
        boolean shot2Due = !burstDue && !shot1Due
                && this.screenshotCaptured && !this.screenshot2Captured
                && !HybridConfig.AUTO_SCREENSHOT_2.isBlank()
                && this.worldFrameCounter >= HybridConfig.AUTO_SCREENSHOT_FRAMES_2;

        if (!burstDue && !shot1Due && !shot2Due) {
            return false;
        }

        SwapChain swapChain = Renderer.getInstance().getSwapChain();
        if (swapChain == null || !swapChain.hasImages()
                || swapChain.getWidth() <= 0 || swapChain.getHeight() <= 0
                || !supportsTransferSrc(swapChain)) {
            return false;
        }

        if (burstDue) {
            this.burstPendingIndex = this.burstCapturedCount++;
            return true;
        }
        if (shot1Due) {
            this.pendingScreenshotPath = HybridConfig.AUTO_SCREENSHOT;
            this.pendingQuitAfterScreenshot = HybridConfig.AUTO_SCREENSHOT_2.isBlank() && HybridConfig.AUTO_QUIT;
            this.screenshotCaptured = true;
            return true;
        }
        this.pendingScreenshotPath = HybridConfig.AUTO_SCREENSHOT_2;
        this.pendingQuitAfterScreenshot = HybridConfig.AUTO_QUIT;
        this.screenshot2Captured = true;
        return true;
    }

    public void recordScreenshotCopy(VkCommandBuffer cmd, SwapChain swapChain) {
        if (swapChain == null || !swapChain.hasImages()
                || swapChain.getWidth() <= 0 || swapChain.getHeight() <= 0) {
            return;
        }
        Renderer.getInstance().endRenderPass(cmd);

        VulkanImage swapColor = swapChain.getColorAttachment();
        int copyW = swapChain.getWidth();
        int copyH = swapChain.getHeight();
        int copyFmt = swapChain.getFormat();
        long byteSize = (long) copyW * copyH * 4L;

        StorageBuffer targetBuffer;
        if (this.burstPendingIndex >= 0) {
            int slot = this.burstPendingIndex;
            if (this.burstStagingBuffers == null) {
                int count = HybridConfig.AUTO_SCREENSHOT_BURST_COUNT;
                this.burstStagingBuffers = new StorageBuffer[count];
                this.burstWidths = new int[count];
                this.burstHeights = new int[count];
                this.burstFormats = new int[count];
            }
            targetBuffer = new StorageBuffer(
                    "Hybrid BurstScreenshot_" + slot, byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.HOST_MEM
            );
            this.burstStagingBuffers[slot] = targetBuffer;
            this.burstWidths[slot] = copyW;
            this.burstHeights[slot] = copyH;
            this.burstFormats[slot] = copyFmt;
        } else {
            if (this.screenshotStagingBuffer != null) {
                this.screenshotStagingBuffer.scheduleFree();
            }
            this.screenshotWidth = copyW;
            this.screenshotHeight = copyH;
            this.screenshotFormat = copyFmt;
            this.screenshotStagingBuffer = new StorageBuffer(
                    "Hybrid AutoScreenshot", byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.HOST_MEM
            );
            targetBuffer = this.screenshotStagingBuffer;
        }

        try (MemoryStack stack = stackPush()) {
            swapColor.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
            );

            ImageUtil.copyImageToBuffer(
                    stack, cmd, targetBuffer.getId(), swapColor.getId(),
                    0, copyW, copyH, 0, 0, 0L, copyW, copyH
            );

            swapColor.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            );
        }
    }

    public void finalizeScreenshotAndQuitIfRequested(long submittedFence, SwapChain swapChain) {
        if (this.burstPendingIndex >= 0) {
            int idx = this.burstPendingIndex;
            this.burstPendingIndex = -1;
            int total = HybridConfig.AUTO_SCREENSHOT_BURST_COUNT;
            if (idx < total - 1) {
                // Defer waiting and disk I/O until all burst frames finish GPU submission -> zero stall between frames.
                return;
            }
            vkDeviceWaitIdle(DeviceManager.vkDevice);
            for (int i = 0; i < total; i++) {
                StorageBuffer buf = this.burstStagingBuffers != null ? this.burstStagingBuffers[i] : null;
                if (buf != null) {
                    int w = this.burstWidths != null ? this.burstWidths[i] : 0;
                    int h = this.burstHeights != null ? this.burstHeights[i] : 0;
                    int fmt = this.burstFormats != null ? this.burstFormats[i] : swapChain.getFormat();
                    if (w > 0 && h > 0) {
                        writeStagingBufferToPng(buf, w, h, fmt, HybridConfig.AUTO_SCREENSHOT_BURST_PREFIX + i + ".png");
                    }
                    buf.scheduleFree();
                    this.burstStagingBuffers[i] = null;
                }
            }
            if (HybridConfig.AUTO_QUIT) {
                HybridBenchmarkHelper.logBenchmarkSummaryIfEnabled();
                Initializer.LOGGER.info("[GpuPassProfiler] {}", Renderer.getInstance().getGpuPassProfiler().getSummary());
                Initializer.LOGGER.info("[HybridConfig] autoQuit=true -> stopping Minecraft cleanly.");
                Minecraft.getInstance().stop();
            }
            return;
        }

        if (this.screenshotStagingBuffer == null || this.pendingScreenshotPath == null) {
            return;
        }
        String savePath = this.pendingScreenshotPath;
        boolean shouldQuit = this.pendingQuitAfterScreenshot;
        this.pendingScreenshotPath = null;
        this.pendingQuitAfterScreenshot = false;

        vkWaitForFences(DeviceManager.vkDevice, submittedFence, true, VUtil.UINT64_MAX);
        if (this.screenshotWidth > 0 && this.screenshotHeight > 0) {
            writeStagingBufferToPng(this.screenshotStagingBuffer, this.screenshotWidth, this.screenshotHeight, this.screenshotFormat, savePath);
        }
        this.screenshotStagingBuffer.scheduleFree();
        this.screenshotStagingBuffer = null;

        if (shouldQuit) {
            HybridBenchmarkHelper.logBenchmarkSummaryIfEnabled();
            Initializer.LOGGER.info("[GpuPassProfiler] {}", Renderer.getInstance().getGpuPassProfiler().getSummary());
            Initializer.LOGGER.info("[HybridConfig] autoQuit=true -> stopping Minecraft cleanly.");
            Minecraft.getInstance().stop();
        }
    }

    private void writeStagingBufferToPng(StorageBuffer staging, int w, int h, int fmt, String savePath) {
        try {
            long ptr = staging.getDataPtr();
            boolean isBgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);

            try (NativeImage image = new NativeImage(w, h, false)) {
                for (int y = 0; y < h; y++) {
                    long rowPtr = ptr + (long) y * w * 4L;
                    for (int x = 0; x < w; x++) {
                        int pixel = MemoryUtil.memGetInt(rowPtr + (long) x * 4L);
                        if (isBgra) {
                            pixel = ColorUtil.BGRAtoRGBA(pixel);
                        }
                        image.setPixelABGR(x, y, pixel | 0xFF000000);
                    }
                }
                Path outPath = Path.of(savePath);
                if (outPath.getParent() != null) {
                    Files.createDirectories(outPath.getParent());
                }
                image.writeToFile(outPath);
                Initializer.LOGGER.info(
                        "[HybridConfig] Saved autoScreenshot ({}x{}, worldFrames={}) -> {}",
                        w, h, this.worldFrameCounter, outPath.toAbsolutePath()
                );
            }
        } catch (Exception e) {
            Initializer.LOGGER.error("[HybridConfig] Failed to save autoScreenshot: {}", savePath, e);
        }
    }

    private void updateRenderSizeUniform() {
        renderSizeBuffer.buffer.asFloatBuffer()
                .put(0, (float) this.renderWidth)
                .put(1, (float) this.renderHeight);
        hybridRenderSize4Buffer.buffer.asFloatBuffer()
                .put(0, (float) this.renderWidth)
                .put(1, (float) this.renderHeight)
                .put(2, 0.0f)
                .put(3, 0.0f);
    }

    private static float halton(int index, int base) {
        float result = 0.0f;
        float f = 1.0f;
        int i = index;
        while (i > 0) {
            f /= base;
            result += f * (i % base);
            i /= base;
        }
        return result;
    }

    public void cleanUp() {
        if (this.debugCompositePipeline != null) {
            this.debugCompositePipeline.cleanUp();
            this.debugCompositePipeline = null;
        }
        if (this.tonemapPresentPipeline != null) {
            this.tonemapPresentPipeline.cleanUp();
            this.tonemapPresentPipeline = null;
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.cleanUp();
            this.upscalerManager = null;
        }
        if (this.translucentPassManager != null) {
            this.translucentPassManager.cleanUp();
            this.translucentPassManager = null;
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.cleanUp();
            this.volumetricManager = null;
        }
        if (this.svgfDenoiserManager != null) {
            this.svgfDenoiserManager.cleanUp();
            this.svgfDenoiserManager = null;
        }
        if (this.giManager != null) {
            this.giManager.cleanUp();
            this.giManager = null;
        }
        if (this.directLightManager != null) {
            this.directLightManager.cleanUp();
            this.directLightManager = null;
        }
        if (this.lightGridManager != null) {
            this.lightGridManager.cleanUp();
            this.lightGridManager = null;
        }
        if (this.voxelWorldManager != null) {
            this.voxelWorldManager.cleanUp();
            this.voxelWorldManager = null;
        }
        if (this.shadowMap != null) {
            this.shadowMap.cleanUp();
            this.shadowMap = null;
        }
        if (this.mrtGbuffer != null) {
            this.mrtGbuffer.cleanUp();
            this.mrtGbuffer = null;
        }
        if (this.screenshotStagingBuffer != null) {
            this.screenshotStagingBuffer.scheduleFree();
            this.screenshotStagingBuffer = null;
        }
        if (this.burstStagingBuffers != null) {
            for (int i = 0; i < this.burstStagingBuffers.length; i++) {
                if (this.burstStagingBuffers[i] != null) {
                    this.burstStagingBuffers[i].scheduleFree();
                    this.burstStagingBuffers[i] = null;
                }
            }
            this.burstStagingBuffers = null;
            this.burstWidths = null;
            this.burstHeights = null;
            this.burstFormats = null;
        }
        if (instance == this) {
            instance = null;
        }
    }

    public MrtGbuffer getMrtGbuffer() {
        return this.mrtGbuffer;
    }

    public ShadowMap getShadowMap() {
        return this.shadowMap;
    }

    public int getRenderWidth() {
        return this.renderWidth;
    }

    public int getRenderHeight() {
        return this.renderHeight;
    }

    public static MappedBuffer getCurrUnjitteredVP() {
        return currUnjitteredVPBuffer;
    }

    public static MappedBuffer getPrevUnjitteredVP() {
        return prevUnjitteredVPBuffer;
    }

    public static MappedBuffer getCameraDelta() {
        return cameraDeltaBuffer;
    }

    public static MappedBuffer getRenderSize() {
        return renderSizeBuffer;
    }

    public static MappedBuffer getInvCurrUnjitteredVP() {
        return invCurrUnjitteredVPBuffer;
    }

    public static MappedBuffer getInvCurrMVP() {
        return invCurrMVPBuffer;
    }

    public static MappedBuffer getSunColorAndElev() {
        return sunColorAndElevBuffer;
    }

    public static MappedBuffer getVoxelCamOffset() {
        return voxelCamOffsetBuffer;
    }

    public static MappedBuffer getVoxelOriginMod() {
        return voxelOriginModBuffer;
    }

    public static MappedBuffer getLightGridCamOffset() {
        return lightGridCamOffsetBuffer;
    }

    public static MappedBuffer getLightGridOriginInfo() {
        return lightGridOriginInfoBuffer;
    }

    public VoxelWorldManager getVoxelWorldManager() {
        return this.voxelWorldManager;
    }

    public LightGridManager getLightGridManager() {
        return this.lightGridManager;
    }

    public int getWorldFrameCounter() {
        return this.worldFrameCounter;
    }

    public UpscalerManager getUpscalerManager() {
        return this.upscalerManager;
    }
}
