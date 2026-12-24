package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.minecraft.client.CameraType;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.level.LightLayer;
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
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.CelestialState;
import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtSpecularManager;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.Uniforms;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;

import static org.lwjgl.system.MemoryStack.stackPush;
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
    private static final int MAX_MOVING_ENTITIES = MovingEntityTracker.MAX_TRACKED_ENTITIES;
    private static final MappedBuffer hybridCamDelta4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer hybridRenderSize4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer hybridMovingEntityMetaBuffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer hybridMovingEntitiesBuffer = new MappedBuffer(MAX_MOVING_ENTITIES * 12 * Float.BYTES);

    private static HybridWorldRenderer instance;

    private final FrameLightingContext frameContext = new FrameLightingContext();
    private final CelestialState celestialState = new CelestialState();
    private final MovingEntityTracker movingEntityTracker = new MovingEntityTracker();
    private final HybridScreenshotHelper screenshotHelper = new HybridScreenshotHelper();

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
    private RtAccelerationManager rtAccelerationManager;
    private SharcRadianceCache sharcRadianceCache;
    private RtSpecularManager rtSpecularManager;
    private DirectLightManager directLightManager;
    private GiManager giManager;
    private SvgfDenoiserManager svgfDenoiserManager;
    private AtmosphereManager atmosphereManager;
    private WeatherSimulationManager weatherSimulationManager;
    private VolumetricManager volumetricManager;
    private TranslucentPassManager translucentPassManager;
    private UpscalerManager upscalerManager;
    private RainParticleManager rainParticleManager;
    private PostProcessManager postProcessManager;
    private GraphicsPipeline debugCompositePipeline;
    private StorageBufferDescriptor debugLightGridDesc;
    private int bakedCompositeColorFormat = VK_FORMAT_UNDEFINED;
    private int bakedCompositeDepthFormat = VK_FORMAT_UNDEFINED;

    private final VulkanImage[] windowAReadBatch = new VulkanImage[17];
    private final VulkanImage[] windowAWriteBatch = new VulkanImage[7];
    private final VulkanImage[] windowARwBatch = new VulkanImage[3];
    private final VulkanImage[] windowBReadBatch = new VulkanImage[7];
    private final VulkanImage[] windowBWriteBatch = new VulkanImage[9];
    private final VulkanImage[] windowBRwBatch = new VulkanImage[1];
    private final VulkanImage[] postWindowBReadBatch = new VulkanImage[12];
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
    private int haltonFrameCounter = 0;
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
    private volatile boolean pendingUpscalerReinit = false;
    private volatile boolean pendingShadowResize = false;
    private volatile boolean pendingCloudResize = false;
    private volatile boolean pendingRtReinit = false;
    private volatile boolean pendingRtPipelineReinit = false;
    private boolean frameWasFirst = true;
    private boolean hasPrevFrame = false;
    private long lastTimeNs = 0L;
    private double accumulatedTimeSec = 0.0;
    private final BlockPos.MutableBlockPos eyeBlockPos = new BlockPos.MutableBlockPos();
    private float smoothEyeSkyLight = 1.0f;
    private boolean hasSmoothEyeSkyLight = false;
    private float smoothRainWetness = 0.0f;
    private boolean hasSmoothRainWetness = false;
    private float smoothBiomeTemp = 0.65f;
    private float smoothBiomeHum = 0.45f;
    private boolean hasSmoothBiome = false;
    private boolean tonemapHudActive = false;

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
        this.shadowMap.setCelestialState(this.celestialState);
        this.shadowMap.setFrameContext(this.frameContext);
        this.shadowMap.init();

        this.atmosphereManager = new AtmosphereManager();
        this.atmosphereManager.init(Renderer.getFramesNum());
        this.weatherSimulationManager = new WeatherSimulationManager();
        this.weatherSimulationManager.init(Renderer.getFramesNum());
        this.frameContext.celestial = this.celestialState;

        this.voxelWorldManager = new VoxelWorldManager();
        this.voxelWorldManager.init(Renderer.getFramesNum());

        this.lightGridManager = new LightGridManager();
        this.lightGridManager.init(Renderer.getFramesNum());

        this.rtAccelerationManager = new RtAccelerationManager();
        this.rtAccelerationManager.init(Renderer.getFramesNum());

        this.sharcRadianceCache = new SharcRadianceCache();
        this.sharcRadianceCache.init(Renderer.getFramesNum());

        this.rtSpecularManager = new RtSpecularManager();
        this.rtSpecularManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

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

        this.rainParticleManager = new RainParticleManager();
        this.rainParticleManager.init(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, Renderer.getFramesNum());

        this.upscalerManager = new UpscalerManager();
        this.upscalerManager.init(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, Renderer.getFramesNum());

        Framebuffer mainFb = Renderer.getInstance().getMainPass().getMainFramebuffer();
        int swapFmt = mainFb != null ? mainFb.getFormat() : VK_FORMAT_UNDEFINED;
        this.postProcessManager = new PostProcessManager();
        this.postProcessManager.init(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, Renderer.getFramesNum(), swapFmt);

        createDebugCompositePipeline();
    }

    private void createDebugCompositePipeline() {
        this.debugCompositePipeline = HybridResourceUtil.cleanUpPipeline(this.debugCompositePipeline);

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
        if (this.postProcessManager != null) {
            this.postProcessManager.ensurePresentPipelineMatchesFormat(colorFormat);
        }
        if (this.debugCompositePipeline == null
                || colorFormat != this.bakedCompositeColorFormat
                || depthFormat != this.bakedCompositeDepthFormat) {
            if (this.debugCompositePipeline != null) {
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
        if (this.rtAccelerationManager != null) {
            this.rtAccelerationManager.resetWorldState();
        }
        if (this.sharcRadianceCache != null) {
            this.sharcRadianceCache.resetHistory();
        }
        if (this.rtSpecularManager != null) {
            this.rtSpecularManager.resetHistory();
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
        if (this.atmosphereManager != null) {
            this.atmosphereManager.resetHistory();
        }
        if (this.weatherSimulationManager != null) {
            this.weatherSimulationManager.resetHistory();
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.resetHistory();
        }
        this.movingEntityTracker.reset();
        MemoryUtil.memPutFloat(hybridMovingEntityMetaBuffer.ptr, 0.0f);
        if (this.upscalerManager != null) {
            this.upscalerManager.requestReset();
        }
        if (this.rainParticleManager != null) {
            this.rainParticleManager.resetState();
        }
        if (this.postProcessManager != null) {
            this.postProcessManager.requestReset(true);
        }
        this.hasPrevFrame = false;
        this.frameWasFirst = true;
        this.hasPrevForward = false;
        this.prevCameraType = null;
        this.pendingLevelReset = true;
        this.worldFrameCounter = 0;
        this.haltonFrameCounter = 0;
        this.prevJitterX = 0.0f;
        this.prevJitterY = 0.0f;
        this.cameraDelta.zero();
        this.lastTimeNs = 0L;
        this.hasSmoothEyeSkyLight = false;
        this.smoothRainWetness = 0.0f;
        this.hasSmoothRainWetness = false;
        this.smoothBiomeTemp = 0.65f;
        this.smoothBiomeHum = 0.45f;
        this.hasSmoothBiome = false;
    }

    public void scheduleRenderScaleResize() {
        this.pendingRenderScaleResize = true;
    }

    public void scheduleUpscalerReinit() {
        this.pendingUpscalerReinit = true;
    }

    public void scheduleShadowResolutionResize() {
        this.pendingShadowResize = true;
    }

    public void scheduleCloudResize() {
        this.pendingCloudResize = true;
    }

    public void scheduleRtReinit() {
        this.pendingRtReinit = true;
    }

    public void scheduleRtPipelineReinit() {
        this.pendingRtPipelineReinit = true;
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
        if (this.rtAccelerationManager != null) {
            this.rtAccelerationManager.recreateForFrames(newFramesNum);
        }
        if (this.sharcRadianceCache != null) {
            this.sharcRadianceCache.recreateForFrames(newFramesNum);
        }
        if (this.rtSpecularManager != null) {
            this.rtSpecularManager.recreateForFrames(newFramesNum);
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
        if (this.atmosphereManager != null) {
            this.atmosphereManager.recreateForFrames(newFramesNum);
        }
        if (this.weatherSimulationManager != null) {
            this.weatherSimulationManager.recreateForFrames(newFramesNum);
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.recreateForFrames(newFramesNum);
        }
        if (this.rainParticleManager != null) {
            this.rainParticleManager.recreateForFrames(newFramesNum);
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.recreateForFrames(newFramesNum);
        }
        if (this.postProcessManager != null) {
            this.postProcessManager.recreateForFrames(newFramesNum);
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
        float invW = 1.0f / Math.max(1, this.renderWidth);
        float invH = 1.0f / Math.max(1, this.renderHeight);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr, (float) this.renderWidth);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 4L, (float) this.renderHeight);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 8L, this.currJitterX * invW);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 12L, this.currJitterY * invH);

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
        if (this.rtSpecularManager != null) {
            this.rtSpecularManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.translucentPassManager != null) {
            this.translucentPassManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.rainParticleManager != null) {
            this.rainParticleManager.resize(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight);
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.resize(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight);
        }
        if (this.postProcessManager != null) {
            this.postProcessManager.resize(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight);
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

        if (HybridConfig.JITTER_ENABLED && HybridConfig.UPSCALER_MODE != HybridConfig.UpscalerMode.NONE) {
            int haltonIdx = (this.haltonFrameCounter % HALTON_SEQUENCE_LENGTH) + 1;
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

        this.currUnjitteredVP.getToAddress(currUnjitteredVPBuffer.ptr);
        this.prevUnjitteredVP.getToAddress(prevUnjitteredVPBuffer.ptr);
        this.invCurrMVP.getToAddress(invCurrMVPBuffer.ptr);

        this.cameraDelta.set(
                (float) (camX - this.prevCamX),
                (float) (camY - this.prevCamY),
                (float) (camZ - this.prevCamZ)
        );
        MemoryUtil.memPutFloat(cameraDeltaBuffer.ptr, this.cameraDelta.x);
        MemoryUtil.memPutFloat(cameraDeltaBuffer.ptr + 4L, this.cameraDelta.y);
        MemoryUtil.memPutFloat(cameraDeltaBuffer.ptr + 8L, this.cameraDelta.z);
        MemoryUtil.memPutFloat(hybridCamDelta4Buffer.ptr, this.cameraDelta.x);
        MemoryUtil.memPutFloat(hybridCamDelta4Buffer.ptr + 4L, this.cameraDelta.y);
        MemoryUtil.memPutFloat(hybridCamDelta4Buffer.ptr + 8L, this.cameraDelta.z);
        MemoryUtil.memPutFloat(hybridCamDelta4Buffer.ptr + 12L, 0.0f);
        float invW = 1.0f / Math.max(1, this.renderWidth);
        float invH = 1.0f / Math.max(1, this.renderHeight);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr, (float) this.renderWidth);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 4L, (float) this.renderHeight);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 8L, this.currJitterX * invW);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 12L, this.currJitterY * invH);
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
        if (this.pendingUpscalerReinit) {
            this.pendingUpscalerReinit = false;
            if (this.upscalerManager != null) {
                this.upscalerManager.reinitBackend();
                this.hasPrevFrame = false;
                this.frameWasFirst = true;
            }
        }
        if (this.pendingShadowResize) {
            this.pendingShadowResize = false;
            if (this.shadowMap != null) {
                this.shadowMap.resizeNearCascade(HybridConfig.SHADOW_RESOLUTION);
            }
        }
        if (this.pendingCloudResize) {
            this.pendingCloudResize = false;
            Vulkan.waitIdle();
            if (this.volumetricManager != null) {
                this.volumetricManager.resizeClouds();
            }
        }
        if (this.pendingRtReinit || this.pendingRtPipelineReinit) {
            boolean fullRebuild = this.pendingRtReinit;
            this.pendingRtReinit = false;
            this.pendingRtPipelineReinit = false;
            Vulkan.waitIdle();
            if (fullRebuild && this.rtAccelerationManager != null) {
                this.rtAccelerationManager.init(Renderer.getFramesNum());
            }
            if (this.sharcRadianceCache != null) {
                this.sharcRadianceCache.rebuildPipelinesForRt();
            }
            if (this.rtSpecularManager != null) {
                this.rtSpecularManager.rebuildPipelinesForRt();
            }
            if (this.shadowMap != null) {
                this.shadowMap.syncResourcesForRtMode();
            }
            if (this.directLightManager != null) {
                this.directLightManager.rebuildPipelinesForRt();
            }
            if (this.giManager != null) {
                this.giManager.rebuildPipelinesForRt();
            }
            if (this.volumetricManager != null) {
                this.volumetricManager.rebuildPipelinesForRt();
            }
            if (this.translucentPassManager != null) {
                this.translucentPassManager.rebuildPipelineForRt();
            }
            if (this.rainParticleManager != null) {
                this.rainParticleManager.rebuildPipelinesForRt();
            }
            if (fullRebuild && this.rtAccelerationManager != null && this.rtAccelerationManager.isActive()) {
                Minecraft mcReinit = Minecraft.getInstance();
                if (mcReinit != null && mcReinit.levelRenderer != null) {
                    mcReinit.levelRenderer.allChanged();
                }
            }
            this.hasPrevFrame = false;
            this.frameWasFirst = true;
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
        this.movingEntityTracker.update(
                level, camX, camY, camZ, partialTick, hybridMovingEntityMetaBuffer, hybridMovingEntitiesBuffer);

        if (this.shadowMap != null) {
            this.shadowMap.render(level, camX, camY, camZ, partialTick);
        }
        if (this.rtAccelerationManager != null && this.rtAccelerationManager.isActive()) {
            this.rtAccelerationManager.update(cmd, frameIndex, level, camX, camY, camZ, this.shadowMap);
        }

        renderer.setHybridWorldPassActive(true);
        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.GBUFFER);
        renderer.beginMrtRenderPass(this.mrtGbuffer, true);

        Renderer.pushDebugSection("Hybrid_GBuffer");
    }

    private void updateWorldVolumeUniforms(double camX, double camY, double camZ) {
        this.currUnjitteredVP.invert(this.invCurrUnjitteredVP);
        this.invCurrUnjitteredVP.getToAddress(invCurrUnjitteredVPBuffer.ptr);

        if (this.voxelWorldManager != null) {
            int vx = this.voxelWorldManager.getOriginBlockX();
            int vy = this.voxelWorldManager.getOriginBlockY();
            int vz = this.voxelWorldManager.getOriginBlockZ();
            MemoryUtil.memPutFloat(voxelCamOffsetBuffer.ptr, (float) (camX - vx));
            MemoryUtil.memPutFloat(voxelCamOffsetBuffer.ptr + 4L, (float) (camY - vy));
            MemoryUtil.memPutFloat(voxelCamOffsetBuffer.ptr + 8L, (float) (camZ - vz));
            MemoryUtil.memPutFloat(voxelCamOffsetBuffer.ptr + 12L,
                    this.frameContext != null ? this.frameContext.waterSurfaceY : (float) camY);
            MemoryUtil.memPutFloat(voxelOriginModBuffer.ptr, (float) (vx & 127));
            MemoryUtil.memPutFloat(voxelOriginModBuffer.ptr + 4L, (float) (vy & 127));
            MemoryUtil.memPutFloat(voxelOriginModBuffer.ptr + 8L, (float) (vz & 127));
            MemoryUtil.memPutFloat(voxelOriginModBuffer.ptr + 12L, 0.0f);
        }

        if (this.lightGridManager != null) {
            int gx = this.lightGridManager.getGridOriginBlockX();
            int gy = this.lightGridManager.getGridOriginBlockY();
            int gz = this.lightGridManager.getGridOriginBlockZ();
            MemoryUtil.memPutFloat(lightGridCamOffsetBuffer.ptr, (float) (camX - gx));
            MemoryUtil.memPutFloat(lightGridCamOffsetBuffer.ptr + 4L, (float) (camY - gy));
            MemoryUtil.memPutFloat(lightGridCamOffsetBuffer.ptr + 8L, (float) (camZ - gz));
            MemoryUtil.memPutFloat(lightGridCamOffsetBuffer.ptr + 12L, 0.0f);
            MemoryUtil.memPutFloat(lightGridOriginInfoBuffer.ptr, (float) this.lightGridManager.getGridOriginCellX());
            MemoryUtil.memPutFloat(lightGridOriginInfoBuffer.ptr + 4L, (float) this.lightGridManager.getGridOriginCellY());
            MemoryUtil.memPutFloat(lightGridOriginInfoBuffer.ptr + 8L, (float) this.lightGridManager.getGridOriginCellZ());
            MemoryUtil.memPutFloat(lightGridOriginInfoBuffer.ptr + 12L, (float) this.lightGridManager.getActiveLightCount());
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
        boolean rainWorldReset = this.pendingLevelReset
                || this.frameWasFirst
                || !this.hasPrevFrame
                || (this.worldFrameCounter <= 2)
                || (this.cameraDelta.lengthSquared() > 64.0f);
        boolean cameraCut = rainWorldReset
                || largeRotation
                || perspectiveChanged;
        this.pendingLevelReset = false;
        this.frameWasFirst = false;

        if (cameraCut) {
            if (this.sharcRadianceCache != null) {
                this.sharcRadianceCache.resetHistory();
            }
            if (this.rtSpecularManager != null) {
                this.rtSpecularManager.resetHistory();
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
            if (this.upscalerManager != null) {
                this.upscalerManager.requestReset();
            }
            if (this.postProcessManager != null) {
                this.postProcessManager.requestReset(false);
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
        this.frameContext.populateEnvironment(mc, level);
        this.frameContext.invCurrUnjitteredVP.set(this.invCurrUnjitteredVP);
        this.frameContext.dtSec = (float) dtSec;
        this.frameContext.celestial = this.celestialState;
        if (level != null && this.frameContext.dimMode == EnvironmentState.DIM_OVERWORLD) {
            this.eyeBlockPos.set(Mth.floor(this.pendingCamX), Mth.floor(this.pendingCamY), Mth.floor(this.pendingCamZ));
            var biome = level.getBiome(this.eyeBlockPos).value();
            float rawTemp = biome.getBaseTemperature();
            float targetTemp = Float.isFinite(rawTemp) ? Math.clamp(rawTemp, 0.0f, 1.5f) : 0.65f;
            this.frameContext.biomeHasRain = biome.hasPrecipitation();
            float targetHum = this.frameContext.biomeHasRain
                    ? Math.clamp(0.45f + this.frameContext.rainLevel * 0.45f, 0.0f, 1.0f)
                    : 0.12f;
            if (!this.hasSmoothBiome || cameraCut || dtSec <= 0.0) {
                this.smoothBiomeTemp = targetTemp;
                this.smoothBiomeHum = targetHum;
                this.hasSmoothBiome = true;
            } else {
                float alpha = 1.0f - (float) Math.exp(-dtSec * 0.5);
                this.smoothBiomeTemp += (targetTemp - this.smoothBiomeTemp) * alpha;
                this.smoothBiomeHum += (targetHum - this.smoothBiomeHum) * alpha;
            }
            this.frameContext.biomeTemperature = this.smoothBiomeTemp;
            this.frameContext.biomeHumidity = this.smoothBiomeHum;
        } else {
            this.frameContext.biomeTemperature = 0.65f;
            this.frameContext.biomeHumidity = 0.0f;
            this.frameContext.biomeHasRain = false;
            this.smoothBiomeTemp = 0.65f;
            this.smoothBiomeHum = 0.45f;
            this.hasSmoothBiome = false;
        }
        if (this.frameContext.isUnderwater && this.frameContext.dimMode == EnvironmentState.DIM_OVERWORLD && level != null) {
            this.frameContext.waterSurfaceY = EnvironmentState.findWaterSurfaceY(
                    level, this.pendingCamX, this.pendingCamY, this.pendingCamZ, this.eyeBlockPos);
        } else {
            this.frameContext.waterSurfaceY = (float) this.pendingCamY;
        }
        MemoryUtil.memPutFloat(voxelCamOffsetBuffer.ptr + 12L, this.frameContext.waterSurfaceY);
        if (this.giManager != null) {
            this.giManager.setFrameContext(this.frameContext);
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.setFrameContext(this.frameContext);
        }
        if (this.translucentPassManager != null) {
            this.translucentPassManager.setFrameContext(this.frameContext);
        }

        float targetEyeSky = 1.0f;
        if (level != null) {
            if (this.frameContext.dimMode != EnvironmentState.DIM_OVERWORLD) {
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

        if (!HybridConfig.RT_RAIN_PUDDLES_ENABLED || !HybridConfig.isSpecularPassActive()) {
            this.smoothRainWetness = 0.0f;
            this.hasSmoothRainWetness = false;
        } else {
            float targetRain = EnvironmentState.getRainWetness(level, this.frameContext.dimMode, this.eyeBlockPos);
            if (cameraCut || !this.hasSmoothRainWetness || dtSec <= 0.0) {
                this.smoothRainWetness = targetRain;
                this.hasSmoothRainWetness = true;
            } else {
                float rate = (targetRain > this.smoothRainWetness) ? 0.14f : 0.08f;
                float alpha = 1.0f - (float) Math.exp(-dtSec * rate);
                this.smoothRainWetness = Mth.lerp(alpha, this.smoothRainWetness, targetRain);
                if (this.smoothRainWetness < 1e-4f) {
                    this.smoothRainWetness = 0.0f;
                }
            }
        }
        this.frameContext.rainWetness = this.smoothRainWetness;

        int currentFrame = Renderer.getCurrentFrame();
        float jitterDeltaX = (this.hasPrevFrame && !cameraCut) ? (this.currJitterX - this.prevJitterX) : 0.0f;
        float jitterDeltaY = (this.hasPrevFrame && !cameraCut) ? (this.currJitterY - this.prevJitterY) : 0.0f;

        boolean pipelineReady = false;
        if (this.directLightManager != null && this.giManager != null && this.volumetricManager != null) {
            // 1. Update SHaRC anchor/params first so rtFlags (including RT_FLAG_SHARC_ACTIVE)
            //    match across SHaRC, DirectLight, Gi, and Volumetric for this frame.
            if (this.sharcRadianceCache != null && this.rtAccelerationManager != null
                    && this.rtAccelerationManager.isTlasAnchorInitialized()) {
                this.sharcRadianceCache.updateAnchor(
                        this.rtAccelerationManager.getTlasAnchorX(),
                        this.rtAccelerationManager.getTlasAnchorY(),
                        this.rtAccelerationManager.getTlasAnchorZ()
                );
            }
            boolean sharcCandidate = this.sharcRadianceCache != null && this.sharcRadianceCache.isActive();
            if (this.rtAccelerationManager != null) {
                this.rtAccelerationManager.setSharcRuntimeActive(sharcCandidate);
            }
            boolean sharcReady = sharcCandidate && this.sharcRadianceCache.prepareParams(
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.frameContext,
                    this.invCurrMVP,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    this.renderWidth, this.renderHeight
            );
            if (this.rtAccelerationManager != null && sharcReady != sharcCandidate) {
                this.rtAccelerationManager.setSharcRuntimeActive(sharcReady);
            }
            if (this.sharcRadianceCache != null) {
                this.sharcRadianceCache.clearIfNeeded(cmd);
            }

            // Update cloud Beer Shadow Map ortho matrix BEFORE DirectLightManager.prepareParams
            // so DirectLightParams receives the exact current-frame cloudShadowVP & bounds (0-frame lag).
            boolean bsmActive = false;
            if (this.shadowMap != null) {
                this.volumetricManager.updateCloudShadowParams(
                        this.pendingCamX, this.pendingCamY, this.pendingCamZ, this.shadowMap);
                bsmActive = this.volumetricManager.isBsmActive();
                this.directLightManager.setCloudShadowParams(
                        this.volumetricManager.getCloudShadowVP(),
                        this.volumetricManager.getBsmOriginX(),
                        this.volumetricManager.getBsmOriginZ(),
                        this.volumetricManager.getBsmHalfExtentM(),
                        bsmActive
                );
                if (this.translucentPassManager != null) {
                    this.translucentPassManager.setCloudShadowParams(
                            this.volumetricManager.getCloudShadowVP(),
                            this.volumetricManager.getBsmOriginX(),
                            this.volumetricManager.getBsmOriginZ(),
                            this.volumetricManager.getBsmHalfExtentM(),
                            bsmActive
                    );
                }
            }

            // Prepare params & rare/one-time clears upfront (blockFog clear + static noise LUTs)
            boolean directReady = this.directLightManager.prepareParams(
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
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
                    this.rtAccelerationManager,
                    this.invCurrMVP,
                    this.currJitteredVP,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec
            );
            boolean rainRippleActive = this.rainParticleManager != null
                    && this.rainParticleManager.getRippleGridBuffer() != null
                    && this.rainParticleManager.isRippleFieldActive();
            this.volumetricManager.setRainRippleState(rainRippleActive, this.frameContext.rainLevel);
            boolean volReady = this.volumetricManager.prepareParams(
                    cmd,
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.invCurrMVP,
                    this.prevUnjitteredVP,
                    this.cameraDelta,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec,
                    cameraCut,
                    this.smoothEyeSkyLight
            );
            if (this.rtSpecularManager != null) {
                this.rtSpecularManager.ensureDummyZeroCleared(cmd);
            }

            boolean atmoCloudsEnabled = (this.frameContext.dimMode == EnvironmentState.DIM_OVERWORLD)
                    && (mc == null || mc.options == null || mc.options.getCloudsType() != net.minecraft.client.CloudStatus.OFF);
            boolean weatherActive = false;
            if (this.weatherSimulationManager != null) {
                this.weatherSimulationManager.updateLightning(
                        level, this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                        (float) dtSec, this.frameContext.thunderLevel);
                float effCloudCoverage = (HybridConfig.TEST_CLOUD_COVERAGE >= 0.0f)
                        ? HybridConfig.TEST_CLOUD_COVERAGE
                        : HybridBenchmarkHelper.getActiveSceneCloudCoverage();
                float effCloudType = (HybridConfig.TEST_CLOUD_TYPE >= 0.0f)
                        ? HybridConfig.TEST_CLOUD_TYPE
                        : HybridBenchmarkHelper.getActiveSceneCloudType();
                float effWindSpeed = (HybridConfig.TEST_WIND_SPEED >= 0.0f)
                        ? HybridConfig.TEST_WIND_SPEED
                        : HybridBenchmarkHelper.getActiveSceneWindSpeed();
                weatherActive = this.weatherSimulationManager.prepareParams(
                        cmd,
                        currentFrame,
                        this.frameContext,
                        this.celestialState,
                        this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                        timeSec,
                        (mc != null && mc.isPaused()) ? 0.0f : (float) dtSec,
                        cameraCut,
                        effCloudCoverage,
                        effCloudType,
                        effWindSpeed
                );
            }
            boolean atmoActive = this.atmosphereManager != null && this.atmosphereManager.prepareParams(
                    cmd,
                    currentFrame,
                    this.frameContext,
                    this.celestialState,
                    this.invCurrUnjitteredVP,
                    this.currUnjitteredVP,
                    this.prevUnjitteredVP,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec,
                    atmoCloudsEnabled,
                    this.weatherSimulationManager,
                    this.volumetricManager.getCloudShadowVP(),
                    this.volumetricManager.getBsmOriginX(),
                    this.volumetricManager.getBsmOriginZ(),
                    this.volumetricManager.getBsmHalfExtentM(),
                    bsmActive
            );
            VulkanImage skyCloudEnv = (this.atmosphereManager != null)
                    ? this.atmosphereManager.getSkyCloudEnvLUT()
                    : null;
            VulkanImage beerShadowImg = (bsmActive && weatherActive)
                    ? this.volumetricManager.getBeerShadowMap()
                    : (this.atmosphereManager != null ? this.atmosphereManager.getDummyWhiteBsm() : null);

            if (directReady && giReady && volReady) {
                pipelineReady = true;
                BlockFogManager blockFog = this.volumetricManager.getBlockFog();
                boolean bfActive = blockFog != null && blockFog.isVolumeActive();
                boolean bfMarchActive = bfActive
                        || (blockFog != null && blockFog.isMarchReady() && this.volumetricManager.isUnderwaterOverworld());

                boolean specReady = this.rtSpecularManager != null && this.rtSpecularManager.prepareParams(
                        cmd,
                        currentFrame,
                        this.shadowMap,
                        this.voxelWorldManager,
                        this.lightGridManager,
                        this.rtAccelerationManager,
                        this.frameContext,
                        this.invCurrMVP,
                        this.currJitteredVP,
                        this.prevUnjitteredVP,
                        this.cameraDelta,
                        this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                        timeSec,
                        jitterDeltaX,
                        jitterDeltaY,
                        cameraCut
                );
                if (specReady) {
                    this.rtSpecularManager.recordPreWindowAFill(cmd);
                }

                try (MemoryStack stack = stackPush()) {
                    // 1a. Pre-Window A sub-batch 1a: sky-view LUT.
                    // 1b. Pre-Window A sub-batch 1b: unified cloud_prep (coverageMap + BSM) + octahedral sky/cloud env LUT.
                    //     skyCloudEnvLUT stays in GENERAL and piggybacks onto Window A's pre-barrier below.
                    GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.ATMO_LUTS);
                    try {
                        if (atmoActive) {
                            this.atmosphereManager.dispatchPreWindowASky(stack, cmd, currentFrame);
                        }
                        if (weatherActive && atmoActive) {
                            this.volumetricManager.dispatchCloudPrep(
                                    stack, cmd, currentFrame, this.weatherSimulationManager, this.atmosphereManager);
                        }
                        if (atmoActive) {
                            this.atmosphereManager.dispatchPreWindowAEnv(
                                    stack, cmd, currentFrame, this.weatherSimulationManager, beerShadowImg);
                        }
                    } finally {
                        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.ATMO_LUTS);
                    }

                    // Overlapped compute Windows A & B bracketed as a single DIRECT_LIGHT timestamp
                    // (no nested IRC_UPDATE / BLOCK_FOG timestamps inside the overlapped window).
                    GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.DIRECT_LIGHT);
                    Renderer.pushDebugSection("Hybrid_OverlapAB");
                    try {
                        // 2. Window A: 1 batched pre-barrier, NO barriers between dispatches
                        this.windowAReadBatch[0] = this.directLightManager.getPrevDistHistoryActive();
                        this.windowAReadBatch[1] = this.directLightManager.getResStatePrevActive();
                        this.windowAReadBatch[2] = this.directLightManager.getResStatsPrevActive();
                        this.windowAReadBatch[3] = this.volumetricManager.getInFroxelActive();
                        this.windowAReadBatch[4] = this.volumetricManager.getInCloudActive();
                        this.windowAReadBatch[5] = this.atmosphereManager != null ? this.atmosphereManager.getTransmittanceLUT() : null;
                        this.windowAReadBatch[6] = this.atmosphereManager != null ? this.atmosphereManager.getSkyViewLUT() : null;
                        this.windowAReadBatch[7] = skyCloudEnv;
                        this.windowAReadBatch[8] = beerShadowImg;
                        this.windowAReadBatch[9] = this.weatherSimulationManager != null ? this.weatherSimulationManager.getCloudCoverageMap() : null;
                        this.windowAReadBatch[10] = this.weatherSimulationManager != null ? this.weatherSimulationManager.getCloudNoise2D() : null;
                        this.windowAReadBatch[11] = this.weatherSimulationManager != null ? this.weatherSimulationManager.getWorleyBubbly3D() : null;
                        this.windowAReadBatch[12] = this.weatherSimulationManager != null ? this.weatherSimulationManager.getWorleySwirley3D() : null;
                        this.windowAReadBatch[13] = null;
                        this.windowAReadBatch[14] = null;
                        this.windowAReadBatch[15] = null;
                        this.windowAReadBatch[16] = null;

                        this.windowAWriteBatch[0] = this.directLightManager.getResStateTmp();
                        this.windowAWriteBatch[1] = this.directLightManager.getResStatsTmp();
                        this.windowAWriteBatch[2] = this.volumetricManager.getOutFroxelActive();
                        this.windowAWriteBatch[3] = specReady ? this.rtSpecularManager.getHizDepth() : null;
                        this.windowAWriteBatch[4] = atmoActive ? this.atmosphereManager.getAerialPerspectiveLUT() : null;
                        this.windowAWriteBatch[5] = this.volumetricManager.getCloudRawCurr();
                        this.windowAWriteBatch[6] = this.volumetricManager.getCloudAuxCurr();

                        this.windowARwBatch[0] = this.giManager.getIrcReadImage();
                        this.windowARwBatch[1] = bfActive ? blockFog.getVolume() : null;
                        this.windowARwBatch[2] = bfActive ? blockFog.getMeta() : null;

                        VulkanImage.batchTransitionCompute(stack, cmd,
                                this.windowAReadBatch, this.windowAWriteBatch, this.windowARwBatch, true);
                        if (specReady) {
                            this.rtSpecularManager.recordWindowAPreBarrier(stack, cmd);
                        }

                        this.directLightManager.dispatchTemporal(
                                cmd, currentFrame, this.mrtGbuffer, this.voxelWorldManager, this.lightGridManager);
                        this.giManager.dispatchIrcUpdate(
                                cmd, currentFrame, this.shadowMap, this.voxelWorldManager, this.lightGridManager,
                                this.rtAccelerationManager, skyCloudEnv, this.atmosphereManager, beerShadowImg);
                        this.volumetricManager.dispatchFroxelInject(
                                cmd, currentFrame, this.shadowMap, this.voxelWorldManager, this.rtAccelerationManager, this.atmosphereManager);
                        if (bfActive) {
                            this.volumetricManager.dispatchBlockFogVolumeUpdate(
                                    cmd, currentFrame, this.voxelWorldManager, this.lightGridManager, this.rtAccelerationManager);
                        }
                        if (sharcReady) {
                            this.sharcRadianceCache.dispatchUpdate(
                                    cmd, currentFrame, this.mrtGbuffer, this.shadowMap,
                                    this.voxelWorldManager, this.lightGridManager, this.rtAccelerationManager,
                                    skyCloudEnv, this.atmosphereManager, beerShadowImg);
                        }
                        if (HybridConfig.PROFILE_ATMO_DETAIL) {
                            GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.CLOUD_MARCH);
                            try {
                                this.volumetricManager.dispatchCloudRaymarchWindowA(
                                        cmd, currentFrame, this.mrtGbuffer, this.weatherSimulationManager, this.atmosphereManager);
                            } finally {
                                GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.CLOUD_MARCH);
                            }
                        } else {
                            this.volumetricManager.dispatchCloudRaymarchWindowA(
                                    cmd, currentFrame, this.mrtGbuffer, this.weatherSimulationManager, this.atmosphereManager);
                        }
                        if (atmoActive) {
                            this.atmosphereManager.dispatchAerialWindowA(cmd, currentFrame);
                        }
                        if (specReady) {
                            this.rtSpecularManager.dispatchWindowAPrep(
                                    cmd, currentFrame, this.mrtGbuffer, this.voxelWorldManager);
                        }

                        // 3. Window B: 1 batched barrier between A and B.
                        // ircVolume stays in GENERAL so irc_update overlaps across BOTH Window A and B!
                        // outCloud and aerialPerspectiveLUT also stay in GENERAL until post-Window B barrier.
                        this.windowBReadBatch[0] = this.directLightManager.getResStateTmp();
                        this.windowBReadBatch[1] = this.directLightManager.getResStatsTmp();
                        this.windowBReadBatch[2] = this.volumetricManager.getOutFroxelActive();
                        this.windowBReadBatch[3] = bfActive ? blockFog.getVolume() : null;
                        this.windowBReadBatch[4] = this.volumetricManager.getCloudRawCurr();
                        this.windowBReadBatch[5] = this.volumetricManager.getCloudAuxCurr();
                        this.windowBReadBatch[6] = this.volumetricManager.getInCloudMetaActive();

                        this.windowBWriteBatch[0] = this.directLightManager.getBlockIrradiance();
                        this.windowBWriteBatch[1] = this.directLightManager.getSunIrradiance();
                        this.windowBWriteBatch[2] = this.directLightManager.getResStateCurrActive();
                        this.windowBWriteBatch[3] = this.directLightManager.getResStatsCurrActive();
                        this.windowBWriteBatch[4] = this.directLightManager.getCurrDistHistoryActive();
                        this.windowBWriteBatch[5] = this.volumetricManager.getFroxelAccum();
                        this.windowBWriteBatch[6] = bfMarchActive ? blockFog.getHalfFog() : null;
                        this.windowBWriteBatch[7] = this.volumetricManager.getOutCloudActive();
                        this.windowBWriteBatch[8] = this.volumetricManager.getOutCloudMetaActive();

                        this.windowBRwBatch[0] = specReady ? this.rtSpecularManager.getHizDepth() : null;

                        VulkanImage.batchTransitionCompute(stack, cmd,
                                this.windowBReadBatch, this.windowBWriteBatch, this.windowBRwBatch, true);
                        if (sharcReady) {
                            this.sharcRadianceCache.recordUpdateToResolveBarrier(stack, cmd);
                        }

                        this.directLightManager.dispatchDirectLighting(
                                cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager,
                                this.rtAccelerationManager, beerShadowImg);
                        this.volumetricManager.dispatchFroxelRaymarch(cmd, currentFrame);
                        if (bfMarchActive) {
                            this.volumetricManager.dispatchBlockFogHalfMarch(
                                    cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager, this.atmosphereManager);
                        }
                        if (HybridConfig.PROFILE_ATMO_DETAIL) {
                            GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.CLOUD_RESOLVE);
                            try {
                                this.volumetricManager.dispatchCloudResolveWindowB(
                                        cmd, currentFrame, this.mrtGbuffer, this.weatherSimulationManager, this.atmosphereManager);
                            } finally {
                                GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.CLOUD_RESOLVE);
                            }
                        } else {
                            this.volumetricManager.dispatchCloudResolveWindowB(
                                    cmd, currentFrame, this.mrtGbuffer, this.weatherSimulationManager, this.atmosphereManager);
                        }
                        if (sharcReady) {
                            this.sharcRadianceCache.dispatchResolve(cmd, currentFrame);
                        }
                        if (specReady) {
                            this.rtSpecularManager.dispatchWindowBPrep(cmd, currentFrame);
                        }
                    } finally {
                        Renderer.popDebugSection();
                        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.DIRECT_LIGHT);
                    }
                }

                // Flip DirectLight history pointers before SVGF reads getCurrDistHistory()/getPrevDistHistory()
                this.directLightManager.commitFrame(this.lightGridManager);

                // 4. Post-Window B barrier (1 batched barrier, readInFragment = true for ircVolume, froxelAccum
                //    & aerialPerspectiveLUT because TranslucentPassManager samples them in the fragment shader).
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
                    this.postWindowBReadBatch[9] = specReady ? this.rtSpecularManager.getHizDepth() : null;
                    this.postWindowBReadBatch[10] = atmoActive ? this.atmosphereManager.getAerialPerspectiveLUT() : null;
                    this.postWindowBReadBatch[11] = this.volumetricManager.getOutCloudMetaActive();

                    this.postWindowBWriteBatch[0] = this.giManager.getGiDiffuseHalf();

                    VulkanImage.batchTransitionCompute(stack, cmd,
                            this.postWindowBReadBatch, this.postWindowBWriteBatch, null, true);
                    if (sharcReady) {
                        this.sharcRadianceCache.recordResolveToReadBarrier(stack, cmd);
                    }
                }

                // Diffuse GI + prefilter reads sunIrradiance, blockIrradiance, ircVolume, and skyCloudEnvLUT
                this.giManager.dispatchDiffuseAndPrefilter(
                        cmd,
                        currentFrame,
                        this.mrtGbuffer,
                        this.shadowMap,
                        this.voxelWorldManager,
                        this.lightGridManager,
                        this.rtAccelerationManager,
                        this.sharcRadianceCache,
                        this.directLightManager.getSunIrradiance(),
                        this.directLightManager.getBlockIrradiance(),
                        skyCloudEnv,
                        this.atmosphereManager,
                        beerShadowImg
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

                if (specReady && this.svgfDenoiserManager != null && this.rtSpecularManager != null) {
                    this.rtSpecularManager.render(
                            cmd,
                            currentFrame,
                            this.mrtGbuffer,
                            this.directLightManager,
                            this.svgfDenoiserManager,
                            this.shadowMap,
                            this.voxelWorldManager,
                            this.lightGridManager,
                            this.giManager,
                            this.rtAccelerationManager,
                            this.sharcRadianceCache,
                            skyCloudEnv,
                            this.atmosphereManager,
                            beerShadowImg
                    );
                }

                if (this.svgfDenoiserManager != null) {
                    this.volumetricManager.dispatchComposite(
                            cmd,
                            currentFrame,
                            this.mrtGbuffer,
                            this.directLightManager,
                            this.svgfDenoiserManager,
                            this.voxelWorldManager,
                            this.upscalerManager != null ? this.upscalerManager.getDepthR32f() : null,
                            this.rtSpecularManager != null ? this.rtSpecularManager.getDenoisedSpecular() : null,
                            this.rainParticleManager != null ? this.rainParticleManager.getRippleGridBuffer() : null,
                            this.atmosphereManager,
                            this.weatherSimulationManager
                    );
                }
            }
        }

        if (this.shadowMap != null) {
            var sunColor = this.shadowMap.getSunColor();
            float intensity = this.shadowMap.getSunIntensity();
            MemoryUtil.memPutFloat(sunColorAndElevBuffer.ptr, sunColor.x * intensity);
            MemoryUtil.memPutFloat(sunColorAndElevBuffer.ptr + 4L, sunColor.y * intensity);
            MemoryUtil.memPutFloat(sunColorAndElevBuffer.ptr + 8L, sunColor.z * intensity);
            MemoryUtil.memPutFloat(sunColorAndElevBuffer.ptr + 12L, this.shadowMap.getRawSunElevation());
        }

        if (pipelineReady && this.translucentPassManager != null && this.volumetricManager != null) {
            boolean rainRippleActive = this.rainParticleManager != null
                    && this.rainParticleManager.getRippleGridBuffer() != null
                    && this.rainParticleManager.isRippleFieldActive();
            boolean weatherWasActive = this.weatherSimulationManager != null && this.weatherSimulationManager.isActiveThisFrame();
            VulkanImage translucentBsm = (this.volumetricManager.isBsmActive() && weatherWasActive)
                    ? this.volumetricManager.getBeerShadowMap()
                    : (this.atmosphereManager != null ? this.atmosphereManager.getDummyWhiteBsm() : null);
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
                    this.voxelWorldManager,
                    this.shadowMap,
                    this.giManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.currModelView,
                    this.currJitteredProj,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec,
                    this.smoothEyeSkyLight,
                    this.rainParticleManager != null ? this.rainParticleManager.getRippleGridBuffer() : null,
                    rainRippleActive,
                    this.frameContext.rainLevel,
                    this.atmosphereManager,
                    translucentBsm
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

        if (pipelineReady && this.rainParticleManager != null && this.volumetricManager != null
                && this.upscalerManager != null && this.upscalerManager.getUpscaledHdr() != null
                && this.shadowMap != null && this.voxelWorldManager != null
                && this.giManager != null && this.lightGridManager != null) {
            this.frameContext.camX = this.pendingCamX;
            this.frameContext.camY = this.pendingCamY;
            this.frameContext.camZ = this.pendingCamZ;
            this.frameContext.camDeltaX = this.cameraDelta.x;
            this.frameContext.camDeltaY = this.cameraDelta.y;
            this.frameContext.camDeltaZ = this.cameraDelta.z;
            this.frameContext.timeSec = timeSec;
            this.frameContext.eyeSkyLight = this.smoothEyeSkyLight;
            this.frameContext.jitterX = this.currJitterX;
            this.frameContext.jitterY = this.currJitterY;
            this.frameContext.currUnjitteredVP.set(this.currUnjitteredVP);
            this.frameContext.currJitteredVP.set(this.currJitteredVP);
            this.frameContext.shadowVP.set(this.shadowMap.getShadowVPMatrix());
            this.frameContext.farShadowVP.set(this.shadowMap.getFarShadowVPMatrix());
            var farOff = this.shadowMap.getFarCamOffset();
            this.frameContext.farShadowCamOffX = farOff.x;
            this.frameContext.farShadowCamOffY = farOff.y;
            this.frameContext.farShadowCamOffZ = farOff.z;
            this.frameContext.farCascadeActive = this.shadowMap.getFarDepthImage() != null
                    && !HybridConfig.skipFarAndColoredShadows();
            var sDir = this.shadowMap.getSunDirection();
            var sCol = this.shadowMap.getSunColor();
            this.frameContext.sunDirX = sDir.x;
            this.frameContext.sunDirY = sDir.y;
            this.frameContext.sunDirZ = sDir.z;
            this.frameContext.rawSunElevation = this.shadowMap.getRawSunElevation();
            this.frameContext.sunColorR = sCol.x;
            this.frameContext.sunColorG = sCol.y;
            this.frameContext.sunColorB = sCol.z;
            this.frameContext.sunIntensity = this.shadowMap.getSunIntensity();
            this.frameContext.voxelCamOffsetX = (float) (this.pendingCamX - this.voxelWorldManager.getOriginBlockX());
            this.frameContext.voxelCamOffsetY = (float) (this.pendingCamY - this.voxelWorldManager.getOriginBlockY());
            this.frameContext.voxelCamOffsetZ = (float) (this.pendingCamZ - this.voxelWorldManager.getOriginBlockZ());
            this.frameContext.voxelOriginModX = this.voxelWorldManager.getOriginBlockX() & 127;
            this.frameContext.voxelOriginModY = this.voxelWorldManager.getOriginBlockY() & 127;
            this.frameContext.voxelOriginModZ = this.voxelWorldManager.getOriginBlockZ() & 127;
            this.frameContext.gridCamOffsetX = (float) (this.pendingCamX - this.lightGridManager.getGridOriginBlockX());
            this.frameContext.gridCamOffsetY = (float) (this.pendingCamY - this.lightGridManager.getGridOriginBlockY());
            this.frameContext.gridCamOffsetZ = (float) (this.pendingCamZ - this.lightGridManager.getGridOriginBlockZ());
            this.frameContext.gridOriginCellX = this.lightGridManager.getGridOriginCellX();
            this.frameContext.gridOriginCellY = this.lightGridManager.getGridOriginCellY();
            this.frameContext.gridOriginCellZ = this.lightGridManager.getGridOriginCellZ();
            this.frameContext.activeLightCount = this.lightGridManager.getActiveLightCount();

            if (this.weatherSimulationManager != null && this.weatherSimulationManager.isActiveThisFrame()) {
                this.rainParticleManager.setExternalWeatherWind(
                        this.weatherSimulationManager.getLocalWindX(),
                        this.weatherSimulationManager.getLocalWindZ(),
                        this.weatherSimulationManager.getLocalStormStrength(),
                        true
                );
            } else {
                this.rainParticleManager.setExternalWeatherWind(0.0f, 0.0f, 0.0f, false);
            }
            this.rainParticleManager.renderRain(
                    cmd,
                    currentFrame,
                    level,
                    this.frameContext,
                    this.mrtGbuffer,
                    this.upscalerManager.getUpscaledHdr(),
                    this.volumetricManager.getHdrColor(),
                    this.volumetricManager.getFroxelAccum(),
                    this.volumetricManager.getBlockFogVolume(),
                    this.volumetricManager.getBlockFogAnchorX(),
                    this.volumetricManager.getBlockFogAnchorY(),
                    this.volumetricManager.getBlockFogAnchorZ(),
                    this.volumetricManager.isBlockFogVolumeActive(),
                    this.voxelWorldManager,
                    this.shadowMap,
                    this.giManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.atmosphereManager != null ? this.atmosphereManager.getSkyCloudEnvLUT() : null,
                    this.currModelView,
                    this.currJitteredProj,
                    (float) dtSec,
                    rainWorldReset
            );
        }

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.TONEMAP_HUD);
        this.tonemapHudActive = true;
        if (pipelineReady && this.postProcessManager != null && this.upscalerManager != null && this.volumetricManager != null) {
            this.postProcessManager.runExposureAndBloom(
                    cmd,
                    currentFrame,
                    this.volumetricManager.getHdrColor(),
                    this.upscalerManager.getUpscaledHdr(),
                    this.displayWidth,
                    this.displayHeight,
                    this.renderWidth,
                    this.renderHeight,
                    this.shadowMap != null ? this.shadowMap.getRawSunElevation() : 0.0f,
                    cameraCut,
                    this.frameContext.dimMode,
                    this.frameContext.hasSkyLight,
                    this.weatherSimulationManager != null ? this.weatherSimulationManager.getLocalStormStrength() : 0.0f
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
        if (mc == null || !mc.isPaused()) {
            this.haltonFrameCounter++;
        }
        this.worldFrameCounter++;
    }

    private void drawDebugComposite(Renderer renderer, VkCommandBuffer cmd) {
        boolean useDirectTonemap = (HybridConfig.DEBUG_VIEW == HybridConfig.DebugView.LIT
                && this.postProcessManager != null
                && this.postProcessManager.isPresentReady()
                && this.upscalerManager != null);
        if (!useDirectTonemap && this.debugCompositePipeline == null) {
            return;
        }

        if (useDirectTonemap) {
            this.postProcessManager.drawPresent(
                    cmd,
                    Renderer.getCurrentFrame(),
                    this.upscalerManager.getUpscaledHdr(),
                    this.displayWidth,
                    this.displayHeight
            );
            return;
        }

        GlStateManager._disableBlend();
        GlStateManager._disableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        VRenderSystem.disableCull();
        VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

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

    public boolean shouldCaptureScreenshot() {
        return this.screenshotHelper.shouldCaptureScreenshot(this.worldFrameCounter);
    }

    public void recordScreenshotCopy(VkCommandBuffer cmd, SwapChain swapChain) {
        this.screenshotHelper.recordScreenshotCopy(cmd, swapChain);
    }

    public void finalizeScreenshotAndQuitIfRequested(long submittedFence, SwapChain swapChain) {
        this.screenshotHelper.finalizeScreenshotAndQuitIfRequested(submittedFence, swapChain, this.worldFrameCounter);
    }

    private void updateRenderSizeUniform() {
        MemoryUtil.memPutFloat(renderSizeBuffer.ptr, (float) this.renderWidth);
        MemoryUtil.memPutFloat(renderSizeBuffer.ptr + 4L, (float) this.renderHeight);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr, (float) this.renderWidth);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 4L, (float) this.renderHeight);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 8L, 0.0f);
        MemoryUtil.memPutFloat(hybridRenderSize4Buffer.ptr + 12L, 0.0f);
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
        this.debugCompositePipeline = HybridResourceUtil.cleanUpPipeline(this.debugCompositePipeline);
        if (this.postProcessManager != null) {
            this.postProcessManager.cleanUp();
            this.postProcessManager = null;
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.cleanUp();
            this.upscalerManager = null;
        }
        if (this.rainParticleManager != null) {
            this.rainParticleManager.cleanUp();
            this.rainParticleManager = null;
        }
        if (this.translucentPassManager != null) {
            this.translucentPassManager.cleanUp();
            this.translucentPassManager = null;
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.cleanUp();
            this.volumetricManager = null;
        }
        if (this.atmosphereManager != null) {
            this.atmosphereManager.cleanUp();
            this.atmosphereManager = null;
        }
        if (this.weatherSimulationManager != null) {
            this.weatherSimulationManager.cleanUp();
            this.weatherSimulationManager = null;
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
        if (this.rtSpecularManager != null) {
            this.rtSpecularManager.cleanUp();
            this.rtSpecularManager = null;
        }
        if (this.sharcRadianceCache != null) {
            this.sharcRadianceCache.cleanUp();
            this.sharcRadianceCache = null;
        }
        if (this.rtAccelerationManager != null) {
            this.rtAccelerationManager.cleanUp();
            this.rtAccelerationManager = null;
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
        this.screenshotHelper.cleanUp();
        this.movingEntityTracker.reset();
        this.smoothBiomeTemp = 0.65f;
        this.smoothBiomeHum = 0.45f;
        this.hasSmoothBiome = false;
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

    public RtAccelerationManager getRtAccelerationManager() {
        return this.rtAccelerationManager;
    }

    public int getWorldFrameCounter() {
        return this.worldFrameCounter;
    }

    public UpscalerManager getUpscalerManager() {
        return this.upscalerManager;
    }

    public PostProcessManager getPostProcessManager() {
        return this.postProcessManager;
    }
}
