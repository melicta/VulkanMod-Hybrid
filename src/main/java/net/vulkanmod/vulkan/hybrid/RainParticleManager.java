package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.levelgen.Heightmap;
import net.vulkanmod.Initializer;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.render.vertex.CustomVertexFormat;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import com.mojang.blaze3d.opengl.GlStateManager;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdBeginRenderingKHR;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdEndRenderingKHR;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * GPU-driven physically-based rain streak, splash droplet/jet &amp; world-space ripple pass.
 *
 * <p>Executes after {@link UpscalerManager} and before {@link PostProcessManager}:
 * <ol>
 *   <li>{@link GpuPassProfiler.Pass#RAIN_SIM}: two-stage compute dispatch in one profiler bracket
 *       ({@code 512×64} rain update + ripple record + splash spawn, Sync2 barrier on
 *       {@code splashParticlesBuf}, then {@code 64×64} splash update &amp; triple compaction) simulating
 *       up to 32,768 rain drops across 3 observer-centric LOD shells + 4,096 ring-buffered splashes
 *       against a synced {@code 128×128} precipitation heightmap + {@code uVoxelOccupancy}, and writing
 *       four {@code VkDrawIndirectCommand} structs.</li>
 *   <li>{@link GpuPassProfiler.Pass#RAIN_RENDER}: single depthless dynamic rendering pass onto native-res
 *       {@code upscaledHdr} with jitter-aligned {@code gDepth} {@code textureGather} visibility,
 *       premultiplied alpha blending, and four vertexless {@code vkCmdDrawIndirect} calls.</li>
 * </ol>
 */
public final class RainParticleManager {

    public static final int PARAMS_BYTES = 608;
    public static final int MAX_RAIN_PARTICLES = RainPhysicsModel.MAX_RAIN_PARTICLES;
    public static final int MAX_SPLASH_PARTICLES = RainPhysicsModel.MAX_SPLASH_PARTICLES;
    private static final int RAIN_WORKGROUPS = (MAX_RAIN_PARTICLES + 63) / 64;
    private static final int SPLASH_WORKGROUPS = (MAX_SPLASH_PARTICLES + 63) / 64;

    private static final int RAIN_PARTICLE_STRIDE = 48;   // 3 * vec4
    private static final int SPLASH_PARTICLE_STRIDE = 48; // 3 * vec4 (SplashEvent)
    private static final int INDIRECT_BUFFER_BYTES = 80;  // rainCmd + splashDropCmd + splashJetCmd + splashSubCmd + counters
    private static final int RIPPLE_GRID_BYTES = 4096 * 4 + 8192 * 16; // 147,456 B (144 KB)
    private static final float DRY_DECAY_SEC = 0.75f;

    private static final int HM_SIZE = 128;               // 8 x 8 chunks
    private static final int HM_CHUNKS = HM_SIZE / 16;    // 8
    private static final int HM_BYTES = HM_SIZE * HM_SIZE * 4;

    private int renderWidth = 1;
    private int renderHeight = 1;
    private int displayWidth = 1;
    private int displayHeight = 1;
    private int framesNum = 0;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private StorageBuffer rainParticlesBuf;
    private StorageBuffer splashParticlesBuf;
    private StorageBuffer visibleRainIndicesBuf;
    private StorageBuffer visibleSplashDropIndicesBuf;
    private StorageBuffer visibleSplashJetIndicesBuf;
    private StorageBuffer visibleSplashSubIndicesBuf;
    private StorageBuffer indirectArgsBuf;
    private StorageBuffer rippleGridBuf;
    private StorageBuffer[] hmBuffers;
    private boolean[] hmFrameDirty = new boolean[0];
    private final int[] hmCpuCells = new int[HM_SIZE * HM_SIZE];
    private final boolean[] chunkQuartRain = new boolean[16];
    private final long[] cachedChunkKeys = new long[HM_CHUNKS * HM_CHUNKS];
    private final BlockPos.MutableBlockPos scratchPos = new BlockPos.MutableBlockPos();
    private int hmOriginChunkX = Integer.MIN_VALUE;
    private int hmOriginChunkZ = Integer.MIN_VALUE;
    private long lastVoxelChangeGen = -1L;
    private boolean hmForceRebuild = true;

    private ByteBuffer indirectResetBuf;
    private final VulkanImage[] savedTextures = new VulkanImage[9];

    // Compute pipeline & descriptors (bindings 0..18)
    private ComputePipeline simPipeline;
    private StorageBufferDescriptor simParamsDesc;
    private StorageBufferDescriptor simRainDesc;
    private StorageBufferDescriptor simSplashDesc;
    private StorageBufferDescriptor simVisRainDesc;
    private StorageBufferDescriptor simVisSplashDropDesc;
    private StorageBufferDescriptor simIndirectDesc;
    private ImageDescriptor simVoxelOccDesc;
    private StorageBufferDescriptor simHmDesc;
    private ImageDescriptor simDepthDesc;
    private StorageBufferDescriptor simRippleGridDesc;
    private StorageBufferDescriptor simVisSplashJetDesc;
    private ImageDescriptor simVoxelAlbedoDesc;
    private ImageDescriptor simShadowMapDesc;
    private ImageDescriptor simIrcDesc;
    private StorageBufferDescriptor simLightsDesc;
    private StorageBufferDescriptor simGridDesc;
    private StorageBufferDescriptor simVisSplashSubDesc;
    private ImageDescriptor simBlockFogVolDesc;
    private ImageDescriptor simSkyCloudEnvDesc;

    // Graphics pipelines & descriptors (depthless, native display resolution)
    private GraphicsPipeline streakPipeline;
    private StorageBufferDescriptor streakParamsDesc;
    private StorageBufferDescriptor streakParticlesDesc;
    private StorageBufferDescriptor streakIndicesDesc;
    private StorageBufferDescriptor streakLightsDesc;
    private StorageBufferDescriptor streakGridDesc;
    private AccelerationStructureDescriptor streakTlasDesc;

    private GraphicsPipeline splashDropPipeline;
    private StorageBufferDescriptor splashDropParamsDesc;
    private StorageBufferDescriptor splashDropParticlesDesc;
    private StorageBufferDescriptor splashDropIndicesDesc;

    private GraphicsPipeline splashJetPipeline;
    private StorageBufferDescriptor splashJetParamsDesc;
    private StorageBufferDescriptor splashJetParticlesDesc;
    private StorageBufferDescriptor splashJetIndicesDesc;

    private GraphicsPipeline splashSubPipeline;
    private StorageBufferDescriptor splashSubParamsDesc;
    private StorageBufferDescriptor splashSubParticlesDesc;
    private StorageBufferDescriptor splashSubIndicesDesc;

    private boolean pipelineRtEnabled = false;

    // Per-frame state
    private boolean pendingReset = true;
    private boolean wasActiveLastFrame = false;
    private boolean rippleFieldActive = false;
    private float dryDecayRemainingSec = 0.0f;
    private boolean rippleNeedsClear = true;
    private int frameCounter = 0;
    private float smoothWindAngle = 0.42f;
    private boolean hasSmoothWindAngle = false;
    private boolean externalWeatherWindActive = false;
    private float externalWindX = 0.0f;
    private float externalWindZ = 0.0f;
    private float externalStormStrength = 0.0f;
    private final Vector3f eyeCamRel = new Vector3f();
    private final Vector3f camRight = new Vector3f(1.0f, 0.0f, 0.0f);
    private final Vector3f camForward = new Vector3f(0.0f, 0.0f, -1.0f);
    private final Vector3f camVel = new Vector3f();
    private final Matrix4f invModelView = new Matrix4f();

    public void init(int renderW, int renderH, int displayW, int displayH, int framesNum) {
        this.renderWidth = Math.max(1, renderW);
        this.renderHeight = Math.max(1, renderH);
        this.displayWidth = Math.max(1, displayW);
        this.displayHeight = Math.max(1, displayH);
        this.framesNum = Math.max(1, framesNum);

        this.indirectResetBuf = MemoryUtil.memAlloc(INDIRECT_BUFFER_BYTES);
        this.indirectResetBuf.putInt(0, 6);   // rainCmd.vertexCount
        this.indirectResetBuf.putInt(4, 0);   // rainCmd.instanceCount
        this.indirectResetBuf.putInt(8, 0);   // rainCmd.firstVertex
        this.indirectResetBuf.putInt(12, 0);  // rainCmd.firstInstance
        this.indirectResetBuf.putInt(16, 36); // splashDropCmd.vertexCount
        this.indirectResetBuf.putInt(20, 0);  // splashDropCmd.instanceCount
        this.indirectResetBuf.putInt(24, 0);  // splashDropCmd.firstVertex
        this.indirectResetBuf.putInt(28, 0);  // splashDropCmd.firstInstance
        this.indirectResetBuf.putInt(32, 6);  // splashJetCmd.vertexCount
        this.indirectResetBuf.putInt(36, 0);  // splashJetCmd.instanceCount
        this.indirectResetBuf.putInt(40, 0);  // splashJetCmd.firstVertex
        this.indirectResetBuf.putInt(44, 0);  // splashJetCmd.firstInstance
        this.indirectResetBuf.putInt(48, 24); // splashSubCmd.vertexCount
        this.indirectResetBuf.putInt(52, 0);  // splashSubCmd.instanceCount
        this.indirectResetBuf.putInt(56, 0);  // splashSubCmd.firstVertex
        this.indirectResetBuf.putInt(60, 0);  // splashSubCmd.firstInstance
        this.indirectResetBuf.putInt(64, 0);  // counters.x (splashRingCursor)
        this.indirectResetBuf.putInt(68, 0);
        this.indirectResetBuf.putInt(72, 0);
        this.indirectResetBuf.putInt(76, 0);

        this.paramsBuffers = new PerFrameParamBuffer("RainParams", PARAMS_BYTES, this.framesNum);
        this.rainParticlesBuf = new StorageBuffer(
                "RainParticles", (long) MAX_RAIN_PARTICLES * RAIN_PARTICLE_STRIDE, MemoryTypes.GPU_MEM);
        this.splashParticlesBuf = new StorageBuffer(
                "RainSplashes", (long) MAX_SPLASH_PARTICLES * SPLASH_PARTICLE_STRIDE, MemoryTypes.GPU_MEM);
        this.visibleRainIndicesBuf = new StorageBuffer(
                "VisibleRainIndices", (long) MAX_RAIN_PARTICLES * 4L, MemoryTypes.GPU_MEM);
        this.visibleSplashDropIndicesBuf = new StorageBuffer(
                "VisibleSplashDropIndices", (long) MAX_SPLASH_PARTICLES * 4L, MemoryTypes.GPU_MEM);
        this.visibleSplashJetIndicesBuf = new StorageBuffer(
                "VisibleSplashJetIndices", (long) MAX_SPLASH_PARTICLES * 4L, MemoryTypes.GPU_MEM);
        this.visibleSplashSubIndicesBuf = new StorageBuffer(
                "VisibleSplashSubIndices", (long) MAX_SPLASH_PARTICLES * 4L, MemoryTypes.GPU_MEM);
        this.indirectArgsBuf = new StorageBuffer(
                "RainIndirectArgs",
                INDIRECT_BUFFER_BYTES,
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                MemoryTypes.GPU_MEM
        );
        this.rippleGridBuf = new StorageBuffer(
                "RainRippleGrid",
                RIPPLE_GRID_BYTES,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                MemoryTypes.GPU_MEM
        );

        createHeightmapBuffers(this.framesNum);
        createPipelines();
        resetState();
    }

    public StorageBuffer getRippleGridBuffer() {
        return this.rippleGridBuf;
    }

    public boolean isRippleFieldActive() {
        return this.rippleFieldActive;
    }

    /**
     * Supplies an optional wind/storm vector from {@code WeatherSimulationManager}.
     * When {@code active} is {@code false} (or any value is non-finite), falls back to
     * {@link RainPhysicsModel} with no changes to existing behavior.
     */
    public void setExternalWeatherWind(float windX, float windZ, float stormStrength, boolean active) {
        if (active && Float.isFinite(windX) && Float.isFinite(windZ) && Float.isFinite(stormStrength)) {
            this.externalWeatherWindActive = true;
            this.externalWindX = windX;
            this.externalWindZ = windZ;
            this.externalStormStrength = Mth.clamp(stormStrength, 0.0f, 1.0f);
        } else {
            this.externalWeatherWindActive = false;
        }
    }

    private void createHeightmapBuffers(int count) {
        freeHeightmapBuffers();
        this.hmBuffers = new StorageBuffer[count];
        this.hmFrameDirty = new boolean[count];
        for (int i = 0; i < count; i++) {
            this.hmBuffers[i] = new StorageBuffer("RainPrecipHm_" + i, HM_BYTES, MemoryTypes.HOST_MEM);
            this.hmFrameDirty[i] = true;
        }
        this.hmForceRebuild = true;
    }

    private void freeHeightmapBuffers() {
        if (this.hmBuffers != null) {
            for (StorageBuffer buf : this.hmBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.hmBuffers = null;
        }
        this.hmFrameDirty = new boolean[0];
    }

    private void createPipelines() {
        this.simParamsDesc = new StorageBufferDescriptor(0, "RainParamsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simRainDesc = new StorageBufferDescriptor(1, "RainParticlesBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simSplashDesc = new StorageBufferDescriptor(2, "SplashParticlesBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simVisRainDesc = new StorageBufferDescriptor(3, "VisibleRainIndicesBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simVisSplashDropDesc = new StorageBufferDescriptor(4, "VisibleSplashDropIndicesBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simIndirectDesc = new StorageBufferDescriptor(5, "IndirectArgsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simVoxelOccDesc = new ImageDescriptor(6, "usampler3D", "uVoxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.simHmDesc = new StorageBufferDescriptor(7, "PrecipHeightmapBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simDepthDesc = new ImageDescriptor(8, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.simRippleGridDesc = new StorageBufferDescriptor(9, "RainRippleGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simVisSplashJetDesc = new StorageBufferDescriptor(10, "VisibleSplashJetIndicesBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simVoxelAlbedoDesc = new ImageDescriptor(11, "sampler3D", "uVoxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.simShadowMapDesc = new ImageDescriptor(12, "sampler2D", "ShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.simIrcDesc = new ImageDescriptor(13, "sampler3D", "InIrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.simLightsDesc = new StorageBufferDescriptor(14, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simGridDesc = new StorageBufferDescriptor(15, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simVisSplashSubDesc = new StorageBufferDescriptor(16, "VisibleSplashSubIndicesBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.simBlockFogVolDesc = new ImageDescriptor(17, "sampler3D", "BlockFogVolume", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.simSkyCloudEnvDesc = new ImageDescriptor(18, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.simPipeline = ComputePipeline.builder("rain_sim")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/rain_sim.comp")
                .addStorageBuffer(this.simParamsDesc)
                .addStorageBuffer(this.simRainDesc)
                .addStorageBuffer(this.simSplashDesc)
                .addStorageBuffer(this.simVisRainDesc)
                .addStorageBuffer(this.simVisSplashDropDesc)
                .addStorageBuffer(this.simIndirectDesc)
                .addImageDescriptor(this.simVoxelOccDesc)
                .addStorageBuffer(this.simHmDesc)
                .addImageDescriptor(this.simDepthDesc)
                .addStorageBuffer(this.simRippleGridDesc)
                .addStorageBuffer(this.simVisSplashJetDesc)
                .addImageDescriptor(this.simVoxelAlbedoDesc)
                .addImageDescriptor(this.simShadowMapDesc)
                .addImageDescriptor(this.simIrcDesc)
                .addStorageBuffer(this.simLightsDesc)
                .addStorageBuffer(this.simGridDesc)
                .addStorageBuffer(this.simVisSplashSubDesc)
                .addImageDescriptor(this.simBlockFogVolDesc)
                .addImageDescriptor(this.simSkyCloudEnvDesc)
                .setPushConstantSize(16)
                .build();

        createRenderPipelines();
    }

    private void createRenderPipelines() {
        this.streakPipeline = HybridResourceUtil.cleanUpPipeline(this.streakPipeline);
        this.splashDropPipeline = HybridResourceUtil.cleanUpPipeline(this.splashDropPipeline);
        this.splashJetPipeline = HybridResourceUtil.cleanUpPipeline(this.splashJetPipeline);
        this.splashSubPipeline = HybridResourceUtil.cleanUpPipeline(this.splashSubPipeline);

        boolean useRt = HybridConfig.isRtActive();
        this.pipelineRtEnabled = useRt;

        Map<String, String> streakDefines = Map.of(
                "HYBRID_USE_RT", useRt ? "1" : "0"
        );

        PipelineConfig streakCfg = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "rain_streak")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "rain_streak")
                .addImageDescriptor(3, "sampler2D", "GDepth", 0)
                .addImageDescriptor(4, "sampler2D", "ShadowMap", 1)
                .addImageDescriptor(5, "sampler3D", "InIrc", 2)
                .addImageDescriptor(6, "sampler3D", "FroxelAccum", 3)
                .addImageDescriptor(9, "sampler2D", "ShadowMapFar", 4)
                .addImageDescriptor(10, "usampler3D", "VoxelOccupancy", 5)
                .addImageDescriptor(12, "sampler2D", "HdrSceneBg", 6)
                .addImageDescriptor(13, "sampler3D", "BlockFogVolume", 7)
                .addImageDescriptor(14, "sampler2D", "skyCloudEnvLUT", 8)
                .build();
        this.streakParamsDesc = new StorageBufferDescriptor(0, "RainParamsBuf",
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
        this.streakParticlesDesc = new StorageBufferDescriptor(1, "RainParticlesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        this.streakIndicesDesc = new StorageBufferDescriptor(2, "VisibleRainIndicesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        this.streakLightsDesc = new StorageBufferDescriptor(7, "EmissiveLightsBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.streakGridDesc = new StorageBufferDescriptor(8, "LightGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.streakTlasDesc = useRt ? new AccelerationStructureDescriptor(11, "tlas", VK_SHADER_STAGE_FRAGMENT_BIT) : null;
        List<AccelerationStructureDescriptor> streakAs = useRt ? List.of(this.streakTlasDesc) : null;
        this.streakPipeline = PipelineManager.createHybridPipeline(
                "rain_streak",
                "hybrid",
                streakCfg,
                CustomVertexFormat.NONE,
                new int[]{VK_FORMAT_R16G16B16A16_SFLOAT},
                VK_FORMAT_UNDEFINED,
                streakAs,
                streakDefines,
                this.streakParamsDesc,
                this.streakParticlesDesc,
                this.streakIndicesDesc,
                this.streakLightsDesc,
                this.streakGridDesc
        );

        PipelineConfig splashDropCfg = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "rain_splash_drop")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "rain_splash_drop")
                .addImageDescriptor(3, "sampler2D", "GDepth", 0)
                .addImageDescriptor(4, "sampler3D", "FroxelAccum", 1)
                .addImageDescriptor(5, "sampler3D", "BlockFogVolume", 2)
                .build();
        this.splashDropParamsDesc = new StorageBufferDescriptor(0, "RainParamsBuf",
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
        this.splashDropParticlesDesc = new StorageBufferDescriptor(1, "SplashParticlesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        this.splashDropIndicesDesc = new StorageBufferDescriptor(2, "VisibleSplashDropIndicesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        this.splashDropPipeline = PipelineManager.createHybridPipeline(
                "rain_splash_drop",
                "hybrid",
                splashDropCfg,
                CustomVertexFormat.NONE,
                new int[]{VK_FORMAT_R16G16B16A16_SFLOAT},
                VK_FORMAT_UNDEFINED,
                this.splashDropParamsDesc,
                this.splashDropParticlesDesc,
                this.splashDropIndicesDesc
        );

        PipelineConfig splashJetCfg = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "rain_splash_jet")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "rain_splash_jet")
                .addImageDescriptor(3, "sampler2D", "GDepth", 0)
                .addImageDescriptor(4, "sampler3D", "FroxelAccum", 1)
                .addImageDescriptor(5, "sampler3D", "BlockFogVolume", 2)
                .build();
        this.splashJetParamsDesc = new StorageBufferDescriptor(0, "RainParamsBuf",
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
        this.splashJetParticlesDesc = new StorageBufferDescriptor(1, "SplashParticlesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        this.splashJetIndicesDesc = new StorageBufferDescriptor(2, "VisibleSplashJetIndicesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        this.splashJetPipeline = PipelineManager.createHybridPipeline(
                "rain_splash_jet",
                "hybrid",
                splashJetCfg,
                CustomVertexFormat.NONE,
                new int[]{VK_FORMAT_R16G16B16A16_SFLOAT},
                VK_FORMAT_UNDEFINED,
                this.splashJetParamsDesc,
                this.splashJetParticlesDesc,
                this.splashJetIndicesDesc
        );

        PipelineConfig splashSubCfg = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "rain_splash_sub")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "rain_splash_sub")
                .addImageDescriptor(3, "sampler2D", "GDepth", 0)
                .addImageDescriptor(4, "sampler3D", "FroxelAccum", 1)
                .addImageDescriptor(5, "sampler3D", "BlockFogVolume", 2)
                .build();
        this.splashSubParamsDesc = new StorageBufferDescriptor(0, "RainParamsBuf",
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
        this.splashSubParticlesDesc = new StorageBufferDescriptor(1, "SplashParticlesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        this.splashSubIndicesDesc = new StorageBufferDescriptor(2, "VisibleSplashSubIndicesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        this.splashSubPipeline = PipelineManager.createHybridPipeline(
                "rain_splash_sub",
                "hybrid",
                splashSubCfg,
                CustomVertexFormat.NONE,
                new int[]{VK_FORMAT_R16G16B16A16_SFLOAT},
                VK_FORMAT_UNDEFINED,
                this.splashSubParamsDesc,
                this.splashSubParticlesDesc,
                this.splashSubIndicesDesc
        );
    }

    public void rebuildPipelinesForRt() {
        boolean wantRt = HybridConfig.isRtActive();
        if (this.pipelineRtEnabled != wantRt) {
            createRenderPipelines();
        }
    }

    public void recreateForFrames(int newFramesNum) {
        this.framesNum = Math.max(1, newFramesNum);
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(this.framesNum);
        }
        createHeightmapBuffers(this.framesNum);
        this.pendingReset = true;
    }

    public void resize(int renderW, int renderH, int displayW, int displayH) {
        this.renderWidth = Math.max(1, renderW);
        this.renderHeight = Math.max(1, renderH);
        this.displayWidth = Math.max(1, displayW);
        this.displayHeight = Math.max(1, displayH);
    }

    public void resetState() {
        this.pendingReset = true;
        this.wasActiveLastFrame = false;
        this.rippleFieldActive = false;
        this.dryDecayRemainingSec = 0.0f;
        this.rippleNeedsClear = true;
        this.hasSmoothWindAngle = false;
        this.externalWeatherWindActive = false;
        this.hmOriginChunkX = Integer.MIN_VALUE;
        this.hmOriginChunkZ = Integer.MIN_VALUE;
        this.lastVoxelChangeGen = -1L;
        this.hmForceRebuild = true;
        Arrays.fill(this.cachedChunkKeys, Long.MIN_VALUE);
        Arrays.fill(this.hmFrameDirty, true);
    }

    private void clearRippleGridIfNeeded(VkCommandBuffer cmd) {
        if (!this.rippleNeedsClear || this.rippleGridBuf == null) {
            return;
        }
        try (MemoryStack stack = stackPush()) {
            VkBufferMemoryBarrier2.Buffer preBar = VkBufferMemoryBarrier2.calloc(1, stack);
            preBar.sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.rippleGridBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            VkDependencyInfo preDep = VkDependencyInfo.calloc(stack);
            preDep.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            preDep.pBufferMemoryBarriers(preBar);
            vkCmdPipelineBarrier2KHR(cmd, preDep);

            vkCmdFillBuffer(cmd, this.rippleGridBuf.getId(), 0L, VK_WHOLE_SIZE, 0);

            VkBufferMemoryBarrier2.Buffer postBar = VkBufferMemoryBarrier2.calloc(1, stack);
            postBar.sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.rippleGridBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            VkDependencyInfo postDep = VkDependencyInfo.calloc(stack);
            postDep.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            postDep.pBufferMemoryBarriers(postBar);
            vkCmdPipelineBarrier2KHR(cmd, postDep);
        }
        this.rippleNeedsClear = false;
    }

    private static void ensureShaderReadLayout(MemoryStack stack, VkCommandBuffer cmd, VulkanImage img) {
        if (img == null) {
            return;
        }
        int cur = img.getCurrentLayout();
        if (cur == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }
        long srcStage = (cur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                   | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                   | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR
                   | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                   | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                   | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
        long srcAccess = (cur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? 0L
                : (VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                   | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                   | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
                   | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
        img.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                cur, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    public void renderRain(
            VkCommandBuffer cmd,
            int frameIndex,
            ClientLevel level,
            FrameLightingContext ctx,
            MrtGbuffer gbuffer,
            VulkanImage upscaledHdr,
            VulkanImage hdrSceneBg,
            VulkanImage froxelAccum,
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
            VulkanImage skyCloudEnvLUT,
            Matrix4f modelView,
            Matrix4f proj,
            float dtSec,
            boolean cameraCut
    ) {
        if (!HybridConfig.GPU_RAIN_ENABLED
                || level == null
                || ctx.dimMode != EnvironmentState.DIM_OVERWORLD
                || gbuffer == null
                || upscaledHdr == null
                || hdrSceneBg == null
                || froxelAccum == null
                || voxelWorld == null
                || voxelWorld.getVoxelOccupancy() == null
                || voxelWorld.getVoxelAlbedoEmit() == null
                || shadowMap == null
                || giManager == null
                || lightGrid == null
                || this.simPipeline == null
                || this.streakPipeline == null
                || this.splashDropPipeline == null
                || this.splashJetPipeline == null
                || this.splashSubPipeline == null
                || this.hmBuffers == null
                || frameIndex < 0
                || frameIndex >= this.hmBuffers.length) {
            if (this.wasActiveLastFrame || this.rippleFieldActive) {
                this.pendingReset = true;
                this.wasActiveLastFrame = false;
                this.rippleFieldActive = false;
                this.dryDecayRemainingSec = 0.0f;
                this.rippleNeedsClear = true;
            }
            if (this.rippleNeedsClear && cmd != null) {
                clearRippleGridIfNeeded(cmd);
            }
            return;
        }

        float safeDt = (cameraCut || dtSec <= 0.0f) ? 0.016f : Math.clamp(dtSec, 0.0005f, 0.05f);
        float rain = Mth.clamp(ctx.rainLevel, 0.0f, 1.0f);
        boolean raining = rain > 0.001f;
        if (raining) {
            this.dryDecayRemainingSec = DRY_DECAY_SEC;
            this.rippleFieldActive = true;
        } else if (this.dryDecayRemainingSec > 0.0f) {
            this.dryDecayRemainingSec = Math.max(0.0f, this.dryDecayRemainingSec - safeDt);
            this.rippleFieldActive = this.dryDecayRemainingSec > 0.0f;
            if (!this.rippleFieldActive) {
                this.rippleNeedsClear = true;
            }
        } else {
            this.rippleFieldActive = false;
        }

        if (!raining && !this.rippleFieldActive) {
            if (this.wasActiveLastFrame) {
                this.pendingReset = true;
                this.wasActiveLastFrame = false;
            }
            clearRippleGridIfNeeded(cmd);
            return;
        }

        VulkanImage gDepth = gbuffer.getDepth();
        VulkanImage ircImg = giManager.getIrcReadImage();
        VulkanImage shadowImg = shadowMap.getDepthImage();
        VulkanImage voxelOcc = voxelWorld.getVoxelOccupancy();
        VulkanImage voxelAlbedo = voxelWorld.getVoxelAlbedoEmit();
        if (gDepth == null || ircImg == null || shadowImg == null || voxelOcc == null || voxelAlbedo == null) {
            return;
        }
        VulkanImage bfVol = (blockFogVolume != null) ? blockFogVolume : ircImg;
        VulkanImage skyEnv = (skyCloudEnvLUT != null) ? skyCloudEnvLUT : hdrSceneBg;
        float bfCalib = (blockFogVolumeActive && blockFogVolume != null && ctx.fogMode < 2)
                ? HybridConfig.BLOCK_FOG_CALIBRATION
                : 0.0f;

        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null) {
            return;
        }

        boolean doReset = this.pendingReset || !this.wasActiveLastFrame || cameraCut;
        this.pendingReset = false;
        this.wasActiveLastFrame = true;
        if (doReset) {
            this.rippleNeedsClear = true;
        }
        clearRippleGridIfNeeded(cmd);

        float thunder = Mth.clamp(ctx.thunderLevel, 0.0f, 1.0f);
        float storm = RainPhysicsModel.computeStormStrength(rain, thunder);
        if (this.externalWeatherWindActive) {
            storm = Mth.lerp(0.65f, storm, this.externalStormStrength);
        }
        int activeCount = raining
                ? RainPhysicsModel.activeParticleCount(rain, thunder, HybridConfig.RAIN_DENSITY, MAX_RAIN_PARTICLES)
                : 0;

        // 1. Update CPU precipitation heightmap cache (zero alloc, dirty chunks only).
        int originChunkX = Math.floorDiv(Mth.floor(ctx.camX), 16) - (HM_CHUNKS / 2);
        int originChunkZ = Math.floorDiv(Mth.floor(ctx.camZ), 16) - (HM_CHUNKS / 2);
        updateHeightmap(level, frameIndex, originChunkX, originChunkZ);

        // 2. Pack camera-relative physics & lighting parameters.
        float targetWindAngle = RainPhysicsModel.windAngleRad(ctx.timeSec, storm);
        if (!this.hasSmoothWindAngle || doReset) {
            this.smoothWindAngle = targetWindAngle;
            this.hasSmoothWindAngle = true;
        } else {
            float wa = 1.0f - (float) Math.exp(-safeDt * 0.8f);
            this.smoothWindAngle = Mth.lerp(wa, this.smoothWindAngle, targetWindAngle);
        }
        float windSpeed = RainPhysicsModel.baseWindSpeed(rain, thunder);
        float baseWindX = (float) Math.cos(this.smoothWindAngle) * windSpeed;
        float baseWindZ = (float) Math.sin(this.smoothWindAngle) * windSpeed;
        if (this.externalWeatherWindActive) {
            baseWindX = Mth.lerp(0.85f, baseWindX, this.externalWindX);
            baseWindZ = Mth.lerp(0.85f, baseWindZ, this.externalWindZ);
        }
        float gust = RainPhysicsModel.gustStrength(rain, thunder);
        float rainRate = RainPhysicsModel.rainRateMmHr(rain, thunder);
        float mpLambda = RainPhysicsModel.marshallPalmerLambda(rainRate);
        float turb = RainPhysicsModel.turbulenceAmp(rain, thunder);
        float coherence = RainPhysicsModel.windCoherence(rain, thunder);

        // Extract camera basis & eye position in camRel space from modelView.
        this.invModelView.set(modelView).invert();
        this.eyeCamRel.set(this.invModelView.m30(), this.invModelView.m31(), this.invModelView.m32());
        this.camRight.set(this.invModelView.m00(), this.invModelView.m01(), this.invModelView.m02()).normalize();
        this.camForward.set(-this.invModelView.m20(), -this.invModelView.m21(), -this.invModelView.m22()).normalize();

        if (cameraCut || safeDt <= 1e-4f) {
            this.camVel.zero();
        } else {
            this.camVel.set(ctx.camDeltaX / safeDt, ctx.camDeltaY / safeDt, ctx.camDeltaZ / safeDt);
            float speedSq = this.camVel.lengthSquared();
            if (speedSq > 22.0f * 22.0f) {
                this.camVel.mul(22.0f / (float) Math.sqrt(speedSq));
            }
        }

        float tanHalfFovY = 1.0f / Math.max(1e-4f, Math.abs(proj.m11()));
        float nearPlane = 0.05f;
        int hmOriginBlockX = originChunkX * 16;
        int hmOriginBlockZ = originChunkZ * 16;
        float camFracHmX = (float) (ctx.camX - hmOriginBlockX);
        float camFracHmZ = (float) (ctx.camZ - hmOriginBlockZ);
        int hasShadow = (shadowMap.getDepthImage() != null && !HybridConfig.skipNearShadowMap()) ? 1 : 0;
        int eyeSkyByte = Math.clamp(Math.round(ctx.eyeSkyLight * 255.0f), 0, 255);
        int rainWetnessByte = Math.clamp(Math.round(ctx.rainWetness * 255.0f), 0, 255);
        int packedEnvFlags = eyeSkyByte | (rainWetnessByte << 8) | (ctx.isUnderwater ? (1 << 16) : 0);
        VulkanImage farShadowImg = shadowMap.getFarDepthImage();
        float hasFarCascade = (farShadowImg != null && !HybridConfig.skipFarAndColoredShadows()) ? 1.0f : 0.0f;
        float tlasOffX = 0.0f, tlasOffY = 0.0f, tlasOffZ = 0.0f;
        int rtFlags = 0;
        long tlasHandle = VK_NULL_HANDLE;
        long tlasGen = 0L;
        if (rtManager != null && rtManager.isActive()) {
            tlasOffX = (float) (ctx.camX - rtManager.getTlasAnchorX());
            tlasOffY = (float) (ctx.camY - rtManager.getTlasAnchorY());
            tlasOffZ = (float) (ctx.camZ - rtManager.getTlasAnchorZ());
            rtFlags = rtManager.getRtFlags();
            tlasHandle = rtManager.getCurrentTlasHandle(frameIndex);
            tlasGen = rtManager.getCurrentTlasGeneration(frameIndex);
        }

        this.paramWriter.reset(paramsBuf)
                .putMat4(ctx.currJitteredVP)
                .putMat4(ctx.shadowVP)
                .putVec4(
                        (float) (ctx.camX - Math.floor(ctx.camX / 1024.0) * 1024.0),
                        (float) ctx.camY,
                        (float) (ctx.camZ - Math.floor(ctx.camZ / 1024.0) * 1024.0),
                        ctx.timeSec)
                .putVec4(ctx.camDeltaX, ctx.camDeltaY, ctx.camDeltaZ, safeDt)
                .putVec4(this.camVel.x, this.camVel.y, this.camVel.z, 0.0125f)
                .putVec4(this.eyeCamRel.x, this.eyeCamRel.y, this.eyeCamRel.z, tanHalfFovY)
                .putVec4(this.camRight.x, this.camRight.y, this.camRight.z, nearPlane)
                .putVec4(this.camForward.x, this.camForward.y, this.camForward.z, rain)
                .putVec4(baseWindX, baseWindZ, gust, storm)
                .putVec4(rainRate, mpLambda, turb, coherence)
                .putVec4(ctx.sunDirX, ctx.sunDirY, ctx.sunDirZ, ctx.rawSunElevation)
                .putVec4(ctx.sunColorR, ctx.sunColorG, ctx.sunColorB, ctx.sunIntensity)
                .putVec4(ctx.voxelCamOffsetX, ctx.voxelCamOffsetY, ctx.voxelCamOffsetZ, camFracHmX)
                .putVec4(ctx.gridCamOffsetX, ctx.gridCamOffsetY, ctx.gridCamOffsetZ, camFracHmZ)
                .putVec4(ctx.envFogRgb[0], ctx.envFogRgb[1], ctx.envFogRgb[2], ctx.nightVisionScale)
                .putIVec4(ctx.voxelOriginModX, ctx.voxelOriginModY, ctx.voxelOriginModZ, ctx.dimMode)
                .putIVec4(ctx.gridOriginCellX, ctx.gridOriginCellY, ctx.gridOriginCellZ, ctx.activeLightCount)
                .putIVec4(hmOriginBlockX, hmOriginBlockZ, HM_SIZE, doReset ? 1 : 0)
                .putIVec4(this.renderWidth, this.renderHeight, activeCount, MAX_SPLASH_PARTICLES)
                .putIVec4(this.frameCounter, hasShadow, HybridConfig.RAIN_SPLASHES_ENABLED ? 1 : 0, packedEnvFlags)
                .putMat4(ctx.farShadowVP)
                .putVec4(ctx.farShadowCamOffX, ctx.farShadowCamOffY, ctx.farShadowCamOffZ, hasFarCascade)
                .putVec4(tlasOffX, tlasOffY, tlasOffZ, (float) rtFlags)
                .putMat4(ctx.currUnjitteredVP)
                .putVec4((float) this.displayWidth, (float) this.displayHeight, ctx.jitterX, ctx.jitterY)
                .putVec4(blockFogAnchorX, blockFogAnchorY, blockFogAnchorZ, bfCalib)
                .finish(PARAMS_BYTES);

        StorageBuffer hmBuf = this.hmBuffers[frameIndex];
        StorageBuffer lightsBuf = lightGrid.getActiveEmissiveLightsBuffer(frameIndex);
        StorageBuffer gridBuf = lightGrid.getLightGridBuffer();
        if (lightsBuf == null || gridBuf == null) {
            return;
        }

        // 3. Reset indirect draw instanceCounts (preserve counters at offset 64 except on reset).
        this.indirectResetBuf.position(0).limit(doReset ? INDIRECT_BUFFER_BYTES : 64);
        vkCmdUpdateBuffer(cmd, this.indirectArgsBuf.getId(), 0L, this.indirectResetBuf);
        try (MemoryStack stack = stackPush()) {
            // Ensure all sampled images are in SHADER_READ_ONLY_OPTIMAL before RAIN_SIM (under FSR3 gDepth
            // is left in DEPTH_STENCIL_READ_ONLY_OPTIMAL by TranslucentPassManager).
            ensureShaderReadLayout(stack, cmd, gDepth);
            ensureShaderReadLayout(stack, cmd, voxelOcc);
            ensureShaderReadLayout(stack, cmd, voxelAlbedo);
            ensureShaderReadLayout(stack, cmd, shadowImg);
            ensureShaderReadLayout(stack, cmd, farShadowImg);
            ensureShaderReadLayout(stack, cmd, ircImg);
            ensureShaderReadLayout(stack, cmd, froxelAccum);
            ensureShaderReadLayout(stack, cmd, bfVol);
            ensureShaderReadLayout(stack, cmd, hdrSceneBg);
            ensureShaderReadLayout(stack, cmd, skyEnv);

            VkBufferMemoryBarrier2.Buffer bufBars = VkBufferMemoryBarrier2.calloc(2, stack);
            bufBars.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                            | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.indirectArgsBuf.getId())
                    .offset(0L)
                    .size(INDIRECT_BUFFER_BYTES);
            bufBars.get(1)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.rippleGridBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            VkDependencyInfo dep = VkDependencyInfo.calloc(stack);
            dep.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            dep.pBufferMemoryBarriers(bufBars);
            vkCmdPipelineBarrier2KHR(cmd, dep);
        }

        // 4. Compute Simulation Pass (RAIN_SIM)
        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.RAIN_SIM);
        try {
            Renderer.pushDebugSection("Hybrid_RainSim");
            this.simParamsDesc.setBuffer(paramsBuf);
            this.simRainDesc.setBuffer(this.rainParticlesBuf);
            this.simSplashDesc.setBuffer(this.splashParticlesBuf);
            this.simVisRainDesc.setBuffer(this.visibleRainIndicesBuf);
            this.simVisSplashDropDesc.setBuffer(this.visibleSplashDropIndicesBuf);
            this.simIndirectDesc.setBuffer(this.indirectArgsBuf);
            this.simVoxelOccDesc.setImage(voxelOcc);
            this.simHmDesc.setBuffer(hmBuf);
            this.simDepthDesc.setImage(gDepth);
            this.simRippleGridDesc.setBuffer(this.rippleGridBuf);
            this.simVisSplashJetDesc.setBuffer(this.visibleSplashJetIndicesBuf);
            this.simVoxelAlbedoDesc.setImage(voxelAlbedo);
            this.simShadowMapDesc.setImage(shadowImg);
            this.simIrcDesc.setImage(ircImg);
            this.simLightsDesc.setBuffer(lightsBuf);
            this.simGridDesc.setBuffer(gridBuf);
            this.simVisSplashSubDesc.setBuffer(this.visibleSplashSubIndicesBuf);
            this.simBlockFogVolDesc.setImage(bfVol);
            this.simSkyCloudEnvDesc.setImage(skyEnv);
            this.simPipeline.bind(cmd, frameIndex);
            this.simPipeline.pushConstantsInt4(cmd, 0, 0, 0, 0);
            this.simPipeline.dispatch(cmd, RAIN_WORKGROUPS, 1, 1);

            try (MemoryStack stack = stackPush()) {
                VkBufferMemoryBarrier2.Buffer splashBar = VkBufferMemoryBarrier2.calloc(1, stack);
                splashBar.sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                        .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                        .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                        .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                        .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                        .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .buffer(this.splashParticlesBuf.getId())
                        .offset(0L)
                        .size(VK_WHOLE_SIZE);
                VkDependencyInfo sDep = VkDependencyInfo.calloc(stack);
                sDep.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
                sDep.pBufferMemoryBarriers(splashBar);
                vkCmdPipelineBarrier2KHR(cmd, sDep);
            }

            this.simPipeline.pushConstantsInt4(cmd, 1, 0, 0, 0);
            this.simPipeline.dispatch(cmd, SPLASH_WORKGROUPS, 1, 1);
        } finally {
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.RAIN_SIM);
        }

        // 5. Batched barrier: Compute -> DrawIndirect/Vertex/Fragment + transition upscaledHdr for dynamic rendering.
        try (MemoryStack stack = stackPush()) {
            VkBufferMemoryBarrier2.Buffer bufBars = VkBufferMemoryBarrier2.calloc(8, stack);

            // indirectArgsBuf: COMPUTE write -> DRAW_INDIRECT read
            bufBars.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.indirectArgsBuf.getId())
                    .offset(0L)
                    .size(64L);

            // visibleRainIndicesBuf: COMPUTE write -> VERTEX read
            bufBars.get(1)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.visibleRainIndicesBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            // visibleSplashDropIndicesBuf: COMPUTE write -> VERTEX read
            bufBars.get(2)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.visibleSplashDropIndicesBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            // visibleSplashJetIndicesBuf: COMPUTE write -> VERTEX read
            bufBars.get(3)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.visibleSplashJetIndicesBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            // rainParticlesBuf: COMPUTE write -> VERTEX read
            bufBars.get(4)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.rainParticlesBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            // splashParticlesBuf: COMPUTE write -> VERTEX read
            bufBars.get(5)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.splashParticlesBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            // rippleGridBuf: COMPUTE write -> next frame COMPUTE/FRAGMENT read
            bufBars.get(6)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.rippleGridBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            // visibleSplashSubIndicesBuf: COMPUTE write -> VERTEX read
            bufBars.get(7)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.visibleSplashSubIndicesBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            VkDependencyInfo dep = VkDependencyInfo.calloc(stack);
            dep.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            dep.pBufferMemoryBarriers(bufBars);
            vkCmdPipelineBarrier2KHR(cmd, dep);

            upscaledHdr.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            );
        }

        // 6. Depthless Native-Res Graphics Render Pass (RAIN_RENDER)
        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.RAIN_RENDER);
        Renderer renderer = Renderer.getInstance();
        boolean prevDyn = renderer != null && renderer.isDynamicRenderingActive();
        for (int i = 0; i < 9; i++) {
            this.savedTextures[i] = VTextureSelector.getImage(i);
        }

        boolean renderingStarted = false;
        try {
            Renderer.pushDebugSection("Hybrid_RainRender");
            if (renderer != null) {
                renderer.endRenderPass(cmd);
            }

            try (MemoryStack stack = stackPush()) {
                VkRenderingAttachmentInfo.Buffer colorAtt = VkRenderingAttachmentInfo.calloc(1, stack);
                colorAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
                colorAtt.imageView(upscaledHdr.getImageView());
                colorAtt.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                colorAtt.loadOp(VK_ATTACHMENT_LOAD_OP_LOAD);
                colorAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);

                VkRect2D renderArea = VkRect2D.malloc(stack);
                renderArea.offset().set(0, 0);
                renderArea.extent().set(this.displayWidth, this.displayHeight);

                VkRenderingInfo info = VkRenderingInfo.calloc(stack);
                info.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
                info.renderArea(renderArea);
                info.layerCount(1);
                info.pColorAttachments(colorAtt);
                info.pDepthAttachment(null);

                vkCmdBeginRenderingKHR(cmd, info);
                renderingStarted = true;
                if (renderer != null) {
                    renderer.setDynamicRenderingActive(true);
                }

                VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
                viewport.x(0.0f);
                viewport.y(this.displayHeight);
                viewport.width(this.displayWidth);
                viewport.height(-this.displayHeight);
                viewport.minDepth(0.0f);
                viewport.maxDepth(1.0f);
                vkCmdSetViewport(cmd, 0, viewport);

                VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
                scissor.offset().set(0, 0);
                scissor.extent().set(this.displayWidth, this.displayHeight);
                vkCmdSetScissor(cmd, 0, scissor);
            }

            GlStateManager._enableBlend();
            GlStateManager._disableDepthTest();
            GlStateManager._depthMask(false);
            VRenderSystem.blendFuncSeparate(
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE
            );
            VRenderSystem.disableCull();
            GlStateManager._colorMask(true, true, true, true);
            GlStateManager._disablePolygonOffset();
            VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);
            VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

            // 1. Draw subsurface plumes & rising bubbles first so above-water streaks & splashes composite over them.
            if (HybridConfig.RAIN_SPLASHES_ENABLED) {
                VTextureSelector.bindTexture(0, gDepth);
                VTextureSelector.bindTexture(1, froxelAccum);
                VTextureSelector.bindTexture(2, bfVol);

                this.splashSubParamsDesc.setBuffer(paramsBuf);
                this.splashSubParticlesDesc.setBuffer(this.splashParticlesBuf);
                this.splashSubIndicesDesc.setBuffer(this.visibleSplashSubIndicesBuf);
                renderer.bindGraphicsPipeline(this.splashSubPipeline);
                renderer.uploadAndBindUBOs(this.splashSubPipeline);
                vkCmdDrawIndirect(cmd, this.indirectArgsBuf.getId(), 48L, 1, 16);
            }

            // 2. Draw rain streaks
            VTextureSelector.bindTexture(0, gDepth);
            VTextureSelector.bindTexture(1, shadowImg);
            VTextureSelector.bindTexture(2, ircImg);
            VTextureSelector.bindTexture(3, froxelAccum);
            VTextureSelector.bindTexture(4, farShadowImg != null ? farShadowImg : shadowImg);
            VTextureSelector.bindTexture(5, voxelOcc);
            VTextureSelector.bindTexture(6, hdrSceneBg);
            VTextureSelector.bindTexture(7, bfVol);
            VTextureSelector.bindTexture(8, skyEnv);

            this.streakParamsDesc.setBuffer(paramsBuf);
            this.streakParticlesDesc.setBuffer(this.rainParticlesBuf);
            this.streakIndicesDesc.setBuffer(this.visibleRainIndicesBuf);
            this.streakLightsDesc.setBuffer(lightsBuf);
            this.streakGridDesc.setBuffer(gridBuf);
            if (this.streakTlasDesc != null) {
                this.streakTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
            }
            renderer.bindGraphicsPipeline(this.streakPipeline);
            renderer.uploadAndBindUBOs(this.streakPipeline);
            vkCmdDrawIndirect(cmd, this.indirectArgsBuf.getId(), 0L, 1, 16);

            // 3. Draw surface splash droplets & water jets
            if (HybridConfig.RAIN_SPLASHES_ENABLED) {
                VTextureSelector.bindTexture(0, gDepth);
                VTextureSelector.bindTexture(1, froxelAccum);
                VTextureSelector.bindTexture(2, bfVol);

                this.splashDropParamsDesc.setBuffer(paramsBuf);
                this.splashDropParticlesDesc.setBuffer(this.splashParticlesBuf);
                this.splashDropIndicesDesc.setBuffer(this.visibleSplashDropIndicesBuf);
                renderer.bindGraphicsPipeline(this.splashDropPipeline);
                renderer.uploadAndBindUBOs(this.splashDropPipeline);
                vkCmdDrawIndirect(cmd, this.indirectArgsBuf.getId(), 16L, 1, 16);

                this.splashJetParamsDesc.setBuffer(paramsBuf);
                this.splashJetParticlesDesc.setBuffer(this.splashParticlesBuf);
                this.splashJetIndicesDesc.setBuffer(this.visibleSplashJetIndicesBuf);
                renderer.bindGraphicsPipeline(this.splashJetPipeline);
                renderer.uploadAndBindUBOs(this.splashJetPipeline);
                vkCmdDrawIndirect(cmd, this.indirectArgsBuf.getId(), 32L, 1, 16);
            }
        } finally {
            if (renderingStarted) {
                try {
                    vkCmdEndRenderingKHR(cmd);
                } finally {
                    if (renderer != null) {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
            }
            // Restore upscaledHdr to SHADER_READ_ONLY_OPTIMAL for Exposure / Bloom / Tonemap.
            try (MemoryStack stack = stackPush()) {
                upscaledHdr.transitionLayout2(
                        stack, cmd,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT_KHR,
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                );
            }
            for (int i = 0; i < 9; i++) {
                VTextureSelector.bindTexture(i, this.savedTextures[i]);
                this.savedTextures[i] = null;
            }
            VRenderSystem.enableCull();
            VRenderSystem.blendFuncSeparate(
                    VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO
            );
            GlStateManager._disableBlend();
            GlStateManager._depthMask(true);
            VkGlFramebuffer.resetBoundFramebuffer();
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.RAIN_RENDER);
        }

        this.frameCounter++;
    }

    /**
     * Synchronizes dirty chunks in the 8x8 camera-centered chunk window into a 128x128 packed int SSBO.
     * Each entry stores signed surface top Y in low 16 bits and flags (bit0=allowsRain, bit1=isWater) in high 16 bits.
     */
    private void updateHeightmap(ClientLevel level, int frameIndex, int originChunkX, int originChunkZ) {
        long voxelGen = VoxelSectionData.getVoxelChangeGeneration();
        boolean originChanged = (originChunkX != this.hmOriginChunkX || originChunkZ != this.hmOriginChunkZ);
        boolean worldChanged = (voxelGen != this.lastVoxelChangeGen);

        if (this.hmForceRebuild || originChanged || worldChanged) {
            boolean anyUpdated = false;
            int minY = level.getMinY();
            int seaLevel = level.getSeaLevel();
            boolean fullRefresh = this.hmForceRebuild || worldChanged;

            for (int czOff = 0; czOff < HM_CHUNKS; czOff++) {
                int cz = originChunkZ + czOff;
                for (int cxOff = 0; cxOff < HM_CHUNKS; cxOff++) {
                    int cx = originChunkX + cxOff;
                    int slot = czOff * HM_CHUNKS + cxOff;
                    long key = (((long) cx) << 32) | (cz & 0xFFFFFFFFL);
                    if (!fullRefresh && this.cachedChunkKeys[slot] == key) {
                        continue;
                    }
                    if (!(level.getChunk(cx, cz, ChunkStatus.FULL, false) instanceof LevelChunk chunk)) {
                        this.cachedChunkKeys[slot] = Long.MIN_VALUE;
                        // Unknown chunk: default open sky so distant rain isn't abruptly boxed out.
                        int fallbackPacked = (1 << 16) | ((minY - 1) & 0xFFFF);
                        int baseX = cxOff * 16;
                        int baseZ = czOff * 16;
                        for (int lz = 0; lz < 16; lz++) {
                            int row = (baseZ + lz) * HM_SIZE + baseX;
                            for (int lx = 0; lx < 16; lx++) {
                                this.hmCpuCells[row + lx] = fallbackPacked;
                            }
                        }
                        anyUpdated = true;
                        continue;
                    }

                    // Sample biome precipitation at 4x4 quart grid (16 queries/chunk).
                    int chunkWorldX = cx * 16;
                    int chunkWorldZ = cz * 16;
                    for (int qz = 0; qz < 4; qz++) {
                        int wz = chunkWorldZ + qz * 4 + 2;
                        for (int qx = 0; qx < 4; qx++) {
                            int wx = chunkWorldX + qx * 4 + 2;
                            int topY = chunk.getHeight(Heightmap.Types.MOTION_BLOCKING, qx * 4 + 2, qz * 4 + 2) + 1;
                            this.scratchPos.set(wx, Math.max(minY, topY), wz);
                            Biome.Precipitation prec = level.getBiome(this.scratchPos).value()
                                    .getPrecipitationAt(this.scratchPos, seaLevel);
                            this.chunkQuartRain[qz * 4 + qx] = (prec == Biome.Precipitation.RAIN);
                        }
                    }

                    int baseX = cxOff * 16;
                    int baseZ = czOff * 16;
                    for (int lz = 0; lz < 16; lz++) {
                        int row = (baseZ + lz) * HM_SIZE + baseX;
                        int qz = lz >> 2;
                        for (int lx = 0; lx < 16; lx++) {
                            int qx = lx >> 2;
                            int topBlockY = chunk.getHeight(Heightmap.Types.MOTION_BLOCKING, lx, lz);
                            int surfaceTopY = topBlockY + 1;
                            int flags = this.chunkQuartRain[qz * 4 + qx] ? 1 : 0;
                            if (flags != 0 && topBlockY >= minY) {
                                this.scratchPos.set(chunkWorldX + lx, topBlockY, chunkWorldZ + lz);
                                if (chunk.getFluidState(this.scratchPos).is(FluidTags.WATER)) {
                                    flags |= 2;
                                }
                            }
                            this.hmCpuCells[row + lx] = (flags << 16) | (surfaceTopY & 0xFFFF);
                        }
                    }
                    this.cachedChunkKeys[slot] = key;
                    anyUpdated = true;
                }
            }

            if (anyUpdated) {
                Arrays.fill(this.hmFrameDirty, true);
            }
            this.hmOriginChunkX = originChunkX;
            this.hmOriginChunkZ = originChunkZ;
            this.lastVoxelChangeGen = voxelGen;
            this.hmForceRebuild = false;
        }

        if (this.hmFrameDirty[frameIndex]) {
            StorageBuffer hmBuf = this.hmBuffers[frameIndex];
            if (hmBuf != null && hmBuf.getDataPtr() != 0L) {
                long ptr = hmBuf.getDataPtr();
                for (int i = 0; i < this.hmCpuCells.length; i++) {
                    MemoryUtil.memPutInt(ptr + ((long) i << 2), this.hmCpuCells[i]);
                }
            }
            this.hmFrameDirty[frameIndex] = false;
        }
    }

    public void cleanUp() {
        this.simPipeline = HybridResourceUtil.cleanUpPipeline(this.simPipeline);
        this.streakPipeline = HybridResourceUtil.cleanUpPipeline(this.streakPipeline);
        this.splashDropPipeline = HybridResourceUtil.cleanUpPipeline(this.splashDropPipeline);
        this.splashJetPipeline = HybridResourceUtil.cleanUpPipeline(this.splashJetPipeline);
        this.splashSubPipeline = HybridResourceUtil.cleanUpPipeline(this.splashSubPipeline);
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        if (this.rainParticlesBuf != null) {
            this.rainParticlesBuf.scheduleFree();
            this.rainParticlesBuf = null;
        }
        if (this.splashParticlesBuf != null) {
            this.splashParticlesBuf.scheduleFree();
            this.splashParticlesBuf = null;
        }
        if (this.visibleRainIndicesBuf != null) {
            this.visibleRainIndicesBuf.scheduleFree();
            this.visibleRainIndicesBuf = null;
        }
        if (this.visibleSplashDropIndicesBuf != null) {
            this.visibleSplashDropIndicesBuf.scheduleFree();
            this.visibleSplashDropIndicesBuf = null;
        }
        if (this.visibleSplashJetIndicesBuf != null) {
            this.visibleSplashJetIndicesBuf.scheduleFree();
            this.visibleSplashJetIndicesBuf = null;
        }
        if (this.visibleSplashSubIndicesBuf != null) {
            this.visibleSplashSubIndicesBuf.scheduleFree();
            this.visibleSplashSubIndicesBuf = null;
        }
        if (this.indirectArgsBuf != null) {
            this.indirectArgsBuf.scheduleFree();
            this.indirectArgsBuf = null;
        }
        if (this.rippleGridBuf != null) {
            this.rippleGridBuf.scheduleFree();
            this.rippleGridBuf = null;
        }
        freeHeightmapBuffers();
        if (this.indirectResetBuf != null) {
            MemoryUtil.memFree(this.indirectResetBuf);
            this.indirectResetBuf = null;
        }
        Initializer.LOGGER.debug("[RainParticleManager] Cleaned up");
    }
}
