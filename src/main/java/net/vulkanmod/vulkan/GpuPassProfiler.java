package net.vulkanmod.vulkan;

import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.queue.Queue;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties;
import org.lwjgl.vulkan.VkQueryPoolCreateInfo;
import org.lwjgl.vulkan.VkQueueFamilyProperties;

import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.Arrays;
import java.util.Locale;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Per-frame GPU pass profiler backed by a Vulkan timestamp {@code VkQueryPool}.
 * Uses per-frame-in-flight query slices and non-blocking availability readback
 * after each frame's fence completes.
 */
public class GpuPassProfiler {

    public enum Pass {
        FRAME_TOTAL,
        GBUFFER,
        SHADOW_MAP,
        VOXEL_UPLOAD,
        LIGHT_GRID,
        RT_AS_BUILD,
        ATMO_LUTS,
        DIRECT_LIGHT,
        IRC_UPDATE,
        DIFFUSE_GI,
        SVGF_DENOISE,
        RT_SPECULAR,
        CLOUDS_FOG,
        CLOUD_MARCH,
        CLOUD_RESOLVE,
        BLOCK_FOG,
        TRANSLUCENT,
        RAIN_SIM,
        RAIN_RENDER,
        UPSCALER,
        TONEMAP_HUD
    }

    public static final int ROLLING_WINDOW = 60;
    public static final int LOG_INTERVAL = 60;

    private static final Pass[] PASSES = Pass.values();
    private static final int PASS_COUNT = PASSES.length;
    private static final int QUERIES_PER_FRAME = PASS_COUNT * 2;

    private static volatile GpuPassProfiler INSTANCE;

    private long queryPool = VK_NULL_HANDLE;
    private int framesNum = 0;
    private boolean supported = false;
    private float timestampPeriod = 0.0f;
    private long timestampValidMask = -1L;

    private LongBuffer resultBuffer;
    private int[] writtenStartMask = new int[0];
    private int[] writtenEndMask = new int[0];
    private boolean[] frameReset = new boolean[0];

    private final double[][] samples = new double[PASS_COUNT][ROLLING_WINDOW];
    private final int[] sampleCursor = new int[PASS_COUNT];
    private final int[] sampleCount = new int[PASS_COUNT];
    private final double[] rollingSum = new double[PASS_COUNT];
    private final double[] rollingAvgMs = new double[PASS_COUNT];
    private final long[] lastRecordedFrame = new long[PASS_COUNT];

    private long completedFrames = 0;
    private volatile String cachedSummary = "";
    private volatile String cachedF3Summary = null;

    private static final int WALL_WINDOW = 120;
    private static final int MAX_BENCH_SAMPLES = 4096;
    private final double[] wallSamplesMs = new double[WALL_WINDOW];
    private int wallCursor = 0;
    private int wallCount = 0;
    private double wallSumMs = 0.0;
    private long lastWallNs = 0L;

    private final double[] benchWallSamplesMs = new double[MAX_BENCH_SAMPLES];
    private int benchWallCount = 0;
    private final double[] benchPassSumMs = new double[PASS_COUNT];
    private final int[] benchPassCount = new int[PASS_COUNT];

    public static GpuPassProfiler getInstance() {
        return INSTANCE;
    }

    public static String getF3Summary() {
        GpuPassProfiler profiler = INSTANCE;
        return profiler != null ? profiler.cachedF3Summary : null;
    }

    public static void beginCurrentPass(Pass pass) {
        GpuPassProfiler profiler = INSTANCE;
        if (profiler != null && Renderer.isRecording()) {
            profiler.beginPass(Renderer.getCommandBuffer(), Renderer.getCurrentFrame(), pass);
        }
    }

    public static void endCurrentPass(Pass pass) {
        GpuPassProfiler profiler = INSTANCE;
        if (profiler != null && Renderer.isRecording()) {
            profiler.endPass(Renderer.getCommandBuffer(), Renderer.getCurrentFrame(), pass);
        }
    }

    public static long timestampValidMask(int validBits) {
        return (validBits >= 64) ? -1L : ((1L << validBits) - 1L);
    }

    public static long computeTimestampDelta(long startTs, long endTs, long validMask) {
        long maskedStart = startTs & validMask;
        long maskedEnd = endTs & validMask;
        return (maskedEnd - maskedStart) & validMask;
    }

    public void init(int framesNum) {
        destroyPoolResources();

        this.framesNum = framesNum;
        this.supported = false;

        if (framesNum <= 0 || DeviceManager.physicalDevice == null || DeviceManager.vkDevice == null) {
            return;
        }

        try (MemoryStack stack = stackPush()) {
            VkPhysicalDeviceProperties props = VkPhysicalDeviceProperties.malloc(stack);
            vkGetPhysicalDeviceProperties(DeviceManager.physicalDevice, props);
            this.timestampPeriod = props.limits().timestampPeriod();
            boolean timestampComputeAndGraphics = props.limits().timestampComputeAndGraphics();

            IntBuffer queueFamilyCount = stack.ints(0);
            vkGetPhysicalDeviceQueueFamilyProperties(DeviceManager.physicalDevice, queueFamilyCount, null);
            int count = queueFamilyCount.get(0);
            int graphicsFamily = Queue.getQueueFamilies().graphicsFamily;
            int validBits = 0;
            if (graphicsFamily >= 0 && graphicsFamily < count) {
                VkQueueFamilyProperties.Buffer queueProps = VkQueueFamilyProperties.malloc(count, stack);
                vkGetPhysicalDeviceQueueFamilyProperties(DeviceManager.physicalDevice, queueFamilyCount, queueProps);
                validBits = queueProps.get(graphicsFamily).timestampValidBits();
            }

            if (!timestampComputeAndGraphics || validBits <= 0 || this.timestampPeriod <= 0.0f) {
                Initializer.LOGGER.warn(
                        "GpuPassProfiler disabled: timestampComputeAndGraphics={}, validBits={}, timestampPeriod={}",
                        timestampComputeAndGraphics, validBits, this.timestampPeriod
                );
                return;
            }

            this.timestampValidMask = timestampValidMask(validBits);

            createPool(stack, framesNum);
            this.resultBuffer = MemoryUtil.memAllocLong(QUERIES_PER_FRAME * 2);
            allocatePerFrameState(framesNum);
            this.supported = true;
            INSTANCE = this;

            Initializer.LOGGER.info(
                    "GpuPassProfiler initialized: frames={}, queriesPerFrame={}, timestampPeriod={}ns, validBits={}",
                    framesNum, QUERIES_PER_FRAME, this.timestampPeriod, validBits
            );
        }
    }

    public void recreate(int newFramesNum) {
        if (newFramesNum <= 0) {
            return;
        }

        if (!this.supported && this.queryPool == VK_NULL_HANDLE) {
            init(newFramesNum);
            return;
        }

        destroyPoolOnly();

        try (MemoryStack stack = stackPush()) {
            createPool(stack, newFramesNum);
        }

        this.framesNum = newFramesNum;
        allocatePerFrameState(newFramesNum);
    }

    public void invalidateAllFrames() {
        Arrays.fill(this.writtenStartMask, 0);
        Arrays.fill(this.writtenEndMask, 0);
        Arrays.fill(this.frameReset, false);
        this.lastWallNs = 0L;
    }

    public void onFrameFenceCompleted(int frameIndex) {
        if (!this.supported || this.queryPool == VK_NULL_HANDLE || frameIndex < 0 || frameIndex >= this.framesNum) {
            return;
        }

        int completedMask = this.writtenStartMask[frameIndex] & this.writtenEndMask[frameIndex];
        this.writtenStartMask[frameIndex] = 0;
        this.writtenEndMask[frameIndex] = 0;
        this.frameReset[frameIndex] = false;

        if (completedMask == 0) {
            return;
        }

        int firstQuery = frameIndex * QUERIES_PER_FRAME;
        this.resultBuffer.clear();

        // Read back with availability and NO WAIT_BIT so CPU never stalls on GPU.
        int res = vkGetQueryPoolResults(
                DeviceManager.vkDevice,
                this.queryPool,
                firstQuery,
                QUERIES_PER_FRAME,
                this.resultBuffer,
                2L * Long.BYTES,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT
        );

        if (res != VK_SUCCESS && res != VK_NOT_READY) {
            return;
        }

        boolean recordedAny = false;
        long nextFrameNumber = this.completedFrames + 1;

        for (Pass pass : PASSES) {
            int idx = pass.ordinal();
            int bit = 1 << idx;
            if ((completedMask & bit) == 0) {
                continue;
            }

            int startSlot = idx * 4;
            int endSlot = startSlot + 2;

            long startTs = this.resultBuffer.get(startSlot);
            long startAvail = this.resultBuffer.get(startSlot + 1);
            long endTs = this.resultBuffer.get(endSlot);
            long endAvail = this.resultBuffer.get(endSlot + 1);

            if (startAvail == 0L || endAvail == 0L) {
                continue;
            }

            long deltaTicks = computeTimestampDelta(startTs, endTs, this.timestampValidMask);
            if (deltaTicks == 0L) {
                continue;
            }
            double deltaMs = deltaTicks * (double) this.timestampPeriod * 1e-6;
            if (!Double.isFinite(deltaMs) || deltaMs <= 0.0 || deltaMs > 10000.0) {
                continue;
            }
            recordSample(idx, deltaMs, nextFrameNumber);
            recordedAny = true;
        }

        if (recordedAny) {
            long nowNs = System.nanoTime();
            if (this.lastWallNs != 0L) {
                double wallMs = (nowNs - this.lastWallNs) * 1e-6;
                if (wallMs > 0.05 && wallMs < 5000.0) {
                    recordWallSample(wallMs);
                }
            }
            this.lastWallNs = nowNs;

            this.completedFrames = nextFrameNumber;
            if (this.completedFrames == 1 || (this.completedFrames % 15) == 0 || (this.completedFrames % LOG_INTERVAL) == 0) {
                updateSummaries();
            }

            if ((this.completedFrames % LOG_INTERVAL) == 0 && !this.cachedSummary.isEmpty()) {
                if (HybridConfig.BENCH_LOG_FRAMES) {
                    Initializer.LOGGER.info("[GpuPassProfiler] (60f avg) {}", this.cachedSummary);
                } else {
                    Initializer.LOGGER.debug("[GpuPassProfiler] (60f avg) {}", this.cachedSummary);
                }
            }
        }
    }

    public void resetFrame(VkCommandBuffer commandBuffer, int frameIndex) {
        if (!this.supported || this.queryPool == VK_NULL_HANDLE || frameIndex < 0 || frameIndex >= this.framesNum) {
            return;
        }

        int firstQuery = frameIndex * QUERIES_PER_FRAME;
        vkCmdResetQueryPool(commandBuffer, this.queryPool, firstQuery, QUERIES_PER_FRAME);

        this.writtenStartMask[frameIndex] = 0;
        this.writtenEndMask[frameIndex] = 0;
        this.frameReset[frameIndex] = true;
    }

    public void beginPass(VkCommandBuffer commandBuffer, int frameIndex, Pass pass) {
        if (!this.supported || this.queryPool == VK_NULL_HANDLE || frameIndex < 0 || frameIndex >= this.framesNum) {
            return;
        }
        if (!this.frameReset[frameIndex]) {
            return;
        }

        int idx = pass.ordinal();
        int bit = 1 << idx;
        if ((this.writtenStartMask[frameIndex] & bit) != 0) {
            return;
        }

        int queryIndex = frameIndex * QUERIES_PER_FRAME + idx * 2;
        vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, this.queryPool, queryIndex);
        this.writtenStartMask[frameIndex] |= bit;
    }

    public void endPass(VkCommandBuffer commandBuffer, int frameIndex, Pass pass) {
        if (!this.supported || this.queryPool == VK_NULL_HANDLE || frameIndex < 0 || frameIndex >= this.framesNum) {
            return;
        }
        if (!this.frameReset[frameIndex]) {
            return;
        }

        int idx = pass.ordinal();
        int bit = 1 << idx;
        if ((this.writtenStartMask[frameIndex] & bit) == 0 || (this.writtenEndMask[frameIndex] & bit) != 0) {
            return;
        }

        int queryIndex = frameIndex * QUERIES_PER_FRAME + idx * 2 + 1;
        vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, this.queryPool, queryIndex);
        this.writtenEndMask[frameIndex] |= bit;
    }

    public boolean isSupported() {
        return this.supported;
    }

    public double getAverageMs(Pass pass) {
        int idx = pass.ordinal();
        return this.sampleCount[idx] > 0 ? this.rollingAvgMs[idx] : 0.0;
    }

    public String getSummary() {
        return this.cachedSummary;
    }

    public void cleanUp() {
        if (INSTANCE == this) {
            INSTANCE = null;
        }
        destroyPoolResources();
        this.supported = false;
        this.cachedSummary = "";
        this.cachedF3Summary = null;
    }

    private void createPool(MemoryStack stack, int poolFramesNum) {
        VkQueryPoolCreateInfo poolInfo = VkQueryPoolCreateInfo.calloc(stack);
        poolInfo.sType(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
        poolInfo.queryType(VK_QUERY_TYPE_TIMESTAMP);
        poolInfo.queryCount(poolFramesNum * QUERIES_PER_FRAME);

        LongBuffer pQueryPool = stack.mallocLong(1);
        int res = vkCreateQueryPool(DeviceManager.vkDevice, poolInfo, null, pQueryPool);
        Vulkan.checkResult(res, "Failed to create timestamp VkQueryPool");
        this.queryPool = pQueryPool.get(0);
    }

    private void allocatePerFrameState(int size) {
        this.writtenStartMask = new int[size];
        this.writtenEndMask = new int[size];
        this.frameReset = new boolean[size];
    }

    private void destroyPoolOnly() {
        if (this.queryPool != VK_NULL_HANDLE && DeviceManager.vkDevice != null) {
            vkDestroyQueryPool(DeviceManager.vkDevice, this.queryPool, null);
            this.queryPool = VK_NULL_HANDLE;
        }
    }

    private void destroyPoolResources() {
        destroyPoolOnly();
        if (this.resultBuffer != null) {
            MemoryUtil.memFree(this.resultBuffer);
            this.resultBuffer = null;
        }
    }

    private void recordSample(int passIdx, double deltaMs, long frameNumber) {
        int cursor = this.sampleCursor[passIdx];
        if (this.sampleCount[passIdx] == ROLLING_WINDOW) {
            this.rollingSum[passIdx] -= this.samples[passIdx][cursor];
        } else {
            this.sampleCount[passIdx]++;
        }

        this.samples[passIdx][cursor] = deltaMs;
        this.rollingSum[passIdx] += deltaMs;
        this.sampleCursor[passIdx] = (cursor + 1) % ROLLING_WINDOW;
        this.rollingAvgMs[passIdx] = this.rollingSum[passIdx] / this.sampleCount[passIdx];
        this.lastRecordedFrame[passIdx] = frameNumber;

        this.benchPassSumMs[passIdx] += deltaMs;
        this.benchPassCount[passIdx]++;
    }

    private void recordWallSample(double wallMs) {
        if (this.wallCount == WALL_WINDOW) {
            this.wallSumMs -= this.wallSamplesMs[this.wallCursor];
        } else {
            this.wallCount++;
        }
        this.wallSamplesMs[this.wallCursor] = wallMs;
        this.wallSumMs += wallMs;
        this.wallCursor = (this.wallCursor + 1) % WALL_WINDOW;

        if (this.benchWallCount < MAX_BENCH_SAMPLES) {
            this.benchWallSamplesMs[this.benchWallCount++] = wallMs;
        }
    }

    public void resetBenchStats() {
        this.benchWallCount = 0;
        Arrays.fill(this.benchPassSumMs, 0.0);
        Arrays.fill(this.benchPassCount, 0);
        this.lastWallNs = System.nanoTime();
    }

    public String formatBenchReport(String label) {
        StringBuilder sb = new StringBuilder(256);
        sb.append("[Bench:").append(label).append("] ");
        if (this.benchWallCount > 0) {
            double[] sorted = Arrays.copyOf(this.benchWallSamplesMs, this.benchWallCount);
            Arrays.sort(sorted);
            double sum = 0.0;
            for (double v : sorted) {
                sum += v;
            }
            double avgMs = sum / sorted.length;
            int p99Idx = Math.min(sorted.length - 1, Math.max(0, (int) Math.ceil(sorted.length * 0.99) - 1));
            double p99Ms = sorted[p99Idx];
            double fpsAvg = avgMs > 0.0 ? 1000.0 / avgMs : 0.0;
            double fps1Low = p99Ms > 0.0 ? 1000.0 / p99Ms : 0.0;
            sb.append(String.format(
                    Locale.ROOT,
                    "frames=%d, FPS_avg=%.1f (%.2fms), FPS_1%%low=%.1f (%.2fms)",
                    this.benchWallCount, fpsAvg, avgMs, fps1Low, p99Ms
            ));
        } else {
            sb.append("frames=0");
        }
        for (Pass pass : PASSES) {
            int idx = pass.ordinal();
            if (this.benchPassCount[idx] > 0) {
                sb.append(String.format(
                        Locale.ROOT,
                        ", %s=%.2fms",
                        pass.name(), this.benchPassSumMs[idx] / this.benchPassCount[idx]
                ));
            }
        }
        return sb.toString();
    }

    private void updateSummaries() {
        StringBuilder sb = new StringBuilder(128);
        for (Pass pass : PASSES) {
            int idx = pass.ordinal();
            if (this.sampleCount[idx] > 0 && (this.completedFrames - this.lastRecordedFrame[idx]) <= ROLLING_WINDOW) {
                if (!sb.isEmpty()) {
                    sb.append(", ");
                }
                sb.append(String.format(Locale.ROOT, "%s=%.2fms", pass.name(), this.rollingAvgMs[idx]));
            }
        }

        if ((HybridConfig.BENCH_LOG_FRAMES || !HybridConfig.BENCH_SCENE.isBlank()) && this.wallCount > 0) {
            double[] sorted = Arrays.copyOf(this.wallSamplesMs, this.wallCount);
            Arrays.sort(sorted);
            double avgMs = this.wallSumMs / this.wallCount;
            int p99Idx = Math.min(sorted.length - 1, Math.max(0, (int) Math.ceil(sorted.length * 0.99) - 1));
            double p99Ms = sorted[p99Idx];
            if (!sb.isEmpty()) {
                sb.append(" | ");
            }
            sb.append(String.format(
                    Locale.ROOT,
                    "FPS=%.1f, 1%%low=%.1f (%.2fms)",
                    avgMs > 0.0 ? 1000.0 / avgMs : 0.0,
                    p99Ms > 0.0 ? 1000.0 / p99Ms : 0.0,
                    avgMs
            ));
        }

        String summary = sb.toString();
        this.cachedSummary = summary;
        this.cachedF3Summary = summary.isEmpty() ? null : "GPU Pass: " + summary;
    }
}
