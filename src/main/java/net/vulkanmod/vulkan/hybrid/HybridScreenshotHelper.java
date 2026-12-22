package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.platform.NativeImage;
import net.minecraft.client.Minecraft;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.SwapChain;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.texture.ImageUtil;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.ColorUtil;
import net.vulkanmod.vulkan.util.VUtil;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Handles automated single, dual, and burst swapchain screenshot readback and optional auto-quit
 * for hybrid path-tracer verification runs.
 */
public final class HybridScreenshotHelper {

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

    public boolean shouldCaptureScreenshot(int worldFrameCounter) {
        boolean burstDue = HybridConfig.AUTO_SCREENSHOT_BURST_COUNT > 0
                && !HybridConfig.AUTO_SCREENSHOT_BURST_PREFIX.isBlank()
                && this.burstCapturedCount < HybridConfig.AUTO_SCREENSHOT_BURST_COUNT
                && worldFrameCounter >= HybridConfig.AUTO_SCREENSHOT_FRAMES;
        boolean shot1Due = !burstDue
                && !this.screenshotCaptured
                && !HybridConfig.AUTO_SCREENSHOT.isBlank()
                && worldFrameCounter >= HybridConfig.AUTO_SCREENSHOT_FRAMES;
        boolean shot2Due = !burstDue && !shot1Due
                && this.screenshotCaptured && !this.screenshot2Captured
                && !HybridConfig.AUTO_SCREENSHOT_2.isBlank()
                && worldFrameCounter >= HybridConfig.AUTO_SCREENSHOT_FRAMES_2;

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

    public void finalizeScreenshotAndQuitIfRequested(long submittedFence, SwapChain swapChain, int worldFrameCounter) {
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
                        writeStagingBufferToPng(buf, w, h, fmt, HybridConfig.AUTO_SCREENSHOT_BURST_PREFIX + i + ".png", worldFrameCounter);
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
            writeStagingBufferToPng(
                    this.screenshotStagingBuffer,
                    this.screenshotWidth,
                    this.screenshotHeight,
                    this.screenshotFormat,
                    savePath,
                    worldFrameCounter
            );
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

    private void writeStagingBufferToPng(StorageBuffer staging, int w, int h, int fmt, String savePath, int worldFrameCounter) {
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
                        w, h, worldFrameCounter, outPath.toAbsolutePath()
                );
            }
        } catch (Exception e) {
            Initializer.LOGGER.error("[HybridConfig] Failed to save autoScreenshot: {}", savePath, e);
        }
    }

    public void cleanUp() {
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
    }
}
