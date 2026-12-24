package net.vulkanmod.vulkan;

import com.mojang.blaze3d.opengl.GlStateManager;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import it.unimi.dsi.fastutil.objects.ObjectOpenHashSet;
import net.minecraft.client.Minecraft;
import net.vulkanmod.Initializer;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.mixin.window.WindowAccessor;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.buffer.UploadManager;
import net.vulkanmod.render.profiling.Profiler;
import net.vulkanmod.render.texture.ImageUploadHelper;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.Framebuffer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.framebuffer.RenderPass;
import net.vulkanmod.vulkan.framebuffer.SwapChain;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.pass.DefaultMainPass;
import net.vulkanmod.vulkan.pass.MainPass;
import net.vulkanmod.vulkan.queue.CommandPool;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.Pipeline;
import net.vulkanmod.vulkan.shader.PipelineState;
import net.vulkanmod.vulkan.shader.Uniforms;
import net.vulkanmod.vulkan.shader.layout.PushConstants;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.VUtil;
import net.vulkanmod.vulkan.util.VkResult;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import static net.vulkanmod.vulkan.Vulkan.*;
import static org.lwjgl.opengl.GL11.GL_COLOR_BUFFER_BIT;
import static org.lwjgl.opengl.GL11.GL_DEPTH_BUFFER_BIT;
import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.EXTDebugUtils.*;
import static org.lwjgl.vulkan.KHRSwapchain.*;
import static org.lwjgl.vulkan.VK10.*;

public class Renderer {
    private static Renderer INSTANCE;

    private static VkDevice device;

    private static boolean swapChainUpdate = false;

    public static void initRenderer() {
        INSTANCE = new Renderer();
        INSTANCE.init();
    }

    public static Renderer getInstance() {
        return INSTANCE;
    }

    public static Drawer getDrawer() {
        return INSTANCE.drawer;
    }

    public static int getCurrentFrame() {
        return currentFrame;
    }

    public static int getCurrentImage() {
        return imageIndex;
    }

    private Set<Pipeline>[] usedPipelines;
    private Pipeline boundPipeline;
    private long boundPipelineHandle;

    private Drawer drawer;

    private SwapChain swapChain;

    private int framesNum;
    private List<VkCommandBuffer> mainCommandBuffers;
    private ArrayList<Long> imageAvailableSemaphores;
    private ArrayList<Long> renderFinishedSemaphores;
    private ArrayList<Long> inFlightFences;
    private List<CommandPool.CommandBuffer> transferCbs;

    private Framebuffer boundFramebuffer;
    private RenderPass boundRenderPass;

    private static int currentFrame = 0;
    private static int imageIndex = 0;
    private static int lastReset = -1;
    private VkCommandBuffer currentCmdBuffer;
    private boolean recordingCmds = false;
    private boolean imageAcquireWaited = false;
    int recursion = 0;

    MainPass mainPass;
    private final GpuPassProfiler gpuPassProfiler = new GpuPassProfiler();
    private HybridWorldRenderer hybridWorldRenderer;
    private volatile boolean pendingHybridToggle = false;
    private volatile boolean pendingHybridEnabled = false;

    private int activeTargetSignature = 0;
    private MrtGbuffer activeMrtGbuffer;
    private boolean mrtBound = false;
    private boolean hybridWorldPassActive = false;
    private boolean dynamicRenderingActive = false;

    private final List<Runnable> onResizeCallbacks = new ObjectArrayList<>();

    public Renderer() {
        device = Vulkan.getVkDevice();
        framesNum = Initializer.CONFIG.frameQueueSize;
        initUsedPipelines(framesNum);
    }

    @SuppressWarnings("unchecked")
    private void initUsedPipelines(int frames) {
        this.usedPipelines = new Set[frames];
        for (int i = 0; i < frames; i++) {
            this.usedPipelines[i] = new ObjectOpenHashSet<>();
        }
    }

    public static void setLineWidth(float width) {
        if (INSTANCE.boundFramebuffer == null) {
            return;
        }
        vkCmdSetLineWidth(INSTANCE.currentCmdBuffer, width);
    }

    private void init() {
        MemoryManager.createInstance(Renderer.getFramesNum());
        Vulkan.createStagingBuffers();

        swapChain = new SwapChain();
        mainPass = DefaultMainPass.create();

        drawer = new Drawer();
        drawer.createResources(framesNum);

        Uniforms.setupDefaultUniforms();
        if (DeviceManager.hybridSupported) {
            HybridWorldRenderer.registerUniforms();
        }
        PipelineManager.init();
        if (HybridConfig.ENABLED && DeviceManager.hybridSupported) {
            this.hybridWorldRenderer = new HybridWorldRenderer();
            this.hybridWorldRenderer.init();
        }
        UploadManager.createInstance();

        allocateCommandBuffers();
        createSyncObjects();
        gpuPassProfiler.init(framesNum);
    }

    private void allocateCommandBuffers() {
        if (mainCommandBuffers != null) {
            mainCommandBuffers.forEach(commandBuffer -> vkFreeCommandBuffers(device, Vulkan.getCommandPool(), commandBuffer));
        }

        mainCommandBuffers = new ArrayList<>(framesNum);

        try (MemoryStack stack = stackPush()) {
            VkCommandBufferAllocateInfo allocInfo = VkCommandBufferAllocateInfo.calloc(stack);
            allocInfo.sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
            allocInfo.commandPool(getCommandPool());
            allocInfo.level(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            allocInfo.commandBufferCount(framesNum);

            PointerBuffer pCommandBuffers = stack.mallocPointer(framesNum);

            int vkResult = vkAllocateCommandBuffers(device, allocInfo, pCommandBuffers);
            if (vkResult != VK_SUCCESS) {
                throw new RuntimeException("Failed to allocate command buffers: %s".formatted(VkResult.decode(vkResult)));
            }

            for (int i = 0; i < framesNum; i++) {
                mainCommandBuffers.add(new VkCommandBuffer(pCommandBuffers.get(i), device));
            }
        }

        if (transferCbs != null) {
            transferCbs.forEach(commandBuffer -> {
                vkResetCommandBuffer(commandBuffer.handle, 0);
                commandBuffer.reset();
            });
        }

        transferCbs = new ArrayList<>(framesNum);

        for (int i = 0; i < framesNum; i++) {
            transferCbs.add(DeviceManager.getTransferQueue().getCommandPool().getCommandBuffer());
        }
    }

    private void createSyncObjects() {
        // Render finished semaphore are signaled only after vkQueuePresentKHR has finished execution,
        // only vkAcquireNextImageKHR can guarantee that, hence we need as many semaphores as swapchain images
        int swapChainImages = swapChain.getImagesNum();
        renderFinishedSemaphores = new ArrayList<>(swapChainImages);

        imageAvailableSemaphores = new ArrayList<>(framesNum);
        inFlightFences = new ArrayList<>(framesNum);

        try (MemoryStack stack = stackPush()) {
            VkSemaphoreCreateInfo semaphoreInfo = VkSemaphoreCreateInfo.calloc(stack);
            semaphoreInfo.sType(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);

            VkFenceCreateInfo fenceInfo = VkFenceCreateInfo.calloc(stack);
            fenceInfo.sType(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
            fenceInfo.flags(VK_FENCE_CREATE_SIGNALED_BIT);

            LongBuffer pImageAvailableSemaphore = stack.mallocLong(1);
            LongBuffer pRenderFinishedSemaphore = stack.mallocLong(1);
            LongBuffer pFence = stack.mallocLong(1);

            for (int i = 0; i < framesNum; i++) {

                if (vkCreateSemaphore(device, semaphoreInfo, null, pImageAvailableSemaphore) != VK_SUCCESS
                    || vkCreateFence(device, fenceInfo, null, pFence) != VK_SUCCESS) {

                    throw new RuntimeException("Failed to create synchronization objects for the frame: " + i);
                }

                imageAvailableSemaphores.add(pImageAvailableSemaphore.get(0));
                inFlightFences.add(pFence.get(0));
            }

            for (int i = 0; i < swapChain.getImagesNum(); ++i) {
                if (vkCreateSemaphore(device, semaphoreInfo, null, pRenderFinishedSemaphore) != VK_SUCCESS) {

                    throw new RuntimeException("Failed to create synchronization objects for the image: " + i);
                }

                renderFinishedSemaphores.add(pRenderFinishedSemaphore.get(0));
            }
        }
    }

    public void preInitFrame() {
        Profiler p = Profiler.getMainProfiler();
        p.pop();
        p.round();
        p.push("Frame_ops");

        drawer.resetBuffers(currentFrame);

        WorldRenderer.getInstance().uploadSections();
        UploadManager.INSTANCE.submitUploads();
    }

    public void beginFrame() {
        this.recursion++;
        boolean isTopLevel = (this.recursion == 1);
        boolean begun = false;
        try {
            // In case this is a recursive call end prev frame before handling swapchain updates
            if (this.recursion > 1) {
                this.endFrame();
            }

            if (swapChainUpdate && !recordingCmds) {
                recreateSwapChain();
                swapChainUpdate = false;
            }

            if (pendingHybridToggle && isTopLevel && !recordingCmds) {
                applyPendingHybridToggle();
            }

            Profiler p = Profiler.getMainProfiler();
            p.pop();
            p.push("Frame_fence");

            final int maxAcquireAttempts = 3;
            for (int attempt = 0; attempt < maxAcquireAttempts; attempt++) {
                vkWaitForFences(device, inFlightFences.get(currentFrame), true, VUtil.UINT64_MAX);
                gpuPassProfiler.onFrameFenceCompleted(currentFrame);

                if (!swapChain.hasImages()) {
                    imageIndex = 0;
                    swapChain.setAcquired(false);
                    this.imageAcquireWaited = false;
                    break;
                }

                int vkResult;
                int acquiredIdx;
                try (MemoryStack stack = stackPush()) {
                    IntBuffer pImageIndex = stack.callocInt(1);
                    long semaphore = imageAvailableSemaphores.get(currentFrame);

                    vkResult = vkAcquireNextImageKHR(device, swapChain.getId(), VUtil.UINT64_MAX,
                                                     semaphore, VK_NULL_HANDLE, pImageIndex);
                    acquiredIdx = pImageIndex.get(0);
                }

                if (vkResult == VK_ERROR_OUT_OF_DATE_KHR) {
                    // Spec: image was NOT acquired, pImageIndex is untouched, semaphore is NOT signaled.
                    imageIndex = 0;
                    swapChain.setAcquired(false);
                    this.imageAcquireWaited = false;

                    if (attempt + 1 < maxAcquireAttempts) {
                        recreateSwapChain();
                        swapChainUpdate = false;
                        continue;
                    } else {
                        swapChainUpdate = true;
                        break;
                    }
                }

                if (vkResult == VK_SUBOPTIMAL_KHR || swapChainUpdate) {
                    swapChainUpdate = true;
                } else if (vkResult != VK_SUCCESS) {
                    throw new RuntimeException("Cannot acquire next swap chain image: %s".formatted(VkResult.decode(vkResult)));
                }

                int imagesNum = swapChain.getImagesNum();
                if (acquiredIdx < 0 || acquiredIdx >= imagesNum) {
                    throw new IllegalStateException(
                            "vkAcquireNextImageKHR returned out-of-range imageIndex %d (imagesNum=%d, vkResult=%s)"
                                    .formatted(acquiredIdx, imagesNum, VkResult.decode(vkResult)));
                }

                imageIndex = acquiredIdx;
                swapChain.setAcquired(true);
                this.imageAcquireWaited = false;
                break;
            }

            p.pop();
            p.push("Begin_rendering");

            submitUploads();

            MemoryManager.getInstance().initFrame(currentFrame);
            drawer.setCurrentFrame(currentFrame);
            Vulkan.getStagingBuffers().beginFrame(currentFrame);

            this.preInitFrame();

            resetDescriptors();

            currentCmdBuffer = mainCommandBuffers.get(currentFrame);
            vkResetCommandBuffer(currentCmdBuffer, 0);

            try (MemoryStack stack = stackPush()) {
                this.beginMainRenderPass(stack);
            }

            p.pop();
            begun = true;
        } finally {
            if (!begun && this.recursion > 0) {
                this.recursion--;
            }
        }
    }

    private void beginMainRenderPass(MemoryStack stack) {
        VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack);
        beginInfo.sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        beginInfo.flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);

        VkCommandBuffer commandBuffer = currentCmdBuffer;

        int vkResult = vkBeginCommandBuffer(commandBuffer, beginInfo);
        if (vkResult != VK_SUCCESS) {
            throw new RuntimeException("Failed to begin recording command buffer: %s".formatted(VkResult.decode(vkResult)));
        }

        recordingCmds = true;
        gpuPassProfiler.resetFrame(commandBuffer, currentFrame);
        gpuPassProfiler.beginPass(commandBuffer, currentFrame, GpuPassProfiler.Pass.FRAME_TOTAL);
        mainPass.begin(commandBuffer, stack);

        resetDynamicState(commandBuffer);
    }

    public void endFrame() {
        if (!recordingCmds)
            return;

        if (this.recursion == 0) {
            return;
        }
        this.recursion--;

        Profiler p = Profiler.getMainProfiler();
        p.push("End_rendering");

        // End any active MRT dynamic rendering pass and active render pass before recording
        // TONEMAP_HUD/FRAME_TOTAL end timestamps, screenshot transfer commands, or ending the main pass
        // (DefaultMainPass.end() calls vkEndCommandBuffer).
        this.endMrtPass(currentCmdBuffer);
        this.endRenderPass(currentCmdBuffer);

        if (hybridWorldRenderer != null) {
            hybridWorldRenderer.finishTonemapHudProfile();
        }

        boolean capturingScreenshot = hybridWorldRenderer != null && hybridWorldRenderer.shouldCaptureScreenshot();
        if (capturingScreenshot) {
            hybridWorldRenderer.recordScreenshotCopy(currentCmdBuffer, swapChain);
        }
        long submittedFence = inFlightFences.get(currentFrame);

        gpuPassProfiler.endPass(currentCmdBuffer, currentFrame, GpuPassProfiler.Pass.FRAME_TOTAL);
        mainPass.end(currentCmdBuffer);

        submitUploads();
        waitFences();

        submitFrame();
        if (capturingScreenshot) {
            hybridWorldRenderer.finalizeScreenshotAndQuitIfRequested(submittedFence, swapChain);
        }
        recordingCmds = false;
        this.boundRenderPass = null;
        this.boundFramebuffer = null;
        this.dynamicRenderingActive = false;

        p.pop();
        p.push("Post_rendering");
    }

    private void submitFrame() {
        try (MemoryStack stack = stackPush()) {
            int vkResult;

            VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack);
            submitInfo.sType(VK_STRUCTURE_TYPE_SUBMIT_INFO);

            // Submitted commands waited before main command buffer
            int waitSemaphoreCount = Synchronization.INSTANCE.getWaitSemaphoreCount();
            boolean waitAcquire = swapChain.isAcquired() && !this.imageAcquireWaited;
            int totalWaitSemaphores = waitSemaphoreCount + (waitAcquire ? 1 : 0);

            LongBuffer waitSemaphores = stack.mallocLong(totalWaitSemaphores);
            IntBuffer waitDstStageMask = stack.mallocInt(totalWaitSemaphores);

            Synchronization.INSTANCE.getWaitSemaphores(waitSemaphores);

            for (int i = 0; i < waitSemaphoreCount; i++) {
                waitDstStageMask.put(i, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            }

            if (waitAcquire) {
                waitSemaphores.put(totalWaitSemaphores - 1, imageAvailableSemaphores.get(currentFrame));
                waitDstStageMask.put(totalWaitSemaphores - 1, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            }

            waitSemaphores.position(0);
            waitSemaphores.limit(totalWaitSemaphores);

            submitInfo.pWaitSemaphores(waitSemaphores);
            submitInfo.waitSemaphoreCount(waitSemaphores.limit());
            submitInfo.pWaitDstStageMask(waitDstStageMask);
            submitInfo.pCommandBuffers(stack.pointers(currentCmdBuffer));

            if (swapChain.isAcquired()) {
                submitInfo.pSignalSemaphores(stack.longs(renderFinishedSemaphores.get(imageIndex)));
            }

            vkResetFences(device, inFlightFences.get(currentFrame));

            if ((vkResult = vkQueueSubmit(DeviceManager.getGraphicsQueue().vkQueue(), submitInfo, inFlightFences.get(currentFrame))) != VK_SUCCESS) {
                vkResetFences(device, inFlightFences.get(currentFrame));
                throw new RuntimeException("Failed to submit draw command buffer: %s".formatted(VkResult.decode(vkResult)));
            }

            // Semaphore waited command buffers will be reset right after waiting this command buffer's fence
            Synchronization.INSTANCE.scheduleCbReset();

            try {
                if (swapChain.isAcquired()) {
                    VkPresentInfoKHR presentInfo = VkPresentInfoKHR.calloc(stack);
                    presentInfo.sType(VK_STRUCTURE_TYPE_PRESENT_INFO_KHR);

                    presentInfo.pWaitSemaphores(stack.longs(renderFinishedSemaphores.get(imageIndex)));

                    presentInfo.swapchainCount(1);
                    presentInfo.pSwapchains(stack.longs(swapChain.getId()));

                    presentInfo.pImageIndices(stack.ints(imageIndex));

                    vkResult = vkQueuePresentKHR(DeviceManager.getPresentQueue().vkQueue(), presentInfo);

                    if (vkResult == VK_ERROR_OUT_OF_DATE_KHR || vkResult == VK_SUBOPTIMAL_KHR || swapChainUpdate) {
                        swapChainUpdate = true;
                        return;
                    } else if (vkResult != VK_SUCCESS) {
                        throw new RuntimeException("Failed to present rendered frame: %s".formatted(VkResult.decode(vkResult)));
                    }
                }
            } finally {
                Vulkan.getStagingBuffers().endFrame(currentFrame);

                currentFrame = (currentFrame + 1) % framesNum;
                swapChain.setAcquired(false);
                this.imageAcquireWaited = false;
            }
        }
    }

    /**
     * Called in case draw results are needed before the end of the frame
     */
    public void flushCmds() {
        if (!this.recordingCmds)
            return;

        boolean wasMrtBound = this.mrtBound;
        MrtGbuffer prevMrtGbuffer = this.activeMrtGbuffer;
        boolean wasHybridWorldPassActive = this.hybridWorldPassActive;
        int prevTargetSignature = this.activeTargetSignature;
        RenderPass prevRenderPass = this.boundRenderPass;
        Framebuffer prevFramebuffer = this.boundFramebuffer;

        try (MemoryStack stack = stackPush()) {
            int vkResult;

            this.endRenderPass(currentCmdBuffer);
            vkResult = vkEndCommandBuffer(currentCmdBuffer);
            if (vkResult != VK_SUCCESS) {
                throw new RuntimeException("Failed to end command buffer during flush: %s".formatted(VkResult.decode(vkResult)));
            }

            // Submit pending uploads before collecting wait semaphores so any semaphore
            // produced by submitUploads() is awaited by this submit rather than left dangling.
            submitUploads();
            waitFences();

            VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack);
            submitInfo.sType(VK_STRUCTURE_TYPE_SUBMIT_INFO);
            submitInfo.pCommandBuffers(stack.pointers(currentCmdBuffer));

            int waitSemaphoreCount = Synchronization.INSTANCE.getWaitSemaphoreCount();
            boolean waitAcquire = swapChain.isAcquired() && !this.imageAcquireWaited;
            int totalWaitSemaphores = waitSemaphoreCount + (waitAcquire ? 1 : 0);
            if (totalWaitSemaphores > 0) {
                LongBuffer waitSemaphores = stack.mallocLong(totalWaitSemaphores);
                IntBuffer waitDstStageMask = stack.mallocInt(totalWaitSemaphores);

                Synchronization.INSTANCE.getWaitSemaphores(waitSemaphores);
                for (int i = 0; i < waitSemaphoreCount; i++) {
                    waitDstStageMask.put(i, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                }
                if (waitAcquire) {
                    waitSemaphores.put(totalWaitSemaphores - 1, imageAvailableSemaphores.get(currentFrame));
                    waitDstStageMask.put(totalWaitSemaphores - 1, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                }
                waitSemaphores.position(0);
                waitSemaphores.limit(totalWaitSemaphores);

                submitInfo.waitSemaphoreCount(totalWaitSemaphores);
                submitInfo.pWaitSemaphores(waitSemaphores);
                submitInfo.pWaitDstStageMask(waitDstStageMask);
            }

            vkResetFences(device, inFlightFences.get(currentFrame));
            if ((vkResult = vkQueueSubmit(DeviceManager.getGraphicsQueue().vkQueue(), submitInfo, inFlightFences.get(currentFrame))) != VK_SUCCESS) {
                throw new RuntimeException("Failed to submit draw command buffer: %s".formatted(VkResult.decode(vkResult)));
            }
            if (waitAcquire) {
                this.imageAcquireWaited = true;
            }

            Synchronization.INSTANCE.scheduleCbReset();

            vkWaitForFences(device, inFlightFences.get(currentFrame), true, VUtil.UINT64_MAX);

            // Re-open the command buffer without resetting GpuPassProfiler's query slice
            // so pre-flush and post-flush timestamps remain coherent across the frame.
            vkResetCommandBuffer(currentCmdBuffer, 0);

            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack);
            beginInfo.sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
            beginInfo.flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);

            vkResult = vkBeginCommandBuffer(currentCmdBuffer, beginInfo);
            if (vkResult != VK_SUCCESS) {
                recordingCmds = false;
                throw new RuntimeException("Failed to begin recording command buffer after flush: %s".formatted(VkResult.decode(vkResult)));
            }

            recordingCmds = true;
            this.boundPipeline = null;
            this.boundPipelineHandle = 0;
            resetDynamicState(currentCmdBuffer);

            // Restore the previous target with LOAD_OP_LOAD rather than wiping it with mainRenderPass.
            this.hybridWorldPassActive = wasHybridWorldPassActive;
            if (wasMrtBound && prevMrtGbuffer != null) {
                this.beginMrtRenderPass(prevMrtGbuffer, false);
                this.activeTargetSignature = prevTargetSignature;
            } else if (prevFramebuffer != null && prevFramebuffer == mainPass.getMainFramebuffer()) {
                VulkanImage colorAttachment = prevFramebuffer.getColorAttachment();
                if (colorAttachment != null) {
                    colorAttachment.transitionImageLayout(stack, currentCmdBuffer, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                }
                // Temporarily clear hybridWorldPassActive so DefaultMainPass.rebindMainTarget()
                // binds auxRenderPass (LOAD_OP_LOAD) instead of unexpectedly resuming MRT.
                this.hybridWorldPassActive = false;
                mainPass.rebindMainTarget();
                this.hybridWorldPassActive = wasHybridWorldPassActive;
                this.activeTargetSignature = prevTargetSignature;
            } else if (prevFramebuffer != null && prevRenderPass != null) {
                this.beginRenderPass(prevRenderPass, prevFramebuffer);
                this.activeTargetSignature = prevTargetSignature;
            } else {
                this.activeTargetSignature = prevTargetSignature;
            }
        }
    }

    public void submitUploads() {
        var transferCb = transferCbs.get(currentFrame);

        if (transferCb.isRecording()) {
            final var transferQueue = DeviceManager.getTransferQueue();
            try (MemoryStack stack = MemoryStack.stackPush()) {
                transferCb.submitCommands(stack, transferQueue.vkQueue(), true);
            }

            Synchronization.INSTANCE.addCommandBuffer(transferCb, true);

            transferCbs.set(currentFrame, transferQueue.getCommandPool().getCommandBuffer());
        }

        ImageUploadHelper.INSTANCE.submitCommands();
    }

    public void endRenderPass() {
        endRenderPass(currentCmdBuffer);
    }

    public void endRenderPass(VkCommandBuffer commandBuffer) {
        if (!recordingCmds) {
            return;
        }

        if (this.mrtBound) {
            try {
                if (this.activeMrtGbuffer != null) {
                    this.activeMrtGbuffer.endDynamicRendering(commandBuffer);
                }
            } finally {
                this.mrtBound = false;
                this.activeTargetSignature = 0;
                this.boundRenderPass = null;
                this.boundFramebuffer = null;
                this.dynamicRenderingActive = false;
                VkGlFramebuffer.resetBoundFramebuffer();
            }
            return;
        }

        if (this.boundFramebuffer == null)
            return;

        if (this.boundRenderPass != null) {
            this.boundRenderPass.endRenderPass(commandBuffer);
        }

        this.boundRenderPass = null;
        this.boundFramebuffer = null;

        VkGlFramebuffer.resetBoundFramebuffer();
    }

    public boolean beginRenderPass(RenderPass renderPass, Framebuffer framebuffer) {
        if (!recordingCmds) {
            this.beginFrame();

            recordingCmds = true;
        }

        if (this.boundFramebuffer != framebuffer || this.mrtBound) {
            this.endRenderPass(currentCmdBuffer);
            this.activeTargetSignature = 0;

            try (MemoryStack stack = stackPush()) {
                framebuffer.beginRenderPass(currentCmdBuffer, renderPass, stack);
            }

            this.boundFramebuffer = framebuffer;
            this.boundRenderPass = renderPass;

            Renderer.setViewportState(0, 0, framebuffer.getWidth(), framebuffer.getHeight());
            Renderer.setScissor(0, 0, framebuffer.getWidth(), framebuffer.getHeight());
        }

        return true;
    }

    public void beginMrtRenderPass(MrtGbuffer gbuffer, boolean clear) {
        if (!recordingCmds) {
            this.beginFrame();
            recordingCmds = true;
        }

        if (this.mrtBound && this.activeMrtGbuffer == gbuffer && !clear) {
            return;
        }

        this.endRenderPass(currentCmdBuffer);

        try (MemoryStack stack = stackPush()) {
            gbuffer.beginDynamicRendering(currentCmdBuffer, stack, clear);
        }

        this.activeMrtGbuffer = gbuffer;
        this.mrtBound = true;
        this.activeTargetSignature = 1;
        this.boundRenderPass = null;
        this.boundFramebuffer = gbuffer.asFramebuffer();

        Renderer.setViewportState(0, 0, gbuffer.getWidth(), gbuffer.getHeight());
        Renderer.setScissor(0, 0, gbuffer.getWidth(), gbuffer.getHeight());
    }

    public void resumeMrtRenderPass() {
        if (this.activeMrtGbuffer != null) {
            beginMrtRenderPass(this.activeMrtGbuffer, false);
        }
    }

    public void endMrtPass(VkCommandBuffer commandBuffer) {
        if (this.mrtBound) {
            endRenderPass(commandBuffer);
        }
        this.hybridWorldPassActive = false;
        this.activeTargetSignature = 0;
    }

    public void setActiveTargetSignature(int signature) {
        this.activeTargetSignature = signature;
    }

    public int getActiveTargetSignature() {
        return this.activeTargetSignature;
    }

    public boolean isMrtBound() {
        return this.mrtBound;
    }

    public MrtGbuffer getActiveMrtGbuffer() {
        return this.activeMrtGbuffer;
    }

    public boolean isHybridWorldPassActive() {
        return this.hybridWorldPassActive;
    }

    public void setHybridWorldPassActive(boolean active) {
        this.hybridWorldPassActive = active;
    }

    public boolean isDynamicRenderingActive() {
        return this.dynamicRenderingActive;
    }

    public void setDynamicRenderingActive(boolean active) {
        this.dynamicRenderingActive = active;
    }

    public void scheduleHybridToggle(boolean enabled) {
        this.pendingHybridEnabled = enabled;
        this.pendingHybridToggle = true;
    }

    private void applyPendingHybridToggle() {
        boolean targetEnabled = this.pendingHybridEnabled && DeviceManager.hybridSupported;
        this.pendingHybridToggle = false;
        if (targetEnabled == HybridConfig.ENABLED && targetEnabled == (this.hybridWorldRenderer != null)) {
            return;
        }

        submitUploads();
        waitFences();
        Vulkan.waitIdle();
        gpuPassProfiler.invalidateAllFrames();

        if (usedPipelines != null) {
            for (int i = 0; i < usedPipelines.length; i++) {
                Set<Pipeline> framePipelines = usedPipelines[i];
                if (framePipelines != null) {
                    for (Pipeline pipeline : framePipelines) {
                        pipeline.resetDescriptorPool(i);
                    }
                    framePipelines.clear();
                }
            }
        }
        boundPipeline = null;
        boundPipelineHandle = 0;
        activeTargetSignature = 0;
        activeMrtGbuffer = null;
        mrtBound = false;
        hybridWorldPassActive = false;

        if (!targetEnabled) {
            HybridConfig.ENABLED = false;
            if (this.hybridWorldRenderer != null) {
                this.hybridWorldRenderer.cleanUp();
                this.hybridWorldRenderer = null;
            }
            Initializer.LOGGER.info("[Renderer] Hybrid Path Tracing disabled at runtime.");
        } else {
            HybridConfig.ENABLED = true;
            PipelineManager.ensureHybridPipelines();
            if (this.hybridWorldRenderer == null) {
                this.hybridWorldRenderer = new HybridWorldRenderer();
                this.hybridWorldRenderer.init();
            }
            Initializer.LOGGER.info("[Renderer] Hybrid Path Tracing enabled at runtime.");
        }

        net.vulkanmod.render.vertex.TerrainRenderType.updateMapping();
        Minecraft mc = Minecraft.getInstance();
        if (mc != null && mc.levelRenderer != null) {
            mc.levelRenderer.allChanged();
        }
    }

    public HybridWorldRenderer getHybridWorldRenderer() {
        return this.hybridWorldRenderer;
    }

    public void addUsedPipeline(Pipeline pipeline) {
        if (usedPipelines != null && currentFrame < usedPipelines.length) {
            usedPipelines[currentFrame].add(pipeline);
        }
    }

    public void removeUsedPipeline(Pipeline pipeline) {
        if (usedPipelines == null) {
            return;
        }
        for (Set<Pipeline> framePipelines : usedPipelines) {
            if (framePipelines != null) {
                framePipelines.remove(pipeline);
            }
        }
    }

    private void waitFences() {
        // Make sure there are no uploads/transitions scheduled
        Synchronization.INSTANCE.waitFences();
        Vulkan.getStagingBuffer().reset();
    }

    private void resetDescriptors() {
        if (usedPipelines != null && currentFrame < usedPipelines.length) {
            Set<Pipeline> framePipelines = usedPipelines[currentFrame];
            for (Pipeline pipeline : framePipelines) {
                pipeline.resetDescriptorPool(currentFrame);
            }
            framePipelines.clear();
        }
        boundPipeline = null;
        boundPipelineHandle = 0;
    }

    void waitForSwapChain() {
        vkResetFences(device, inFlightFences.get(currentFrame));

//        constexpr VkPipelineStageFlags t=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            //Empty Submit
            VkSubmitInfo info = VkSubmitInfo.calloc(stack)
                                            .sType$Default()
                                            .pWaitSemaphores(stack.longs(imageAvailableSemaphores.get(currentFrame)))
                                            .pWaitDstStageMask(stack.ints(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT));

            vkQueueSubmit(DeviceManager.getGraphicsQueue().vkQueue(), info, inFlightFences.get(currentFrame));
            vkWaitForFences(device, inFlightFences.get(currentFrame), true, -1);
        }
    }

    @SuppressWarnings("UnreachableCode")
    private void recreateSwapChain() {
        submitUploads();
        waitFences();
        Vulkan.waitIdle();
        gpuPassProfiler.invalidateAllFrames();

        mainCommandBuffers.forEach(commandBuffer -> vkResetCommandBuffer(commandBuffer, 0));
        recordingCmds = false;

        // Destroy sync objects BEFORE swapChain.recreate(), which changes swapChain.getImagesNum().
        destroySyncObjects();

        swapChain.recreate();
        imageIndex = 0;
        swapChain.setAcquired(false);
        this.imageAcquireWaited = false;

        int newFramesNum = Initializer.CONFIG.frameQueueSize;

        if (usedPipelines != null) {
            for (int i = 0; i < usedPipelines.length; i++) {
                Set<Pipeline> framePipelines = usedPipelines[i];
                if (framePipelines != null) {
                    if (framesNum == newFramesNum) {
                        for (Pipeline pipeline : framePipelines) {
                            pipeline.resetDescriptorPool(i);
                        }
                    }
                    framePipelines.clear();
                }
            }
        }
        boundPipeline = null;
        boundPipelineHandle = 0;

        if (framesNum != newFramesNum) {
            UploadManager.INSTANCE.submitUploads();

            framesNum = newFramesNum;
            initUsedPipelines(framesNum);
            MemoryManager.getInstance().freeAllBuffers();
            MemoryManager.createInstance(newFramesNum);
            createStagingBuffers();
            allocateCommandBuffers();

            Pipeline.recreateDescriptorSets(framesNum);

            drawer.createResources(framesNum);
            gpuPassProfiler.recreate(framesNum);
            if (hybridWorldRenderer != null) {
                hybridWorldRenderer.recreateForFrames(framesNum);
            }
        }

        createSyncObjects();
        this.mainPass.onResize();
        if (hybridWorldRenderer != null && swapChain.hasImages()) {
            hybridWorldRenderer.onResize(swapChain.getWidth(), swapChain.getHeight());
        }

        this.onResizeCallbacks.forEach(Runnable::run);
        ((WindowAccessor) (Object) Minecraft.getInstance().getWindow()).getEventHandler().resizeDisplay();

        currentFrame = 0;
    }

    public void cleanUpResources() {
        Vulkan.waitIdle();

        if (WorldRenderer.getInstance() != null) {
            WorldRenderer.getInstance().cleanUp();
        }
        if (hybridWorldRenderer != null) {
            hybridWorldRenderer.cleanUp();
            hybridWorldRenderer = null;
        }
        gpuPassProfiler.cleanUp();
        destroySyncObjects();

        if (drawer != null) {
            drawer.cleanUpResources();
        }
        if (this.mainPass != null) {
            this.mainPass.cleanUp();
        }
        if (this.swapChain != null) {
            this.swapChain.cleanUp();
        }

        PipelineManager.destroyPipelines();
        Pipeline.destroyAllRemaining();

        if (usedPipelines != null) {
            for (Set<Pipeline> framePipelines : usedPipelines) {
                if (framePipelines != null) {
                    framePipelines.clear();
                }
            }
        }
        boundPipeline = null;
        boundPipelineHandle = 0;

        VulkanImage whiteTexture = VTextureSelector.getWhiteTexture();
        if (whiteTexture != null) {
            whiteTexture.free();
        }
    }

    private void destroySyncObjects() {
        if (inFlightFences != null) {
            for (long fence : inFlightFences) {
                if (fence != VK_NULL_HANDLE) {
                    vkDestroyFence(device, fence, null);
                }
            }
            inFlightFences.clear();
        }

        if (imageAvailableSemaphores != null) {
            for (long semaphore : imageAvailableSemaphores) {
                if (semaphore != VK_NULL_HANDLE) {
                    vkDestroySemaphore(device, semaphore, null);
                }
            }
            imageAvailableSemaphores.clear();
        }

        if (renderFinishedSemaphores != null) {
            for (long semaphore : renderFinishedSemaphores) {
                if (semaphore != VK_NULL_HANDLE) {
                    vkDestroySemaphore(device, semaphore, null);
                }
            }
            renderFinishedSemaphores.clear();
        }
    }

    public void addOnResizeCallback(Runnable runnable) {
        this.onResizeCallbacks.add(runnable);
    }

    public void bindGraphicsPipeline(GraphicsPipeline pipeline) {
        VkCommandBuffer commandBuffer = currentCmdBuffer;

        PipelineState currentState = PipelineState.getCurrentPipelineState(boundRenderPass);
        final long handle = pipeline.getHandle(currentState);

        if (boundPipelineHandle == handle) {
            return;
        }

        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, handle);
        boundPipelineHandle = handle;
        boundPipeline = pipeline;
        addUsedPipeline(pipeline);
    }

    public void uploadAndBindUBOs(Pipeline pipeline) {
        VkCommandBuffer commandBuffer = currentCmdBuffer;
        pipeline.bindDescriptorSets(commandBuffer, currentFrame);
    }

    public void pushConstants(Pipeline pipeline) {
        VkCommandBuffer commandBuffer = currentCmdBuffer;

        PushConstants pushConstants = pipeline.getPushConstants();

        try (MemoryStack stack = stackPush()) {
            ByteBuffer buffer = stack.malloc(pushConstants.getSize());
            long ptr = MemoryUtil.memAddress0(buffer);
            pushConstants.update(ptr);

            nvkCmdPushConstants(commandBuffer, pipeline.getLayout(), VK_SHADER_STAGE_VERTEX_BIT, 0, pushConstants.getSize(), ptr);
        }

    }

    public Pipeline getBoundPipeline() {
        return boundPipeline;
    }

    public void setBoundFramebuffer(Framebuffer framebuffer) {
        this.boundFramebuffer = framebuffer;
    }

    public Framebuffer getBoundFramebuffer() {
        return boundFramebuffer;
    }

    public void setBoundRenderPass(RenderPass boundRenderPass) {
        this.boundRenderPass = boundRenderPass;
    }

    public RenderPass getBoundRenderPass() {
        return boundRenderPass;
    }

    public void setMainPass(MainPass mainPass) {
        this.mainPass = mainPass;
    }

    public MainPass getMainPass() {
        return this.mainPass;
    }

    public GpuPassProfiler getGpuPassProfiler() {
        return this.gpuPassProfiler;
    }

    public SwapChain getSwapChain() {
        return swapChain;
    }

    public CommandPool.CommandBuffer getTransferCb() {
        return transferCbs.get(currentFrame);
    }

    private static void resetDynamicState(VkCommandBuffer commandBuffer) {
        vkCmdSetDepthBias(commandBuffer, 0.0F, 0.0F, 0.0F);

        vkCmdSetLineWidth(commandBuffer, 1.0F);
    }

    public static void setDepthBias(float constant, float slope) {
        VkCommandBuffer commandBuffer = INSTANCE.currentCmdBuffer;

        vkCmdSetDepthBias(commandBuffer, constant, 0.0f, slope);
    }

    public static void clearAttachments(int attachments) {
        clearAttachments(INSTANCE.currentCmdBuffer, attachments);
    }

    public static void clearAttachments(VkCommandBuffer commandBuffer, int attachments) {
        Framebuffer framebuffer = Renderer.getInstance().boundFramebuffer;
        if (framebuffer == null)
            return;

        clearAttachments(commandBuffer, attachments, framebuffer.getWidth(), framebuffer.getHeight());
    }

    public static void clearAttachments(int attachments, int width, int height) {
        clearAttachments(INSTANCE.currentCmdBuffer, attachments, width , height);
    }

    public static void clearAttachments(int attachments, int x, int y, int width, int height) {
        clearAttachments(INSTANCE.currentCmdBuffer, attachments, x, y, width , height);
    }

    public static void clearAttachments(VkCommandBuffer commandBuffer, int attachments, int width, int height) {
        clearAttachments(commandBuffer, attachments, 0, 0, width, height);
    }

    public static void clearAttachments(VkCommandBuffer commandBuffer, int attachments, int x, int y, int width, int height) {
        try (MemoryStack stack = stackPush()) {
            //ClearValues have to be different for each attachment to clear,
            //it seems it uses the same buffer: color and depth values override themselves
            VkClearValue colorValue = VkClearValue.calloc(stack);
            colorValue.color().float32(VRenderSystem.clearColor);

            VkClearValue depthValue = VkClearValue.calloc(stack);
            depthValue.depthStencil().set(VRenderSystem.clearDepthValue, 0); //Use fast depth clears if possible

            int attachmentsCount = attachments == (GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT) ? 2 : 1;
            final VkClearAttachment.Buffer pAttachments = VkClearAttachment.malloc(attachmentsCount, stack);
            switch (attachments) {
                case GL_DEPTH_BUFFER_BIT -> {

                    VkClearAttachment clearDepth = pAttachments.get(0);
                    clearDepth.aspectMask(VK_IMAGE_ASPECT_DEPTH_BIT);
                    clearDepth.colorAttachment(0);
                    clearDepth.clearValue(depthValue);
                }
                case GL_COLOR_BUFFER_BIT -> {

                    VkClearAttachment clearColor = pAttachments.get(0);
                    clearColor.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
                    clearColor.colorAttachment(0);
                    clearColor.clearValue(colorValue);
                }
                case GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT -> {

                    VkClearAttachment clearColor = pAttachments.get(0);
                    clearColor.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
                    clearColor.colorAttachment(0);
                    clearColor.clearValue(colorValue);

                    VkClearAttachment clearDepth = pAttachments.get(1);
                    clearDepth.aspectMask(VK_IMAGE_ASPECT_DEPTH_BIT);
                    clearDepth.colorAttachment(0);
                    clearDepth.clearValue(depthValue);
                }
                default -> throw new RuntimeException("unexpected value");
            }

            //Rect to clear
            VkRect2D renderArea = VkRect2D.malloc(stack);
            renderArea.offset().set(x, y);
            renderArea.extent().set(width, height);

            VkClearRect.Buffer pRect = VkClearRect.malloc(1, stack);
            pRect.rect(renderArea);
            pRect.baseArrayLayer(0);
            pRect.layerCount(1);

            vkCmdClearAttachments(commandBuffer, pAttachments, pRect);
        }
    }

    public static void setInvertedViewport(int x, int y, int width, int height) {
        setViewportState(x, y + height, width, -height);
    }

    public static void resetViewport() {
        Framebuffer framebuffer = INSTANCE.getMainPass().getMainFramebuffer();

        if (framebuffer == null) {
            return;
        }

        int width = framebuffer.getWidth();
        int height = framebuffer.getHeight();

        if (width > 0 && height > 0) {
            setViewportState(0, 0, width, height);
        }
    }

    public static void setViewportState(int x, int y, int width, int height) {
        GlStateManager._viewport(x, y, width, height);
    }

    public static void setViewport(int x, int y, int width, int height) {
        try (MemoryStack stack = stackPush()) {
            setViewport(x, y, width, height, stack);
        }
    }

    public static void setViewport(int x, int y, int width, int height, MemoryStack stack) {
        if (!INSTANCE.recordingCmds)
            return;

        VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
        viewport.x(x);
        viewport.y(height + y);
        viewport.width(width);
        viewport.height(-height);
        viewport.minDepth(0.0f);
        viewport.maxDepth(1.0f);

        vkCmdSetViewport(INSTANCE.currentCmdBuffer, 0, viewport);
    }

    public static void setScissor(int x, int y, int width, int height) {
        if (!INSTANCE.recordingCmds || INSTANCE.boundFramebuffer == null)
            return;

        try (MemoryStack stack = stackPush()) {
            Framebuffer framebuffer = INSTANCE.boundFramebuffer;
            int framebufferHeight = framebuffer.getHeight();

            x = Math.max(0, x);
            width = Math.min(width, framebuffer.getWidth());

            VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
            scissor.offset().set(x, framebufferHeight - (y + height));
            scissor.extent().set(width, height);

            vkCmdSetScissor(INSTANCE.currentCmdBuffer, 0, scissor);
        }
    }

    public static void resetScissor() {
        if (INSTANCE.boundFramebuffer == null)
            return;

        try (MemoryStack stack = stackPush()) {
            VkRect2D.Buffer scissor = INSTANCE.boundFramebuffer.scissor(stack);
            vkCmdSetScissor(INSTANCE.currentCmdBuffer, 0, scissor);
        }
    }

    public static void pushDebugSection(String s) {
        Vulkan.Debug.pushDebugSection(INSTANCE.currentCmdBuffer, s);
    }

    public static void popDebugSection() {
        Vulkan.Debug.popDebugSection(INSTANCE.currentCmdBuffer);
    }

    public static int getFramesNum() {
        return INSTANCE.framesNum;
    }

    public static VkCommandBuffer getCommandBuffer() {
        return INSTANCE.currentCmdBuffer;
    }

    public static boolean isRecording() {
        return INSTANCE.recordingCmds;
    }

    public static void scheduleSwapChainUpdate() {
        swapChainUpdate = true;
    }
}
