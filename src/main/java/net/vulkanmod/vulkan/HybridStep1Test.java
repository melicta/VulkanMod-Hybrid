package net.vulkanmod.vulkan;

import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.framebuffer.SwapChain;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StagingBuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageBlit;

import java.nio.ByteBuffer;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 1 validation test harness enabled only when {@code -Dvulkanmod.hybrid.step1Test=true}.
 * Exercises 3D {@link VulkanImage}, {@link StorageBufferDescriptor}, {@link ComputePipeline},
 * {@link MrtGbuffer} dynamic rendering, and {@link VulkanImage#transitionLayout2}.
 */
public class HybridStep1Test {

    public static final boolean ENABLED = Boolean.getBoolean("vulkanmod.hybrid.step1Test");

    private static final int VOLUME_DIM = 16;

    private VulkanImage volume3D;
    private boolean volumeUploaded = false;
    private StorageBuffer[] paramBuffers;
    private MrtGbuffer gbuffer;
    private ComputePipeline pipeline;

    private ImageDescriptor volumeDesc;
    private StorageBufferDescriptor paramsDesc;
    private ImageDescriptor outAlbedoDesc;

    private int frameCounter = 0;

    public void run(VkCommandBuffer cmd, int frameIndex, SwapChain swapChain) {
        if (!ENABLED) {
            return;
        }

        int targetW = swapChain.hasImages() ? Math.max(1, swapChain.getWidth()) : 64;
        int targetH = swapChain.hasImages() ? Math.max(1, swapChain.getHeight()) : 64;

        ensureInitialized(targetW, targetH);
        this.gbuffer.resize(targetW, targetH);

        Renderer.getInstance().endRenderPass(cmd);

        try (MemoryStack stack = stackPush()) {
            if (!this.volumeUploaded) {
                uploadVolume3D(cmd, stack);
                this.volumeUploaded = true;
            }

            // Exercise MrtGbuffer dynamic rendering clear pass
            this.gbuffer.beginDynamicRendering(cmd, stack, true);
            this.gbuffer.endDynamicRendering(cmd);

            // Transition gAlbedo from COLOR_ATTACHMENT_OPTIMAL -> GENERAL for compute imageStore
            VulkanImage gAlbedo = this.gbuffer.getAlbedo();
            gAlbedo.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL
            );

            // Update per-frame SSBO params on HOST_MEM
            StorageBuffer paramBuf = this.paramBuffers[frameIndex];
            long ptr = paramBuf.getDataPtr();
            MemoryUtil.memPutFloat(ptr, 1.0f);
            MemoryUtil.memPutFloat(ptr + 4, 0.85f);
            MemoryUtil.memPutFloat(ptr + 8, 0.70f);
            MemoryUtil.memPutFloat(ptr + 12, 1.0f);
            MemoryUtil.memPutInt(ptr + 16, targetW);
            MemoryUtil.memPutInt(ptr + 20, targetH);
            MemoryUtil.memPutInt(ptr + 24, this.frameCounter++);
            MemoryUtil.memPutInt(ptr + 28, 0);

            this.volumeDesc.setImage(this.volume3D);
            this.paramsDesc.setBuffer(paramBuf);
            this.outAlbedoDesc.setImage(gAlbedo);

            int gx = (targetW + 7) / 8;
            int gy = (targetH + 7) / 8;
            this.pipeline.dispatch(cmd, frameIndex, gx, gy, 1);

            if (swapChain.hasImages()) {
                blitAlbedoToSwapchain(cmd, stack, gAlbedo, swapChain.getColorAttachment(), targetW, targetH);
            }
        }
    }

    public void recreateForFrames() {
        if (!ENABLED || this.paramBuffers == null) {
            return;
        }
        for (StorageBuffer buf : this.paramBuffers) {
            if (buf != null) {
                buf.scheduleFree();
            }
        }
        allocateParamBuffers();
    }

    public void cleanUp() {
        if (this.pipeline != null) {
            this.pipeline.cleanUp();
            this.pipeline = null;
        }
        if (this.gbuffer != null) {
            this.gbuffer.cleanUp();
            this.gbuffer = null;
        }
        if (this.volume3D != null) {
            this.volume3D.free();
            this.volume3D = null;
        }
        if (this.paramBuffers != null) {
            for (StorageBuffer buf : this.paramBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.paramBuffers = null;
        }
        this.volumeUploaded = false;
    }

    private void ensureInitialized(int width, int height) {
        if (this.pipeline != null) {
            return;
        }

        this.volume3D = VulkanImage.builder(VOLUME_DIM, VOLUME_DIM, VOLUME_DIM)
                .setName("Step1 Test Volume3D")
                .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                .setUsage(VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(true)
                .setClamp(false)
                .createVulkanImage();

        this.gbuffer = new MrtGbuffer(width, height);
        allocateParamBuffers();

        this.volumeDesc = new ImageDescriptor(0, "sampler3D", "uVolume", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.paramsDesc = new StorageBufferDescriptor(1, "Step1Params", VK_SHADER_STAGE_COMPUTE_BIT);
        this.outAlbedoDesc = new ImageDescriptor(2, "image2D", "uOutAlbedo", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.pipeline = ComputePipeline.builder("hybrid/step1_test")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/step1_test.comp")
                .addImageDescriptor(this.volumeDesc)
                .addStorageBuffer(this.paramsDesc)
                .addImageDescriptor(this.outAlbedoDesc)
                .build();

        Initializer.LOGGER.info("HybridStep1Test initialized ({}x{}, 3D volume {}^3)", width, height, VOLUME_DIM);
    }

    private void allocateParamBuffers() {
        int frames = Renderer.getFramesNum();
        this.paramBuffers = new StorageBuffer[frames];
        for (int i = 0; i < frames; i++) {
            this.paramBuffers[i] = new StorageBuffer("Step1 Test Params " + i, 32L, MemoryTypes.HOST_MEM);
        }
    }

    private void uploadVolume3D(VkCommandBuffer cmd, MemoryStack stack) {
        int totalBytes = VOLUME_DIM * VOLUME_DIM * VOLUME_DIM * 4;
        ByteBuffer cpuData = stack.malloc(totalBytes);
        for (int z = 0; z < VOLUME_DIM; z++) {
            for (int y = 0; y < VOLUME_DIM; y++) {
                for (int x = 0; x < VOLUME_DIM; x++) {
                    cpuData.put((byte) ((x * 255) / (VOLUME_DIM - 1)));
                    cpuData.put((byte) ((y * 255) / (VOLUME_DIM - 1)));
                    cpuData.put((byte) ((z * 255) / (VOLUME_DIM - 1)));
                    cpuData.put((byte) 255);
                }
            }
        }
        cpuData.flip();

        StagingBuffer stagingBuffer = Vulkan.getStagingBuffer();
        stagingBuffer.align(4);
        stagingBuffer.copyBuffer(totalBytes, MemoryUtil.memAddress(cpuData));

        this.volume3D.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );

        VkBufferImageCopy.Buffer region = VkBufferImageCopy.calloc(1, stack);
        region.bufferOffset(stagingBuffer.getOffset());
        region.bufferRowLength(0);
        region.bufferImageHeight(0);
        region.imageSubresource().aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
        region.imageSubresource().mipLevel(0);
        region.imageSubresource().baseArrayLayer(0);
        region.imageSubresource().layerCount(1);
        region.imageOffset().set(0, 0, 0);
        region.imageExtent().set(VOLUME_DIM, VOLUME_DIM, VOLUME_DIM);

        vkCmdCopyBufferToImage(cmd, stagingBuffer.getId(), this.volume3D.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);

        this.volume3D.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private static void blitAlbedoToSwapchain(VkCommandBuffer cmd, MemoryStack stack,
                                              VulkanImage gAlbedo, VulkanImage swapImage,
                                              int width, int height) {
        gAlbedo.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        );

        int prevSwapLayout = swapImage.getCurrentLayout();
        long swapSrcStage = prevSwapLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
        long swapSrcAccess = prevSwapLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? 0L
                : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR;

        swapImage.transitionLayout2(
                stack, cmd,
                swapSrcStage, swapSrcAccess,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                prevSwapLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );

        VkImageBlit.Buffer blit = VkImageBlit.calloc(1, stack);
        blit.srcOffsets(0).set(0, 0, 0);
        blit.srcOffsets(1).set(width, height, 1);
        blit.srcSubresource().aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0).baseArrayLayer(0).layerCount(1);
        blit.dstOffsets(0).set(0, 0, 0);
        blit.dstOffsets(1).set(swapImage.width, swapImage.height, 1);
        blit.dstSubresource().aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0).baseArrayLayer(0).layerCount(1);

        vkCmdBlitImage(
                cmd,
                gAlbedo.getId(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                swapImage.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                blit, VK_FILTER_LINEAR
        );

        swapImage.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT_KHR, 0L,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        );
    }
}
