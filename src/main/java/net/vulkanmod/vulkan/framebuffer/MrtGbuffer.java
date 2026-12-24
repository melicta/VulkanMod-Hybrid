package net.vulkanmod.vulkan.framebuffer;

import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkFormatProperties;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Multiple-render-target G-Buffer backed by {@code VK_KHR_dynamic_rendering}.
 * Attachments: {@code gAlbedo}, {@code gNormalMat}, {@code gMotion}, {@code gEmissive}, and {@code gDepth}.
 */
public class MrtGbuffer {

    public static final int ALBEDO_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
    public static final int NORMAL_MAT_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
    public static final int MOTION_FORMAT = VK_FORMAT_R16G16_SFLOAT;
    public static final int EMISSIVE_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
    public static final int DEPTH_FORMAT = VK_FORMAT_D32_SFLOAT;

    private static final int[] COLOR_FORMATS = new int[] {
            ALBEDO_FORMAT,
            NORMAL_MAT_FORMAT,
            MOTION_FORMAT,
            EMISSIVE_FORMAT
    };

    private int width;
    private int height;

    private VulkanImage gAlbedo;
    private final VulkanImage[] gNormalMat = new VulkanImage[2];
    private int normalPing = 0;
    private VulkanImage gMotion;
    private boolean motionStorageSupported;
    private VulkanImage gEmissive;
    private VulkanImage gDepth;
    private Framebuffer framebufferProxy;

    public MrtGbuffer(int width, int height) {
        if (width <= 0 || height <= 0) {
            throw new IllegalArgumentException("MrtGbuffer dimensions must be > 0, got %dx%d".formatted(width, height));
        }
        this.width = width;
        this.height = height;
        createAttachments();
    }

    private void createAttachments() {
        // Omit STORAGE_BIT on gAlbedo/gNormalMat/gEmissive (only sampled via COMBINED_IMAGE_SAMPLER)
        // so the GPU can enable lossless framebuffer color compression (DCC).
        // Enable STORAGE_BIT on gMotion whenever the format supports it for compute/upscaler interop.
        this.motionStorageSupported = supportsStorageImage(MOTION_FORMAT);
        this.gAlbedo = createColorAttachment("G-Buffer Albedo", ALBEDO_FORMAT, false);
        this.gNormalMat[0] = createColorAttachment("G-Buffer NormalMat_0", NORMAL_MAT_FORMAT, false);
        this.gNormalMat[1] = createColorAttachment("G-Buffer NormalMat_1", NORMAL_MAT_FORMAT, false);
        this.normalPing = 0;
        this.gMotion = createColorAttachment("G-Buffer Motion", MOTION_FORMAT, this.motionStorageSupported);
        this.gEmissive = createColorAttachment("G-Buffer Emissive", EMISSIVE_FORMAT, false);

        this.gDepth = VulkanImage.builder(this.width, this.height)
                .setName("G-Buffer Depth")
                .setFormat(DEPTH_FORMAT)
                .setUsage(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                        | VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();

        this.framebufferProxy = Framebuffer.builder(this.gAlbedo, this.gDepth).build();
    }

    private VulkanImage createColorAttachment(String name, int format, boolean allowStorage) {
        int usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        if (allowStorage && supportsStorageImage(format)) {
            usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        }

        return VulkanImage.builder(this.width, this.height)
                .setName(name)
                .setFormat(format)
                .setUsage(usage)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
    }

    private static boolean supportsStorageImage(int format) {
        try (MemoryStack stack = stackPush()) {
            VkFormatProperties props = VkFormatProperties.calloc(stack);
            vkGetPhysicalDeviceFormatProperties(DeviceManager.physicalDevice, format, props);
            return (props.optimalTilingFeatures() & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
        }
    }

    public void beginDynamicRendering(VkCommandBuffer cmd, MemoryStack stack, boolean clear) {
        if (clear) {
            this.normalPing = 1 - this.normalPing;
        }
        transitionAllForRendering(stack, cmd, clear);

        int loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;

        VkRenderingAttachmentInfo.Buffer colorAttachments = VkRenderingAttachmentInfo.calloc(4, stack);
        VulkanImage[] colorImages = new VulkanImage[] {
                this.gAlbedo, getNormalMat(), this.gMotion, this.gEmissive
        };

        for (int i = 0; i < colorImages.length; i++) {
            VkRenderingAttachmentInfo att = colorAttachments.get(i);
            att.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
            att.imageView(colorImages[i].getImageView());
            att.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            att.loadOp(loadOp);
            att.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
            att.clearValue().color().float32(0, 0.0f).float32(1, 0.0f).float32(2, 0.0f).float32(3, 0.0f);
        }

        VkRenderingAttachmentInfo depthAttachment = VkRenderingAttachmentInfo.calloc(stack);
        depthAttachment.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        depthAttachment.imageView(this.gDepth.getImageView());
        depthAttachment.imageLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        depthAttachment.loadOp(loadOp);
        depthAttachment.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
        depthAttachment.clearValue().depthStencil().set(1.0f, 0);

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(this.width, this.height);

        VkRenderingInfo renderingInfo = VkRenderingInfo.calloc(stack);
        renderingInfo.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        renderingInfo.renderArea(renderArea);
        renderingInfo.layerCount(1);
        renderingInfo.pColorAttachments(colorAttachments);
        renderingInfo.pDepthAttachment(depthAttachment);

        Renderer renderer = Renderer.getInstance();
        KHRDynamicRendering.vkCmdBeginRenderingKHR(cmd, renderingInfo);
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
                    KHRDynamicRendering.vkCmdEndRenderingKHR(cmd);
                } finally {
                    if (renderer != null) {
                        renderer.setDynamicRenderingActive(false);
                    }
                }
            }
        }
    }

    public void endDynamicRendering(VkCommandBuffer cmd) {
        try {
            KHRDynamicRendering.vkCmdEndRenderingKHR(cmd);
        } finally {
            Renderer renderer = Renderer.getInstance();
            if (renderer != null) {
                renderer.setDynamicRenderingActive(false);
            }
        }
    }

    public void resize(int newWidth, int newHeight) {
        if (newWidth <= 0 || newHeight <= 0) {
            return;
        }
        if (newWidth == this.width && newHeight == this.height) {
            return;
        }
        cleanUp();
        this.width = newWidth;
        this.height = newHeight;
        createAttachments();
    }

    public void cleanUp() {
        if (this.framebufferProxy != null) {
            this.framebufferProxy.cleanUp(false);
            this.framebufferProxy = null;
        }
        if (this.gAlbedo != null) {
            this.gAlbedo.free();
            this.gAlbedo = null;
        }
        for (int i = 0; i < 2; i++) {
            if (this.gNormalMat[i] != null) {
                this.gNormalMat[i].free();
                this.gNormalMat[i] = null;
            }
        }
        if (this.gMotion != null) {
            this.gMotion.free();
            this.gMotion = null;
        }
        if (this.gEmissive != null) {
            this.gEmissive.free();
            this.gEmissive = null;
        }
        if (this.gDepth != null) {
            this.gDepth.free();
            this.gDepth = null;
        }
    }

    public int getWidth() {
        return this.width;
    }

    public int getHeight() {
        return this.height;
    }

    public VulkanImage getAlbedo() {
        return this.gAlbedo;
    }

    public VulkanImage getNormalMat() {
        return this.gNormalMat[this.normalPing];
    }

    public VulkanImage getPrevNormalMat() {
        return this.gNormalMat[1 - this.normalPing];
    }

    public VulkanImage getMotion() {
        return this.gMotion;
    }

    public boolean isMotionStorageSupported() {
        return this.motionStorageSupported;
    }

    public VulkanImage getEmissive() {
        return this.gEmissive;
    }

    public VulkanImage getDepth() {
        return this.gDepth;
    }

    public int[] getColorFormats() {
        return COLOR_FORMATS.clone();
    }

    public int getDepthFormat() {
        return DEPTH_FORMAT;
    }

    public static int[] getDefaultColorFormats() {
        return COLOR_FORMATS;
    }

    public Framebuffer asFramebuffer() {
        return this.framebufferProxy;
    }

    public void transitionToShaderRead(MemoryStack stack, VkCommandBuffer cmd) {
        VulkanImage prevNorm = getPrevNormalMat();
        VulkanImage[] images = new VulkanImage[] {
                this.gAlbedo, getNormalMat(), this.gMotion, this.gEmissive, this.gDepth, prevNorm
        };
        VkImageMemoryBarrier2KHR.Buffer barriers = VkImageMemoryBarrier2KHR.calloc(6, stack);
        int count = 0;

        for (int i = 0; i < images.length; i++) {
            VulkanImage image = images[i];
            if (image == null) {
                continue;
            }
            int current = image.getCurrentLayout();
            if (current == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                continue;
            }
            boolean isDepth = (i == 4);
            long srcStage = isDepth
                    ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR)
                    : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
            long srcAccess = isDepth
                    ? (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR)
                    : (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR);
            if (current == VK_IMAGE_LAYOUT_UNDEFINED) {
                srcStage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
                srcAccess = 0L;
            } else if (current == VK_IMAGE_LAYOUT_GENERAL) {
                srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                srcAccess = VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
            }

            fillBarrier(barriers.get(count++), image, srcStage, srcAccess,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    current, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            image.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        if (count > 0) {
            barriers.limit(count);
            VkDependencyInfoKHR dependencyInfo = VkDependencyInfoKHR.calloc(stack);
            dependencyInfo.sType(KHRSynchronization2.VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            dependencyInfo.pImageMemoryBarriers(barriers);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cmd, dependencyInfo);
        }
    }

    private void transitionAllForRendering(MemoryStack stack, VkCommandBuffer cmd, boolean clear) {
        VulkanImage[] images = new VulkanImage[] {
                this.gAlbedo, getNormalMat(), this.gMotion, this.gEmissive, this.gDepth
        };
        VkImageMemoryBarrier2KHR.Buffer barriers = VkImageMemoryBarrier2KHR.calloc(5, stack);
        int count = 0;

        for (int i = 0; i < images.length; i++) {
            VulkanImage image = images[i];
            if (image == null) {
                continue;
            }
            boolean isDepth = (i == 4);
            int targetLayout = isDepth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            int current = image.getCurrentLayout();
            if (!clear && current == targetLayout) {
                // Same-layout execution/memory barrier so resumed draws observe prior writes.
                long srcStage = isDepth
                        ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR)
                        : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
                long srcAccess = isDepth
                        ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
                        : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR;
                long dstAccess = isDepth
                        ? (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR)
                        : (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR);
                fillBarrier(barriers.get(count++), image, srcStage, srcAccess, srcStage, dstAccess, targetLayout, targetLayout);
                continue;
            }

            long srcStage;
            long srcAccess;
            int oldLayout = clear ? VK_IMAGE_LAYOUT_UNDEFINED : current;
            if (current == VK_IMAGE_LAYOUT_UNDEFINED) {
                srcStage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
                srcAccess = 0L;
            } else if (clear) {
                // LOAD_OP_CLEAR discards prior contents: execution dependency only, enabling fast-clear / DCC reset.
                srcStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR
                        | (isDepth
                            ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR)
                            : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR);
                srcAccess = 0L;
            } else {
                srcStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR
                        | (isDepth
                            ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR)
                            : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR);
                srcAccess = VK_ACCESS_2_SHADER_READ_BIT_KHR
                        | VK_ACCESS_2_TRANSFER_READ_BIT_KHR
                        | (isDepth
                            ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
                            : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR);
            }

            long dstStage = isDepth
                    ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR)
                    : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
            long dstAccess = isDepth
                    ? (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR)
                    : (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR);

            fillBarrier(barriers.get(count++), image, srcStage, srcAccess, dstStage, dstAccess, oldLayout, targetLayout);
            image.setCurrentLayout(targetLayout);
        }

        if (count > 0) {
            barriers.limit(count);
            VkDependencyInfoKHR dependencyInfo = VkDependencyInfoKHR.calloc(stack);
            dependencyInfo.sType(KHRSynchronization2.VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            dependencyInfo.pImageMemoryBarriers(barriers);
            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cmd, dependencyInfo);
        }
    }

    private static void fillBarrier(VkImageMemoryBarrier2 barrier, VulkanImage image,
                                    long srcStage, long srcAccess,
                                    long dstStage, long dstAccess,
                                    int oldLayout, int newLayout) {
        barrier.sType(KHRSynchronization2.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR);
        barrier.srcStageMask(srcStage);
        barrier.srcAccessMask(srcAccess);
        barrier.dstStageMask(dstStage);
        barrier.dstAccessMask(dstAccess);
        barrier.oldLayout(oldLayout);
        barrier.newLayout(newLayout);
        barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.image(image.getId());
        barrier.subresourceRange().aspectMask(image.aspect);
        barrier.subresourceRange().baseMipLevel(0);
        barrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
        barrier.subresourceRange().baseArrayLayer(0);
        barrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
    }
}
