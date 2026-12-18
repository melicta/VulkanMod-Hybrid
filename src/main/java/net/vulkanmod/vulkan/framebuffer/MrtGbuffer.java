package net.vulkanmod.vulkan.framebuffer;

import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkFormatProperties;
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
    private VulkanImage gNormalMat;
    private VulkanImage gMotion;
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
        this.gAlbedo = createColorAttachment("G-Buffer Albedo", ALBEDO_FORMAT);
        this.gNormalMat = createColorAttachment("G-Buffer NormalMat", NORMAL_MAT_FORMAT);
        this.gMotion = createColorAttachment("G-Buffer Motion", MOTION_FORMAT);
        this.gEmissive = createColorAttachment("G-Buffer Emissive", EMISSIVE_FORMAT);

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

    private VulkanImage createColorAttachment(String name, int format) {
        int usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        if (supportsStorageImage(format)) {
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
        transitionAttachmentForRendering(stack, cmd, this.gAlbedo, false);
        transitionAttachmentForRendering(stack, cmd, this.gNormalMat, false);
        transitionAttachmentForRendering(stack, cmd, this.gMotion, false);
        transitionAttachmentForRendering(stack, cmd, this.gEmissive, false);
        transitionAttachmentForRendering(stack, cmd, this.gDepth, true);

        int loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;

        VkRenderingAttachmentInfo.Buffer colorAttachments = VkRenderingAttachmentInfo.calloc(4, stack);
        VulkanImage[] colorImages = new VulkanImage[] {
                this.gAlbedo, this.gNormalMat, this.gMotion, this.gEmissive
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

        KHRDynamicRendering.vkCmdBeginRenderingKHR(cmd, renderingInfo);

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
    }

    public void endDynamicRendering(VkCommandBuffer cmd) {
        KHRDynamicRendering.vkCmdEndRenderingKHR(cmd);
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
        if (this.gNormalMat != null) {
            this.gNormalMat.free();
            this.gNormalMat = null;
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
        return this.gNormalMat;
    }

    public VulkanImage getMotion() {
        return this.gMotion;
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
        transitionAttachmentToShaderRead(stack, cmd, this.gAlbedo, false);
        transitionAttachmentToShaderRead(stack, cmd, this.gNormalMat, false);
        transitionAttachmentToShaderRead(stack, cmd, this.gMotion, false);
        transitionAttachmentToShaderRead(stack, cmd, this.gEmissive, false);
        transitionAttachmentToShaderRead(stack, cmd, this.gDepth, true);
    }

    private static void transitionAttachmentToShaderRead(MemoryStack stack, VkCommandBuffer cmd, VulkanImage image, boolean isDepth) {
        if (image == null) {
            return;
        }
        int current = image.getCurrentLayout();
        if (current == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }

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

        image.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                current, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private static void transitionAttachmentForRendering(MemoryStack stack, VkCommandBuffer cmd, VulkanImage image, boolean isDepth) {
        int targetLayout = isDepth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        int current = image.getCurrentLayout();
        if (current == targetLayout) {
            return;
        }

        long srcStage = current == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR;
        long srcAccess = current == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : (VK_ACCESS_2_MEMORY_READ_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT_KHR);
        long dstStage = isDepth
                ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR)
                : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
        long dstAccess = isDepth
                ? (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR)
                : (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR);

        image.transitionLayout2(stack, cmd, srcStage, srcAccess, dstStage, dstAccess, current, targetLayout);
    }
}
