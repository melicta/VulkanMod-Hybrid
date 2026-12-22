package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.shader.Pipeline;
import net.vulkanmod.vulkan.texture.VulkanImage;

import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_SAMPLED_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_STORAGE_BIT;

/**
 * Shared resource creation, cleanup, and dispatch-sizing helpers for hybrid pass managers.
 */
public final class HybridResourceUtil {

    private HybridResourceUtil() {
    }

    public static VulkanImage createComputeTarget2D(
            String name, int width, int height, int format, boolean linear, boolean clamp) {
        return VulkanImage.builder(Math.max(1, width), Math.max(1, height))
                .setName(name)
                .setFormat(format)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(linear)
                .setClamp(clamp)
                .createVulkanImage();
    }

    public static VulkanImage createComputeTarget2D(
            String name, int width, int height, int format, boolean linear) {
        return createComputeTarget2D(name, width, height, format, linear, true);
    }

    public static VulkanImage createComputeTarget3D(
            String name, int w, int h, int d, int format, boolean linear, boolean clamp) {
        return VulkanImage.builder(Math.max(1, w), Math.max(1, h), Math.max(1, d))
                .setName(name)
                .setFormat(format)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(linear)
                .setClamp(clamp)
                .createVulkanImage();
    }

    public static VulkanImage freeImage(VulkanImage img) {
        if (img != null) {
            img.free();
        }
        return null;
    }

    public static <T extends Pipeline> T cleanUpPipeline(T pipeline) {
        if (pipeline != null) {
            pipeline.cleanUp();
        }
        return null;
    }

    public static int divUp(int n, int groupSize) {
        if (n <= 0) {
            return 0;
        }
        return (n + groupSize - 1) / groupSize;
    }
}
