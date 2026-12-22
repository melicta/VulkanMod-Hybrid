#pragma once

#include <volk.h>
#include <cstdint>

namespace vkmod::upscaler {

struct UpscaleDispatchParams {
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkImage colorImage = VK_NULL_HANDLE;
    VkImageView colorView = VK_NULL_HANDLE;
    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    VkImage depthImage = VK_NULL_HANDLE;
    VkImageView depthView = VK_NULL_HANDLE;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;
    VkImage mvImage = VK_NULL_HANDLE;
    VkImageView mvView = VK_NULL_HANDLE;
    VkFormat mvFormat = VK_FORMAT_UNDEFINED;
    VkImage outImage = VK_NULL_HANDLE;
    VkImageView outView = VK_NULL_HANDLE;
    VkFormat outFormat = VK_FORMAT_UNDEFINED;
    VkImage reactiveImage = VK_NULL_HANDLE;
    VkImageView reactiveView = VK_NULL_HANDLE;
    VkFormat reactiveFormat = VK_FORMAT_UNDEFINED;
    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
    float jitterX = 0.0f;
    float jitterY = 0.0f;
    float mvScaleX = 1.0f;
    float mvScaleY = 1.0f;
    float sharpness = 0.0f;
    float frameTimeMs = 16.67f;
    float preExposure = 1.0f;
    float cameraNear = 0.05f;
    float cameraFar = 0.0f;
    float fovVerticalRad = 1.22173f;
    bool reset = false;
};

} // namespace vkmod::upscaler
