#pragma once

#include <volk.h>
#include <cstdint>
#include <string>

namespace vkmod::upscaler {

struct Fsr3InitConfig {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
};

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

class Fsr3Backend {
public:
    Fsr3Backend() = default;
    ~Fsr3Backend();

    Fsr3Backend(const Fsr3Backend &) = delete;
    Fsr3Backend &operator=(const Fsr3Backend &) = delete;

    bool init(const Fsr3InitConfig &config);
    bool resize(uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH);
    bool dispatch(const UpscaleDispatchParams &params);
    void destroy();

    const std::string &providerInfo() const { return providerInfo_; }

private:
    bool initUnlocked(const Fsr3InitConfig &config);
    void destroyUnlocked();

    Fsr3InitConfig config_{};
    uint32_t maxRenderWidth_ = 0;
    uint32_t maxRenderHeight_ = 0;
    uint32_t maxDisplayWidth_ = 0;
    uint32_t maxDisplayHeight_ = 0;
    bool initialized_ = false;
    void *context_ = nullptr;
    std::string providerInfo_;
};

} // namespace vkmod::upscaler
