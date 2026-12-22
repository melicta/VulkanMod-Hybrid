#pragma once

#include "upscaler_types.hpp"

#include <string>
#include <vector>

struct NVSDK_NGX_Handle;
struct NVSDK_NGX_Parameter;

namespace vkmod::upscaler {

struct DlssInitConfig {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t graphicsQueueFamily = 0;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
    std::string appDataDir;
    std::string dlssLibDir;
    std::string dlssPreset;
    bool enableNgxLogging = false;
};

class DlssBackend {
public:
    DlssBackend() = default;
    ~DlssBackend();

    DlssBackend(const DlssBackend &) = delete;
    DlssBackend &operator=(const DlssBackend &) = delete;

    static std::vector<std::string> queryRequiredInstanceExtensions();
    static std::vector<std::string> queryRequiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice);

    bool init(const DlssInitConfig &config);
    bool resize(uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH);
    bool dispatch(const UpscaleDispatchParams &params);
    void destroy();

    const std::string &providerInfo() const { return providerInfo_; }

private:
    bool createDlssFeatureOnCurrentStack(uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH);
    void destroyOnCurrentStack();

    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t graphicsQueueFamily_ = 0;
    VkQueue graphicsQueue_ = VK_NULL_HANDLE;
    int presetCode_ = 0;
    const char *presetName_ = "Default";
    bool initialized_ = false;
    NVSDK_NGX_Parameter *ngxParams_ = nullptr;
    NVSDK_NGX_Handle *dlssHandle_ = nullptr;
    std::string providerInfo_;
};

} // namespace vkmod::upscaler
