#include "dlss_backend.hpp"

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_vk.h>

#include <pthread.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>

namespace vkmod::upscaler {
namespace {

constexpr unsigned long long kAppId = 0x564B4D4F44485942ULL; // "VKMODHYB"
constexpr unsigned int kNodeMask = 0x1u;

template <typename Fn>
auto runOnLargeStack(Fn &&fn) -> decltype(fn()) {
    using Ret = decltype(fn());
    struct State {
        Fn *func;
        Ret result{};
    } state{&fn};

    pthread_t thread{};
    pthread_attr_t attr{};
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 4u * 1024u * 1024u);

    auto entry = [](void *arg) -> void * {
        auto *s = static_cast<State *>(arg);
        s->result = (*s->func)();
        return nullptr;
    };

    if (pthread_create(&thread, &attr, entry, &state) == 0) {
        pthread_join(thread, nullptr);
    } else {
        state.result = fn();
    }
    pthread_attr_destroy(&attr);
    return state.result;
}

std::wstring toWidePath(const std::string &path) {
    return std::wstring(path.begin(), path.end());
}

std::string toNarrow(const wchar_t *ws) {
    if (ws == nullptr) {
        return {};
    }
    std::string out;
    for (; *ws != L'\0'; ++ws) {
        char32_t c = static_cast<char32_t>(*ws);
        out.push_back(c < 0x80 ? static_cast<char>(c) : '?');
    }
    return out;
}

std::string toLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

NVSDK_NGX_PerfQuality_Value qualityForScale(uint32_t renderW, uint32_t displayW) {
    float scale = displayW > 0 ? static_cast<float>(renderW) / static_cast<float>(displayW) : 0.5f;
    if (scale >= 0.995f) return NVSDK_NGX_PerfQuality_Value_DLAA;
    if (scale >= 0.62f) return NVSDK_NGX_PerfQuality_Value_MaxQuality;
    if (scale >= 0.54f) return NVSDK_NGX_PerfQuality_Value_Balanced;
    if (scale >= 0.40f) return NVSDK_NGX_PerfQuality_Value_MaxPerf;
    return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
}

bool containsDlss37Library(const std::vector<std::string> &dirs) {
    std::error_code ec;
    for (const auto &dir : dirs) {
        if (dir.empty() || !std::filesystem::exists(dir, ec)) {
            continue;
        }
        for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.find("libnvidia-ngx-dlss.so.3.") != std::string::npos) {
                return true;
            }
        }
    }
    return false;
}

int parsePresetCode(const std::string &presetStr, const std::vector<std::string> &searchDirs, const char **outName) {
    std::string p = toLower(presetStr);
    if (p.empty() || p == "auto") {
        if (containsDlss37Library(searchDirs)) {
            *outName = "C";
            return 3; // Legacy CNN Preset C for 3.7.x
        }
        *outName = "E";
        return static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_E);
    }
    if (p == "c") {
        *outName = "C";
        return 3;
    }
    if (p == "e") {
        *outName = "E";
        return static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_E);
    }
    if (p == "f") {
        *outName = "F";
        return static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_F);
    }
    if (p == "j") {
        *outName = "J";
        return static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_J);
    }
    if (p == "k") {
        *outName = "K";
        return static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_K);
    }
    *outName = "Default";
    return static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_Default);
}

void applyDlssPresetHints(NVSDK_NGX_Parameter *params, int presetValue) {
    if (params == nullptr) {
        return;
    }
    static constexpr const char *kPresetKeys[] = {
        NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA,
        NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality,
        NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced,
        NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance,
        NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance,
        NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality,
    };
    for (const char *key : kPresetKeys) {
        params->Set(key, presetValue);
    }
}

NVSDK_NGX_Resource_VK makeImageResource(
        VkImage image, VkImageView view, VkFormat format, uint32_t w, uint32_t h, VkImageAspectFlags aspect, bool rw) {
    VkImageSubresourceRange range{};
    range.aspectMask = aspect;
    range.baseMipLevel = 0;
    range.levelCount = 1;
    range.baseArrayLayer = 0;
    range.layerCount = 1;
    return NVSDK_NGX_Create_ImageView_Resource_VK(view, image, range, format, w, h, rw);
}

} // namespace

DlssBackend::~DlssBackend() {
    destroy();
}

std::vector<std::string> DlssBackend::queryRequiredInstanceExtensions() {
    return runOnLargeStack([]() -> std::vector<std::string> {
        NVSDK_NGX_FeatureCommonInfo commonInfo{};
        NVSDK_NGX_FeatureDiscoveryInfo info{};
        info.SDKVersion = NVSDK_NGX_Version_API;
        info.FeatureID = NVSDK_NGX_Feature_SuperSampling;
        info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Application_Id;
        info.Identifier.v.ApplicationId = kAppId;
        info.ApplicationDataPath = L"";
        info.FeatureInfo = &commonInfo;

        uint32_t count = 0;
        VkExtensionProperties *props = nullptr;
        NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&info, &count, &props);
        std::vector<std::string> exts;
        if (NVSDK_NGX_SUCCEED(res) && props != nullptr) {
            exts.reserve(count);
            for (uint32_t i = 0; i < count; ++i) {
                exts.emplace_back(props[i].extensionName);
            }
        }
        return exts;
    });
}

std::vector<std::string> DlssBackend::queryRequiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice) {
    return runOnLargeStack([instance, physicalDevice]() -> std::vector<std::string> {
        if (instance == VK_NULL_HANDLE || physicalDevice == VK_NULL_HANDLE) {
            return {};
        }
        NVSDK_NGX_FeatureCommonInfo commonInfo{};
        NVSDK_NGX_FeatureDiscoveryInfo info{};
        info.SDKVersion = NVSDK_NGX_Version_API;
        info.FeatureID = NVSDK_NGX_Feature_SuperSampling;
        info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Application_Id;
        info.Identifier.v.ApplicationId = kAppId;
        info.ApplicationDataPath = L"";
        info.FeatureInfo = &commonInfo;

        uint32_t count = 0;
        VkExtensionProperties *props = nullptr;
        NVSDK_NGX_Result res =
            NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, physicalDevice, &info, &count, &props);
        std::vector<std::string> exts;
        if (NVSDK_NGX_SUCCEED(res) && props != nullptr) {
            exts.reserve(count);
            for (uint32_t i = 0; i < count; ++i) {
                exts.emplace_back(props[i].extensionName);
            }
        }
        return exts;
    });
}

bool DlssBackend::init(const DlssInitConfig &config) {
    destroy();

    if (config.instance == VK_NULL_HANDLE || config.physicalDevice == VK_NULL_HANDLE ||
        config.device == VK_NULL_HANDLE || config.graphicsQueue == VK_NULL_HANDLE) {
        return false;
    }

    return runOnLargeStack([&]() -> bool {
        std::error_code ec;
        std::string appDir = config.appDataDir.empty() ? "/tmp/vulkanmod_ngx" : config.appDataDir;
        std::filesystem::create_directories(appDir, ec);

        std::vector<std::string> searchDirs;
        if (!config.dlssLibDir.empty()) {
            searchDirs.push_back(config.dlssLibDir);
        }
        searchDirs.push_back(appDir);
        searchDirs.push_back("./natives/dlss");
        // Optional extra search directory for libnvidia-ngx-dlss.so*.
        if (const char *envDir = std::getenv("VULKANMOD_DLSS_LIB_DIR");
            envDir != nullptr && envDir[0] != '\0') {
            searchDirs.emplace_back(envDir);
        }

        std::vector<std::wstring> wideDirs;
        wideDirs.reserve(searchDirs.size());
        for (const auto &d : searchDirs) {
            wideDirs.push_back(toWidePath(d));
        }
        std::vector<const wchar_t *> widePtrs;
        widePtrs.reserve(wideDirs.size());
        for (const auto &w : wideDirs) {
            widePtrs.push_back(w.c_str());
        }

        std::wstring wideAppDir = toWidePath(appDir);

        NVSDK_NGX_FeatureCommonInfo commonInfo{};
        commonInfo.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;
        commonInfo.PathListInfo.Path = widePtrs.data();
        commonInfo.PathListInfo.Length = static_cast<unsigned int>(widePtrs.size());

        NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_Init(
            kAppId,
            wideAppDir.c_str(),
            config.instance,
            config.physicalDevice,
            config.device,
            vkGetInstanceProcAddr,
            vkGetDeviceProcAddr,
            &commonInfo);
        if (NVSDK_NGX_FAILED(res)) {
            std::cerr << "[DLSS] NVSDK_NGX_VULKAN_Init failed: " << toNarrow(GetNGXResultAsString(res)) << std::endl;
            return false;
        }
        device_ = config.device;

        res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&ngxParams_);
        if (NVSDK_NGX_FAILED(res) || ngxParams_ == nullptr) {
            std::cerr << "[DLSS] GetCapabilityParameters failed: " << toNarrow(GetNGXResultAsString(res)) << std::endl;
            destroyOnCurrentStack();
            return false;
        }

        int available = 0;
        int featureInit = 0;
        ngxParams_->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &available);
        ngxParams_->Get(NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &featureInit);
        if (!available || !featureInit) {
            std::cerr << "[DLSS] SuperSampling unavailable (available=" << available
                      << ", featureInit=" << featureInit << ")" << std::endl;
            destroyOnCurrentStack();
            return false;
        }

        const char *presetName = "E";
        int presetCode = parsePresetCode(config.dlssPreset, searchDirs, &presetName);
        applyDlssPresetHints(ngxParams_, presetCode);

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = config.graphicsQueueFamily;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;

        VkCommandPool tempPool = VK_NULL_HANDLE;
        if (vkCreateCommandPool(config.device, &poolInfo, nullptr, &tempPool) != VK_SUCCESS) {
            destroyOnCurrentStack();
            return false;
        }

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = tempPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(config.device, &allocInfo, &cmd) != VK_SUCCESS) {
            vkDestroyCommandPool(config.device, tempPool, nullptr);
            destroyOnCurrentStack();
            return false;
        }

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd, &beginInfo) != VK_SUCCESS) {
            vkDestroyCommandPool(config.device, tempPool, nullptr);
            destroyOnCurrentStack();
            return false;
        }

        NVSDK_NGX_DLSS_Create_Params createParams{};
        createParams.Feature.InWidth = config.renderWidth;
        createParams.Feature.InHeight = config.renderHeight;
        createParams.Feature.InTargetWidth = config.displayWidth;
        createParams.Feature.InTargetHeight = config.displayHeight;
        createParams.Feature.InPerfQualityValue = qualityForScale(config.renderWidth, config.displayWidth);
        createParams.InFeatureCreateFlags =
            NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;

        res = NGX_VULKAN_CREATE_DLSS_EXT1(
            config.device, cmd, kNodeMask, kNodeMask, &dlssHandle_, ngxParams_, &createParams);
        if (NVSDK_NGX_FAILED(res) && presetCode != static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_Default)) {
            std::cerr << "[DLSS] Preset " << presetName << " rejected (" << toNarrow(GetNGXResultAsString(res))
                      << "), retrying Default preset" << std::endl;
            presetName = "Default";
            presetCode = static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_Default);
            applyDlssPresetHints(ngxParams_, presetCode);
            res = NGX_VULKAN_CREATE_DLSS_EXT1(
                config.device, cmd, kNodeMask, kNodeMask, &dlssHandle_, ngxParams_, &createParams);
        }

        if (NVSDK_NGX_FAILED(res) || dlssHandle_ == nullptr) {
            std::cerr << "[DLSS] NGX_VULKAN_CREATE_DLSS_EXT1 failed: " << toNarrow(GetNGXResultAsString(res))
                      << std::endl;
            vkEndCommandBuffer(cmd);
            vkDestroyCommandPool(config.device, tempPool, nullptr);
            destroyOnCurrentStack();
            return false;
        }

        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
            vkDestroyCommandPool(config.device, tempPool, nullptr);
            destroyOnCurrentStack();
            return false;
        }

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        if (vkCreateFence(config.device, &fenceInfo, nullptr, &fence) != VK_SUCCESS) {
            vkDestroyCommandPool(config.device, tempPool, nullptr);
            destroyOnCurrentStack();
            return false;
        }

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cmd;
        VkResult submitRes = vkQueueSubmit(config.graphicsQueue, 1, &submitInfo, fence);
        if (submitRes == VK_SUCCESS) {
            vkWaitForFences(config.device, 1, &fence, VK_TRUE, UINT64_MAX);
        }
        vkDestroyFence(config.device, fence, nullptr);
        vkDestroyCommandPool(config.device, tempPool, nullptr);
        if (submitRes != VK_SUCCESS) {
            std::cerr << "[DLSS] vkQueueSubmit failed during init: " << submitRes << std::endl;
            destroyOnCurrentStack();
            return false;
        }

        std::ostringstream oss;
        oss << "NGX DLSS SR (preset=" << presetName << ", code=" << presetCode << ")";
        providerInfo_ = oss.str();
        std::cout << "[DLSS] Active provider = " << providerInfo_ << std::endl;
        return true;
    });
}

bool DlssBackend::dispatch(const UpscaleDispatchParams &params) {
    if (dlssHandle_ == nullptr || ngxParams_ == nullptr || params.commandBuffer == VK_NULL_HANDLE) {
        return false;
    }

    NVSDK_NGX_Resource_VK colorRes = makeImageResource(
        params.colorImage, params.colorView, params.colorFormat,
        params.renderWidth, params.renderHeight, VK_IMAGE_ASPECT_COLOR_BIT, false);
    NVSDK_NGX_Resource_VK depthRes = makeImageResource(
        params.depthImage, params.depthView, params.depthFormat,
        params.renderWidth, params.renderHeight, VK_IMAGE_ASPECT_DEPTH_BIT, false);
    NVSDK_NGX_Resource_VK mvRes = makeImageResource(
        params.mvImage, params.mvView, params.mvFormat,
        params.renderWidth, params.renderHeight, VK_IMAGE_ASPECT_COLOR_BIT, false);
    NVSDK_NGX_Resource_VK outRes = makeImageResource(
        params.outImage, params.outView, params.outFormat,
        params.displayWidth, params.displayHeight, VK_IMAGE_ASPECT_COLOR_BIT, true);

    NVSDK_NGX_VK_DLSS_Eval_Params eval{};
    eval.Feature.pInColor = &colorRes;
    eval.Feature.pInOutput = &outRes;
    eval.Feature.InSharpness = params.sharpness;
    eval.pInDepth = &depthRes;
    eval.pInMotionVectors = &mvRes;
    eval.InJitterOffsetX = params.jitterX;
    eval.InJitterOffsetY = params.jitterY;
    eval.InRenderSubrectDimensions = {params.renderWidth, params.renderHeight};
    eval.InReset = params.reset ? 1 : 0;
    eval.InMVScaleX = params.mvScaleX;
    eval.InMVScaleY = params.mvScaleY;
    eval.InPreExposure = std::max(0.001f, params.preExposure);
    eval.InFrameTimeDeltaInMsec = std::max(1.0f, params.frameTimeMs);

    NVSDK_NGX_Result res = NGX_VULKAN_EVALUATE_DLSS_EXT(params.commandBuffer, dlssHandle_, ngxParams_, &eval);
    if (NVSDK_NGX_FAILED(res)) {
        std::cerr << "[DLSS] NGX_VULKAN_EVALUATE_DLSS_EXT failed: " << toNarrow(GetNGXResultAsString(res))
                  << std::endl;
        return false;
    }
    return true;
}

void DlssBackend::destroyOnCurrentStack() {
    if (dlssHandle_ != nullptr) {
        NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle_);
        dlssHandle_ = nullptr;
    }
    if (ngxParams_ != nullptr) {
        NVSDK_NGX_VULKAN_DestroyParameters(ngxParams_);
        ngxParams_ = nullptr;
    }
    if (device_ != VK_NULL_HANDLE) {
        NVSDK_NGX_VULKAN_Shutdown1(device_);
        device_ = VK_NULL_HANDLE;
    }
}

void DlssBackend::destroy() {
    if (dlssHandle_ == nullptr && ngxParams_ == nullptr && device_ == VK_NULL_HANDLE) {
        return;
    }
    runOnLargeStack([this]() -> int {
        destroyOnCurrentStack();
        return 0;
    });
}

} // namespace vkmod::upscaler
