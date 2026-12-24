#include "fsr3_backend.hpp"

#include <ffx_api/ffx_api.hpp>
#include <ffx_api/ffx_upscale.hpp>
#include <ffx_api/vk/ffx_api_vk.hpp>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace vkmod::upscaler {
namespace {

std::mutex g_fsrLifecycleMutex;
std::unordered_map<void *, VkDevice> g_fsrContextDevices;
std::atomic<VkInstance> g_fsrInstance{VK_NULL_HANDLE};

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL fsrGetDeviceProcAddr(VkDevice device, const char *pName) {
    if (pName == nullptr) {
        return nullptr;
    }
    if (vkGetDeviceProcAddr != nullptr && device != VK_NULL_HANDLE) {
        if (PFN_vkVoidFunction fn = vkGetDeviceProcAddr(device, pName)) {
            return fn;
        }
    }
    VkInstance cached = g_fsrInstance.load(std::memory_order_acquire);
    VkInstance instance = cached != VK_NULL_HANDLE ? cached : volkGetLoadedInstance();
    if (vkGetInstanceProcAddr != nullptr && instance != VK_NULL_HANDLE) {
        return vkGetInstanceProcAddr(instance, pName);
    }
    return nullptr;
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

void fsrMessageCallback(uint32_t type, const wchar_t *message) {
    const char *kind = type == FFX_API_MESSAGE_TYPE_ERROR ? "ERROR"
                       : type == FFX_API_MESSAGE_TYPE_WARNING ? "WARNING"
                                                              : "INFO";
    std::cerr << "[FSR3 " << kind << "] " << toNarrow(message) << std::endl;
}

FfxApiSurfaceFormat toFfxFormat(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R32G32B32A32_SFLOAT: return FFX_API_SURFACE_FORMAT_R32G32B32A32_FLOAT;
        case VK_FORMAT_R32G32_SFLOAT: return FFX_API_SURFACE_FORMAT_R32G32_FLOAT;
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT: return FFX_API_SURFACE_FORMAT_R32_FLOAT;
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_X8_D24_UNORM_PACK32: return FFX_API_SURFACE_FORMAT_R32_UINT;
        case VK_FORMAT_R16G16B16A16_SFLOAT: return FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
        case VK_FORMAT_R16G16_SFLOAT: return FFX_API_SURFACE_FORMAT_R16G16_FLOAT;
        case VK_FORMAT_R16_SFLOAT: return FFX_API_SURFACE_FORMAT_R16_FLOAT;
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D16_UNORM_S8_UINT: return FFX_API_SURFACE_FORMAT_R16_UNORM;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT;
        case VK_FORMAT_R8_UNORM: return FFX_API_SURFACE_FORMAT_R8_UNORM;
        case VK_FORMAT_R8G8B8A8_UNORM: return FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_R8G8B8A8_SRGB: return FFX_API_SURFACE_FORMAT_R8G8B8A8_SRGB;
        case VK_FORMAT_B8G8R8A8_UNORM: return FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return FFX_API_SURFACE_FORMAT_B8G8R8A8_SRGB;
        default: return FFX_API_SURFACE_FORMAT_UNKNOWN;
    }
}

FfxApiResource makeResource(VkImage image, VkFormat format, uint32_t width, uint32_t height, uint32_t state, uint32_t usage) {
    FfxApiResource resource{};
    resource.resource = reinterpret_cast<void *>(image);
    resource.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
    resource.description.format = toFfxFormat(format);
    resource.description.width = width;
    resource.description.height = height;
    resource.description.depth = 1;
    resource.description.mipCount = 1;
    resource.description.usage = usage;
    resource.state = state;
    return resource;
}

bool hasExtension(VkPhysicalDevice physicalDevice, const char *name) {
    if (physicalDevice == VK_NULL_HANDLE || name == nullptr || vkEnumerateDeviceExtensionProperties == nullptr) {
        return false;
    }
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr) != VK_SUCCESS || count == 0) {
        return false;
    }
    std::vector<VkExtensionProperties> props(count);
    VkResult res = vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, props.data());
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
        return false;
    }
    if (count > props.size()) {
        count = static_cast<uint32_t>(props.size());
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (std::strncmp(props[i].extensionName, name, VK_MAX_EXTENSION_NAME_SIZE) == 0) {
            return true;
        }
    }
    return false;
}

} // namespace

Fsr3Backend::~Fsr3Backend() {
    destroy();
}

bool Fsr3Backend::init(const Fsr3InitConfig &config) {
    std::lock_guard<std::mutex> lock(g_fsrLifecycleMutex);
    destroyUnlocked();

    if (config.instance == VK_NULL_HANDLE || config.physicalDevice == VK_NULL_HANDLE ||
        config.device == VK_NULL_HANDLE || config.renderWidth == 0 || config.renderHeight == 0 ||
        config.displayWidth == 0 || config.displayHeight == 0) {
        return false;
    }

    return initUnlocked(config);
}

// Must be called with g_fsrLifecycleMutex held.
bool Fsr3Backend::initUnlocked(const Fsr3InitConfig &config) {
    g_fsrInstance.store(config.instance, std::memory_order_release);

    if (!hasExtension(config.physicalDevice, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
        std::cerr << "[FSR3] Missing required device extension: " << VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME << std::endl;
        return false;
    }

    if (fsrGetDeviceProcAddr(config.device, "vkCreateComputePipelines") == nullptr ||
        fsrGetDeviceProcAddr(config.device, "vkCmdDispatch") == nullptr) {
        std::cerr << "[FSR3] Failed to resolve Vulkan compute device proc addresses" << std::endl;
        return false;
    }

    ffx::CreateBackendVKDesc backend{};
    backend.vkDevice = config.device;
    backend.vkPhysicalDevice = config.physicalDevice;
    backend.vkDeviceProcAddr = &fsrGetDeviceProcAddr;

    ffx::CreateContextDescUpscale create{};
    create.maxRenderSize = {config.renderWidth, config.renderHeight};
    create.maxUpscaleSize = {config.displayWidth, config.displayHeight};
    create.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE
                   | FFX_UPSCALE_ENABLE_DEPTH_INFINITE
                   | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    create.fpMessage = &fsrMessageCallback;

    ffx::Context ctx = nullptr;
    ffx::ReturnCode rc = ffx::CreateContext(ctx, nullptr, create, backend);
    if (rc != ffx::ReturnCode::Ok || ctx == nullptr) {
        std::cerr << "[FSR3] ffx::CreateContext failed: " << static_cast<uint32_t>(rc) << std::endl;
        return false;
    }
    context_ = static_cast<void *>(ctx);
    g_fsrContextDevices[context_] = config.device;
    config_ = config;
    maxRenderWidth_ = config.renderWidth;
    maxRenderHeight_ = config.renderHeight;
    maxDisplayWidth_ = config.displayWidth;
    maxDisplayHeight_ = config.displayHeight;
    initialized_ = true;

    ffx::InitHelper<ffxQueryGetProviderVersion> provider{};
    if (ffx::Query(ctx, provider) == ffx::ReturnCode::Ok && provider.versionName != nullptr) {
        std::ostringstream oss;
        oss << provider.versionName << " (0x" << std::hex << provider.versionId << std::dec << ")";
        providerInfo_ = oss.str();
    } else {
        providerInfo_ = "FSR3.1";
    }
    std::cout << "FSR3: Active provider = " << providerInfo_ << std::endl;
    return true;
}

bool Fsr3Backend::resize(uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH) {
    if (renderW == 0 || renderH == 0 || displayW == 0 || displayH == 0) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_fsrLifecycleMutex);
    if (!initialized_ || context_ == nullptr) {
        return false;
    }

    if (renderW <= maxRenderWidth_ && renderH <= maxRenderHeight_ &&
        displayW <= maxDisplayWidth_ && displayH <= maxDisplayHeight_) {
        config_.renderWidth = renderW;
        config_.renderHeight = renderH;
        config_.displayWidth = displayW;
        config_.displayHeight = displayH;
        return true;
    }

    Fsr3InitConfig nextCfg = config_;
    nextCfg.renderWidth = std::max(maxRenderWidth_, renderW);
    nextCfg.renderHeight = std::max(maxRenderHeight_, renderH);
    nextCfg.displayWidth = std::max(maxDisplayWidth_, displayW);
    nextCfg.displayHeight = std::max(maxDisplayHeight_, displayH);

    destroyUnlocked();
    if (!initUnlocked(nextCfg)) {
        return false;
    }
    config_.renderWidth = renderW;
    config_.renderHeight = renderH;
    config_.displayWidth = displayW;
    config_.displayHeight = displayH;
    return true;
}

bool Fsr3Backend::dispatch(const UpscaleDispatchParams &params) {
    std::lock_guard<std::mutex> lock(g_fsrLifecycleMutex);
    if (!initialized_ || context_ == nullptr || params.commandBuffer == VK_NULL_HANDLE ||
        params.renderWidth == 0 || params.renderHeight == 0 ||
        params.displayWidth == 0 || params.displayHeight == 0 ||
        params.renderWidth > maxRenderWidth_ || params.renderHeight > maxRenderHeight_ ||
        params.displayWidth > maxDisplayWidth_ || params.displayHeight > maxDisplayHeight_) {
        return false;
    }

    ffx::Context ctx = static_cast<ffx::Context>(context_);
    ffx::DispatchDescUpscale desc{};
    desc.commandList = params.commandBuffer;
    bool isDepthFmt = (params.depthFormat == VK_FORMAT_D32_SFLOAT ||
                       params.depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                       params.depthFormat == VK_FORMAT_D24_UNORM_S8_UINT ||
                       params.depthFormat == VK_FORMAT_X8_D24_UNORM_PACK32 ||
                       params.depthFormat == VK_FORMAT_D16_UNORM ||
                       params.depthFormat == VK_FORMAT_D16_UNORM_S8_UINT);
    uint32_t depthUsage = isDepthFmt
            ? (FFX_API_RESOURCE_USAGE_DEPTHTARGET | FFX_API_RESOURCE_USAGE_READ_ONLY)
            : FFX_API_RESOURCE_USAGE_READ_ONLY;

    desc.color = makeResource(params.colorImage, params.colorFormat, params.renderWidth, params.renderHeight,
                              FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ, FFX_API_RESOURCE_USAGE_READ_ONLY);
    desc.depth = makeResource(params.depthImage, params.depthFormat, params.renderWidth, params.renderHeight,
                              FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ, depthUsage);
    desc.motionVectors = makeResource(params.mvImage, params.mvFormat, params.renderWidth, params.renderHeight,
                                      FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ, FFX_API_RESOURCE_USAGE_READ_ONLY);
    desc.output = makeResource(params.outImage, params.outFormat, params.displayWidth, params.displayHeight,
                               FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, FFX_API_RESOURCE_USAGE_UAV);
    if (params.reactiveImage != VK_NULL_HANDLE && params.reactiveFormat != VK_FORMAT_UNDEFINED) {
        desc.reactive = makeResource(params.reactiveImage, params.reactiveFormat,
                                     params.renderWidth, params.renderHeight,
                                     FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ,
                                     FFX_API_RESOURCE_USAGE_READ_ONLY);
    }

    desc.jitterOffset = {params.jitterX, params.jitterY};
    desc.motionVectorScale = {params.mvScaleX, params.mvScaleY};
    desc.renderSize = {params.renderWidth, params.renderHeight};
    desc.upscaleSize = {params.displayWidth, params.displayHeight};
    const float sharpness = std::isfinite(params.sharpness) ? params.sharpness : 0.0f;
    desc.enableSharpening = sharpness > 0.001f;
    desc.sharpness = sharpness;
    desc.frameTimeDelta = std::isfinite(params.frameTimeMs) ? params.frameTimeMs : 16.67f;
    desc.preExposure = std::isfinite(params.preExposure) ? params.preExposure : 1.0f;
    desc.reset = params.reset;
    desc.cameraNear = std::isfinite(params.cameraNear) ? std::max(0.001f, params.cameraNear) : 0.05f;
    desc.cameraFar = FLT_MAX;
    desc.cameraFovAngleVertical = std::isfinite(params.fovVerticalRad) ? std::max(0.05f, params.fovVerticalRad) : 1.22173f;
    desc.viewSpaceToMetersFactor = 1.0f;
    desc.flags = 0;

    ffx::ReturnCode rc = ffx::Dispatch(ctx, desc);
    if (rc != ffx::ReturnCode::Ok) {
        std::cerr << "[FSR3] ffx::Dispatch failed: " << static_cast<uint32_t>(rc) << std::endl;
        return false;
    }
    return true;
}

// Must be called with g_fsrLifecycleMutex held.
void Fsr3Backend::destroyUnlocked() {
    initialized_ = false;
    if (context_ != nullptr) {
        void *rawCtx = context_;
        context_ = nullptr;
        auto it = g_fsrContextDevices.find(rawCtx);
        if (it != g_fsrContextDevices.end()) {
            VkDevice dev = it->second;
            g_fsrContextDevices.erase(it);
            if (dev != VK_NULL_HANDLE && vkDeviceWaitIdle != nullptr) {
                vkDeviceWaitIdle(dev);
            }
        }
        ffx::Context ctx = static_cast<ffx::Context>(rawCtx);
        ffx::ReturnCode rc = ffx::DestroyContext(ctx);
        if (rc != ffx::ReturnCode::Ok) {
            std::cerr << "[FSR3] ffx::DestroyContext failed: " << static_cast<uint32_t>(rc) << std::endl;
        }
        if (g_fsrContextDevices.empty()) {
            g_fsrInstance.store(VK_NULL_HANDLE, std::memory_order_release);
        }
    }
    config_ = {};
    maxRenderWidth_ = 0;
    maxRenderHeight_ = 0;
    maxDisplayWidth_ = 0;
    maxDisplayHeight_ = 0;
    providerInfo_.clear();
}

void Fsr3Backend::destroy() {
    std::lock_guard<std::mutex> lock(g_fsrLifecycleMutex);
    destroyUnlocked();
}

} // namespace vkmod::upscaler
