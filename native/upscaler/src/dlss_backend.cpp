#include "dlss_backend.hpp"

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <winver.h>
#  include <cwchar>
#else
#  include <pthread.h>
#endif

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_vk.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace vkmod::upscaler {
namespace {

constexpr unsigned long long kAppId = 0x564B4D4F44485942ULL; // "VKMODHYB"
constexpr unsigned int kNodeMask = 0x1u;

std::mutex g_dlssLifecycleMutex;
std::unordered_map<VkDevice, uint32_t> g_ngxDeviceRefCounts;

template <typename Fn>
auto runOnLargeStack(Fn &&fn) -> decltype(fn()) {
    using Ret = decltype(fn());
    struct State {
        Fn *func;
        Ret result{};
        std::exception_ptr exception;
    } state{&fn, {}, nullptr};

#ifdef _WIN32
    struct Runner {
        static DWORD WINAPI entry(LPVOID arg) {
            auto *s = static_cast<State *>(arg);
            try {
                s->result = (*s->func)();
            } catch (...) {
                s->exception = std::current_exception();
            }
            return 0;
        }
    };

    HANDLE thread = CreateThread(
        nullptr,
        4u * 1024u * 1024u,
        &Runner::entry,
        &state,
        STACK_SIZE_PARAM_IS_A_RESERVATION,
        nullptr);
    if (thread != nullptr) {
        WaitForSingleObject(thread, INFINITE);
        CloseHandle(thread);
    } else {
        try {
            state.result = fn();
        } catch (...) {
            state.exception = std::current_exception();
        }
    }
#else
    pthread_t thread{};
    pthread_attr_t attr{};
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 4u * 1024u * 1024u);

    auto entry = [](void *arg) -> void * {
        auto *s = static_cast<State *>(arg);
        try {
            s->result = (*s->func)();
        } catch (...) {
            s->exception = std::current_exception();
        }
        return nullptr;
    };

    if (pthread_create(&thread, &attr, entry, &state) == 0) {
        pthread_join(thread, nullptr);
    } else {
        try {
            state.result = fn();
        } catch (...) {
            state.exception = std::current_exception();
        }
    }
    pthread_attr_destroy(&attr);
#endif
    if (state.exception) {
        std::rethrow_exception(state.exception);
    }
    return state.result;
}

std::wstring toWidePath(const std::string &path) {
    std::wstring out;
    out.reserve(path.size());
    const auto *data = reinterpret_cast<const unsigned char *>(path.data());
    const size_t n = path.size();
    auto isCont = [data, n](size_t idx) -> bool {
        return idx < n && (data[idx] & 0xC0u) == 0x80u;
    };

    auto appendCodePoint = [&out](char32_t cp) {
#ifdef _WIN32
        if (cp <= 0xFFFFu) {
            out.push_back(static_cast<wchar_t>(cp));
        } else {
            cp -= 0x10000u;
            out.push_back(static_cast<wchar_t>(0xD800u | (cp >> 10)));
            out.push_back(static_cast<wchar_t>(0xDC00u | (cp & 0x3FFu)));
        }
#else
        out.push_back(static_cast<wchar_t>(cp));
#endif
    };

    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = data[i];
        char32_t cp = 0xFFFDu;
        if (b0 < 0x80u) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (isCont(i + 1)) {
                cp = (static_cast<char32_t>(b0 & 0x1Fu) << 6) |
                     static_cast<char32_t>(data[i + 1] & 0x3Fu);
                if (cp < 0x80u) {
                    cp = 0xFFFDu;
                }
                i += 2;
            } else {
                i += 1;
            }
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (isCont(i + 1) && isCont(i + 2)) {
                cp = (static_cast<char32_t>(b0 & 0x0Fu) << 12) |
                     (static_cast<char32_t>(data[i + 1] & 0x3Fu) << 6) |
                     static_cast<char32_t>(data[i + 2] & 0x3Fu);
                if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) {
                    cp = 0xFFFDu;
                }
                i += 3;
            } else {
                i += 1;
            }
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (isCont(i + 1) && isCont(i + 2) && isCont(i + 3)) {
                cp = (static_cast<char32_t>(b0 & 0x07u) << 18) |
                     (static_cast<char32_t>(data[i + 1] & 0x3Fu) << 12) |
                     (static_cast<char32_t>(data[i + 2] & 0x3Fu) << 6) |
                     static_cast<char32_t>(data[i + 3] & 0x3Fu);
                if (cp < 0x10000u || cp > 0x10FFFFu) {
                    cp = 0xFFFDu;
                }
                i += 4;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
        appendCodePoint(cp);
    }
    return out;
}

std::filesystem::path makeFsPath(const std::string &utf8) {
#ifdef _WIN32
    return std::filesystem::path(toWidePath(utf8));
#else
    return std::filesystem::path(utf8);
#endif
}

#ifdef _WIN32
std::string wideToUtf8(const wchar_t *ws) {
    if (ws == nullptr || *ws == L'\0') {
        return {};
    }
    const int wlen = static_cast<int>(std::wcslen(ws));
    const int len = WideCharToMultiByte(CP_UTF8, 0, ws, wlen, nullptr, 0, nullptr, nullptr);
    if (len <= 0) {
        return {};
    }
    std::string out(static_cast<size_t>(len), '\0');
    const int written = WideCharToMultiByte(CP_UTF8, 0, ws, wlen, out.data(), len, nullptr, nullptr);
    if (written <= 0) {
        return {};
    }
    return out;
}

bool equalsAsciiIgnoreCase(const std::wstring &a, const wchar_t *b) {
    size_t i = 0;
    for (; i < a.size() && b[i] != L'\0'; ++i) {
        const wchar_t ca = (a[i] >= L'A' && a[i] <= L'Z') ? static_cast<wchar_t>(a[i] + (L'a' - L'A')) : a[i];
        const wchar_t cb = (b[i] >= L'A' && b[i] <= L'Z') ? static_cast<wchar_t>(b[i] + (L'a' - L'A')) : b[i];
        if (ca != cb) {
            return false;
        }
    }
    return i == a.size() && b[i] == L'\0';
}
#endif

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
        if (dir.empty()) {
            continue;
        }
        const std::filesystem::path dirPath = makeFsPath(dir);
        if (!std::filesystem::exists(dirPath, ec)) {
            continue;
        }
        for (const auto &entry : std::filesystem::directory_iterator(dirPath, ec)) {
#ifdef _WIN32
            const std::wstring fname = entry.path().filename().wstring();
            if (!equalsAsciiIgnoreCase(fname, L"nvngx_dlss.dll")) {
                continue;
            }
            const std::wstring fullPath = entry.path().wstring();
            DWORD dummy = 0;
            const DWORD infoSize = GetFileVersionInfoSizeW(fullPath.c_str(), &dummy);
            if (infoSize > 0) {
                std::vector<uint8_t> buf(infoSize);
                if (GetFileVersionInfoW(fullPath.c_str(), 0, infoSize, buf.data())) {
                    VS_FIXEDFILEINFO *fi = nullptr;
                    UINT fiLen = 0;
                    if (VerQueryValueW(buf.data(), L"\\", reinterpret_cast<LPVOID *>(&fi), &fiLen) &&
                        fi != nullptr && fiLen >= sizeof(VS_FIXEDFILEINFO)) {
                        const WORD major = HIWORD(fi->dwFileVersionMS);
                        const WORD minor = LOWORD(fi->dwFileVersionMS);
                        if (major == 3 && minor < 10) {
                            return true;
                        }
                    }
                }
            }
#else
            const std::string name = entry.path().filename().string();
            if (name.find("libnvidia-ngx-dlss.so.3.") != std::string::npos) {
                return true;
            }
#endif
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
    std::lock_guard<std::mutex> lock(g_dlssLifecycleMutex);
    const bool hasResources = (dlssHandle_ != nullptr || ngxParams_ != nullptr || device_ != VK_NULL_HANDLE);
    const bool validConfig = !(config.instance == VK_NULL_HANDLE || config.physicalDevice == VK_NULL_HANDLE ||
                               config.device == VK_NULL_HANDLE || config.graphicsQueue == VK_NULL_HANDLE ||
                               config.renderWidth == 0 || config.renderHeight == 0 ||
                               config.displayWidth == 0 || config.displayHeight == 0);
    if (!hasResources && !validConfig) {
        return false;
    }

    return runOnLargeStack([&]() -> bool {
        if (hasResources) {
            destroyOnCurrentStack();
        }
        if (!validConfig) {
            return false;
        }
        if (config.appDataDir.empty()) {
            std::cerr << "[DLSS] appDataDir must be non-empty" << std::endl;
            return false;
        }
        std::error_code ec;
        const std::string &appDir = config.appDataDir;
        std::filesystem::create_directories(makeFsPath(appDir), ec);
        if (ec) {
            std::cerr << "[DLSS] Failed to create appDataDir '" << appDir << "': " << ec.message() << std::endl;
            return false;
        }

        std::vector<std::string> searchDirs;
        auto addValidSearchDir = [&searchDirs](const std::string &dir) {
            if (dir.empty()) {
                return;
            }
            const std::filesystem::path p = makeFsPath(dir);
            std::error_code dirEc;
            if (!p.is_absolute() || !std::filesystem::is_directory(p, dirEc) || dirEc) {
                std::cerr << "[DLSS] Ignoring invalid DLSS lib dir (must be an existing absolute directory): "
                          << dir << std::endl;
                return;
            }
            searchDirs.push_back(dir);
        };
        addValidSearchDir(config.dlssLibDir);
        // Optional extra search directory for libnvidia-ngx-dlss.so* / nvngx_dlss.dll.
#ifdef _WIN32
        if (const wchar_t *envDirW = _wgetenv(L"VULKANMOD_DLSS_LIB_DIR");
            envDirW != nullptr && envDirW[0] != L'\0') {
            addValidSearchDir(wideToUtf8(envDirW));
        }
#else
        if (const char *envDir = std::getenv("VULKANMOD_DLSS_LIB_DIR");
            envDir != nullptr && envDir[0] != '\0') {
            addValidSearchDir(envDir);
        }
#endif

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
        commonInfo.LoggingInfo.MinimumLoggingLevel = config.enableNgxLogging
                ? NVSDK_NGX_LOGGING_LEVEL_ON
                : NVSDK_NGX_LOGGING_LEVEL_OFF;
        commonInfo.PathListInfo.Path = widePtrs.empty() ? nullptr : widePtrs.data();
        commonInfo.PathListInfo.Length = static_cast<unsigned int>(widePtrs.size());

        auto refIt = g_ngxDeviceRefCounts.find(config.device);
        const bool alreadyInitialized = (refIt != g_ngxDeviceRefCounts.end() && refIt->second > 0);
        if (!alreadyInitialized) {
            NVSDK_NGX_Result initNgxRes = NVSDK_NGX_VULKAN_Init(
                kAppId,
                wideAppDir.c_str(),
                config.instance,
                config.physicalDevice,
                config.device,
                vkGetInstanceProcAddr,
                vkGetDeviceProcAddr,
                &commonInfo);
            if (NVSDK_NGX_FAILED(initNgxRes)) {
                std::cerr << "[DLSS] NVSDK_NGX_VULKAN_Init failed: " << toNarrow(GetNGXResultAsString(initNgxRes))
                          << std::endl;
                return false;
            }
            g_ngxDeviceRefCounts[config.device] = 1;
        } else {
            ++refIt->second;
        }
        device_ = config.device;

        NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&ngxParams_);
        if (NVSDK_NGX_FAILED(res) || ngxParams_ == nullptr) {
            std::cerr << "[DLSS] GetCapabilityParameters failed: " << toNarrow(GetNGXResultAsString(res)) << std::endl;
            destroyOnCurrentStack();
            return false;
        }

        int available = 0;
        int featureInit = 0;
        NVSDK_NGX_Result availRes = ngxParams_->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &available);
        NVSDK_NGX_Result initRes = ngxParams_->Get(NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &featureInit);
        NVSDK_NGX_Result featureInitStatus = static_cast<NVSDK_NGX_Result>(featureInit);
        if (NVSDK_NGX_FAILED(availRes) || !available ||
            NVSDK_NGX_FAILED(initRes) || NVSDK_NGX_FAILED(featureInitStatus) ||
            featureInit == 0) {
            std::cerr << "[DLSS] SuperSampling unavailable (availRes=" << toNarrow(GetNGXResultAsString(availRes))
                      << ", available=" << available
                      << ", initRes=" << toNarrow(GetNGXResultAsString(initRes))
                      << ", featureInit=" << toNarrow(GetNGXResultAsString(featureInitStatus))
                      << " [0x" << std::hex << static_cast<unsigned int>(featureInit) << std::dec << "])"
                      << std::endl;
            destroyOnCurrentStack();
            return false;
        }

        presetCode_ = parsePresetCode(config.dlssPreset, searchDirs, &presetName_);
        graphicsQueueFamily_ = config.graphicsQueueFamily;
        graphicsQueue_ = config.graphicsQueue;
        applyDlssPresetHints(ngxParams_, presetCode_);

        if (!createDlssFeatureOnCurrentStack(
                config.renderWidth, config.renderHeight, config.displayWidth, config.displayHeight)) {
            destroyOnCurrentStack();
            return false;
        }

        initialized_ = true;
        std::cout << "[DLSS] Active provider = " << providerInfo_ << std::endl;
        return true;
    });
}

// Must be called with g_dlssLifecycleMutex held and on large stack.
bool DlssBackend::createDlssFeatureOnCurrentStack(
        uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH) {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = graphicsQueueFamily_;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;

    VkCommandPool tempPool = VK_NULL_HANDLE;
    if (vkCreateCommandPool(device_, &poolInfo, nullptr, &tempPool) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = tempPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &allocInfo, &cmd) != VK_SUCCESS) {
        vkDestroyCommandPool(device_, tempPool, nullptr);
        return false;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &beginInfo) != VK_SUCCESS) {
        vkDestroyCommandPool(device_, tempPool, nullptr);
        return false;
    }

    NVSDK_NGX_DLSS_Create_Params createParams{};
    createParams.Feature.InWidth = renderW;
    createParams.Feature.InHeight = renderH;
    createParams.Feature.InTargetWidth = displayW;
    createParams.Feature.InTargetHeight = displayH;
    createParams.Feature.InPerfQualityValue = qualityForScale(renderW, displayW);
    createParams.InFeatureCreateFlags =
        NVSDK_NGX_DLSS_Feature_Flags_IsHDR
        | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;

    NVSDK_NGX_Result res = NGX_VULKAN_CREATE_DLSS_EXT1(
        device_, cmd, kNodeMask, kNodeMask, &dlssHandle_, ngxParams_, &createParams);
    if (NVSDK_NGX_FAILED(res) && presetCode_ != static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_Default)) {
        std::cerr << "[DLSS] Preset " << presetName_ << " rejected (" << toNarrow(GetNGXResultAsString(res))
                  << "), retrying Default preset" << std::endl;
        if (dlssHandle_ != nullptr) {
            NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle_);
            dlssHandle_ = nullptr;
        }
        vkEndCommandBuffer(cmd);
        if (vkResetCommandPool(device_, tempPool, 0) != VK_SUCCESS ||
            vkBeginCommandBuffer(cmd, &beginInfo) != VK_SUCCESS) {
            std::cerr << "[DLSS] Failed resetting command pool for Default preset retry" << std::endl;
            vkDestroyCommandPool(device_, tempPool, nullptr);
            return false;
        }
        presetName_ = "Default";
        presetCode_ = static_cast<int>(NVSDK_NGX_DLSS_Hint_Render_Preset_Default);
        applyDlssPresetHints(ngxParams_, presetCode_);
        res = NGX_VULKAN_CREATE_DLSS_EXT1(
            device_, cmd, kNodeMask, kNodeMask, &dlssHandle_, ngxParams_, &createParams);
    }

    if (NVSDK_NGX_FAILED(res) || dlssHandle_ == nullptr) {
        std::cerr << "[DLSS] NGX_VULKAN_CREATE_DLSS_EXT1 failed: " << toNarrow(GetNGXResultAsString(res))
                  << std::endl;
        if (dlssHandle_ != nullptr) {
            NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle_);
            dlssHandle_ = nullptr;
        }
        vkEndCommandBuffer(cmd);
        vkDestroyCommandPool(device_, tempPool, nullptr);
        return false;
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle_);
        dlssHandle_ = nullptr;
        vkDestroyCommandPool(device_, tempPool, nullptr);
        return false;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(device_, &fenceInfo, nullptr, &fence) != VK_SUCCESS) {
        NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle_);
        dlssHandle_ = nullptr;
        vkDestroyCommandPool(device_, tempPool, nullptr);
        return false;
    }

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;
    VkResult submitRes = vkQueueSubmit(graphicsQueue_, 1, &submitInfo, fence);
    VkResult waitRes = VK_SUCCESS;
    if (submitRes == VK_SUCCESS) {
        waitRes = vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    vkDestroyFence(device_, fence, nullptr);
    vkDestroyCommandPool(device_, tempPool, nullptr);
    if (submitRes != VK_SUCCESS || waitRes != VK_SUCCESS) {
        if (submitRes != VK_SUCCESS) {
            std::cerr << "[DLSS] vkQueueSubmit failed during DLSS feature create: " << submitRes << std::endl;
        } else {
            std::cerr << "[DLSS] vkWaitForFences failed during DLSS feature create: " << waitRes << std::endl;
        }
        if (dlssHandle_ != nullptr) {
            NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle_);
            dlssHandle_ = nullptr;
        }
        return false;
    }

    std::ostringstream oss;
    oss << "NGX DLSS SR (preset=" << presetName_ << ", code=" << presetCode_ << ")";
    providerInfo_ = oss.str();
    return true;
}

bool DlssBackend::resize(uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH) {
    if (renderW == 0 || renderH == 0 || displayW == 0 || displayH == 0) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_dlssLifecycleMutex);
    if (!initialized_ || device_ == VK_NULL_HANDLE || ngxParams_ == nullptr || graphicsQueue_ == VK_NULL_HANDLE) {
        return false;
    }

    return runOnLargeStack([this, renderW, renderH, displayW, displayH]() -> bool {
        if (vkDeviceWaitIdle != nullptr) {
            vkDeviceWaitIdle(device_);
        }
        if (dlssHandle_ != nullptr) {
            NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle_);
            dlssHandle_ = nullptr;
        }
        applyDlssPresetHints(ngxParams_, presetCode_);
        if (!createDlssFeatureOnCurrentStack(renderW, renderH, displayW, displayH)) {
            dlssHandle_ = nullptr;
            return false;
        }
        return true;
    });
}

bool DlssBackend::dispatch(const UpscaleDispatchParams &params) {
    std::lock_guard<std::mutex> lock(g_dlssLifecycleMutex);
    if (!initialized_ || dlssHandle_ == nullptr || ngxParams_ == nullptr || params.commandBuffer == VK_NULL_HANDLE) {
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

    const float sharpness = std::isfinite(params.sharpness) ? params.sharpness : 0.0f;
    const float preExposure = std::isfinite(params.preExposure) ? params.preExposure : 1.0f;
    const float frameTimeMs = std::isfinite(params.frameTimeMs) ? params.frameTimeMs : 16.67f;
    NVSDK_NGX_VK_DLSS_Eval_Params eval{};
    eval.Feature.pInColor = &colorRes;
    eval.Feature.pInOutput = &outRes;
    eval.Feature.InSharpness = sharpness;
    eval.pInDepth = &depthRes;
    eval.pInMotionVectors = &mvRes;
    NVSDK_NGX_Resource_VK biasRes{};
    if (params.reactiveImage != VK_NULL_HANDLE &&
        params.reactiveView != VK_NULL_HANDLE &&
        params.reactiveFormat != VK_FORMAT_UNDEFINED) {
        biasRes = makeImageResource(
            params.reactiveImage, params.reactiveView, params.reactiveFormat,
            params.renderWidth, params.renderHeight, VK_IMAGE_ASPECT_COLOR_BIT, false);
        eval.pInBiasCurrentColorMask = &biasRes;
    }
    eval.InJitterOffsetX = params.jitterX;
    eval.InJitterOffsetY = params.jitterY;
    eval.InRenderSubrectDimensions = {params.renderWidth, params.renderHeight};
    eval.InReset = params.reset ? 1 : 0;
    eval.InMVScaleX = params.mvScaleX;
    eval.InMVScaleY = params.mvScaleY;
    eval.InPreExposure = preExposure;
    eval.InFrameTimeDeltaInMsec = frameTimeMs;
    ngxParams_->Set(NVSDK_NGX_Parameter_Sharpness, sharpness);

    NVSDK_NGX_Result res = NGX_VULKAN_EVALUATE_DLSS_EXT(params.commandBuffer, dlssHandle_, ngxParams_, &eval);
    if (NVSDK_NGX_FAILED(res)) {
        std::cerr << "[DLSS] NGX_VULKAN_EVALUATE_DLSS_EXT failed: " << toNarrow(GetNGXResultAsString(res))
                  << std::endl;
        return false;
    }
    return true;
}

// Must be called with g_dlssLifecycleMutex held.
void DlssBackend::destroyOnCurrentStack() {
    initialized_ = false;
    if (device_ != VK_NULL_HANDLE && vkDeviceWaitIdle != nullptr) {
        vkDeviceWaitIdle(device_);
    }
    if (dlssHandle_ != nullptr) {
        NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle_);
        dlssHandle_ = nullptr;
    }
    if (ngxParams_ != nullptr) {
        NVSDK_NGX_VULKAN_DestroyParameters(ngxParams_);
        ngxParams_ = nullptr;
    }
    graphicsQueue_ = VK_NULL_HANDLE;
    graphicsQueueFamily_ = 0;
    presetCode_ = 0;
    presetName_ = "Default";
    providerInfo_.clear();
    if (device_ != VK_NULL_HANDLE) {
        VkDevice dev = device_;
        device_ = VK_NULL_HANDLE;
        auto it = g_ngxDeviceRefCounts.find(dev);
        if (it != g_ngxDeviceRefCounts.end()) {
            if (it->second <= 1) {
                g_ngxDeviceRefCounts.erase(it);
                NVSDK_NGX_VULKAN_Shutdown1(dev);
            } else {
                --it->second;
            }
        }
    }
}

void DlssBackend::destroy() {
    std::lock_guard<std::mutex> lock(g_dlssLifecycleMutex);
    if (dlssHandle_ == nullptr && ngxParams_ == nullptr && device_ == VK_NULL_HANDLE) {
        return;
    }
    runOnLargeStack([this]() -> int {
        destroyOnCurrentStack();
        return 0;
    });
}

} // namespace vkmod::upscaler
