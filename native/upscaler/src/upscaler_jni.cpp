#include "dlss_plugin_api.h"
#include "fsr3_backend.hpp"
#include "upscaler_types.hpp"
#include "volk_loader_util.hpp"

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <filesystem>
#else
#  include <dlfcn.h>
#endif
#include <jni.h>
#include <volk.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr int32_t kMaxDimension = 16384;

using vkmod::upscaler::volk_util::ensureDeviceLoaded;
using vkmod::upscaler::volk_util::ensureInstanceLoaded;
using vkmod::upscaler::volk_util::ensureVolkInit;

std::string toStdString(JNIEnv *env, jstring str) {
    if (env == nullptr || str == nullptr || env->ExceptionCheck()) {
        return {};
    }
    const char *chars = env->GetStringUTFChars(str, nullptr);
    if (chars == nullptr || env->ExceptionCheck()) {
        if (chars != nullptr) {
            env->ReleaseStringUTFChars(str, chars);
        }
        return {};
    }
    std::string out(chars);
    env->ReleaseStringUTFChars(str, chars);
    return out;
}

jobjectArray toJavaStringArray(JNIEnv *env, const std::vector<std::string> &items) {
    if (env == nullptr || env->ExceptionCheck()) {
        return nullptr;
    }
    jclass strCls = env->FindClass("java/lang/String");
    if (strCls == nullptr || env->ExceptionCheck()) {
        return nullptr;
    }
    jobjectArray arr = env->NewObjectArray(static_cast<jsize>(items.size()), strCls, nullptr);
    if (arr == nullptr || env->ExceptionCheck()) {
        env->DeleteLocalRef(strCls);
        return nullptr;
    }
    for (size_t i = 0; i < items.size(); ++i) {
        jstring s = env->NewStringUTF(items[i].c_str());
        if (s == nullptr || env->ExceptionCheck()) {
            if (s != nullptr) {
                env->DeleteLocalRef(s);
            }
            env->DeleteLocalRef(strCls);
            return nullptr;
        }
        env->SetObjectArrayElement(arr, static_cast<jsize>(i), s);
        env->DeleteLocalRef(s);
        if (env->ExceptionCheck()) {
            env->DeleteLocalRef(strCls);
            return nullptr;
        }
    }
    env->DeleteLocalRef(strCls);
    return arr;
}

struct UpscalerContext {
    int activeMode = 0; // 1 = FSR3, 2 = DLSS
    std::unique_ptr<vkmod::upscaler::Fsr3Backend> fsr3;
    const VkmodDlssPluginApi *dlssApi = nullptr;
    VkmodDlssHandle dlssHandle = nullptr;
    std::string info;

    ~UpscalerContext() {
        if (dlssApi != nullptr && dlssHandle != nullptr) {
            dlssApi->destroy(dlssHandle);
            dlssHandle = nullptr;
        }
    }
};

std::mutex g_pluginMutex;
void *g_dlssSoHandle = nullptr;
const VkmodDlssPluginApi *g_dlssApi = nullptr;
std::unordered_set<std::string> g_failedPluginPaths;

#ifdef _WIN32
std::wstring toWideString(const std::string &utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int len = MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (len <= 0) {
        return {};
    }
    std::wstring wide(static_cast<size_t>(len), L'\0');
    const int written = MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), wide.data(), len);
    if (written <= 0) {
        return {};
    }
    return wide;
}

std::string formatWin32Error(DWORD err) {
    if (err == 0) {
        return "unknown error";
    }
    LPWSTR msgBuf = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD chars = FormatMessageW(
            flags, nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
            reinterpret_cast<LPWSTR>(&msgBuf), 0, nullptr);
    std::string out;
    if (chars > 0 && msgBuf != nullptr) {
        const int utf8Len = WideCharToMultiByte(
                CP_UTF8, 0, msgBuf, static_cast<int>(chars), nullptr, 0, nullptr, nullptr);
        if (utf8Len > 0) {
            out.resize(static_cast<size_t>(utf8Len));
            WideCharToMultiByte(
                    CP_UTF8, 0, msgBuf, static_cast<int>(chars), out.data(), utf8Len, nullptr, nullptr);
            while (!out.empty() && (out.back() == '\r' || out.back() == '\n' || out.back() == ' ')) {
                out.pop_back();
            }
        }
    }
    if (msgBuf != nullptr) {
        LocalFree(msgBuf);
    }
    if (out.empty()) {
        out = "Win32 error " + std::to_string(err);
    }
    return out;
}
#endif

bool isValidDlssPluginApi(const VkmodDlssPluginApi *api, const std::string &pluginPath) {
    if (api != nullptr &&
        api->abi_version == VKMOD_DLSS_PLUGIN_ABI_VERSION &&
        api->struct_size >= sizeof(VkmodDlssPluginApi) &&
        api->get_required_instance_exts != nullptr &&
        api->get_required_device_exts != nullptr &&
        api->create != nullptr &&
        api->resize != nullptr &&
        api->dispatch != nullptr &&
        api->destroy != nullptr &&
        api->get_info != nullptr) {
        return true;
    }
    std::cerr << "[NativeUpscaler] DLSS plugin '" << pluginPath
              << "' failed ABI validation (expected version=" << VKMOD_DLSS_PLUGIN_ABI_VERSION
              << ", min struct_size=" << sizeof(VkmodDlssPluginApi) << ")" << std::endl;
    return false;
}

const VkmodDlssPluginApi *loadDlssPlugin(const std::string &pluginPath) {
    if (pluginPath.empty()) {
        return nullptr;
    }
#ifdef _WIN32
    const std::wstring widePath = toWideString(pluginPath);
    if (widePath.empty() || !std::filesystem::path(widePath).is_absolute()) {
        std::cerr << "[NativeUpscaler] Refusing non-absolute DLSS plugin path: " << pluginPath << std::endl;
        return nullptr;
    }
#else
    if (pluginPath[0] != '/') {
        std::cerr << "[NativeUpscaler] Refusing non-absolute DLSS plugin path: " << pluginPath << std::endl;
        return nullptr;
    }
#endif

    std::lock_guard<std::mutex> lock(g_pluginMutex);
    if (g_dlssApi != nullptr) {
        return g_dlssApi;
    }
    if (g_failedPluginPaths.count(pluginPath) != 0) {
        return nullptr;
    }

#ifdef _WIN32
    HMODULE handle = LoadLibraryExW(widePath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (handle == nullptr) {
        const DWORD firstErr = GetLastError();
        handle = LoadLibraryW(widePath.c_str());
        if (handle == nullptr) {
            const DWORD err = GetLastError();
            std::cerr << "[NativeUpscaler] LoadLibraryExW/LoadLibraryW failed for DLSS plugin '" << pluginPath
                      << "': " << formatWin32Error(err != 0 ? err : firstErr) << std::endl;
            g_failedPluginPaths.insert(pluginPath);
            return nullptr;
        }
    }

    FARPROC sym = GetProcAddress(handle, "vkmod_dlss_get_api");
    if (sym == nullptr) {
        const DWORD err = GetLastError();
        std::cerr << "[NativeUpscaler] Missing vkmod_dlss_get_api in DLSS plugin '" << pluginPath
                  << "': " << formatWin32Error(err) << std::endl;
        FreeLibrary(handle);
        g_failedPluginPaths.insert(pluginPath);
        return nullptr;
    }

    auto getApi = reinterpret_cast<VkmodDlssGetApiFn>(reinterpret_cast<void (*)(void)>(sym));
    const VkmodDlssPluginApi *api = getApi(VKMOD_DLSS_PLUGIN_ABI_VERSION);
    if (!isValidDlssPluginApi(api, pluginPath)) {
        FreeLibrary(handle);
        g_failedPluginPaths.insert(pluginPath);
        return nullptr;
    }

    // Intentionally keep the plugin handle open for process lifetime (never FreeLibrary while NGX may exist).
    g_dlssSoHandle = reinterpret_cast<void *>(handle);
#else
    void *handle = dlopen(pluginPath.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (handle == nullptr) {
        const char *err = dlerror();
        std::cerr << "[NativeUpscaler] dlopen failed for DLSS plugin '" << pluginPath
                  << "': " << (err != nullptr ? err : "unknown error") << std::endl;
        g_failedPluginPaths.insert(pluginPath);
        return nullptr;
    }

    dlerror(); // Clear any stale error
    void *sym = dlsym(handle, "vkmod_dlss_get_api");
    const char *symErr = dlerror();
    if (sym == nullptr || symErr != nullptr) {
        std::cerr << "[NativeUpscaler] Missing vkmod_dlss_get_api in DLSS plugin '" << pluginPath
                  << "': " << (symErr != nullptr ? symErr : "null symbol") << std::endl;
        dlclose(handle);
        g_failedPluginPaths.insert(pluginPath);
        return nullptr;
    }

    auto getApi = reinterpret_cast<VkmodDlssGetApiFn>(sym);
    const VkmodDlssPluginApi *api = getApi(VKMOD_DLSS_PLUGIN_ABI_VERSION);
    if (!isValidDlssPluginApi(api, pluginPath)) {
        dlclose(handle);
        g_failedPluginPaths.insert(pluginPath);
        return nullptr;
    }

    // Intentionally keep the plugin handle open for process lifetime (never dlclose while NGX may exist).
    g_dlssSoHandle = handle;
#endif
    g_dlssApi = api;
    std::cout << "[NativeUpscaler] Loaded DLSS plugin from " << pluginPath << std::endl;
    return g_dlssApi;
}

void emitExtensionName(const char *extName, void *user) {
    if (extName != nullptr && extName[0] != '\0' && user != nullptr) {
        static_cast<std::vector<std::string> *>(user)->emplace_back(extName);
    }
}

std::mutex g_contextMutex;
// Intentionally heap-allocated for process lifetime so __cxa_finalize never destroys
// UpscalerContext / calls vkDeviceWaitIdle against an already-destroyed VkDevice.
auto *g_contexts = new std::unordered_map<jlong, std::shared_ptr<UpscalerContext>>();
std::atomic<jlong> g_nextHandle{1};

std::shared_ptr<UpscalerContext> findContext(jlong handle) {
    if (handle == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_contextMutex);
    auto it = g_contexts->find(handle);
    return it != g_contexts->end() ? it->second : nullptr;
}

jlong registerContext(std::shared_ptr<UpscalerContext> ctx) {
    const jlong handle = g_nextHandle.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_contextMutex);
    (*g_contexts)[handle] = std::move(ctx);
    return handle;
}

bool validDimensions(jint renderW, jint renderH, jint displayW, jint displayH) {
    return renderW > 0 && renderH > 0 && displayW > 0 && displayH > 0 &&
           renderW <= kMaxDimension && renderH <= kMaxDimension &&
           displayW <= kMaxDimension && displayH <= kMaxDimension;
}

} // namespace

extern "C" {

JNIEXPORT jobjectArray JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetRequiredInstanceExtensions(
        JNIEnv *env, jclass, jboolean wantDlss, jstring dlssPluginPath) {
    try {
        if (!ensureVolkInit()) {
            std::cerr << "[NativeUpscaler] volkInitialize failed" << std::endl;
            return nullptr;
        }
        std::vector<std::string> exts;
        if (wantDlss) {
            std::string pluginPath = toStdString(env, dlssPluginPath);
            if (env != nullptr && env->ExceptionCheck()) {
                return nullptr;
            }
            if (const VkmodDlssPluginApi *api = loadDlssPlugin(pluginPath)) {
                api->get_required_instance_exts(&emitExtensionName, &exts);
            }
        }
        return toJavaStringArray(env, exts);
    } catch (const std::exception &e) {
        std::cerr << "[NativeUpscaler] nGetRequiredInstanceExtensions exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[NativeUpscaler] nGetRequiredInstanceExtensions unknown exception" << std::endl;
    }
    return nullptr;
}

JNIEXPORT jobjectArray JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetRequiredDeviceExtensions(
        JNIEnv *env,
        jclass,
        jlong vkInstanceHandle,
        jlong vkPhysicalDeviceHandle,
        jboolean wantDlss,
        jstring dlssPluginPath) {
    try {
        VkInstance instance = reinterpret_cast<VkInstance>(static_cast<uintptr_t>(vkInstanceHandle));
        VkPhysicalDevice physDevice = reinterpret_cast<VkPhysicalDevice>(static_cast<uintptr_t>(vkPhysicalDeviceHandle));
        if (!ensureInstanceLoaded(instance)) {
            std::cerr << "[NativeUpscaler] Failed to load Vulkan instance via volk" << std::endl;
            return nullptr;
        }

        std::vector<std::string> exts;
        exts.emplace_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        if (wantDlss && instance != VK_NULL_HANDLE && physDevice != VK_NULL_HANDLE) {
            std::string pluginPath = toStdString(env, dlssPluginPath);
            if (env != nullptr && env->ExceptionCheck()) {
                return nullptr;
            }
            if (const VkmodDlssPluginApi *api = loadDlssPlugin(pluginPath)) {
                api->get_required_device_exts(instance, physDevice, &emitExtensionName, &exts);
            }
        }
        return toJavaStringArray(env, exts);
    } catch (const std::exception &e) {
        std::cerr << "[NativeUpscaler] nGetRequiredDeviceExtensions exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[NativeUpscaler] nGetRequiredDeviceExtensions unknown exception" << std::endl;
    }
    return nullptr;
}

JNIEXPORT jlong JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nCreateContext(
        JNIEnv *env,
        jclass,
        jint requestedMode,
        jlong vkInstanceHandle,
        jlong vkPhysicalDeviceHandle,
        jlong vkDeviceHandle,
        jint queueFamilyIndex,
        jlong vkQueueHandle,
        jint renderWidth,
        jint renderHeight,
        jint displayWidth,
        jint displayHeight,
        jstring appDataDir,
        jstring dlssLibDir,
        jstring dlssPreset,
        jstring dlssPluginPath,
        jboolean enableNgxLogging) {
    try {
        if (requestedMode != 1 && requestedMode != 2) {
            std::cerr << "[NativeUpscaler] Invalid requestedMode: " << requestedMode << std::endl;
            return 0L;
        }
        if (!validDimensions(renderWidth, renderHeight, displayWidth, displayHeight)) {
            std::cerr << "[NativeUpscaler] Invalid dimensions: render=" << renderWidth << "x" << renderHeight
                      << ", display=" << displayWidth << "x" << displayHeight << std::endl;
            return 0L;
        }

        VkInstance instance = reinterpret_cast<VkInstance>(static_cast<uintptr_t>(vkInstanceHandle));
        VkPhysicalDevice physDevice = reinterpret_cast<VkPhysicalDevice>(static_cast<uintptr_t>(vkPhysicalDeviceHandle));
        VkDevice device = reinterpret_cast<VkDevice>(static_cast<uintptr_t>(vkDeviceHandle));
        VkQueue queue = reinterpret_cast<VkQueue>(static_cast<uintptr_t>(vkQueueHandle));
        if (instance == VK_NULL_HANDLE || physDevice == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
            std::cerr << "[NativeUpscaler] Null Vulkan handle in nCreateContext" << std::endl;
            return 0L;
        }
        if (!ensureDeviceLoaded(instance, device)) {
            std::cerr << "[NativeUpscaler] Failed to load Vulkan device via volk" << std::endl;
            return 0L;
        }

        auto ctx = std::make_shared<UpscalerContext>();

        // requestedMode: 1 = FSR3, 2 = DLSS via optional external plugin (falls back to FSR3 if unavailable)
        if (requestedMode == 2) {
            if (queue != VK_NULL_HANDLE && queueFamilyIndex >= 0) {
                std::string appDataStr = toStdString(env, appDataDir);
                std::string dlssLibStr = toStdString(env, dlssLibDir);
                std::string dlssPresetStr = toStdString(env, dlssPreset);
                std::string pluginPathStr = toStdString(env, dlssPluginPath);
                if (env != nullptr && env->ExceptionCheck()) {
                    return 0L;
                }

                if (const VkmodDlssPluginApi *api = loadDlssPlugin(pluginPathStr)) {
                    VkmodDlssCreateDesc desc{};
                    desc.struct_size = sizeof(VkmodDlssCreateDesc);
                    desc.instance = instance;
                    desc.physical_device = physDevice;
                    desc.device = device;
                    desc.graphics_queue_family = static_cast<uint32_t>(queueFamilyIndex);
                    desc.graphics_queue = queue;
                    desc.render_width = static_cast<uint32_t>(renderWidth);
                    desc.render_height = static_cast<uint32_t>(renderHeight);
                    desc.display_width = static_cast<uint32_t>(displayWidth);
                    desc.display_height = static_cast<uint32_t>(displayHeight);
                    desc.dlss_preset = dlssPresetStr.c_str();
                    desc.app_data_dir = appDataStr.c_str();
                    desc.dlss_lib_dir = dlssLibStr.c_str();
                    desc.enable_ngx_logging = (enableNgxLogging == JNI_TRUE) ? 1u : 0u;

                    char infoBuf[256]{};
                    VkmodDlssHandle dlssHandle = api->create(&desc, infoBuf, sizeof(infoBuf));
                    if (dlssHandle != nullptr) {
                        infoBuf[sizeof(infoBuf) - 1] = '\0';
                        ctx->activeMode = 2;
                        ctx->dlssApi = api;
                        ctx->dlssHandle = dlssHandle;
                        ctx->info = infoBuf;
                        return registerContext(std::move(ctx));
                    }
                    std::cerr << "[NativeUpscaler] DLSS plugin create failed, falling back to FSR 3" << std::endl;
                } else {
                    std::cerr << "[NativeUpscaler] DLSS plugin unavailable, falling back to FSR 3" << std::endl;
                }
            } else {
                std::cerr << "[NativeUpscaler] Invalid queue/family for DLSS, falling back to FSR 3" << std::endl;
            }
        }

        vkmod::upscaler::Fsr3InitConfig fsrCfg{};
        fsrCfg.instance = instance;
        fsrCfg.physicalDevice = physDevice;
        fsrCfg.device = device;
        fsrCfg.renderWidth = static_cast<uint32_t>(renderWidth);
        fsrCfg.renderHeight = static_cast<uint32_t>(renderHeight);
        fsrCfg.displayWidth = static_cast<uint32_t>(displayWidth);
        fsrCfg.displayHeight = static_cast<uint32_t>(displayHeight);

        auto fsr3 = std::make_unique<vkmod::upscaler::Fsr3Backend>();
        if (fsr3->init(fsrCfg)) {
            ctx->activeMode = 1;
            ctx->info = fsr3->providerInfo();
            ctx->fsr3 = std::move(fsr3);
            return registerContext(std::move(ctx));
        }
    } catch (const std::exception &e) {
        std::cerr << "[NativeUpscaler] nCreateContext exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[NativeUpscaler] nCreateContext unknown exception" << std::endl;
    }
    return 0L;
}

JNIEXPORT jint JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetActiveMode(JNIEnv *, jclass, jlong handle) {
    try {
        auto ctx = findContext(handle);
        return ctx ? static_cast<jint>(ctx->activeMode) : 0;
    } catch (...) {
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetActiveInfo(JNIEnv *env, jclass, jlong handle) {
    try {
        if (env == nullptr || env->ExceptionCheck()) {
            return nullptr;
        }
        std::string infoCopy;
        {
            std::lock_guard<std::mutex> lock(g_contextMutex);
            auto it = g_contexts->find(handle);
            if (it != g_contexts->end() && it->second) {
                infoCopy = it->second->info;
            }
        }
        return env->NewStringUTF(infoCopy.c_str());
    } catch (...) {
        return nullptr;
    }
}

JNIEXPORT jboolean JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nDispatch(
        JNIEnv *,
        jclass,
        jlong handle,
        jlong vkCommandBufferHandle,
        jlong colorImageHandle,
        jlong colorViewHandle,
        jint colorFormat,
        jlong depthImageHandle,
        jlong depthViewHandle,
        jint depthFormat,
        jlong mvImageHandle,
        jlong mvViewHandle,
        jint mvFormat,
        jlong outImageHandle,
        jlong outViewHandle,
        jint outFormat,
        jint renderWidth,
        jint renderHeight,
        jint displayWidth,
        jint displayHeight,
        jfloat jitterX,
        jfloat jitterY,
        jfloat mvScaleX,
        jfloat mvScaleY,
        jfloat sharpness,
        jfloat frameTimeMs,
        jfloat preExposure,
        jfloat cameraNear,
        jfloat cameraFar,
        jfloat fovVerticalRad,
        jboolean reset,
        jlong reactiveImageHandle,
        jlong reactiveViewHandle,
        jint reactiveFormat) {
    try {
        auto ctx = findContext(handle);
        if (!ctx) {
            return JNI_FALSE;
        }
        if (!validDimensions(renderWidth, renderHeight, displayWidth, displayHeight)) {
            return JNI_FALSE;
        }
        if (colorFormat == VK_FORMAT_UNDEFINED || depthFormat == VK_FORMAT_UNDEFINED ||
            mvFormat == VK_FORMAT_UNDEFINED || outFormat == VK_FORMAT_UNDEFINED) {
            return JNI_FALSE;
        }
        if (!std::isfinite(jitterX) || !std::isfinite(jitterY) ||
            !std::isfinite(mvScaleX) || !std::isfinite(mvScaleY) ||
            !std::isfinite(sharpness) || !std::isfinite(frameTimeMs) ||
            !std::isfinite(preExposure) || !std::isfinite(cameraNear) ||
            !std::isfinite(cameraFar) || !std::isfinite(fovVerticalRad)) {
            return JNI_FALSE;
        }

        vkmod::upscaler::UpscaleDispatchParams p{};
        p.commandBuffer = reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(vkCommandBufferHandle));
        p.colorImage = reinterpret_cast<VkImage>(static_cast<uintptr_t>(colorImageHandle));
        p.colorView = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(colorViewHandle));
        p.colorFormat = static_cast<VkFormat>(colorFormat);
        p.depthImage = reinterpret_cast<VkImage>(static_cast<uintptr_t>(depthImageHandle));
        p.depthView = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(depthViewHandle));
        p.depthFormat = static_cast<VkFormat>(depthFormat);
        p.mvImage = reinterpret_cast<VkImage>(static_cast<uintptr_t>(mvImageHandle));
        p.mvView = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(mvViewHandle));
        p.mvFormat = static_cast<VkFormat>(mvFormat);
        p.outImage = reinterpret_cast<VkImage>(static_cast<uintptr_t>(outImageHandle));
        p.outView = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(outViewHandle));
        p.outFormat = static_cast<VkFormat>(outFormat);
        p.reactiveImage = reinterpret_cast<VkImage>(static_cast<uintptr_t>(reactiveImageHandle));
        p.reactiveView = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(reactiveViewHandle));
        p.reactiveFormat = static_cast<VkFormat>(reactiveFormat);

        if (p.commandBuffer == VK_NULL_HANDLE ||
            p.colorImage == VK_NULL_HANDLE || p.depthImage == VK_NULL_HANDLE ||
            p.mvImage == VK_NULL_HANDLE || p.outImage == VK_NULL_HANDLE) {
            return JNI_FALSE;
        }
        if (ctx->activeMode == 2 &&
            (p.colorView == VK_NULL_HANDLE || p.depthView == VK_NULL_HANDLE ||
             p.mvView == VK_NULL_HANDLE || p.outView == VK_NULL_HANDLE)) {
            return JNI_FALSE;
        }

        p.renderWidth = static_cast<uint32_t>(renderWidth);
        p.renderHeight = static_cast<uint32_t>(renderHeight);
        p.displayWidth = static_cast<uint32_t>(displayWidth);
        p.displayHeight = static_cast<uint32_t>(displayHeight);
        p.jitterX = jitterX;
        p.jitterY = jitterY;
        p.mvScaleX = mvScaleX;
        p.mvScaleY = mvScaleY;
        p.sharpness = std::clamp(sharpness, 0.0f, 1.0f);
        p.frameTimeMs = std::clamp(frameTimeMs, 1.0f, 1000.0f);
        p.preExposure = std::max(0.001f, preExposure);
        p.cameraNear = std::max(0.001f, cameraNear);
        p.cameraFar = std::max(p.cameraNear + 1.0f, cameraFar);
        p.fovVerticalRad = std::clamp(fovVerticalRad, 0.05f, 3.09f);
        p.reset = (reset == JNI_TRUE);

        if (ctx->activeMode == 2 && ctx->dlssApi != nullptr && ctx->dlssHandle != nullptr) {
            VkmodDlssDispatchDesc desc{};
            desc.struct_size = sizeof(VkmodDlssDispatchDesc);
            desc.cmd = p.commandBuffer;
            desc.color_in = p.colorImage;
            desc.color_in_view = p.colorView;
            desc.color_in_format = p.colorFormat;
            desc.color_out = p.outImage;
            desc.color_out_view = p.outView;
            desc.color_out_format = p.outFormat;
            desc.depth_in = p.depthImage;
            desc.depth_in_view = p.depthView;
            desc.depth_in_format = p.depthFormat;
            desc.motion_in = p.mvImage;
            desc.motion_in_view = p.mvView;
            desc.motion_in_format = p.mvFormat;
            desc.render_width = p.renderWidth;
            desc.render_height = p.renderHeight;
            desc.display_width = p.displayWidth;
            desc.display_height = p.displayHeight;
            desc.jitter_x = p.jitterX;
            desc.jitter_y = p.jitterY;
            desc.mv_scale_x = p.mvScaleX;
            desc.mv_scale_y = p.mvScaleY;
            desc.sharpness = p.sharpness;
            desc.frame_time_ms = p.frameTimeMs;
            desc.pre_exposure = p.preExposure;
            desc.reset = p.reset ? 1u : 0u;
            desc.reactive_in = p.reactiveImage;
            desc.reactive_in_view = p.reactiveView;
            desc.reactive_in_format = p.reactiveFormat;
            return ctx->dlssApi->dispatch(ctx->dlssHandle, &desc) != 0 ? JNI_TRUE : JNI_FALSE;
        }
        if (ctx->activeMode == 1 && ctx->fsr3) {
            return ctx->fsr3->dispatch(p) ? JNI_TRUE : JNI_FALSE;
        }
    } catch (const std::exception &e) {
        std::cerr << "[NativeUpscaler] nDispatch exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[NativeUpscaler] nDispatch unknown exception" << std::endl;
    }
    return JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nResizeContext(
        JNIEnv *, jclass, jlong handle, jint renderW, jint renderH, jint displayW, jint displayH) {
    try {
        if (!validDimensions(renderW, renderH, displayW, displayH)) {
            return JNI_FALSE;
        }
        auto ctx = findContext(handle);
        if (!ctx) {
            return JNI_FALSE;
        }
        if (ctx->activeMode == 2 && ctx->dlssApi != nullptr && ctx->dlssHandle != nullptr) {
            int ok = ctx->dlssApi->resize(
                    ctx->dlssHandle,
                    static_cast<uint32_t>(renderW),
                    static_cast<uint32_t>(renderH),
                    static_cast<uint32_t>(displayW),
                    static_cast<uint32_t>(displayH));
            if (ok != 0) {
                char infoBuf[256]{};
                ctx->dlssApi->get_info(ctx->dlssHandle, infoBuf, sizeof(infoBuf));
                infoBuf[sizeof(infoBuf) - 1] = '\0';
                if (infoBuf[0] != '\0') {
                    std::lock_guard<std::mutex> lock(g_contextMutex);
                    ctx->info = infoBuf;
                }
                return JNI_TRUE;
            }
            return JNI_FALSE;
        }
        if (ctx->activeMode == 1 && ctx->fsr3) {
            return ctx->fsr3->resize(
                    static_cast<uint32_t>(renderW),
                    static_cast<uint32_t>(renderH),
                    static_cast<uint32_t>(displayW),
                    static_cast<uint32_t>(displayH)) ? JNI_TRUE : JNI_FALSE;
        }
    } catch (const std::exception &e) {
        std::cerr << "[NativeUpscaler] nResizeContext exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[NativeUpscaler] nResizeContext unknown exception" << std::endl;
    }
    return JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nDestroyContext(JNIEnv *, jclass, jlong handle) {
    try {
        if (handle == 0) {
            return;
        }
        std::shared_ptr<UpscalerContext> ctx;
        {
            std::lock_guard<std::mutex> lock(g_contextMutex);
            auto it = g_contexts->find(handle);
            if (it == g_contexts->end()) {
                return;
            }
            ctx = std::move(it->second);
            g_contexts->erase(it);
        }
        ctx.reset();
    } catch (const std::exception &e) {
        std::cerr << "[NativeUpscaler] nDestroyContext exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[NativeUpscaler] nDestroyContext unknown exception" << std::endl;
    }
}

} // extern "C"
