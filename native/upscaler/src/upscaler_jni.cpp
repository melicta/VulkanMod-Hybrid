#include "dlss_backend.hpp"
#include "fsr3_backend.hpp"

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
#include <vector>

namespace {

constexpr int32_t kMaxDimension = 16384;

std::mutex g_volkMutex;
bool g_volkInitialized = false;
bool g_volkReady = false;
VkInstance g_loadedInstance = VK_NULL_HANDLE;
VkDevice g_loadedDevice = VK_NULL_HANDLE;

void ensureVolkInit() {
    std::lock_guard<std::mutex> lock(g_volkMutex);
    if (!g_volkInitialized) {
        g_volkReady = (volkInitialize() == VK_SUCCESS);
        g_volkInitialized = true;
    }
}

void ensureInstanceLoaded(VkInstance instance) {
    std::lock_guard<std::mutex> lock(g_volkMutex);
    if (!g_volkInitialized) {
        g_volkReady = (volkInitialize() == VK_SUCCESS);
        g_volkInitialized = true;
    }
    if (g_volkReady && instance != VK_NULL_HANDLE && g_loadedInstance != instance) {
        volkLoadInstance(instance);
        g_loadedInstance = instance;
    }
}

void ensureDeviceLoaded(VkInstance instance, VkDevice device) {
    std::lock_guard<std::mutex> lock(g_volkMutex);
    if (!g_volkInitialized) {
        g_volkReady = (volkInitialize() == VK_SUCCESS);
        g_volkInitialized = true;
    }
    if (g_volkReady && instance != VK_NULL_HANDLE && g_loadedInstance != instance) {
        volkLoadInstance(instance);
        g_loadedInstance = instance;
    }
    if (g_volkReady && device != VK_NULL_HANDLE && g_loadedDevice != device) {
        volkLoadDevice(device);
        g_loadedDevice = device;
    }
}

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
    std::unique_ptr<vkmod::upscaler::DlssBackend> dlss;
    std::string info;
};

std::mutex g_contextMutex;
std::unordered_map<jlong, std::shared_ptr<UpscalerContext>> g_contexts;
std::atomic<jlong> g_nextHandle{1};

std::shared_ptr<UpscalerContext> findContext(jlong handle) {
    if (handle == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_contextMutex);
    auto it = g_contexts.find(handle);
    return it != g_contexts.end() ? it->second : nullptr;
}

jlong registerContext(std::shared_ptr<UpscalerContext> ctx) {
    const jlong handle = g_nextHandle.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_contextMutex);
    g_contexts[handle] = std::move(ctx);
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
        JNIEnv *env, jclass, jboolean wantDlss) {
    try {
        ensureVolkInit();
        std::vector<std::string> exts;
        if (wantDlss) {
            exts = vkmod::upscaler::DlssBackend::queryRequiredInstanceExtensions();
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
        JNIEnv *env, jclass, jlong vkInstanceHandle, jlong vkPhysicalDeviceHandle, jboolean wantDlss) {
    try {
        VkInstance instance = reinterpret_cast<VkInstance>(static_cast<uintptr_t>(vkInstanceHandle));
        VkPhysicalDevice physDevice = reinterpret_cast<VkPhysicalDevice>(static_cast<uintptr_t>(vkPhysicalDeviceHandle));
        ensureInstanceLoaded(instance);

        std::vector<std::string> exts;
        exts.emplace_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        if (wantDlss && instance != VK_NULL_HANDLE && physDevice != VK_NULL_HANDLE) {
            auto dlssExts = vkmod::upscaler::DlssBackend::queryRequiredDeviceExtensions(instance, physDevice);
            exts.insert(exts.end(), dlssExts.begin(), dlssExts.end());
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
        jstring dlssPreset) {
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
        ensureDeviceLoaded(instance, device);

        auto ctx = std::make_shared<UpscalerContext>();

        // requestedMode: 1 = FSR3, 2 = DLSS (falls back to FSR3 if NGX initialization fails)
        if (requestedMode == 2) {
            if (queue != VK_NULL_HANDLE && queueFamilyIndex >= 0) {
                vkmod::upscaler::DlssInitConfig cfg{};
                cfg.instance = instance;
                cfg.physicalDevice = physDevice;
                cfg.device = device;
                cfg.graphicsQueueFamily = static_cast<uint32_t>(queueFamilyIndex);
                cfg.graphicsQueue = queue;
                cfg.renderWidth = static_cast<uint32_t>(renderWidth);
                cfg.renderHeight = static_cast<uint32_t>(renderHeight);
                cfg.displayWidth = static_cast<uint32_t>(displayWidth);
                cfg.displayHeight = static_cast<uint32_t>(displayHeight);
                cfg.appDataDir = toStdString(env, appDataDir);
                cfg.dlssLibDir = toStdString(env, dlssLibDir);
                cfg.dlssPreset = toStdString(env, dlssPreset);
                if (env != nullptr && env->ExceptionCheck()) {
                    return 0L;
                }

                auto dlss = std::make_unique<vkmod::upscaler::DlssBackend>();
                if (dlss->init(cfg)) {
                    ctx->activeMode = 2;
                    ctx->info = dlss->providerInfo();
                    ctx->dlss = std::move(dlss);
                    return registerContext(std::move(ctx));
                }
                std::cerr << "[NativeUpscaler] DLSS init failed, falling back to FSR 3" << std::endl;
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
        auto ctx = findContext(handle);
        return env->NewStringUTF(ctx ? ctx->info.c_str() : "");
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

        if (ctx->activeMode == 2 && ctx->dlss) {
            return ctx->dlss->dispatch(p) ? JNI_TRUE : JNI_FALSE;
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
        if (ctx->activeMode == 2 && ctx->dlss) {
            return ctx->dlss->resize(
                    static_cast<uint32_t>(renderW),
                    static_cast<uint32_t>(renderH),
                    static_cast<uint32_t>(displayW),
                    static_cast<uint32_t>(displayH)) ? JNI_TRUE : JNI_FALSE;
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
            auto it = g_contexts.find(handle);
            if (it == g_contexts.end()) {
                return;
            }
            ctx = std::move(it->second);
            g_contexts.erase(it);
        }
        ctx.reset();
    } catch (const std::exception &e) {
        std::cerr << "[NativeUpscaler] nDestroyContext exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[NativeUpscaler] nDestroyContext unknown exception" << std::endl;
    }
}

} // extern "C"
