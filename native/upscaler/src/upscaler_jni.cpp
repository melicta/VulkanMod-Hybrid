#include "dlss_backend.hpp"
#include "fsr3_backend.hpp"

#include <jni.h>
#include <volk.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

std::once_flag g_volkInitOnce;
bool g_volkReady = false;
VkInstance g_loadedInstance = VK_NULL_HANDLE;
VkDevice g_loadedDevice = VK_NULL_HANDLE;

void ensureVolkInit() {
    std::call_once(g_volkInitOnce, []() {
        g_volkReady = (volkInitialize() == VK_SUCCESS);
    });
}

void ensureInstanceLoaded(VkInstance instance) {
    ensureVolkInit();
    if (g_volkReady && instance != VK_NULL_HANDLE && g_loadedInstance != instance) {
        volkLoadInstance(instance);
        g_loadedInstance = instance;
    }
}

void ensureDeviceLoaded(VkInstance instance, VkDevice device) {
    ensureInstanceLoaded(instance);
    if (g_volkReady && device != VK_NULL_HANDLE && g_loadedDevice != device) {
        volkLoadDevice(device);
        g_loadedDevice = device;
    }
}

std::string toStdString(JNIEnv *env, jstring str) {
    if (str == nullptr) {
        return {};
    }
    const char *chars = env->GetStringUTFChars(str, nullptr);
    std::string out = chars != nullptr ? chars : "";
    if (chars != nullptr) {
        env->ReleaseStringUTFChars(str, chars);
    }
    return out;
}

jobjectArray toJavaStringArray(JNIEnv *env, const std::vector<std::string> &items) {
    jclass strCls = env->FindClass("java/lang/String");
    jobjectArray arr = env->NewObjectArray(static_cast<jsize>(items.size()), strCls, nullptr);
    for (size_t i = 0; i < items.size(); ++i) {
        jstring s = env->NewStringUTF(items[i].c_str());
        env->SetObjectArrayElement(arr, static_cast<jsize>(i), s);
        env->DeleteLocalRef(s);
    }
    return arr;
}

struct UpscalerContext {
    int activeMode = 0; // 1 = FSR3, 2 = DLSS
    std::unique_ptr<vkmod::upscaler::Fsr3Backend> fsr3;
    std::unique_ptr<vkmod::upscaler::DlssBackend> dlss;
    std::string info;
};

} // namespace

extern "C" {

JNIEXPORT jobjectArray JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetRequiredInstanceExtensions(
        JNIEnv *env, jclass, jboolean wantDlss) {
    ensureVolkInit();
    std::vector<std::string> exts;
    if (wantDlss) {
        exts = vkmod::upscaler::DlssBackend::queryRequiredInstanceExtensions();
    }
    return toJavaStringArray(env, exts);
}

JNIEXPORT jobjectArray JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetRequiredDeviceExtensions(
        JNIEnv *env, jclass, jlong vkInstanceHandle, jlong vkPhysicalDeviceHandle, jboolean wantDlss) {
    VkInstance instance = reinterpret_cast<VkInstance>(static_cast<uintptr_t>(vkInstanceHandle));
    VkPhysicalDevice physDevice = reinterpret_cast<VkPhysicalDevice>(static_cast<uintptr_t>(vkPhysicalDeviceHandle));
    ensureInstanceLoaded(instance);

    std::vector<std::string> exts;
    exts.emplace_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    if (wantDlss) {
        auto dlssExts = vkmod::upscaler::DlssBackend::queryRequiredDeviceExtensions(instance, physDevice);
        exts.insert(exts.end(), dlssExts.begin(), dlssExts.end());
    }
    return toJavaStringArray(env, exts);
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
    VkInstance instance = reinterpret_cast<VkInstance>(static_cast<uintptr_t>(vkInstanceHandle));
    VkPhysicalDevice physDevice = reinterpret_cast<VkPhysicalDevice>(static_cast<uintptr_t>(vkPhysicalDeviceHandle));
    VkDevice device = reinterpret_cast<VkDevice>(static_cast<uintptr_t>(vkDeviceHandle));
    VkQueue queue = reinterpret_cast<VkQueue>(static_cast<uintptr_t>(vkQueueHandle));
    ensureDeviceLoaded(instance, device);

    auto ctx = std::make_unique<UpscalerContext>();

    // requestedMode: 1 = FSR3, 2 = DLSS (falls back to FSR3 if NGX initialization fails)
    if (requestedMode == 2) {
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

        auto dlss = std::make_unique<vkmod::upscaler::DlssBackend>();
        if (dlss->init(cfg)) {
            ctx->activeMode = 2;
            ctx->info = dlss->providerInfo();
            ctx->dlss = std::move(dlss);
            return static_cast<jlong>(reinterpret_cast<uintptr_t>(ctx.release()));
        }
        std::cerr << "[NativeUpscaler] DLSS init failed, falling back to FSR 3" << std::endl;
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
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(ctx.release()));
    }

    return 0L;
}

JNIEXPORT jint JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetActiveMode(JNIEnv *, jclass, jlong handle) {
    auto *ctx = reinterpret_cast<UpscalerContext *>(static_cast<uintptr_t>(handle));
    return ctx != nullptr ? static_cast<jint>(ctx->activeMode) : 0;
}

JNIEXPORT jstring JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetActiveInfo(JNIEnv *env, jclass, jlong handle) {
    auto *ctx = reinterpret_cast<UpscalerContext *>(static_cast<uintptr_t>(handle));
    return env->NewStringUTF(ctx != nullptr ? ctx->info.c_str() : "");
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
        jboolean reset) {
    auto *ctx = reinterpret_cast<UpscalerContext *>(static_cast<uintptr_t>(handle));
    if (ctx == nullptr) {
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
    p.renderWidth = static_cast<uint32_t>(renderWidth);
    p.renderHeight = static_cast<uint32_t>(renderHeight);
    p.displayWidth = static_cast<uint32_t>(displayWidth);
    p.displayHeight = static_cast<uint32_t>(displayHeight);
    p.jitterX = jitterX;
    p.jitterY = jitterY;
    p.mvScaleX = mvScaleX;
    p.mvScaleY = mvScaleY;
    p.sharpness = sharpness;
    p.frameTimeMs = frameTimeMs;
    p.preExposure = preExposure;
    p.cameraNear = cameraNear;
    p.cameraFar = cameraFar;
    p.fovVerticalRad = fovVerticalRad;
    p.reset = (reset == JNI_TRUE);

    if (ctx->activeMode == 2 && ctx->dlss) {
        return ctx->dlss->dispatch(p) ? JNI_TRUE : JNI_FALSE;
    }
    if (ctx->activeMode == 1 && ctx->fsr3) {
        return ctx->fsr3->dispatch(p) ? JNI_TRUE : JNI_FALSE;
    }
    return JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nDestroyContext(JNIEnv *, jclass, jlong handle) {
    auto *ctx = reinterpret_cast<UpscalerContext *>(static_cast<uintptr_t>(handle));
    if (ctx != nullptr) {
        delete ctx;
    }
}

} // extern "C"
