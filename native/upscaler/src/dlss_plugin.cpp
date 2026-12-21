#include "dlss_backend.hpp"
#include "dlss_plugin_api.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

std::mutex g_pluginVolkMutex;
bool g_volkInitialized = false;
bool g_volkReady = false;
VkInstance g_loadedInstance = VK_NULL_HANDLE;
VkDevice g_loadedDevice = VK_NULL_HANDLE;

void ensureVolkInit() {
    std::lock_guard<std::mutex> lock(g_pluginVolkMutex);
    if (!g_volkInitialized) {
        g_volkReady = (volkInitialize() == VK_SUCCESS);
        g_volkInitialized = true;
    }
}

void ensureInstanceLoaded(VkInstance instance) {
    std::lock_guard<std::mutex> lock(g_pluginVolkMutex);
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
    std::lock_guard<std::mutex> lock(g_pluginVolkMutex);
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

void copyInfoString(const std::string &src, char *outInfo, size_t infoCap) {
    if (outInfo == nullptr || infoCap == 0) {
        return;
    }
    const size_t n = std::min(src.size(), infoCap - 1);
    if (n > 0) {
        std::memcpy(outInfo, src.data(), n);
    }
    outInfo[n] = '\0';
}

void pluginGetRequiredInstanceExts(VkmodDlssExtEmitFn emit, void *user) {
    if (emit == nullptr) {
        return;
    }
    try {
        ensureVolkInit();
        std::vector<std::string> exts = vkmod::upscaler::DlssBackend::queryRequiredInstanceExtensions();
        for (const auto &ext : exts) {
            emit(ext.c_str(), user);
        }
    } catch (const std::exception &e) {
        std::cerr << "[DLSS Plugin] get_required_instance_exts exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[DLSS Plugin] get_required_instance_exts unknown exception" << std::endl;
    }
}

void pluginGetRequiredDeviceExts(
        VkInstance instance, VkPhysicalDevice physicalDevice, VkmodDlssExtEmitFn emit, void *user) {
    if (emit == nullptr || instance == VK_NULL_HANDLE || physicalDevice == VK_NULL_HANDLE) {
        return;
    }
    try {
        ensureInstanceLoaded(instance);
        std::vector<std::string> exts =
                vkmod::upscaler::DlssBackend::queryRequiredDeviceExtensions(instance, physicalDevice);
        for (const auto &ext : exts) {
            emit(ext.c_str(), user);
        }
    } catch (const std::exception &e) {
        std::cerr << "[DLSS Plugin] get_required_device_exts exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[DLSS Plugin] get_required_device_exts unknown exception" << std::endl;
    }
}

VkmodDlssHandle pluginCreate(const VkmodDlssCreateDesc *desc, char *outInfo, size_t infoCap) {
    if (outInfo != nullptr && infoCap > 0) {
        outInfo[0] = '\0';
    }
    if (desc == nullptr) {
        return nullptr;
    }
    try {
        ensureDeviceLoaded(desc->instance, desc->device);

        vkmod::upscaler::DlssInitConfig cfg{};
        cfg.instance = desc->instance;
        cfg.physicalDevice = desc->physical_device;
        cfg.device = desc->device;
        cfg.graphicsQueueFamily = desc->graphics_queue_family;
        cfg.graphicsQueue = desc->graphics_queue;
        cfg.renderWidth = desc->render_width;
        cfg.renderHeight = desc->render_height;
        cfg.displayWidth = desc->display_width;
        cfg.displayHeight = desc->display_height;
        cfg.dlssPreset = desc->dlss_preset != nullptr ? desc->dlss_preset : "";
        cfg.appDataDir = desc->app_data_dir != nullptr ? desc->app_data_dir : "";
        cfg.dlssLibDir = desc->dlss_lib_dir != nullptr ? desc->dlss_lib_dir : "";
        cfg.enableNgxLogging = (desc->enable_ngx_logging != 0u);

        auto backend = std::make_unique<vkmod::upscaler::DlssBackend>();
        if (!backend->init(cfg)) {
            return nullptr;
        }
        copyInfoString(backend->providerInfo(), outInfo, infoCap);
        return static_cast<VkmodDlssHandle>(backend.release());
    } catch (const std::exception &e) {
        std::cerr << "[DLSS Plugin] create exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[DLSS Plugin] create unknown exception" << std::endl;
    }
    return nullptr;
}

int pluginResize(
        VkmodDlssHandle handle,
        uint32_t renderWidth,
        uint32_t renderHeight,
        uint32_t displayWidth,
        uint32_t displayHeight) {
    if (handle == nullptr) {
        return 0;
    }
    try {
        auto *backend = static_cast<vkmod::upscaler::DlssBackend *>(handle);
        return backend->resize(renderWidth, renderHeight, displayWidth, displayHeight) ? 1 : 0;
    } catch (const std::exception &e) {
        std::cerr << "[DLSS Plugin] resize exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[DLSS Plugin] resize unknown exception" << std::endl;
    }
    return 0;
}

int pluginDispatch(VkmodDlssHandle handle, const VkmodDlssDispatchDesc *desc) {
    if (handle == nullptr || desc == nullptr) {
        return 0;
    }
    try {
        auto *backend = static_cast<vkmod::upscaler::DlssBackend *>(handle);
        vkmod::upscaler::UpscaleDispatchParams p{};
        p.commandBuffer = desc->cmd;
        p.colorImage = desc->color_in;
        p.colorView = desc->color_in_view;
        p.colorFormat = desc->color_in_format;
        p.outImage = desc->color_out;
        p.outView = desc->color_out_view;
        p.outFormat = desc->color_out_format;
        p.depthImage = desc->depth_in;
        p.depthView = desc->depth_in_view;
        p.depthFormat = desc->depth_in_format;
        p.mvImage = desc->motion_in;
        p.mvView = desc->motion_in_view;
        p.mvFormat = desc->motion_in_format;
        p.renderWidth = desc->render_width;
        p.renderHeight = desc->render_height;
        p.displayWidth = desc->display_width;
        p.displayHeight = desc->display_height;
        p.jitterX = desc->jitter_x;
        p.jitterY = desc->jitter_y;
        p.mvScaleX = desc->mv_scale_x;
        p.mvScaleY = desc->mv_scale_y;
        p.sharpness = desc->sharpness;
        p.frameTimeMs = desc->frame_time_ms;
        p.preExposure = desc->pre_exposure;
        p.reset = (desc->reset != 0u);
        return backend->dispatch(p) ? 1 : 0;
    } catch (const std::exception &e) {
        std::cerr << "[DLSS Plugin] dispatch exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[DLSS Plugin] dispatch unknown exception" << std::endl;
    }
    return 0;
}

void pluginDestroy(VkmodDlssHandle handle) {
    if (handle == nullptr) {
        return;
    }
    try {
        auto *backend = static_cast<vkmod::upscaler::DlssBackend *>(handle);
        delete backend;
    } catch (const std::exception &e) {
        std::cerr << "[DLSS Plugin] destroy exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[DLSS Plugin] destroy unknown exception" << std::endl;
    }
}

void pluginGetInfo(VkmodDlssHandle handle, char *outInfo, size_t infoCap) {
    if (outInfo != nullptr && infoCap > 0) {
        outInfo[0] = '\0';
    }
    if (handle == nullptr) {
        return;
    }
    try {
        auto *backend = static_cast<vkmod::upscaler::DlssBackend *>(handle);
        copyInfoString(backend->providerInfo(), outInfo, infoCap);
    } catch (...) {
    }
}

constexpr VkmodDlssPluginApi kPluginApi = {
    VKMOD_DLSS_PLUGIN_ABI_VERSION,
    sizeof(VkmodDlssPluginApi),
    &pluginGetRequiredInstanceExts,
    &pluginGetRequiredDeviceExts,
    &pluginCreate,
    &pluginResize,
    &pluginDispatch,
    &pluginDestroy,
    &pluginGetInfo,
};

} // namespace

extern "C" VKMOD_DLSS_EXPORT const VkmodDlssPluginApi *vkmod_dlss_get_api(uint32_t expected_abi_version) {
    if (expected_abi_version != VKMOD_DLSS_PLUGIN_ABI_VERSION) {
        return nullptr;
    }
    return &kPluginApi;
}
