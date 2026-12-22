#pragma once

#include <volk.h>

#include <mutex>

namespace vkmod::upscaler::volk_util {

struct LoaderState {
    std::mutex mutex;
    bool initialized = false;
    bool ready = false;
    VkInstance loadedInstance = VK_NULL_HANDLE;
    VkDevice loadedDevice = VK_NULL_HANDLE;
};

inline LoaderState &loaderState() {
    static LoaderState state;
    return state;
}

inline bool ensureVolkInit() {
    LoaderState &s = loaderState();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.initialized) {
        s.ready = (volkInitialize() == VK_SUCCESS);
        s.initialized = true;
    }
    return s.ready;
}

inline bool ensureInstanceLoaded(VkInstance instance) {
    if (instance == VK_NULL_HANDLE) {
        return false;
    }
    LoaderState &s = loaderState();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.initialized) {
        s.ready = (volkInitialize() == VK_SUCCESS);
        s.initialized = true;
    }
    if (!s.ready) {
        return false;
    }
    if (s.loadedInstance != instance) {
        volkLoadInstance(instance);
        s.loadedInstance = instance;
        s.loadedDevice = VK_NULL_HANDLE;
    }
    return true;
}

inline bool ensureDeviceLoaded(VkInstance instance, VkDevice device) {
    if (instance == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        return false;
    }
    LoaderState &s = loaderState();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.initialized) {
        s.ready = (volkInitialize() == VK_SUCCESS);
        s.initialized = true;
    }
    if (!s.ready) {
        return false;
    }
    if (s.loadedInstance != instance) {
        volkLoadInstance(instance);
        s.loadedInstance = instance;
        s.loadedDevice = VK_NULL_HANDLE;
    }
    if (s.loadedDevice != device) {
        volkLoadDevice(device);
        s.loadedDevice = device;
    }
    return true;
}

} // namespace vkmod::upscaler::volk_util
