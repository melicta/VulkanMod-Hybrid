#pragma once

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VKMOD_DLSS_PLUGIN_ABI_VERSION 2u

#if defined(_WIN32)
#  if defined(VKMOD_DLSS_PLUGIN_BUILD)
#    define VKMOD_DLSS_EXPORT __declspec(dllexport)
#  else
#    define VKMOD_DLSS_EXPORT __declspec(dllimport)
#  endif
#else
#  define VKMOD_DLSS_EXPORT __attribute__((visibility("default")))
#endif

typedef void *VkmodDlssHandle;

typedef void (*VkmodDlssExtEmitFn)(const char *ext_name, void *user);

typedef struct VkmodDlssCreateDesc {
    uint32_t struct_size;
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    uint32_t graphics_queue_family;
    VkQueue graphics_queue;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t display_width;
    uint32_t display_height;
    const char *dlss_preset;
    const char *app_data_dir;
    const char *dlss_lib_dir;
    uint32_t enable_ngx_logging;
} VkmodDlssCreateDesc;

typedef struct VkmodDlssDispatchDesc {
    uint32_t struct_size;
    VkCommandBuffer cmd;
    VkImage color_in;
    VkImageView color_in_view;
    VkFormat color_in_format;
    VkImage color_out;
    VkImageView color_out_view;
    VkFormat color_out_format;
    VkImage depth_in;
    VkImageView depth_in_view;
    VkFormat depth_in_format;
    VkImage motion_in;
    VkImageView motion_in_view;
    VkFormat motion_in_format;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t display_width;
    uint32_t display_height;
    float jitter_x;
    float jitter_y;
    float mv_scale_x;
    float mv_scale_y;
    float sharpness;
    float frame_time_ms;
    float pre_exposure;
    uint32_t reset;
    VkImage reactive_in;
    VkImageView reactive_in_view;
    VkFormat reactive_in_format;
} VkmodDlssDispatchDesc;

typedef struct VkmodDlssPluginApi {
    uint32_t abi_version;
    size_t struct_size;
    void (*get_required_instance_exts)(VkmodDlssExtEmitFn emit, void *user);
    void (*get_required_device_exts)(
            VkInstance instance, VkPhysicalDevice physical_device, VkmodDlssExtEmitFn emit, void *user);
    VkmodDlssHandle (*create)(const VkmodDlssCreateDesc *desc, char *out_info, size_t info_cap);
    int (*resize)(
            VkmodDlssHandle handle,
            uint32_t render_width,
            uint32_t render_height,
            uint32_t display_width,
            uint32_t display_height);
    int (*dispatch)(VkmodDlssHandle handle, const VkmodDlssDispatchDesc *desc);
    void (*destroy)(VkmodDlssHandle handle);
    void (*get_info)(VkmodDlssHandle handle, char *out_info, size_t info_cap);
} VkmodDlssPluginApi;

typedef const VkmodDlssPluginApi *(*VkmodDlssGetApiFn)(uint32_t expected_abi_version);

VKMOD_DLSS_EXPORT const VkmodDlssPluginApi *vkmod_dlss_get_api(uint32_t expected_abi_version);

#ifdef __cplusplus
}
#endif
