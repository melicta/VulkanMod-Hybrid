# Third-Party Notices

This project is a fork of VulkanMod and builds on several third-party
components. The list below covers code that is either included in this
repository, linked at build time, or loaded at runtime.

## VulkanMod (upstream)

- **License:** GNU Lesser General Public License v3.0 (LGPL-3.0)
- **Source:** https://github.com/xCollateral/VulkanMod
- **Usage:** This repository is a derivative work. The hybrid renderer is
  built on top of VulkanMod's Vulkan device, memory, pipeline and rendering
  infrastructure, and the fork is distributed under the same license.
- **Note:** The `LICENSE` file in the repository root is the upstream
  LGPL-3.0 text.

## AMD FidelityFX SDK / FSR 3.1.4

- **License:** MIT
- **Source:** https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK
- **Usage:** Linked into `libvulkanmod_upscaler.so` to provide the default
  temporal upscaler. The SDK itself is not vendored in this repository and
  must be supplied via `RADIANTE_EXTERN_DIR` when rebuilding the native
  library.

## NVIDIA DLSS SDK (NGX)

- **License:** NVIDIA RTX SDKs License (proprietary)
- **Source:** https://developer.nvidia.com/rtx
- **Usage:** The optional DLSS backend links against the DLSS SDK at build
  time and loads the NVIDIA NGX runtime from the driver at runtime. The SDK
  is not redistributed in this repository; only the compiled
  `libvulkanmod_upscaler.so` is committed. Rebuilding the native library
  requires you to obtain the SDK from NVIDIA and accept its license.

## Khronos Vulkan-Headers

- **License:** Apache License 2.0
- **Source:** https://github.com/KhronosGroup/Vulkan-Headers
- **Usage:** Pinned as a git submodule at
  `native/upscaler/third_party/vulkan-headers` and used for Vulkan headers
  and loader stubs.

## volk

- **License:** MIT
- **Source:** https://github.com/zeux/volk
- **Usage:** Vulkan loader used by the native upscaler. Supplied externally
  via `RADIANTE_EXTERN_DIR`; not vendored in this repository.

## Minecraft / Mojang

Minecraft is a trademark of Mojang Studios. This project is not affiliated
with or endorsed by Mojang or Microsoft. No Minecraft assets are
redistributed here.
