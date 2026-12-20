cmake_minimum_required(VERSION 3.21)
project(vulkanmod_upscaler LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

set(RADIANTE_EXTERN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../Radiante/native/extern"
    CACHE PATH "Path to external SDKs (read-only)")
get_filename_component(RADIANTE_EXTERN_DIR "${RADIANTE_EXTERN_DIR}" REALPATH)

if(NOT Vulkan_INCLUDE_DIR)
    set(Vulkan_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include"
        CACHE PATH "Path to Vulkan-Headers include directory" FORCE)
endif()
if(NOT Vulkan_LIBRARY AND EXISTS "/usr/lib/libvulkan.so")
    set(Vulkan_LIBRARY "/usr/lib/libvulkan.so" CACHE FILEPATH "Path to libvulkan.so" FORCE)
endif()

find_package(Vulkan REQUIRED)
find_package(JNI REQUIRED)
find_package(Threads REQUIRED)

set(FFX_ROOT "${RADIANTE_EXTERN_DIR}/FidelityFX-SDK")
set(FFX_API_DIR "${FFX_ROOT}/ffx-api")
set(VOLK_DIR "${RADIANTE_EXTERN_DIR}/volk")
set(DLSS_DIR "${RADIANTE_EXTERN_DIR}/DLSS")

if(NOT TARGET FidelityFX_SC)
    set(FFX_SC_BIN "${FFX_ROOT}/sdk/tools/ffx_shader_compiler/bin/FidelityFX_SC")
    if(NOT EXISTS "${FFX_SC_BIN}")
        message(FATAL_ERROR "Prebuilt FidelityFX_SC not found at ${FFX_SC_BIN}")
    endif()
    set(FFX_SC_WRAPPER "${CMAKE_CURRENT_BINARY_DIR}/ffx_sc_launch.sh")
    file(WRITE "${FFX_SC_WRAPPER}" "#!/bin/sh\nexec python3 \"${CMAKE_CURRENT_SOURCE_DIR}/cmake/ffx_sc_wrapper.py\" \"${FFX_SC_BIN}\" \"$@\"\n")
    file(CHMOD "${FFX_SC_WRAPPER}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    add_executable(FidelityFX_SC IMPORTED GLOBAL)
    set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_WRAPPER}")
endif()

set(FFX_API_BACKEND VK_X64 CACHE STRING "FidelityFX API backend" FORCE)
set(FFX_ALL OFF CACHE BOOL "Build all FFX components" FORCE)
set(FFX_DENOISER OFF CACHE BOOL "Build FFX Denoiser" FORCE)
set(FFX_SSSR OFF CACHE BOOL "Build FFX SSSR" FORCE)
set(FFX_FSR1 OFF CACHE BOOL "Build FFX FSR1" FORCE)
set(FFX_FSR2 OFF CACHE BOOL "Build FFX FSR2" FORCE)
set(FFX_FSR3 OFF CACHE BOOL "Build FFX FSR3" FORCE)
set(FFX_FSR3UPSCALER ON CACHE BOOL "Build FFX FSR3 Upscaler" FORCE)
set(FFX_FI OFF CACHE BOOL "Build FFX Frame Interpolation" FORCE)
set(FFX_OF OFF CACHE BOOL "Build FFX Optical Flow" FORCE)
set(FFX_CAS OFF CACHE BOOL "Build FFX CAS" FORCE)
set(FFX_SPD OFF CACHE BOOL "Build FFX SPD" FORCE)
set(FFX_LPM OFF CACHE BOOL "Build FFX LPM" FORCE)
set(FFX_DOF OFF CACHE BOOL "Build FFX DOF" FORCE)
set(FFX_LENS OFF CACHE BOOL "Build FFX Lens" FORCE)
set(FFX_BLUR OFF CACHE BOOL "Build FFX Blur" FORCE)
set(FFX_BREADCRUMBS OFF CACHE BOOL "Build FFX Breadcrumbs" FORCE)
set(FFX_BRIXELIZER OFF CACHE BOOL "Build FFX Brixelizer" FORCE)
set(FFX_BRIXELIZER_GI OFF CACHE BOOL "Build FFX Brixelizer GI" FORCE)
set(FFX_CLASSIFIER OFF CACHE BOOL "Build FFX Classifier" FORCE)
set(FFX_BUILD_AS_DLL OFF CACHE BOOL "Build FFX as static lib" FORCE)
set(FFX_AUTO_COMPILE_SHADERS ON CACHE BOOL "Compile FFX shaders automatically" FORCE)
set(FFX_BIN_PATH "${CMAKE_CURRENT_BINARY_DIR}/ffx_sdk" CACHE STRING "FFX binary output path" FORCE)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ffx_sdk_build/src/backends/shaders/vk")

add_subdirectory("${FFX_ROOT}/sdk" "${CMAKE_CURRENT_BINARY_DIR}/ffx_sdk_build" EXCLUDE_FROM_ALL)

if(TARGET ffx_backend_vk_x64)
    target_include_directories(ffx_backend_vk_x64 PRIVATE
        "${VOLK_DIR}"
        "${Vulkan_INCLUDE_DIR}"
    )
endif()

add_library(ffx_api_upscale_vk STATIC
    "${FFX_API_DIR}/src/ffx_api.cpp"
    "${FFX_API_DIR}/src/backends.cpp"
    "${FFX_API_DIR}/src/validation.cpp"
    "${FFX_API_DIR}/src/ffx_provider_fsr3upscale.cpp"
    src/ffx_provider_minimal.cpp
)

target_compile_definitions(ffx_api_upscale_vk PRIVATE
    FFX_BACKEND_VK
    FFXDLL_VERSION_API=VK
    FFXDLL_VERSION_MAJOR=1
    FFXDLL_VERSION_MINOR=0
    FFXDLL_VERSION_PATCH=1
    CI_PIPELINE_ID=0
)

target_include_directories(ffx_api_upscale_vk PUBLIC
    "${FFX_API_DIR}/include"
)

target_include_directories(ffx_api_upscale_vk PRIVATE
    "${FFX_API_DIR}/src"
    "${FFX_ROOT}/sdk/include"
    "${Vulkan_INCLUDE_DIR}"
)

target_link_libraries(ffx_api_upscale_vk PRIVATE
    ffx_fsr3upscaler_x64
    ffx_backend_vk_x64
    Vulkan::Headers
)

add_library(vulkanmod_upscaler SHARED
    src/upscaler_jni.cpp
    src/fsr3_backend.cpp
    src/dlss_backend.cpp
    "${VOLK_DIR}/volk.c"
)

set_target_properties(vulkanmod_upscaler PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "vulkanmod_upscaler"
)

target_compile_options(vulkanmod_upscaler PRIVATE
    -ffunction-sections
    -fdata-sections
)

target_link_options(vulkanmod_upscaler PRIVATE
    -Wl,--gc-sections
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/vulkanmod_upscaler.map
    -Wl,-s
)

target_include_directories(vulkanmod_upscaler PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${VOLK_DIR}"
    "${Vulkan_INCLUDE_DIR}"
    "${FFX_API_DIR}/include"
    "${DLSS_DIR}/include"
    ${JNI_INCLUDE_DIRS}
)

target_link_libraries(vulkanmod_upscaler PRIVATE
    ffx_api_upscale_vk
    ffx_fsr3upscaler_x64
    ffx_backend_vk_x64
    "${DLSS_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a"
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

set(NATIVES_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../src/main/resources/natives/linux-x64")
add_custom_command(TARGET vulkanmod_upscaler POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${NATIVES_OUT_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:vulkanmod_upscaler>"
        "${NATIVES_OUT_DIR}/libvulkanmod_upscaler.so"
    COMMENT "Copying libvulkanmod_upscaler.so to VulkanMod resources"
)
