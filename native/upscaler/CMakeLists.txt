cmake_minimum_required(VERSION 3.21)
project(vulkanmod_upscaler LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

option(VULKANMOD_BUILD_DLSS_PLUGIN "Build optional proprietary DLSS plugin (.so / .dll)" OFF)
option(VULKANMOD_FETCH_DEPS "Fetch volk & FidelityFX-SDK via FetchContent when local dirs are absent" OFF)

set(VULKANMOD_FFX_DIR "" CACHE PATH "Path to FidelityFX-SDK root directory")
set(VULKANMOD_VOLK_DIR "" CACHE PATH "Path to volk directory containing volk.c/volk.h")
set(VULKANMOD_DLSS_DIR "" CACHE PATH "Path to optional NVIDIA DLSS SDK directory")
set(RADIANTE_EXTERN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../Radiante/native/extern"
    CACHE PATH "Optional fallback path to external SDKs (read-only)")

if(EXISTS "${RADIANTE_EXTERN_DIR}")
    get_filename_component(RADIANTE_EXTERN_DIR "${RADIANTE_EXTERN_DIR}" REALPATH)
endif()

if(NOT Vulkan_INCLUDE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    set(Vulkan_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include"
        CACHE PATH "Path to Vulkan-Headers include directory" FORCE)
endif()
if(NOT Vulkan_LIBRARY AND EXISTS "/usr/lib/libvulkan.so")
    set(Vulkan_LIBRARY "/usr/lib/libvulkan.so" CACHE FILEPATH "Path to libvulkan.so" FORCE)
endif()

find_package(Vulkan REQUIRED)
find_package(JNI REQUIRED)
find_package(Threads REQUIRED)

# Resolve VOLK_DIR
if(VULKANMOD_VOLK_DIR AND EXISTS "${VULKANMOD_VOLK_DIR}/volk.c")
    get_filename_component(VOLK_DIR "${VULKANMOD_VOLK_DIR}" REALPATH)
elseif(EXISTS "${RADIANTE_EXTERN_DIR}/volk/volk.c")
    set(VOLK_DIR "${RADIANTE_EXTERN_DIR}/volk")
elseif(VULKANMOD_FETCH_DEPS)
    include(FetchContent)
    if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_Declare(
        vkmod_volk
        GIT_REPOSITORY https://github.com/zeux/volk.git
        GIT_TAG vulkan-sdk-1.3.296.0
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(vkmod_volk)
    if(NOT vkmod_volk_POPULATED)
        FetchContent_Populate(vkmod_volk)
    endif()
    set(VOLK_DIR "${vkmod_volk_SOURCE_DIR}")
else()
    message(FATAL_ERROR
        "volk not found. Set -DVULKANMOD_VOLK_DIR=<path> or enable -DVULKANMOD_FETCH_DEPS=ON.")
endif()

# Resolve FFX_ROOT
if(VULKANMOD_FFX_DIR AND EXISTS "${VULKANMOD_FFX_DIR}/sdk/CMakeLists.txt")
    get_filename_component(FFX_ROOT "${VULKANMOD_FFX_DIR}" REALPATH)
elseif(EXISTS "${RADIANTE_EXTERN_DIR}/FidelityFX-SDK/sdk/CMakeLists.txt")
    set(FFX_ROOT "${RADIANTE_EXTERN_DIR}/FidelityFX-SDK")
elseif(VULKANMOD_FETCH_DEPS)
    include(FetchContent)
    if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_Declare(
        vkmod_ffx_sdk
        GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git
        GIT_TAG v1.1.4
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(vkmod_ffx_sdk)
    if(NOT vkmod_ffx_sdk_POPULATED)
        FetchContent_Populate(vkmod_ffx_sdk)
    endif()
    set(FFX_ROOT "${vkmod_ffx_sdk_SOURCE_DIR}")
else()
    message(FATAL_ERROR
        "FidelityFX-SDK not found. Set -DVULKANMOD_FFX_DIR=<path> or enable -DVULKANMOD_FETCH_DEPS=ON.")
endif()

# Resolve optional DLSS_DIR
if(VULKANMOD_DLSS_DIR AND EXISTS "${VULKANMOD_DLSS_DIR}")
    get_filename_component(DLSS_DIR "${VULKANMOD_DLSS_DIR}" REALPATH)
elseif(EXISTS "${RADIANTE_EXTERN_DIR}/DLSS")
    set(DLSS_DIR "${RADIANTE_EXTERN_DIR}/DLSS")
else()
    set(DLSS_DIR "")
endif()

set(FFX_API_DIR "${FFX_ROOT}/ffx-api")

if(NOT TARGET FidelityFX_SC)
    if(WIN32)
        if(EXISTS "${FFX_ROOT}/sdk/tools/ffx_shader_compiler/bin/FidelityFX_SC.exe")
            set(FFX_SC_BIN "${FFX_ROOT}/sdk/tools/ffx_shader_compiler/bin/FidelityFX_SC.exe")
        elseif(EXISTS "${FFX_ROOT}/sdk/tools/binary_store/FidelityFX_SC.exe")
            set(FFX_SC_BIN "${FFX_ROOT}/sdk/tools/binary_store/FidelityFX_SC.exe")
        else()
            set(FFX_SC_BIN "")
        endif()

        if(FFX_SC_BIN)
            add_executable(FidelityFX_SC IMPORTED GLOBAL)
            set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_BIN}")
        else()
            find_program(FFX_SC_SYSTEM_BIN FidelityFX_SC)
            if(FFX_SC_SYSTEM_BIN)
                add_executable(FidelityFX_SC IMPORTED GLOBAL)
                set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_SYSTEM_BIN}")
            else()
                message(FATAL_ERROR "Prebuilt FidelityFX_SC.exe not found under ${FFX_ROOT}/sdk/tools or in PATH")
            endif()
        endif()
    else()
        set(FFX_SC_BIN "${FFX_ROOT}/sdk/tools/ffx_shader_compiler/bin/FidelityFX_SC")
        if(EXISTS "${FFX_SC_BIN}")
            set(FFX_SC_WRAPPER "${CMAKE_CURRENT_BINARY_DIR}/ffx_sc_launch.sh")
            file(WRITE "${FFX_SC_WRAPPER}" "#!/bin/sh\nexec python3 \"${CMAKE_CURRENT_SOURCE_DIR}/cmake/ffx_sc_wrapper.py\" \"${FFX_SC_BIN}\" \"$@\"\n")
            file(CHMOD "${FFX_SC_WRAPPER}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
            add_executable(FidelityFX_SC IMPORTED GLOBAL)
            set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_WRAPPER}")
        else()
            find_program(FFX_SC_SYSTEM_BIN FidelityFX_SC)
            if(FFX_SC_SYSTEM_BIN)
                add_executable(FidelityFX_SC IMPORTED GLOBAL)
                set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_SYSTEM_BIN}")
            else()
                message(FATAL_ERROR "Prebuilt FidelityFX_SC not found at ${FFX_SC_BIN} or in PATH")
            endif()
        endif()
    endif()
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
    "${VOLK_DIR}/volk.c"
)

if(WIN32)
    set_target_properties(vulkanmod_upscaler PROPERTIES
        PREFIX ""
        OUTPUT_NAME "vulkanmod_upscaler"
    )
else()
    set_target_properties(vulkanmod_upscaler PROPERTIES
        PREFIX "lib"
        OUTPUT_NAME "vulkanmod_upscaler"
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/vulkanmod_upscaler.map"
    )
endif()

target_compile_definitions(vulkanmod_upscaler PRIVATE
    VK_NO_PROTOTYPES
)
if(WIN32)
    target_compile_definitions(vulkanmod_upscaler PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
endif()

if(MSVC)
    target_compile_options(vulkanmod_upscaler PRIVATE
        /W4
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        /utf-8
    )
elseif(WIN32)
    target_compile_options(vulkanmod_upscaler PRIVATE
        -Wall
        -Wextra
        -ffunction-sections
        -fdata-sections
        -fvisibility=hidden
        $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
        "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
    )
    target_link_options(vulkanmod_upscaler PRIVATE
        -static-libstdc++
        -static-libgcc
        -Wl,--gc-sections
        $<$<CONFIG:Release>:-Wl,-s>
    )
else()
    target_compile_options(vulkanmod_upscaler PRIVATE
        -Wall
        -Wextra
        -ffunction-sections
        -fdata-sections
        -fvisibility=hidden
        $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
        "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
    )

    target_link_options(vulkanmod_upscaler PRIVATE
        -static-libstdc++
        -static-libgcc
        -Wl,--as-needed
        -Wl,--gc-sections
        -Wl,-z,relro,-z,now
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/vulkanmod_upscaler.map"
        $<$<CONFIG:Release>:-Wl,-s>
    )
endif()

target_include_directories(vulkanmod_upscaler PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_include_directories(vulkanmod_upscaler SYSTEM PRIVATE
    "${VOLK_DIR}"
    "${Vulkan_INCLUDE_DIR}"
    "${FFX_API_DIR}/include"
    ${JNI_INCLUDE_DIRS}
)

target_link_libraries(vulkanmod_upscaler PRIVATE
    ffx_api_upscale_vk
    ffx_fsr3upscaler_x64
    ffx_backend_vk_x64
    Threads::Threads
)
if(NOT WIN32)
    target_link_libraries(vulkanmod_upscaler PRIVATE
        ${CMAKE_DL_LIBS}
    )
endif()

if(VULKANMOD_BUILD_DLSS_PLUGIN)
    set(_dlss_found FALSE)
    if(DLSS_DIR AND EXISTS "${DLSS_DIR}/include/nvsdk_ngx.h")
        if(WIN32)
            set(_ngx_lib_dir "")
            foreach(_cand_dir "${DLSS_DIR}/lib/Windows_x86_64/x64" "${DLSS_DIR}/lib/Windows_x86_64")
                if(EXISTS "${_cand_dir}/nvsdk_ngx_s.lib"
                   OR EXISTS "${_cand_dir}/nvsdk_ngx_s_dbg.lib"
                   OR EXISTS "${_cand_dir}/nvsdk_ngx_d.lib"
                   OR EXISTS "${_cand_dir}/nvsdk_ngx_d_dbg.lib")
                    set(_ngx_lib_dir "${_cand_dir}")
                    break()
                endif()
            endforeach()

            if(_ngx_lib_dir)
                if(EXISTS "${_ngx_lib_dir}/nvsdk_ngx_s.lib" OR EXISTS "${_ngx_lib_dir}/nvsdk_ngx_s_dbg.lib")
                    set(_ngx_use_static_crt TRUE)
                    set(_ngx_lib_rel "${_ngx_lib_dir}/nvsdk_ngx_s.lib")
                    set(_ngx_lib_dbg "${_ngx_lib_dir}/nvsdk_ngx_s_dbg.lib")
                else()
                    set(_ngx_use_static_crt FALSE)
                    set(_ngx_lib_rel "${_ngx_lib_dir}/nvsdk_ngx_d.lib")
                    set(_ngx_lib_dbg "${_ngx_lib_dir}/nvsdk_ngx_d_dbg.lib")
                endif()
                if(NOT EXISTS "${_ngx_lib_rel}")
                    set(_ngx_lib_rel "${_ngx_lib_dbg}")
                endif()
                if(NOT EXISTS "${_ngx_lib_dbg}")
                    set(_ngx_lib_dbg "${_ngx_lib_rel}")
                endif()
                set(_dlss_found TRUE)
            endif()
        elseif(EXISTS "${DLSS_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a")
            set(_dlss_found TRUE)
        endif()
    endif()

    if(_dlss_found)
        add_library(vulkanmod_dlss_plugin SHARED
            src/dlss_plugin.cpp
            src/dlss_backend.cpp
            "${VOLK_DIR}/volk.c"
        )

        if(WIN32)
            set_target_properties(vulkanmod_dlss_plugin PROPERTIES
                PREFIX ""
                OUTPUT_NAME "vulkanmod_dlss_plugin"
            )
            if(MSVC)
                if(_ngx_use_static_crt)
                    set_target_properties(vulkanmod_dlss_plugin PROPERTIES
                        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
                    )
                else()
                    set_target_properties(vulkanmod_dlss_plugin PROPERTIES
                        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL"
                    )
                endif()
            endif()
        else()
            set_target_properties(vulkanmod_dlss_plugin PROPERTIES
                PREFIX "lib"
                OUTPUT_NAME "vulkanmod_dlss_plugin"
                LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dlss_plugin.map"
            )
        endif()

        target_compile_definitions(vulkanmod_dlss_plugin PRIVATE
            VK_NO_PROTOTYPES
            VKMOD_DLSS_PLUGIN_BUILD
        )
        if(WIN32)
            target_compile_definitions(vulkanmod_dlss_plugin PRIVATE
                NOMINMAX
                WIN32_LEAN_AND_MEAN
                _CRT_SECURE_NO_WARNINGS
            )
        endif()

        if(MSVC)
            target_compile_options(vulkanmod_dlss_plugin PRIVATE
                /W4
                $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
                /utf-8
            )
        elseif(WIN32)
            target_compile_options(vulkanmod_dlss_plugin PRIVATE
                -Wall
                -Wextra
                -ffunction-sections
                -fdata-sections
                -fvisibility=hidden
                $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
                "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
            )
            target_link_options(vulkanmod_dlss_plugin PRIVATE
                -static-libstdc++
                -static-libgcc
                -Wl,--gc-sections
                $<$<CONFIG:Release>:-Wl,-s>
            )
        else()
            target_compile_options(vulkanmod_dlss_plugin PRIVATE
                -Wall
                -Wextra
                -ffunction-sections
                -fdata-sections
                -fvisibility=hidden
                $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
                "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
            )

            target_link_options(vulkanmod_dlss_plugin PRIVATE
                -static-libstdc++
                -static-libgcc
                -Wl,--as-needed
                -Wl,--gc-sections
                -Wl,-z,relro,-z,now
                "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/dlss_plugin.map"
                $<$<CONFIG:Release>:-Wl,-s>
            )
        endif()

        # src/ includes src/prism/all_extern.hpp, a minimal header shim forwarding
        # to <volk.h> for the patched NGX headers in the read-only Radiante checkout.
        target_include_directories(vulkanmod_dlss_plugin PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
        )

        target_include_directories(vulkanmod_dlss_plugin SYSTEM PRIVATE
            "${VOLK_DIR}"
            "${Vulkan_INCLUDE_DIR}"
            "${DLSS_DIR}/include"
        )

        if(WIN32)
            target_link_libraries(vulkanmod_dlss_plugin PRIVATE
                "$<$<CONFIG:Debug>:${_ngx_lib_dbg}>$<$<NOT:$<CONFIG:Debug>>:${_ngx_lib_rel}>"
                Threads::Threads
                advapi32
                version
                shell32
                ole32
                shlwapi
                user32
            )
        else()
            target_link_libraries(vulkanmod_dlss_plugin PRIVATE
                "${DLSS_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a"
                Threads::Threads
                ${CMAKE_DL_LIBS}
            )
        endif()
    else()
        message(WARNING
            "VULKANMOD_BUILD_DLSS_PLUGIN=ON but DLSS SDK was not found (checked '${DLSS_DIR}'). "
            "Set -DVULKANMOD_DLSS_DIR=<path> to build vulkanmod_dlss_plugin.")
    endif()
endif()
