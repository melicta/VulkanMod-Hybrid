package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.Initializer;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkInstance;
import org.lwjgl.vulkan.VkPhysicalDevice;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;

/**
 * JNI bridge to {@code libvulkanmod_upscaler.so} providing AMD FidelityFX FSR 3.1
 * and optional NVIDIA DLSS 3 Super Resolution via an external C ABI plugin.
 */
public final class NativeUpscaler {

    public static final int MODE_NONE = 0;
    public static final int MODE_FSR3 = 1;
    public static final int MODE_DLSS = 2;

    private static final String RESOURCE_PATH = "/natives/linux-x64/libvulkanmod_upscaler.so";
    private static final boolean LOADED = loadNativeLibrary();

    private NativeUpscaler() {
    }

    private static boolean loadNativeLibrary() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        if (!os.contains("linux") || (!arch.equals("amd64") && !arch.equals("x86_64"))) {
            return false;
        }

        String explicitLib = HybridConfig.NATIVE_LIB_PATH;
        if (explicitLib != null && !explicitLib.isBlank()) {
            Path explicitPath = validateAbsoluteFile(explicitLib.trim(), "nativeLibPath");
            if (explicitPath != null) {
                try {
                    System.load(explicitPath.toString());
                    Initializer.LOGGER.info("[NativeUpscaler] Loaded explicit library from {}", explicitPath);
                    return true;
                } catch (UnsatisfiedLinkError e) {
                    Initializer.LOGGER.warn("[NativeUpscaler] Failed loading explicit library {}: {}", explicitPath, e.getMessage());
                }
            }
        }

        try (InputStream in = NativeUpscaler.class.getResourceAsStream(RESOURCE_PATH)) {
            if (in != null) {
                Path tempFile = Files.createTempFile("libvulkanmod_upscaler_", ".so");
                try {
                    Files.copy(in, tempFile, StandardCopyOption.REPLACE_EXISTING);
                    System.load(tempFile.toAbsolutePath().toString());
                    Initializer.LOGGER.info("[NativeUpscaler] Loaded embedded library from {}", RESOURCE_PATH);
                    return true;
                } finally {
                    try {
                        Files.deleteIfExists(tempFile);
                    } catch (IOException ignored) {
                    }
                }
            }
        } catch (IOException | UnsatisfiedLinkError e) {
            Initializer.LOGGER.warn("[NativeUpscaler] Failed loading embedded library {}: {}", RESOURCE_PATH, e.getMessage());
        }

        return false;
    }

    private static Path validateAbsoluteFile(String raw, String label) {
        if (raw == null || raw.isBlank()) {
            return null;
        }
        try {
            Path path = Path.of(raw.trim());
            if (!path.isAbsolute() || !Files.isRegularFile(path)) {
                Initializer.LOGGER.warn("[NativeUpscaler] Ignoring {} '{}' (must be an existing absolute regular file)", label, raw);
                return null;
            }
            return path;
        } catch (InvalidPathException e) {
            Initializer.LOGGER.warn("[NativeUpscaler] Ignoring invalid {} '{}': {}", label, raw, e.getMessage());
            return null;
        }
    }

    public static String resolveDlssPluginPath() {
        String candidate = HybridConfig.DLSS_PLUGIN_PATH;
        if (candidate == null || candidate.isBlank()) {
            candidate = System.getenv("VULKANMOD_DLSS_PLUGIN_PATH");
        }
        Path valid = validateAbsoluteFile(candidate, "dlssPluginPath");
        return valid != null ? valid.toString() : "";
    }

    public static boolean isLoaded() {
        return LOADED;
    }

    public static String[] getRequiredInstanceExtensions(boolean wantDlss) {
        return getRequiredInstanceExtensions(wantDlss, wantDlss ? resolveDlssPluginPath() : "");
    }

    public static String[] getRequiredInstanceExtensions(boolean wantDlss, String dlssPluginPath) {
        if (!LOADED) {
            return new String[0];
        }
        String[] exts = nGetRequiredInstanceExtensions(wantDlss, dlssPluginPath != null ? dlssPluginPath : "");
        return exts != null ? exts : new String[0];
    }

    public static String[] getRequiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice, boolean wantDlss) {
        return getRequiredDeviceExtensions(instance, physicalDevice, wantDlss, wantDlss ? resolveDlssPluginPath() : "");
    }

    public static String[] getRequiredDeviceExtensions(
            VkInstance instance, VkPhysicalDevice physicalDevice, boolean wantDlss, String dlssPluginPath) {
        if (!LOADED || instance == null || physicalDevice == null) {
            return new String[0];
        }
        String[] exts = nGetRequiredDeviceExtensions(
                instance.address(),
                physicalDevice.address(),
                wantDlss,
                dlssPluginPath != null ? dlssPluginPath : "");
        return exts != null ? exts : new String[0];
    }

    public static long createContext(
            int requestedMode,
            VkInstance instance,
            VkPhysicalDevice physicalDevice,
            VkDevice device,
            int queueFamilyIndex,
            long vkQueueHandle,
            int renderWidth,
            int renderHeight,
            int displayWidth,
            int displayHeight,
            String appDataDir,
            String dlssLibDir,
            String dlssPreset
    ) {
        return createContext(
                requestedMode,
                instance,
                physicalDevice,
                device,
                queueFamilyIndex,
                vkQueueHandle,
                renderWidth,
                renderHeight,
                displayWidth,
                displayHeight,
                appDataDir,
                dlssLibDir,
                dlssPreset,
                requestedMode == MODE_DLSS ? resolveDlssPluginPath() : "",
                HybridConfig.NGX_DEBUG_LOGGING
        );
    }

    public static long createContext(
            int requestedMode,
            VkInstance instance,
            VkPhysicalDevice physicalDevice,
            VkDevice device,
            int queueFamilyIndex,
            long vkQueueHandle,
            int renderWidth,
            int renderHeight,
            int displayWidth,
            int displayHeight,
            String appDataDir,
            String dlssLibDir,
            String dlssPreset,
            String dlssPluginPath,
            boolean enableNgxLogging
    ) {
        if (!LOADED || instance == null || physicalDevice == null || device == null) {
            return 0L;
        }
        return nCreateContext(
                requestedMode,
                instance.address(),
                physicalDevice.address(),
                device.address(),
                queueFamilyIndex,
                vkQueueHandle,
                renderWidth,
                renderHeight,
                displayWidth,
                displayHeight,
                appDataDir != null ? appDataDir : "",
                dlssLibDir != null ? dlssLibDir : "",
                dlssPreset != null ? dlssPreset : "auto",
                dlssPluginPath != null ? dlssPluginPath : "",
                enableNgxLogging
        );
    }

    public static int getActiveMode(long handle) {
        return (LOADED && handle != 0L) ? nGetActiveMode(handle) : MODE_NONE;
    }

    public static String getActiveInfo(long handle) {
        return (LOADED && handle != 0L) ? nGetActiveInfo(handle) : "";
    }

    public static boolean dispatch(
            long handle,
            long vkCommandBufferHandle,
            long colorImage,
            long colorView,
            int colorFormat,
            long depthImage,
            long depthView,
            int depthFormat,
            long mvImage,
            long mvView,
            int mvFormat,
            long outImage,
            long outView,
            int outFormat,
            int renderWidth,
            int renderHeight,
            int displayWidth,
            int displayHeight,
            float jitterX,
            float jitterY,
            float mvScaleX,
            float mvScaleY,
            float sharpness,
            float frameTimeMs,
            float preExposure,
            float cameraNear,
            float cameraFar,
            float fovVerticalRad,
            boolean reset,
            long reactiveImage,
            long reactiveView,
            int reactiveFormat
    ) {
        if (!LOADED || handle == 0L) {
            return false;
        }
        return nDispatch(
                handle, vkCommandBufferHandle,
                colorImage, colorView, colorFormat,
                depthImage, depthView, depthFormat,
                mvImage, mvView, mvFormat,
                outImage, outView, outFormat,
                renderWidth, renderHeight, displayWidth, displayHeight,
                jitterX, jitterY, mvScaleX, mvScaleY,
                sharpness, frameTimeMs, preExposure,
                cameraNear, cameraFar, fovVerticalRad, reset,
                reactiveImage, reactiveView, reactiveFormat
        );
    }

    public static boolean resizeContext(long handle, int renderW, int renderH, int displayW, int displayH) {
        if (!LOADED || handle == 0L) {
            return false;
        }
        return nResizeContext(handle, renderW, renderH, displayW, displayH);
    }

    public static void destroyContext(long handle) {
        if (LOADED && handle != 0L) {
            nDestroyContext(handle);
        }
    }

    private static native String[] nGetRequiredInstanceExtensions(boolean wantDlss, String dlssPluginPath);

    private static native String[] nGetRequiredDeviceExtensions(
            long vkInstance, long vkPhysicalDevice, boolean wantDlss, String dlssPluginPath);

    private static native long nCreateContext(
            int requestedMode,
            long vkInstance,
            long vkPhysicalDevice,
            long vkDevice,
            int queueFamilyIndex,
            long vkQueue,
            int renderWidth,
            int renderHeight,
            int displayWidth,
            int displayHeight,
            String appDataDir,
            String dlssLibDir,
            String dlssPreset,
            String dlssPluginPath,
            boolean enableNgxLogging
    );

    private static native int nGetActiveMode(long handle);

    private static native String nGetActiveInfo(long handle);

    private static native boolean nDispatch(
            long handle,
            long vkCommandBuffer,
            long colorImage,
            long colorView,
            int colorFormat,
            long depthImage,
            long depthView,
            int depthFormat,
            long mvImage,
            long mvView,
            int mvFormat,
            long outImage,
            long outView,
            int outFormat,
            int renderWidth,
            int renderHeight,
            int displayWidth,
            int displayHeight,
            float jitterX,
            float jitterY,
            float mvScaleX,
            float mvScaleY,
            float sharpness,
            float frameTimeMs,
            float preExposure,
            float cameraNear,
            float cameraFar,
            float fovVerticalRad,
            boolean reset,
            long reactiveImage,
            long reactiveView,
            int reactiveFormat
    );

    private static native boolean nResizeContext(long handle, int renderW, int renderH, int displayW, int displayH);

    private static native void nDestroyContext(long handle);
}
