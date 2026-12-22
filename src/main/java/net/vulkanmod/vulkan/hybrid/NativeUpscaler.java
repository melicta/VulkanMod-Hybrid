package net.vulkanmod.vulkan.hybrid;

import net.fabricmc.loader.api.FabricLoader;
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
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

/**
 * JNI bridge to {@code libvulkanmod_upscaler.so} / {@code vulkanmod_upscaler.dll}
 * providing AMD FidelityFX FSR 3.1 and optional NVIDIA DLSS 3 Super Resolution via an external C ABI plugin.
 */
public final class NativeUpscaler {

    public static final int MODE_NONE = 0;
    public static final int MODE_FSR3 = 1;
    public static final int MODE_DLSS = 2;

    private static final String OS_NAME = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
    private static final String OS_ARCH = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
    private static final boolean IS_X64 = OS_ARCH.equals("amd64") || OS_ARCH.equals("x86_64");
    private static final boolean IS_WINDOWS_OS = OS_NAME.contains("win");
    private static final boolean IS_WINDOWS_X64 = IS_X64 && IS_WINDOWS_OS;
    private static final boolean IS_LINUX_X64 = IS_X64 && OS_NAME.contains("linux");

    private static final boolean LOADED = loadNativeLibrary();

    private NativeUpscaler() {
    }

    private static boolean loadNativeLibrary() {
        if (!IS_LINUX_X64 && !IS_WINDOWS_X64) {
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

        String platformDir = IS_WINDOWS_X64 ? "windows-x64" : "linux-x64";
        String libFileName = IS_WINDOWS_X64 ? "vulkanmod_upscaler.dll" : "libvulkanmod_upscaler.so";
        String resourcePath = "/natives/" + platformDir + "/" + libFileName;

        try (InputStream in = NativeUpscaler.class.getResourceAsStream(resourcePath)) {
            if (in != null) {
                byte[] embeddedBytes = in.readAllBytes();
                Path loadPath = prepareCachedLibrary(embeddedBytes, platformDir, libFileName, IS_WINDOWS_X64);
                System.load(loadPath.toAbsolutePath().toString());
                Initializer.LOGGER.info("[NativeUpscaler] Loaded embedded library from {} ({})", resourcePath, loadPath);
                return true;
            }
        } catch (IOException | UnsatisfiedLinkError e) {
            Initializer.LOGGER.warn("[NativeUpscaler] Failed loading embedded library {}: {}", resourcePath, e.getMessage());
        }

        return false;
    }

    private static Path prepareCachedLibrary(
            byte[] embeddedBytes,
            String platformDir,
            String libFileName,
            boolean windows
    ) throws IOException {
        Path gameDir = getGameDirOrNull();
        Path cacheDir = gameDir != null
                ? gameDir.resolve("cache").resolve("vulkanmod").resolve("natives").resolve(platformDir)
                : Path.of(System.getProperty("java.io.tmpdir"), "vulkanmod_natives", platformDir);
        Path targetPath = cacheDir.resolve(libFileName);

        if (Files.isRegularFile(targetPath) && hasIdenticalContent(targetPath, embeddedBytes)) {
            return targetPath;
        }

        Files.createDirectories(cacheDir);
        String suffix = windows ? ".dll" : ".so";
        Path tempFile = Files.createTempFile(cacheDir, "vulkanmod_upscaler_", suffix);
        Files.write(tempFile, embeddedBytes);
        try {
            Files.move(tempFile, targetPath, StandardCopyOption.REPLACE_EXISTING);
            return targetPath;
        } catch (IOException moveError) {
            // On Windows, a previously loaded DLL in targetPath cannot be overwritten in-place.
            tempFile.toFile().deleteOnExit();
            return tempFile;
        }
    }

    private static boolean hasIdenticalContent(Path file, byte[] expectedBytes) {
        try {
            if (Files.size(file) != expectedBytes.length) {
                return false;
            }
            byte[] actualBytes = Files.readAllBytes(file);
            try {
                MessageDigest digest = MessageDigest.getInstance("SHA-256");
                byte[] expectedHash = digest.digest(expectedBytes);
                digest.reset();
                byte[] actualHash = digest.digest(actualBytes);
                return MessageDigest.isEqual(expectedHash, actualHash);
            } catch (NoSuchAlgorithmException ignored) {
                return Arrays.equals(actualBytes, expectedBytes);
            }
        } catch (IOException ignored) {
            return false;
        }
    }

    private static Path getGameDirOrNull() {
        try {
            return FabricLoader.getInstance().getGameDir();
        } catch (Exception | LinkageError ignored) {
            return null;
        }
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

    private static Path validateAbsoluteDir(String raw, String label) {
        if (raw == null || raw.isBlank()) {
            return null;
        }
        try {
            Path path = Path.of(raw.trim());
            if (!path.isAbsolute() || !Files.isDirectory(path)) {
                Initializer.LOGGER.warn("[NativeUpscaler] Ignoring {} '{}' (must be an existing absolute directory)", label, raw);
                return null;
            }
            return path;
        } catch (InvalidPathException e) {
            Initializer.LOGGER.warn("[NativeUpscaler] Ignoring invalid {} '{}': {}", label, raw, e.getMessage());
            return null;
        }
    }

    public static String resolveDlssPluginPath() {
        return resolveDlssPluginPath(
                HybridConfig.DLSS_PLUGIN_PATH,
                System.getenv("VULKANMOD_DLSS_PLUGIN_PATH"),
                getGameDirOrNull(),
                IS_WINDOWS_OS
        );
    }

    static String resolveDlssPluginPath(String configuredPath, String envPath, Path gameDir, boolean windows) {
        if (configuredPath != null && !configuredPath.isBlank()) {
            Path valid = validateAbsoluteFile(configuredPath, "dlssPluginPath");
            if (valid != null) {
                return valid.toAbsolutePath().normalize().toString();
            }
        }
        if (envPath != null && !envPath.isBlank()) {
            Path valid = validateAbsoluteFile(envPath, "VULKANMOD_DLSS_PLUGIN_PATH");
            if (valid != null) {
                return valid.toAbsolutePath().normalize().toString();
            }
        }
        if (gameDir != null) {
            String pluginFileName = getExpectedDlssPluginFileName(windows);
            Path[] candidates = new Path[]{
                    gameDir.resolve("config").resolve("vulkanmod").resolve("dlss").resolve(pluginFileName),
                    gameDir.resolve("config").resolve("vulkanmod").resolve(pluginFileName),
                    gameDir.resolve("mods").resolve(pluginFileName),
                    gameDir.resolve("natives").resolve(pluginFileName)
            };
            for (Path candidate : candidates) {
                if (Files.isRegularFile(candidate)) {
                    return candidate.toAbsolutePath().normalize().toString();
                }
            }
        }
        return "";
    }

    public static String resolveDlssLibDir(String resolvedPluginPath) {
        return resolveDlssLibDir(
                HybridConfig.DLSS_LIB_DIR,
                System.getenv("VULKANMOD_DLSS_LIB_DIR"),
                resolvedPluginPath,
                getGameDirOrNull(),
                IS_WINDOWS_OS
        );
    }

    static String resolveDlssLibDir(
            String configuredDir,
            String envDir,
            String resolvedPluginPath,
            Path gameDir,
            boolean windows
    ) {
        if (configuredDir != null && !configuredDir.isBlank()) {
            Path valid = validateAbsoluteDir(configuredDir, "dlssLibDir");
            if (valid != null) {
                return valid.toAbsolutePath().normalize().toString();
            }
        }
        if (envDir != null && !envDir.isBlank()) {
            Path valid = validateAbsoluteDir(envDir, "VULKANMOD_DLSS_LIB_DIR");
            if (valid != null) {
                return valid.toAbsolutePath().normalize().toString();
            }
        }

        Path pluginParent = getParentDirOrNull(resolvedPluginPath);
        List<Path> candidates = new ArrayList<>(5);
        if (pluginParent != null) {
            candidates.add(pluginParent);
        }
        if (gameDir != null) {
            candidates.add(gameDir.resolve("config").resolve("vulkanmod").resolve("dlss"));
            candidates.add(gameDir.resolve("config").resolve("vulkanmod"));
            candidates.add(gameDir.resolve("mods"));
            candidates.add(gameDir.resolve("natives"));
        }

        for (Path dir : candidates) {
            if (Files.isDirectory(dir) && containsDlssRuntimeBinary(dir, windows)) {
                return dir.toAbsolutePath().normalize().toString();
            }
        }

        if (pluginParent != null && Files.isDirectory(pluginParent)) {
            return pluginParent.toAbsolutePath().normalize().toString();
        }
        return "";
    }

    private static Path getParentDirOrNull(String filePath) {
        if (filePath == null || filePath.isBlank()) {
            return null;
        }
        try {
            return Path.of(filePath.trim()).toAbsolutePath().normalize().getParent();
        } catch (InvalidPathException e) {
            return null;
        }
    }

    private static boolean containsDlssRuntimeBinary(Path dir, boolean windows) {
        try (Stream<Path> entries = Files.list(dir)) {
            return entries.anyMatch(path -> {
                if (!Files.isRegularFile(path)) {
                    return false;
                }
                String name = path.getFileName().toString();
                if (windows) {
                    return name.equalsIgnoreCase("nvngx_dlss.dll");
                }
                return name.startsWith("libnvidia-ngx-dlss.so");
            });
        } catch (IOException e) {
            return false;
        }
    }

    public static boolean isDlssPluginDetected() {
        return !resolveDlssPluginPath().isEmpty();
    }

    public static String getExpectedDlssPluginFileName() {
        return getExpectedDlssPluginFileName(IS_WINDOWS_OS);
    }

    static String getExpectedDlssPluginFileName(boolean windows) {
        return windows ? "vulkanmod_dlss_plugin.dll" : "libvulkanmod_dlss_plugin.so";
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
        if (!LOADED || handle == 0L) {
            return "";
        }
        String info = nGetActiveInfo(handle);
        return info != null ? info : "";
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
