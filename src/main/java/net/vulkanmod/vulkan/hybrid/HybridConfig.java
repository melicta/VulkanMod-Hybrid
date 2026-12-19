package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.Initializer;

import java.util.Locale;

/**
 * Runtime configuration for the hybrid G-Buffer / path-tracer pipeline.
 * Disabled by default so standard VulkanMod behavior is preserved unless
 * {@code -Dvulkanmod.hybrid=true} is provided (forwarded from Gradle CLI via {@code build.gradle}).
 */
public final class HybridConfig {

    public enum DebugView {
        LIT,
        QUAD,
        ALBEDO,
        NORMAL,
        MOTION,
        EMISSIVE,
        SHADOW,
        VOXEL,
        GI,
        SUN;

        public static DebugView parse(String value) {
            if (value == null || value.isBlank()) {
                return LIT;
            }
            return switch (value.trim().toLowerCase(Locale.ROOT)) {
                case "quad" -> QUAD;
                case "albedo" -> ALBEDO;
                case "normal" -> NORMAL;
                case "motion" -> MOTION;
                case "emissive" -> EMISSIVE;
                case "shadow" -> SHADOW;
                case "voxel" -> VOXEL;
                case "gi" -> GI;
                case "sun" -> SUN;
                default -> LIT;
            };
        }
    }

    public enum UpscalerMode {
        FSR3,
        DLSS,
        NONE;

        public static UpscalerMode parse(String value) {
            if (value == null || value.isBlank()) {
                return FSR3;
            }
            return switch (value.trim().toLowerCase(Locale.ROOT)) {
                case "dlss", "dlss3" -> DLSS;
                case "none", "off", "bilinear" -> NONE;
                default -> FSR3;
            };
        }
    }

    public static final boolean ENABLED = Boolean.getBoolean("vulkanmod.hybrid");
    public static final float RENDER_SCALE = parseScale(System.getProperty("vulkanmod.hybrid.scale", "0.5"));
    public static final DebugView DEBUG_VIEW = DebugView.parse(System.getProperty("vulkanmod.hybrid.debugView", "lit"));
    public static final UpscalerMode UPSCALER_MODE = UpscalerMode.parse(System.getProperty("vulkanmod.hybrid.upscaler", "fsr3"));
    public static final String DLSS_PRESET = System.getProperty("vulkanmod.hybrid.dlssPreset", "auto");
    public static final String DLSS_LIB_DIR = System.getProperty("vulkanmod.hybrid.dlssLibDir", "");
    public static final float SHARPNESS = parseFloatClamped(System.getProperty("vulkanmod.hybrid.sharpness", "0.2"), 0.0f, 1.0f);
    public static final boolean JITTER_ENABLED = parseJitterEnabled();
    public static final String AUTO_SCREENSHOT = System.getProperty("vulkanmod.hybrid.autoScreenshot", "");
    public static final int AUTO_SCREENSHOT_FRAMES = Math.max(1, Integer.getInteger("vulkanmod.hybrid.autoScreenshotFrames", 180));
    public static final String AUTO_SCREENSHOT_2 = System.getProperty("vulkanmod.hybrid.autoScreenshot2", "");
    public static final int AUTO_SCREENSHOT_FRAMES_2 = Math.max(AUTO_SCREENSHOT_FRAMES + 1, Integer.getInteger("vulkanmod.hybrid.autoScreenshotFrames2", AUTO_SCREENSHOT_FRAMES + 10));
    public static final int AUTO_SCREENSHOT_BURST_COUNT = parseBurstCount(System.getProperty("vulkanmod.hybrid.autoScreenshotBurst", ""));
    public static final String AUTO_SCREENSHOT_BURST_PREFIX = parseBurstPrefix(System.getProperty("vulkanmod.hybrid.autoScreenshotBurst", ""));
    public static final float TEST_PITCH = parseOptionalFloat(System.getProperty("vulkanmod.hybrid.testPitch", ""));
    public static final float TEST_YAW = parseOptionalFloat(System.getProperty("vulkanmod.hybrid.testYaw", ""));
    public static final long TEST_DAY_TIME = Long.getLong("vulkanmod.hybrid.testDayTime", -1L);
    public static final int TEST_WINDOW_WIDTH = parseWindowDim(System.getProperty("vulkanmod.hybrid.testWindowSize", ""), 0);
    public static final int TEST_WINDOW_HEIGHT = parseWindowDim(System.getProperty("vulkanmod.hybrid.testWindowSize", ""), 1);
    public static final String BENCH_SCENE = System.getProperty("vulkanmod.hybrid.benchScene", "").trim().toLowerCase(Locale.ROOT);
    public static final boolean BENCH_LOG_FRAMES = Boolean.getBoolean("vulkanmod.hybrid.benchLogFrames");
    public static final boolean AUTO_QUIT = Boolean.getBoolean("vulkanmod.hybrid.autoQuit");

    /**
     * World-anchored near-field block-light volumetric light field (replaces the old froxel
     * block scattering). {@code -Dvulkanmod.hybrid.blockFog=false} disables the update/march
     * passes entirely and contributes zero to the final image.
     */
    public static final boolean BLOCK_FOG_ENABLED = parseBooleanProperty("vulkanmod.hybrid.blockFog", true);
    /**
     * Single global calibration scalar for the block-fog in-scatter (radiance per unit density).
     * Clear air stays visually clean; raise for a stronger lamp glow, lower to fade it out.
     */
    public static final float BLOCK_FOG_CALIBRATION = parseFloatClamped(
            System.getProperty("vulkanmod.hybrid.blockFogCalibration", "40.0"), 40.0f, 0.0f, 1024.0f);

    public static final int SHADOW_RESOLUTION = 4096;
    public static final float SHADOW_DISTANCE = 96.0f;

    public static final int MAT_SOLID = 1;
    public static final int MAT_LEAVES = 2;
    public static final int MAT_WATER = 3;
    public static final int MAT_EMISSIVE = 4;
    public static final int MAT_FOLIAGE = 5;
    public static final int MAT_STAINED_GLASS = 6;
    public static final int MAT_TRANSLUCENT_GEL = 7;

    // Step 3: 128^3 toroidal voxel volume (+-64 blocks) and 64x32x64 2m-cell LightGrid
    public static final int VOXEL_SECTION_SIZE = 16;
    public static final int VOXEL_WINDOW_SECTIONS = 8;
    public static final int VOXEL_VOLUME_DIM = VOXEL_SECTION_SIZE * VOXEL_WINDOW_SECTIONS;
    public static final int VOXEL_SUPERMASK_DIM = VOXEL_VOLUME_DIM / 4;

    public static final int VOXEL_TYPE_AIR = 0;
    public static final int VOXEL_TYPE_SOLID = 1;
    public static final int VOXEL_TYPE_LEAVES = 2;
    public static final int VOXEL_TYPE_TRANSPARENT = 3;
    public static final int VOXEL_TYPE_EMISSIVE = 4;
    public static final int VOXEL_TYPE_PARTIAL = 5;
    public static final int VOXEL_TYPE_PARTIAL_EMISSIVE = 6;
    public static final int VOXEL_TYPE_COLORED_GLASS = 7;

    public static final int LIGHT_GRID_XZ = 64;
    public static final int LIGHT_GRID_Y = 32;
    public static final int LIGHT_GRID_CELL_SIZE = 2;
    public static final int LIGHT_GRID_CELL_COUNT = LIGHT_GRID_XZ * LIGHT_GRID_Y * LIGHT_GRID_XZ;
    public static final int LIGHT_GRID_CELL_INTS = 16;
    public static final int MAX_EMISSIVE_LIGHTS = 4096;

    private HybridConfig() {
    }

    public static void logStartupConfig() {
        if (ENABLED) {
            Initializer.LOGGER.info(
                    "[HybridConfig] Hybrid pipeline ENABLED (scale={}, upscaler={}, dlssPreset={}, sharpness={}, debugView={}, jitter={}, shadowRes={}, voxelVolume={}x{}x{}, lightGrid={}x{}x{}, blockFog={}, blockFogCalibration={})",
                    String.format(Locale.ROOT, "%.2f", RENDER_SCALE),
                    UPSCALER_MODE.name(),
                    DLSS_PRESET,
                    String.format(Locale.ROOT, "%.2f", SHARPNESS),
                    DEBUG_VIEW.name(),
                    JITTER_ENABLED,
                    SHADOW_RESOLUTION,
                    VOXEL_VOLUME_DIM, VOXEL_VOLUME_DIM, VOXEL_VOLUME_DIM,
                    LIGHT_GRID_XZ, LIGHT_GRID_Y, LIGHT_GRID_XZ,
                    BLOCK_FOG_ENABLED,
                    String.format(Locale.ROOT, "%.1f", BLOCK_FOG_CALIBRATION)
            );
        }
    }

    public static int computeRenderWidth(int swapWidth) {
        return Math.max(1, (int) Math.floor(swapWidth * RENDER_SCALE));
    }

    public static int computeRenderHeight(int swapHeight) {
        return Math.max(1, (int) Math.floor(swapHeight * RENDER_SCALE));
    }

    private static int parseBurstCount(String spec) {
        if (spec == null || spec.isBlank()) {
            return 0;
        }
        int sep = spec.indexOf(':');
        if (sep <= 0) {
            return 0;
        }
        try {
            return Math.clamp(Integer.parseInt(spec.substring(0, sep).trim()), 1, 16);
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    private static String parseBurstPrefix(String spec) {
        if (spec == null || spec.isBlank()) {
            return "";
        }
        int sep = spec.indexOf(':');
        return (sep >= 0 && sep + 1 < spec.length()) ? spec.substring(sep + 1).trim() : "";
    }

    private static float parseOptionalFloat(String raw) {
        if (raw == null || raw.isBlank()) {
            return Float.NaN;
        }
        try {
            return Float.parseFloat(raw.trim());
        } catch (NumberFormatException e) {
            return Float.NaN;
        }
    }

    private static float parseScale(String raw) {
        try {
            float scale = Float.parseFloat(raw);
            return Math.max(0.25f, Math.min(1.0f, scale));
        } catch (NumberFormatException ignored) {
            return 0.5f;
        }
    }

    private static boolean parseJitterEnabled() {
        if (System.getProperty("vulkanmod.hybrid.jitter") != null) {
            return Boolean.getBoolean("vulkanmod.hybrid.jitter");
        }
        return UPSCALER_MODE != UpscalerMode.NONE;
    }

    private static boolean parseBooleanProperty(String key, boolean fallback) {
        String raw = System.getProperty(key);
        if (raw == null || raw.isBlank()) {
            return fallback;
        }
        return switch (raw.trim().toLowerCase(Locale.ROOT)) {
            case "true", "1", "yes", "on" -> true;
            case "false", "0", "no", "off" -> false;
            default -> fallback;
        };
    }

    private static float parseFloatClamped(String raw, float minVal, float maxVal) {
        return parseFloatClamped(raw, minVal, minVal, maxVal);
    }

    private static float parseFloatClamped(String raw, float fallback, float minVal, float maxVal) {
        if (raw == null || raw.isBlank()) {
            return fallback;
        }
        try {
            return Math.max(minVal, Math.min(maxVal, Float.parseFloat(raw.trim())));
        } catch (NumberFormatException ignored) {
            return fallback;
        }
    }

    private static int parseWindowDim(String spec, int index) {
        if (spec == null || spec.isBlank()) {
            return 0;
        }
        String[] parts = spec.trim().toLowerCase(Locale.ROOT).split("x");
        if (parts.length != 2 || index < 0 || index > 1) {
            return 0;
        }
        try {
            return Math.max(0, Integer.parseInt(parts[index].trim()));
        } catch (NumberFormatException ignored) {
            return 0;
        }
    }
}
