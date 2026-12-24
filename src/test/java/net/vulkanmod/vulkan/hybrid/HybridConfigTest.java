package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.config.Config;
import net.vulkanmod.vulkan.device.DeviceManager;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HybridConfigTest {

    @Test
    void computeRenderDimensionsAtHalfScale() {
        float prev = HybridConfig.RENDER_SCALE;
        try {
            HybridConfig.RENDER_SCALE = 0.5f;
            assertEquals(1720, HybridConfig.computeRenderWidth(3440));
            assertEquals(720, HybridConfig.computeRenderHeight(1440));
            assertEquals(960, HybridConfig.computeRenderWidth(1920));
            assertEquals(540, HybridConfig.computeRenderHeight(1080));
        } finally {
            HybridConfig.RENDER_SCALE = prev;
        }
    }

    @Test
    void computeRenderDimensionsRoundEvenForOddDisplaySizes() {
        float prev = HybridConfig.RENDER_SCALE;
        try {
            HybridConfig.RENDER_SCALE = 0.5f;
            int oddW = HybridConfig.computeRenderWidth(3441);
            int oddH = HybridConfig.computeRenderHeight(1441);
            assertEquals(0, oddW % 2, "render width must be even");
            assertEquals(0, oddH % 2, "render height must be even");
            assertEquals(1720, oddW);
            assertEquals(720, oddH);

            HybridConfig.RENDER_SCALE = 0.75f;
            int w75 = HybridConfig.computeRenderWidth(1921);
            int h75 = HybridConfig.computeRenderHeight(1081);
            assertEquals(0, w75 % 2, "render width must be even");
            assertEquals(0, h75 % 2, "render height must be even");
            assertEquals(1440, w75);
            assertEquals(810, h75);
        } finally {
            HybridConfig.RENDER_SCALE = prev;
        }
    }

    @Test
    void computeRenderDimensionsClampToValidEvenBounds() {
        float prev = HybridConfig.RENDER_SCALE;
        try {
            HybridConfig.RENDER_SCALE = 0.0f;
            assertEquals(2, HybridConfig.computeRenderWidth(1920));
            assertEquals(2, HybridConfig.computeRenderHeight(1080));
            assertEquals(2, HybridConfig.computeRenderWidth(1));
            assertEquals(2, HybridConfig.computeRenderHeight(0));
            assertEquals(2, HybridConfig.computeRenderWidth(-50));

            HybridConfig.RENDER_SCALE = 2.5f;
            assertEquals(1920, HybridConfig.computeRenderWidth(1921));
            assertEquals(1080, HybridConfig.computeRenderHeight(1081));

            HybridConfig.RENDER_SCALE = 1.0f;
            assertEquals(3440, HybridConfig.computeRenderWidth(3440));
            assertEquals(1440, HybridConfig.computeRenderHeight(1440));
            assertEquals(2, HybridConfig.computeRenderWidth(3));
            assertTrue(HybridConfig.computeRenderWidth(3) <= 3);
        } finally {
            HybridConfig.RENDER_SCALE = prev;
        }
    }

    @Test
    void debugViewParseHandlesAllValuesAndFallbacks() {
        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse(null));
        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse(""));
        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse("   "));
        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse("unknown"));

        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse("lit"));
        assertEquals(HybridConfig.DebugView.QUAD, HybridConfig.DebugView.parse("QUAD"));
        assertEquals(HybridConfig.DebugView.ALBEDO, HybridConfig.DebugView.parse("  albedo "));
        assertEquals(HybridConfig.DebugView.NORMAL, HybridConfig.DebugView.parse("Normal"));
        assertEquals(HybridConfig.DebugView.MOTION, HybridConfig.DebugView.parse("motion"));
        assertEquals(HybridConfig.DebugView.EMISSIVE, HybridConfig.DebugView.parse("emissive"));
        assertEquals(HybridConfig.DebugView.SHADOW, HybridConfig.DebugView.parse("shadow"));
        assertEquals(HybridConfig.DebugView.VOXEL, HybridConfig.DebugView.parse("voxel"));
        assertEquals(HybridConfig.DebugView.GI, HybridConfig.DebugView.parse("GI"));
        assertEquals(HybridConfig.DebugView.SUN, HybridConfig.DebugView.parse("sun"));
    }

    @Test
    void upscalerModeParseHandlesAliasesAndFallbacks() {
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse(null));
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse(""));
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse("   "));
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse("unknown"));
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse("FSR3"));

        assertEquals(HybridConfig.UpscalerMode.DLSS, HybridConfig.UpscalerMode.parse("dlss"));
        assertEquals(HybridConfig.UpscalerMode.DLSS, HybridConfig.UpscalerMode.parse("  DLSS3 "));

        assertEquals(HybridConfig.UpscalerMode.NONE, HybridConfig.UpscalerMode.parse("none"));
        assertEquals(HybridConfig.UpscalerMode.NONE, HybridConfig.UpscalerMode.parse("off"));
        assertEquals(HybridConfig.UpscalerMode.NONE, HybridConfig.UpscalerMode.parse("BILINEAR"));
    }

    @Test
    void configDefaultsEnableHybridAndInitializeDlssOverridesEmpty() {
        Config config = new Config();
        assertTrue(config.hybridEnabled);
        assertTrue(config.hybridGpuRain);
        assertEquals(1.0f, config.hybridRainDensity, 1e-6f);
        assertEquals("fsr3", config.hybridUpscaler);
        assertEquals("", config.hybridDlssPluginPath);
        assertEquals("", config.hybridDlssLibDir);
    }

    @Test
    void resolveDlssPluginPathPriorityWindowsAndLinux(@TempDir Path tempDir) throws IOException {
        testPluginPriority(tempDir.resolve("win"), true, "vulkanmod_dlss_plugin.dll");
        testPluginPriority(tempDir.resolve("linux"), false, "libvulkanmod_dlss_plugin.so");
    }

    private static void testPluginPriority(Path gameDir, boolean windows, String pluginFileName) throws IOException {
        Path explicitFile = gameDir.resolve("custom").resolve("explicit_" + pluginFileName);
        Path envFile = gameDir.resolve("custom").resolve("env_" + pluginFileName);
        Path dlssDirFile = gameDir.resolve("config/vulkanmod/dlss").resolve(pluginFileName);
        Path configDirFile = gameDir.resolve("config/vulkanmod").resolve(pluginFileName);
        Path modsDirFile = gameDir.resolve("mods").resolve(pluginFileName);
        Path nativesDirFile = gameDir.resolve("natives").resolve(pluginFileName);

        Files.createDirectories(explicitFile.getParent());
        Files.createDirectories(dlssDirFile.getParent());
        Files.createDirectories(configDirFile.getParent());
        Files.createDirectories(modsDirFile.getParent());
        Files.createDirectories(nativesDirFile.getParent());

        Files.writeString(nativesDirFile, "natives");
        assertEquals(
                nativesDirFile.toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssPluginPath("", "", gameDir, windows)
        );

        Files.writeString(modsDirFile, "mods");
        assertEquals(
                modsDirFile.toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssPluginPath("", "", gameDir, windows)
        );

        Files.writeString(configDirFile, "config");
        assertEquals(
                configDirFile.toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssPluginPath("", "", gameDir, windows)
        );

        Files.writeString(dlssDirFile, "dlss");
        assertEquals(
                dlssDirFile.toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssPluginPath("", "", gameDir, windows)
        );

        Files.writeString(envFile, "env");
        assertEquals(
                envFile.toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssPluginPath("", envFile.toString(), gameDir, windows)
        );

        Files.writeString(explicitFile, "explicit");
        assertEquals(
                explicitFile.toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssPluginPath(explicitFile.toString(), envFile.toString(), gameDir, windows)
        );

        assertEquals(
                "",
                NativeUpscaler.resolveDlssPluginPath("", "", gameDir.resolve("missing"), windows)
        );
    }

    @Test
    void resolveDlssLibDirAutoDiscoveryWindowsAndLinux(@TempDir Path tempDir) throws IOException {
        Path winGameDir = tempDir.resolve("win_game");
        Path winPlugin = winGameDir.resolve("config/vulkanmod/dlss/vulkanmod_dlss_plugin.dll");
        Path winModsDir = winGameDir.resolve("mods");
        Path winRuntime = winModsDir.resolve("NVNGX_DLSS.DLL");
        Files.createDirectories(winPlugin.getParent());
        Files.createDirectories(winModsDir);
        Files.writeString(winPlugin, "plugin");
        // Without runtime binary, falls back to plugin parent directory.
        assertEquals(
                winPlugin.getParent().toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssLibDir("", "", winPlugin.toString(), winGameDir, true)
        );
        // With nvngx_dlss.dll in mods/, detects mods/.
        Files.writeString(winRuntime, "ngx");
        assertEquals(
                winModsDir.toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssLibDir("", "", winPlugin.toString(), winGameDir, true)
        );

        Path linuxGameDir = tempDir.resolve("linux_game");
        Path linuxPlugin = linuxGameDir.resolve("config/vulkanmod/dlss/libvulkanmod_dlss_plugin.so");
        Path linuxNativesDir = linuxGameDir.resolve("natives");
        Path linuxRuntime = linuxNativesDir.resolve("libnvidia-ngx-dlss.so.3.7.0");
        Files.createDirectories(linuxPlugin.getParent());
        Files.createDirectories(linuxNativesDir);
        Files.writeString(linuxPlugin, "plugin");
        Files.writeString(linuxRuntime, "ngx");
        assertEquals(
                linuxNativesDir.toAbsolutePath().normalize().toString(),
                NativeUpscaler.resolveDlssLibDir("", "", linuxPlugin.toString(), linuxGameDir, false)
        );
    }

    @Test
    void setEnabledUpdatesRuntimeFlagWithoutRenderer() {
        boolean prev = HybridConfig.ENABLED;
        try {
            HybridConfig.setEnabled(false);
            assertFalse(HybridConfig.ENABLED);
            HybridConfig.setEnabled(true);
            assertTrue(HybridConfig.ENABLED);
        } finally {
            HybridConfig.ENABLED = prev;
        }
    }

    @Test
    void setUpscalerModeAndDlssPresetUpdateRuntimeFields() {
        HybridConfig.UpscalerMode prevMode = HybridConfig.UPSCALER_MODE;
        String prevPreset = HybridConfig.DLSS_PRESET;
        try {
            HybridConfig.setUpscalerMode(HybridConfig.UpscalerMode.DLSS);
            assertEquals(HybridConfig.UpscalerMode.DLSS, HybridConfig.UPSCALER_MODE);
            HybridConfig.setUpscalerMode(HybridConfig.UpscalerMode.NONE);
            assertEquals(HybridConfig.UpscalerMode.NONE, HybridConfig.UPSCALER_MODE);
            HybridConfig.setUpscalerMode(null);
            assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UPSCALER_MODE);

            HybridConfig.setDlssPreset("K");
            assertEquals("k", HybridConfig.DLSS_PRESET);
            HybridConfig.setDlssPreset("  ");
            assertEquals("auto", HybridConfig.DLSS_PRESET);
        } finally {
            HybridConfig.UPSCALER_MODE = prevMode;
            HybridConfig.DLSS_PRESET = prevPreset;
        }
    }

    @Test
    void setShadowResolutionClampsAndUpdatesRuntimeField() {
        int prev = HybridConfig.SHADOW_RESOLUTION;
        try {
            HybridConfig.setShadowResolution(2048);
            assertEquals(2048, HybridConfig.SHADOW_RESOLUTION);
            HybridConfig.setShadowResolution(8192);
            assertEquals(8192, HybridConfig.SHADOW_RESOLUTION);
            HybridConfig.setShadowResolution(256);
            assertEquals(1024, HybridConfig.SHADOW_RESOLUTION);
            HybridConfig.setShadowResolution(16384);
            assertEquals(8192, HybridConfig.SHADOW_RESOLUTION);
        } finally {
            HybridConfig.SHADOW_RESOLUTION = prev;
        }
    }

    @Test
    void rtModeAndOmmModeParseAndDefaultsAreTuringSafe() {
        assertEquals(HybridConfig.RtMode.HYBRID, HybridConfig.RtMode.parse(null));
        assertEquals(HybridConfig.RtMode.HYBRID, HybridConfig.RtMode.parse(""));
        assertEquals(HybridConfig.RtMode.HYBRID, HybridConfig.RtMode.parse("unknown"));
        assertEquals(HybridConfig.RtMode.HYBRID, HybridConfig.RtMode.parse("hybrid"));
        assertEquals(HybridConfig.RtMode.OFF, HybridConfig.RtMode.parse("off"));
        assertEquals(HybridConfig.RtMode.OFF, HybridConfig.RtMode.parse("false"));
        assertEquals(HybridConfig.RtMode.OFF, HybridConfig.RtMode.parse("none"));
        assertEquals(HybridConfig.RtMode.FULL, HybridConfig.RtMode.parse("full"));
        assertEquals(HybridConfig.RtMode.FULL, HybridConfig.RtMode.parse("FULL"));
        assertEquals(HybridConfig.RtMode.FULL, HybridConfig.RtMode.parse("rt_sun"));

        assertEquals(HybridConfig.RtOmmMode.AUTO, HybridConfig.RtOmmMode.parse(null));
        assertEquals(HybridConfig.RtOmmMode.AUTO, HybridConfig.RtOmmMode.parse("auto"));
        assertEquals(HybridConfig.RtOmmMode.ON, HybridConfig.RtOmmMode.parse("on"));
        assertEquals(HybridConfig.RtOmmMode.ON, HybridConfig.RtOmmMode.parse("force"));
        assertEquals(HybridConfig.RtOmmMode.OFF, HybridConfig.RtOmmMode.parse("OFF"));
        assertEquals(HybridConfig.RtOmmMode.OFF, HybridConfig.RtOmmMode.parse("disabled"));

        Config config = new Config();
        assertEquals("hybrid", config.hybridRtMode);
        assertEquals(12, config.hybridRtRadius);
        assertTrue(config.hybridRtPositionFetch);
        assertEquals("auto", config.hybridRtOmm);
        assertFalse(config.hybridRtAsyncBuild);
        assertTrue(config.hybridRtSpecular);
        assertTrue(config.hybridRtSharc);
        assertTrue(config.hybridRtRainPuddles);
    }

    @Test
    void rtOptionSettersClampAndUpdateRuntimeFields() {
        int prevRadius = HybridConfig.RT_RADIUS_CHUNKS;
        boolean prevPuddles = HybridConfig.RT_RAIN_PUDDLES_ENABLED;
        boolean prevPosFetch = HybridConfig.RT_POSITION_FETCH;
        HybridConfig.RtOmmMode prevOmm = HybridConfig.RT_OMM_MODE;
        boolean prevAsync = HybridConfig.RT_ASYNC_BUILD;
        try {
            HybridConfig.setRtRadiusChunks(16);
            assertEquals(16, HybridConfig.RT_RADIUS_CHUNKS);
            HybridConfig.setRtRadiusChunks(2);
            assertEquals(6, HybridConfig.RT_RADIUS_CHUNKS);
            HybridConfig.setRtRadiusChunks(32);
            assertEquals(20, HybridConfig.RT_RADIUS_CHUNKS);

            HybridConfig.setRtRainPuddlesEnabled(false);
            assertFalse(HybridConfig.RT_RAIN_PUDDLES_ENABLED);
            HybridConfig.setRtRainPuddlesEnabled(true);
            assertTrue(HybridConfig.RT_RAIN_PUDDLES_ENABLED);

            HybridConfig.setRtPositionFetch(false);
            assertFalse(HybridConfig.RT_POSITION_FETCH);
            HybridConfig.setRtPositionFetch(true);
            assertTrue(HybridConfig.RT_POSITION_FETCH);

            HybridConfig.setRtOmmMode(HybridConfig.RtOmmMode.ON);
            assertEquals(HybridConfig.RtOmmMode.ON, HybridConfig.RT_OMM_MODE);
            HybridConfig.setRtOmmMode(HybridConfig.RtOmmMode.OFF);
            assertEquals(HybridConfig.RtOmmMode.OFF, HybridConfig.RT_OMM_MODE);
            HybridConfig.setRtOmmMode(null);
            assertEquals(HybridConfig.RtOmmMode.AUTO, HybridConfig.RT_OMM_MODE);

            HybridConfig.setRtAsyncBuild(true);
            assertTrue(HybridConfig.RT_ASYNC_BUILD);
            HybridConfig.setRtAsyncBuild(false);
            assertFalse(HybridConfig.RT_ASYNC_BUILD);
        } finally {
            HybridConfig.RT_RADIUS_CHUNKS = prevRadius;
            HybridConfig.RT_RAIN_PUDDLES_ENABLED = prevPuddles;
            HybridConfig.RT_POSITION_FETCH = prevPosFetch;
            HybridConfig.RT_OMM_MODE = prevOmm;
            HybridConfig.RT_ASYNC_BUILD = prevAsync;
        }
    }

    @Test
    void rtSpecularAndSharcActiveHelpersTrackFlagsAndRtAvailability() {
        boolean prevEnabled = HybridConfig.ENABLED;
        boolean prevRayQuery = DeviceManager.rayQuerySupported;
        HybridConfig.RtMode prevMode = HybridConfig.RT_MODE;
        boolean prevSpec = HybridConfig.RT_SPECULAR_ENABLED;
        boolean prevSharc = HybridConfig.RT_SHARC_ENABLED;
        try {
            HybridConfig.ENABLED = true;
            DeviceManager.rayQuerySupported = true;
            HybridConfig.RT_MODE = HybridConfig.RtMode.HYBRID;
            HybridConfig.RT_SPECULAR_ENABLED = true;
            HybridConfig.RT_SHARC_ENABLED = true;
            assertTrue(HybridConfig.isRtSpecularActive());
            assertTrue(HybridConfig.isRtSharcActive());

            HybridConfig.RT_SPECULAR_ENABLED = false;
            assertFalse(HybridConfig.isRtSpecularActive());
            assertTrue(HybridConfig.isRtSharcActive());

            HybridConfig.RT_SHARC_ENABLED = false;
            assertFalse(HybridConfig.isRtSpecularActive());
            assertFalse(HybridConfig.isRtSharcActive());

            HybridConfig.RT_SPECULAR_ENABLED = true;
            HybridConfig.RT_SHARC_ENABLED = true;
            HybridConfig.RT_MODE = HybridConfig.RtMode.OFF;
            assertFalse(HybridConfig.isRtSpecularActive());
            assertFalse(HybridConfig.isRtSharcActive());

            HybridConfig.RT_MODE = HybridConfig.RtMode.FULL;
            assertTrue(HybridConfig.isRtSpecularActive());
            assertTrue(HybridConfig.isRtSharcActive());

            DeviceManager.rayQuerySupported = false;
            assertFalse(HybridConfig.isRtSpecularActive());
            assertFalse(HybridConfig.isRtSharcActive());
        } finally {
            HybridConfig.ENABLED = prevEnabled;
            DeviceManager.rayQuerySupported = prevRayQuery;
            HybridConfig.RT_MODE = prevMode;
            HybridConfig.RT_SPECULAR_ENABLED = prevSpec;
            HybridConfig.RT_SHARC_ENABLED = prevSharc;
        }
    }

    @Test
    void specularPassActiveEvenWhenRtModeOff() {
        boolean prevEnabled = HybridConfig.ENABLED;
        boolean prevRayQuery = DeviceManager.rayQuerySupported;
        HybridConfig.RtMode prevMode = HybridConfig.RT_MODE;
        boolean prevSpec = HybridConfig.RT_SPECULAR_ENABLED;
        try {
            HybridConfig.ENABLED = true;
            DeviceManager.rayQuerySupported = true;
            HybridConfig.RT_MODE = HybridConfig.RtMode.OFF;
            HybridConfig.RT_SPECULAR_ENABLED = true;
            assertTrue(HybridConfig.isSpecularPassActive());
            assertFalse(HybridConfig.isRtSpecularActive());
        } finally {
            HybridConfig.ENABLED = prevEnabled;
            DeviceManager.rayQuerySupported = prevRayQuery;
            HybridConfig.RT_MODE = prevMode;
            HybridConfig.RT_SPECULAR_ENABLED = prevSpec;
        }
    }

    @Test
    void rtShadowSkipHelpersTrackModeAndAvailability() {
        boolean prevEnabled = HybridConfig.ENABLED;
        boolean prevRayQuery = DeviceManager.rayQuerySupported;
        HybridConfig.RtMode prevMode = HybridConfig.RT_MODE;
        try {
            HybridConfig.ENABLED = true;
            DeviceManager.rayQuerySupported = true;

            HybridConfig.RT_MODE = HybridConfig.RtMode.OFF;
            assertFalse(HybridConfig.isRtActive());
            assertFalse(HybridConfig.isRtFullSun());
            assertFalse(HybridConfig.skipFarAndColoredShadows());
            assertFalse(HybridConfig.skipNearShadowMap());

            HybridConfig.RT_MODE = HybridConfig.RtMode.HYBRID;
            assertTrue(HybridConfig.isRtActive());
            assertFalse(HybridConfig.isRtFullSun());
            assertTrue(HybridConfig.skipFarAndColoredShadows());
            assertFalse(HybridConfig.skipNearShadowMap());

            HybridConfig.RT_MODE = HybridConfig.RtMode.FULL;
            assertTrue(HybridConfig.isRtActive());
            assertTrue(HybridConfig.isRtFullSun());
            assertTrue(HybridConfig.skipFarAndColoredShadows());
            assertTrue(HybridConfig.skipNearShadowMap());

            DeviceManager.rayQuerySupported = false;
            assertFalse(HybridConfig.isRtActive());
            assertFalse(HybridConfig.isRtFullSun());
            assertFalse(HybridConfig.skipFarAndColoredShadows());
            assertFalse(HybridConfig.skipNearShadowMap());

            DeviceManager.rayQuerySupported = true;
            HybridConfig.ENABLED = false;
            assertFalse(HybridConfig.isRtActive());
            assertFalse(HybridConfig.isRtFullSun());
            assertFalse(HybridConfig.skipFarAndColoredShadows());
            assertFalse(HybridConfig.skipNearShadowMap());
        } finally {
            HybridConfig.ENABLED = prevEnabled;
            DeviceManager.rayQuerySupported = prevRayQuery;
            HybridConfig.RT_MODE = prevMode;
        }
    }

    @Test
    void cloudQualityParseHandlesAliasesFallbacksAndPresets() {
        assertEquals(HybridConfig.CloudQuality.BALANCED, HybridConfig.CloudQuality.parse(null));
        assertEquals(HybridConfig.CloudQuality.BALANCED, HybridConfig.CloudQuality.parse(""));
        assertEquals(HybridConfig.CloudQuality.BALANCED, HybridConfig.CloudQuality.parse("   "));
        assertEquals(HybridConfig.CloudQuality.BALANCED, HybridConfig.CloudQuality.parse("unknown"));
        assertEquals(HybridConfig.CloudQuality.BALANCED, HybridConfig.CloudQuality.parse("balanced"));

        assertEquals(HybridConfig.CloudQuality.PERFORMANCE, HybridConfig.CloudQuality.parse("perf"));
        assertEquals(HybridConfig.CloudQuality.PERFORMANCE, HybridConfig.CloudQuality.parse("PERFORMANCE"));
        assertEquals(HybridConfig.CloudQuality.PERFORMANCE, HybridConfig.CloudQuality.parse("  low "));

        assertEquals(HybridConfig.CloudQuality.HIGH, HybridConfig.CloudQuality.parse("high"));
        assertEquals(HybridConfig.CloudQuality.HIGH, HybridConfig.CloudQuality.parse("ULTRA"));

        assertEquals(2, HybridConfig.CloudQuality.PERFORMANCE.scaleDiv);
        assertEquals(2, HybridConfig.CloudQuality.PERFORMANCE.checkerDim);
        assertTrue(HybridConfig.CloudQuality.PERFORMANCE.useCheckerboard);
        assertEquals(24, HybridConfig.CloudQuality.PERFORMANCE.maxSteps);
        assertFalse(HybridConfig.CloudQuality.PERFORMANCE.enableCongestus);

        assertEquals(1, HybridConfig.CloudQuality.BALANCED.scaleDiv);
        assertEquals(2, HybridConfig.CloudQuality.BALANCED.checkerDim);
        assertTrue(HybridConfig.CloudQuality.BALANCED.useCheckerboard);
        assertEquals(32, HybridConfig.CloudQuality.BALANCED.maxSteps);
        assertTrue(HybridConfig.CloudQuality.BALANCED.enableCongestus);

        assertEquals(1, HybridConfig.CloudQuality.HIGH.scaleDiv);
        assertEquals(2, HybridConfig.CloudQuality.HIGH.checkerDim);
        assertTrue(HybridConfig.CloudQuality.HIGH.useCheckerboard);
        assertEquals(48, HybridConfig.CloudQuality.HIGH.maxSteps);
        assertTrue(HybridConfig.CloudQuality.HIGH.enableCongestus);
    }

    @Test
    void atmosphereAndCloudConfigDefaultsMatchContract() {
        Config config = new Config();
        assertEquals("balanced", config.hybridCloudQuality);
        assertTrue(config.hybridDynamicWeather);
        assertEquals(0.0f, config.hybridCloudCoverageBias, 1e-6f);
        assertEquals(1.8f, config.hybridSunAngularScale, 1e-6f);
        assertTrue(config.hybridCloudShadows);
        assertFalse(config.hybridAtmoAsync);
    }

    @Test
    void atmosphereAndCloudSettersClampAndHandleNullFallback() {
        HybridConfig.CloudQuality prevQuality = HybridConfig.CLOUD_QUALITY;
        boolean prevWeather = HybridConfig.DYNAMIC_WEATHER_ENABLED;
        float prevBias = HybridConfig.CLOUD_COVERAGE_BIAS;
        float prevSunScale = HybridConfig.SUN_ANGULAR_SCALE;
        boolean prevShadows = HybridConfig.CLOUD_SHADOWS_ENABLED;
        boolean prevAsync = HybridConfig.ATMO_ASYNC_COMPUTE;
        try {
            HybridConfig.setCloudQuality(HybridConfig.CloudQuality.PERFORMANCE);
            assertEquals(HybridConfig.CloudQuality.PERFORMANCE, HybridConfig.CLOUD_QUALITY);
            HybridConfig.setCloudQuality(HybridConfig.CloudQuality.HIGH);
            assertEquals(HybridConfig.CloudQuality.HIGH, HybridConfig.CLOUD_QUALITY);
            HybridConfig.setCloudQuality(null);
            assertEquals(HybridConfig.CloudQuality.BALANCED, HybridConfig.CLOUD_QUALITY);

            HybridConfig.setDynamicWeatherEnabled(false);
            assertFalse(HybridConfig.DYNAMIC_WEATHER_ENABLED);
            HybridConfig.setDynamicWeatherEnabled(true);
            assertTrue(HybridConfig.DYNAMIC_WEATHER_ENABLED);

            HybridConfig.setCloudCoverageBias(0.25f);
            assertEquals(0.25f, HybridConfig.CLOUD_COVERAGE_BIAS, 1e-6f);
            HybridConfig.setCloudCoverageBias(-2.0f);
            assertEquals(-0.5f, HybridConfig.CLOUD_COVERAGE_BIAS, 1e-6f);
            HybridConfig.setCloudCoverageBias(2.0f);
            assertEquals(0.5f, HybridConfig.CLOUD_COVERAGE_BIAS, 1e-6f);
            HybridConfig.setCloudCoverageBias(Float.NaN);
            assertEquals(0.0f, HybridConfig.CLOUD_COVERAGE_BIAS, 1e-6f);
            HybridConfig.setCloudCoverageBias(Float.POSITIVE_INFINITY);
            assertEquals(0.0f, HybridConfig.CLOUD_COVERAGE_BIAS, 1e-6f);

            HybridConfig.setSunAngularScale(2.5f);
            assertEquals(2.5f, HybridConfig.SUN_ANGULAR_SCALE, 1e-6f);
            HybridConfig.setSunAngularScale(0.1f);
            assertEquals(1.0f, HybridConfig.SUN_ANGULAR_SCALE, 1e-6f);
            HybridConfig.setSunAngularScale(9.0f);
            assertEquals(3.0f, HybridConfig.SUN_ANGULAR_SCALE, 1e-6f);
            HybridConfig.setSunAngularScale(Float.NaN);
            assertEquals(1.8f, HybridConfig.SUN_ANGULAR_SCALE, 1e-6f);

            HybridConfig.setCloudShadowsEnabled(false);
            assertFalse(HybridConfig.CLOUD_SHADOWS_ENABLED);
            HybridConfig.setCloudShadowsEnabled(true);
            assertTrue(HybridConfig.CLOUD_SHADOWS_ENABLED);

            HybridConfig.setAtmoAsyncCompute(true);
            assertTrue(HybridConfig.ATMO_ASYNC_COMPUTE);
            HybridConfig.setAtmoAsyncCompute(false);
            assertFalse(HybridConfig.ATMO_ASYNC_COMPUTE);
        } finally {
            HybridConfig.CLOUD_QUALITY = prevQuality;
            HybridConfig.DYNAMIC_WEATHER_ENABLED = prevWeather;
            HybridConfig.CLOUD_COVERAGE_BIAS = prevBias;
            HybridConfig.SUN_ANGULAR_SCALE = prevSunScale;
            HybridConfig.CLOUD_SHADOWS_ENABLED = prevShadows;
            HybridConfig.ATMO_ASYNC_COMPUTE = prevAsync;
        }
    }
}
