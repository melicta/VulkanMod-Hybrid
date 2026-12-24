package net.vulkanmod.config;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import net.vulkanmod.config.video.VideoModeSet;

import java.io.FileReader;
import java.io.IOException;
import java.lang.reflect.Modifier;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;

public class Config {
    public VideoModeSet.VideoMode videoMode = VideoModeSet.getDummy().getVideoMode();
    public int windowMode = 0;

    public int advCulling = 2;
    public boolean indirectDraw = true;

    public boolean uniqueOpaqueLayer = true;
    public boolean entityCulling = true;
    public int device = -1;
    public boolean useWayland = false;

    public int ambientOcclusion = 1;
    public int frameQueueSize = 2;
    public int builderThreads = 0;

    public boolean backFaceCulling = true;
    public boolean textureAnimations = true;

    public boolean hybridEnabled = true;
    public float hybridRenderScale = 0.5f;
    public String hybridUpscaler = "fsr3";
    public String hybridDlssPreset = "auto";
    public String hybridDlssPluginPath = "";
    public String hybridDlssLibDir = "";
    public float hybridSharpness = 0.2f;
    public boolean hybridJitter = true;
    public int hybridShadowResolution = 4096;
    public boolean hybridBlockFog = true;
    public float hybridBlockFogCalibration = 40.0f;
    public String hybridDebugView = "LIT";
    public String hybridRtMode = "hybrid";
    public int hybridRtRadius = 12;
    public boolean hybridRtPositionFetch = true;
    public String hybridRtOmm = "auto";
    public boolean hybridRtAsyncBuild = false;
    public boolean hybridRtSpecular = true;
    public boolean hybridRtSharc = true;
    public boolean hybridRtRainPuddles = true;
    public boolean hybridGpuRain = true;
    public float hybridRainDensity = 1.0f;
    public String hybridCloudQuality = "balanced";
    public boolean hybridDynamicWeather = true;
    public float hybridCloudCoverageBias = 0.0f;
    public float hybridSunAngularScale = 1.8f;
    public boolean hybridCloudShadows = true;
    public boolean hybridAtmoAsync = false;

    public void write() {
        Path parent = CONFIG_PATH.getParent();
        if (parent != null && !Files.exists(parent)) {
            try {
                Files.createDirectories(parent);
            } catch (IOException e) {
                e.printStackTrace();
            }
        }

        try {
            Files.write(CONFIG_PATH, Collections.singleton(GSON.toJson(this)));
        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    private static Path CONFIG_PATH;

    private static final Gson GSON = new GsonBuilder()
            .setPrettyPrinting()
            .excludeFieldsWithModifiers(Modifier.PRIVATE)
            .create();

    public static Config load(Path path) {
        Config config;
        Config.CONFIG_PATH = path;

        if (Files.exists(path)) {
            try (FileReader fileReader = new FileReader(path.toFile())) {
                config = GSON.fromJson(fileReader, Config.class);
            } catch (IOException exception) {
                throw new RuntimeException(exception.getMessage());
            }
            if (config == null) {
                config = new Config();
            }
        }
        else {
            config = new Config();
            config.write();
        }

        return config;
    }
}
