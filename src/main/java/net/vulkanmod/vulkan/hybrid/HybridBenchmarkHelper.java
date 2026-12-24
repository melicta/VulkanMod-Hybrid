package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.NetherPortalBlock;
import net.minecraft.world.level.block.RedstoneLampBlock;
import net.minecraft.world.level.block.SlabBlock;
import net.minecraft.world.level.block.SnowLayerBlock;
import net.minecraft.world.level.block.StairBlock;
import net.minecraft.world.level.block.WallTorchBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.SlabType;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.level.levelgen.Heightmap;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;

import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Opt-in benchmark scene setup helper activated only when {@code -Dvulkanmod.hybrid.benchScene=...}
 * is specified. Configures deterministic camera/lighting/world geometry for 3440x1440 profiling.
 */
public final class HybridBenchmarkHelper {

    private static final int WARMUP_RESET_FRAME = 80;

    private static final AtomicBoolean sceneScheduled = new AtomicBoolean(false);
    private static final AtomicBoolean crossDimTeleportIssued = new AtomicBoolean(false);
    private static final AtomicBoolean deathKillIssued = new AtomicBoolean(false);
    private static final AtomicBoolean deathRespawnIssued = new AtomicBoolean(false);
    private static volatile boolean sceneBuilt = false;
    private static volatile boolean crossDimActive = false;
    private static int deathRespawnTick = 0;
    private static boolean statsReset = false;
    private static boolean optionsSaved = false;
    private static boolean savedPauseOnLostFocus = false;
    private static boolean savedVsync = false;
    private static int savedFramerateLimit = 120;
    private static boolean renderDistanceSaved = false;
    private static int savedRenderDistance = 12;
    private static volatile double targetX = 0.5;
    private static volatile double targetY = 80.0;
    private static volatile double targetZ = 0.5;
    private static volatile float targetYaw = 0.0f;
    private static volatile float targetPitch = 5.0f;
    private static volatile long lockedDayTime = 3500L;
    private static volatile float activeSceneRain = -1.0f;
    private static volatile float activeSceneThunder = -1.0f;
    private static volatile int activeSceneMoonPhase = -1;
    private static volatile float activeSceneCloudCoverage = -1.0f;
    private static volatile float activeSceneCloudType = -1.0f;
    private static volatile float activeSceneWindSpeed = -1.0f;

    private HybridBenchmarkHelper() {
    }

    public static float getActiveSceneRain() {
        return activeSceneRain;
    }

    public static float getActiveSceneThunder() {
        return activeSceneThunder;
    }

    public static int getActiveSceneMoonPhase() {
        return activeSceneMoonPhase;
    }

    public static float getActiveSceneCloudCoverage() {
        return activeSceneCloudCoverage;
    }

    public static float getActiveSceneCloudType() {
        return activeSceneCloudType;
    }

    public static float getActiveSceneWindSpeed() {
        return activeSceneWindSpeed;
    }

    public static void reset() {
        sceneScheduled.set(false);
        crossDimTeleportIssued.set(false);
        crossDimActive = false;
        deathKillIssued.set(false);
        deathRespawnIssued.set(false);
        deathRespawnTick = 0;
        sceneBuilt = false;
        statsReset = false;
        activeSceneRain = -1.0f;
        activeSceneThunder = -1.0f;
        activeSceneMoonPhase = -1;
        activeSceneCloudCoverage = -1.0f;
        activeSceneCloudType = -1.0f;
        activeSceneWindSpeed = -1.0f;
        restoreOptionsIfSaved();
    }

    private static void restoreOptionsIfSaved() {
        Minecraft mc = Minecraft.getInstance();
        if (mc == null || mc.options == null) {
            return;
        }
        if (optionsSaved) {
            mc.options.pauseOnLostFocus = savedPauseOnLostFocus;
            mc.options.enableVsync().set(savedVsync);
            Vulkan.setVsync(savedVsync);
            mc.options.framerateLimit().set(savedFramerateLimit);
            optionsSaved = false;
        }
        if (renderDistanceSaved) {
            mc.options.renderDistance().set(savedRenderDistance);
            renderDistanceSaved = false;
        }
    }

    public static void onRenderLevelHead(HybridWorldRenderer hybrid) {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer clientPlayer = mc.player;
        if (clientPlayer == null) {
            return;
        }

        if (!HybridConfig.BENCH_SCENE.isBlank() || HybridConfig.AUTO_QUIT) {
            if (!optionsSaved) {
                savedPauseOnLostFocus = mc.options.pauseOnLostFocus;
                savedVsync = mc.options.enableVsync().get();
                savedFramerateLimit = mc.options.framerateLimit().get();
                optionsSaved = true;
            }
            mc.options.pauseOnLostFocus = false;
            boolean isDeathTest = "death_respawn".equals(HybridConfig.BENCH_SCENE);
            if (mc.screen != null && !(isDeathTest && deathKillIssued.get() && !deathRespawnIssued.get())) {
                mc.setScreen(null);
            }
            if (mc.options.enableVsync().get()) {
                mc.options.enableVsync().set(false);
                Vulkan.setVsync(false);
            }
            if (mc.options.framerateLimit().get() < 260) {
                mc.options.framerateLimit().set(260);
            }
            if (Renderer.getInstance().getSwapChain().isVsync()) {
                Vulkan.setVsync(false);
            }
        }

        if (HybridConfig.BENCH_SCENE.isBlank()) {
            return;
        }

        if ("nether".equals(HybridConfig.BENCH_SCENE) || "end".equals(HybridConfig.BENCH_SCENE)) {
            boolean inDest = crossDimActive && mc.level != null
                    && (("nether".equals(HybridConfig.BENCH_SCENE) && mc.level.dimension() == Level.NETHER)
                    || ("end".equals(HybridConfig.BENCH_SCENE) && mc.level.dimension() == Level.END));
            if (inDest) {
                float yaw = Float.isNaN(HybridConfig.TEST_YAW) ? targetYaw : HybridConfig.TEST_YAW;
                float pitch = Float.isNaN(HybridConfig.TEST_PITCH) ? targetPitch : HybridConfig.TEST_PITCH;
                clientPlayer.setPos(targetX, targetY, targetZ);
                clientPlayer.xo = targetX;
                clientPlayer.yo = targetY;
                clientPlayer.zo = targetZ;
                clientPlayer.setDeltaMovement(0.0, 0.0, 0.0);
                clientPlayer.setYRot(yaw);
                clientPlayer.yRotO = yaw;
                clientPlayer.setXRot(pitch);
                clientPlayer.xRotO = pitch;
                clientPlayer.getAbilities().flying = true;
                if (hybrid != null && !statsReset && hybrid.getWorldFrameCounter() >= WARMUP_RESET_FRAME) {
                    statsReset = true;
                    GpuPassProfiler profiler = GpuPassProfiler.getInstance();
                    if (profiler != null) {
                        profiler.resetBenchStats();
                    }
                    Initializer.LOGGER.info("[HybridBench] Warmup complete at frame {} in {}",
                            hybrid.getWorldFrameCounter(), mc.level.dimension());
                }
                return;
            }
        }

        MinecraftServer server = mc.getSingleplayerServer();
        if (server == null) {
            return;
        }

        if ("death_respawn".equals(HybridConfig.BENCH_SCENE)) {
            if (hybrid != null && hybrid.getWorldFrameCounter() >= 30 && deathKillIssued.compareAndSet(false, true)) {
                server.execute(() -> {
                    if (!server.getPlayerList().getPlayers().isEmpty()) {
                        ServerPlayer sp = server.getPlayerList().getPlayers().get(0);
                        ServerLevel sl = sp.level();
                        sp.setGameMode(GameType.SURVIVAL);
                        sp.kill(sl);
                        Initializer.LOGGER.info("[HybridBench] death_respawn: killed player on server in {}", sl.dimension());
                    }
                });
            }
            if (deathKillIssued.get() && !deathRespawnIssued.get()) {
                deathRespawnTick++;
                if (deathRespawnTick >= 20 && clientPlayer.isDeadOrDying()
                        && deathRespawnIssued.compareAndSet(false, true)) {
                    Initializer.LOGGER.info("[HybridBench] death_respawn: triggering client respawn() from {}",
                            mc.level != null ? mc.level.dimension() : "null");
                    clientPlayer.respawn();
                }
            }
            return;
        }

        if (("nether".equals(HybridConfig.BENCH_SCENE) || "end".equals(HybridConfig.BENCH_SCENE))
                && crossDimTeleportIssued.compareAndSet(false, true)) {
            String scene = HybridConfig.BENCH_SCENE;
            server.execute(() -> setupCrossDimensionScene(server, scene));
            return;
        }

        if (mc.level != null && mc.level.dimension() != Level.OVERWORLD) {
            return;
        }

        if (sceneScheduled.compareAndSet(false, true)) {
            if ("forest".equals(HybridConfig.BENCH_SCENE) || "day".equals(HybridConfig.BENCH_SCENE)) {
                if (mc.options.renderDistance().get() < 16) {
                    if (!renderDistanceSaved) {
                        savedRenderDistance = mc.options.renderDistance().get();
                        renderDistanceSaved = true;
                    }
                    mc.options.renderDistance().set(16);
                }
            }
            String scene = HybridConfig.BENCH_SCENE;
            server.execute(() -> setupSceneOnServer(server, scene));
        }

        if (sceneBuilt) {
            float yaw = Float.isNaN(HybridConfig.TEST_YAW) ? targetYaw : HybridConfig.TEST_YAW;
            float pitch = Float.isNaN(HybridConfig.TEST_PITCH) ? targetPitch : HybridConfig.TEST_PITCH;
            double px = targetX;
            double py = targetY;
            double pz = targetZ;
            if ("rain_motion".equals(HybridConfig.BENCH_SCENE) && hybrid != null) {
                float t = hybrid.getWorldFrameCounter() * 0.035f;
                px = targetX + Math.sin(t) * 4.5;
                pz = targetZ + Math.cos(t * 0.5) * 1.8 - 1.8;
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    yaw = targetYaw + (float) (Math.sin(t) * 28.0);
                }
            } else if ("cloud_fast_wind".equals(HybridConfig.BENCH_SCENE) && hybrid != null) {
                float t = hybrid.getWorldFrameCounter() * 0.025f;
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    yaw = targetYaw + (float) (Math.sin(t) * 32.0);
                }
            } else if ("cloud_flythrough".equals(HybridConfig.BENCH_SCENE) && hybrid != null) {
                float t = hybrid.getWorldFrameCounter() * 0.018f;
                py = 360.0 + Math.sin(t) * 180.0;
                px = targetX + Math.sin(t * 0.45) * 48.0;
                pz = targetZ + t * 22.0;
            }
            clientPlayer.setPos(px, py, pz);
            clientPlayer.xo = px;
            clientPlayer.yo = py;
            clientPlayer.zo = pz;
            clientPlayer.setDeltaMovement(0.0, 0.0, 0.0);
            clientPlayer.setYRot(yaw);
            clientPlayer.yRotO = yaw;
            clientPlayer.setXRot(pitch);
            clientPlayer.xRotO = pitch;
            clientPlayer.getAbilities().flying = true;

            if (hybrid != null && !statsReset && hybrid.getWorldFrameCounter() >= WARMUP_RESET_FRAME) {
                statsReset = true;
                GpuPassProfiler profiler = GpuPassProfiler.getInstance();
                if (profiler != null) {
                    profiler.resetBenchStats();
                }
                Initializer.LOGGER.info("[HybridBench] Warmup complete at frame {}; recording steady-state metrics for '{}'",
                        hybrid.getWorldFrameCounter(), HybridConfig.BENCH_SCENE);
            }
        }
    }

    public static void logBenchmarkSummaryIfEnabled() {
        if (HybridConfig.BENCH_SCENE.isBlank() && !HybridConfig.BENCH_LOG_FRAMES) {
            return;
        }
        GpuPassProfiler profiler = GpuPassProfiler.getInstance();
        if (profiler != null) {
            String label = HybridConfig.BENCH_SCENE.isBlank() ? "custom" : HybridConfig.BENCH_SCENE;
            Initializer.LOGGER.info("{}", profiler.formatBenchReport(label));
        }
        HybridWorldRenderer hybrid = Renderer.getInstance() != null ? Renderer.getInstance().getHybridWorldRenderer() : null;
        UpscalerManager up = hybrid != null ? hybrid.getUpscalerManager() : null;
        if (up != null) {
            Initializer.LOGGER.info("[HybridExposure] adaptedExp={}, rawAvgLum={}",
                    String.format(java.util.Locale.ROOT, "%.3f", up.getLastAdaptedExposure()),
                    String.format(java.util.Locale.ROOT, "%.4f", up.getLastAvgLum()));
        }
        restoreOptionsIfSaved();
    }

    private static void setupSceneOnServer(MinecraftServer server, String scene) {
        ServerLevel level = server.getLevel(Level.OVERWORLD);
        if (level == null || level.dimension() != Level.OVERWORLD || server.getPlayerList().getPlayers().isEmpty()) {
            sceneScheduled.set(false);
            return;
        }
        ServerPlayer player = server.getPlayerList().getPlayers().get(0);
        if (player.level().dimension() != Level.OVERWORLD) {
            Initializer.LOGGER.info("[HybridBench] Skipping Overworld scene '{}' because player is in {}",
                    scene, player.level().dimension());
            sceneScheduled.set(false);
            return;
        }
        player.setGameMode(GameType.CREATIVE);
        player.getAbilities().mayfly = true;
        player.getAbilities().flying = true;
        player.onUpdateAbilities();

        boolean isRainScene = scene.startsWith("rain_");
        boolean isWeatherCloudScene = isRainScene
                || scene.startsWith("sky_")
                || scene.startsWith("cloud_")
                || scene.startsWith("weather_")
                || "night_full_moon".equals(scene)
                || "night_crescent_clouds".equals(scene);
        if (!isWeatherCloudScene || isRainScene) {
            activeSceneMoonPhase = -1;
            activeSceneCloudCoverage = -1.0f;
            activeSceneCloudType = -1.0f;
            activeSceneWindSpeed = -1.0f;
        }
        if (HybridConfig.TEST_RAIN > 0.01f || HybridConfig.TEST_THUNDER > 0.01f) {
            boolean thunder = HybridConfig.TEST_THUNDER > 0.01f;
            level.setWeatherParameters(0, 12000, true, thunder);
            level.setRainLevel(HybridConfig.TEST_RAIN > 0.01f ? HybridConfig.TEST_RAIN : 1.0f);
            level.setThunderLevel(thunder ? HybridConfig.TEST_THUNDER : 0.0f);
        } else if (!isWeatherCloudScene) {
            activeSceneRain = -1.0f;
            activeSceneThunder = -1.0f;
            level.setWeatherParameters(12000, 0, false, false);
            if (HybridConfig.TEST_RAIN >= 0.0f) {
                level.setRainLevel(0.0f);
            }
            if (HybridConfig.TEST_THUNDER >= 0.0f) {
                level.setThunderLevel(0.0f);
            }
        }

        switch (scene) {
            case "hall" -> setupHallScene(level, player);
            case "sunroom" -> setupSunroomScene(level, player);
            case "cave" -> setupCaveScene(level, player, false);
            case "cave_far" -> setupCaveScene(level, player, true);
            case "cave_leak" -> setupCaveLeakScene(level, player);
            case "partial" -> setupPartialScene(level, player);
            case "showcase" -> setupShowcaseScene(level, player, false);
            case "underwater" -> setupShowcaseScene(level, player, true);
            case "night" -> setupNightScene(level, player);
            case "forest" -> setupForestScene(level, player);
            case "day" -> setupDayScene(level, player);
            case "rain_normal" -> setupRainCourtyardScene(level, 0.65f, 0.0f, false, 4500L);
            case "rain_heavy" -> setupRainCourtyardScene(level, 1.0f, 0.0f, false, 5000L);
            case "rain_storm" -> setupRainCourtyardScene(level, 1.0f, 1.0f, false, 6000L);
            case "rain_shelter" -> setupRainCourtyardScene(level, 1.0f, 0.85f, true, 5200L);
            case "rain_motion" -> setupRainCourtyardScene(level, 1.0f, 0.85f, false, 5200L);
            case "sky_clear" -> setupSkyCloudScene(level, player, 0.0f, 0.15f, 8.0f, -1, 0.0f, 0.0f, 3500L, 15.0f, -12.0f, 12.0);
            case "sky_clear_sun" -> setupSkyCloudScene(level, player, 0.0f, 0.5f, 8.0f, -1, 0.0f, 0.0f, 3500L, -70.13f, -46.79f, 12.0);
            case "cloud_ref_clear" -> setupCloudRefScene(level, 0.0f, 0.0f, 3500L, 15.0f, -14.0f);
            case "cloud_ref_rain" -> setupCloudRefScene(level, 1.0f, 0.0f, 4500L, 15.0f, -14.0f);
            case "cloud_ref_thunder" -> setupCloudRefScene(level, 1.0f, 1.0f, 6000L, 15.0f, -14.0f);
            case "cloud_partly" -> setupSkyCloudScene(level, player, 0.45f, 0.25f, 10.0f, -1, 0.0f, 0.0f, 3200L, 15.0f, -14.0f, 12.0);
            case "cloud_overcast" -> setupSkyCloudScene(level, player, 0.90f, 0.55f, 12.0f, -1, 0.2f, 0.0f, 4500L, 15.0f, -10.0f, 12.0);
            case "cloud_cb_anvil" -> setupSkyCloudScene(level, player, 0.42f, 0.95f, 16.0f, -1, 0.0f, 0.35f, 2200L, 15.0f, -10.0f, 12.0);
            case "weather_thunderstorm" -> {
                applyCloudOverrides(0.95f, 0.95f, 28.0f, -1);
                setupRainCourtyardScene(level, 1.0f, 1.0f, false, 6500L);
                targetPitch = -8.0f;
            }
            case "sky_sunset_after_rain" -> {
                applyCloudOverrides(0.55f, 0.35f, 11.0f, -1);
                setupRainCourtyardScene(level, 0.15f, 0.0f, false, 12150L);
                targetX = 0.5;
                targetY = 123.5;
                targetZ = 4.0;
                targetYaw = 90.0f;
                targetPitch = -14.0f;
            }
            // Moon dir at dayTime=18000, phase=0 is (-0.1425, 0.9810, -0.1318) -> yaw=132.78, pitch=-78.81; frame in upper center at pitch=-66.0
            case "night_full_moon" -> setupSkyCloudScene(level, player, 0.20f, 0.20f, 7.0f, 0, 0.0f, 0.0f, 18000L, 132.78f, -66.0f, 12.0);
            // Moon dir at dayTime=18500, phase=3 is (-0.1699, 0.9357, -0.3091) -> yaw=151.21, pitch=-69.35; frame in upper center at pitch=-56.0
            case "night_crescent_clouds" -> setupSkyCloudScene(level, player, 0.55f, 0.30f, 9.0f, 3, 0.0f, 0.0f, 18500L, 151.21f, -56.0f, 12.0);
            case "cloud_fast_wind" -> setupSkyCloudScene(level, player, 0.60f, 0.40f, 42.0f, -1, 0.0f, 0.0f, 3800L, 15.0f, -16.0f, 12.0);
            case "cloud_flythrough" -> setupSkyCloudScene(level, player, 0.68f, 0.45f, 12.0f, -1, 0.0f, 0.0f, 3500L, 0.0f, -4.0f, 12.0);
            default -> setupDayScene(level, player);
        }

        if (HybridConfig.TEST_DAY_TIME >= 0L) {
            lockedDayTime = HybridConfig.TEST_DAY_TIME;
        }
        level.setDayTime(lockedDayTime);
        float yaw = Float.isNaN(HybridConfig.TEST_YAW) ? targetYaw : HybridConfig.TEST_YAW;
        float pitch = Float.isNaN(HybridConfig.TEST_PITCH) ? targetPitch : HybridConfig.TEST_PITCH;
        if (player.level().dimension() != Level.OVERWORLD) {
            player.teleportTo(level, targetX, targetY, targetZ, Set.of(), yaw, pitch, false);
        } else {
            player.connection.teleport(targetX, targetY, targetZ, yaw, pitch);
        }
        sceneBuilt = true;
        Initializer.LOGGER.info("[HybridBench] Scene '{}' prepared at ({}, {}, {}), yaw={}, pitch={}, dayTime={}",
                scene, targetX, targetY, targetZ, yaw, pitch, lockedDayTime);
    }

    private static void setupHallScene(ServerLevel level, ServerPlayer player) {
        final int minX = -19, maxX = 19;
        final int minY = 110, maxY = 119;
        final int minZ = -19, maxZ = 19;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState deepslate = Blocks.POLISHED_DEEPSLATE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    boolean isWall = (x == minX || x == maxX || z == minZ || z == maxZ);
                    boolean isFloor = (y == minY);
                    boolean isRoof = (y == maxY);
                    if (isFloor) {
                        boolean stripe = ((x + z) & 3) == 0;
                        level.setBlock(pos, stripe ? deepslate : stoneBricks, 2);
                    } else if (isRoof || isWall) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Two 2x8x2 stone-brick pillars in mid-hall casting shadows toward the 34m far wall.
        buildPillar(level, -5, 2, minY + 1, maxY - 1, stoneBricks);
        buildPillar(level, 5, 2, minY + 1, maxY - 1, stoneBricks);

        // Distant glowstone & sea lanterns on far wall (~33m away) and side walls (~25m away).
        BlockState glowstone = Blocks.GLOWSTONE.defaultBlockState();
        BlockState seaLantern = Blocks.SEA_LANTERN.defaultBlockState();
        level.setBlock(new BlockPos(-12, 114, 18), glowstone, 2);
        level.setBlock(new BlockPos(-12, 115, 18), glowstone, 2);
        level.setBlock(new BlockPos(0, 114, 18), seaLantern, 2);
        level.setBlock(new BlockPos(12, 114, 18), glowstone, 2);
        level.setBlock(new BlockPos(12, 115, 18), glowstone, 2);
        level.setBlock(new BlockPos(-18, 114, 8), glowstone, 2);
        level.setBlock(new BlockPos(18, 114, 8), seaLantern, 2);
        // Side-front key light so pillars cast clear shadows across the hall floor and far wall.
        level.setBlock(new BlockPos(-13, 114, -4), glowstone, 2);
        level.setBlock(new BlockPos(-13, 115, -4), glowstone, 2);

        targetX = 0.5;
        targetY = 112.0;
        targetZ = -15.0;
        targetYaw = 0.0f;
        targetPitch = 2.0f;
        lockedDayTime = 18000L;
    }

    private static void setupSunroomScene(ServerLevel level, ServerPlayer player) {
        // 24x9x24 stone-brick room with a large sunlit east doorway/window (+X) onto a bright sandstone floor
        // and zero emissive lights, testing pure sunlit multi-bounce GI onto shaded indoor walls & ceiling.
        final int minX = -12, maxX = 12;
        final int minY = 110, maxY = 118;
        final int minZ = -12, maxZ = 12;

        for (int cz = -2; cz <= 3; cz++) {
            for (int cx = -2; cx <= 3; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState sandstone = Blocks.SMOOTH_SANDSTONE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    boolean isWall = (x == minX || x == maxX || z == minZ || z == maxZ);
                    boolean isFloor = (y == minY);
                    boolean isRoof = (y == maxY);
                    // Sunlit 8x6 opening on +X wall (morning sun at dayTime=1500 shines from +X onto sandstone floor)
                    boolean isOpening = (x == maxX && z >= -2 && z <= 6 && y >= minY + 1 && y <= minY + 6);
                    if (isOpening) {
                        level.setBlock(pos, air, 2);
                    } else if (isFloor) {
                        level.setBlock(pos, sandstone, 2);
                    } else if (isRoof || isWall) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }
        // Clear exterior directly outside the +X opening so morning sun enters unobstructed
        for (int y = minY; y <= maxY + 10; y++) {
            for (int z = -12; z <= 14; z++) {
                for (int x = maxX + 1; x <= maxX + 24; x++) {
                    level.setBlock(pos.set(x, y, z), (y == minY) ? sandstone : air, 2);
                }
            }
        }

        targetX = -9.0;
        targetY = 112.5;
        targetZ = -9.0;
        targetYaw = -40.0f;
        targetPitch = 0.0f;
        lockedDayTime = 1500L;
    }

    private static void setupCaveScene(ServerLevel level, ServerPlayer player, boolean farView) {
        clearBenchWeather(level);
        // 30x14x30 natural stone & dirt cave with a 4x4 roof skylight shaft at dayTime=4500.
        // Also places glowstone directly behind the 1-block-thick back wall (+Z) to verify 0 light leaks.
        final int minX = -15, maxX = 12;
        final int minY = 104, maxY = 117;
        final int minZ = -16, maxZ = 12;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState deepslate = Blocks.DEEPSLATE.defaultBlockState();
        BlockState dirt = Blocks.DIRT.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY + 24; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    boolean inShaft = (x >= -2 && x <= 1 && z >= 2 && z <= 5 && y >= maxY);
                    if (y > maxY) {
                        level.setBlock(pos, air, 2);
                        continue;
                    }
                    boolean isWall = (x == minX || x == maxX || z == minZ || z == maxZ);
                    boolean isFloor = (y == minY);
                    boolean isRoof = (y == maxY && !inShaft);
                    // Stepped natural stone/dirt cave ledge: upper sunlit stone blocks + shaded lower/adjacent stone & dirt 1-2m away
                    boolean isUpperLedge = (x >= -11 && x <= -5 && z >= -2 && z <= 5 && y <= minY + 6);
                    boolean isLowerStep = (x >= -4 && x <= -2 && z >= -3 && z <= 5 && y <= minY + 2);
                    boolean isSideStep = (x >= -11 && x <= -5 && z >= -5 && z <= -3 && y <= minY + 4);
                    if (inShaft) {
                        level.setBlock(pos, air, 2);
                    } else if (isUpperLedge) {
                        level.setBlock(pos, (y >= minY + 4) ? stone : dirt, 2);
                    } else if (isLowerStep || isSideStep) {
                        level.setBlock(pos, (y >= minY + 2) ? stone : dirt, 2);
                    } else if (isFloor) {
                        level.setBlock(pos, ((x + z) & 2) == 0 ? dirt : deepslate, 2);
                    } else if (isRoof || isWall) {
                        boolean dirtPatch = (((x * 3 + y * 5 + z * 7) & 7) == 0);
                        level.setBlock(pos, dirtPatch ? dirt : stone, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Place bright glowstone directly behind the 1-block-thick back wall (z = maxZ + 1) to test 0% wall leak
        BlockState glowstone = Blocks.GLOWSTONE.defaultBlockState();
        for (int y = minY + 2; y <= minY + 5; y++) {
            for (int x = -8; x <= -4; x++) {
                level.setBlock(pos.set(x, y, maxZ + 1), glowstone, 2);
            }
        }

        if (farView) {
            targetX = 9.0;
            targetY = 107.0;
            targetZ = -13.0;
            targetYaw = 42.0f;
            targetPitch = 4.0f;
        } else {
            targetX = 5.5;
            targetY = 107.0;
            targetZ = -6.0;
            targetYaw = 50.0f;
            targetPitch = 4.0f;
        }
        lockedDayTime = 4500L;
    }

    private static void setupShowcaseScene(ServerLevel level, ServerPlayer player, boolean underwater) {
        clearBenchWeather(level);
        final int minX = -14, maxX = 14;
        final int minY = 108, maxY = 120;
        final int minZ = -14, maxZ = 14;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState smoothStone = Blocks.SMOOTH_STONE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();

        // Clear existing non-player mobs in box so repeated runs don't duplicate zombies/spiders
        for (Mob mob : level.getEntitiesOfClass(Mob.class, new AABB(minX - 4, minY - 4, minZ - 4, maxX + 4, maxY + 8, maxZ + 4))) {
            mob.discard();
        }

        for (int y = minY; y <= maxY + 12; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    if (y > maxY) {
                        level.setBlock(pos, air, 2);
                        continue;
                    }
                    // Water pool on the right side (x in [3, 10], z in [-5, 4], y in [minY+1, minY+3])
                    boolean inPool = (x >= 3 && x <= 10 && z >= -5 && z <= 4 && y >= minY + 1 && y <= minY + 3);
                    boolean isPoolFloor = (x >= 2 && x <= 11 && z >= -6 && z <= 5 && y == minY);
                    if (y == minY) {
                        level.setBlock(pos, isPoolFloor ? smoothStone : (((x + z) & 1) == 0 ? stoneBricks : smoothStone), 2);
                    } else if (inPool) {
                        level.setBlock(pos, water, 2);
                    } else if (z == maxZ && y <= minY + 6) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else if (x == minX && y <= minY + 6) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Pool rim & underwater sea lanterns
        for (int z = -6; z <= 5; z++) {
            for (int x = 2; x <= 11; x++) {
                boolean rim = (x == 2 || x == 11 || z == -6 || z == 5);
                if (rim) {
                    level.setBlock(pos.set(x, minY + 1, z), stoneBricks, 2);
                    level.setBlock(pos.set(x, minY + 2, z), stoneBricks, 2);
                    level.setBlock(pos.set(x, minY + 3, z), stoneBricks, 2);
                }
            }
        }
        level.setBlock(pos.set(5, minY, -2), Blocks.SEA_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(8, minY, 1), Blocks.SEA_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(6, minY, 2), Blocks.GLOWSTONE.defaultBlockState(), 2);

        // Emissive wall showcase on left-back (13+ distinct emitters close together to stress LightGrid 15 + AgX + Bloom)
        BlockState[] emitters = new BlockState[] {
                Blocks.SEA_LANTERN.defaultBlockState(),
                Blocks.GLOWSTONE.defaultBlockState(),
                Blocks.OCHRE_FROGLIGHT.defaultBlockState(),
                Blocks.VERDANT_FROGLIGHT.defaultBlockState(),
                Blocks.PEARLESCENT_FROGLIGHT.defaultBlockState(),
                Blocks.CRYING_OBSIDIAN.defaultBlockState(),
                Blocks.MAGMA_BLOCK.defaultBlockState(),
                Blocks.JACK_O_LANTERN.defaultBlockState(),
                Blocks.REDSTONE_LAMP.defaultBlockState().setValue(RedstoneLampBlock.LIT, true),
                Blocks.SHROOMLIGHT.defaultBlockState()
        };
        for (int i = 0; i < emitters.length; i++) {
            int ex = -12 + i;
            int ey = minY + 2 + ((i & 1) * 2);
            level.setBlock(pos.set(ex, ey, maxZ - 1), emitters[i], 2);
        }
        // Additional torches / soul lanterns / end rods for LightGrid 15 density
        BlockState wallTorchNorth = Blocks.WALL_TORCH.defaultBlockState().setValue(WallTorchBlock.FACING, Direction.NORTH);
        level.setBlock(pos.set(-11, minY + 3, maxZ - 2), wallTorchNorth, 2);
        level.setBlock(pos.set(-9, minY + 3, maxZ - 2), Blocks.SOUL_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(-7, minY + 3, maxZ - 2), Blocks.END_ROD.defaultBlockState(), 2);
        level.setBlock(pos.set(-5, minY + 1, maxZ - 2), Blocks.SOUL_CAMPFIRE.defaultBlockState(), 2);
        level.setBlock(pos.set(-4, minY + 2, maxZ - 2), Blocks.LANTERN.defaultBlockState(), 2);

        // Nether portal (3x4 interior) on back-center (x in [-1, 1], y in [minY+2..minY+5], z = 9)
        BlockState obsidian = Blocks.OBSIDIAN.defaultBlockState();
        BlockState portal = Blocks.NETHER_PORTAL.defaultBlockState().setValue(NetherPortalBlock.AXIS, Direction.Axis.X);
        for (int y = minY + 1; y <= minY + 6; y++) {
            for (int x = -2; x <= 2; x++) {
                boolean frame = (x == -2 || x == 2 || y == minY + 1 || y == minY + 6);
                if (frame) {
                    level.setBlock(pos.set(x, y, 9), obsidian, 2);
                }
            }
        }
        for (int y = minY + 2; y <= minY + 5; y++) {
            for (int x = -1; x <= 1; x++) {
                level.setBlock(pos.set(x, y, 9), portal, 18);
            }
        }

        // Stained glass wall in front of the Nether portal (z = 6) + overhead colored stained glass canopy
        level.setBlock(pos.set(-1, minY + 2, 6), Blocks.RED_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(0, minY + 2, 6), Blocks.BLUE_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(1, minY + 2, 6), Blocks.LIME_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(-1, minY + 3, 6), Blocks.MAGENTA_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(0, minY + 3, 6), Blocks.CYAN_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(1, minY + 3, 6), Blocks.YELLOW_STAINED_GLASS.defaultBlockState(), 2);

        // Overhead colored glass canopy casting colored sun shadows onto the courtyard
        for (int x = -7; x <= -2; x++) {
            for (int z = 0; z <= 3; z++) {
                BlockState glass = (x < -5) ? Blocks.RED_STAINED_GLASS.defaultBlockState()
                        : ((x < -3) ? Blocks.BLUE_STAINED_GLASS.defaultBlockState() : Blocks.LIME_STAINED_GLASS.defaultBlockState());
                level.setBlock(pos.set(x, minY + 7, z), glass, 2);
            }
        }

        // Ice, Slime, Honey blocks on sunlit clean stone in front-center
        level.setBlock(pos.set(-2, minY + 1, -2), Blocks.SLIME_BLOCK.defaultBlockState(), 2);
        level.setBlock(pos.set(-1, minY + 1, -2), Blocks.HONEY_BLOCK.defaultBlockState(), 2);
        level.setBlock(pos.set(0, minY + 1, -2), Blocks.ICE.defaultBlockState(), 2);
        level.setBlock(pos.set(0, minY + 2, -2), Blocks.ICE.defaultBlockState(), 2);

        // Spawn Zombie (with helmet so it doesn't burn) and Spider
        Mob zombie = EntityType.ZOMBIE.create(level, EntitySpawnReason.COMMAND);
        if (zombie != null) {
            zombie.setPos(-4.5, minY + 1.0, -1.5);
            zombie.setYRot(170.0f);
            zombie.setYHeadRot(170.0f);
            zombie.setItemSlot(EquipmentSlot.HEAD, new ItemStack(Items.IRON_HELMET));
            zombie.setNoAi(true);
            zombie.setPersistenceRequired();
            zombie.setInvulnerable(true);
            zombie.setRemainingFireTicks(0);
            level.addFreshEntity(zombie);
        }
        Mob spider = EntityType.SPIDER.create(level, EntitySpawnReason.COMMAND);
        if (spider != null) {
            spider.setPos(-6.5, minY + 1.0, 2.5);
            spider.setYRot(165.0f);
            spider.setYHeadRot(165.0f);
            spider.setNoAi(true);
            spider.setPersistenceRequired();
            spider.setInvulnerable(true);
            level.addFreshEntity(spider);
        }

        if (underwater) {
            targetX = 6.5;
            targetY = minY + 2.1;
            targetZ = -4.0;
            targetYaw = 0.0f;
            targetPitch = 14.0f;
            lockedDayTime = 4500L;
        } else {
            targetX = -1.5;
            targetY = minY + 4.2;
            targetZ = -9.5;
            targetYaw = -8.0f;
            targetPitch = 16.0f;
            lockedDayTime = 4500L;
        }
    }

    private static void setupPartialScene(ServerLevel level, ServerPlayer player) {
        final int minX = -12, maxX = 12;
        final int minY = 110, maxY = 118;
        final int minZ = -12, maxZ = 12;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState smoothStone = Blocks.SMOOTH_STONE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY + 12; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    if (y == minY) {
                        level.setBlock(pos, ((x + z) & 1) == 0 ? stoneBricks : smoothStone, 2);
                    } else if (z == maxZ && y <= minY + 5) {
                        // Back wall to mount wall torches cleanly
                        level.setBlock(pos, stoneBricks, 2);
                    } else if (x >= 2 && z >= -2 && y == minY + 6) {
                        // Overhang on the right (+X) half so both sunlit and shaded partial blocks appear
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Wall torches mounted on back wall (facing NORTH = -Z toward camera)
        BlockState wallTorchNorth = Blocks.WALL_TORCH.defaultBlockState().setValue(WallTorchBlock.FACING, Direction.NORTH);
        level.setBlock(pos.set(-5, minY + 3, maxZ - 1), wallTorchNorth, 2);
        level.setBlock(pos.set(5, minY + 3, maxZ - 1), wallTorchNorth, 2);

        // Floor torch and hanging/standing lanterns
        level.setBlock(pos.set(0, minY + 1, 2), Blocks.TORCH.defaultBlockState(), 2);
        level.setBlock(pos.set(4, minY + 1, 1), Blocks.LANTERN.defaultBlockState(), 2);

        // 1-layer snow strips near torch & sunlight
        BlockState snow1 = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 1);
        for (int x = -7; x <= -2; x++) {
            for (int z = -2; z <= 3; z++) {
                level.setBlock(pos.set(x, minY + 1, z), snow1, 2);
            }
        }
        for (int x = 2; x <= 6; x++) {
            level.setBlock(pos.set(x, minY + 1, 3), snow1, 2);
        }

        // Oak fences, slabs, stairs, and carpet
        BlockState fence = Blocks.OAK_FENCE.defaultBlockState();
        for (int x = -6; x <= 6; x += 2) {
            level.setBlock(pos.set(x, minY + 1, 5), fence, 2);
            level.setBlock(pos.set(x, minY + 2, 5), fence, 2);
        }
        BlockState bottomSlab = Blocks.STONE_BRICK_SLAB.defaultBlockState().setValue(SlabBlock.TYPE, SlabType.BOTTOM);
        BlockState topSlab = Blocks.STONE_BRICK_SLAB.defaultBlockState().setValue(SlabBlock.TYPE, SlabType.TOP);
        BlockState stairNorth = Blocks.STONE_BRICK_STAIRS.defaultBlockState().setValue(StairBlock.FACING, Direction.SOUTH);
        for (int x = -3; x <= 3; x++) {
            level.setBlock(pos.set(x, minY + 1, -1), bottomSlab, 2);
            level.setBlock(pos.set(x, minY + 2, 8), topSlab, 2);
        }
        for (int x = -2; x <= 2; x++) {
            level.setBlock(pos.set(x, minY + 1, 7), stairNorth, 2);
        }
        level.setBlock(pos.set(2, minY + 1, 0), Blocks.WHITE_CARPET.defaultBlockState(), 2);
        level.setBlock(pos.set(3, minY + 1, 0), Blocks.WHITE_CARPET.defaultBlockState(), 2);

        targetX = 0.5;
        targetY = minY + 3.2;
        targetZ = -7.5;
        targetYaw = 0.0f;
        targetPitch = 15.0f;
        lockedDayTime = 3500L;
    }

    private static void setupCaveLeakScene(ServerLevel level, ServerPlayer player) {
        setupCaveScene(level, player, true);
        // Stand in open cave air at z=7.5 (past the z<=5 ledge) aiming straight at the 1-block stone back wall (z=12)
        // directly in front of the hidden 4x4 glowstone cluster at z=13.
        targetX = -5.5;
        targetY = 107.5;
        targetZ = 7.5;
        targetYaw = 0.0f;
        targetPitch = 0.0f;
        lockedDayTime = 4500L;
    }

    private static void buildPillar(ServerLevel level, int x0, int z0, int y0, int y1, BlockState state) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int y = y0; y <= y1; y++) {
            for (int dz = 0; dz < 2; dz++) {
                for (int dx = 0; dx < 2; dx++) {
                    level.setBlock(pos.set(x0 + dx, y, z0 + dz), state, 2);
                }
            }
        }
    }

    private static void setupNightScene(ServerLevel level, ServerPlayer player) {
        int bx = (int) Math.floor(player.getX());
        int bz = (int) Math.floor(player.getZ());
        level.getChunk(bx >> 4, bz >> 4);
        int camSurfaceY = Math.max((int) Math.floor(player.getY()),
                level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz));
        clearHeadroom(level, bx, camSurfaceY, bz);

        // Place distant emissive light beacons 22m, 30m, 38m along +Z so LightGrid & ReSTIR DI illuminate trees/ground.
        placeLightPost(level, bx - 5, bz + 22, Blocks.GLOWSTONE.defaultBlockState());
        placeLightPost(level, bx + 5, bz + 30, Blocks.SEA_LANTERN.defaultBlockState());
        placeLightPost(level, bx, bz + 38, Blocks.GLOWSTONE.defaultBlockState());

        targetX = bx + 0.5;
        targetY = camSurfaceY + 2.5;
        targetZ = bz + 0.5;
        targetYaw = 0.0f;
        targetPitch = 6.0f;
        lockedDayTime = 18000L;
    }

    private static void placeLightPost(ServerLevel level, int x, int z, BlockState lightBlock) {
        level.getChunk(x >> 4, z >> 4);
        int y = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x, z);
        if (y <= level.getMinY() + 1) {
            y = 64;
        }
        BlockState cobble = Blocks.COBBLESTONE.defaultBlockState();
        level.setBlock(new BlockPos(x, y, z), cobble, 2);
        level.setBlock(new BlockPos(x, y + 1, z), cobble, 2);
        level.setBlock(new BlockPos(x, y + 2, z), lightBlock, 2);
        level.setBlock(new BlockPos(x, y + 3, z), lightBlock, 2);
    }

    private static void setupRainCourtyardScene(ServerLevel level, float rainLevel, float thunderLevel,
                                                boolean shelterCamera, long dayTime) {
        final int minX = -18, maxX = 18;
        final int minZ = -18, maxZ = 18;
        final int floorY = 120;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        float effRain = HybridConfig.TEST_RAIN >= 0.0f ? HybridConfig.TEST_RAIN : rainLevel;
        float effThunder = HybridConfig.TEST_THUNDER >= 0.0f ? HybridConfig.TEST_THUNDER : thunderLevel;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        level.setWeatherParameters(0, 12000, effRain > 0.01f, effThunder > 0.01f);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stoneBrick = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState cobble = Blocks.COBBLESTONE.defaultBlockState();
        BlockState darkStone = Blocks.DEEPSLATE_TILES.defaultBlockState();
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState log = Blocks.OAK_LOG.defaultBlockState();
        BlockState leaves = Blocks.OAK_LEAVES.defaultBlockState();
        BlockState lantern = Blocks.LANTERN.defaultBlockState();
        BlockState glow = Blocks.GLOWSTONE.defaultBlockState();

        // Clear sky column above courtyard and build base floor + shallow water pool.
        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                boolean inner = Math.abs(x) <= 13 && Math.abs(z) <= 13;
                boolean isPool = (x >= -4 && x <= 4 && z >= 2 && z <= 9);
                boolean border = (Math.abs(x) == 13 || Math.abs(z) == 13) && inner;
                for (int y = floorY; y <= floorY + 18; y++) {
                    level.setBlock(pos.set(x, y, z), air, 2);
                }
                if (isPool) {
                    level.setBlock(pos.set(x, floorY - 2, z), darkStone, 2);
                    level.setBlock(pos.set(x, floorY - 1, z), water, 2);
                } else if (border) {
                    level.setBlock(pos.set(x, floorY - 1, z), darkStone, 2);
                } else if (inner) {
                    level.setBlock(pos.set(x, floorY - 1, z), ((x + z) & 1) == 0 ? stoneBrick : cobble, 2);
                } else {
                    level.setBlock(pos.set(x, floorY - 1, z), grass, 2);
                }
            }
        }

        // Open-front stone pavilion & wide porch overhang (south side: z = -12..-5).
        for (int z = -12; z <= -5; z++) {
            for (int x = -6; x <= 6; x++) {
                level.setBlock(pos.set(x, floorY + 4, z), darkStone, 2);
                boolean backWall = (z == -12 && Math.abs(x) <= 6);
                boolean sideWall = (Math.abs(x) == 6 && z <= -7);
                if (backWall || sideWall) {
                    for (int y = floorY; y <= floorY + 3; y++) {
                        level.setBlock(pos.set(x, y, z), stoneBrick, 2);
                    }
                }
            }
        }
        // Corner pillars at porch edge
        for (int y = floorY; y <= floorY + 3; y++) {
            level.setBlock(pos.set(-6, y, -5), stoneBrick, 2);
            level.setBlock(pos.set(6, y, -5), stoneBrick, 2);
        }

        // Two oak trees framing the courtyard for under-tree occlusion & depth layering.
        int[][] trees = {{-10, 5}, {10, 6}, {-8, 12}, {9, 13}};
        for (int[] tree : trees) {
            int tx = tree[0], tz = tree[1];
            for (int y = floorY; y <= floorY + 5; y++) {
                level.setBlock(pos.set(tx, y, tz), log, 2);
            }
            for (int dy = 4; dy <= 7; dy++) {
                int r = (dy == 7) ? 1 : (dy == 6 ? 2 : 3);
                for (int dz = -r; dz <= r; dz++) {
                    for (int dx = -r; dx <= r; dx++) {
                        if (dx * dx + dz * dz <= r * r + 1) {
                            level.setBlock(pos.set(tx + dx, floorY + dy, tz + dz), leaves, 2);
                        }
                    }
                }
            }
        }

        // Warm lantern posts around pool and pavilion so LightGrid rain illumination pops.
        int[][] posts = {{-5, 1}, {5, 1}, {-5, 10}, {5, 10}, {-4, -4}, {4, -4}};
        for (int[] p : posts) {
            level.setBlock(pos.set(p[0], floorY, p[1]), cobble, 2);
            level.setBlock(pos.set(p[0], floorY + 1, p[1]), cobble, 2);
            level.setBlock(pos.set(p[0], floorY + 2, p[1]), lantern, 2);
        }
        // Subtle recessed warm glowstone inside pavilion back wall
        level.setBlock(pos.set(0, floorY + 2, -12), glow, 2);

        if (shelterCamera) {
            // Stand well inside the pavilion looking straight out across the rainy courtyard & trees.
            targetX = 0.5;
            targetY = floorY + 1.9;
            targetZ = -9.5;
            targetYaw = 0.0f;
            targetPitch = 4.0f;
        } else {
            // Open courtyard view framing rain against dark trees, stone walls, water pool & lanterns.
            targetX = 0.5;
            targetY = floorY + 2.4;
            targetZ = -4.2;
            targetYaw = 0.0f;
            targetPitch = 6.0f;
        }
        lockedDayTime = dayTime;
    }

    private static void clearBenchWeather(ServerLevel level) {
        applyCloudOverrides(-1.0f, -1.0f, -1.0f, -1);
        float effRain = (HybridConfig.TEST_RAIN >= 0.0f) ? HybridConfig.TEST_RAIN : 0.0f;
        float effThunder = (HybridConfig.TEST_THUNDER >= 0.0f) ? HybridConfig.TEST_THUNDER : 0.0f;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        boolean raining = effRain > 0.01f;
        boolean thundering = effThunder > 0.01f;
        level.setWeatherParameters(raining ? 0 : 12000, raining ? 12000 : 0, raining, thundering);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);
    }

    private static void setupForestScene(ServerLevel level, ServerPlayer player) {
        clearBenchWeather(level);
        int bx = (int) Math.floor(player.getX());
        int bz = (int) Math.floor(player.getZ());
        level.getChunk(bx >> 4, bz >> 4);
        int camSurfaceY = Math.max((int) Math.floor(player.getY()),
                level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz));
        targetX = bx + 0.5;
        targetY = camSurfaceY + 12.0;
        targetZ = bz + 0.5;
        targetYaw = 15.0f;
        targetPitch = 14.0f;
        lockedDayTime = 2500L;
    }

    private static void applyCloudOverrides(float coverage, float cloudType, float windSpeed, int moonPhase) {
        activeSceneCloudCoverage = (HybridConfig.TEST_CLOUD_COVERAGE >= 0.0f) ? HybridConfig.TEST_CLOUD_COVERAGE : coverage;
        activeSceneCloudType = (HybridConfig.TEST_CLOUD_TYPE >= 0.0f) ? HybridConfig.TEST_CLOUD_TYPE : cloudType;
        activeSceneWindSpeed = (HybridConfig.TEST_WIND_SPEED >= 0.0f) ? HybridConfig.TEST_WIND_SPEED : windSpeed;
        activeSceneMoonPhase = (HybridConfig.TEST_MOON_PHASE >= 0) ? HybridConfig.TEST_MOON_PHASE : moonPhase;
    }

    private static void setupCloudRefScene(ServerLevel level, float rain, float thunder,
                                           long dayTime, float yaw, float pitch) {
        applyCloudOverrides(-1.0f, -1.0f, -1.0f, -1);
        float effRain = (HybridConfig.TEST_RAIN >= 0.0f) ? HybridConfig.TEST_RAIN : rain;
        float effThunder = (HybridConfig.TEST_THUNDER >= 0.0f) ? HybridConfig.TEST_THUNDER : thunder;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        boolean raining = effRain > 0.01f;
        boolean thundering = effThunder > 0.01f;
        level.setWeatherParameters(raining ? 0 : 12000, raining ? 12000 : 0, raining, thundering);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        level.getChunk(0, 0);
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stone = Blocks.STONE.defaultBlockState();
        for (int dz = -1; dz <= 1; dz++) {
            for (int dx = -1; dx <= 1; dx++) {
                level.setBlock(pos.set(dx, 138, dz), stone, 2);
            }
        }
        targetX = 0.5;
        targetY = 140.0;
        targetZ = 0.5;
        targetYaw = yaw;
        targetPitch = pitch;
        lockedDayTime = dayTime;
    }

    private static void setupSkyCloudScene(ServerLevel level, ServerPlayer player,
                                           float coverage, float cloudType, float windSpeed,
                                           int moonPhase, float rain, float thunder,
                                           long dayTime, float yaw, float pitch, double elevOffset) {
        applyCloudOverrides(coverage, cloudType, windSpeed, moonPhase);
        float effRain = (HybridConfig.TEST_RAIN >= 0.0f) ? HybridConfig.TEST_RAIN : rain;
        float effThunder = (HybridConfig.TEST_THUNDER >= 0.0f) ? HybridConfig.TEST_THUNDER : thunder;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        boolean raining = effRain > 0.01f;
        boolean thundering = effThunder > 0.01f;
        level.setWeatherParameters(raining ? 0 : 12000, raining ? 12000 : 0, raining, thundering);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        int bx = (int) Math.floor(player.getX());
        int bz = (int) Math.floor(player.getZ());
        level.getChunk(bx >> 4, bz >> 4);
        int camSurfaceY = Math.max(64, level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz));
        targetX = bx + 0.5;
        targetY = camSurfaceY + elevOffset;
        targetZ = bz + 0.5;
        targetYaw = yaw;
        targetPitch = pitch;
        lockedDayTime = dayTime;
    }

    private static void setupDayScene(ServerLevel level, ServerPlayer player) {
        clearBenchWeather(level);
        int bx = (int) Math.floor(player.getX());
        int bz = (int) Math.floor(player.getZ());
        level.getChunk(bx >> 4, bz >> 4);
        int camSurfaceY = Math.max(64, level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz));
        targetX = bx + 0.5;
        targetY = camSurfaceY + 12.0;
        targetZ = bz + 0.5;
        targetYaw = 15.0f;
        targetPitch = 10.0f;
        lockedDayTime = 3500L;
    }

    private static void setupCrossDimensionScene(MinecraftServer server, String scene) {
        if (server.getPlayerList().getPlayers().isEmpty()) {
            crossDimTeleportIssued.set(false);
            return;
        }
        ServerPlayer player = server.getPlayerList().getPlayers().get(0);
        boolean isNether = "nether".equals(scene);
        ServerLevel dest = server.getLevel(isNether ? Level.NETHER : Level.END);
        if (dest == null) {
            Initializer.LOGGER.error("[HybridBench] Destination level missing for '{}'", scene);
            return;
        }
        player.setGameMode(GameType.CREATIVE);
        player.getAbilities().mayfly = true;
        player.getAbilities().flying = true;
        player.onUpdateAbilities();

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        if (isNether) {
            int cx = 0, cy = 70, cz = 0;
            for (int dz = -1; dz <= 1; dz++) {
                for (int dx = -1; dx <= 1; dx++) {
                    dest.getChunk(dx, dz);
                }
            }
            BlockState netherrack = Blocks.NETHERRACK.defaultBlockState();
            BlockState air = Blocks.AIR.defaultBlockState();
            for (int y = cy - 1; y <= cy + 9; y++) {
                for (int z = cz - 8; z <= cz + 12; z++) {
                    for (int x = cx - 8; x <= cx + 8; x++) {
                        boolean wall = (y == cy - 1 || y == cy + 9 || x == cx - 8 || x == cx + 8 || z == cz - 8 || z == cz + 12);
                        dest.setBlock(pos.set(x, y, z), wall ? netherrack : air, 2);
                    }
                }
            }
            // Small lava pool + fire + soul fire + glowstone + shroomlight + Nether portal
            for (int z = cz + 3; z <= cz + 7; z++) {
                for (int x = cx - 4; x <= cx - 1; x++) {
                    dest.setBlock(pos.set(x, cy - 1, z), Blocks.LAVA.defaultBlockState(), 2);
                }
            }
            dest.setBlock(pos.set(cx + 2, cy - 1, cz + 4), Blocks.NETHERRACK.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 2, cy, cz + 4), Blocks.FIRE.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 4, cy - 1, cz + 4), Blocks.SOUL_SOIL.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 4, cy, cz + 4), Blocks.SOUL_FIRE.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx - 5, cy + 4, cz + 8), Blocks.GLOWSTONE.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 5, cy + 4, cz + 8), Blocks.SHROOMLIGHT.defaultBlockState(), 2);
            BlockState obsidian = Blocks.OBSIDIAN.defaultBlockState();
            BlockState portal = Blocks.NETHER_PORTAL.defaultBlockState().setValue(NetherPortalBlock.AXIS, Direction.Axis.X);
            for (int y = cy; y <= cy + 4; y++) {
                for (int x = cx - 2; x <= cx + 1; x++) {
                    boolean frame = (y == cy || y == cy + 4 || x == cx - 2 || x == cx + 1);
                    dest.setBlock(pos.set(x, y, cz + 10), frame ? obsidian : portal, 2);
                }
            }
            targetX = cx + 0.5;
            targetY = cy + 2.2;
            targetZ = cz - 5.5;
            targetYaw = 0.0f;
            targetPitch = 10.0f;
        } else {
            // End dimension: showcase End stone floor, obsidian pillar, end rod, end gateway, and open End sky
            int cx = 0, cy = 64, cz = 0;
            dest.getChunk(0, 0);
            dest.getChunk(0, 1);
            BlockState endStone = Blocks.END_STONE.defaultBlockState();
            BlockState air = Blocks.AIR.defaultBlockState();
            for (int z = cz - 6; z <= cz + 12; z++) {
                for (int x = cx - 8; x <= cx + 8; x++) {
                    dest.setBlock(pos.set(x, cy - 1, z), endStone, 2);
                    for (int y = cy; y <= cy + 6; y++) {
                        dest.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
            for (int y = cy; y <= cy + 12; y++) {
                for (int z = cz + 8; z <= cz + 10; z++) {
                    for (int x = cx - 4; x <= cx - 2; x++) {
                        dest.setBlock(pos.set(x, y, z), Blocks.OBSIDIAN.defaultBlockState(), 2);
                    }
                }
            }
            dest.setBlock(pos.set(cx + 2, cy, cz + 6), Blocks.END_STONE_BRICKS.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 2, cy + 1, cz + 6), Blocks.END_ROD.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 4, cy + 2, cz + 8), Blocks.END_GATEWAY.defaultBlockState(), 2);
            targetX = cx + 0.5;
            targetY = cy + 2.5;
            targetZ = cz - 4.5;
            targetYaw = 0.0f;
            targetPitch = -4.0f;
        }

        crossDimActive = true;
        player.teleportTo(dest, targetX, targetY, targetZ, Set.of(), targetYaw, targetPitch, false);
        Initializer.LOGGER.info("[HybridBench] Teleported player to {} for scene '{}' at ({}, {}, {})",
                dest.dimension(), scene, targetX, targetY, targetZ);
    }

    private static void clearHeadroom(ServerLevel level, int cx, int baseY, int cz) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        for (int y = baseY + 1; y <= baseY + 6; y++) {
            for (int dz = -2; dz <= 2; dz++) {
                for (int dx = -2; dx <= 2; dx++) {
                    level.setBlock(pos.set(cx + dx, y, cz + dz), air, 2);
                }
            }
        }
    }
}
