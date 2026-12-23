package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FogType;
import net.vulkanmod.vulkan.VRenderSystem;

/**
 * Shared dimension, fog, night-vision, and environment fog-color queries extracted verbatim
 * from {@link ShadowMap} so lighting passes read one consistent definition per frame.
 */
public final class EnvironmentState {

    public static final int DIM_OVERWORLD = 0;
    public static final int DIM_NETHER = 1;
    public static final int DIM_END = 2;

    public static final int FOG_NONE = 0;
    public static final int FOG_WATER = 1;
    public static final int FOG_LAVA = 2;
    public static final int FOG_POWDER_SNOW = 3;
    public static final int FOG_BLINDNESS = 4;
    public static final int FOG_DARKNESS = 5;

    private static final int[] WATER_PROBE_OFF_X = {0, 4, -4, 0, 0};
    private static final int[] WATER_PROBE_OFF_Z = {0, 0, 0, 4, -4};

    private EnvironmentState() {
    }

    /**
     * Classifies the active dimension. Checks {@link Level#NETHER}/{@code hasCeiling()} and
     * {@link Level#END} <em>before</em> {@code hasSkyLight()} because MC 1.21.11 sets
     * {@code has_skylight: true} on {@code minecraft:the_end}.
     */
    public static int getDimensionMode(Level level) {
        if (level == null) {
            return DIM_OVERWORLD;
        }
        if (level.dimension() == Level.NETHER || level.dimensionType().hasCeiling()) {
            return DIM_NETHER;
        }
        if (level.dimension() == Level.END) {
            return DIM_END;
        }
        if (level.dimensionType().hasSkyLight()) {
            return DIM_OVERWORLD;
        }
        return DIM_END;
    }

    public static int getFogMode(Minecraft mc) {
        if (mc == null) {
            return FOG_NONE;
        }
        FogType fluid = FogType.NONE;
        if (mc.gameRenderer != null && mc.gameRenderer.getMainCamera() != null) {
            fluid = mc.gameRenderer.getMainCamera().getFluidInCamera();
        }
        if (fluid == FogType.LAVA) {
            return FOG_LAVA;
        }
        if (fluid == FogType.POWDER_SNOW) {
            return FOG_POWDER_SNOW;
        }
        if (mc.player != null) {
            if (mc.player.hasEffect(MobEffects.BLINDNESS)) {
                return FOG_BLINDNESS;
            }
            if (mc.player.hasEffect(MobEffects.DARKNESS)) {
                return FOG_DARKNESS;
            }
        }
        if (fluid == FogType.WATER) {
            return FOG_WATER;
        }
        return FOG_NONE;
    }

    public static boolean isCameraInWater(Minecraft mc) {
        return mc != null
                && mc.gameRenderer != null
                && mc.gameRenderer.getMainCamera() != null
                && mc.gameRenderer.getMainCamera().getFluidInCamera() == FogType.WATER;
    }

    /**
     * Finds the world-space Y coordinate of the water surface above the camera without any
     * per-frame heap allocation.
     *
     * <p>Scans upward from the camera block through water. If the center column hits an open
     * non-solid, non-ice block directly above water, returns {@code topWaterY + 8/9} immediately.
     * Otherwise (ice/frosted ice or solid overhang), probes 4 nearby columns ({@code ±4} in X/Z)
     * that also contain water at {@code cy}, preferring the highest open surface, then the
     * highest ice surface ({@code iceY + 8/9}), else the sealed ceiling ({@code topWaterY + 1.0}).
     */
    public static float findWaterSurfaceY(
            Level level, double camX, double camY, double camZ, BlockPos.MutableBlockPos mPos) {
        if (level == null) {
            return (float) camY;
        }
        int cx = Mth.floor(camX);
        int cy = Mth.floor(camY);
        int cz = Mth.floor(camZ);
        int maxY = Math.min(cy + 96, level.getMaxY());

        boolean hasOpen = false;
        float bestOpenY = -Float.MAX_VALUE;
        boolean hasIce = false;
        float bestIceY = -Float.MAX_VALUE;
        boolean hasSealed = false;
        float bestSealedY = -Float.MAX_VALUE;

        for (int i = 0; i < WATER_PROBE_OFF_X.length; i++) {
            int px = cx + WATER_PROBE_OFF_X[i];
            int pz = cz + WATER_PROBE_OFF_Z[i];
            if (i > 0) {
                mPos.set(px, cy, pz);
                if (!level.getFluidState(mPos).is(FluidTags.WATER)) {
                    continue;
                }
            }

            int topWaterY = cy;
            boolean foundCap = false;
            for (int y = cy; y <= maxY; y++) {
                mPos.set(px, y, pz);
                BlockState state = level.getBlockState(mPos);
                if (state.getFluidState().is(FluidTags.WATER)) {
                    topWaterY = y;
                    continue;
                }
                foundCap = true;
                boolean isIce = state.is(Blocks.ICE) || state.is(Blocks.FROSTED_ICE);
                if (!isIce && !state.isSolidRender()) {
                    float openY = topWaterY + 0.8888889f;
                    if (i == 0) {
                        return openY;
                    }
                    if (!hasOpen || openY > bestOpenY) {
                        hasOpen = true;
                        bestOpenY = openY;
                    }
                } else if (isIce) {
                    float iceY = y + 0.8888889f;
                    if (!hasIce || iceY > bestIceY) {
                        hasIce = true;
                        bestIceY = iceY;
                    }
                } else {
                    float sealedY = topWaterY + 1.0f;
                    if (!hasSealed || sealedY > bestSealedY) {
                        hasSealed = true;
                        bestSealedY = sealedY;
                    }
                }
                break;
            }
            if (!foundCap) {
                float sealedY = topWaterY + 1.0f;
                if (!hasSealed || sealedY > bestSealedY) {
                    hasSealed = true;
                    bestSealedY = sealedY;
                }
            }
        }

        if (hasOpen) {
            return bestOpenY;
        }
        if (hasIce) {
            return bestIceY;
        }
        if (hasSealed) {
            return bestSealedY;
        }
        return (float) camY;
    }

    public static float getRainLevel(Level level, int dimMode, float partialTick) {
        if (level == null || dimMode != DIM_OVERWORLD) {
            return 0.0f;
        }
        if (HybridConfig.TEST_RAIN >= 0.0f) {
            return Mth.clamp(HybridConfig.TEST_RAIN, 0.0f, 1.0f);
        }
        float benchRain = HybridBenchmarkHelper.getActiveSceneRain();
        if (benchRain >= 0.0f) {
            return Mth.clamp(benchRain, 0.0f, 1.0f);
        }
        return Mth.clamp(level.getRainLevel(partialTick), 0.0f, 1.0f);
    }

    public static float getThunderLevel(Level level, int dimMode, float partialTick) {
        if (level == null || dimMode != DIM_OVERWORLD) {
            return 0.0f;
        }
        if (HybridConfig.TEST_THUNDER >= 0.0f) {
            return Mth.clamp(HybridConfig.TEST_THUNDER, 0.0f, 1.0f);
        }
        float benchThunder = HybridBenchmarkHelper.getActiveSceneThunder();
        if (benchThunder >= 0.0f) {
            return Mth.clamp(benchThunder, 0.0f, 1.0f);
        }
        return Mth.clamp(level.getThunderLevel(partialTick), 0.0f, 1.0f);
    }

    public static float getRainWetness(Level level, int dimMode) {
        return getRainLevel(level, dimMode, 1.0f);
    }

    public static float getRainWetness(Level level, int dimMode, BlockPos pos) {
        if (level == null || dimMode != DIM_OVERWORLD) {
            return 0.0f;
        }
        float rain = getRainLevel(level, dimMode, 1.0f);
        if (rain <= 0.001f) {
            return 0.0f;
        }
        if (pos != null
                && level.getBiome(pos).value().getPrecipitationAt(pos, level.getSeaLevel()) != Biome.Precipitation.RAIN) {
            return 0.0f;
        }
        return rain;
    }

    public static float getNightVisionScale(Minecraft mc) {
        if (mc == null || mc.player == null || !mc.player.hasEffect(MobEffects.NIGHT_VISION)) {
            return 0.0f;
        }
        float partialTick = mc.getDeltaTracker() != null
                ? mc.getDeltaTracker().getGameTimeDeltaPartialTick(false)
                : 0.0f;
        float scale = GameRenderer.getNightVisionScale(mc.player, partialTick);
        if (!Float.isFinite(scale)) {
            return 0.0f;
        }
        return Math.clamp(scale, 0.0f, 1.0f);
    }

    public static void readEnvFogColor(int dimMode, float[] outRgb) {
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        if (VRenderSystem.shaderFogColor != null && VRenderSystem.shaderFogColor.buffer != null) {
            var fb = VRenderSystem.shaderFogColor.buffer.asFloatBuffer();
            if (fb.capacity() >= 3) {
                r = fb.get(0);
                g = fb.get(1);
                b = fb.get(2);
            }
        }
        if (!Float.isFinite(r) || !Float.isFinite(g) || !Float.isFinite(b)) {
            r = 0.0f;
            g = 0.0f;
            b = 0.0f;
        }
        r = Math.clamp(r, 0.0f, 1.0f);
        g = Math.clamp(g, 0.0f, 1.0f);
        b = Math.clamp(b, 0.0f, 1.0f);
        if ((r + g + b) < 0.005f) {
            if (dimMode == DIM_NETHER) {
                r = 0.24f;
                g = 0.055f;
                b = 0.04f;
            } else if (dimMode == DIM_END) {
                r = 0.09f;
                g = 0.07f;
                b = 0.13f;
            }
        }
        outRgb[0] = r;
        outRgb[1] = g;
        outRgb[2] = b;
    }
}
