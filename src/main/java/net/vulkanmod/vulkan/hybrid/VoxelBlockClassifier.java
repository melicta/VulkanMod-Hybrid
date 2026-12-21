package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.renderer.BiomeColors;
import net.minecraft.client.renderer.ItemBlockRenderTypes;
import net.minecraft.client.renderer.chunk.ChunkSectionLayer;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.EmptyBlockGetter;
import net.minecraft.world.level.block.AbstractCandleBlock;
import net.minecraft.world.level.block.BeaconBeamBlock;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.StainedGlassBlock;
import net.minecraft.world.level.block.StainedGlassPaneBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.shapes.Shapes;
import net.minecraft.world.phys.shapes.VoxelShape;
import net.vulkanmod.render.chunk.build.RenderRegion;

import java.util.IdentityHashMap;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Thread-safe block classification and quantized RGB24 color lookup for worker-thread CPU voxelization.
 * Uses {@link BlockState#getMapColor}, {@link BiomeColors},
 * and emissive overrides without touching OpenGL, {@code Minecraft.getInstance().getBlockColors()},
 * or the live {@code Level}.
 */
public final class VoxelBlockClassifier {

    private record FogProfile(float strength, float radius) {
    }

    private static final FogProfile LAVA_FOG = new FogProfile(1.00f, 18.0f);
    private static final FogProfile CANDLE_FOG = new FogProfile(0.15f, 8.0f);
    private static final IdentityHashMap<Block, FogProfile> FOG_PROFILES = new IdentityHashMap<>();
    private static final IdentityHashMap<Block, Integer> EMISSIVE_COLOR_OVERRIDES = new IdentityHashMap<>();
    private static final ConcurrentHashMap<BlockState, Integer> STATIC_COLOR_CACHE = new ConcurrentHashMap<>(512);

    static {
        // Block-fog profiles: strength relative to the field calibration and scatter radius in blocks.
        // Emissive blocks absent from this table contribute nothing to the block-fog volume (they
        // still light surfaces/GI normally). Lava is handled separately via isLava (covers flowing
        // lava) and all candle blocks via AbstractCandleBlock.
        FOG_PROFILES.put(Blocks.BEACON, new FogProfile(1.25f, 24.0f));
        FOG_PROFILES.put(Blocks.GLOWSTONE, new FogProfile(0.90f, 16.0f));
        FOG_PROFILES.put(Blocks.SEA_LANTERN, new FogProfile(0.85f, 16.0f));
        FOG_PROFILES.put(Blocks.SHROOMLIGHT, new FogProfile(0.85f, 15.0f));
        FOG_PROFILES.put(Blocks.OCHRE_FROGLIGHT, new FogProfile(0.80f, 15.0f));
        FOG_PROFILES.put(Blocks.VERDANT_FROGLIGHT, new FogProfile(0.80f, 15.0f));
        FOG_PROFILES.put(Blocks.PEARLESCENT_FROGLIGHT, new FogProfile(0.80f, 15.0f));
        FOG_PROFILES.put(Blocks.CAMPFIRE, new FogProfile(0.80f, 13.0f));
        FOG_PROFILES.put(Blocks.SOUL_CAMPFIRE, new FogProfile(0.65f, 12.0f));
        FOG_PROFILES.put(Blocks.NETHER_PORTAL, new FogProfile(0.55f, 14.0f));
        FOG_PROFILES.put(Blocks.RESPAWN_ANCHOR, new FogProfile(0.75f, 14.0f));
        FOG_PROFILES.put(Blocks.END_PORTAL, new FogProfile(0.55f, 13.0f));
        FOG_PROFILES.put(Blocks.END_GATEWAY, new FogProfile(0.50f, 12.0f));
        FOG_PROFILES.put(Blocks.JACK_O_LANTERN, new FogProfile(0.45f, 11.0f));
        FOG_PROFILES.put(Blocks.END_ROD, new FogProfile(0.40f, 11.0f));
        FOG_PROFILES.put(Blocks.CRYING_OBSIDIAN, new FogProfile(0.30f, 10.0f));
        FOG_PROFILES.put(Blocks.MAGMA_BLOCK, new FogProfile(0.20f, 9.0f));
        FOG_PROFILES.put(Blocks.TORCH, new FogProfile(0.20f, 10.0f));
        FOG_PROFILES.put(Blocks.WALL_TORCH, new FogProfile(0.20f, 10.0f));
        FOG_PROFILES.put(Blocks.SOUL_TORCH, new FogProfile(0.20f, 10.0f));
        FOG_PROFILES.put(Blocks.SOUL_WALL_TORCH, new FogProfile(0.20f, 10.0f));
        FOG_PROFILES.put(Blocks.LANTERN, new FogProfile(0.25f, 11.0f));
        FOG_PROFILES.put(Blocks.SOUL_LANTERN, new FogProfile(0.20f, 10.0f));
        FOG_PROFILES.put(Blocks.REDSTONE_LAMP, new FogProfile(0.20f, 11.0f));
        FOG_PROFILES.put(Blocks.REDSTONE_TORCH, new FogProfile(0.10f, 6.0f));
        FOG_PROFILES.put(Blocks.REDSTONE_WALL_TORCH, new FogProfile(0.10f, 6.0f));

        EMISSIVE_COLOR_OVERRIDES.put(Blocks.LAVA, 0xFF5A10);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.GLOWSTONE, 0xFFD478);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SEA_LANTERN, 0xB8F0E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SHROOMLIGHT, 0xFFA248);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.TORCH, 0xFFA844);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.WALL_TORCH, 0xFFA844);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SOUL_TORCH, 0x38E0E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SOUL_WALL_TORCH, 0x38E0E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.LANTERN, 0xFFAE48);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SOUL_LANTERN, 0x38E0E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CAMPFIRE, 0xFF7B28);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SOUL_CAMPFIRE, 0x38D8E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.JACK_O_LANTERN, 0xFFB030);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.REDSTONE_LAMP, 0xFF9838);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.REDSTONE_TORCH, 0xFF2818);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.REDSTONE_WALL_TORCH, 0xFF2818);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.OCHRE_FROGLIGHT, 0xFFE8A0);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.VERDANT_FROGLIGHT, 0xA0F8C0);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.PEARLESCENT_FROGLIGHT, 0xE8B8FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CRYING_OBSIDIAN, 0x9030E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.MAGMA_BLOCK, 0xE85818);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.END_ROD, 0xFFF4DC);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.RESPAWN_ANCHOR, 0xA040FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.BEACON, 0xB8F8FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.AMETHYST_CLUSTER, 0xB870FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.NETHER_PORTAL, 0xB828FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.END_PORTAL, 0x283880);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.END_GATEWAY, 0x402080);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CANDLE, 0xFFD068);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.WHITE_CANDLE, 0xFFE8B8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.ORANGE_CANDLE, 0xFF9838);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.MAGENTA_CANDLE, 0xF058E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.LIGHT_BLUE_CANDLE, 0x60C8FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.YELLOW_CANDLE, 0xFFE048);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.LIME_CANDLE, 0x80F040);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.PINK_CANDLE, 0xFF88B8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CYAN_CANDLE, 0x40D8E0);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.PURPLE_CANDLE, 0xB050FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.BLUE_CANDLE, 0x4878FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.GREEN_CANDLE, 0x58C048);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.RED_CANDLE, 0xFF4438);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.FURNACE, 0xFF8828);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.BLAST_FURNACE, 0xFF9830);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SMOKER, 0xFF7A24);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.LAVA_CAULDRON, 0xFF5A10);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.REDSTONE_ORE, 0xFF2818);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.DEEPSLATE_REDSTONE_ORE, 0xFF2818);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.FIRE, 0xFF8C24);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SOUL_FIRE, 0x38D8E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CAVE_VINES, 0xFFD060);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CAVE_VINES_PLANT, 0xFFD060);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.COPPER_BULB, 0xFFAA44);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.EXPOSED_COPPER_BULB, 0xFFAA44);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.WEATHERED_COPPER_BULB, 0xFFAA44);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.OXIDIZED_COPPER_BULB, 0xFFAA44);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.WAXED_COPPER_BULB, 0xFFAA44);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.WAXED_EXPOSED_COPPER_BULB, 0xFFAA44);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.WAXED_WEATHERED_COPPER_BULB, 0xFFAA44);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.WAXED_OXIDIZED_COPPER_BULB, 0xFFAA44);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SEA_PICKLE, 0xB8F8B8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.GLOW_LICHEN, 0x80B090);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CONDUIT, 0x60F0F8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.ENCHANTING_TABLE, 0x60C8FF);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.BREWING_STAND, 0xFFB858);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.ENDER_CHEST, 0x5A2E88);
    }

    private VoxelBlockClassifier() {
    }

    public static int classifyAndPack(BlockState state, FluidState fluidState, RenderRegion region, BlockPos pos) {
        return classifyAndPack(state, fluidState, region, pos, null);
    }

    public static int classifyAndPack(BlockState state, FluidState fluidState, RenderRegion region, BlockPos pos, int[] outExtra) {
        if (outExtra != null) {
            if (outExtra.length >= 1) {
                outExtra[0] = VoxelSectionData.FULL_AABB;
            }
            if (outExtra.length >= 2) {
                outExtra[1] = 0;
            }
            if (outExtra.length >= 3) {
                outExtra[2] = 0;
            }
        }

        boolean hasFluid = !fluidState.isEmpty();
        if (state.isAir() && !hasFluid) {
            return 0;
        }

        boolean isLava = hasFluid && fluidState.is(FluidTags.LAVA);
        int emission = isLava ? 15 : Math.min(15, Math.max(0, state.getLightEmission()));

        int type;
        if (state.is(Blocks.LIGHT)) {
            if (emission <= 0 && !hasFluid) {
                return 0;
            }
            // Do not emit solid occupancy for invisible light blocks.
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
            if (emission > 0) {
                return VoxelSectionData.packVoxel(type, emission, 0xFFF4DC);
            }
        } else if (emission > 0) {
            type = HybridConfig.VOXEL_TYPE_EMISSIVE;
            if (outExtra != null && outExtra.length >= 3) {
                outExtra[2] = resolveFogParams(state, isLava);
            }
            if (!isLava) {
                VoxelShape shape = state.getShape(region, pos);
                if (!shape.isEmpty() && shape != Shapes.block()) {
                    AABB box = shape.bounds();
                    int minX = clampNibble((int) Math.floor(box.minX * 16.0 + 1e-4));
                    int minY = clampNibble((int) Math.floor(box.minY * 16.0 + 1e-4));
                    int minZ = clampNibble((int) Math.floor(box.minZ * 16.0 + 1e-4));
                    int maxXm1 = Math.max(minX, clampNibble((int) Math.ceil(box.maxX * 16.0 - 1e-4) - 1));
                    int maxYm1 = Math.max(minY, clampNibble((int) Math.ceil(box.maxY * 16.0 - 1e-4) - 1));
                    int maxZm1 = Math.max(minZ, clampNibble((int) Math.ceil(box.maxZ * 16.0 - 1e-4) - 1));
                    int aabb24 = VoxelSectionData.packAabb24(minX, minY, minZ, maxXm1, maxYm1, maxZm1);
                    if (aabb24 != VoxelSectionData.FULL_AABB) {
                        type = HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE;
                        if (outExtra != null && outExtra.length >= 2) {
                            outExtra[0] = aabb24;
                            double fx = clampRange((box.minX + box.maxX) * 0.5, 0.18, 0.82);
                            double fy = clampRange(box.minY + (box.maxY - box.minY) * 0.68, 0.18, 0.82);
                            double fz = clampRange((box.minZ + box.maxZ) * 0.5, 0.18, 0.82);
                            int subX = clampNibble((int) Math.floor(fx * 16.0));
                            int subY = clampNibble((int) Math.floor(fy * 16.0));
                            int subZ = clampNibble((int) Math.floor(fz * 16.0));
                            outExtra[1] = (subX << 16) | (subY << 20) | (subZ << 24) | (1 << 28);
                        }
                    }
                }
            }
        } else if (state.getRenderShape() == RenderShape.INVISIBLE && !hasFluid
                && (state.is(Blocks.BARRIER)
                        || state.is(Blocks.STRUCTURE_VOID)
                        || (state.getCollisionShape(region, pos).isEmpty() && state.getShape(region, pos).isEmpty()))) {
            return 0;
        } else if (state.is(Blocks.POWDER_SNOW)) {
            type = HybridConfig.VOXEL_TYPE_SOLID;
        } else if (!hasFluid && state.isSolidRender()) {
            // Fast path for ~95% of opaque full cubes (stone, deepslate, dirt, planks, ores):
            // skips tag checks, ItemBlockRenderTypes HashMap lookup, collision shape, and AABB allocation.
            type = HybridConfig.VOXEL_TYPE_SOLID;
        } else if (state.is(BlockTags.LEAVES)) {
            type = HybridConfig.VOXEL_TYPE_LEAVES;
        } else if (state.getBlock() instanceof StainedGlassBlock
                || state.getBlock() instanceof StainedGlassPaneBlock
                || state.is(Blocks.TINTED_GLASS)) {
            type = HybridConfig.VOXEL_TYPE_COLORED_GLASS;
        } else if (isSeeThroughTransparent(state)) {
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
        } else if (ItemBlockRenderTypes.getChunkRenderType(state) == ChunkSectionLayer.TRANSLUCENT
                || (hasFluid && state.getCollisionShape(region, pos).isEmpty())) {
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
        } else if (!state.is(Blocks.SNOW) && state.getCollisionShape(region, pos).isEmpty()) {
            // Non-solid cross foliage (short grass, ferns, flowers, rails) should not cast 1m solid voxel shadows.
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
        } else {
            type = HybridConfig.VOXEL_TYPE_SOLID;
            VoxelShape shape = state.getShape(region, pos);
            if (!shape.isEmpty() && shape != Shapes.block()) {
                AABB box = shape.bounds();
                int minX = clampNibble((int) Math.floor(box.minX * 16.0 + 1e-4));
                int minY = clampNibble((int) Math.floor(box.minY * 16.0 + 1e-4));
                int minZ = clampNibble((int) Math.floor(box.minZ * 16.0 + 1e-4));
                int maxXm1 = Math.max(minX, clampNibble((int) Math.ceil(box.maxX * 16.0 - 1e-4) - 1));
                int maxYm1 = Math.max(minY, clampNibble((int) Math.ceil(box.maxY * 16.0 - 1e-4) - 1));
                int maxZm1 = Math.max(minZ, clampNibble((int) Math.ceil(box.maxZ * 16.0 - 1e-4) - 1));
                int aabb24 = VoxelSectionData.packAabb24(minX, minY, minZ, maxXm1, maxYm1, maxZm1);
                if (aabb24 != VoxelSectionData.FULL_AABB) {
                    type = HybridConfig.VOXEL_TYPE_PARTIAL;
                    if (outExtra != null && outExtra.length >= 1) {
                        outExtra[0] = aabb24;
                    }
                }
            }
        }

        int rgb24 = resolveRgb24(state, fluidState, region, pos, type);
        return VoxelSectionData.packVoxel(type, emission, rgb24);
    }

    private static int resolveFogParams(BlockState state, boolean isLava) {
        if (isLava) {
            return VoxelSectionData.packFogParams(LAVA_FOG.strength(), LAVA_FOG.radius());
        }
        Block block = state.getBlock();
        FogProfile profile = FOG_PROFILES.get(block);
        if (profile == null && block instanceof AbstractCandleBlock) {
            profile = CANDLE_FOG;
        }
        return profile != null ? VoxelSectionData.packFogParams(profile.strength(), profile.radius()) : 0;
    }

    private static int resolveRgb24(BlockState state, FluidState fluidState, RenderRegion region, BlockPos pos, int type) {
        if (type == HybridConfig.VOXEL_TYPE_EMISSIVE || type == HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE) {
            Integer override = EMISSIVE_COLOR_OVERRIDES.get(state.getBlock());
            if (override != null) {
                return override;
            }
        }

        if (type == HybridConfig.VOXEL_TYPE_COLORED_GLASS) {
            if (state.is(Blocks.TINTED_GLASS)) {
                return 0x1C1824;
            }
            if (state.getBlock() instanceof BeaconBeamBlock beamBlock) {
                return beamBlock.getColor().getTextureDiffuseColor() & 0x00FFFFFF;
            }
        }

        if (state.is(Blocks.SNOW) || state.is(Blocks.SNOW_BLOCK)) {
            return 0xF2F6FC;
        }

        if (type == HybridConfig.VOXEL_TYPE_TRANSPARENT && !fluidState.isEmpty() && fluidState.is(FluidTags.WATER)) {
            try {
                return BiomeColors.getAverageWaterColor(region, pos) & 0x00FFFFFF;
            } catch (Exception ignored) {
                return 0x3F76E4;
            }
        }

        if (type == HybridConfig.VOXEL_TYPE_LEAVES || isBiomeTintedBlock(state)) {
            int tint = resolveBiomeTint(state, region, pos, type);
            if (tint != -1) {
                int rgb = tint & 0x00FFFFFF;
                // Blend slightly toward block map color so birch/spruce/oak retain tonal variety.
                int mapCol = state.getMapColor(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).col & 0x00FFFFFF;
                if (mapCol != 0) {
                    rgb = lerpRgb24(rgb, mapCol, 0.25f);
                }
                if (state.is(Blocks.GRASS_BLOCK)) {
                    return lerpRgb24(rgb, 0x79553A, 0.55f);
                }
                return rgb;
            }
        }

        Integer cached = STATIC_COLOR_CACHE.get(state);
        if (cached != null) {
            return cached;
        }

        int col = state.getMapColor(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).col & 0x00FFFFFF;
        if (col == 0) {
            col = (type == HybridConfig.VOXEL_TYPE_EMISSIVE || type == HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE) ? 0xFFCC77
                    : (type == HybridConfig.VOXEL_TYPE_TRANSPARENT ? 0xA8D8EA : 0x989898);
        }
        STATIC_COLOR_CACHE.putIfAbsent(state, col);
        return col;
    }

    private static int resolveBiomeTint(BlockState state, RenderRegion region, BlockPos pos, int type) {
        if (type == HybridConfig.VOXEL_TYPE_LEAVES) {
            if (state.is(Blocks.SPRUCE_LEAVES)) {
                return 0x619961;
            }
            if (state.is(Blocks.BIRCH_LEAVES)) {
                return 0x80A755;
            }
            if (state.is(Blocks.MANGROVE_LEAVES)) {
                return 0x92C648;
            }
            if (state.is(Blocks.CHERRY_LEAVES)
                    || state.is(Blocks.AZALEA_LEAVES)
                    || state.is(Blocks.FLOWERING_AZALEA_LEAVES)) {
                return -1;
            }
            try {
                return BiomeColors.getAverageFoliageColor(region, pos) & 0x00FFFFFF;
            } catch (Exception ignored) {
                return 0x489030;
            }
        }
        if (state.is(Blocks.VINE)) {
            try {
                return BiomeColors.getAverageFoliageColor(region, pos) & 0x00FFFFFF;
            } catch (Exception ignored) {
                return 0x489030;
            }
        }
        if (state.is(Blocks.LILY_PAD)) {
            return 0x208030;
        }
        try {
            return BiomeColors.getAverageGrassColor(region, pos) & 0x00FFFFFF;
        } catch (Exception ignored) {
            return 0x7CBD6B;
        }
    }

    private static boolean isSeeThroughTransparent(BlockState state) {
        if (state.getLightBlock() != 0 || state.canOcclude()) {
            return false;
        }
        return state.is(Blocks.GLASS)
                || state.is(Blocks.GLASS_PANE)
                || state.is(Blocks.IRON_BARS)
                || state.is(Blocks.SPAWNER)
                || state.is(Blocks.TRIAL_SPAWNER)
                || state.is(Blocks.COPPER_GRATE)
                || state.is(Blocks.EXPOSED_COPPER_GRATE)
                || state.is(Blocks.WEATHERED_COPPER_GRATE)
                || state.is(Blocks.OXIDIZED_COPPER_GRATE)
                || state.is(Blocks.WAXED_COPPER_GRATE)
                || state.is(Blocks.WAXED_EXPOSED_COPPER_GRATE)
                || state.is(Blocks.WAXED_WEATHERED_COPPER_GRATE)
                || state.is(Blocks.WAXED_OXIDIZED_COPPER_GRATE);
    }

    private static int clampNibble(int v) {
        return Math.min(15, Math.max(0, v));
    }

    private static double clampRange(double v, double lo, double hi) {
        return Math.min(hi, Math.max(lo, v));
    }

    private static boolean isBiomeTintedBlock(BlockState state) {
        return state.is(Blocks.GRASS_BLOCK)
                || state.is(Blocks.SHORT_GRASS)
                || state.is(Blocks.TALL_GRASS)
                || state.is(Blocks.FERN)
                || state.is(Blocks.LARGE_FERN)
                || state.is(Blocks.VINE)
                || state.is(Blocks.SUGAR_CANE)
                || state.is(Blocks.LILY_PAD);
    }

    private static int lerpRgb24(int a, int b, float t) {
        int ar = (a >> 16) & 0xFF, ag = (a >> 8) & 0xFF, ab = a & 0xFF;
        int br = (b >> 16) & 0xFF, bg = (b >> 8) & 0xFF, bb = b & 0xFF;
        int r = Math.min(255, Math.max(0, Math.round(ar + (br - ar) * t)));
        int g = Math.min(255, Math.max(0, Math.round(ag + (bg - ag) * t)));
        int bl = Math.min(255, Math.max(0, Math.round(ab + (bb - ab) * t)));
        return (r << 16) | (g << 8) | bl;
    }
}
