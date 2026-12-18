package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.BiomeColors;
import net.minecraft.client.renderer.ItemBlockRenderTypes;
import net.minecraft.client.renderer.chunk.ChunkSectionLayer;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.block.BeaconBeamBlock;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.StainedGlassBlock;
import net.minecraft.world.level.block.StainedGlassPaneBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.shapes.VoxelShape;
import net.vulkanmod.render.chunk.build.RenderRegion;

import java.util.IdentityHashMap;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Thread-safe block classification and quantized RGB24 color lookup for worker-thread CPU voxelization.
 * Uses {@link BlockState#getMapColor}, {@link BiomeColors}, {@link net.minecraft.client.color.block.BlockColors},
 * and emissive overrides without touching OpenGL or blocking the render thread.
 */
public final class VoxelBlockClassifier {

    private static final IdentityHashMap<Block, Integer> EMISSIVE_COLOR_OVERRIDES = new IdentityHashMap<>();
    private static final ConcurrentHashMap<BlockState, Integer> STATIC_COLOR_CACHE = new ConcurrentHashMap<>(512);

    static {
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
    }

    private VoxelBlockClassifier() {
    }

    public static int classifyAndPack(BlockState state, FluidState fluidState, RenderRegion region, BlockPos pos) {
        return classifyAndPack(state, fluidState, region, pos, null);
    }

    public static int classifyAndPack(BlockState state, FluidState fluidState, RenderRegion region, BlockPos pos, int[] outExtra) {
        if (outExtra != null && outExtra.length >= 2) {
            outExtra[0] = VoxelSectionData.FULL_AABB;
            outExtra[1] = 0;
        }

        boolean hasFluid = !fluidState.isEmpty();
        if (state.isAir() && !hasFluid) {
            return 0;
        }

        boolean isLava = hasFluid && fluidState.is(FluidTags.LAVA);
        int emission = isLava ? 15 : Math.min(15, Math.max(0, state.getLightEmission()));

        int type;
        if (emission > 0) {
            type = HybridConfig.VOXEL_TYPE_EMISSIVE;
            if (!isLava) {
                VoxelShape shape = state.getShape(region, pos);
                if (!shape.isEmpty()) {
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
        } else if (state.getRenderShape() == RenderShape.INVISIBLE && !hasFluid) {
            return 0;
        } else if (state.is(BlockTags.LEAVES)) {
            type = HybridConfig.VOXEL_TYPE_LEAVES;
        } else if (state.getBlock() instanceof StainedGlassBlock
                || state.getBlock() instanceof StainedGlassPaneBlock
                || state.is(Blocks.TINTED_GLASS)) {
            type = HybridConfig.VOXEL_TYPE_COLORED_GLASS;
        } else if (hasFluid || ItemBlockRenderTypes.getChunkRenderType(state) == ChunkSectionLayer.TRANSLUCENT) {
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
        } else if (!state.is(Blocks.SNOW) && state.getCollisionShape(region, pos).isEmpty()) {
            // Non-solid cross foliage (short grass, ferns, flowers, rails) should not cast 1m solid voxel shadows.
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
        } else {
            type = HybridConfig.VOXEL_TYPE_SOLID;
            VoxelShape shape = state.getShape(region, pos);
            if (!shape.isEmpty()) {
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

        if (!fluidState.isEmpty() && fluidState.is(FluidTags.WATER)) {
            try {
                return BiomeColors.getAverageWaterColor(region, pos) & 0x00FFFFFF;
            } catch (Exception ignored) {
                return 0x3F76E4;
            }
        }

        if (type == HybridConfig.VOXEL_TYPE_LEAVES || isBiomeTintedBlock(state)) {
            try {
                int tint = Minecraft.getInstance().getBlockColors().getColor(state, region, pos, 0);
                if (tint != -1) {
                    int rgb = tint & 0x00FFFFFF;
                    // Blend slightly toward block map color so birch/spruce/oak retain tonal variety.
                    int mapCol = state.getMapColor(region, pos).col & 0x00FFFFFF;
                    if (mapCol != 0) {
                        rgb = lerpRgb24(rgb, mapCol, 0.25f);
                    }
                    if (state.is(Blocks.GRASS_BLOCK)) {
                        return lerpRgb24(rgb, 0x79553A, 0.55f);
                    }
                    return rgb;
                }
            } catch (Exception ignored) {
            }
            if (type == HybridConfig.VOXEL_TYPE_LEAVES) {
                try {
                    return BiomeColors.getAverageFoliageColor(region, pos) & 0x00FFFFFF;
                } catch (Exception ignored) {
                    return 0x489030;
                }
            }
        }

        Integer cached = STATIC_COLOR_CACHE.get(state);
        if (cached != null) {
            return cached;
        }

        int col = state.getMapColor(region, pos).col & 0x00FFFFFF;
        if (col == 0) {
            col = (type == HybridConfig.VOXEL_TYPE_EMISSIVE || type == HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE) ? 0xFFCC77
                    : (type == HybridConfig.VOXEL_TYPE_TRANSPARENT ? 0xA8D8EA : 0x989898);
        }
        STATIC_COLOR_CACHE.putIfAbsent(state, col);
        return col;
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
