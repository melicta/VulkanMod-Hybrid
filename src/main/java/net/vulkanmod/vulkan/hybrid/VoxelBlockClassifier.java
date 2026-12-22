package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.renderer.BiomeColors;
import net.minecraft.client.renderer.ItemBlockRenderTypes;
import net.minecraft.client.renderer.chunk.ChunkSectionLayer;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.EmptyBlockGetter;
import net.minecraft.core.Direction;
import net.minecraft.world.level.block.AbstractCandleBlock;
import net.minecraft.world.level.block.AbstractFurnaceBlock;
import net.minecraft.world.level.block.BeaconBeamBlock;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.SculkCatalystBlock;
import net.minecraft.world.level.block.SculkSensorBlock;
import net.minecraft.world.level.block.SculkShriekerBlock;
import net.minecraft.world.level.block.StainedGlassBlock;
import net.minecraft.world.level.block.StainedGlassPaneBlock;
import net.minecraft.world.level.block.state.properties.SculkSensorPhase;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.shapes.Shapes;
import net.minecraft.world.phys.shapes.VoxelShape;
import net.vulkanmod.render.chunk.build.RenderRegion;

import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Thread-safe block classification and quantized RGB24 color lookup for worker-thread CPU voxelization.
 * Uses {@link BlockState#getMapColor}, {@link BiomeColors},
 * and emissive overrides without touching OpenGL, {@code Minecraft.getInstance().getBlockColors()},
 * or the live {@code Level}.
 */
public final class VoxelBlockClassifier {

    private static final byte TINT_NONE = 0;
    private static final byte TINT_WATER = 1;
    private static final byte TINT_FOLIAGE = 2;
    private static final byte TINT_GRASS = 3;
    private static final byte TINT_GRASS_BLOCK = 4;

    private record FogProfile(float strength, float radius) {
    }

    private static final class Entry {
        final int packedVoxel;
        final int aabb24;
        final int emissiveSubBits;
        final int fogParams;
        final int staticRgb24;
        final int mapCol;
        final byte tintKind;
        final boolean dynamicShape;
        final boolean isAirOrSkipped;
        final int type;
        final int emission;

        Entry(int packedVoxel, int aabb24, int emissiveSubBits, int fogParams,
              int staticRgb24, int mapCol, byte tintKind, boolean dynamicShape,
              boolean isAirOrSkipped, int type, int emission) {
            this.packedVoxel = packedVoxel;
            this.aabb24 = aabb24;
            this.emissiveSubBits = emissiveSubBits;
            this.fogParams = fogParams;
            this.staticRgb24 = staticRgb24;
            this.mapCol = mapCol;
            this.tintKind = tintKind;
            this.dynamicShape = dynamicShape;
            this.isAirOrSkipped = isAirOrSkipped;
            this.type = type;
            this.emission = emission;
        }
    }

    private static final Entry SKIPPED_ENTRY = new Entry(
            0, VoxelSectionData.FULL_AABB, 0, 0,
            0, 0, TINT_NONE, false, true, 0, 0);

    private static final Entry DYNAMIC_ENTRY = new Entry(
            0, VoxelSectionData.FULL_AABB, 0, 0,
            0, 0, TINT_NONE, true, false, 0, 0);

    private static final FogProfile LAVA_FOG = new FogProfile(1.00f, 18.0f);
    private static final FogProfile CANDLE_FOG = new FogProfile(0.15f, 8.0f);
    private static final IdentityHashMap<Block, FogProfile> FOG_PROFILES = new IdentityHashMap<>();
    private static final IdentityHashMap<Block, Integer> EMISSIVE_COLOR_OVERRIDES = new IdentityHashMap<>();
    private static final ConcurrentHashMap<BlockState, Integer> STATIC_COLOR_CACHE = new ConcurrentHashMap<>(512);

    private static volatile Entry[] STATE_CACHE;
    private static volatile int cacheEpoch;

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
        FOG_PROFILES.put(Blocks.FIRE, new FogProfile(0.75f, 12.0f));
        FOG_PROFILES.put(Blocks.SOUL_FIRE, new FogProfile(0.60f, 11.0f));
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
        FOG_PROFILES.put(Blocks.SCULK_CATALYST, new FogProfile(0.20f, 10.0f));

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
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SCULK_CATALYST, 0x18D8E0);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SCULK_SHRIEKER, 0x18D8E0);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SCULK_SENSOR, 0x18E0E8);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CALIBRATED_SCULK_SENSOR, 0x40D8F0);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SCULK, 0x107078);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.SCULK_VEIN, 0x107078);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CAVE_VINES, 0xF0B440);
        EMISSIVE_COLOR_OVERRIDES.put(Blocks.CAVE_VINES_PLANT, 0xF0B440);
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

    public static synchronized void clearCache() {
        cacheEpoch++;
        STATE_CACHE = null;
        STATIC_COLOR_CACHE.clear();
    }

    public static int classifyAndPack(BlockState state, FluidState fluidState, RenderRegion region, BlockPos pos) {
        return classifyAndPack(state, fluidState, region, pos, null);
    }

    public static int classifyAndPack(BlockState state, FluidState fluidState, RenderRegion region, BlockPos pos, int[] outExtra) {
        if (fluidState != state.getFluidState()) {
            return classifyAndPackLive(state, fluidState, region, pos, outExtra);
        }
        int id = Block.BLOCK_STATE_REGISTRY.getId(state);
        if (id < 0) {
            return classifyAndPackLive(state, fluidState, region, pos, outExtra);
        }

        Entry entry = getOrComputeEntry(state, fluidState, id);
        if (entry.dynamicShape) {
            return classifyAndPackLive(state, fluidState, region, pos, outExtra);
        }

        if (outExtra != null) {
            if (outExtra.length >= 1) {
                outExtra[0] = entry.aabb24;
            }
            if (outExtra.length >= 2) {
                outExtra[1] = entry.emissiveSubBits;
            }
            if (outExtra.length >= 3) {
                outExtra[2] = entry.fogParams;
            }
        }

        if (entry.tintKind == TINT_NONE) {
            return entry.packedVoxel;
        }

        int rgb24 = resolveTintedRgb24(entry, region, pos);
        return VoxelSectionData.packVoxel(entry.type, entry.emission, rgb24);
    }

    private static Entry getOrComputeEntry(BlockState state, FluidState fluidState, int id) {
        Entry[] cache = STATE_CACHE;
        if (cache != null && id < cache.length) {
            Entry entry = cache[id];
            if (entry != null) {
                return entry;
            }
        }
        int epoch = cacheEpoch;
        Entry entry = buildEntry(state, fluidState);
        storeEntry(epoch, id, entry);
        return entry;
    }

    private static synchronized void storeEntry(int epoch, int id, Entry entry) {
        if (epoch != cacheEpoch) {
            return;
        }
        Entry[] cache = STATE_CACHE;
        if (cache == null || id >= cache.length) {
            int newSize = Math.max(Block.BLOCK_STATE_REGISTRY.size(), id + 1);
            Entry[] grown = cache == null ? new Entry[newSize] : Arrays.copyOf(cache, newSize);
            grown[id] = entry;
            STATE_CACHE = grown;
            return;
        }
        cache[id] = entry;
    }

    private static Entry buildEntry(BlockState state, FluidState fluidState) {
        boolean hasFluid = !fluidState.isEmpty();
        if (state.isAir() && !hasFluid) {
            return SKIPPED_ENTRY;
        }

        boolean isLava = hasFluid && fluidState.is(FluidTags.LAVA);
        int emission = resolveVoxelEmission(state, isLava);
        boolean hasDynamicBlockShape = state.getBlock().hasDynamicShape();

        int type;
        int aabb24 = VoxelSectionData.FULL_AABB;
        int emissiveSubBits = 0;
        int fogParams = 0;

        if (state.is(Blocks.LIGHT)) {
            if (emission <= 0 && !hasFluid) {
                return SKIPPED_ENTRY;
            }
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
            if (emission > 0) {
                int packed = VoxelSectionData.packVoxel(type, emission, 0xFFF4DC);
                return new Entry(packed, VoxelSectionData.FULL_AABB, 0, 0,
                        0xFFF4DC, 0, TINT_NONE, false, false, type, emission);
            }
        } else if (emission > 0) {
            type = HybridConfig.VOXEL_TYPE_EMISSIVE;
            fogParams = resolveFogParams(state, isLava);
            emissiveSubBits = resolveSpecialEmissiveSubBits(state);
            if (!isLava) {
                if (hasDynamicBlockShape) {
                    return DYNAMIC_ENTRY;
                }
                VoxelShape shape;
                try {
                    shape = state.getShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
                } catch (Exception ignored) {
                    return DYNAMIC_ENTRY;
                }
                if (!shape.isEmpty() && shape != Shapes.block()) {
                    if (state.hasOffsetFunction()) {
                        return DYNAMIC_ENTRY;
                    }
                    AABB box = shape.bounds();
                    int computedAabb = packAabbFromBox(box);
                    if (computedAabb != VoxelSectionData.FULL_AABB) {
                        type = HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE;
                        aabb24 = computedAabb;
                        if (emissiveSubBits == 0) {
                            emissiveSubBits = computeEmissiveSubBits(box);
                        }
                    }
                }
            }
        } else if (state.getRenderShape() == RenderShape.INVISIBLE && !hasFluid) {
            if (state.is(Blocks.BARRIER) || state.is(Blocks.STRUCTURE_VOID)) {
                return SKIPPED_ENTRY;
            }
            if (hasDynamicBlockShape) {
                return DYNAMIC_ENTRY;
            }
            boolean bothEmpty;
            try {
                bothEmpty = state.getCollisionShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).isEmpty()
                        && state.getShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).isEmpty();
            } catch (Exception ignored) {
                return DYNAMIC_ENTRY;
            }
            if (bothEmpty) {
                return SKIPPED_ENTRY;
            }
            type = classifyNonEmptyNonEmissive(state, fluidState, hasFluid, hasDynamicBlockShape);
            if (type < 0) {
                return DYNAMIC_ENTRY;
            }
            if (type == HybridConfig.VOXEL_TYPE_SOLID && !state.is(Blocks.POWDER_SNOW)) {
                int[] partialOut = tryComputePartialSolidAabb(state, hasDynamicBlockShape);
                if (partialOut == null) {
                    return DYNAMIC_ENTRY;
                }
                type = partialOut[0];
                aabb24 = partialOut[1];
            }
        } else if (state.is(Blocks.POWDER_SNOW)) {
            type = HybridConfig.VOXEL_TYPE_SOLID;
        } else if (!hasFluid && state.isSolidRender()) {
            type = HybridConfig.VOXEL_TYPE_SOLID;
        } else if (state.is(BlockTags.LEAVES)) {
            type = HybridConfig.VOXEL_TYPE_LEAVES;
        } else if (state.getBlock() instanceof StainedGlassBlock
                || state.getBlock() instanceof StainedGlassPaneBlock
                || state.is(Blocks.TINTED_GLASS)) {
            type = HybridConfig.VOXEL_TYPE_COLORED_GLASS;
        } else if (isSeeThroughTransparent(state)) {
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
        } else if (ItemBlockRenderTypes.getChunkRenderType(state) == ChunkSectionLayer.TRANSLUCENT) {
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
        } else {
            if (hasDynamicBlockShape) {
                return DYNAMIC_ENTRY;
            }
            boolean collisionEmpty;
            try {
                collisionEmpty = state.getCollisionShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).isEmpty();
            } catch (Exception ignored) {
                return DYNAMIC_ENTRY;
            }
            if ((hasFluid && collisionEmpty) || (!state.is(Blocks.SNOW) && collisionEmpty)) {
                type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
            } else {
                type = HybridConfig.VOXEL_TYPE_SOLID;
                VoxelShape shape;
                try {
                    shape = state.getShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
                } catch (Exception ignored) {
                    return DYNAMIC_ENTRY;
                }
                if (!shape.isEmpty() && shape != Shapes.block()) {
                    if (state.hasOffsetFunction()) {
                        return DYNAMIC_ENTRY;
                    }
                    int[] partialOut = new int[2];
                    classifyPartialShape(shape, partialOut);
                    type = partialOut[0];
                    aabb24 = partialOut[1];
                }
            }
        }

        // Resolve static color or biome tint kind.
        if (type == HybridConfig.VOXEL_TYPE_EMISSIVE || type == HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE) {
            Integer override = EMISSIVE_COLOR_OVERRIDES.get(state.getBlock());
            if (override != null) {
                int packed = VoxelSectionData.packVoxel(type, emission, override);
                return new Entry(packed, aabb24, emissiveSubBits, fogParams,
                        override, 0, TINT_NONE, false, false, type, emission);
            }
        }

        if (type == HybridConfig.VOXEL_TYPE_COLORED_GLASS) {
            if (state.is(Blocks.TINTED_GLASS)) {
                int rgb = 0x1C1824;
                int packed = VoxelSectionData.packVoxel(type, emission, rgb);
                return new Entry(packed, aabb24, emissiveSubBits, fogParams,
                        rgb, 0, TINT_NONE, false, false, type, emission);
            }
            if (state.getBlock() instanceof BeaconBeamBlock beamBlock) {
                int rgb = beamBlock.getColor().getTextureDiffuseColor() & 0x00FFFFFF;
                int packed = VoxelSectionData.packVoxel(type, emission, rgb);
                return new Entry(packed, aabb24, emissiveSubBits, fogParams,
                        rgb, 0, TINT_NONE, false, false, type, emission);
            }
        }

        if (state.is(Blocks.SNOW) || state.is(Blocks.SNOW_BLOCK)) {
            int rgb = 0xF2F6FC;
            int packed = VoxelSectionData.packVoxel(type, emission, rgb);
            return new Entry(packed, aabb24, emissiveSubBits, fogParams,
                    rgb, 0, TINT_NONE, false, false, type, emission);
        }

        if (type == HybridConfig.VOXEL_TYPE_TRANSPARENT && hasFluid && fluidState.is(FluidTags.WATER)) {
            return new Entry(0, VoxelSectionData.FULL_AABB | 1, emissiveSubBits, fogParams,
                    0x3F76E4, 0, TINT_WATER, false, false, type, emission);
        }

        int mapCol = state.getMapColor(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).col & 0x00FFFFFF;

        if (type == HybridConfig.VOXEL_TYPE_LEAVES) {
            int staticLeafTint = resolveStaticLeafTint(state);
            if (staticLeafTint != -1) {
                int rgb = mapCol != 0 ? lerpRgb24(staticLeafTint, mapCol, 0.25f) : staticLeafTint;
                int packed = VoxelSectionData.packVoxel(type, emission, rgb);
                return new Entry(packed, aabb24, emissiveSubBits, fogParams,
                        rgb, mapCol, TINT_NONE, false, false, type, emission);
            }
            if (!state.is(Blocks.CHERRY_LEAVES)
                    && !state.is(Blocks.AZALEA_LEAVES)
                    && !state.is(Blocks.FLOWERING_AZALEA_LEAVES)) {
                return new Entry(0, aabb24, emissiveSubBits, fogParams,
                        0x489030, mapCol, TINT_FOLIAGE, false, false, type, emission);
            }
        } else if (isBiomeTintedBlock(state)) {
            if (state.is(Blocks.VINE)) {
                return new Entry(0, aabb24, emissiveSubBits, fogParams,
                        0x489030, mapCol, TINT_FOLIAGE, false, false, type, emission);
            }
            if (state.is(Blocks.LILY_PAD)) {
                int rgb = mapCol != 0 ? lerpRgb24(0x208030, mapCol, 0.25f) : 0x208030;
                int packed = VoxelSectionData.packVoxel(type, emission, rgb);
                return new Entry(packed, aabb24, emissiveSubBits, fogParams,
                        rgb, mapCol, TINT_NONE, false, false, type, emission);
            }
            byte kind = state.is(Blocks.GRASS_BLOCK) ? TINT_GRASS_BLOCK : TINT_GRASS;
            return new Entry(0, aabb24, emissiveSubBits, fogParams,
                    0x7CBD6B, mapCol, kind, false, false, type, emission);
        }

        int rgb = mapCol != 0 ? mapCol : defaultRgbForType(type);
        int packed = VoxelSectionData.packVoxel(type, emission, rgb);
        return new Entry(packed, aabb24, emissiveSubBits, fogParams,
                rgb, mapCol, TINT_NONE, false, false, type, emission);
    }

    private static int classifyNonEmptyNonEmissive(BlockState state, FluidState fluidState, boolean hasFluid, boolean hasDynamicBlockShape) {
        if (state.is(Blocks.POWDER_SNOW)) {
            return HybridConfig.VOXEL_TYPE_SOLID;
        }
        if (!hasFluid && state.isSolidRender()) {
            return HybridConfig.VOXEL_TYPE_SOLID;
        }
        if (state.is(BlockTags.LEAVES)) {
            return HybridConfig.VOXEL_TYPE_LEAVES;
        }
        if (state.getBlock() instanceof StainedGlassBlock
                || state.getBlock() instanceof StainedGlassPaneBlock
                || state.is(Blocks.TINTED_GLASS)) {
            return HybridConfig.VOXEL_TYPE_COLORED_GLASS;
        }
        if (isSeeThroughTransparent(state)) {
            return HybridConfig.VOXEL_TYPE_TRANSPARENT;
        }
        if (ItemBlockRenderTypes.getChunkRenderType(state) == ChunkSectionLayer.TRANSLUCENT) {
            return HybridConfig.VOXEL_TYPE_TRANSPARENT;
        }
        if (hasDynamicBlockShape) {
            return -1;
        }
        boolean collisionEmpty;
        try {
            collisionEmpty = state.getCollisionShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).isEmpty();
        } catch (Exception ignored) {
            return -1;
        }
        if ((hasFluid && collisionEmpty) || (!state.is(Blocks.SNOW) && collisionEmpty)) {
            return HybridConfig.VOXEL_TYPE_TRANSPARENT;
        }
        return HybridConfig.VOXEL_TYPE_SOLID;
    }

    private static int[] tryComputePartialSolidAabb(BlockState state, boolean hasDynamicBlockShape) {
        if (hasDynamicBlockShape) {
            return null;
        }
        VoxelShape shape;
        try {
            shape = state.getShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
        } catch (Exception ignored) {
            return null;
        }
        if (!shape.isEmpty() && shape != Shapes.block()) {
            if (state.hasOffsetFunction()) {
                return null;
            }
            int[] out = new int[2];
            classifyPartialShape(shape, out);
            return out;
        }
        return new int[]{HybridConfig.VOXEL_TYPE_SOLID, VoxelSectionData.FULL_AABB};
    }

    /**
     * Classifies a non-empty, non-full partial solid {@link VoxelShape}.
     * Writes {@code outResult[0] = vtype} and {@code outResult[1] = aabb24 or 8-bit octant mask}.
     */
    private static void classifyPartialShape(VoxelShape shape, int[] outResult) {
        List<AABB> boxes = shape.toAabbs();
        if (boxes.isEmpty()) {
            outResult[0] = HybridConfig.VOXEL_TYPE_SOLID;
            outResult[1] = VoxelSectionData.FULL_AABB;
            return;
        }
        if (boxes.size() == 1) {
            int aabb24 = packAabbFromBox(boxes.get(0));
            if (aabb24 == VoxelSectionData.FULL_AABB) {
                outResult[0] = HybridConfig.VOXEL_TYPE_SOLID;
                outResult[1] = VoxelSectionData.FULL_AABB;
            } else {
                outResult[0] = HybridConfig.VOXEL_TYPE_PARTIAL;
                outResult[1] = aabb24;
            }
            return;
        }

        int mask = 0;
        int boxCount = boxes.size();
        for (int oy = 0; oy < 2; oy++) {
            double oy0 = oy * 0.5;
            double oy1 = oy0 + 0.5;
            for (int oz = 0; oz < 2; oz++) {
                double oz0 = oz * 0.5;
                double oz1 = oz0 + 0.5;
                for (int ox = 0; ox < 2; ox++) {
                    double ox0 = ox * 0.5;
                    double ox1 = ox0 + 0.5;
                    for (int i = 0; i < boxCount; i++) {
                        AABB b = boxes.get(i);
                        if (Math.min(b.maxX, ox1) - Math.max(b.minX, ox0) > 0.05
                                && Math.min(b.maxY, oy1) - Math.max(b.minY, oy0) > 0.05
                                && Math.min(b.maxZ, oz1) - Math.max(b.minZ, oz0) > 0.05) {
                            mask |= 1 << (ox | (oy << 1) | (oz << 2));
                            break;
                        }
                    }
                }
            }
        }

        if (mask == 0xFF) {
            outResult[0] = HybridConfig.VOXEL_TYPE_SOLID;
            outResult[1] = VoxelSectionData.FULL_AABB;
        } else if (mask == 0) {
            int aabb24 = packAabbFromBox(shape.bounds());
            if (aabb24 == VoxelSectionData.FULL_AABB) {
                outResult[0] = HybridConfig.VOXEL_TYPE_SOLID;
                outResult[1] = VoxelSectionData.FULL_AABB;
            } else {
                outResult[0] = HybridConfig.VOXEL_TYPE_PARTIAL;
                outResult[1] = aabb24;
            }
        } else {
            outResult[0] = VoxelSectionData.VOXEL_TYPE_PARTIAL_OCTANT;
            outResult[1] = mask;
        }
    }

    private static int resolveStaticLeafTint(BlockState state) {
        if (state.is(Blocks.SPRUCE_LEAVES)) {
            return 0x619961;
        }
        if (state.is(Blocks.BIRCH_LEAVES)) {
            return 0x80A755;
        }
        if (state.is(Blocks.MANGROVE_LEAVES)) {
            return 0x92C648;
        }
        return -1;
    }

    private static int defaultRgbForType(int type) {
        return (type == HybridConfig.VOXEL_TYPE_EMISSIVE || type == HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE) ? 0xFFCC77
                : (type == HybridConfig.VOXEL_TYPE_TRANSPARENT ? 0xA8D8EA : 0x989898);
    }

    private static int resolveTintedRgb24(Entry entry, RenderRegion region, BlockPos pos) {
        switch (entry.tintKind) {
            case TINT_WATER -> {
                try {
                    return BiomeColors.getAverageWaterColor(region, pos) & 0x00FFFFFF;
                } catch (Exception ignored) {
                    return 0x3F76E4;
                }
            }
            case TINT_FOLIAGE -> {
                int tint;
                try {
                    tint = BiomeColors.getAverageFoliageColor(region, pos) & 0x00FFFFFF;
                } catch (Exception ignored) {
                    tint = 0x489030;
                }
                return entry.mapCol != 0 ? lerpRgb24(tint, entry.mapCol, 0.25f) : tint;
            }
            case TINT_GRASS -> {
                int tint;
                try {
                    tint = BiomeColors.getAverageGrassColor(region, pos) & 0x00FFFFFF;
                } catch (Exception ignored) {
                    tint = 0x7CBD6B;
                }
                return entry.mapCol != 0 ? lerpRgb24(tint, entry.mapCol, 0.25f) : tint;
            }
            case TINT_GRASS_BLOCK -> {
                int tint;
                try {
                    tint = BiomeColors.getAverageGrassColor(region, pos) & 0x00FFFFFF;
                } catch (Exception ignored) {
                    tint = 0x7CBD6B;
                }
                int rgb = entry.mapCol != 0 ? lerpRgb24(tint, entry.mapCol, 0.25f) : tint;
                return lerpRgb24(rgb, 0x79553A, 0.55f);
            }
            default -> {
                return entry.staticRgb24;
            }
        }
    }

    private static int packAabbFromBox(AABB box) {
        int minX = clampNibble((int) Math.floor(box.minX * 16.0 + 1e-4));
        int minY = clampNibble((int) Math.floor(box.minY * 16.0 + 1e-4));
        int minZ = clampNibble((int) Math.floor(box.minZ * 16.0 + 1e-4));
        int maxXm1 = Math.max(minX, clampNibble((int) Math.ceil(box.maxX * 16.0 - 1e-4) - 1));
        int maxYm1 = Math.max(minY, clampNibble((int) Math.ceil(box.maxY * 16.0 - 1e-4) - 1));
        int maxZm1 = Math.max(minZ, clampNibble((int) Math.ceil(box.maxZ * 16.0 - 1e-4) - 1));
        return VoxelSectionData.packAabb24(minX, minY, minZ, maxXm1, maxYm1, maxZm1);
    }

    private static int resolveVoxelEmission(BlockState state, boolean isLava) {
        if (isLava) {
            return 15;
        }
        Block block = state.getBlock();
        if (block == Blocks.CAVE_VINES || block == Blocks.CAVE_VINES_PLANT) {
            return state.getLightEmission() > 0 ? 4 : 0;
        }
        if (block instanceof AbstractFurnaceBlock) {
            return state.getValue(AbstractFurnaceBlock.LIT) ? 6 : 0;
        }
        if (block == Blocks.SCULK_CATALYST) {
            return state.getValue(SculkCatalystBlock.PULSE) ? 8 : 6;
        }
        if (block == Blocks.SCULK_SHRIEKER) {
            if (state.getValue(SculkShriekerBlock.SHRIEKING)) {
                return 5;
            }
            return state.getValue(SculkShriekerBlock.CAN_SUMMON) ? 3 : 1;
        }
        if (block instanceof SculkSensorBlock) {
            return SculkSensorBlock.getPhase(state) == SculkSensorPhase.ACTIVE ? 5 : 1;
        }
        if (block == Blocks.SCULK) {
            // Gives soft cyan bounce in voxel GI/IRC; BuildTask excludes SCULK from LightGrid.
            // SCULK_VEIN stays transparent in voxel grid so thin veins never block rays.
            return 1;
        }
        return Math.min(15, Math.max(0, state.getLightEmission()));
    }

    private static int resolveSpecialEmissiveSubBits(BlockState state) {
        Block block = state.getBlock();
        if (block instanceof AbstractFurnaceBlock && state.getValue(AbstractFurnaceBlock.LIT)) {
            Direction facing = state.getValue(AbstractFurnaceBlock.FACING);
            int subX = 7;
            int subZ = 7;
            int subY = (block == Blocks.BLAST_FURNACE) ? 5 : 3;
            switch (facing) {
                case NORTH -> subZ = 0;
                case SOUTH -> subZ = 15;
                case WEST -> subX = 0;
                case EAST -> subX = 15;
                default -> {}
            }
            return (subX << 16) | (subY << 20) | (subZ << 24) | (1 << 28);
        }
        if (block instanceof SculkSensorBlock) {
            // Place light at tendril height above the half-slab (y ~= 0.72)
            return (7 << 16) | (11 << 20) | (7 << 24) | (1 << 28);
        }
        if (block == Blocks.SCULK_SHRIEKER) {
            // Inner top soul swirl height (y ~= 0.59)
            return (7 << 16) | (9 << 20) | (7 << 24) | (1 << 28);
        }
        return 0;
    }

    private static int computeEmissiveSubBits(AABB box) {
        double fx = clampRange((box.minX + box.maxX) * 0.5, 0.18, 0.82);
        double fy = clampRange(box.minY + (box.maxY - box.minY) * 0.68, 0.18, 0.82);
        double fz = clampRange((box.minZ + box.maxZ) * 0.5, 0.18, 0.82);
        int subX = clampNibble((int) Math.floor(fx * 16.0));
        int subY = clampNibble((int) Math.floor(fy * 16.0));
        int subZ = clampNibble((int) Math.floor(fz * 16.0));
        return (subX << 16) | (subY << 20) | (subZ << 24) | (1 << 28);
    }

    private static int classifyAndPackLive(BlockState state, FluidState fluidState, RenderRegion region, BlockPos pos, int[] outExtra) {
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
        int emission = resolveVoxelEmission(state, isLava);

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
            int specialSub = resolveSpecialEmissiveSubBits(state);
            if (outExtra != null) {
                if (outExtra.length >= 2 && specialSub != 0) {
                    outExtra[1] = specialSub;
                }
                if (outExtra.length >= 3) {
                    outExtra[2] = resolveFogParams(state, isLava);
                }
            }
            if (!isLava) {
                VoxelShape shape = state.getShape(region, pos);
                if (!shape.isEmpty() && shape != Shapes.block()) {
                    AABB box = shape.bounds();
                    int aabb24 = packAabbFromBox(box);
                    if (aabb24 != VoxelSectionData.FULL_AABB) {
                        type = HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE;
                        if (outExtra != null && outExtra.length >= 2) {
                            outExtra[0] = aabb24;
                            if (specialSub == 0) {
                                outExtra[1] = computeEmissiveSubBits(box);
                            }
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
                int[] partialOut = new int[2];
                classifyPartialShape(shape, partialOut);
                type = partialOut[0];
                if (type != HybridConfig.VOXEL_TYPE_SOLID && outExtra != null && outExtra.length >= 1) {
                    outExtra[0] = partialOut[1];
                }
            }
        }

        if (type == HybridConfig.VOXEL_TYPE_TRANSPARENT && hasFluid && fluidState.is(FluidTags.WATER)
                && outExtra != null && outExtra.length >= 1) {
            outExtra[0] = VoxelSectionData.FULL_AABB | 1;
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
