package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.renderer.BiomeColors;
import net.minecraft.client.renderer.ItemBlockRenderTypes;
import net.minecraft.client.renderer.chunk.ChunkSectionLayer;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.BlockGetter;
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

    private static final int RESULT_SKIP = 0;
    private static final int RESULT_OK = 1;
    private static final int RESULT_DYNAMIC = 2;

    // Thread-local scratch: [0]=type, [1]=emission, [2]=aabb24, [3]=emissiveSubBits,
    // [4]=fogParams, [5]=staticRgb24, [6]=rawMapCol
    private static final ThreadLocal<int[]> SCRATCH_TL = ThreadLocal.withInitial(() -> new int[7]);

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

        int rgb24 = resolveTintedRgb24(entry.tintKind, entry.mapCol, entry.staticRgb24, region, pos);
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
        int[] scratch = SCRATCH_TL.get();
        int result = classifyVoxel(state, fluidState, null, null, scratch);
        if (result == RESULT_SKIP) {
            return SKIPPED_ENTRY;
        }
        if (result == RESULT_DYNAMIC) {
            return DYNAMIC_ENTRY;
        }

        int type = scratch[0];
        int emission = scratch[1];
        int aabb24 = scratch[2];
        int emissiveSubBits = scratch[3];
        int fogParams = scratch[4];
        byte tintKind = resolveStaticOrTintKind(state, fluidState, type, emission, scratch);
        int staticRgb24 = scratch[5];
        int mapCol = scratch[6];
        int packed = (tintKind == TINT_NONE)
                ? VoxelSectionData.packVoxel(type, emission, staticRgb24)
                : 0;
        return new Entry(packed, aabb24, emissiveSubBits, fogParams,
                staticRgb24, mapCol, tintKind, false, false, type, emission);
    }

    /**
     * Shared zero-allocation voxel classifier used for both {@link #STATE_CACHE} entry
     * construction ({@code level == null}) and live fallback classification.
     * Writes {@code out[0]=type, out[1]=emission, out[2]=aabb24, out[3]=emissiveSubBits, out[4]=fogParams}.
     */
    private static int classifyVoxel(
            BlockState state, FluidState fluidState,
            BlockGetter level, BlockPos pos,
            int[] out
    ) {
        out[0] = 0;
        out[1] = 0;
        out[2] = VoxelSectionData.FULL_AABB;
        out[3] = 0;
        out[4] = 0;

        boolean hasFluid = !fluidState.isEmpty();
        if (state.isAir() && !hasFluid) {
            return RESULT_SKIP;
        }

        boolean isCacheBuild = (level == null);
        BlockGetter queryLevel = isCacheBuild ? EmptyBlockGetter.INSTANCE : level;
        BlockPos queryPos = isCacheBuild ? BlockPos.ZERO : pos;
        boolean isLava = hasFluid && fluidState.is(FluidTags.LAVA);
        int emission = resolveVoxelEmission(state, isLava);
        boolean hasDynamicBlockShape = isCacheBuild && state.getBlock().hasDynamicShape();

        int type;
        if (state.is(Blocks.LIGHT)) {
            if (emission <= 0 && !hasFluid) {
                return RESULT_SKIP;
            }
            // Do not emit solid occupancy for invisible light blocks.
            type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
            if (emission > 0) {
                out[0] = type;
                out[1] = emission;
                return RESULT_OK;
            }
        } else if (emission > 0) {
            type = HybridConfig.VOXEL_TYPE_EMISSIVE;
            int specialSub = resolveSpecialEmissiveSubBits(state);
            out[3] = specialSub;
            out[4] = resolveFogParams(state, isLava);
            if (!isLava) {
                if (hasDynamicBlockShape) {
                    return RESULT_DYNAMIC;
                }
                VoxelShape shape;
                if (isCacheBuild) {
                    try {
                        shape = state.getShape(queryLevel, queryPos);
                    } catch (Exception ignored) {
                        return RESULT_DYNAMIC;
                    }
                } else {
                    shape = state.getShape(queryLevel, queryPos);
                }
                if (!shape.isEmpty() && shape != Shapes.block()) {
                    if (isCacheBuild && state.hasOffsetFunction()) {
                        return RESULT_DYNAMIC;
                    }
                    AABB box = shape.bounds();
                    int computedAabb = packAabbFromBox(box);
                    if (computedAabb != VoxelSectionData.FULL_AABB) {
                        type = HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE;
                        out[2] = computedAabb;
                        if (specialSub == 0) {
                            out[3] = computeEmissiveSubBits(box);
                        }
                    }
                }
            }
        } else {
            if (state.getRenderShape() == RenderShape.INVISIBLE && !hasFluid) {
                if (state.is(Blocks.BARRIER) || state.is(Blocks.STRUCTURE_VOID)) {
                    return RESULT_SKIP;
                }
                if (hasDynamicBlockShape) {
                    return RESULT_DYNAMIC;
                }
                boolean bothEmpty;
                if (isCacheBuild) {
                    try {
                        bothEmpty = state.getCollisionShape(queryLevel, queryPos).isEmpty()
                                && state.getShape(queryLevel, queryPos).isEmpty();
                    } catch (Exception ignored) {
                        return RESULT_DYNAMIC;
                    }
                } else {
                    bothEmpty = state.getCollisionShape(queryLevel, queryPos).isEmpty()
                            && state.getShape(queryLevel, queryPos).isEmpty();
                }
                if (bothEmpty) {
                    return RESULT_SKIP;
                }
            }

            if (state.is(Blocks.POWDER_SNOW)) {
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
            } else if (ItemBlockRenderTypes.getChunkRenderType(state) == ChunkSectionLayer.TRANSLUCENT) {
                type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
            } else {
                if (hasDynamicBlockShape) {
                    return RESULT_DYNAMIC;
                }
                boolean collisionEmpty;
                if (isCacheBuild) {
                    try {
                        collisionEmpty = state.getCollisionShape(queryLevel, queryPos).isEmpty();
                    } catch (Exception ignored) {
                        return RESULT_DYNAMIC;
                    }
                } else {
                    collisionEmpty = state.getCollisionShape(queryLevel, queryPos).isEmpty();
                }
                if ((hasFluid && collisionEmpty) || (!state.is(Blocks.SNOW) && collisionEmpty)) {
                    // Non-solid cross foliage (short grass, ferns, flowers, rails) should not cast 1m solid voxel shadows.
                    type = HybridConfig.VOXEL_TYPE_TRANSPARENT;
                } else {
                    type = HybridConfig.VOXEL_TYPE_SOLID;
                    VoxelShape shape;
                    if (isCacheBuild) {
                        try {
                            shape = state.getShape(queryLevel, queryPos);
                        } catch (Exception ignored) {
                            return RESULT_DYNAMIC;
                        }
                    } else {
                        shape = state.getShape(queryLevel, queryPos);
                    }
                    if (!shape.isEmpty() && shape != Shapes.block()) {
                        if (isCacheBuild && state.hasOffsetFunction()) {
                            return RESULT_DYNAMIC;
                        }
                        classifyPartialShape(shape, out, 2);
                        type = out[0];
                    }
                }
            }
        }

        // Preserve Phase 3B water voxel tag.
        if (type == HybridConfig.VOXEL_TYPE_TRANSPARENT && hasFluid && fluidState.is(FluidTags.WATER)) {
            out[2] = VoxelSectionData.FULL_AABB | 1;
        }
        out[0] = type;
        out[1] = emission;
        return RESULT_OK;
    }

    /**
     * Classifies a non-empty, non-full partial solid {@link VoxelShape}.
     * Writes {@code outResult[0] = vtype} and {@code outResult[aabbIndex] = aabb24 or 8-bit octant mask}.
     */
    private static void classifyPartialShape(VoxelShape shape, int[] outResult, int aabbIndex) {
        List<AABB> boxes = shape.toAabbs();
        if (boxes.isEmpty()) {
            outResult[0] = HybridConfig.VOXEL_TYPE_SOLID;
            outResult[aabbIndex] = VoxelSectionData.FULL_AABB;
            return;
        }
        if (boxes.size() == 1) {
            int aabb24 = packAabbFromBox(boxes.get(0));
            if (aabb24 == VoxelSectionData.FULL_AABB) {
                outResult[0] = HybridConfig.VOXEL_TYPE_SOLID;
                outResult[aabbIndex] = VoxelSectionData.FULL_AABB;
            } else {
                outResult[0] = HybridConfig.VOXEL_TYPE_PARTIAL;
                outResult[aabbIndex] = aabb24;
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
            outResult[aabbIndex] = VoxelSectionData.FULL_AABB;
        } else if (mask == 0) {
            int aabb24 = packAabbFromBox(shape.bounds());
            if (aabb24 == VoxelSectionData.FULL_AABB) {
                outResult[0] = HybridConfig.VOXEL_TYPE_SOLID;
                outResult[aabbIndex] = VoxelSectionData.FULL_AABB;
            } else {
                outResult[0] = HybridConfig.VOXEL_TYPE_PARTIAL;
                outResult[aabbIndex] = aabb24;
            }
        } else {
            outResult[0] = HybridConfig.VOXEL_TYPE_PARTIAL_OCTANT;
            outResult[aabbIndex] = mask;
        }
    }

    private static byte resolveStaticOrTintKind(
            BlockState state, FluidState fluidState,
            int type, int emission, int[] out
    ) {
        out[6] = 0;
        if (type == HybridConfig.VOXEL_TYPE_TRANSPARENT && emission > 0 && state.is(Blocks.LIGHT)) {
            out[5] = 0xFFF4DC;
            return TINT_NONE;
        }

        if (type == HybridConfig.VOXEL_TYPE_EMISSIVE || type == HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE) {
            Integer override = EMISSIVE_COLOR_OVERRIDES.get(state.getBlock());
            if (override != null) {
                out[5] = override;
                return TINT_NONE;
            }
        }

        if (type == HybridConfig.VOXEL_TYPE_COLORED_GLASS) {
            if (state.is(Blocks.TINTED_GLASS)) {
                out[5] = 0x1C1824;
                return TINT_NONE;
            }
            if (state.getBlock() instanceof BeaconBeamBlock beamBlock) {
                out[5] = beamBlock.getColor().getTextureDiffuseColor() & 0x00FFFFFF;
                return TINT_NONE;
            }
        }

        if (state.is(Blocks.SNOW) || state.is(Blocks.SNOW_BLOCK)) {
            out[5] = 0xF2F6FC;
            return TINT_NONE;
        }

        if (type == HybridConfig.VOXEL_TYPE_TRANSPARENT && !fluidState.isEmpty() && fluidState.is(FluidTags.WATER)) {
            out[5] = 0x3F76E4;
            return TINT_WATER;
        }

        if (type == HybridConfig.VOXEL_TYPE_LEAVES) {
            int mapCol = state.getMapColor(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).col & 0x00FFFFFF;
            out[6] = mapCol;
            int staticLeafTint = resolveStaticLeafTint(state);
            if (staticLeafTint != -1) {
                out[5] = mapCol != 0 ? lerpRgb24(staticLeafTint, mapCol, 0.25f) : staticLeafTint;
                return TINT_NONE;
            }
            if (!state.is(Blocks.CHERRY_LEAVES)
                    && !state.is(Blocks.AZALEA_LEAVES)
                    && !state.is(Blocks.FLOWERING_AZALEA_LEAVES)) {
                out[5] = 0x489030;
                return TINT_FOLIAGE;
            }
            out[5] = mapCol != 0 ? mapCol : defaultRgbForType(type);
            return TINT_NONE;
        }

        if (isBiomeTintedBlock(state)) {
            int mapCol = state.getMapColor(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).col & 0x00FFFFFF;
            out[6] = mapCol;
            if (state.is(Blocks.VINE)) {
                out[5] = 0x489030;
                return TINT_FOLIAGE;
            }
            if (state.is(Blocks.LILY_PAD)) {
                out[5] = mapCol != 0 ? lerpRgb24(0x208030, mapCol, 0.25f) : 0x208030;
                return TINT_NONE;
            }
            out[5] = 0x7CBD6B;
            return state.is(Blocks.GRASS_BLOCK) ? TINT_GRASS_BLOCK : TINT_GRASS;
        }

        out[5] = lookupStaticMapColor(state, type);
        return TINT_NONE;
    }

    private static int lookupStaticMapColor(BlockState state, int type) {
        Integer cached = STATIC_COLOR_CACHE.get(state);
        if (cached != null) {
            return cached;
        }
        int col = state.getMapColor(EmptyBlockGetter.INSTANCE, BlockPos.ZERO).col & 0x00FFFFFF;
        if (col == 0) {
            col = defaultRgbForType(type);
        }
        STATIC_COLOR_CACHE.putIfAbsent(state, col);
        return col;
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

    private static int resolveTintedRgb24(byte tintKind, int mapCol, int staticRgb24, RenderRegion region, BlockPos pos) {
        switch (tintKind) {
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
                return mapCol != 0 ? lerpRgb24(tint, mapCol, 0.25f) : tint;
            }
            case TINT_GRASS -> {
                int tint;
                try {
                    tint = BiomeColors.getAverageGrassColor(region, pos) & 0x00FFFFFF;
                } catch (Exception ignored) {
                    tint = 0x7CBD6B;
                }
                return mapCol != 0 ? lerpRgb24(tint, mapCol, 0.25f) : tint;
            }
            case TINT_GRASS_BLOCK -> {
                int tint;
                try {
                    tint = BiomeColors.getAverageGrassColor(region, pos) & 0x00FFFFFF;
                } catch (Exception ignored) {
                    tint = 0x7CBD6B;
                }
                int rgb = mapCol != 0 ? lerpRgb24(tint, mapCol, 0.25f) : tint;
                return lerpRgb24(rgb, 0x79553A, 0.55f);
            }
            default -> {
                return staticRgb24;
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
        int[] scratch = SCRATCH_TL.get();
        int result = classifyVoxel(state, fluidState, region, pos, scratch);
        if (outExtra != null) {
            if (outExtra.length >= 1) {
                outExtra[0] = scratch[2];
            }
            if (outExtra.length >= 2) {
                outExtra[1] = scratch[3];
            }
            if (outExtra.length >= 3) {
                outExtra[2] = scratch[4];
            }
        }
        if (result == RESULT_SKIP) {
            return 0;
        }
        int type = scratch[0];
        int emission = scratch[1];
        byte tintKind = resolveStaticOrTintKind(state, fluidState, type, emission, scratch);
        int rgb24 = (tintKind == TINT_NONE)
                ? scratch[5]
                : resolveTintedRgb24(tintKind, scratch[6], scratch[5], region, pos);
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
