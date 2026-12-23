package net.vulkanmod.render.vertex;

import com.mojang.blaze3d.vertex.VertexFormat;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.block.AbstractCauldronBlock;
import net.minecraft.world.level.block.AbstractFurnaceBlock;
import net.minecraft.world.level.block.AnvilBlock;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.GlazedTerracottaBlock;
import net.minecraft.world.level.block.SculkCatalystBlock;
import net.minecraft.world.level.block.SculkSensorBlock;
import net.minecraft.world.level.block.SculkShriekerBlock;
import net.minecraft.world.level.block.StainedGlassBlock;
import net.minecraft.world.level.block.StainedGlassPaneBlock;
import net.minecraft.world.level.block.WeatheringCopper;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.Fluid;
import net.minecraft.world.level.material.FluidState;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.chunk.cull.QuadFacing;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import org.apache.logging.log4j.Logger;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.util.Arrays;

public class TerrainBuilder {
    private static final Logger LOGGER = Initializer.LOGGER;
    private static final MemoryUtil.MemoryAllocator ALLOCATOR = MemoryUtil.getAllocator(false);

    private static volatile int[] BLOCK_ATTR_CACHE;
    private static volatile int[] FLUID_ATTR_CACHE;
    private static volatile int attrCacheEpoch;

    protected long indexBufferPtr;

    private int indexBufferCapacity;

    private final VertexFormat format;

    private boolean building;

    private final QuadSorter quadSorter = new QuadSorter();

    private boolean needsSorting;
    private boolean indexOnly;

    protected VertexBuilder vertexBuilder;

    private final TerrainBufferBuilder[] bufferBuilders;

    public TerrainBuilder(int size, VertexBuilder vertexBuilder) {
        // FIXME: same size is used for both index and vertex buffers
        this.indexBufferCapacity = size;
        this.indexBufferPtr = ALLOCATOR.malloc(this.indexBufferCapacity);

        this.format = PipelineManager.terrainVertexFormat;
        this.vertexBuilder = vertexBuilder;

        var bufferBuilders = new TerrainBufferBuilder[QuadFacing.COUNT];
        for (int i = 0; i < QuadFacing.COUNT; i++) {
            bufferBuilders[i] = new TerrainBufferBuilder(size, this.format.getVertexSize(), this.vertexBuilder);
        }

        this.bufferBuilders = bufferBuilders;
    }

    public TerrainBufferBuilder getBufferBuilder(int i) {
        return this.bufferBuilders[i];
    }

    private void ensureIndexCapacity(int size) {
        if (size > this.indexBufferCapacity) {
            int capacity = this.indexBufferCapacity;
            int newSize = (capacity + size) * 2;
            this.resizeIndexBuffer(newSize);
        }
    }

    private void resizeIndexBuffer(int i) {
        this.indexBufferPtr = ALLOCATOR.realloc(this.indexBufferPtr, i);
        LOGGER.debug("Needed to grow index buffer: Old size {} bytes, new size {} bytes.", this.indexBufferCapacity, i);
        if (this.indexBufferPtr == 0L) {
            throw new OutOfMemoryError("Failed to resize buffer from " + this.indexBufferCapacity + " bytes to " + i + " bytes");
        } else {
            this.indexBufferCapacity = i;
        }
    }

    public void setupQuadSorting(float x, float y, float z) {
        this.quadSorter.setQuadSortOrigin(x, y, z);
        this.needsSorting = true;
    }

    public QuadSorter.SortState getSortState() {
        return this.quadSorter.getSortState();
    }

    public void restoreSortState(QuadSorter.SortState sortState) {
        this.quadSorter.restoreSortState(sortState);

        this.indexOnly = true;
    }

    public void setIndexOnly() {
        this.indexOnly = true;
    }

    public void begin() {
        if (this.building) {
            throw new IllegalStateException("Already building!");
        } else {
            this.building = true;
        }
    }

    public void setupQuadSortingPoints() {
        TerrainBufferBuilder bufferBuilder = bufferBuilders[QuadFacing.UNDEFINED.ordinal()];
        long bufferPtr = bufferBuilder.getPtr();
        int vertexCount = bufferBuilder.getVertices();

        this.quadSorter.setupQuadSortingPoints(bufferPtr, vertexCount, this.format);
    }

    public boolean isEmpty() {
        for (TerrainBufferBuilder bufferBuilder : this.bufferBuilders) {
            if (bufferBuilder.getVertices() > 0) {
                return false;
            }
        }
        return true;
    }

    public DrawState endDrawing() {
        for (TerrainBufferBuilder bufferBuilder : this.bufferBuilders) {
            bufferBuilder.end();
        }

        int vertexCount = this.quadSorter.getVertexCount();

        int indexCount = vertexCount / 4 * 6;

        VertexFormat.IndexType indexType = VertexFormat.IndexType.least(indexCount);
        boolean sequentialIndexing;

        // TODO sorting
        if (this.needsSorting) {
            int indexBufferSize = indexCount * indexType.bytes;
            this.ensureIndexCapacity(indexBufferSize);

            this.quadSorter.putSortedQuadIndices(this, indexType);

            sequentialIndexing = false;
        } else {
            sequentialIndexing = true;
        }

        return new DrawState(this.format.getVertexSize(), indexCount, indexType, this.indexOnly, sequentialIndexing);
    }

    // TODO hardcoded index type size
    public ByteBuffer getIndexBuffer() {
        int indexCount = this.quadSorter.getVertexCount() * 6 / 4;

        return MemoryUtil.memByteBuffer(this.indexBufferPtr, indexCount * 2);
    }

    private void ensureDrawing() {
        if (!this.building) {
            throw new IllegalStateException("Not building!");
        }
    }

    public void reset() {
        this.building = false;

        this.indexOnly = false;
        this.needsSorting = false;
    }

    public void clear() {
        this.reset();

        for (TerrainBufferBuilder bufferBuilder : this.bufferBuilders) {
            bufferBuilder.clear();
        }
    }

    public void free() {
        ALLOCATOR.free(this.indexBufferPtr);

        for (TerrainBufferBuilder bufferBuilder : this.bufferBuilders) {
            bufferBuilder.free();
        }
    }

    public void setBlockAttributes(BlockState blockState) {
        int attr = classifyBlockGeometryAttributes(blockState);
        for (TerrainBufferBuilder bufferBuilder : this.bufferBuilders) {
            bufferBuilder.setMaterialAttr(attr);
        }
    }

    public void setFluidAttributes(FluidState fluidState) {
        int attr = classifyFluidAttributes(fluidState);
        for (TerrainBufferBuilder bufferBuilder : this.bufferBuilders) {
            bufferBuilder.setMaterialAttr(attr);
        }
    }

    public static int classifyBlockAttributes(BlockState blockState) {
        return classifyBlockGeometryAttributes(blockState);
    }

    public static synchronized void clearAttributeCache() {
        attrCacheEpoch++;
        BLOCK_ATTR_CACHE = null;
        FLUID_ATTR_CACHE = null;
    }

    private static synchronized void storeBlockAttr(int epoch, int id, int attr) {
        if (epoch != attrCacheEpoch) {
            return;
        }
        int[] cache = BLOCK_ATTR_CACHE;
        if (cache == null || id >= cache.length) {
            int newSize = Math.max(Block.BLOCK_STATE_REGISTRY.size(), id + 1);
            int[] grown = cache == null ? new int[newSize] : Arrays.copyOf(cache, newSize);
            grown[id] = attr + 1;
            BLOCK_ATTR_CACHE = grown;
            return;
        }
        cache[id] = attr + 1;
    }

    private static synchronized void storeFluidAttr(int epoch, int id, int attr) {
        if (epoch != attrCacheEpoch) {
            return;
        }
        int[] cache = FLUID_ATTR_CACHE;
        if (cache == null || id >= cache.length) {
            int newSize = Math.max(Fluid.FLUID_STATE_REGISTRY.size(), id + 1);
            int[] grown = cache == null ? new int[newSize] : Arrays.copyOf(cache, newSize);
            grown[id] = attr + 1;
            FLUID_ATTR_CACHE = grown;
            return;
        }
        cache[id] = attr + 1;
    }

    public static int classifyBlockGeometryAttributes(BlockState blockState) {
        if (blockState == null) {
            return HybridConfig.MAT_SOLID;
        }

        int id = Block.BLOCK_STATE_REGISTRY.getId(blockState);
        if (id >= 0) {
            int[] cache = BLOCK_ATTR_CACHE;
            if (cache != null && id < cache.length) {
                int cached = cache[id];
                if (cached != 0) {
                    return cached - 1;
                }
            }
            int epoch = attrCacheEpoch;
            int attr = computeBlockGeometryAttributes(blockState);
            storeBlockAttr(epoch, id, attr);
            return attr;
        }

        return computeBlockGeometryAttributes(blockState);
    }

    private static int computeBlockGeometryAttributes(BlockState blockState) {
        Block block = blockState.getBlock();
        int lightEmission = Math.min(15, Math.max(0, blockState.getLightEmission()));

        int materialId;
        if (block instanceof AbstractFurnaceBlock) {
            // Non-front faces stay dark stone; BlockRenderer.endRenderQuad enables warm hearth emission on FACING only.
            materialId = HybridConfig.MAT_SOLID;
            lightEmission = 0;
        } else if (block instanceof SculkSensorBlock) {
            // Per-quad split (slab vs tendrils vs calibrated amethyst) happens in BlockRenderer.endRenderQuad.
            materialId = HybridConfig.MAT_SOLID;
            lightEmission = 0;
        } else if (block == Blocks.SCULK || block == Blocks.SCULK_VEIN) {
            materialId = HybridConfig.MAT_EMISSIVE_CYAN;
            lightEmission = 4;
        } else if (block == Blocks.SCULK_CATALYST) {
            materialId = HybridConfig.MAT_EMISSIVE_CYAN;
            lightEmission = blockState.getValue(SculkCatalystBlock.PULSE) ? 10 : 6;
        } else if (block == Blocks.SCULK_SHRIEKER) {
            materialId = HybridConfig.MAT_EMISSIVE_CYAN;
            boolean shrieking = blockState.getValue(SculkShriekerBlock.SHRIEKING);
            boolean canSummon = blockState.getValue(SculkShriekerBlock.CAN_SUMMON);
            lightEmission = shrieking ? 11 : (canSummon ? 6 : 2);
        } else if ((block == Blocks.CAVE_VINES || block == Blocks.CAVE_VINES_PLANT) && lightEmission > 0) {
            materialId = HybridConfig.MAT_EMISSIVE_WARM_FOLIAGE;
            lightEmission = 8;
        } else if (lightEmission > 0) {
            if (block == Blocks.SOUL_TORCH || block == Blocks.SOUL_WALL_TORCH
                    || block == Blocks.SOUL_LANTERN || block == Blocks.SOUL_CAMPFIRE) {
                materialId = HybridConfig.MAT_EMISSIVE_CYAN;
            } else if (block == Blocks.CRYING_OBSIDIAN || block == Blocks.RESPAWN_ANCHOR
                    || block == Blocks.AMETHYST_CLUSTER || block == Blocks.LARGE_AMETHYST_BUD
                    || block == Blocks.MEDIUM_AMETHYST_BUD || block == Blocks.SMALL_AMETHYST_BUD) {
                materialId = HybridConfig.MAT_EMISSIVE_PURPLE;
            } else if (block == Blocks.TORCH || block == Blocks.WALL_TORCH
                    || block == Blocks.LANTERN || block == Blocks.CAMPFIRE
                    || block == Blocks.MAGMA_BLOCK || block == Blocks.REDSTONE_ORE
                    || block == Blocks.DEEPSLATE_REDSTONE_ORE || block == Blocks.REDSTONE_TORCH
                    || block == Blocks.REDSTONE_WALL_TORCH || block == Blocks.JACK_O_LANTERN
                    || block == Blocks.COPPER_BULB || block == Blocks.EXPOSED_COPPER_BULB
                    || block == Blocks.WEATHERED_COPPER_BULB || block == Blocks.OXIDIZED_COPPER_BULB
                    || block == Blocks.WAXED_COPPER_BULB || block == Blocks.WAXED_EXPOSED_COPPER_BULB
                    || block == Blocks.WAXED_WEATHERED_COPPER_BULB || block == Blocks.WAXED_OXIDIZED_COPPER_BULB) {
                materialId = HybridConfig.MAT_EMISSIVE_WARM;
            } else {
                materialId = HybridConfig.MAT_EMISSIVE;
            }
        } else if (block instanceof StainedGlassBlock
                || block instanceof StainedGlassPaneBlock
                || blockState.is(Blocks.TINTED_GLASS)) {
            materialId = HybridConfig.MAT_STAINED_GLASS;
        } else if (blockState.is(Blocks.SLIME_BLOCK)) {
            materialId = HybridConfig.MAT_SLIME;
        } else if (blockState.is(Blocks.HONEY_BLOCK)) {
            materialId = HybridConfig.MAT_HONEY;
        } else if (blockState.is(Blocks.ICE)
                || blockState.is(Blocks.FROSTED_ICE)) {
            materialId = HybridConfig.MAT_TRANSLUCENT_GEL;
        } else if (blockState.is(BlockTags.LEAVES)) {
            materialId = HybridConfig.MAT_LEAVES;
        } else if (!blockState.canOcclude() && (blockState.is(BlockTags.FLOWERS)
                || blockState.is(BlockTags.SAPLINGS)
                || blockState.is(BlockTags.CROPS)
                || blockState.is(BlockTags.REPLACEABLE_BY_TREES)
                || blockState.is(BlockTags.CLIMBABLE))) {
            materialId = HybridConfig.MAT_FOLIAGE;
        } else {
            String descId = block.getDescriptionId();
            if (isMetalBlock(block, descId)) {
                materialId = HybridConfig.MAT_SPECULAR;
                lightEmission = HybridConfig.SPEC_SUBTYPE_METAL;
            } else if (isPolishedBlock(block, descId)) {
                materialId = HybridConfig.MAT_SPECULAR;
                lightEmission = HybridConfig.SPEC_SUBTYPE_POLISHED;
            } else {
                materialId = HybridConfig.MAT_SOLID;
            }
        }

        return ((lightEmission & 0xF) << 4) | (materialId & 0xF);
    }

    private static boolean isMetalBlock(Block block, String descId) {
        if (descId.contains("oxidized_") || descId.contains("weathered_")) {
            return false;
        }
        return block instanceof WeatheringCopper
                || block instanceof AnvilBlock
                || block instanceof AbstractCauldronBlock
                || block == Blocks.IRON_BLOCK
                || block == Blocks.GOLD_BLOCK
                || block == Blocks.DIAMOND_BLOCK
                || block == Blocks.EMERALD_BLOCK
                || block == Blocks.NETHERITE_BLOCK
                || block == Blocks.LAPIS_BLOCK
                || block == Blocks.REDSTONE_BLOCK
                || block == Blocks.AMETHYST_BLOCK
                || block == Blocks.BUDDING_AMETHYST
                || block == Blocks.RAW_IRON_BLOCK
                || block == Blocks.RAW_GOLD_BLOCK
                || block == Blocks.RAW_COPPER_BLOCK
                || block == Blocks.IRON_BARS
                || block == Blocks.IRON_CHAIN
                || block == Blocks.IRON_DOOR
                || block == Blocks.IRON_TRAPDOOR
                || block == Blocks.HEAVY_WEIGHTED_PRESSURE_PLATE
                || block == Blocks.LIGHT_WEIGHTED_PRESSURE_PLATE
                || block == Blocks.HOPPER
                || block == Blocks.BELL
                || block == Blocks.LIGHTNING_ROD
                || block == Blocks.ANCIENT_DEBRIS
                || block == Blocks.GILDED_BLACKSTONE
                || descId.contains("iron_ore")
                || descId.contains("gold_ore")
                || descId.contains("copper_ore")
                || descId.contains("diamond_ore")
                || descId.contains("emerald_ore")
                || descId.contains("lapis_ore")
                || descId.contains("copper");
    }

    private static boolean isPolishedBlock(Block block, String descId) {
        return block instanceof GlazedTerracottaBlock
                || block == Blocks.PACKED_ICE
                || block == Blocks.BLUE_ICE
                || block == Blocks.OBSIDIAN
                || block == Blocks.QUARTZ_BLOCK
                || block == Blocks.SMOOTH_QUARTZ
                || block == Blocks.QUARTZ_PILLAR
                || block == Blocks.QUARTZ_BRICKS
                || block == Blocks.CHISELED_QUARTZ_BLOCK
                || block == Blocks.PRISMARINE_BRICKS
                || block == Blocks.DARK_PRISMARINE
                || block == Blocks.SMOOTH_STONE
                || block == Blocks.SMOOTH_BASALT
                || block == Blocks.CALCITE
                || descId.contains("polished_")
                || descId.contains("purpur_")
                || descId.contains("end_stone_bricks");
    }

    public static int classifyFluidAttributes(FluidState fluidState) {
        if (fluidState == null || fluidState.isEmpty()) {
            return HybridConfig.MAT_SOLID;
        }

        int id = Fluid.FLUID_STATE_REGISTRY.getId(fluidState);
        if (id >= 0) {
            int[] cache = FLUID_ATTR_CACHE;
            if (cache != null && id < cache.length) {
                int cached = cache[id];
                if (cached != 0) {
                    return cached - 1;
                }
            }
            int epoch = attrCacheEpoch;
            int attr = computeFluidAttributes(fluidState);
            storeFluidAttr(epoch, id, attr);
            return attr;
        }

        return computeFluidAttributes(fluidState);
    }

    private static int computeFluidAttributes(FluidState fluidState) {
        if (fluidState.is(FluidTags.LAVA)) {
            int lightEmission = Math.min(15, Math.max(0, fluidState.createLegacyBlock().getLightEmission()));
            if (lightEmission == 0) {
                lightEmission = 15;
            }
            return ((lightEmission & 0xF) << 4) | (HybridConfig.MAT_EMISSIVE & 0xF);
        }

        if (fluidState.is(FluidTags.WATER)) {
            return HybridConfig.MAT_WATER;
        }

        return HybridConfig.MAT_SOLID;
    }

    public record DrawState(int vertexSize, int indexCount, VertexFormat.IndexType indexType,
                            boolean indexOnly, boolean sequentialIndex) {

        private int indexBufferSize() {
            return this.sequentialIndex ? 0 : this.indexCount * this.indexType.bytes;
        }

        public int indexCount() {
            return this.indexCount;
        }

        public VertexFormat.IndexType indexType() {
            return this.indexType;
        }

        public boolean indexOnly() {
            return this.indexOnly;
        }

        public boolean sequentialIndex() {
            return this.sequentialIndex;
        }
    }
}
