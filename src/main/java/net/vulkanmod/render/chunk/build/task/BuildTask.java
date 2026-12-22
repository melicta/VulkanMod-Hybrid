package net.vulkanmod.render.chunk.build.task;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderer;
import net.minecraft.client.renderer.blockentity.state.BlockEntityRenderState;
import net.minecraft.client.renderer.chunk.VisGraph;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.Vec3;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.build.renderer.BlockRenderer;
import net.vulkanmod.render.chunk.build.renderer.FluidRenderer;
import net.vulkanmod.render.chunk.build.RenderRegion;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.chunk.build.thread.BuilderResources;
import net.vulkanmod.render.chunk.build.thread.ThreadBuilderPack;
import net.vulkanmod.render.chunk.cull.QuadFacing;
import net.vulkanmod.render.vertex.TerrainBuilder;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.VoxelBlockClassifier;
import net.vulkanmod.vulkan.hybrid.VoxelSectionData;
import org.jetbrains.annotations.Nullable;
import org.joml.Vector3d;
import org.joml.Vector3f;

public class BuildTask extends ChunkTask {
    @Nullable
    protected RenderRegion region;
    private final int originX;
    private final int originY;
    private final int originZ;
    private final int originGeneration;

    public BuildTask(RenderSection renderSection, RenderRegion renderRegion, Vector3d cameraPos, boolean highPriority) {
        super(renderSection, cameraPos);
        this.region = renderRegion;
        this.highPriority = highPriority;
        this.originX = renderSection.xOffset();
        this.originY = renderSection.yOffset();
        this.originZ = renderSection.zOffset();
        this.originGeneration = renderSection.getOriginGeneration();
    }

    public String name() {
        return "rend_chk_rebuild";
    }

    public Result runTask(BuilderResources builderResources) {
        long startTime = System.nanoTime();

        if (this.cancelled.get() || this.section.getOriginGeneration() != this.originGeneration) {
            return Result.CANCELLED;
        }

        float x = (float) this.cameraPos.x;
        float y = (float) this.cameraPos.y;
        float z = (float) this.cameraPos.z;
        CompileResult compileResult = this.compile(x, y, z, builderResources);

        CompiledSection compiledSection = new CompiledSection();
        compiledSection.blockEntities.addAll(compileResult.blockEntities);
        compiledSection.transparencyState = compileResult.transparencyState;
        compiledSection.isCompletelyEmpty = compileResult.renderedLayers.isEmpty();
        compileResult.compiledSection = compiledSection;

        if (this.cancelled.get() || this.section.getOriginGeneration() != this.originGeneration) {
            compileResult.free();
            return Result.CANCELLED;
        }

        taskDispatcher.scheduleSectionUpdate(compileResult);

        float buildTime = (System.nanoTime() - startTime) * 0.000001f;
        if (BENCH) {
            builderResources.updateBuildStats((int) buildTime);
        }

        return Result.SUCCESSFUL;
    }

    private CompileResult compile(float camX, float camY, float camZ, BuilderResources builderResources) {
        CompileResult compileResult = new CompileResult(this.section, true, this.originX, this.originY, this.originZ, this.originGeneration);

        BlockPos startBlockPos = new BlockPos(this.originX, this.originY, this.originZ).immutable();
        VisGraph visGraph = new VisGraph();

        if (this.region == null) {
            compileResult.visibilitySet = visGraph.resolve();
            return compileResult;
        }

        Vector3f pos = new Vector3f();
        ThreadBuilderPack bufferBuilders = builderResources.builderPack;
        setupBufferBuilders(bufferBuilders);

        this.region.loadBlockStates();
        this.region.initTintCache(builderResources.tintCache);

        builderResources.update(this.region, this.originX, this.originY, this.originZ);

        BlockRenderer blockRenderer = builderResources.blockRenderer;

        FluidRenderer fluidRenderer = builderResources.fluidRenderer;

        BlockPos.MutableBlockPos blockPos = new BlockPos.MutableBlockPos();
        BlockPos.MutableBlockPos neighborPos = new BlockPos.MutableBlockPos();

        final boolean collectVoxels = HybridConfig.ENABLED;
        int[] voxelData = null;
        int[] aabbData = null;
        final int[] voxelExtra = collectVoxels ? new int[3] : null;
        int[] emissiveBuf = null;
        int emissiveIntCount = 0;
        boolean voxelNonEmpty = false;
        boolean voxelHasColoredGlass = false;

        for (int y = 0; y < 16; ++y) {
            for (int z = 0; z < 16; ++z) {
                for (int x = 0; x < 16; ++x) {
                    blockPos.set(this.originX + x, this.originY + y, this.originZ + z);

                    BlockState blockState = this.region.getBlockState(blockPos);
                    if (blockState.isSolidRender()) {
                        visGraph.setOpaque(blockPos);
                    }

                    if (blockState.hasBlockEntity()) {
                        BlockEntity blockEntity = this.region.getBlockEntity(blockPos);
                        if (blockEntity != null) {
                            this.handleBlockEntity(compileResult, blockEntity);
                        }
                    }

                    FluidState fluidState = blockState.getFluidState();
                    if (!fluidState.isEmpty()) {
                        fluidRenderer.renderLiquid(blockState, fluidState, blockPos);
                    }

                    if (collectVoxels) {
                        int packedVoxel = VoxelBlockClassifier.classifyAndPack(blockState, fluidState, this.region, blockPos, voxelExtra);
                        if (packedVoxel != 0) {
                            int vIdx = (y << 8) | (z << 4) | x;
                            if (voxelData == null) {
                                voxelData = new int[VoxelSectionData.VOXELS_PER_SECTION];
                            }
                            voxelData[vIdx] = packedVoxel;
                            if (voxelExtra[0] != VoxelSectionData.FULL_AABB) {
                                if (aabbData == null) {
                                    aabbData = new int[VoxelSectionData.VOXELS_PER_SECTION];
                                    java.util.Arrays.fill(aabbData, VoxelSectionData.FULL_AABB);
                                }
                                aabbData[vIdx] = voxelExtra[0];
                            }
                            voxelNonEmpty = true;
                            int vtype = packedVoxel >>> 28;
                            if (vtype == HybridConfig.VOXEL_TYPE_COLORED_GLASS
                                    || blockState.is(Blocks.SLIME_BLOCK)
                                    || blockState.is(Blocks.HONEY_BLOCK)) {
                                voxelHasColoredGlass = true;
                            } else if ((vtype == HybridConfig.VOXEL_TYPE_EMISSIVE
                                    || vtype == HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE
                                    || ((packedVoxel >>> 24) & 0xF) > 0)
                                    && !blockState.is(Blocks.SCULK)
                                    && !blockState.is(Blocks.SCULK_VEIN)) {
                                boolean occludedEmitter = false;
                                if (blockState.getBlock() instanceof net.minecraft.world.level.block.AbstractFurnaceBlock) {
                                    var facing = blockState.getValue(net.minecraft.world.level.block.AbstractFurnaceBlock.FACING);
                                    occludedEmitter = this.region.getBlockState(neighborPos.setWithOffset(blockPos, facing)).isSolidRender();
                                } else if (blockState.is(Blocks.LAVA) || blockState.isSolidRender()) {
                                    int bx = blockPos.getX();
                                    int by = blockPos.getY();
                                    int bz = blockPos.getZ();
                                    occludedEmitter = isEmitterOccludingNeighbor(blockState, neighborPos.set(bx + 1, by, bz))
                                            && isEmitterOccludingNeighbor(blockState, neighborPos.set(bx - 1, by, bz))
                                            && isEmitterOccludingNeighbor(blockState, neighborPos.set(bx, by + 1, bz))
                                            && isEmitterOccludingNeighbor(blockState, neighborPos.set(bx, by - 1, bz))
                                            && isEmitterOccludingNeighbor(blockState, neighborPos.set(bx, by, bz + 1))
                                            && isEmitterOccludingNeighbor(blockState, neighborPos.set(bx, by, bz - 1));
                                }
                                if (!occludedEmitter) {
                                    if (emissiveBuf == null) {
                                        emissiveBuf = new int[48];
                                    } else if (emissiveIntCount + 3 > emissiveBuf.length) {
                                        emissiveBuf = java.util.Arrays.copyOf(emissiveBuf, emissiveBuf.length * 2);
                                    }
                                    int emission = (packedVoxel >>> 24) & 0xF;
                                    emissiveBuf[emissiveIntCount++] = VoxelSectionData.packEmissiveMeta(x, y, z, emission, voxelExtra[1]);
                                    emissiveBuf[emissiveIntCount++] = packedVoxel & 0x00FFFFFF;
                                    emissiveBuf[emissiveIntCount++] = voxelExtra[2];
                                }
                            }
                        }
                    }

                    if (blockState.getRenderShape() == RenderShape.MODEL) {
                        pos.set(blockPos.getX() & 15, blockPos.getY() & 15, blockPos.getZ() & 15);
                        blockRenderer.renderBlock(blockState, blockPos, pos);
                    }
                }
            }
        }

        if (collectVoxels) {
            compileResult.voxelSectionData = voxelNonEmpty
                    ? new VoxelSectionData(voxelData, aabbData, emissiveBuf, emissiveIntCount, true, voxelHasColoredGlass)
                    : VoxelSectionData.EMPTY;
        }

        TerrainBuilder trasnlucentTerrainBuilder = bufferBuilders.builder(TerrainRenderType.TRANSLUCENT);
        if (trasnlucentTerrainBuilder.getBufferBuilder(QuadFacing.UNDEFINED.ordinal()).getVertices() > 0) {
            trasnlucentTerrainBuilder.setupQuadSortingPoints();
            trasnlucentTerrainBuilder.setupQuadSorting(camX - (float) startBlockPos.getX(), camY - (float) startBlockPos.getY(), camZ - (float) startBlockPos.getZ());
            compileResult.transparencyState = trasnlucentTerrainBuilder.getSortState();
        }

        for (TerrainRenderType renderType : TerrainRenderType.VALUES) {
            TerrainBuilder builder = bufferBuilders.builder(renderType);

            if (!builder.isEmpty()) {
                TerrainBuilder.DrawState drawState = builder.endDrawing();
                UploadBuffer uploadBuffer = new UploadBuffer(builder, drawState);
                compileResult.renderedLayers.put(renderType, uploadBuffer);
            }

            builder.clear();
        }

        compileResult.visibilitySet = visGraph.resolve();
        this.region = null;
        return compileResult;
    }

    private boolean isEmitterOccludingNeighbor(BlockState emitterState, BlockPos neighborPos) {
        BlockState nState = this.region.getBlockState(neighborPos);
        return nState.isSolidRender() || nState.getBlock() == emitterState.getBlock();
    }

    private void setupBufferBuilders(ThreadBuilderPack builderPack) {
        for (TerrainRenderType renderType : TerrainRenderType.VALUES) {
            TerrainBuilder bufferBuilder = builderPack.builder(renderType);
            bufferBuilder.begin();
        }
    }

    private TerrainBuilder getTerrainBuilder(ThreadBuilderPack bufferBuilders, TerrainRenderType renderType) {
        renderType = compactRenderTypes(renderType);
        return bufferBuilders.builder(renderType);
    }

    private TerrainRenderType compactRenderTypes(TerrainRenderType renderType) {
        if (TerrainRenderType.useCompactOpaqueLayer()) {
            renderType = switch (renderType) {
                case SOLID, CUTOUT -> TerrainRenderType.CUTOUT;
                case TRANSLUCENT, TRIPWIRE -> TerrainRenderType.TRANSLUCENT;
            };
        } else {
            renderType = switch (renderType) {
                case SOLID -> TerrainRenderType.SOLID;
                case CUTOUT -> TerrainRenderType.CUTOUT;
                case TRANSLUCENT, TRIPWIRE -> TerrainRenderType.TRANSLUCENT;
            };
        }

        return renderType;
    }

    private <E extends BlockEntity> void handleBlockEntity(CompileResult compileResult, E blockEntity) {
        BlockEntityRenderer<E, BlockEntityRenderState> blockEntityRenderer = Minecraft.getInstance().getBlockEntityRenderDispatcher().getRenderer(blockEntity);
        if (blockEntityRenderer != null) {
            compileResult.blockEntities.add(blockEntity);
            if (blockEntityRenderer.shouldRenderOffScreen()) {
                compileResult.globalBlockEntities.add(blockEntity);
            }
        }

    }
}
