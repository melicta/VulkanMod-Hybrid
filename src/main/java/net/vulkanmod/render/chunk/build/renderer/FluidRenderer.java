package net.vulkanmod.render.chunk.build.renderer;

import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.render.fluid.v1.FluidRenderHandler;
import net.fabricmc.fabric.api.client.render.fluid.v1.FluidRenderHandlerRegistry;
import net.fabricmc.fabric.api.client.render.fluid.v1.FluidRendering;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.ItemBlockRenderTypes;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.level.BlockAndTintGetter;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.Fluid;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.level.material.Fluids;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.phys.shapes.Shapes;
import net.minecraft.world.phys.shapes.VoxelShape;
import net.vulkanmod.render.chunk.build.light.LightPipeline;
import net.vulkanmod.render.chunk.build.light.data.QuadLightData;
import net.vulkanmod.render.chunk.build.thread.BuilderResources;
import net.vulkanmod.render.chunk.cull.QuadFacing;
import net.vulkanmod.render.chunk.util.Util;
import net.vulkanmod.render.model.quad.ModelQuad;
import net.vulkanmod.render.model.quad.ModelQuadFlags;
import net.vulkanmod.render.model.quad.QuadUtils;
import net.vulkanmod.render.vertex.TerrainBufferBuilder;
import net.vulkanmod.render.vertex.TerrainBuilder;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.render.vertex.format.I32_SNorm;
import net.vulkanmod.vulkan.util.ColorUtil;
import org.joml.Vector3f;

public class FluidRenderer implements FluidRendering.DefaultRenderer {
    private static final float MAX_FLUID_HEIGHT = 0.8888889F;

    private final BlockPos.MutableBlockPos mBlockPos = new BlockPos.MutableBlockPos();
    private final BlockPos.MutableBlockPos mBlockPosUp = new BlockPos.MutableBlockPos();
    private final float[] weightedHeight = new float[2];

    private final ModelQuad modelQuad = new ModelQuad();

    BuilderResources resources;

    private final LightPipeline smoothLightPipeline;
    private final LightPipeline flatLightPipeline;

    private final int[] quadColors = new int[4];

    public FluidRenderer(LightPipeline flatLightPipeline, LightPipeline smoothLightPipeline) {
        this.smoothLightPipeline = smoothLightPipeline;
        this.flatLightPipeline = flatLightPipeline;
    }

    public void setResources(BuilderResources resources) {
        this.resources = resources;
    }

    public void renderLiquid(BlockState blockState, FluidState fluidState, BlockPos blockPos) {
        FluidRenderHandler handler = FluidRenderHandlerRegistry.INSTANCE.get(fluidState.getType());

        TerrainRenderType renderType = TerrainRenderType.get(ItemBlockRenderTypes.getRenderLayer(fluidState));
        renderType = TerrainRenderType.getRemapped(renderType);
        TerrainBuilder terrainBuilder = this.resources.builderPack.builder(renderType);
        terrainBuilder.setFluidAttributes(fluidState);
        TerrainBufferBuilder bufferBuilder = terrainBuilder.getBufferBuilder(QuadFacing.UNDEFINED.ordinal());

        // Fallback to water/lava in case there's no handler
        if (handler == null) {
            boolean isLava = fluidState.is(FluidTags.LAVA);
            handler = FluidRenderHandlerRegistry.INSTANCE.get(isLava ? Fluids.LAVA : Fluids.WATER);
        }

        FluidRendering.render(handler, this.resources.getRegion(),blockPos, bufferBuilder, blockState, fluidState, this);
    }

    private boolean isFaceOccludedByState(BlockGetter blockGetter, float h, Direction direction, BlockPos blockPos, BlockState blockState) {
        if (blockState.canOcclude()) {
            VoxelShape occlusionShape = blockState.getOcclusionShape();

            if (occlusionShape == Shapes.block()) {
                return direction != Direction.UP;
            } else if (occlusionShape.isEmpty()) {
                return false;
            }

            VoxelShape voxelShape = Shapes.box(0.0, 0.0, 0.0, 1.0, h, 1.0);
            return Shapes.blockOccludes(voxelShape, occlusionShape, direction);
        } else {
            return false;
        }
    }

    public static boolean shouldRenderFace(BlockAndTintGetter blockAndTintGetter, BlockPos blockPos, FluidState fluidState, BlockState blockState, Direction direction, BlockState adjBlockState) {

        if (adjBlockState.getFluidState().getType().isSame(fluidState.getType()))
            return false;

        // self-occlusion by waterlogging
        if (blockState.canOcclude()) {
            return !blockState.isFaceSturdy(blockAndTintGetter, blockPos, direction);
        }

        return true;
    }

    public BlockState getAdjBlockState(BlockAndTintGetter blockAndTintGetter, int x, int y, int z, Direction dir) {
        mBlockPos.set(x + dir.getStepX(), y + dir.getStepY(), z + dir.getStepZ());
        return blockAndTintGetter.getBlockState(mBlockPos);
    }

    public void render(FluidRenderHandler handler, BlockAndTintGetter world, BlockPos pos, VertexConsumer vertexConsumer, BlockState blockState, FluidState fluidState) {
        render(handler, blockState, fluidState, pos, (TerrainBufferBuilder) vertexConsumer);
    }

    public void render(FluidRenderHandler handler, BlockState blockState, FluidState fluidState, BlockPos blockPos, TerrainBufferBuilder bufferBuilder) {
        BlockAndTintGetter region = this.resources.getRegion();

        int color = handler.getFluidColor(region, blockPos, fluidState);
        TextureAtlasSprite[] sprites = handler.getFluidSprites(region, blockPos, fluidState);

        float r = ColorUtil.ARGB.unpackR(color);
        float g = ColorUtil.ARGB.unpackG(color);
        float b = ColorUtil.ARGB.unpackB(color);

        final int posX = blockPos.getX();
        final int posY = blockPos.getY();
        final int posZ = blockPos.getZ();

        boolean useAO = blockState.getLightEmission() == 0 && Minecraft.useAmbientOcclusion();
        LightPipeline lightPipeline = useAO ? this.smoothLightPipeline : this.flatLightPipeline;

        BlockState downState = getAdjBlockState(region, posX, posY, posZ, Direction.DOWN);
        BlockState upState = getAdjBlockState(region, posX, posY, posZ, Direction.UP);
        BlockState northState = getAdjBlockState(region, posX, posY, posZ, Direction.NORTH);
        BlockState southState = getAdjBlockState(region, posX, posY, posZ, Direction.SOUTH);
        BlockState westState = getAdjBlockState(region, posX, posY, posZ, Direction.WEST);
        BlockState eastState = getAdjBlockState(region, posX, posY, posZ, Direction.EAST);

//        boolean rUf = !isNeighborSameFluid(fluidState, upFluid);
        boolean rUf = shouldRenderFace(region, blockPos, fluidState, blockState, Direction.UP, upState);
        boolean rDf = shouldRenderFace(region, blockPos, fluidState, blockState, Direction.DOWN, downState)
                && !isFaceOccludedByState(region, MAX_FLUID_HEIGHT, Direction.DOWN, blockPos, downState);
        boolean rNf = shouldRenderFace(region, blockPos, fluidState, blockState, Direction.NORTH, northState);
        boolean rSf = shouldRenderFace(region, blockPos, fluidState, blockState, Direction.SOUTH, southState);
        boolean rWf = shouldRenderFace(region, blockPos, fluidState, blockState, Direction.WEST, westState);
        boolean rEf = shouldRenderFace(region, blockPos, fluidState, blockState, Direction.EAST, eastState);

        if (!(rUf || rDf || rEf || rWf || rNf || rSf))
            return;

        float brightnessUp = region.getShade(Direction.UP, true);

        Fluid fluid = fluidState.getType();
        float height = this.getHeight(region, fluid, blockPos, blockState);
        float neHeight;
        float nwHeight;
        float seHeight;
        float swHeight;
        if (height >= 1.0F) {
            neHeight = 1.0F;
            nwHeight = 1.0F;
            seHeight = 1.0F;
            swHeight = 1.0F;
        } else {
            float s = this.getHeight(region, fluid, mBlockPos.set(posX, posY, posZ - 1), northState);
            float t = this.getHeight(region, fluid, mBlockPos.set(posX, posY, posZ + 1), southState);
            float u = this.getHeight(region, fluid, mBlockPos.set(posX + 1, posY, posZ), eastState);
            float v = this.getHeight(region, fluid, mBlockPos.set(posX - 1, posY, posZ), westState);
            neHeight = this.calculateAverageHeight(region, fluid, height, s, u, mBlockPos.set(posX + 1, posY, posZ - 1));
            nwHeight = this.calculateAverageHeight(region, fluid, height, s, v, mBlockPos.set(posX - 1, posY, posZ - 1));
            seHeight = this.calculateAverageHeight(region, fluid, height, t, u, mBlockPos.set(posX + 1, posY, posZ + 1));
            swHeight = this.calculateAverageHeight(region, fluid, height, t, v, mBlockPos.set(posX - 1, posY, posZ + 1));
        }

        float x0 = (posX & 15);
        float y0 = (posY & 15);
        float z0 = (posZ & 15);
//            float x = 0.001F;
        float y = rDf ? 0.001F : 0.0F;

        modelQuad.setFlags(0);

        if (rUf && !isFaceOccludedByState(region, Math.min(Math.min(nwHeight, swHeight), Math.min(seHeight, neHeight)), Direction.UP, blockPos, upState)) {
            float u0, u1, u2, u3;
            float v0, v1, v2, v3;

            nwHeight -= 0.001F;
            swHeight -= 0.001F;
            seHeight -= 0.001F;
            neHeight -= 0.001F;
            Vec3 vec3 = fluidState.getFlow(region, blockPos);
            TextureAtlasSprite sprite;

            if (vec3.x == 0.0 && vec3.z == 0.0) {
                sprite = sprites[0];
                u0 = sprite.getU(0.0F);
                v0 = sprite.getV(0.0F);
                u1 = u0;
                v1 = sprite.getV(1.0F);
                u2 = sprite.getU(1.0F);
                v2 = v1;
                u3 = u2;
                v3 = v0;
            } else {
                sprite = sprites[1];
                float ah = (float) Mth.atan2(vec3.z, vec3.x) - 1.5707964F;
                float ai = Mth.sin(ah) * 0.25F;
                float aj = Mth.cos(ah) * 0.25F;

                u0 = sprite.getU(0.5F + (-aj - ai));
                v0 = sprite.getV(0.5F - aj + ai);
                u1 = sprite.getU(0.5F - aj + ai);
                v1 = sprite.getV(0.5F + aj + ai);
                u2 = sprite.getU(0.5F + aj + ai);
                v2 = sprite.getV(0.5F + (aj - ai));
                u3 = sprite.getU(0.5F + (aj - ai));
                v3 = sprite.getV(0.5F + (-aj - ai));
            }

            float brightness = brightnessUp;

            setVertex(modelQuad, 0, 0.0f, nwHeight, 0.0f, u0, v0);
            setVertex(modelQuad, 1, 0.0f, swHeight, 1.0f, u1, v1);
            setVertex(modelQuad, 2, 1.0f, seHeight, 1.0f, u2, v2);
            setVertex(modelQuad, 3, 1.0f, neHeight, 0.0f, u3, v3);

            updateQuad(this.modelQuad, blockPos, lightPipeline, Direction.UP);
            updateColor(r, g, b, brightness);

            putQuad(modelQuad, bufferBuilder, x0, y0, z0, false);

            mBlockPosUp.set(posX, posY + 1, posZ);
            if (fluidState.shouldRenderBackwardUpFace(region, mBlockPosUp)) {
                putQuad(modelQuad, bufferBuilder, x0, y0, z0, true);
            }

        }

        if (rDf) {
            float u0, u1, v0, v1;

            u0 = sprites[0].getU0();
            u1 = sprites[0].getU1();
            v0 = sprites[0].getV0();
            v1 = sprites[0].getV1();

            float brightness = region.getShade(Direction.DOWN, true);

            setVertex(modelQuad, 0, 0.0f, y, 1.0f, u0, v1);
            setVertex(modelQuad, 1, 0.0f, y, 0.0f, u0, v0);
            setVertex(modelQuad, 2, 1.0f, y, 0.0f, u1, v0);
            setVertex(modelQuad, 3, 1.0f, y, 1.0f, u1, v1);

            updateQuad(this.modelQuad, blockPos, lightPipeline, Direction.DOWN);
            updateColor(r, g, b, brightness);

            putQuad(modelQuad, bufferBuilder, x0, y0, z0, false);
        }

        modelQuad.setFlags(ModelQuadFlags.IS_PARALLEL | ModelQuadFlags.IS_ALIGNED);

        for (Direction direction : Util.XZ_DIRECTIONS) {
            float h1;
            float h2;

            float x1;
            float z1;
            float x2;
            float z2;

            final float E = 0.001f;
            final float E2 = 0.999f;

            BlockState adjState;
            switch (direction) {
                case NORTH -> {
                    if (!rNf)
                        continue;

                    h1 = nwHeight;
                    h2 = neHeight;
                    x1 = 0.0f;
                    x2 = 1.0f;
                    z1 = E;
                    z2 = E;

                    adjState = northState;
                }
                case SOUTH -> {
                    if (!rSf)
                        continue;

                    h1 = seHeight;
                    h2 = swHeight;
                    x1 = 1.0f;
                    x2 = 0.0f;
                    z1 = E2;
                    z2 = E2;

                    adjState = southState;
                }
                case WEST -> {
                    if (!rWf)
                        continue;

                    h1 = swHeight;
                    h2 = nwHeight;
                    x1 = E;
                    x2 = E;
                    z1 = 1.0f;
                    z2 = 0.0f;

                    adjState = westState;
                }
                case EAST -> {
                    if (!rEf)
                        continue;

                    h1 = neHeight;
                    h2 = seHeight;
                    x1 = E2;
                    x2 = E2;
                    z1 = 0.0f;
                    z2 = 1.0f;

                    adjState = eastState;
                }

                default -> {
                    continue;
                }
            }

            if (isFaceOccludedByState(region, Math.max(h1, h2), direction, blockPos, adjState))
                continue;

            TextureAtlasSprite sprite = sprites[1];
            boolean isOverlay = false;

            if (sprites.length > 2) {
                if (FluidRenderHandlerRegistry.INSTANCE.isBlockTransparent(adjState.getBlock())) {
                    sprite = sprites[2];
                    isOverlay = true;
                }
            }

            float u0 = sprite.getU(0.0F);
            float u1 = sprite.getU(0.5F);
            float v0 = sprite.getV((1.0F - h1) * 0.5F);
            float v1 = sprite.getV((1.0F - h2) * 0.5F);
            float v2 = sprite.getV(0.5F);

            float brightness = region.getShade(direction, true);

            setVertex(modelQuad, 0, x2, h2, z2, u1, v1);
            setVertex(modelQuad, 1, x2, y, z2, u1, v2);
            setVertex(modelQuad, 2, x1, y, z1, u0, v2);
            setVertex(modelQuad, 3, x1, h1, z1, u0, v0);

            updateQuad(this.modelQuad, blockPos, lightPipeline, direction);
            updateColor(r, g, b, brightness);

            putQuad(modelQuad, bufferBuilder, x0, y0, z0, false);

            if (!isOverlay) {
                putQuad(modelQuad, bufferBuilder, x0, y0, z0, true);
            }

        }
    }

    private float calculateAverageHeight(BlockAndTintGetter blockAndTintGetter, Fluid fluid, float f, float g, float h, BlockPos blockPos) {
        if (!(h >= 1.0F) && !(g >= 1.0F)) {
            float[] fs = this.weightedHeight;
            fs[0] = 0.0F;
            fs[1] = 0.0F;
            if (h > 0.0F || g > 0.0F) {
                float i = this.getHeight(blockAndTintGetter, fluid, blockPos);
                if (i >= 1.0F) {
                    return 1.0F;
                }

                this.addWeightedHeight(fs, i);
            }

            this.addWeightedHeight(fs, f);
            this.addWeightedHeight(fs, h);
            this.addWeightedHeight(fs, g);
            return fs[0] / fs[1];
        } else {
            return 1.0F;
        }
    }

    private void addWeightedHeight(float[] fs, float f) {
        if (f >= 0.8F) {
            fs[0] += f * 10.0F;
            fs[1] += 10.0F;
        } else if (f >= 0.0F) {
            fs[0] += f;
            fs[1]++;
        }

    }

    private float getHeight(BlockAndTintGetter blockAndTintGetter, Fluid fluid, BlockPos blockPos) {
        BlockState blockState = blockAndTintGetter.getBlockState(blockPos);
        return this.getHeight(blockAndTintGetter, fluid, blockPos, blockState);
    }

    private float getHeight(BlockAndTintGetter blockAndTintGetter, Fluid fluid, BlockPos blockPos, BlockState adjBlockState) {
        FluidState adjFluidState = adjBlockState.getFluidState();
        if (fluid.isSame(adjFluidState.getType())) {
            mBlockPosUp.set(blockPos.getX(), blockPos.getY() + 1, blockPos.getZ());
            BlockState blockState2 = blockAndTintGetter.getBlockState(mBlockPosUp);
            return fluid.isSame(blockState2.getFluidState().getType()) ? 1.0F : adjFluidState.getOwnHeight();
        } else {
            return !adjBlockState.isSolid() ? 0.0F : -1.0f;
        }
    }

    private int calculateNormal(ModelQuad quad, boolean flip) {
        float ax = quad.getX(2) - quad.getX(0);
        float ay = quad.getY(2) - quad.getY(0);
        float az = quad.getZ(2) - quad.getZ(0);

        float bx = quad.getX(3) - quad.getX(1);
        float by = quad.getY(3) - quad.getY(1);
        float bz = quad.getZ(3) - quad.getZ(1);

        float nx = ay * bz - az * by;
        float ny = az * bx - ax * bz;
        float nz = ax * by - ay * bx;

        float lenSq = nx * nx + ny * ny + nz * nz;
        if (lenSq > 1e-8f) {
            float invLen = (flip ? -1.0f : 1.0f) / (float) Math.sqrt(lenSq);
            return I32_SNorm.packNormal(nx * invLen, ny * invLen, nz * invLen);
        }
        return I32_SNorm.packNormal(0.0f, flip ? -1.0f : 1.0f, 0.0f);
    }

    private void putQuad(ModelQuad quad, TerrainBufferBuilder bufferBuilder, float xOffset, float yOffset, float zOffset, boolean flip) {
        QuadLightData quadLightData = resources.quadLightData;
        int packedNormal = calculateNormal(quad, flip);

        // Rotate triangles if needed to fix AO anisotropy
        int k = QuadUtils.getIterationStartIdx(quadLightData.br);

        bufferBuilder.ensureCapacity();

        int prevAttr = bufferBuilder.getMaterialAttr();
        if (flip) {
            bufferBuilder.setMaterialAttr(prevAttr | 0x20);
        }
        try {
            int i;
            for (int j = 0; j < 4; j++) {
                i = k;

                final float x = xOffset + quad.getX(i);
                final float y = yOffset + quad.getY(i);
                final float z = zOffset + quad.getZ(i);

                bufferBuilder.vertex(x, y, z, this.quadColors[i], quad.getU(i), quad.getV(i), quadLightData.lm[i], packedNormal);

                k += (flip ? -1 : +1);
                k &= 0b11;
            }
        } finally {
            if (flip) {
                bufferBuilder.setMaterialAttr(prevAttr);
            }
        }

    }

    private void setVertex(ModelQuad quad, int i, float x, float y, float z, float u, float v) {
        quad.setX(i, x);
        quad.setY(i, y);
        quad.setZ(i, z);
        quad.setU(i, u);
        quad.setV(i, v);
    }

    private void updateQuad(ModelQuad quad, BlockPos blockPos, LightPipeline lightPipeline, Direction dir) {
        lightPipeline.calculate(quad, blockPos, resources.quadLightData, null, dir, false);
    }

    private void updateColor(float r, float g, float b, float brightness) {
        QuadLightData quadLightData = resources.quadLightData;

        for (int i = 0; i < 4; i++) {
            float br = quadLightData.br[i] * brightness;
            float r1 = r * br;
            float g1 = g * br;
            float b1 = b * br;

            this.quadColors[i] = ColorUtil.RGBA.pack(r1, g1, b1, 1.0f);
        }
    }
}
