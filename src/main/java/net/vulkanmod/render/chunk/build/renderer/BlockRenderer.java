package net.vulkanmod.render.chunk.build.renderer;

import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.renderer.v1.mesh.ShadeMode;
import net.fabricmc.fabric.api.util.TriState;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.ItemBlockRenderTypes;
import net.minecraft.client.renderer.block.model.BlockStateModel;
import net.minecraft.client.renderer.chunk.ChunkSectionLayer;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.BlockAndTintGetter;
import net.minecraft.world.level.block.AbstractFurnaceBlock;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.SculkSensorBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.SculkSensorPhase;
import net.minecraft.world.level.levelgen.SingleThreadedRandomSource;
import net.minecraft.world.phys.Vec3;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.build.frapi.mesh.MutableQuadViewImpl;
import net.vulkanmod.render.chunk.build.frapi.render.AbstractBlockRenderContext;
import net.vulkanmod.render.chunk.build.light.LightPipeline;
import net.vulkanmod.render.chunk.build.light.data.QuadLightData;
import net.vulkanmod.render.chunk.build.thread.BuilderResources;
import net.vulkanmod.render.chunk.cull.QuadFacing;
import net.vulkanmod.render.model.quad.QuadUtils;
import net.vulkanmod.render.model.quad.ModelQuadView;
import net.vulkanmod.render.vertex.TerrainBufferBuilder;
import net.vulkanmod.render.vertex.TerrainBuilder;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.util.ColorUtil;
import org.joml.Vector3f;

public class BlockRenderer extends AbstractBlockRenderContext {
    private Vector3f pos;

    private BuilderResources resources;
    private TerrainBuilder terrainBuilder;

    final boolean backFaceCulling = Initializer.CONFIG.backFaceCulling;

    private TerrainRenderType renderType;

    public void setResources(BuilderResources resources) {
        this.resources = resources;
    }

    public BlockRenderer(LightPipeline flatLightPipeline, LightPipeline smoothLightPipeline) {
        super();
        this.setupLightPipelines(flatLightPipeline, smoothLightPipeline);

        this.random = new SingleThreadedRandomSource(42L);
    }

    public void renderBlock(BlockState blockState, BlockPos blockPos, Vector3f pos) {
        this.pos = pos;
        this.blockPos = blockPos;
        this.blockState = blockState;
        this.random.setSeed(blockState.getSeed(blockPos));

        TerrainRenderType renderType = TerrainRenderType.get(ItemBlockRenderTypes.getChunkRenderType(blockState));
        renderType = TerrainRenderType.getRemapped(renderType);
        this.renderType = renderType;
        this.terrainBuilder = this.resources.builderPack.builder(renderType);
        this.terrainBuilder.setBlockAttributes(blockState);

        BlockStateModel model = Minecraft.getInstance().getBlockRenderer().getBlockModel(blockState);

        BlockAndTintGetter renderRegion = this.renderRegion;
        Vec3 offset = blockState.getOffset(blockPos);
        pos.add((float) offset.x, (float) offset.y, (float) offset.z);

        this.prepareForBlock(blockState, blockPos, blockState.getLightEmission() == 0);

        model.emitQuads(this.getEmitter(), renderRegion, blockPos, blockState, this.random, this::isFaceCulled);
    }

    @Override
    protected VertexConsumer getVertexConsumer(ChunkSectionLayer layer) {
        return null;
    }

    protected void endRenderQuad(MutableQuadViewImpl quad) {
        final TriState aoMode = quad.ambientOcclusion();
        final boolean ao = this.useAO && (aoMode == TriState.TRUE || (aoMode == TriState.DEFAULT && this.defaultAO));
        final boolean emissive = quad.emissive();
        final boolean vanillaShade = quad.shadeMode() == ShadeMode.VANILLA;

        TerrainRenderType effectiveRenderType = effectiveQuadRenderType(quad.renderLayer());
        TerrainBuilder terrainBuilder = getBufferBuilder(quad.renderLayer(), effectiveRenderType);

        LightPipeline lightPipeline = ao ? this.smoothLightPipeline : this.flatLightPipeline;

        tintQuad(quad);
        shadeQuad(quad, lightPipeline, emissive, vanillaShade);

        TerrainBufferBuilder bb = null;
        int prevAttr = -1;
        int overrideAttr = -1;
        Block block = this.blockState.getBlock();
        if (block instanceof AbstractFurnaceBlock && this.blockState.getValue(AbstractFurnaceBlock.LIT)) {
            if (quad.lightFace() == this.blockState.getValue(AbstractFurnaceBlock.FACING)) {
                overrideAttr = (9 << 4) | HybridConfig.MAT_EMISSIVE_WARM;
            }
        } else if (block instanceof SculkSensorBlock) {
            boolean active = SculkSensorBlock.getPhase(this.blockState) == SculkSensorPhase.ACTIVE;
            float minY = Math.min(Math.min(quad.getY(0), quad.getY(1)), Math.min(quad.getY(2), quad.getY(3)));
            float maxY = Math.max(Math.max(quad.getY(0), quad.getY(1)), Math.max(quad.getY(2), quad.getY(3)));
            if (maxY > 1.01f || !quad.diffuseShade()) {
                // Calibrated amethyst crystal above the sensor
                overrideAttr = active ? ((4 << 4) | HybridConfig.MAT_EMISSIVE_PURPLE) : HybridConfig.MAT_SOLID;
            } else if (minY >= 0.499f && maxY <= 1.001f) {
                // Tendrils
                overrideAttr = ((active ? 11 : 2) << 4) | HybridConfig.MAT_EMISSIVE_CYAN;
            } else if (maxY <= 0.501f) {
                // Base slab: only tiny cyan speckles pulse softly
                overrideAttr = ((active ? 3 : 1) << 4) | HybridConfig.MAT_EMISSIVE_CYAN;
            }
        } else if (emissive) {
            overrideAttr = (15 << 4) | HybridConfig.MAT_EMISSIVE;
        }

        if (overrideAttr != -1 || effectiveRenderType == TerrainRenderType.TRANSLUCENT) {
            bb = terrainBuilder.getBufferBuilder(
                    (effectiveRenderType == TerrainRenderType.TRANSLUCENT || !this.backFaceCulling)
                            ? QuadFacing.UNDEFINED.ordinal()
                            : quad.getQuadFacing().ordinal()
            );
            int currentAttr = bb.getMaterialAttr();
            int baseMat = currentAttr & 0xF;
            if (overrideAttr == -1 && (baseMat == HybridConfig.MAT_SLIME || baseMat == HybridConfig.MAT_HONEY)) {
                // Mark inner nested cube quads (cullFace == null) using unused upper nibble bit 0x10.
                if (quad.cullFace() == null) {
                    overrideAttr = currentAttr | 0x10;
                }
            } else if (emissive && overrideAttr == ((15 << 4) | HybridConfig.MAT_EMISSIVE)) {
                int currentEmission = (currentAttr >>> 4) & 0xF;
                if (15 <= currentEmission && baseMat == HybridConfig.MAT_EMISSIVE) {
                    overrideAttr = -1;
                }
            }
            if (overrideAttr != -1 && overrideAttr != currentAttr) {
                prevAttr = currentAttr;
                bb.setMaterialAttr(overrideAttr);
            }
        }

        try {
            bufferQuad(terrainBuilder, effectiveRenderType, this.pos, quad, this.quadLightData);
        } finally {
            if (prevAttr != -1) {
                bb.setMaterialAttr(prevAttr);
            }
        }
    }

    private TerrainRenderType effectiveQuadRenderType(ChunkSectionLayer layer) {
        if (layer == null) {
            return this.renderType;
        }
        return TerrainRenderType.getRemapped(TerrainRenderType.get(layer));
    }

    private TerrainBuilder getBufferBuilder(ChunkSectionLayer layer, TerrainRenderType effectiveRenderType) {
        if (layer == null) {
            return this.terrainBuilder;
        } else {
            TerrainBuilder bufferBuilder = this.resources.builderPack.builder(effectiveRenderType);
            bufferBuilder.setBlockAttributes(this.blockState);

            return bufferBuilder;
        }
    }

    public void bufferQuad(TerrainBuilder terrainBuilder, Vector3f pos, ModelQuadView quad, QuadLightData quadLightData) {
        bufferQuad(terrainBuilder, this.renderType, pos, quad, quadLightData);
    }

    private void bufferQuad(TerrainBuilder terrainBuilder, TerrainRenderType effectiveRenderType, Vector3f pos, ModelQuadView quad, QuadLightData quadLightData) {
        QuadFacing quadFacing = quad.getQuadFacing();

        if (effectiveRenderType == TerrainRenderType.TRANSLUCENT || !this.backFaceCulling) {
            quadFacing = QuadFacing.UNDEFINED;
        }

        TerrainBufferBuilder bufferBuilder = terrainBuilder.getBufferBuilder(quadFacing.ordinal());

        int packedNormal = quad.getNormal();

        float[] brightnessArr = quadLightData.br;
        int[] lights = quadLightData.lm;

        // Rotate triangles if needed to fix AO anisotropy
        int idx = QuadUtils.getIterationStartIdx(brightnessArr, lights);

        bufferBuilder.ensureCapacity();

        for (byte i = 0; i < 4; ++i) {
            final float x = pos.x() + quad.getX(idx);
            final float y = pos.y() + quad.getY(idx);
            final float z = pos.z() + quad.getZ(idx);

            final int quadColor = quad.getColor(idx);

            int color = ColorUtil.ARGB.toRGBA(quadColor);

            final int light = lights[idx];
            final float u = quad.getU(idx);
            final float v = quad.getV(idx);

            bufferBuilder.vertex(x, y, z, color, u, v, light, packedNormal);

            idx = (idx + 1) & 0b11;
        }

    }

}

