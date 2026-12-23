package net.vulkanmod.render.shader;

import com.google.gson.JsonObject;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.minecraft.client.renderer.rendertype.RenderType;
import net.vulkanmod.render.chunk.build.thread.ThreadBuilderPack;
import net.vulkanmod.render.vertex.CustomVertexFormat;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.shader.*;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;

import java.util.List;
import java.util.Map;
import java.util.function.Function;

public abstract class PipelineManager {
    public static VertexFormat terrainVertexFormat;

    static GraphicsPipeline
            terrainShader, terrainShaderEarlyZ,
            terrainGbufferPipeline, terrainGbufferSolidPipeline,
            fastBlitPipeline, cloudsPipeline;

    private static Function<TerrainRenderType, GraphicsPipeline> shaderGetter;

    public static void init() {
        VertexFormat format = DeviceManager.hybridSupported
                ? CustomVertexFormat.COMPRESSED_TERRAIN_HYBRID
                : CustomVertexFormat.COMPRESSED_TERRAIN;
        setTerrainVertexFormat(format);
        createBasicPipelines();
        setDefaultTerrainShaderGetter();
        ThreadBuilderPack.defaultTerrainBuilderConstructor();
    }

    public static void setDefaultTerrainShaderGetter() {
        setShaderGetter(renderType -> {
            if (HybridConfig.ENABLED && Renderer.getInstance().isMrtBound()
                    && terrainGbufferPipeline != null && terrainGbufferSolidPipeline != null) {
                return (renderType == TerrainRenderType.SOLID)
                        ? terrainGbufferSolidPipeline
                        : terrainGbufferPipeline;
            }
            return terrainShader;
        });
    }

    public static void ensureHybridPipelines() {
        if (!DeviceManager.hybridSupported) {
            return;
        }
        if (terrainGbufferPipeline == null) {
            terrainGbufferPipeline = createHybridPipeline(
                    "terrain_gbuffer", "hybrid", PipelineConfigs.TERRAIN_GBUFFER, terrainVertexFormat,
                    MrtGbuffer.getDefaultColorFormats(), MrtGbuffer.DEPTH_FORMAT);
        }
        if (terrainGbufferSolidPipeline == null) {
            terrainGbufferSolidPipeline = createHybridPipeline(
                    "terrain_gbuffer_solid", "hybrid", PipelineConfigs.TERRAIN_GBUFFER_SOLID, terrainVertexFormat,
                    MrtGbuffer.getDefaultColorFormats(), MrtGbuffer.DEPTH_FORMAT);
        }
    }

    private static void createBasicPipelines() {
        terrainShader = createPipeline("terrain", "basic", PipelineConfigs.TERRAIN, terrainVertexFormat);
        terrainShaderEarlyZ = createPipeline("terrain_earlyZ", "basic", terrainVertexFormat);
        if (HybridConfig.ENABLED) {
            ensureHybridPipelines();
        }
        fastBlitPipeline = createPipeline("blit", "basic/blit", CustomVertexFormat.NONE);
        cloudsPipeline = createPipeline("clouds", "basic/clouds", DefaultVertexFormat.POSITION_COLOR);
    }

    public static GraphicsPipeline createHybridPipeline(
            String configName,
            String shaderPath,
            PipelineConfig config,
            VertexFormat vertexFormat,
            int[] colorAttachmentFormats,
            int depthAttachmentFormat,
            StorageBufferDescriptor... storageBuffers
    ) {
        return createHybridPipeline(
                configName,
                shaderPath,
                config,
                vertexFormat,
                colorAttachmentFormats,
                depthAttachmentFormat,
                null,
                null,
                storageBuffers
        );
    }

    public static GraphicsPipeline createHybridPipeline(
            String configName,
            String shaderPath,
            PipelineConfig config,
            VertexFormat vertexFormat,
            int[] colorAttachmentFormats,
            int depthAttachmentFormat,
            List<AccelerationStructureDescriptor> accelerationStructures,
            Map<String, String> shaderDefines,
            StorageBufferDescriptor... storageBuffers
    ) {
        Pipeline.Builder pipelineBuilder = new Pipeline.Builder(vertexFormat, configName);
        final String path = ShaderLoadUtil.resolveShaderPath(shaderPath);

        pipelineBuilder.applyConfig(config);
        if (accelerationStructures != null) {
            for (AccelerationStructureDescriptor as : accelerationStructures) {
                pipelineBuilder.addAccelerationStructure(as);
            }
        }
        if (shaderDefines != null) {
            pipelineBuilder.setShaderDefines(shaderDefines);
        }
        if (storageBuffers != null) {
            for (StorageBufferDescriptor ssbo : storageBuffers) {
                pipelineBuilder.addStorageBuffer(ssbo);
            }
        }
        pipelineBuilder.setColorAttachmentFormats(colorAttachmentFormats);
        pipelineBuilder.setDepthAttachmentFormat(depthAttachmentFormat);

        pipelineBuilder.setShaderSrc(
                SpirvCompiler.ShaderKind.VERTEX_SHADER,
                ShaderLoadUtil.loadShader(path, "%s.vsh".formatted(config.shaderPaths.get(SpirvCompiler.ShaderKind.VERTEX_SHADER))));
        String fragPath = config.shaderPaths.get(SpirvCompiler.ShaderKind.FRAGMENT_SHADER);
        if (fragPath != null) {
            pipelineBuilder.setShaderSrc(
                    SpirvCompiler.ShaderKind.FRAGMENT_SHADER,
                    ShaderLoadUtil.loadShader(path, "%s.fsh".formatted(fragPath)));
        }

        var pipeline = pipelineBuilder.createGraphicsPipeline();
        for (var buffer : pipeline.getBuffers()) {
            buffer.setUseGlobalBuffer(true);
        }
        return pipeline;
    }

    private static GraphicsPipeline createPipeline(String configName, String shaderPath, PipelineConfig config, VertexFormat vertexFormat) {
        Pipeline.Builder pipelineBuilder = new Pipeline.Builder(vertexFormat, configName);

        final String path = ShaderLoadUtil.resolveShaderPath(shaderPath);

        pipelineBuilder.applyConfig(config);

        pipelineBuilder.setShaderSrc(SpirvCompiler.ShaderKind.VERTEX_SHADER, ShaderLoadUtil.loadShader(path, "%s.vsh".formatted(config.shaderPaths.get(SpirvCompiler.ShaderKind.VERTEX_SHADER))));
        pipelineBuilder.setShaderSrc(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, ShaderLoadUtil.loadShader(path, "%s.fsh".formatted(config.shaderPaths.get(SpirvCompiler.ShaderKind.FRAGMENT_SHADER))));

        var pipeline = pipelineBuilder.createGraphicsPipeline();

        for (var buffer : pipeline.getBuffers()) {
            buffer.setUseGlobalBuffer(true);
        }

        return pipeline;
    }

    private static GraphicsPipeline createPipeline(String configName, String shaderPath, VertexFormat vertexFormat) {
        Pipeline.Builder pipelineBuilder = new Pipeline.Builder(vertexFormat, configName);

        final String path = ShaderLoadUtil.resolveShaderPath(shaderPath);
        JsonObject config = ShaderLoadUtil.getJsonConfig(path, configName);
        var pipelineConfig = PipelineConfig.fromJson(configName, config);
        pipelineBuilder.applyConfig(pipelineConfig);

        pipelineBuilder.setShaderSrc(SpirvCompiler.ShaderKind.VERTEX_SHADER, ShaderLoadUtil.loadShader(path, "%s.vsh".formatted(pipelineConfig.shaderPaths.get(SpirvCompiler.ShaderKind.VERTEX_SHADER))));
        pipelineBuilder.setShaderSrc(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, ShaderLoadUtil.loadShader(path, "%s.fsh".formatted(pipelineConfig.shaderPaths.get(SpirvCompiler.ShaderKind.FRAGMENT_SHADER))));

        var pipeline = pipelineBuilder.createGraphicsPipeline();

        for (var buffer : pipeline.getBuffers()) {
            buffer.setUseGlobalBuffer(true);
        }

        return pipeline;
    }

    public static GraphicsPipeline getTerrainShader(TerrainRenderType renderType) {
        return shaderGetter.apply(renderType);
    }

    public static void setShaderGetter(Function<TerrainRenderType, GraphicsPipeline> consumer) {
        shaderGetter = consumer;
    }

    public static void setTerrainVertexFormat(VertexFormat format) {
        terrainVertexFormat = format;
    }

    public static VertexFormat getTerrainVertexFormat() {
        return terrainVertexFormat;
    }

    public static GraphicsPipeline getTerrainDirectShader(RenderType renderType) {
        return terrainShader;
    }

    public static GraphicsPipeline getTerrainIndirectShader(RenderType renderType) {
        return terrainShaderEarlyZ;
    }

    public static GraphicsPipeline getFastBlitPipeline() {
        return fastBlitPipeline;
    }

    public static GraphicsPipeline getCloudsPipeline() {
        return cloudsPipeline;
    }

    public static void destroyPipelines() {
        terrainShaderEarlyZ.cleanUp();
        terrainShader.cleanUp();
        if (terrainGbufferPipeline != null) {
            terrainGbufferPipeline.cleanUp();
            terrainGbufferPipeline = null;
        }
        if (terrainGbufferSolidPipeline != null) {
            terrainGbufferSolidPipeline.cleanUp();
            terrainGbufferSolidPipeline = null;
        }
        fastBlitPipeline.cleanUp();
        cloudsPipeline.cleanUp();
    }
}
