package net.vulkanmod.vulkan.shader;

import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.shader.layout.PushConstants;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkComputePipelineCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Vulkan compute pipeline supporting UBOs, SSBOs ({@link StorageBufferDescriptor}),
 * storage/sampled images ({@link ImageDescriptor}), and push constants.
 */
public class ComputePipeline extends Pipeline {

    private long computeShaderModule = VK_NULL_HANDLE;
    private long computePipeline = VK_NULL_HANDLE;

    private ComputePipeline(Builder builder) {
        super(builder.name);
        this.buffers = builder.ubos;
        this.imageDescriptors = builder.imageDescriptors;
        this.storageBuffers = builder.storageBuffers;
        this.accelerationStructures = builder.accelerationStructures;
        this.pushConstants = builder.pushConstants;
        this.rawPushConstantSize = builder.rawPushConstantSize;
        this.rawPushConstantStage = builder.rawPushConstantStage;

        createDescriptorSetLayout();
        createPipelineLayout();

        createComputeShaderModule(builder);
        createComputePipeline();
        createDescriptorSets(Renderer.getFramesNum());

        PIPELINES.add(this);
    }

    public static Builder builder(String name) {
        return new Builder(name);
    }

    public long getHandle() {
        return this.computePipeline;
    }

    public void bind(VkCommandBuffer cmd, int frameIndex) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, this.computePipeline);
        if (this.descriptorSets != null) {
            bindDescriptorSets(cmd, frameIndex, VK_PIPELINE_BIND_POINT_COMPUTE);
            Renderer.getInstance().addUsedPipeline(this);
        }
    }

    public void pushConstants(VkCommandBuffer cmd) {
        if (this.pushConstants == null) {
            return;
        }
        try (MemoryStack stack = stackPush()) {
            ByteBuffer buffer = stack.malloc(this.pushConstants.getSize());
            long ptr = MemoryUtil.memAddress0(buffer);
            this.pushConstants.update(ptr);
            nvkCmdPushConstants(cmd, this.pipelineLayout, this.pushConstants.stages, 0, this.pushConstants.getSize(), ptr);
        }
    }

    public void pushConstantsInt(VkCommandBuffer cmd, int... values) {
        if (values == null || values.length == 0) {
            return;
        }
        int byteSize = values.length * Integer.BYTES;
        if (this.rawPushConstantSize <= 0 || byteSize != this.rawPushConstantSize) {
            throw new IllegalArgumentException(
                    "ComputePipeline '%s' expected %d push constant bytes, got %d"
                            .formatted(this.name, this.rawPushConstantSize, byteSize));
        }
        try (MemoryStack stack = stackPush()) {
            IntBuffer buf = stack.ints(values);
            vkCmdPushConstants(cmd, this.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, buf);
        }
    }

    public void pushConstantsInt4(VkCommandBuffer commandBuffer, int x, int y, int z, int w) {
        if (this.rawPushConstantSize != 16) {
            throw new IllegalArgumentException(
                    "ComputePipeline '%s' expected %d push constant bytes, got 16"
                            .formatted(this.name, this.rawPushConstantSize));
        }
        try (MemoryStack stack = stackPush()) {
            IntBuffer buf = stack.mallocInt(4);
            buf.put(0, x);
            buf.put(1, y);
            buf.put(2, z);
            buf.put(3, w);
            vkCmdPushConstants(commandBuffer, this.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, buf);
        }
    }

    public void dispatch(VkCommandBuffer cmd, int gx, int gy, int gz) {
        vkCmdDispatch(cmd, gx, gy, gz);
    }

    public void dispatch(VkCommandBuffer cmd, int frameIndex, int gx, int gy, int gz) {
        bind(cmd, frameIndex);
        pushConstants(cmd);
        vkCmdDispatch(cmd, gx, gy, gz);
    }

    public void dispatchIndirect(VkCommandBuffer cmd, int frameIndex, long indirectBufferId, long offset) {
        bind(cmd, frameIndex);
        pushConstants(cmd);
        vkCmdDispatchIndirect(cmd, indirectBufferId, offset);
    }

    @Override
    public void cleanUp() {
        if (this.computeShaderModule != VK_NULL_HANDLE) {
            vkDestroyShaderModule(DeviceManager.vkDevice, this.computeShaderModule, null);
            this.computeShaderModule = VK_NULL_HANDLE;
        }

        destroyDescriptorSets();

        if (this.computePipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(DeviceManager.vkDevice, this.computePipeline, null);
            this.computePipeline = VK_NULL_HANDLE;
        }

        if (this.descriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(DeviceManager.vkDevice, this.descriptorSetLayout, null);
            this.descriptorSetLayout = VK_NULL_HANDLE;
        }

        if (this.pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(DeviceManager.vkDevice, this.pipelineLayout, null);
            this.pipelineLayout = VK_NULL_HANDLE;
        }

        PIPELINES.remove(this);
        if (Renderer.getInstance() != null) {
            Renderer.getInstance().removeUsedPipeline(this);
        }
    }

    private void createComputeShaderModule(Builder builder) {
        SpirvCompiler.SPIRV compiled = null;
        try {
            ByteBuffer spirv = builder.shaderSpirv;
            if (spirv == null) {
                String src = builder.shaderSrc;
                if (src == null && builder.shaderResource != null) {
                    src = loadResourceString(builder.shaderResource);
                }
                if (src == null) {
                    throw new IllegalStateException("ComputePipeline '%s' has no shader source or SPIR-V".formatted(this.name));
                }
                compiled = SpirvCompiler.compileShaderOptimized(
                        "%s.comp".formatted(this.name), src, SpirvCompiler.ShaderKind.COMPUTE_SHADER, builder.shaderDefines
                );
                spirv = compiled.bytecode();
            }
            this.computeShaderModule = createShaderModule(spirv);
        } finally {
            if (compiled != null) {
                compiled.free();
            }
        }
    }

    private void createComputePipeline() {
        try (MemoryStack stack = stackPush()) {
            VkPipelineShaderStageCreateInfo stageInfo = VkPipelineShaderStageCreateInfo.calloc(stack);
            stageInfo.sType(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
            stageInfo.stage(VK_SHADER_STAGE_COMPUTE_BIT);
            stageInfo.module(this.computeShaderModule);
            stageInfo.pName(stack.UTF8("main"));

            VkComputePipelineCreateInfo.Buffer pipelineInfo = VkComputePipelineCreateInfo.calloc(1, stack);
            pipelineInfo.sType(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
            pipelineInfo.stage(stageInfo);
            pipelineInfo.layout(this.pipelineLayout);
            pipelineInfo.basePipelineHandle(VK_NULL_HANDLE);
            pipelineInfo.basePipelineIndex(-1);

            LongBuffer pPipeline = stack.mallocLong(1);
            Vulkan.checkResult(
                    vkCreateComputePipelines(DeviceManager.vkDevice, PIPELINE_CACHE, pipelineInfo, null, pPipeline),
                    "Failed to create compute pipeline " + this.name
            );
            this.computePipeline = pPipeline.get(0);
        }
    }

    private static String loadResourceString(String resourcePath) {
        String normalized = resourcePath.startsWith("/") ? resourcePath : "/" + resourcePath;
        try (InputStream is = ComputePipeline.class.getResourceAsStream(normalized)) {
            if (is == null) {
                throw new RuntimeException("Compute shader resource not found: " + normalized);
            }
            return new String(is.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new RuntimeException("Failed to read compute shader resource: " + normalized, e);
        }
    }

    public static class Builder {
        private final String name;
        private final List<UBO> ubos = new ArrayList<>();
        private final List<ImageDescriptor> imageDescriptors = new ArrayList<>();
        private final List<StorageBufferDescriptor> storageBuffers = new ArrayList<>();
        private final List<AccelerationStructureDescriptor> accelerationStructures = new ArrayList<>();
        private final Map<String, String> shaderDefines = new LinkedHashMap<>();
        private PushConstants pushConstants;
        private int rawPushConstantSize = 0;
        private int rawPushConstantStage = 0;

        private String shaderSrc;
        private String shaderResource;
        private ByteBuffer shaderSpirv;

        public Builder(String name) {
            this.name = name;
        }

        public Builder setShaderSrc(String src) {
            this.shaderSrc = src;
            return this;
        }

        public Builder setShaderResource(String resourcePath) {
            this.shaderResource = resourcePath;
            return this;
        }

        public Builder setShaderSpirv(ByteBuffer spirv) {
            this.shaderSpirv = spirv;
            return this;
        }

        public Builder addUBO(UBO ubo) {
            this.ubos.add(ubo);
            return this;
        }

        public Builder addImageDescriptor(ImageDescriptor descriptor) {
            this.imageDescriptors.add(descriptor);
            return this;
        }

        public Builder addStorageImage(int binding, String name) {
            this.imageDescriptors.add(new ImageDescriptor(binding, "image2D", name, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
            return this;
        }

        public Builder addCombinedSampler(int binding, String name) {
            this.imageDescriptors.add(new ImageDescriptor(binding, "sampler", name, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER));
            return this;
        }

        public Builder addStorageBuffer(StorageBufferDescriptor descriptor) {
            this.storageBuffers.add(descriptor);
            return this;
        }

        public Builder addStorageBuffer(int binding, String name) {
            this.storageBuffers.add(new StorageBufferDescriptor(binding, name, VK_SHADER_STAGE_COMPUTE_BIT));
            return this;
        }

        public Builder addAccelerationStructure(AccelerationStructureDescriptor descriptor) {
            this.accelerationStructures.add(descriptor);
            return this;
        }

        public Builder addShaderDefine(String key, String value) {
            if (key != null && !key.isEmpty()) {
                this.shaderDefines.put(key, value != null ? value : "");
            }
            return this;
        }

        public Builder setShaderDefines(Map<String, String> defines) {
            this.shaderDefines.clear();
            if (defines != null) {
                this.shaderDefines.putAll(defines);
            }
            return this;
        }

        public Builder setPushConstants(PushConstants pushConstants) {
            this.pushConstants = pushConstants;
            return this;
        }

        public Builder setPushConstantSize(int bytes) {
            if (bytes <= 0 || (bytes & 3) != 0 || bytes > 128) {
                throw new IllegalArgumentException("Compute push constant size must be in (0, 128] and multiple of 4, got: " + bytes);
            }
            this.rawPushConstantSize = bytes;
            this.rawPushConstantStage = VK_SHADER_STAGE_COMPUTE_BIT;
            return this;
        }

        public ComputePipeline build() {
            this.ubos.sort(Comparator.comparingInt(UBO::getBinding));
            this.imageDescriptors.sort(Comparator.comparingInt(ImageDescriptor::getBinding));
            this.storageBuffers.sort(Comparator.comparingInt(StorageBufferDescriptor::getBinding));
            this.accelerationStructures.sort(Comparator.comparingInt(AccelerationStructureDescriptor::getBinding));
            return new ComputePipeline(this);
        }
    }
}
