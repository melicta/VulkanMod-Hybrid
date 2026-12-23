package net.vulkanmod.vulkan.shader;

import com.mojang.blaze3d.vertex.VertexFormat;
import net.fabricmc.loader.api.FabricLoader;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.RenderPass;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.buffer.UniformBuffer;
import net.vulkanmod.vulkan.shader.SpirvCompiler.ShaderKind;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.shader.layout.AlignedStruct;
import net.vulkanmod.vulkan.shader.layout.PushConstants;
import net.vulkanmod.vulkan.shader.layout.Uniform;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.LongBuffer;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.*;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.function.Supplier;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

public abstract class Pipeline {
    private static final VkDevice DEVICE = Vulkan.getVkDevice();
    protected static final long PIPELINE_CACHE = createPipelineCache();
    protected static final List<Pipeline> PIPELINES = new ArrayList<>();

    private static Path getPipelineCachePath() {
        return FabricLoader.getInstance().getGameDir().resolve("cache/vulkanmod/pipeline_cache.bin");
    }

    private static boolean isValidPipelineCache(byte[] bytes, VkPhysicalDeviceProperties props) {
        if (bytes.length < 32) {
            return false;
        }
        ByteBuffer header = ByteBuffer.wrap(bytes, 0, 32).order(ByteOrder.LITTLE_ENDIAN);
        int headerSize = header.getInt(0);
        int headerVersion = header.getInt(4);
        int vendorID = header.getInt(8);
        int deviceID = header.getInt(12);
        if (headerSize != 32
                || headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE
                || vendorID != props.vendorID()
                || deviceID != props.deviceID()) {
            return false;
        }
        ByteBuffer uuid = props.pipelineCacheUUID();
        if (uuid == null || uuid.remaining() < VK_UUID_SIZE) {
            return false;
        }
        int uuidBase = uuid.position();
        for (int i = 0; i < VK_UUID_SIZE; i++) {
            if (bytes[16 + i] != uuid.get(uuidBase + i)) {
                return false;
            }
        }
        return true;
    }

    private static long createPipelineCache() {
        ByteBuffer initialData = null;
        try (MemoryStack stack = stackPush()) {
            VkPipelineCacheCreateInfo cacheCreateInfo = VkPipelineCacheCreateInfo.calloc(stack);
            cacheCreateInfo.sType(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);

            try {
                Path cachePath = getPipelineCachePath();
                if (Files.isRegularFile(cachePath)) {
                    byte[] bytes = Files.readAllBytes(cachePath);
                    VkPhysicalDeviceProperties props = DeviceManager.deviceProperties();
                    if (props != null && isValidPipelineCache(bytes, props)) {
                        initialData = MemoryUtil.memAlloc(bytes.length);
                        initialData.put(bytes).flip();
                        cacheCreateInfo.pInitialData(initialData);
                        Initializer.LOGGER.info("Loaded Vulkan pipeline cache from {} ({} bytes)", cachePath, bytes.length);
                    } else {
                        Initializer.LOGGER.warn("Ignoring invalid or incompatible Vulkan pipeline cache at {}; starting empty", cachePath);
                    }
                }
            } catch (Exception e) {
                Initializer.LOGGER.warn("Failed to read Vulkan pipeline cache; starting empty", e);
            }

            LongBuffer pPipelineCache = stack.mallocLong(1);
            int res = vkCreatePipelineCache(DEVICE, cacheCreateInfo, null, pPipelineCache);
            if (res != VK_SUCCESS && initialData != null) {
                Initializer.LOGGER.warn("vkCreatePipelineCache failed with cached data (result {}); retrying empty", res);
                cacheCreateInfo.pInitialData(null);
                res = vkCreatePipelineCache(DEVICE, cacheCreateInfo, null, pPipelineCache);
            }
            if (res != VK_SUCCESS) {
                throw new RuntimeException("Failed to create graphics pipeline");
            }

            return pPipelineCache.get(0);
        } finally {
            if (initialData != null) {
                MemoryUtil.memFree(initialData);
            }
        }
    }

    public static void destroyPipelineCache() {
        if (PIPELINE_CACHE == VK_NULL_HANDLE) {
            return;
        }
        try (MemoryStack stack = stackPush()) {
            PointerBuffer pSize = stack.mallocPointer(1);
            if (vkGetPipelineCacheData(DEVICE, PIPELINE_CACHE, pSize, null) == VK_SUCCESS) {
                long size = pSize.get(0);
                if (size > 0 && size <= Integer.MAX_VALUE) {
                    ByteBuffer dataBuf = MemoryUtil.memAlloc((int) size);
                    try {
                        if (vkGetPipelineCacheData(DEVICE, PIPELINE_CACHE, pSize, dataBuf) == VK_SUCCESS) {
                            int actualSize = (int) Math.min(pSize.get(0), dataBuf.capacity());
                            if (actualSize > 0) {
                                byte[] outBytes = new byte[actualSize];
                                dataBuf.position(0);
                                dataBuf.get(outBytes, 0, actualSize);
                                Path cachePath = getPipelineCachePath();
                                Path parent = cachePath.getParent();
                                if (parent != null) {
                                    Files.createDirectories(parent);
                                }
                                Path tmpPath = cachePath.resolveSibling(cachePath.getFileName().toString() + ".tmp");
                                Files.write(tmpPath, outBytes);
                                try {
                                    Files.move(tmpPath, cachePath, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
                                } catch (AtomicMoveNotSupportedException e) {
                                    Files.move(tmpPath, cachePath, StandardCopyOption.REPLACE_EXISTING);
                                }
                            }
                        }
                    } finally {
                        MemoryUtil.memFree(dataBuf);
                    }
                }
            }
        } catch (Exception e) {
            Initializer.LOGGER.warn("Failed to save Vulkan pipeline cache to disk", e);
        } finally {
            vkDestroyPipelineCache(DEVICE, PIPELINE_CACHE, null);
        }
    }

    public static void recreateDescriptorSets(int frames) {
        PIPELINES.forEach(pipeline -> {
            pipeline.destroyDescriptorSets();
            pipeline.createDescriptorSets(frames);
        });
    }

    public static void destroyAllRemaining() {
        if (!PIPELINES.isEmpty()) {
            List<Pipeline> snapshot = new ArrayList<>(PIPELINES);
            Initializer.LOGGER.warn("Cleaning up {} remaining leaked pipeline(s) during shutdown", snapshot.size());
            for (Pipeline pipeline : snapshot) {
                if (pipeline != null) {
                    pipeline.cleanUp();
                }
            }
        }
    }

    public final String name;

    protected long descriptorSetLayout;
    protected long pipelineLayout;

    protected DescriptorSets[] descriptorSets;
    protected List<UBO> buffers;
    protected List<ImageDescriptor> imageDescriptors;
    protected List<StorageBufferDescriptor> storageBuffers = new ArrayList<>();
    protected List<AccelerationStructureDescriptor> accelerationStructures = new ArrayList<>();
    protected PushConstants pushConstants;
    protected int rawPushConstantSize = 0;
    protected int rawPushConstantStage = 0;

    public Pipeline(String name) {
        this.name = name;
    }

    protected void createDescriptorSetLayout() {
        try (MemoryStack stack = stackPush()) {
            int bindingsSize = this.buffers.size()
                    + this.imageDescriptors.size()
                    + this.storageBuffers.size()
                    + this.accelerationStructures.size();

            VkDescriptorSetLayoutBinding.Buffer bindings = bindingsSize > 0
                    ? VkDescriptorSetLayoutBinding.calloc(bindingsSize, stack)
                    : null;

            int idx = 0;
            for (UBO ubo : this.buffers) {
                VkDescriptorSetLayoutBinding uboLayoutBinding = bindings.get(idx++);
                uboLayoutBinding.binding(ubo.getBinding());
                uboLayoutBinding.descriptorCount(1);
                uboLayoutBinding.descriptorType(ubo.getType());
                uboLayoutBinding.pImmutableSamplers(null);
                uboLayoutBinding.stageFlags(ubo.getStages());
            }

            for (ImageDescriptor imageDescriptor : this.imageDescriptors) {
                VkDescriptorSetLayoutBinding samplerLayoutBinding = bindings.get(idx++);
                samplerLayoutBinding.binding(imageDescriptor.getBinding());
                samplerLayoutBinding.descriptorCount(1);
                samplerLayoutBinding.descriptorType(imageDescriptor.getType());
                samplerLayoutBinding.pImmutableSamplers(null);
                samplerLayoutBinding.stageFlags(imageDescriptor.getStages());
            }

            for (StorageBufferDescriptor ssbo : this.storageBuffers) {
                VkDescriptorSetLayoutBinding ssboLayoutBinding = bindings.get(idx++);
                ssboLayoutBinding.binding(ssbo.getBinding());
                ssboLayoutBinding.descriptorCount(1);
                ssboLayoutBinding.descriptorType(ssbo.getType());
                ssboLayoutBinding.pImmutableSamplers(null);
                ssboLayoutBinding.stageFlags(ssbo.getStages());
            }

            for (AccelerationStructureDescriptor as : this.accelerationStructures) {
                VkDescriptorSetLayoutBinding asLayoutBinding = bindings.get(idx++);
                asLayoutBinding.binding(as.getBinding());
                asLayoutBinding.descriptorCount(1);
                asLayoutBinding.descriptorType(as.getType());
                asLayoutBinding.pImmutableSamplers(null);
                asLayoutBinding.stageFlags(as.getStages());
            }

            VkDescriptorSetLayoutCreateInfo layoutInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack);
            layoutInfo.sType(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
            if (bindings != null) {
                layoutInfo.pBindings(bindings);
            }

            LongBuffer pDescriptorSetLayout = stack.mallocLong(1);

            if (vkCreateDescriptorSetLayout(DeviceManager.vkDevice, layoutInfo, null, pDescriptorSetLayout) != VK_SUCCESS) {
                throw new RuntimeException("Failed to create descriptor set layout");
            }

            this.descriptorSetLayout = pDescriptorSetLayout.get(0);
        }
    }

    protected void createPipelineLayout() {
        try (MemoryStack stack = stackPush()) {
            VkPipelineLayoutCreateInfo pipelineLayoutInfo = VkPipelineLayoutCreateInfo.calloc(stack);
            pipelineLayoutInfo.sType(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
            pipelineLayoutInfo.pSetLayouts(stack.longs(this.descriptorSetLayout));

            if (this.pushConstants != null) {
                VkPushConstantRange.Buffer pushConstantRange = VkPushConstantRange.calloc(1, stack);
                pushConstantRange.size(this.pushConstants.getSize());
                pushConstantRange.offset(0);
                pushConstantRange.stageFlags(this.pushConstants.stages);

                pipelineLayoutInfo.pPushConstantRanges(pushConstantRange);
            } else if (this.rawPushConstantSize > 0) {
                VkPushConstantRange.Buffer pushConstantRange = VkPushConstantRange.calloc(1, stack);
                pushConstantRange.size(this.rawPushConstantSize);
                pushConstantRange.offset(0);
                pushConstantRange.stageFlags(this.rawPushConstantStage);

                pipelineLayoutInfo.pPushConstantRanges(pushConstantRange);
            }

            LongBuffer pPipelineLayout = stack.longs(VK_NULL_HANDLE);

            if (vkCreatePipelineLayout(DEVICE, pipelineLayoutInfo, null, pPipelineLayout) != VK_SUCCESS) {
                throw new RuntimeException("Failed to create pipeline layout");
            }

            pipelineLayout = pPipelineLayout.get(0);
        }
    }

    protected void createDescriptorSets(int frames) {
        if (this.buffers.isEmpty()
                && this.imageDescriptors.isEmpty()
                && this.storageBuffers.isEmpty()
                && this.accelerationStructures.isEmpty()) {
            this.descriptorSets = null;
            return;
        }
        descriptorSets = new DescriptorSets[frames];
        for (int i = 0; i < frames; ++i) {
            descriptorSets[i] = new DescriptorSets(this);
        }
    }

    public void scheduleCleanUp() {
        MemoryManager.getInstance().addFrameOp(this::cleanUp);
    }

    public abstract void cleanUp();

    protected void destroyDescriptorSets() {
        if (this.descriptorSets == null) {
            return;
        }
        for (DescriptorSets descriptorSets : this.descriptorSets) {
            descriptorSets.cleanUp();
        }

        this.descriptorSets = null;
    }

    public void resetDescriptorPool(int i) {
        if (this.descriptorSets != null)
            this.descriptorSets[i].resetIdx();

    }

    public PushConstants getPushConstants() {
        return this.pushConstants;
    }

    public long getLayout() {
        return pipelineLayout;
    }

    public List<UBO> getBuffers() {
        return buffers;
    }

    public UBO getUBO(int binding) {
        return getUBO(ubo -> ubo.binding == binding);
    }

    public UBO getUBO(String name) {
        return getUBO(ubo -> ubo.name.equals(name));
    }

    public UBO getUBO(Predicate<UBO> fn) {
        UBO ubo = null;
        for (UBO ubo1 : this.buffers) {
            if (fn.test(ubo1)) {
                ubo = ubo1;
            }
        }

        return ubo;
    }

    public ImageDescriptor getImageDescriptor(String name) {
        return getImageDescriptor(imageDescriptor -> imageDescriptor.name.equals(name));
    }

    public ImageDescriptor getImageDescriptor(Predicate<ImageDescriptor> fn) {
        ImageDescriptor descriptor = null;
        for (ImageDescriptor descriptor1 : this.imageDescriptors) {
            if (fn.test(descriptor1)) {
                descriptor = descriptor1;
            }
        }

        return descriptor;
    }

    public List<ImageDescriptor> getImageDescriptors() {
        return imageDescriptors;
    }

    public List<StorageBufferDescriptor> getStorageBuffers() {
        return storageBuffers;
    }

    public StorageBufferDescriptor getStorageBuffer(String name) {
        for (StorageBufferDescriptor ssbo : this.storageBuffers) {
            if (ssbo.getName().equals(name)) {
                return ssbo;
            }
        }
        return null;
    }

    public StorageBufferDescriptor getStorageBuffer(int binding) {
        for (StorageBufferDescriptor ssbo : this.storageBuffers) {
            if (ssbo.getBinding() == binding) {
                return ssbo;
            }
        }
        return null;
    }

    public List<AccelerationStructureDescriptor> getAccelerationStructures() {
        return accelerationStructures;
    }

    public AccelerationStructureDescriptor getAccelerationStructure(String name) {
        for (AccelerationStructureDescriptor as : this.accelerationStructures) {
            if (as.getName().equals(name)) {
                return as;
            }
        }
        return null;
    }

    public AccelerationStructureDescriptor getAccelerationStructure(int binding) {
        for (AccelerationStructureDescriptor as : this.accelerationStructures) {
            if (as.getBinding() == binding) {
                return as;
            }
        }
        return null;
    }

    public void bindDescriptorSets(VkCommandBuffer commandBuffer, int frame) {
        bindDescriptorSets(commandBuffer, frame, VK_PIPELINE_BIND_POINT_GRAPHICS);
    }

    public void bindDescriptorSets(VkCommandBuffer commandBuffer, int frame, int bindPoint) {
        if (this.descriptorSets == null) {
            return;
        }
        UniformBuffer uniformBuffer = Renderer.getDrawer().getUniformBuffer();
        this.descriptorSets[frame].bindSets(commandBuffer, uniformBuffer, bindPoint);
    }

    public void bindDescriptorSets(VkCommandBuffer commandBuffer, UniformBuffer uniformBuffer, int frame) {
        this.descriptorSets[frame].bindSets(commandBuffer, uniformBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS);
    }

    protected static long createShaderModule(ByteBuffer spirvCode) {
        try (MemoryStack stack = stackPush()) {
            VkShaderModuleCreateInfo createInfo = VkShaderModuleCreateInfo.calloc(stack);

            createInfo.sType(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
            createInfo.pCode(spirvCode);

            LongBuffer pShaderModule = stack.mallocLong(1);

            if (vkCreateShaderModule(DEVICE, createInfo, null, pShaderModule) != VK_SUCCESS) {
                throw new RuntimeException("Failed to create shader module");
            }

            return pShaderModule.get(0);
        }
    }

    public static Builder builder(VertexFormat vertexFormat, String path) {
        return new Builder(vertexFormat, path);
    }

    public static class Builder {
        public final VertexFormat vertexFormat;
        public final String name;
        List<UBO> UBOs = new ArrayList<>();
        List<ImageDescriptor> imageDescriptors = new ArrayList<>();
        List<StorageBufferDescriptor> storageBuffers = new ArrayList<>();
        List<AccelerationStructureDescriptor> accelerationStructures = new ArrayList<>();
        Map<String, String> shaderDefines = new LinkedHashMap<>();
        PushConstants pushConstants;
        int nextBinding;

        Map<ShaderKind, String> shadersSrc = new EnumMap<>(ShaderKind.class);
        Map<ShaderKind, ByteBuffer> shadersSpirv = new EnumMap<>(ShaderKind.class);
        ByteBuffer mrtFragSpirv;

        RenderPass renderPass;
        int[] colorAttachmentFormats;
        int depthAttachmentFormat;

        Function<Uniform.Info, Supplier<MappedBuffer>> uniformSupplierGetter;

        public Builder(VertexFormat vertexFormat, String name) {
            this.vertexFormat = vertexFormat;
            this.name = name;
        }

        public Builder(VertexFormat vertexFormat) {
            this(vertexFormat, null);
        }

        public Builder(String name) {
            this(null, name);
        }

        public Builder() {
            this(null, null);
        }

        public Builder setUniforms(List<UBO> UBOs, List<ImageDescriptor> imageDescriptors) {
            this.UBOs = UBOs;
            this.imageDescriptors = imageDescriptors;
            return this;
        }

        public Builder setColorAttachmentFormats(int... formats) {
            this.colorAttachmentFormats = formats;
            return this;
        }

        public Builder setDepthAttachmentFormat(int format) {
            this.depthAttachmentFormat = format;
            return this;
        }

        public void setShaderSrc(ShaderKind kind, String src) {
            this.shadersSrc.put(kind, src);
        }

        public void setShaderSpirv(ShaderKind kind, ByteBuffer spirv) {
            this.shadersSpirv.put(kind, spirv);
        }

        public void setMrtFragSpirv(ByteBuffer spirv) {
            this.mrtFragSpirv = spirv;
        }

        public void addUBO(UBO ubo) {
            this.UBOs.add(ubo);
        }

        public void addImageDescriptor(ImageDescriptor imageDescriptor) {
            this.imageDescriptors.add(imageDescriptor);
        }

        public void addStorageBuffer(StorageBufferDescriptor storageBuffer) {
            this.storageBuffers.add(storageBuffer);
        }

        public void addAccelerationStructure(AccelerationStructureDescriptor accelerationStructure) {
            this.accelerationStructures.add(accelerationStructure);
        }

        public void addShaderDefine(String key, String value) {
            if (key != null && !key.isEmpty()) {
                this.shaderDefines.put(key, value != null ? value : "");
            }
        }

        public void setShaderDefines(Map<String, String> defines) {
            this.shaderDefines.clear();
            if (defines != null) {
                this.shaderDefines.putAll(defines);
            }
        }

        public Builder applyConfig(PipelineConfig config) {
            for (var ub : config.ubs) {
                parseUboNode(ub);
            }

            for (var imageDescriptor : config.imageDescriptors) {
                this.parseImageDescriptor(imageDescriptor);
            }

            if (config.pushConstantsInfo != null) {
                this.parsePushConstantNode(config.pushConstantsInfo);
            }

            return this;
        }

        public void setUniformSupplierGetter(Function<Uniform.Info, Supplier<MappedBuffer>> uniformSupplierGetter) {
            this.uniformSupplierGetter = uniformSupplierGetter;
        }

        private void parseUboNode(PipelineConfig.UB ub) {
            int binding = ub.binding;
            int stages = ub.stage;
            AlignedStruct.Builder builder = new AlignedStruct.Builder();

            UBO ubo;
            if (!ub.uniforms.isEmpty()) {
                for (var field : ub.uniforms) {
                    String name = field.name();
                    String type = field.type();

                    Uniform.Info uniformInfo = Uniform.createUniformInfo(type, name);
                    uniformInfo.setupSupplier();

                    if (!uniformInfo.hasSupplier()) {
                        if (this.uniformSupplierGetter != null) {
                            var uniformSupplier = this.uniformSupplierGetter.apply(uniformInfo);

                            if (uniformSupplier == null) {
                                throw new IllegalStateException("No uniform supplier found for uniform: (%s:%s)".formatted(type, name));
                            }

                            uniformInfo.setBufferSupplier(uniformSupplier);
                        }
                        else {
                            throw new IllegalStateException("No uniform supplier found for uniform: (%s:%s)".formatted(type, name));
                        }
                    }

                    builder.addUniform(uniformInfo);
                }

                ubo = builder.buildUBO(ub.name, binding, stages);
            }
            else {
                int size = ub.size;

                if (size <= 0) {
                    throw new IllegalStateException("Manual UBO has size <= 0");
                }

                ubo = new UBO(ub.name, binding, stages, size, null);
                ubo.setUseGlobalBuffer(false);
            }

            this.UBOs.add(ubo);
        }

        private void parseImageDescriptor(PipelineConfig.ImageDescriptorInfo info) {
            int descriptorType = PipelineConfig.getVkSamplerDescriptorType(info.type());

            this.imageDescriptors.add(new ImageDescriptor(info.binding(), info.type(), info.name(), info.imageIdx(), descriptorType));
        }

        private void parsePushConstantNode(PipelineConfig.UB ub) {
            AlignedStruct.Builder builder = new AlignedStruct.Builder();
            int stages = ub.stage;

            for (var field : ub.uniforms) {
                String name = field.name();
                String type = field.type();

                Uniform.Info uniformInfo = Uniform.createUniformInfo(type, name);
                builder.addUniform(uniformInfo);
            }

            int size = ub.size;

            if (size <= 0) {
                size = builder.getSize();
            }

            this.pushConstants = builder.buildPushConstant(stages, size);
        }

        public List<UBO> getUBOs() {
            return UBOs;
        }

        public List<ImageDescriptor> getImageDescriptors() {
            return imageDescriptors;
        }

        public List<StorageBufferDescriptor> getStorageBuffers() {
            return storageBuffers;
        }

        public List<AccelerationStructureDescriptor> getAccelerationStructures() {
            return accelerationStructures;
        }

        public Map<String, String> getShaderDefines() {
            return shaderDefines;
        }

        public PushConstants getPushConstants() {
            return pushConstants;
        }

        public Map<ShaderKind, String> getShadersSrc() {
            return shadersSrc;
        }

        public GraphicsPipeline createGraphicsPipeline() {
            // Make sure descriptor bindings are ordered
            this.sortDescriptorLists();

            return new GraphicsPipeline(this);
        }

        private void sortDescriptorLists() {
            this.UBOs.sort(Comparator.comparingInt(UBO::getBinding));
            this.imageDescriptors.sort(Comparator.comparingInt(ImageDescriptor::getBinding));
            this.storageBuffers.sort(Comparator.comparingInt(StorageBufferDescriptor::getBinding));
            this.accelerationStructures.sort(Comparator.comparingInt(AccelerationStructureDescriptor::getBinding));
        }
    }
}
