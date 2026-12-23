package net.vulkanmod.vulkan.shader;

import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.BufferSlice;
import net.vulkanmod.vulkan.memory.buffer.UniformBuffer;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;

import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.Arrays;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.VK10.vkDestroyDescriptorPool;

public class DescriptorSets {
    private static final VkDevice DEVICE = Vulkan.getVkDevice();
    private static final int MAX_CACHED_SETS = 16;

    private final Pipeline pipeline;
    private final boolean useComputeCache;
    private int poolSize = 10;
    private long descriptorPool = VK_NULL_HANDLE;
    private long[] sets;
    private long currentSet;
    private int currentIdx = -1;
    private boolean frameReset = false;

    private final CachedSet[] cachedSets;
    private int cachedCount = 0;
    private long currentTick = 0L;

    private final long[] boundUBs;
    private final ImageDescriptor.State[] boundTextures;
    private final long[] boundSSBOs;
    private final long[] boundSSBOOffsets;
    private final long[] boundSSBORanges;
    private final long[] boundAS;
    private final long[] boundASGen;
    private IntBuffer dynamicOffsets;

    DescriptorSets(Pipeline pipeline) {
        this.pipeline = pipeline;
        this.useComputeCache = (pipeline instanceof ComputePipeline) && pipeline.buffers.isEmpty();
        this.cachedSets = this.useComputeCache ? new CachedSet[MAX_CACHED_SETS] : null;
        this.boundTextures = new ImageDescriptor.State[pipeline.imageDescriptors.size()];
        this.dynamicOffsets = MemoryUtil.memAllocInt(pipeline.buffers.size());
        this.boundUBs = new long[pipeline.buffers.size()];
        this.boundSSBOs = new long[pipeline.storageBuffers.size()];
        this.boundSSBOOffsets = new long[pipeline.storageBuffers.size()];
        this.boundSSBORanges = new long[pipeline.storageBuffers.size()];
        this.boundAS = new long[pipeline.accelerationStructures.size()];
        this.boundASGen = new long[pipeline.accelerationStructures.size()];

        Arrays.setAll(boundTextures, i -> new ImageDescriptor.State(0, 0, VK_IMAGE_LAYOUT_UNDEFINED, 0));

        try (MemoryStack stack = stackPush()) {
            this.createDescriptorPool(stack);
            this.createDescriptorSets(stack);
        }
    }

    public void bindSets(VkCommandBuffer commandBuffer, UniformBuffer uniformBuffer, int bindPoint) {
        try (MemoryStack stack = stackPush()) {

            if (this.useComputeCache) {
                this.updateComputeCachedDescriptorSet(stack);
            } else {
                this.updateUniforms(uniformBuffer);
                this.updateDescriptorSet(stack, uniformBuffer);
            }

            vkCmdBindDescriptorSets(commandBuffer, bindPoint, pipeline.pipelineLayout,
                                    0, stack.longs(currentSet), dynamicOffsets);
        }
    }

    private void ensureReadOnlyLayout(ImageDescriptor imageDescriptor, VulkanImage image) {
        if (!imageDescriptor.isReadOnlyLayout) {
            return;
        }
        if (this.pipeline instanceof ComputePipeline) {
            if (image.getCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                Renderer renderer = Renderer.getInstance();
                if (renderer != null
                        && (renderer.getBoundRenderPass() != null
                        || renderer.isMrtBound()
                        || renderer.isDynamicRenderingActive())) {
                    Initializer.LOGGER.error(
                            "Pipeline {}: compute image descriptor {} (binding {}) expected SHADER_READ_ONLY_OPTIMAL "
                                    + "but image {} is in layout {} during active render pass; skipping implicit transition",
                            pipeline.name, imageDescriptor.name, imageDescriptor.getBinding(),
                            image.name, image.getCurrentLayout());
                    return;
                }
                image.readOnlyLayout();
            }
            return;
        }
        image.readOnlyLayout();
    }

    private void updateComputeCachedDescriptorSet(MemoryStack stack) {
        int imgCount = pipeline.imageDescriptors.size();
        int ssboCount = pipeline.storageBuffers.size();
        int asCount = pipeline.accelerationStructures.size();

        // Validate current descriptors and guard read-only layout transitions once.
        for (int j = 0; j < imgCount; ++j) {
            ImageDescriptor imageDescriptor = pipeline.imageDescriptors.get(j);
            VulkanImage image = imageDescriptor.getImage();
            if (image == null) {
                throw new NullPointerException(
                        "Pipeline %s: image descriptor %s (binding %d) has no image bound"
                                .formatted(pipeline.name, imageDescriptor.name, imageDescriptor.getBinding()));
            }
            ensureReadOnlyLayout(imageDescriptor, image);
        }
        for (int j = 0; j < ssboCount; ++j) {
            StorageBufferDescriptor ssbo = pipeline.storageBuffers.get(j);
            if (ssbo.getBuffer() == null) {
                throw new NullPointerException(
                        "Pipeline %s: storage buffer %s (binding %d) has no buffer bound"
                                .formatted(pipeline.name, ssbo.getName(), ssbo.getBinding()));
            }
        }
        for (int j = 0; j < asCount; ++j) {
            AccelerationStructureDescriptor as = pipeline.accelerationStructures.get(j);
            if (as.getAccelerationStructure() == VK_NULL_HANDLE) {
                throw new IllegalStateException(
                        "Pipeline %s: acceleration structure %s (binding %d) has VK_NULL_HANDLE bound"
                                .formatted(pipeline.name, as.getName(), as.getBinding()));
            }
        }

        // Fast path: zero-allocation lookup across immutable cached descriptor sets.
        for (int c = 0; c < this.cachedCount; ++c) {
            CachedSet entry = this.cachedSets[c];
            if (entry.matches(pipeline)) {
                entry.lastUsedTick = this.currentTick;
                this.currentSet = entry.setHandle;
                return;
            }
        }

        // Cache miss: pick an unused set handle, safely evict a stale slot, or grow the pool.
        CachedSet target = null;
        if (this.cachedCount < MAX_CACHED_SETS && (this.currentIdx + 1) < this.sets.length) {
            this.currentIdx++;
            long handle = this.sets[this.currentIdx];
            target = new CachedSet(handle, imgCount, ssboCount, asCount);
            this.cachedSets[this.cachedCount++] = target;
        } else {
            long frameSafetyMargin = Math.max(1L, Renderer.getFramesNum());
            int oldestIdx = -1;
            long oldestTick = Long.MAX_VALUE;
            for (int c = 0; c < this.cachedCount; ++c) {
                long tick = this.cachedSets[c].lastUsedTick;
                if (tick < oldestTick) {
                    oldestTick = tick;
                    oldestIdx = c;
                }
            }
            if (oldestIdx >= 0 && (this.currentTick - oldestTick) > frameSafetyMargin) {
                target = this.cachedSets[oldestIdx];
            } else {
                // All cached slots may still be in flight on the GPU: grow pool & defer destroying old pool.
                this.poolSize *= 2;
                this.createDescriptorPool(stack);
                this.createDescriptorSets(stack);
                Arrays.fill(this.cachedSets, 0, this.cachedCount, null);
                this.cachedCount = 0;
                this.currentIdx = 0;
                target = new CachedSet(this.sets[0], imgCount, ssboCount, asCount);
                this.cachedSets[this.cachedCount++] = target;
            }
        }

        target.captureAndWrite(DEVICE, stack, pipeline, this.currentTick);
        this.currentSet = target.setHandle;
    }

    private static final class CachedSet {
        final long setHandle;
        final long[] imageViews;
        final long[] imageSamplers;
        final int[] imageLayouts;
        final long[] imageGenerations;
        final long[] ssboIds;
        final long[] ssboOffsets;
        final long[] ssboRanges;
        final long[] asHandles;
        final long[] asGenerations;
        long lastUsedTick;

        CachedSet(long setHandle, int imageCount, int ssboCount, int asCount) {
            this.setHandle = setHandle;
            this.imageViews = new long[imageCount];
            this.imageSamplers = new long[imageCount];
            this.imageLayouts = new int[imageCount];
            this.imageGenerations = new long[imageCount];
            this.ssboIds = new long[ssboCount];
            this.ssboOffsets = new long[ssboCount];
            this.ssboRanges = new long[ssboCount];
            this.asHandles = new long[asCount];
            this.asGenerations = new long[asCount];
        }

        boolean matches(Pipeline pipeline) {
            for (int j = 0; j < this.imageViews.length; ++j) {
                ImageDescriptor imageDescriptor = pipeline.imageDescriptors.get(j);
                VulkanImage image = imageDescriptor.getImage();
                if (this.imageViews[j] != imageDescriptor.getImageView(image)
                        || this.imageSamplers[j] != image.getSampler()
                        || this.imageLayouts[j] != imageDescriptor.getLayout()
                        || this.imageGenerations[j] != image.generation) {
                    return false;
                }
            }
            for (int j = 0; j < this.ssboIds.length; ++j) {
                StorageBufferDescriptor ssbo = pipeline.storageBuffers.get(j);
                Buffer buffer = ssbo.getBuffer();
                if (this.ssboIds[j] != buffer.getId()
                        || this.ssboOffsets[j] != ssbo.getOffset()
                        || this.ssboRanges[j] != ssbo.getEffectiveRange(buffer)) {
                    return false;
                }
            }
            for (int j = 0; j < this.asHandles.length; ++j) {
                AccelerationStructureDescriptor as = pipeline.accelerationStructures.get(j);
                if (this.asHandles[j] != as.getAccelerationStructure()
                        || this.asGenerations[j] != as.getGeneration()) {
                    return false;
                }
            }
            return true;
        }

        void captureAndWrite(VkDevice device, MemoryStack stack, Pipeline pipeline, long tick) {
            int imgCount = this.imageViews.length;
            int ssboCount = this.ssboIds.length;
            int asCount = this.asHandles.length;
            VkWriteDescriptorSet.Buffer descriptorWrites = VkWriteDescriptorSet.calloc(imgCount + ssboCount + asCount, stack);
            VkDescriptorImageInfo.Buffer[] imageInfos = new VkDescriptorImageInfo.Buffer[imgCount];
            VkDescriptorBufferInfo.Buffer[] ssboInfos = new VkDescriptorBufferInfo.Buffer[ssboCount];

            int i = 0;
            for (int j = 0; j < imgCount; ++j) {
                ImageDescriptor imageDescriptor = pipeline.imageDescriptors.get(j);
                VulkanImage image = imageDescriptor.getImage();
                long view = imageDescriptor.getImageView(image);
                long sampler = image.getSampler();
                int layout = imageDescriptor.getLayout();

                this.imageViews[j] = view;
                this.imageSamplers[j] = sampler;
                this.imageLayouts[j] = layout;
                this.imageGenerations[j] = image.generation;

                VkDescriptorImageInfo.Buffer info = VkDescriptorImageInfo.calloc(1, stack);
                info.imageLayout(layout);
                info.imageView(view);
                if (imageDescriptor.useSampler) {
                    info.sampler(sampler);
                }
                imageInfos[j] = info;

                VkWriteDescriptorSet write = descriptorWrites.get(i++);
                write.sType$Default();
                write.dstBinding(imageDescriptor.getBinding());
                write.dstArrayElement(0);
                write.descriptorType(imageDescriptor.getType());
                write.descriptorCount(1);
                write.pImageInfo(info);
                write.dstSet(this.setHandle);
            }

            for (int j = 0; j < ssboCount; ++j) {
                StorageBufferDescriptor ssbo = pipeline.storageBuffers.get(j);
                Buffer buffer = ssbo.getBuffer();
                long bufferId = buffer.getId();
                long offset = ssbo.getOffset();
                long range = ssbo.getEffectiveRange(buffer);

                this.ssboIds[j] = bufferId;
                this.ssboOffsets[j] = offset;
                this.ssboRanges[j] = range;

                VkDescriptorBufferInfo.Buffer info = VkDescriptorBufferInfo.calloc(1, stack);
                info.buffer(bufferId);
                info.offset(offset);
                info.range(range);
                ssboInfos[j] = info;

                VkWriteDescriptorSet write = descriptorWrites.get(i++);
                write.sType$Default();
                write.dstBinding(ssbo.getBinding());
                write.dstArrayElement(0);
                write.descriptorType(ssbo.getType());
                write.descriptorCount(1);
                write.pBufferInfo(info);
                write.dstSet(this.setHandle);
            }

            for (int j = 0; j < asCount; ++j) {
                AccelerationStructureDescriptor as = pipeline.accelerationStructures.get(j);
                long handle = as.getAccelerationStructure();
                if (handle == VK_NULL_HANDLE) {
                    throw new IllegalStateException(
                            "Pipeline %s: acceleration structure %s (binding %d) has VK_NULL_HANDLE bound"
                                    .formatted(pipeline.name, as.getName(), as.getBinding()));
                }
                this.asHandles[j] = handle;
                this.asGenerations[j] = as.getGeneration();

                VkWriteDescriptorSetAccelerationStructureKHR asInfo = VkWriteDescriptorSetAccelerationStructureKHR.calloc(stack)
                        .sType$Default()
                        .pAccelerationStructures(stack.longs(handle));

                VkWriteDescriptorSet write = descriptorWrites.get(i++);
                write.sType$Default();
                write.dstBinding(as.getBinding());
                write.dstArrayElement(0);
                write.descriptorType(as.getType());
                write.descriptorCount(1);
                write.pNext(asInfo);
                write.dstSet(this.setHandle);
            }

            vkUpdateDescriptorSets(device, descriptorWrites, null);
            this.lastUsedTick = tick;
        }
    }

    private void updateUniforms(UniformBuffer globalUB) {
        for (int i = 0; i < pipeline.getBuffers().size(); ++i) {
            var ubo = pipeline.getBuffers().get(i);

            // Prevent NPE in case UBO has no bound buffer slice
            if (ubo.getBufferSlice().getBuffer() == null) {
                ubo.setUseGlobalBuffer(true);
                ubo.setUpdate(true);
            }

            boolean useOwnUB = !ubo.useGlobalBuffer();

            int offset;
            if (useOwnUB) {
                BufferSlice bufferSlice = ubo.getBufferSlice();
                offset = (int) bufferSlice.getOffset();
            }
            else {
                offset = (int) globalUB.getUsedBytes();
                int alignedSize = UniformBuffer.getAlignedSize(ubo.getSize());
                globalUB.checkCapacity(alignedSize);

                if (ubo.shouldUpdate()) {
                    ubo.update(globalUB.getPointer());
                }
                globalUB.updateOffset(alignedSize);

                BufferSlice bufferSlice = ubo.getBufferSlice();
                bufferSlice.set(globalUB, offset, alignedSize);
            }

            this.dynamicOffsets.put(i, offset);
        }
    }

    private boolean needsUpdate(UniformBuffer uniformBuffer) {
        if (currentIdx == -1)
            return true;

        for (int j = 0; j < pipeline.imageDescriptors.size(); ++j) {
            ImageDescriptor imageDescriptor = pipeline.imageDescriptors.get(j);
            VulkanImage image = imageDescriptor.getImage();

            if (image == null) {
                throw new NullPointerException(
                        "Pipeline %s: image descriptor %s (binding %d) has no image bound"
                                .formatted(pipeline.name, imageDescriptor.name, imageDescriptor.getBinding()));
            }

            long view = imageDescriptor.getImageView(image);
            long sampler = image.getSampler();

            ensureReadOnlyLayout(imageDescriptor, image);

            if (!this.boundTextures[j].isCurrentState(view, sampler, imageDescriptor.getLayout(), image.generation)) {
                return true;
            }
        }

        for (int j = 0; j < pipeline.buffers.size(); ++j) {
            UBO ubo = pipeline.buffers.get(j);
            Buffer uniformBufferI = ubo.getBufferSlice().getBuffer();


            if (uniformBufferI == null)
                uniformBufferI = uniformBuffer;

            if (this.boundUBs[j] != uniformBufferI.getId()) {
                return true;
            }
        }

        for (int j = 0; j < pipeline.storageBuffers.size(); ++j) {
            StorageBufferDescriptor ssbo = pipeline.storageBuffers.get(j);
            Buffer buffer = ssbo.getBuffer();
            if (buffer == null) {
                throw new NullPointerException(
                        "Pipeline %s: storage buffer %s (binding %d) has no buffer bound"
                                .formatted(pipeline.name, ssbo.getName(), ssbo.getBinding()));
            }
            long offset = ssbo.getOffset();
            long range = ssbo.getEffectiveRange(buffer);
            if (this.boundSSBOs[j] != buffer.getId()
                    || this.boundSSBOOffsets[j] != offset
                    || this.boundSSBORanges[j] != range) {
                return true;
            }
        }

        for (int j = 0; j < pipeline.accelerationStructures.size(); ++j) {
            AccelerationStructureDescriptor as = pipeline.accelerationStructures.get(j);
            long handle = as.getAccelerationStructure();
            if (handle == VK_NULL_HANDLE) {
                throw new IllegalStateException(
                        "Pipeline %s: acceleration structure %s (binding %d) has VK_NULL_HANDLE bound"
                                .formatted(pipeline.name, as.getName(), as.getBinding()));
            }
            if (this.boundAS[j] != handle || this.boundASGen[j] != as.getGeneration()) {
                return true;
            }
        }

        return false;
    }

    private void checkPoolSize(MemoryStack stack) {
        if (this.currentIdx >= this.poolSize) {
            this.poolSize *= 2;

            this.createDescriptorPool(stack);
            this.createDescriptorSets(stack);
            this.currentIdx = 0;
        }
    }

    private void updateDescriptorSet(MemoryStack stack, UniformBuffer uniformBuffer) {
        if (this.frameReset) {
            this.frameReset = false;
            // Reuse sets[0] from the previous use of this frame-in-flight if all bindings still match.
            if (this.currentIdx == 0 && !needsUpdate(uniformBuffer)) {
                this.currentSet = this.sets[0];
                return;
            }
            this.currentIdx = -1;
        }

        // Check if update is needed
        if (!needsUpdate(uniformBuffer))
            return;

        this.currentIdx++;

        // Check pool size
        checkPoolSize(stack);

        this.currentSet = this.sets[this.currentIdx];

        int totalWrites = pipeline.buffers.size()
                + pipeline.imageDescriptors.size()
                + pipeline.storageBuffers.size()
                + pipeline.accelerationStructures.size();
        VkWriteDescriptorSet.Buffer descriptorWrites = VkWriteDescriptorSet.calloc(totalWrites, stack);
        VkDescriptorBufferInfo.Buffer[] bufferInfos = new VkDescriptorBufferInfo.Buffer[pipeline.buffers.size()];

        //TODO maybe ubo update is not needed everytime
        int i = 0;
        for (UBO ubo : pipeline.getBuffers()) {
            Buffer ub = ubo.getBufferSlice().getBuffer();
            boundUBs[i] = ub.getId();

            bufferInfos[i] = VkDescriptorBufferInfo.calloc(1, stack);
            bufferInfos[i].buffer(boundUBs[i]);
            bufferInfos[i].range(ubo.getSize());

            VkWriteDescriptorSet descriptorWrite = descriptorWrites.get(i);
            descriptorWrite.sType$Default();
            descriptorWrite.dstBinding(ubo.getBinding());
            descriptorWrite.dstArrayElement(0);
            descriptorWrite.descriptorType(ubo.getType());
            descriptorWrite.descriptorCount(1);
            descriptorWrite.pBufferInfo(bufferInfos[i]);
            descriptorWrite.dstSet(currentSet);

            ++i;
        }

        VkDescriptorImageInfo.Buffer[] imageInfo = new VkDescriptorImageInfo.Buffer[pipeline.imageDescriptors.size()];

        for (int j = 0; j < pipeline.imageDescriptors.size(); ++j) {
            ImageDescriptor imageDescriptor = pipeline.imageDescriptors.get(j);
            VulkanImage image = imageDescriptor.getImage();

            if (image == null) {
                throw new NullPointerException(
                        "Pipeline %s: image descriptor %s (binding %d) has no image bound"
                                .formatted(pipeline.name, imageDescriptor.name, imageDescriptor.getBinding()));
            }

            long view = imageDescriptor.getImageView(image);
            long sampler = image.getSampler();
            int layout = imageDescriptor.getLayout();

            ensureReadOnlyLayout(imageDescriptor, image);

            imageInfo[j] = VkDescriptorImageInfo.calloc(1, stack);
            imageInfo[j].imageLayout(layout);
            imageInfo[j].imageView(view);

            if (imageDescriptor.useSampler) {
                imageInfo[j].sampler(sampler);
            }

            VkWriteDescriptorSet descriptorWrite = descriptorWrites.get(i);
            descriptorWrite.sType$Default();
            descriptorWrite.dstBinding(imageDescriptor.getBinding());
            descriptorWrite.dstArrayElement(0);
            descriptorWrite.descriptorType(imageDescriptor.getType());
            descriptorWrite.descriptorCount(1);
            descriptorWrite.pImageInfo(imageInfo[j]);
            descriptorWrite.dstSet(currentSet);

            this.boundTextures[j].set(view, sampler, layout, image.generation);
            ++i;
        }

        VkDescriptorBufferInfo.Buffer[] ssboInfos = new VkDescriptorBufferInfo.Buffer[pipeline.storageBuffers.size()];
        for (int j = 0; j < pipeline.storageBuffers.size(); ++j) {
            StorageBufferDescriptor ssbo = pipeline.storageBuffers.get(j);
            Buffer buffer = ssbo.getBuffer();
            if (buffer == null) {
                throw new NullPointerException(
                        "Pipeline %s: storage buffer %s (binding %d) has no buffer bound"
                                .formatted(pipeline.name, ssbo.getName(), ssbo.getBinding()));
            }

            long bufferId = buffer.getId();
            long offset = ssbo.getOffset();
            long range = ssbo.getEffectiveRange(buffer);

            this.boundSSBOs[j] = bufferId;
            this.boundSSBOOffsets[j] = offset;
            this.boundSSBORanges[j] = range;

            ssboInfos[j] = VkDescriptorBufferInfo.calloc(1, stack);
            ssboInfos[j].buffer(bufferId);
            ssboInfos[j].offset(offset);
            ssboInfos[j].range(range);

            VkWriteDescriptorSet descriptorWrite = descriptorWrites.get(i);
            descriptorWrite.sType$Default();
            descriptorWrite.dstBinding(ssbo.getBinding());
            descriptorWrite.dstArrayElement(0);
            descriptorWrite.descriptorType(ssbo.getType());
            descriptorWrite.descriptorCount(1);
            descriptorWrite.pBufferInfo(ssboInfos[j]);
            descriptorWrite.dstSet(currentSet);

            ++i;
        }

        for (int j = 0; j < pipeline.accelerationStructures.size(); ++j) {
            AccelerationStructureDescriptor as = pipeline.accelerationStructures.get(j);
            long handle = as.getAccelerationStructure();
            if (handle == VK_NULL_HANDLE) {
                throw new IllegalStateException(
                        "Pipeline %s: acceleration structure %s (binding %d) has VK_NULL_HANDLE bound"
                                .formatted(pipeline.name, as.getName(), as.getBinding()));
            }
            this.boundAS[j] = handle;
            this.boundASGen[j] = as.getGeneration();

            VkWriteDescriptorSetAccelerationStructureKHR asInfo = VkWriteDescriptorSetAccelerationStructureKHR.calloc(stack)
                    .sType$Default()
                    .pAccelerationStructures(stack.longs(handle));

            VkWriteDescriptorSet descriptorWrite = descriptorWrites.get(i);
            descriptorWrite.sType$Default();
            descriptorWrite.dstBinding(as.getBinding());
            descriptorWrite.dstArrayElement(0);
            descriptorWrite.descriptorType(as.getType());
            descriptorWrite.descriptorCount(1);
            descriptorWrite.pNext(asInfo);
            descriptorWrite.dstSet(currentSet);

            ++i;
        }

        vkUpdateDescriptorSets(DEVICE, descriptorWrites, null);
    }

    private void createDescriptorSets(MemoryStack stack) {
        LongBuffer layouts = MemoryUtil.memAllocLong(this.poolSize);

        for (int i = 0; i < this.poolSize; ++i) {
            layouts.put(i, pipeline.descriptorSetLayout);
        }

        VkDescriptorSetAllocateInfo allocInfo = VkDescriptorSetAllocateInfo.calloc(stack);
        allocInfo.sType$Default();
        allocInfo.descriptorPool(descriptorPool);
        allocInfo.pSetLayouts(layouts);

        // Not hotspot code, use heap array
        this.sets = new long[this.poolSize];

        int result = vkAllocateDescriptorSets(DEVICE, allocInfo, this.sets);
        if (result != VK_SUCCESS) {
            throw new RuntimeException("Failed to allocate descriptor sets. Result:" + result);
        }

        MemoryUtil.memFree(layouts);
    }

    private void createDescriptorPool(MemoryStack stack) {
        int size = pipeline.buffers.size()
                + pipeline.imageDescriptors.size()
                + pipeline.storageBuffers.size()
                + pipeline.accelerationStructures.size();

        VkDescriptorPoolSize.Buffer poolSizes = VkDescriptorPoolSize.calloc(size, stack);

        int i = 0;
        for (var buffer : pipeline.getBuffers()) {
            VkDescriptorPoolSize uniformBufferPoolSize = poolSizes.get(i);
            uniformBufferPoolSize.type(buffer.getType());
            uniformBufferPoolSize.descriptorCount(this.poolSize);

            ++i;
        }

        for (var imageDescriptor : pipeline.getImageDescriptors()) {
            VkDescriptorPoolSize textureSamplerPoolSize = poolSizes.get(i);
            textureSamplerPoolSize.type(imageDescriptor.getType());
            textureSamplerPoolSize.descriptorCount(this.poolSize);

            ++i;
        }

        for (var ssbo : pipeline.getStorageBuffers()) {
            VkDescriptorPoolSize ssboPoolSize = poolSizes.get(i);
            ssboPoolSize.type(ssbo.getType());
            ssboPoolSize.descriptorCount(this.poolSize);

            ++i;
        }

        for (var as : pipeline.getAccelerationStructures()) {
            VkDescriptorPoolSize asPoolSize = poolSizes.get(i);
            asPoolSize.type(as.getType());
            asPoolSize.descriptorCount(this.poolSize);

            ++i;
        }

        VkDescriptorPoolCreateInfo poolInfo = VkDescriptorPoolCreateInfo.calloc(stack);
        poolInfo.sType(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        poolInfo.pPoolSizes(poolSizes);
        poolInfo.maxSets(this.poolSize);

        LongBuffer pDescriptorPool = stack.mallocLong(1);

        if (vkCreateDescriptorPool(DEVICE, poolInfo, null, pDescriptorPool) != VK_SUCCESS) {
            throw new RuntimeException("Failed to create descriptor pool");
        }

        if (this.descriptorPool != VK_NULL_HANDLE) {
            final long oldDescriptorPool = this.descriptorPool;
            MemoryManager.getInstance().addFrameOp(() -> {
                vkDestroyDescriptorPool(DEVICE, oldDescriptorPool, null);
            });
        }

        this.descriptorPool = pDescriptorPool.get(0);
    }

    public void resetIdx() {
        if (this.useComputeCache) {
            this.currentTick++;
            return;
        }
        if (this.pipeline.buffers.isEmpty() && this.currentIdx >= 0 && this.sets != null && this.sets.length > 0) {
            this.frameReset = true;
        } else {
            this.currentIdx = -1;
            this.frameReset = false;
        }
    }

    public void cleanUp() {
        if (this.cachedSets != null) {
            Arrays.fill(this.cachedSets, 0, this.cachedCount, null);
            this.cachedCount = 0;
        }

        if (this.descriptorPool != VK_NULL_HANDLE) {
            vkResetDescriptorPool(DEVICE, this.descriptorPool, 0);
            vkDestroyDescriptorPool(DEVICE, this.descriptorPool, null);
            this.descriptorPool = VK_NULL_HANDLE;
        }

        if (this.dynamicOffsets != null) {
            MemoryUtil.memFree(this.dynamicOffsets);
            this.dynamicOffsets = null;
        }
    }

}