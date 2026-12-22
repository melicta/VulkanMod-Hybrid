package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;

/**
 * Manages a per-swapchain-frame ring of host-visible {@link StorageBuffer} parameter blocks.
 */
public final class PerFrameParamBuffer {

    private final String namePrefix;
    private final int bytes;
    private StorageBuffer[] buffers;

    public PerFrameParamBuffer(String namePrefix, int bytes, int framesNum) {
        if (bytes <= 0) {
            throw new IllegalArgumentException("PerFrameParamBuffer byte size must be > 0, got: " + bytes);
        }
        this.namePrefix = namePrefix;
        this.bytes = bytes;
        recreateForFrames(framesNum);
    }

    public StorageBuffer get(int frameIndex) {
        if (this.buffers == null || frameIndex < 0 || frameIndex >= this.buffers.length) {
            return null;
        }
        return this.buffers[frameIndex];
    }

    public long getDataPtr(int frameIndex) {
        StorageBuffer buf = get(frameIndex);
        return buf != null ? buf.getDataPtr() : 0L;
    }

    public void recreateForFrames(int newFramesNum) {
        free();
        if (newFramesNum <= 0) {
            return;
        }
        this.buffers = new StorageBuffer[newFramesNum];
        for (int i = 0; i < newFramesNum; i++) {
            this.buffers[i] = new StorageBuffer(this.namePrefix + "_" + i, this.bytes, MemoryTypes.HOST_MEM);
        }
    }

    public void free() {
        if (this.buffers == null) {
            return;
        }
        for (StorageBuffer buf : this.buffers) {
            if (buf != null) {
                buf.scheduleFree();
            }
        }
        this.buffers = null;
    }

    public int byteSize() {
        return this.bytes;
    }
}
