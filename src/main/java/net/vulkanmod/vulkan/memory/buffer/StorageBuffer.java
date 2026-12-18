package net.vulkanmod.vulkan.memory.buffer;

import net.vulkanmod.vulkan.memory.MemoryType;

import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

/**
 * Buffer backed by {@code VK_BUFFER_USAGE_STORAGE_BUFFER_BIT} for SSBO descriptor bindings.
 */
public class StorageBuffer extends Buffer {

    public StorageBuffer(String name, long size, MemoryType memoryType) {
        this(name, size, 0, memoryType);
    }

    public StorageBuffer(long size, MemoryType memoryType) {
        this("Storage buffer", size, 0, memoryType);
    }

    public StorageBuffer(String name, long size, int extraUsage, MemoryType memoryType) {
        super(name, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extraUsage, memoryType);
        this.createBuffer(size);
    }
}
