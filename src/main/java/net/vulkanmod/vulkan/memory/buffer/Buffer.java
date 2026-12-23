package net.vulkanmod.vulkan.memory.buffer;

import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.MemoryType;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkBufferDeviceAddressInfo;

import java.nio.ByteBuffer;

import static org.lwjgl.vulkan.VK10.VK_OBJECT_TYPE_BUFFER;

public class Buffer {
    public final String name;
    public final MemoryType type;
    public final int usage;

    protected long id;
    protected long allocation;

    protected long bufferSize;
    protected long usedBytes;
    protected long offset;

    protected long dataPtr;
    protected long deviceAddress = 0L;
    protected boolean concurrentComputeSharing = false;

    public Buffer(String name, int usage, MemoryType type) {
        this.name = name;
        this.usage = usage;
        this.type = type;
    }

    public void createBuffer(long bufferSize) {
        this.type.createBuffer(this, bufferSize);

        if (this.name != null) {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                Vulkan.Debug.setDebugLabel(stack, VK_OBJECT_TYPE_BUFFER, this.id, this.name);
            }
        }

        if (this.type.mappable()) {
            this.dataPtr = MemoryManager.getInstance().mapPointer(this.allocation);
        }
    }

    public void resizeBuffer(long newSize) {
        MemoryManager.getInstance().addToFreeable(this);
        this.deviceAddress = 0L;
        this.createBuffer(newSize);
    }

    public void copyBuffer(ByteBuffer byteBuffer, int size) {
        if (size > this.bufferSize - this.usedBytes) {
            resizeBuffer((this.bufferSize + size) * 2);
        }

        this.type.copyToBuffer(this, byteBuffer, size, 0, this.usedBytes);
        this.offset = this.usedBytes;
        this.usedBytes += size;
    }

    public void copyBuffer(ByteBuffer byteBuffer, int size, int dstOffset) {
        if (size > this.bufferSize - dstOffset) {
            resizeBuffer((this.bufferSize + size) * 2);
        }

        this.type.copyToBuffer(this, byteBuffer, size, 0, dstOffset);
        this.offset = dstOffset;
        this.usedBytes = dstOffset + size;
    }

    public void scheduleFree() {
        MemoryManager.getInstance().addToFreeable(this);
    }

    public void reset() {
        usedBytes = 0;
    }

    public long getAllocation() {
        return allocation;
    }

    public long getUsedBytes() {
        return usedBytes;
    }

    public long getOffset() {
        return offset;
    }

    public long getId() {
        return id;
    }

    public long getBufferSize() {
        return bufferSize;
    }

    public long getDataPtr() {
        return dataPtr;
    }

    public boolean isConcurrentComputeSharing() {
        return concurrentComputeSharing;
    }

    public void setConcurrentComputeSharing(boolean concurrent) {
        this.concurrentComputeSharing = concurrent;
    }

    public long getDeviceAddress() {
        if (this.deviceAddress == 0L && this.id != 0L && DeviceManager.bufferDeviceAddressEnabled) {
            if ((this.usage & VK12.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) == 0) {
                throw new IllegalStateException(
                        "Buffer '%s' requested device address without VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT"
                                .formatted(this.name));
            }
            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkBufferDeviceAddressInfo info = VkBufferDeviceAddressInfo.calloc(stack)
                        .sType$Default()
                        .buffer(this.id);
                this.deviceAddress = VK12.vkGetBufferDeviceAddress(DeviceManager.vkDevice, info);
            }
        }
        return this.deviceAddress;
    }

    public void setBufferSize(long size) {
        this.bufferSize = size;
    }

    public void setId(long id) {
        this.id = id;
    }

    public void setAllocation(long allocation) {
        this.allocation = allocation;
    }

    public BufferInfo getBufferInfo() {
        return new BufferInfo(this.id, this.allocation, this.bufferSize, this.type.getType());
    }

    public record BufferInfo(long id, long allocation, long bufferSize, MemoryType.Type type) {
    }
}
