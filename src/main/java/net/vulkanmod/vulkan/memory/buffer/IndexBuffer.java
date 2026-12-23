package net.vulkanmod.vulkan.memory.buffer;

import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.memory.MemoryType;
import org.lwjgl.vulkan.KHRAccelerationStructure;
import org.lwjgl.vulkan.VK12;

import static org.lwjgl.vulkan.VK10.*;

public class IndexBuffer extends Buffer {

    public IndexType indexType;

    public static int computeUsage() {
        if (DeviceManager.rayQuerySupported) {
            return VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                    | KHRAccelerationStructure.VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK12.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }
        return VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    }

    public IndexBuffer(int size, MemoryType type) {
        this(size, type, IndexType.UINT16);
    }

    public IndexBuffer(int size, MemoryType type, IndexType indexType) {
        super("Index buffer", computeUsage(), type);
        this.indexType = indexType;
        this.setConcurrentComputeSharing(type.getType() == MemoryType.Type.DEVICE_LOCAL
                && DeviceManager.rayQuerySupported
                && DeviceManager.rtCapabilities.hasDedicatedComputeQueue());

        this.createBuffer(size);
    }

    public enum IndexType {
        UINT16(2, VK_INDEX_TYPE_UINT16),
        UINT32(4, VK_INDEX_TYPE_UINT32);

        public final int size;
        public final int value;

        IndexType(int size, int value) {
            this.size = size;
            this.value = value;
        }
    }


}
