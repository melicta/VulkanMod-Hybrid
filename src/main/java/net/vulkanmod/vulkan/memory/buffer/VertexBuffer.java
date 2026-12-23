package net.vulkanmod.vulkan.memory.buffer;

import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.memory.MemoryType;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import org.lwjgl.vulkan.KHRAccelerationStructure;
import org.lwjgl.vulkan.VK12;

import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;

public class VertexBuffer extends Buffer {

    public static int computeUsage() {
        if (DeviceManager.rayQuerySupported) {
            return VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                    | KHRAccelerationStructure.VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK12.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        }
        return VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    }

    public VertexBuffer(int size) {
        this(size, MemoryTypes.HOST_MEM);
    }

    public VertexBuffer(int size, MemoryType type) {
        super("Vertex buffer", computeUsage(), type);
        this.setConcurrentComputeSharing(type.getType() == MemoryType.Type.DEVICE_LOCAL
                && DeviceManager.rayQuerySupported
                && DeviceManager.rtCapabilities.hasDedicatedComputeQueue());
        this.createBuffer(size);
    }

}
