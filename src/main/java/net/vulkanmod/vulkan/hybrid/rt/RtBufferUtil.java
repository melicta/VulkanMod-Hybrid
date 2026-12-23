package net.vulkanmod.vulkan.hybrid.rt;

import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.memory.MemoryType;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkAccelerationStructureDeviceAddressInfoKHR;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkMemoryBarrier2;
import org.lwjgl.vulkan.VkTransformMatrixKHR;

import static org.lwjgl.vulkan.KHRAccelerationStructure.VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
import static org.lwjgl.vulkan.KHRAccelerationStructure.vkGetAccelerationStructureDeviceAddressKHR;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.VK_QUEUE_FAMILY_IGNORED;
import static org.lwjgl.vulkan.VK10.VK_WHOLE_SIZE;

/**
 * Shared constants, pure coordinate/transform math, buffer creation helpers,
 * and Sync2 acceleration-structure barriers for {@code net.vulkanmod.vulkan.hybrid.rt}.
 */
public final class RtBufferUtil {

    public static final float SNORM_POSITION_SCALE = 32767.0f / 2048.0f;
    public static final float SECTION_POS_OFFSET = 4.0f;
    public static final int TERRAIN_VERTEX_STRIDE = 20;

    public static final int MASK_SOLID = 0x01;
    public static final int MASK_LEAVES = 0x02;
    public static final int MASK_COLORED_GLASS = 0x04;
    public static final int MASK_ENTITY = 0x08;
    public static final int ENTITY_INSTANCE_CUSTOM_INDEX = 0x00FFFFFF;

    public static final int RT_FLAG_ACTIVE = 1;
    public static final int RT_FLAG_POSITION_FETCH = 1 << 1;
    public static final int RT_FLAG_HAS_COLORED_GLASS = 1 << 2;
    public static final int RT_FLAG_USE_OMM = 1 << 3;
    public static final int RT_FLAG_FULL_SUN = 1 << 4;
    public static final int RT_FLAG_SHARC_ACTIVE = 1 << 5;

    private RtBufferUtil() {}

    public static long alignUp(long value, long alignment) {
        if (alignment <= 1L) {
            return value;
        }
        long rem = Math.floorMod(value, alignment);
        return rem == 0L ? value : value + (alignment - rem);
    }

    public static float snormToSectionLocal(short s) {
        return Math.max(s / 32767.0f, -1.0f) * SNORM_POSITION_SCALE + SECTION_POS_OFFSET;
    }

    public static short encodeSectionPosition(float pos) {
        return (short) (pos * 2048.0f - SECTION_POS_OFFSET * 2048.0f);
    }

    public static void writeSectionTransform(VkTransformMatrixKHR dst, float tx, float ty, float tz) {
        float s = SNORM_POSITION_SCALE;
        dst.matrix(0, s);
        dst.matrix(1, 0.0f);
        dst.matrix(2, 0.0f);
        dst.matrix(3, tx);
        dst.matrix(4, 0.0f);
        dst.matrix(5, s);
        dst.matrix(6, 0.0f);
        dst.matrix(7, ty);
        dst.matrix(8, 0.0f);
        dst.matrix(9, 0.0f);
        dst.matrix(10, s);
        dst.matrix(11, tz);
    }

    public static void writeBoxTransform(
            VkTransformMatrixKHR dst,
            float minX, float minY, float minZ,
            float maxX, float maxY, float maxZ
    ) {
        dst.matrix(0, maxX - minX);
        dst.matrix(1, 0.0f);
        dst.matrix(2, 0.0f);
        dst.matrix(3, minX);
        dst.matrix(4, 0.0f);
        dst.matrix(5, maxY - minY);
        dst.matrix(6, 0.0f);
        dst.matrix(7, minY);
        dst.matrix(8, 0.0f);
        dst.matrix(9, 0.0f);
        dst.matrix(10, maxZ - minZ);
        dst.matrix(11, minZ);
    }

    public static Buffer createRtBuffer(String name, long size, int usage, MemoryType memType, boolean concurrent) {
        Buffer buffer = new Buffer(name, usage, memType);
        buffer.setConcurrentComputeSharing(concurrent);
        buffer.createBuffer(size);
        return buffer;
    }

    public static long getAsDeviceAddress(long asHandle) {
        if (asHandle == 0L || DeviceManager.vkDevice == null) {
            return 0L;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAccelerationStructureDeviceAddressInfoKHR info = VkAccelerationStructureDeviceAddressInfoKHR.calloc(stack);
            info.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR);
            info.accelerationStructure(asHandle);
            return vkGetAccelerationStructureDeviceAddressKHR(DeviceManager.vkDevice, info);
        }
    }

    public static void barrierAsBuildToRead(MemoryStack stack, VkCommandBuffer cmd) {
        memoryBarrier2(
                stack,
                cmd,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
        );
    }

    public static void barrierAsBuildToCompaction(MemoryStack stack, VkCommandBuffer cmd) {
        memoryBarrier2(
                stack,
                cmd,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
                        | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
        );
    }

    public static void barrierTransferToAsBuild(MemoryStack stack, VkCommandBuffer cmd) {
        memoryBarrier2(
                stack,
                cmd,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
        );
    }

    public static void barrierAsCompactionToRead(MemoryStack stack, VkCommandBuffer cmd) {
        memoryBarrier2(
                stack,
                cmd,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
        );
    }

    public static void barrierComputeToCompute(MemoryStack stack, VkCommandBuffer cmd) {
        memoryBarrier2(
                stack,
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR
        );
    }

    public static void barrierComputeToTransferWrite(MemoryStack stack, VkCommandBuffer cmd) {
        memoryBarrier2(
                stack,
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
        );
    }

    public static void barrierTransferToComputeBuffer(MemoryStack stack, VkCommandBuffer cmd) {
        memoryBarrier2(
                stack,
                cmd,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR
        );
    }

    public static void barrierTransferToComputeBuffer(MemoryStack stack, VkCommandBuffer cmd, long bufferId) {
        VkBufferMemoryBarrier2.Buffer barrier = VkBufferMemoryBarrier2.calloc(1, stack);
        barrier.get(0)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(bufferId)
                .offset(0L)
                .size(VK_WHOLE_SIZE);

        VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
        depInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
        depInfo.pBufferMemoryBarriers(barrier);

        vkCmdPipelineBarrier2KHR(cmd, depInfo);
    }

    public static void memoryBarrier2(
            MemoryStack stack,
            VkCommandBuffer cmd,
            long srcStageMask,
            long srcAccessMask,
            long dstStageMask,
            long dstAccessMask
    ) {
        VkMemoryBarrier2.Buffer barrier = VkMemoryBarrier2.calloc(1, stack);
        barrier.get(0)
                .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR)
                .srcStageMask(srcStageMask)
                .srcAccessMask(srcAccessMask)
                .dstStageMask(dstStageMask)
                .dstAccessMask(dstAccessMask);

        VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
        depInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
        depInfo.pMemoryBarriers(barrier);

        vkCmdPipelineBarrier2KHR(cmd, depInfo);
    }
}
