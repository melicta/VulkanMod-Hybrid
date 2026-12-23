package net.vulkanmod.vulkan.shader.descriptor;

import org.lwjgl.vulkan.KHRAccelerationStructure;

import static org.lwjgl.vulkan.VK10.*;

/**
 * Descriptor binding for Vulkan top-level acceleration structures
 * ({@code VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR}).
 */
public class AccelerationStructureDescriptor implements Descriptor {

    private final int binding;
    private final String name;
    private final int stages;

    private long accelerationStructure = VK_NULL_HANDLE;
    private long generation = 0L;

    public AccelerationStructureDescriptor(int binding, String name) {
        this(binding, name, VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT);
    }

    public AccelerationStructureDescriptor(int binding, String name, int stages) {
        this.binding = binding;
        this.name = name;
        this.stages = stages;
    }

    @Override
    public int getBinding() {
        return this.binding;
    }

    @Override
    public int getType() {
        return KHRAccelerationStructure.VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    }

    @Override
    public int getStages() {
        return this.stages;
    }

    public String getName() {
        return this.name;
    }

    public void setAccelerationStructure(long handle, long generation) {
        this.accelerationStructure = handle;
        this.generation = generation;
    }

    public long getAccelerationStructure() {
        return this.accelerationStructure;
    }

    public long getGeneration() {
        return this.generation;
    }

    @Override
    public String toString() {
        return "AccelerationStructureDescriptor{" +
                "binding=" + binding +
                ", name='" + name + '\'' +
                ", stages=" + stages +
                ", accelerationStructure=" + accelerationStructure +
                ", generation=" + generation +
                '}';
    }
}
