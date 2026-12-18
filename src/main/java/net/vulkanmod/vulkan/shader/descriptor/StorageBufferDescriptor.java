package net.vulkanmod.vulkan.shader.descriptor;

import net.vulkanmod.vulkan.memory.buffer.Buffer;

import java.util.function.Supplier;

import static org.lwjgl.vulkan.VK10.*;

/**
 * Descriptor binding for Vulkan storage buffers ({@code VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}).
 */
public class StorageBufferDescriptor implements Descriptor {

    private final int binding;
    private final String name;
    private final int stages;

    private Buffer buffer;
    private Supplier<Buffer> bufferSupplier;
    private long offset = 0L;
    private long range = VK_WHOLE_SIZE;

    public StorageBufferDescriptor(int binding, String name) {
        this(binding, name, VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT);
    }

    public StorageBufferDescriptor(int binding, String name, int stages) {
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
        return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }

    @Override
    public int getStages() {
        return this.stages;
    }

    public String getName() {
        return this.name;
    }

    public void setBuffer(Buffer buffer) {
        this.buffer = buffer;
        this.bufferSupplier = null;
        this.offset = 0L;
        this.range = buffer != null ? buffer.getBufferSize() : VK_WHOLE_SIZE;
    }

    public void setBuffer(Buffer buffer, long offset, long range) {
        this.buffer = buffer;
        this.bufferSupplier = null;
        this.offset = offset;
        this.range = range;
    }

    public void setBufferSupplier(Supplier<Buffer> bufferSupplier) {
        this.bufferSupplier = bufferSupplier;
        this.buffer = null;
        this.offset = 0L;
        this.range = VK_WHOLE_SIZE;
    }

    public Buffer getBuffer() {
        return this.bufferSupplier != null ? this.bufferSupplier.get() : this.buffer;
    }

    public long getOffset() {
        return this.offset;
    }

    public long getEffectiveRange(Buffer resolvedBuffer) {
        if (this.range > 0L) {
            return this.range;
        }
        return resolvedBuffer != null ? resolvedBuffer.getBufferSize() - this.offset : VK_WHOLE_SIZE;
    }

    @Override
    public String toString() {
        return "StorageBufferDescriptor{" +
               "binding=" + binding +
               ", name='" + name + '\'' +
               ", stages=" + stages +
               ", offset=" + offset +
               ", range=" + range +
               '}';
    }
}
