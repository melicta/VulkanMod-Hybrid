package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;

/**
 * Lightweight zero-allocation cursor for packing std430/std140 GPU parameter blocks
 * directly into a mapped native pointer. Call {@link #finish(int)} to assert exact byte layout.
 */
public final class ParamWriter {

    private long basePtr;
    private int offset;

    public ParamWriter reset(long basePtr) {
        if (basePtr == 0L) {
            throw new IllegalArgumentException("ParamWriter basePtr must be non-null (0L)");
        }
        this.basePtr = basePtr;
        this.offset = 0;
        return this;
    }

    public ParamWriter reset(StorageBuffer buf) {
        if (buf == null) {
            throw new IllegalArgumentException("ParamWriter StorageBuffer must be non-null");
        }
        return reset(buf.getDataPtr());
    }

    public ParamWriter putMat4(Matrix4f m) {
        long p = this.basePtr + this.offset;
        if (m != null) {
            m.getToAddress(p);
        } else {
            MemoryUtil.memSet(p, 0, 64L);
            MemoryUtil.memPutFloat(p, 1.0f);
            MemoryUtil.memPutFloat(p + 20L, 1.0f);
            MemoryUtil.memPutFloat(p + 40L, 1.0f);
            MemoryUtil.memPutFloat(p + 60L, 1.0f);
        }
        this.offset += 64;
        return this;
    }

    public ParamWriter putVec4(float x, float y, float z, float w) {
        long p = this.basePtr + this.offset;
        MemoryUtil.memPutFloat(p, x);
        MemoryUtil.memPutFloat(p + 4L, y);
        MemoryUtil.memPutFloat(p + 8L, z);
        MemoryUtil.memPutFloat(p + 12L, w);
        this.offset += 16;
        return this;
    }

    public ParamWriter putIVec4(int x, int y, int z, int w) {
        long p = this.basePtr + this.offset;
        MemoryUtil.memPutInt(p, x);
        MemoryUtil.memPutInt(p + 4L, y);
        MemoryUtil.memPutInt(p + 8L, z);
        MemoryUtil.memPutInt(p + 12L, w);
        this.offset += 16;
        return this;
    }

    public ParamWriter putFloat(float v) {
        MemoryUtil.memPutFloat(this.basePtr + this.offset, v);
        this.offset += 4;
        return this;
    }

    public ParamWriter putInt(int v) {
        MemoryUtil.memPutInt(this.basePtr + this.offset, v);
        this.offset += 4;
        return this;
    }

    public ParamWriter padTo(int targetOffset) {
        if (targetOffset < this.offset) {
            throw new IllegalArgumentException(
                    "ParamWriter cannot pad backwards from offset " + this.offset + " to " + targetOffset);
        }
        if (targetOffset > this.offset) {
            MemoryUtil.memSet(this.basePtr + this.offset, 0, targetOffset - this.offset);
            this.offset = targetOffset;
        }
        return this;
    }

    public int offset() {
        return this.offset;
    }

    public void finish(int expectedBytes) {
        if (this.offset != expectedBytes) {
            throw new IllegalStateException(
                    "ParamWriter byte-size mismatch: wrote " + this.offset + " bytes, expected " + expectedBytes);
        }
    }
}
