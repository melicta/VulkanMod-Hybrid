package net.vulkanmod.vulkan.hybrid.rt;

import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import org.lwjgl.system.MemoryUtil;

import java.util.Arrays;

/**
 * Per-frame host-coherent metadata table indexing terrain BLAS vertex slices
 * for future RT hit-attribute fetch (Phases 2 &amp; 4).
 *
 * <p>Layout: {@code 32 bytes/slot}: {@code uint64 solidVertAddr}, {@code uint32 solidFirstVert},
 * {@code uint32 flags}, {@code int32 secX}, {@code int32 secY}, {@code int32 secZ}, {@code uint32 pad}.
 */
public final class SectionVertexMetaBuffer {

    public static final int MAX_SLOTS = 8192;
    public static final int SLOT_BYTES = 32;
    public static final int BUFFER_BYTES = MAX_SLOTS * SLOT_BYTES;
    private static final int DIRTY_WORD_COUNT = MAX_SLOTS / 64;

    private final long[] vertAddr = new long[MAX_SLOTS];
    private final int[] firstVert = new int[MAX_SLOTS];
    private final int[] flags = new int[MAX_SLOTS];
    private final int[] secX = new int[MAX_SLOTS];
    private final int[] secY = new int[MAX_SLOTS];
    private final int[] secZ = new int[MAX_SLOTS];
    private final int[] slotAreaIndex = new int[MAX_SLOTS];
    private final int[] slotLayer = new int[MAX_SLOTS];

    private StorageBuffer[] buffers;
    private long[][] dirtyWords;
    private boolean[] needsFullSync;

    public SectionVertexMetaBuffer() {
        Arrays.fill(this.slotAreaIndex, -1);
        Arrays.fill(this.slotLayer, -1);
    }

    public void init(int framesNum) {
        cleanUp();
        if (framesNum <= 0) {
            return;
        }
        this.buffers = new StorageBuffer[framesNum];
        this.dirtyWords = new long[framesNum][DIRTY_WORD_COUNT];
        this.needsFullSync = new boolean[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.buffers[i] = new StorageBuffer(
                    "Hybrid RtSectionMeta_" + i,
                    BUFFER_BYTES,
                    MemoryTypes.HOST_MEM
            );
            long ptr = this.buffers[i].getDataPtr();
            if (ptr != 0L) {
                MemoryUtil.memSet(ptr, 0, BUFFER_BYTES);
            }
            this.needsFullSync[i] = true;
        }
    }

    public void recreateForFrames(int framesNum) {
        init(framesNum);
    }

    public void updateSlot(int slot, long vertAddr, int firstVert, int flags, int secX, int secY, int secZ) {
        updateSlotWithArea(slot, -1, -1, vertAddr, firstVert, flags, secX, secY, secZ);
    }

    public void updateSlotWithArea(
            int slot,
            int areaIndex,
            int layer,
            long vertAddr,
            int firstVert,
            int flags,
            int secX,
            int secY,
            int secZ
    ) {
        if (slot < 0 || slot >= MAX_SLOTS) {
            return;
        }
        this.vertAddr[slot] = vertAddr;
        this.firstVert[slot] = firstVert;
        this.flags[slot] = flags;
        this.secX[slot] = secX;
        this.secY[slot] = secY;
        this.secZ[slot] = secZ;
        this.slotAreaIndex[slot] = areaIndex;
        this.slotLayer[slot] = layer;
        markDirtyAllFrames(slot);
    }

    public void updateAreaBufferAddress(int areaIndex, int layer, long newVertAddr) {
        if (areaIndex < 0) {
            return;
        }
        for (int slot = 0; slot < MAX_SLOTS; slot++) {
            if (this.slotAreaIndex[slot] == areaIndex && this.slotLayer[slot] == layer) {
                this.vertAddr[slot] = newVertAddr;
                markDirtyAllFrames(slot);
            }
        }
    }

    public void updateLayerBufferAddress(int layer, long newVertAddr) {
        for (int slot = 0; slot < MAX_SLOTS; slot++) {
            if (this.slotLayer[slot] == layer) {
                this.vertAddr[slot] = newVertAddr;
                markDirtyAllFrames(slot);
            }
        }
    }

    public void clearSlot(int slot) {
        if (slot < 0 || slot >= MAX_SLOTS) {
            return;
        }
        this.vertAddr[slot] = 0L;
        this.firstVert[slot] = 0;
        this.flags[slot] = 0;
        this.secX[slot] = 0;
        this.secY[slot] = 0;
        this.secZ[slot] = 0;
        this.slotAreaIndex[slot] = -1;
        this.slotLayer[slot] = -1;
        markDirtyAllFrames(slot);
    }

    public void clearAll() {
        Arrays.fill(this.vertAddr, 0L);
        Arrays.fill(this.firstVert, 0);
        Arrays.fill(this.flags, 0);
        Arrays.fill(this.secX, 0);
        Arrays.fill(this.secY, 0);
        Arrays.fill(this.secZ, 0);
        Arrays.fill(this.slotAreaIndex, -1);
        Arrays.fill(this.slotLayer, -1);
        if (this.needsFullSync != null) {
            Arrays.fill(this.needsFullSync, true);
        }
        if (this.dirtyWords != null) {
            for (long[] words : this.dirtyWords) {
                Arrays.fill(words, 0L);
            }
        }
    }

    public void syncToFrame(int frameIndex) {
        if (this.buffers == null || frameIndex < 0 || frameIndex >= this.buffers.length) {
            return;
        }
        StorageBuffer buf = this.buffers[frameIndex];
        if (buf == null) {
            return;
        }
        long basePtr = buf.getDataPtr();
        if (basePtr == 0L) {
            return;
        }

        if (this.needsFullSync[frameIndex]) {
            for (int slot = 0; slot < MAX_SLOTS; slot++) {
                writeSlot(basePtr, slot);
            }
            this.needsFullSync[frameIndex] = false;
            Arrays.fill(this.dirtyWords[frameIndex], 0L);
            return;
        }

        long[] words = this.dirtyWords[frameIndex];
        for (int w = 0; w < DIRTY_WORD_COUNT; w++) {
            long bits = words[w];
            if (bits == 0L) {
                continue;
            }
            int baseSlot = w << 6;
            while (bits != 0L) {
                int tz = Long.numberOfTrailingZeros(bits);
                writeSlot(basePtr, baseSlot + tz);
                bits &= bits - 1L;
            }
            words[w] = 0L;
        }
    }

    public StorageBuffer getBuffer(int frameIndex) {
        if (this.buffers == null || frameIndex < 0 || frameIndex >= this.buffers.length) {
            return null;
        }
        return this.buffers[frameIndex];
    }

    public void cleanUp() {
        if (this.buffers != null) {
            for (StorageBuffer buf : this.buffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.buffers = null;
        }
        this.dirtyWords = null;
        this.needsFullSync = null;
    }

    private void markDirtyAllFrames(int slot) {
        if (this.dirtyWords == null) {
            return;
        }
        int wordIdx = slot >>> 6;
        long bit = 1L << (slot & 63);
        for (int i = 0; i < this.dirtyWords.length; i++) {
            if (!this.needsFullSync[i]) {
                this.dirtyWords[i][wordIdx] |= bit;
            }
        }
    }

    private void writeSlot(long basePtr, int slot) {
        long ptr = basePtr + (long) slot * SLOT_BYTES;
        MemoryUtil.memPutLong(ptr + 0L, this.vertAddr[slot]);
        MemoryUtil.memPutInt(ptr + 8L, this.firstVert[slot]);
        MemoryUtil.memPutInt(ptr + 12L, this.flags[slot]);
        MemoryUtil.memPutInt(ptr + 16L, this.secX[slot]);
        MemoryUtil.memPutInt(ptr + 20L, this.secY[slot]);
        MemoryUtil.memPutInt(ptr + 24L, this.secZ[slot]);
        MemoryUtil.memPutInt(ptr + 28L, 0);
    }
}
