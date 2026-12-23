package net.vulkanmod.vulkan.hybrid.rt;

import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.longs.LongArrayList;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.chunk.buffer.UploadManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.util.Arrays;

import static org.lwjgl.vulkan.KHRAccelerationStructure.VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
import static org.lwjgl.vulkan.VK12.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

/**
 * Compact GPU vertex store containing only stained/tinted glass quads
 * ({@link HybridConfig#MAT_STAINED_GLASS}) extracted from translucent section uploads.
 */
public final class ColoredGlassBlasBuffer {

    public static final int INITIAL_CAPACITY_BYTES = 4 * 1024 * 1024;
    public static final int QUAD_BYTES = RtBufferUtil.TERRAIN_VERTEX_STRIDE * 4;
    private static final int INITIAL_SCRATCH_BYTES = 64 * 1024;
    private static final int INITIAL_FREE_BLOCKS = 256;

    private static final int BUFFER_USAGE =
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    public record Entry(long bufferId, long deviceAddress, int byteOffset, int vertexCount) {}

    private final Long2ObjectOpenHashMap<Entry> entries = new Long2ObjectOpenHashMap<>();
    private final LongArrayList tempRemoveKeys = new LongArrayList();

    private Buffer gpuBuffer;
    private int capacityBytes = 0;
    private boolean concurrentSharing = false;
    private boolean alive = false;
    private int epoch = 0;

    private int[] freeOffsets = new int[INITIAL_FREE_BLOCKS];
    private int[] freeSizes = new int[INITIAL_FREE_BLOCKS];
    private int freeCount = 0;

    private ByteBuffer scratch;
    private long scratchAddr = 0L;

    public static long packSectionKey(int areaIndex, int inAreaIndex) {
        return (((long) areaIndex) << 16) | (inAreaIndex & 0xFFFFL);
    }

    public void init(boolean concurrentSharing) {
        cleanUp();
        this.concurrentSharing = concurrentSharing;
        this.capacityBytes = INITIAL_CAPACITY_BYTES;
        this.gpuBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtColoredGlassVB",
                this.capacityBytes,
                BUFFER_USAGE,
                MemoryTypes.GPU_MEM,
                concurrentSharing
        );
        this.freeOffsets[0] = 0;
        this.freeSizes[0] = this.capacityBytes;
        this.freeCount = 1;
        this.scratch = MemoryUtil.memAlloc(INITIAL_SCRATCH_BYTES);
        this.scratchAddr = MemoryUtil.memAddress(this.scratch);
        this.alive = true;
        this.epoch++;
    }

    public boolean hasAnyGlass() {
        return !this.entries.isEmpty();
    }

    public long getCurrentDeviceAddress() {
        return this.gpuBuffer != null ? this.gpuBuffer.getDeviceAddress() : 0L;
    }

    public long getCurrentBufferSize() {
        return this.gpuBuffer != null ? this.gpuBuffer.getBufferSize() : 0L;
    }

    public Entry getEntry(long sectionKey) {
        return this.entries.get(sectionKey);
    }

    /**
     * Extracts {@code MAT_STAINED_GLASS} quads from {@code uploadBuffer} and uploads them.
     * Removes any prior entry for the section if no colored-glass quads remain.
     *
     * @return the updated {@link Entry}, or {@code null} if this section has no colored glass
     */
    public Entry uploadSection(int areaIndex, int inAreaIndex, UploadBuffer uploadBuffer) {
        long key = packSectionKey(areaIndex, inAreaIndex);
        if (!this.alive || this.gpuBuffer == null || uploadBuffer == null) {
            removeSection(key);
            return null;
        }

        ByteBuffer[] vertexBuffers = uploadBuffer.getVertexBuffers();
        if (vertexBuffers == null) {
            removeSection(key);
            return null;
        }

        int extractedBytes = extractGlassQuads(vertexBuffers);
        if (extractedBytes <= 0) {
            removeSection(key);
            return null;
        }

        Entry oldEntry = this.entries.remove(key);
        if (oldEntry != null) {
            deferFreeSlice(oldEntry.byteOffset, oldEntry.vertexCount * RtBufferUtil.TERRAIN_VERTEX_STRIDE);
        }

        int alignedSize = (int) RtBufferUtil.alignUp(extractedBytes, QUAD_BYTES);
        int dstOffset = allocSlice(alignedSize);
        if (dstOffset < 0) {
            growBuffer(Math.max(this.capacityBytes * 2, this.capacityBytes + alignedSize));
            dstOffset = allocSlice(alignedSize);
            if (dstOffset < 0) {
                return null;
            }
        }

        this.scratch.position(0).limit(extractedBytes);
        UploadManager.INSTANCE.recordUpload(this.gpuBuffer, dstOffset, extractedBytes, this.scratch);

        int vertexCount = extractedBytes / RtBufferUtil.TERRAIN_VERTEX_STRIDE;
        Entry entry = new Entry(this.gpuBuffer.getId(), this.gpuBuffer.getDeviceAddress(), dstOffset, vertexCount);
        this.entries.put(key, entry);
        return entry;
    }

    public void removeSection(long sectionKey) {
        Entry oldEntry = this.entries.remove(sectionKey);
        if (oldEntry != null && this.alive) {
            deferFreeSlice(oldEntry.byteOffset, oldEntry.vertexCount * RtBufferUtil.TERRAIN_VERTEX_STRIDE);
        }
    }

    public void removeArea(int areaIndex) {
        if (this.entries.isEmpty()) {
            return;
        }
        this.tempRemoveKeys.clear();
        for (Long2ObjectMap.Entry<Entry> e : this.entries.long2ObjectEntrySet()) {
            long key = e.getLongKey();
            if ((int) (key >>> 16) == areaIndex) {
                this.tempRemoveKeys.add(key);
            }
        }
        for (int i = 0; i < this.tempRemoveKeys.size(); i++) {
            removeSection(this.tempRemoveKeys.getLong(i));
        }
        this.tempRemoveKeys.clear();
    }

    public void clear() {
        this.entries.clear();
        this.epoch++;
        if (this.alive && this.capacityBytes > 0) {
            this.freeOffsets[0] = 0;
            this.freeSizes[0] = this.capacityBytes;
            this.freeCount = 1;
        } else {
            this.freeCount = 0;
        }
    }

    public void cleanUp() {
        this.alive = false;
        this.epoch++;
        this.entries.clear();
        this.freeCount = 0;
        this.capacityBytes = 0;
        if (this.gpuBuffer != null) {
            this.gpuBuffer.scheduleFree();
            this.gpuBuffer = null;
        }
        if (this.scratch != null) {
            MemoryUtil.memFree(this.scratch);
            this.scratch = null;
            this.scratchAddr = 0L;
        }
    }

    private int extractGlassQuads(ByteBuffer[] vertexBuffers) {
        int outBytes = 0;
        for (ByteBuffer bb : vertexBuffers) {
            if (bb == null || !bb.isDirect()) {
                continue;
            }
            int remaining = bb.remaining();
            int quadCount = remaining / QUAD_BYTES;
            if (quadCount <= 0) {
                continue;
            }
            long srcBase = MemoryUtil.memAddress(bb);
            for (int q = 0; q < quadCount; q++) {
                long qPtr = srcBase + (long) q * QUAD_BYTES;
                int packedAttr = MemoryUtil.memGetInt(qPtr + 16L);
                int matId = (packedAttr >>> 24) & 0xF;
                if (matId != HybridConfig.MAT_STAINED_GLASS) {
                    continue;
                }
                ensureScratchCapacity(outBytes + QUAD_BYTES);
                MemoryUtil.memCopy(qPtr, this.scratchAddr + outBytes, QUAD_BYTES);
                outBytes += QUAD_BYTES;
            }
        }
        return outBytes;
    }

    private void ensureScratchCapacity(int neededBytes) {
        if (this.scratch != null && this.scratch.capacity() >= neededBytes) {
            return;
        }
        int newCap = Math.max(INITIAL_SCRATCH_BYTES, this.scratch != null ? this.scratch.capacity() * 2 : INITIAL_SCRATCH_BYTES);
        while (newCap < neededBytes) {
            newCap *= 2;
        }
        ByteBuffer newScratch = MemoryUtil.memAlloc(newCap);
        if (this.scratch != null) {
            this.scratch.position(0).limit(this.scratch.capacity());
            MemoryUtil.memCopy(this.scratchAddr, MemoryUtil.memAddress(newScratch), this.scratch.capacity());
            MemoryUtil.memFree(this.scratch);
        }
        this.scratch = newScratch;
        this.scratchAddr = MemoryUtil.memAddress(newScratch);
    }

    private void growBuffer(int newCapacity) {
        int oldCapacity = this.capacityBytes;
        int alignedNewCap = (int) RtBufferUtil.alignUp(newCapacity, QUAD_BYTES);
        Buffer oldBuffer = this.gpuBuffer;
        Buffer newBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtColoredGlassVB",
                alignedNewCap,
                BUFFER_USAGE,
                MemoryTypes.GPU_MEM,
                this.concurrentSharing
        );

        if (oldBuffer != null && oldCapacity > 0) {
            UploadManager.INSTANCE.copyBuffer(oldBuffer, 0, newBuffer, 0, oldCapacity);
            oldBuffer.scheduleFree();
        }

        this.gpuBuffer = newBuffer;
        this.capacityBytes = alignedNewCap;
        freeSliceNow(oldCapacity, alignedNewCap - oldCapacity);

        long newBufId = newBuffer.getId();
        long newDevAddr = newBuffer.getDeviceAddress();
        for (Long2ObjectMap.Entry<Entry> e : this.entries.long2ObjectEntrySet()) {
            Entry prev = e.getValue();
            e.setValue(new Entry(newBufId, newDevAddr, prev.byteOffset, prev.vertexCount));
        }
    }

    private void deferFreeSlice(int offset, int size) {
        int alignedSize = (int) RtBufferUtil.alignUp(size, QUAD_BYTES);
        if (alignedSize <= 0) {
            return;
        }
        int expectedEpoch = this.epoch;
        MemoryManager.getInstance().addFrameOp(() -> {
            if (this.alive && this.epoch == expectedEpoch) {
                freeSliceNow(offset, alignedSize);
            }
        });
    }

    private int allocSlice(int size) {
        for (int i = 0; i < this.freeCount; i++) {
            int blockSize = this.freeSizes[i];
            if (blockSize >= size) {
                int offset = this.freeOffsets[i];
                if (blockSize == size) {
                    int remaining = this.freeCount - i - 1;
                    if (remaining > 0) {
                        System.arraycopy(this.freeOffsets, i + 1, this.freeOffsets, i, remaining);
                        System.arraycopy(this.freeSizes, i + 1, this.freeSizes, i, remaining);
                    }
                    this.freeCount--;
                } else {
                    this.freeOffsets[i] = offset + size;
                    this.freeSizes[i] = blockSize - size;
                }
                return offset;
            }
        }
        return -1;
    }

    private void freeSliceNow(int offset, int size) {
        if (size <= 0) {
            return;
        }
        int insertIdx = 0;
        while (insertIdx < this.freeCount && this.freeOffsets[insertIdx] < offset) {
            insertIdx++;
        }

        boolean mergedPrev = false;
        if (insertIdx > 0 && this.freeOffsets[insertIdx - 1] + this.freeSizes[insertIdx - 1] == offset) {
            this.freeSizes[insertIdx - 1] += size;
            mergedPrev = true;
        }

        boolean mergedNext = false;
        if (insertIdx < this.freeCount && offset + size == this.freeOffsets[insertIdx]) {
            if (mergedPrev) {
                this.freeSizes[insertIdx - 1] += this.freeSizes[insertIdx];
                int remaining = this.freeCount - insertIdx - 1;
                if (remaining > 0) {
                    System.arraycopy(this.freeOffsets, insertIdx + 1, this.freeOffsets, insertIdx, remaining);
                    System.arraycopy(this.freeSizes, insertIdx + 1, this.freeSizes, insertIdx, remaining);
                }
                this.freeCount--;
            } else {
                this.freeOffsets[insertIdx] = offset;
                this.freeSizes[insertIdx] += size;
            }
            mergedNext = true;
        }

        if (!mergedPrev && !mergedNext) {
            if (this.freeCount == this.freeOffsets.length) {
                this.freeOffsets = Arrays.copyOf(this.freeOffsets, this.freeOffsets.length * 2);
                this.freeSizes = Arrays.copyOf(this.freeSizes, this.freeSizes.length * 2);
            }
            int remaining = this.freeCount - insertIdx;
            if (remaining > 0) {
                System.arraycopy(this.freeOffsets, insertIdx, this.freeOffsets, insertIdx + 1, remaining);
                System.arraycopy(this.freeSizes, insertIdx, this.freeSizes, insertIdx + 1, remaining);
            }
            this.freeOffsets[insertIdx] = offset;
            this.freeSizes[insertIdx] = size;
            this.freeCount++;
        }
    }
}
