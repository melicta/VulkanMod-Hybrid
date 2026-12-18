package net.vulkanmod.vulkan.hybrid;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Immutable CPU-side 16x16x16 voxel payload and emissive block list produced on worker
 * threads during {@code BuildTask.compile} and attached to {@code RenderSection}.
 */
public final class VoxelSectionData {

    private static final AtomicLong REVISION_GEN = new AtomicLong(1L);
    private static final int[] EMPTY_EMISSIVES = new int[0];

    public static final int VOXELS_PER_SECTION = 16 * 16 * 16;
    public static final int FULL_AABB = 0x00FFF000;

    /**
     * Packed 16x16x16 voxels indexed as {@code (y << 8) | (z << 4) | x}.
     * Format: {@code (type << 28) | ((emission & 0xF) << 24) | (rgb24 & 0x00FFFFFF)}.
     */
    public final int[] voxelData;

    /**
     * Optional 24-bit sub-voxel AABB bounds {@code (minX | minY<<4 | minZ<<8 | maxXm1<<12 | maxYm1<<16 | maxZm1<<20)}
     * for sections containing partial blocks, or {@code null} when every block is full/air.
     */
    public final int[] aabbData;

    /**
     * Compact emissive block pairs (2 ints per emissive block):
     * {@code [2*i+0] = lx | (ly << 4) | (lz << 8) | (emission << 12) | (subX << 16) | (subY << 20) | (subZ << 24) | (hasSub << 28)},
     * {@code [2*i+1] = rgb24}.
     */
    public final int[] packedEmissives;

    public final boolean nonEmpty;
    public final boolean hasColoredGlass;
    public final long revision;

    public VoxelSectionData(int[] voxelData, int[] packedEmissives, int emissiveIntCount, boolean nonEmpty) {
        this(voxelData, null, packedEmissives, emissiveIntCount, nonEmpty, false);
    }

    public VoxelSectionData(int[] voxelData, int[] aabbData, int[] packedEmissives, int emissiveIntCount, boolean nonEmpty) {
        this(voxelData, aabbData, packedEmissives, emissiveIntCount, nonEmpty, false);
    }

    public VoxelSectionData(
            int[] voxelData,
            int[] aabbData,
            int[] packedEmissives,
            int emissiveIntCount,
            boolean nonEmpty,
            boolean hasColoredGlass
    ) {
        this.voxelData = voxelData;
        this.aabbData = aabbData;
        if (emissiveIntCount > 0 && packedEmissives != null) {
            if (packedEmissives.length == emissiveIntCount) {
                this.packedEmissives = packedEmissives;
            } else {
                this.packedEmissives = new int[emissiveIntCount];
                System.arraycopy(packedEmissives, 0, this.packedEmissives, 0, emissiveIntCount);
            }
        } else {
            this.packedEmissives = EMPTY_EMISSIVES;
        }
        this.nonEmpty = nonEmpty;
        this.hasColoredGlass = hasColoredGlass;
        this.revision = REVISION_GEN.getAndIncrement();
    }

    public int emissiveCount() {
        return this.packedEmissives.length >> 1;
    }

    public static int packVoxel(int type, int emission, int rgb24) {
        return ((type & 0xF) << 28) | ((emission & 0xF) << 24) | (rgb24 & 0x00FFFFFF);
    }

    public static int packAabb24(int minX, int minY, int minZ, int maxXm1, int maxYm1, int maxZm1) {
        return (minX & 0xF)
                | ((minY & 0xF) << 4)
                | ((minZ & 0xF) << 8)
                | ((maxXm1 & 0xF) << 12)
                | ((maxYm1 & 0xF) << 16)
                | ((maxZm1 & 0xF) << 20);
    }

    public static int packEmissiveMeta(int lx, int ly, int lz, int emission) {
        return (lx & 0xF) | ((ly & 0xF) << 4) | ((lz & 0xF) << 8) | ((emission & 0xF) << 12);
    }

    public static int packEmissiveMeta(int lx, int ly, int lz, int emission, int subOffsetBits) {
        return packEmissiveMeta(lx, ly, lz, emission) | (subOffsetBits & 0x1FFF0000);
    }
}
