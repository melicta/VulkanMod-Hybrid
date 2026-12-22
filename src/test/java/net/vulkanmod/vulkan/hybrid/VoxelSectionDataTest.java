package net.vulkanmod.vulkan.hybrid;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VoxelSectionDataTest {

    @Test
    void partialOctantTypeMatchesHybridConfigAndEqualsEight() {
        assertEquals(8, HybridConfig.VOXEL_TYPE_PARTIAL_OCTANT);
        assertEquals(HybridConfig.VOXEL_TYPE_PARTIAL_OCTANT, VoxelSectionData.VOXEL_TYPE_PARTIAL_OCTANT);
    }

    @Test
    void packVoxelPacksNonOverlappingFields() {
        int packed = VoxelSectionData.packVoxel(0xA, 0xD, 0x123456);
        assertEquals(0xA, (packed >>> 28) & 0xF);
        assertEquals(0xD, (packed >>> 24) & 0xF);
        assertEquals(0x123456, packed & 0x00FFFFFF);

        // Overflowing inputs must be masked cleanly without bleeding into neighboring fields.
        int masked = VoxelSectionData.packVoxel(0xFF, 0xFF, 0xFFABCDEF);
        assertEquals(0xF, (masked >>> 28) & 0xF);
        assertEquals(0xF, (masked >>> 24) & 0xF);
        assertEquals(0xABCDEF, masked & 0x00FFFFFF);

        // Partial octant type 8 with zero emission and 8-bit octant mask in low byte.
        int octant = VoxelSectionData.packVoxel(VoxelSectionData.VOXEL_TYPE_PARTIAL_OCTANT, 0, 0x5A);
        assertEquals(8, (octant >>> 28) & 0xF);
        assertEquals(0, (octant >>> 24) & 0xF);
        assertEquals(0x5A, octant & 0x00FFFFFF);
    }

    @Test
    void packAabb24MatchesFullAabbAndWaterBit() {
        assertEquals(0x00FFF000, VoxelSectionData.FULL_AABB);
        assertEquals(VoxelSectionData.FULL_AABB, VoxelSectionData.packAabb24(0, 0, 0, 15, 15, 15));

        int aabb = VoxelSectionData.packAabb24(1, 2, 3, 12, 13, 14);
        assertEquals(1, aabb & 0xF);
        assertEquals(2, (aabb >>> 4) & 0xF);
        assertEquals(3, (aabb >>> 8) & 0xF);
        assertEquals(12, (aabb >>> 12) & 0xF);
        assertEquals(13, (aabb >>> 16) & 0xF);
        assertEquals(14, (aabb >>> 20) & 0xF);
        assertEquals(0, aabb >>> 24, "packAabb24 must fit strictly in 24 bits");

        // Waterlogged/water marker encodes bit 0 on top of FULL_AABB without altering upper bounds.
        int waterAabb = VoxelSectionData.FULL_AABB | 1;
        assertNotEquals(VoxelSectionData.FULL_AABB, waterAabb);
        assertEquals(1, waterAabb & 0x1);
        assertEquals(VoxelSectionData.FULL_AABB, waterAabb & ~1);
    }

    @Test
    void packEmissiveMetaPacksPositionEmissionAndSubOffsetWithoutOverlap() {
        int base = VoxelSectionData.packEmissiveMeta(3, 7, 11, 14);
        assertEquals(3, base & 0xF);
        assertEquals(7, (base >>> 4) & 0xF);
        assertEquals(11, (base >>> 8) & 0xF);
        assertEquals(14, (base >>> 12) & 0xF);
        assertEquals(0, base >>> 16);

        int subBits = (5 << 16) | (6 << 20) | (7 << 24) | (1 << 28);
        // Include stray bits outside 0x1FFF0000 to verify masking preserves lower fields and top bits.
        int withSub = VoxelSectionData.packEmissiveMeta(3, 7, 11, 14, subBits | 0xE000FFFF);
        assertEquals(3, withSub & 0xF);
        assertEquals(7, (withSub >>> 4) & 0xF);
        assertEquals(11, (withSub >>> 8) & 0xF);
        assertEquals(14, (withSub >>> 12) & 0xF);
        assertEquals(5, (withSub >>> 16) & 0xF);
        assertEquals(6, (withSub >>> 20) & 0xF);
        assertEquals(7, (withSub >>> 24) & 0xF);
        assertEquals(1, (withSub >>> 28) & 0x1);
        assertEquals(0, withSub >>> 29);
    }

    @Test
    void packAndUnpackFogParamsRoundTripAndClamp() {
        assertEquals(0, VoxelSectionData.packFogParams(0.0f, 0.0f));
        assertEquals(0.0f, VoxelSectionData.unpackFogStrength(0), 1e-6f);
        assertEquals(0.0f, VoxelSectionData.unpackFogRadius(0), 1e-6f);

        int packed = VoxelSectionData.packFogParams(0.75f, 6.5f);
        assertEquals(0.75f, VoxelSectionData.unpackFogStrength(packed), 1.5f / 255.0f);
        assertEquals(6.5f, VoxelSectionData.unpackFogRadius(packed), 1e-6f);
        assertEquals(0, packed >>> 16, "fogParams must fit strictly in low 16 bits");

        // Negative values clamp to 0; oversized values clamp to max representable.
        int clampedLow = VoxelSectionData.packFogParams(-2.0f, -5.0f);
        assertEquals(0, clampedLow);

        int clampedHigh = VoxelSectionData.packFogParams(10.0f, 500.0f);
        assertEquals(0xFF, clampedHigh & 0xFF);
        assertEquals(0xFF, (clampedHigh >>> 8) & 0xFF);
        assertEquals(1.5f, VoxelSectionData.unpackFogStrength(clampedHigh), 1e-5f);
        assertEquals(127.5f, VoxelSectionData.unpackFogRadius(clampedHigh), 1e-5f);
        assertTrue(VoxelSectionData.unpackFogStrength(clampedHigh) <= 1.5f + 1e-6f);
    }
}
