package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.GpuPassProfiler;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class GpuPassProfilerMathTest {

    @Test
    void maskFor36And64BitsMatchesExpectedBitWidths() {
        long mask36 = GpuPassProfiler.timestampValidMask(36);
        assertEquals(0x0000_000F_FFFF_FFFFL, mask36);

        long mask64 = GpuPassProfiler.timestampValidMask(64);
        assertEquals(-1L, mask64);
    }

    @Test
    void deltaHandlesNormalAndWrapAroundFor36BitMask() {
        long mask36 = GpuPassProfiler.timestampValidMask(36);

        // Normal forward delta
        assertEquals(250_000L, GpuPassProfiler.computeTimestampDelta(1_000L, 251_000L, mask36));

        // Wrap across the 36-bit boundary: (2^36 - 10) -> 15 == 25 ticks
        long startNearMax = mask36 - 9L;
        long endAfterWrap = 15L;
        assertEquals(25L, GpuPassProfiler.computeTimestampDelta(startNearMax, endAfterWrap, mask36));

        // Dirty upper bits beyond bit 35 must be masked out cleanly
        long dirtyStart = startNearMax | 0xFFFF_FFF0_0000_0000L;
        long dirtyEnd = endAfterWrap | 0x1234_5670_0000_0000L;
        assertEquals(25L, GpuPassProfiler.computeTimestampDelta(dirtyStart, dirtyEnd, mask36));

        // Identical timestamps produce zero
        assertEquals(0L, GpuPassProfiler.computeTimestampDelta(startNearMax, startNearMax, mask36));
    }

    @Test
    void deltaHandlesNormalAndWrapAroundFor64BitMask() {
        long mask64 = GpuPassProfiler.timestampValidMask(64);

        // Normal forward delta
        assertEquals(500_000L, GpuPassProfiler.computeTimestampDelta(10_000L, 510_000L, mask64));

        // Wrap across unsigned 64-bit boundary: 0xFFFFFFFFFFFFFFF6 -> 15 == 25 ticks
        long startNearUnsignedMax = -10L;
        long endAfterUnsignedWrap = 15L;
        assertEquals(25L, GpuPassProfiler.computeTimestampDelta(startNearUnsignedMax, endAfterUnsignedWrap, mask64));

        // Cross signed Long.MAX_VALUE -> Long.MIN_VALUE boundary: 10 ticks
        assertEquals(10L, GpuPassProfiler.computeTimestampDelta(Long.MAX_VALUE - 5L, Long.MIN_VALUE + 4L, mask64));

        // Identical timestamps produce zero
        assertEquals(0L, GpuPassProfiler.computeTimestampDelta(Long.MAX_VALUE, Long.MAX_VALUE, mask64));
    }
}
