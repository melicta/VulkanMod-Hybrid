package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.hybrid.rt.RtBufferUtil;
import net.vulkanmod.vulkan.hybrid.rt.RtCapabilities;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RtTransformMathTest {

    @Test
    void snormSectionPositionRoundtripIsExactWithinHalfQuantizationStep() {
        float[] samples = {0.0f, 0.0625f, 0.5f, 1.0f, 4.0f, 8.0f, 12.25f, 16.0f, 19.5f, -3.5f};
        for (float pos : samples) {
            short encoded = RtBufferUtil.encodeSectionPosition(pos);
            assertTrue(encoded > Short.MIN_VALUE, "Encoded coordinate must not clamp to -32768 for pos=" + pos);
            float decoded = RtBufferUtil.snormToSectionLocal(encoded);
            assertEquals(pos, decoded, 1.0f / 2048.0f + 1e-4f, "SNORM roundtrip mismatch for pos=" + pos);
        }
    }

    @Test
    void snormPositionScaleMatchesSpecification() {
        assertEquals(32767.0f / 2048.0f, RtBufferUtil.SNORM_POSITION_SCALE, 1e-7f);
        assertEquals(4.0f, RtBufferUtil.SECTION_POS_OFFSET, 1e-7f);
        assertEquals(20, RtBufferUtil.TERRAIN_VERTEX_STRIDE);
    }

    @Test
    void alignUpHandlesPowerOfTwoAndEdgeCases() {
        assertEquals(0L, RtBufferUtil.alignUp(0L, 256L));
        assertEquals(256L, RtBufferUtil.alignUp(1L, 256L));
        assertEquals(256L, RtBufferUtil.alignUp(256L, 256L));
        assertEquals(512L, RtBufferUtil.alignUp(257L, 256L));
        assertEquals(13L, RtBufferUtil.alignUp(13L, 1L));
        assertEquals(13L, RtBufferUtil.alignUp(13L, 0L));
    }

    @Test
    void hardwareOmmPolicyDisablesSoftwareEmulationOnTuringAndAmpere() {
        final int nvidia = 0x10DE;
        final int amd = 0x1002;

        // Turing & Ampere: software OMM emulation must default OFF.
        assertFalse(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA GeForce RTX 2070 SUPER", true));
        assertFalse(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA GeForce RTX 2080 Ti", true));
        assertFalse(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA GeForce RTX 3080", true));
        assertFalse(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA RTX A4000", true));
        assertFalse(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA TITAN RTX", true));

        // Ada & Blackwell: hardware OMM engine preferred when extension is supported.
        assertTrue(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA GeForce RTX 4070", true));
        assertTrue(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA GeForce RTX 4090", true));
        assertTrue(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA GeForce RTX 5080", true));
        assertTrue(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA RTX 6000 Ada Generation", true));

        // Never preferred when extension itself is unsupported.
        assertFalse(RtCapabilities.detectHardwareOmmPreferred(nvidia, "NVIDIA GeForce RTX 4090", false));

        // Conservative default OFF for AMD until explicitly overridden.
        assertFalse(RtCapabilities.detectHardwareOmmPreferred(amd, "AMD Radeon RX 7900 XTX", true));
    }
}
