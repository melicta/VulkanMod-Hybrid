package net.vulkanmod.vulkan.hybrid;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HybridConfigTest {

    @Test
    void computeRenderDimensionsAtHalfScale() {
        float prev = HybridConfig.RENDER_SCALE;
        try {
            HybridConfig.RENDER_SCALE = 0.5f;
            assertEquals(1720, HybridConfig.computeRenderWidth(3440));
            assertEquals(720, HybridConfig.computeRenderHeight(1440));
            assertEquals(960, HybridConfig.computeRenderWidth(1920));
            assertEquals(540, HybridConfig.computeRenderHeight(1080));
        } finally {
            HybridConfig.RENDER_SCALE = prev;
        }
    }

    @Test
    void computeRenderDimensionsRoundEvenForOddDisplaySizes() {
        float prev = HybridConfig.RENDER_SCALE;
        try {
            HybridConfig.RENDER_SCALE = 0.5f;
            int oddW = HybridConfig.computeRenderWidth(3441);
            int oddH = HybridConfig.computeRenderHeight(1441);
            assertEquals(0, oddW % 2, "render width must be even");
            assertEquals(0, oddH % 2, "render height must be even");
            assertEquals(1720, oddW);
            assertEquals(720, oddH);

            HybridConfig.RENDER_SCALE = 0.75f;
            int w75 = HybridConfig.computeRenderWidth(1921);
            int h75 = HybridConfig.computeRenderHeight(1081);
            assertEquals(0, w75 % 2, "render width must be even");
            assertEquals(0, h75 % 2, "render height must be even");
            assertEquals(1440, w75);
            assertEquals(810, h75);
        } finally {
            HybridConfig.RENDER_SCALE = prev;
        }
    }

    @Test
    void computeRenderDimensionsClampToValidEvenBounds() {
        float prev = HybridConfig.RENDER_SCALE;
        try {
            HybridConfig.RENDER_SCALE = 0.0f;
            assertEquals(2, HybridConfig.computeRenderWidth(1920));
            assertEquals(2, HybridConfig.computeRenderHeight(1080));
            assertEquals(2, HybridConfig.computeRenderWidth(1));
            assertEquals(2, HybridConfig.computeRenderHeight(0));
            assertEquals(2, HybridConfig.computeRenderWidth(-50));

            HybridConfig.RENDER_SCALE = 2.5f;
            assertEquals(1920, HybridConfig.computeRenderWidth(1921));
            assertEquals(1080, HybridConfig.computeRenderHeight(1081));

            HybridConfig.RENDER_SCALE = 1.0f;
            assertEquals(3440, HybridConfig.computeRenderWidth(3440));
            assertEquals(1440, HybridConfig.computeRenderHeight(1440));
            assertEquals(2, HybridConfig.computeRenderWidth(3));
            assertTrue(HybridConfig.computeRenderWidth(3) <= 3);
        } finally {
            HybridConfig.RENDER_SCALE = prev;
        }
    }

    @Test
    void debugViewParseHandlesAllValuesAndFallbacks() {
        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse(null));
        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse(""));
        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse("   "));
        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse("unknown"));

        assertEquals(HybridConfig.DebugView.LIT, HybridConfig.DebugView.parse("lit"));
        assertEquals(HybridConfig.DebugView.QUAD, HybridConfig.DebugView.parse("QUAD"));
        assertEquals(HybridConfig.DebugView.ALBEDO, HybridConfig.DebugView.parse("  albedo "));
        assertEquals(HybridConfig.DebugView.NORMAL, HybridConfig.DebugView.parse("Normal"));
        assertEquals(HybridConfig.DebugView.MOTION, HybridConfig.DebugView.parse("motion"));
        assertEquals(HybridConfig.DebugView.EMISSIVE, HybridConfig.DebugView.parse("emissive"));
        assertEquals(HybridConfig.DebugView.SHADOW, HybridConfig.DebugView.parse("shadow"));
        assertEquals(HybridConfig.DebugView.VOXEL, HybridConfig.DebugView.parse("voxel"));
        assertEquals(HybridConfig.DebugView.GI, HybridConfig.DebugView.parse("GI"));
        assertEquals(HybridConfig.DebugView.SUN, HybridConfig.DebugView.parse("sun"));
    }

    @Test
    void upscalerModeParseHandlesAliasesAndFallbacks() {
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse(null));
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse(""));
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse("   "));
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse("unknown"));
        assertEquals(HybridConfig.UpscalerMode.FSR3, HybridConfig.UpscalerMode.parse("FSR3"));

        assertEquals(HybridConfig.UpscalerMode.DLSS, HybridConfig.UpscalerMode.parse("dlss"));
        assertEquals(HybridConfig.UpscalerMode.DLSS, HybridConfig.UpscalerMode.parse("  DLSS3 "));

        assertEquals(HybridConfig.UpscalerMode.NONE, HybridConfig.UpscalerMode.parse("none"));
        assertEquals(HybridConfig.UpscalerMode.NONE, HybridConfig.UpscalerMode.parse("off"));
        assertEquals(HybridConfig.UpscalerMode.NONE, HybridConfig.UpscalerMode.parse("BILINEAR"));
    }
}
