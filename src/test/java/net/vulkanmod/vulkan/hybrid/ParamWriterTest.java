package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtSpecularManager;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
import org.joml.Matrix4f;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ParamWriterTest {

    @Test
    void exactManagerParamBlockSizesPassAndMismatchThrows() {
        int maxBytes = Math.max(
                RainParticleManager.PARAMS_BYTES,
                Math.max(
                        AtmosphereManager.PARAMS_BYTES,
                        Math.max(
                                WeatherSimulationManager.PARAMS_BYTES,
                                Math.max(
                                        VolumetricManager.PARAMS_BYTES,
                                        Math.max(DirectLightManager.PARAMS_BYTES, GiManager.PARAMS_BYTES)
                                )
                        )
                )
        );
        ByteBuffer buf = MemoryUtil.memAlloc(maxBytes);
        try {
            long ptr = MemoryUtil.memAddress(buf);
            ParamWriter writer = new ParamWriter();
            Matrix4f id = new Matrix4f().identity();

            // DirectLightManager.PARAMS_BYTES = 448
            assertEquals(448, DirectLightManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putMat4(id)
                    .putMat4(id)
                    .putVec4(0, 1, 0, 1)
                    .putVec4(1, 1, 1, 1)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(1720, 720, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putMat4(id)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putMat4(id)
                    .putVec4(0, 0, 0, 0)
                    .finish(DirectLightManager.PARAMS_BYTES);

            // GiManager.PARAMS_BYTES = 352
            assertEquals(352, GiManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putMat4(id)
                    .putMat4(id)
                    .putMat4(id)
                    .putVec4(0, 1, 0, 1)
                    .putVec4(1, 1, 1, 1)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(1720, 720, 860, 360)
                    .putIVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .finish(GiManager.PARAMS_BYTES);

            // VolumetricManager.PARAMS_BYTES = 544
            assertEquals(544, VolumetricManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putMat4(id)
                    .putMat4(id)
                    .putMat4(id)
                    .putVec4(0, 1, 0, 1)
                    .putVec4(1, 1, 1, 1)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0.05f)
                    .putVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(1720, 720, 860, 360)
                    .putIVec4(160, 90, 64, 0)
                    .putVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(40.0f, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putMat4(id)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .finish(VolumetricManager.PARAMS_BYTES);

            // SvgfDenoiserManager.PARAMS_BYTES = 128
            assertEquals(128, SvgfDenoiserManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putIVec4(1720, 720, 860, 360)
                    .putIVec4(1, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putMat4(id)
                    .putVec4(0, 0, 0, 0)
                    .finish(SvgfDenoiserManager.PARAMS_BYTES);

            // PostProcessManager.PARAMS_BYTES = 48
            assertEquals(48, PostProcessManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putIVec4(3440, 1440, 1720, 720)
                    .putVec4(1.0f, 0.85f, 0, 0)
                    .putIVec4(1, 1, 0, 0)
                    .finish(PostProcessManager.PARAMS_BYTES);

            // RtSpecularManager.PARAMS_BYTES = 384
            assertEquals(384, RtSpecularManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putMat4(id)
                    .putMat4(id)
                    .putVec4(0, 1, 0, 1)
                    .putVec4(1, 1, 1, 1)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(1720, 720, 860, 360)
                    .putVec4(0, 0, 1, 0)
                    .putMat4(id)
                    .putIVec4(896, 384, 7, 0)
                    .putVec4(0, 0, 0, 1)
                    .finish(RtSpecularManager.PARAMS_BYTES);

            // SharcRadianceCache.PARAMS_BYTES = 256
            assertEquals(256, SharcRadianceCache.PARAMS_BYTES);
            writer.reset(ptr)
                    .putMat4(id)
                    .putMat4(id)
                    .putVec4(0, 1, 0, 1)
                    .putVec4(1, 1, 1, 1)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(1720, 720, 64, 64)
                    .finish(SharcRadianceCache.PARAMS_BYTES);

            // RainParticleManager.PARAMS_BYTES = 608
            assertEquals(608, RainParticleManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putMat4(id)
                    .putMat4(id)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0.016f)
                    .putVec4(0, 0, 0, 0.0125f)
                    .putVec4(0, 0, 0, 0.7f)
                    .putVec4(1, 0, 0, 0.05f)
                    .putVec4(0, 0, -1, 1.0f)
                    .putVec4(2, 1, 1, 0.5f)
                    .putVec4(14, 2.3f, 0.7f, 0.5f)
                    .putVec4(0, 1, 0, 0.5f)
                    .putVec4(1, 1, 1, 1)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0.5f, 0.6f, 0.7f, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 128, 1)
                    .putIVec4(1720, 720, 16384, 4096)
                    .putIVec4(0, 1, 1, 255)
                    .putMat4(id)
                    .putVec4(0, 0, 0, 1)
                    .putVec4(0, 0, 0, 0)
                    .putMat4(id)
                    .putVec4(3440, 1440, 0, 0)
                    .putVec4(0, 0, 0, 40.0f)
                    .finish(RainParticleManager.PARAMS_BYTES);

            // AtmosphereManager.PARAMS_BYTES = 512
            assertEquals(512, AtmosphereManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putMat4(id)
                    .putMat4(id)
                    .putMat4(id)
                    .putMat4(id)
                    .putVec4(0, 1, 0, 1)
                    .putVec4(0, -1, 0, 0)
                    .putVec4(1, 0, 0, 0.025f)
                    .putVec4(0, 0, 1, 0.0175f)
                    .putVec4(0, 1, 0, 0.5f)
                    .putVec4(1, 1, 1, 1)
                    .putVec4(0, 0, 0, 0.04f)
                    .putVec4(0, 64, 0, 0)
                    .putVec4(0.14f, 0.22f, 0.09f, 0.2f)
                    .putVec4(0, 0, 0.36f, 0)
                    .putVec4(0, 0, 1536, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putVec4(0, 0, 0, 0)
                    .putIVec4(0, 0, 0, 32)
                    .finish(AtmosphereManager.PARAMS_BYTES);

            // WeatherSimulationManager.PARAMS_BYTES = 256
            assertEquals(256, WeatherSimulationManager.PARAMS_BYTES);
            writer.reset(ptr)
                    .putVec4(0, 0.016f, 0, 0)              // simTimeAndDt
                    .putVec4(0, 6_360_010.0f, 0, 10.0f)    // camCloudPosAndScale
                    .putVec4(25.0f, 0, 25.0f, 0)           // windL0AndL1XZ
                    .putVec4(40.0f, 0, 20.0f, 0)           // windL2AndCongestusXZ
                    .putVec4(0, 0, 0, 0)                   // advectL0AndL1XZ
                    .putVec4(0, 0, 0, 0)                   // advectL2AndCongestusXZ
                    .putVec4(0.55f, 0.45f, 0.40f, 1.0f)    // weatherAxesAndDay
                    .putVec4(0.25f, 0.55f, 0.0f, 0.001f)   // l0CoverageAndBlend
                    .putVec4(0.33f, 0.40f, 3.0f, 12.0f)    // l0DetailAndSharp
                    .putVec4(0.08f, 0.08f, 0.0f, 0.5f)     // l0OpticsAndShadow
                    .putVec4(0, 0, 0, 0)                   // l1Params
                    .putVec4(0, 0, 0, 0.36f)               // highCloudAmounts
                    .putVec4(0, 0, 0, 64.0f)               // windBaseAndStorm
                    .putVec4(6_361_200.0f, 1200.0f, 6_363_200.0f, 480.0f) // layerRadiiM
                    .putVec4(6_360_400.0f, 12800.0f, 6_366_000.0f, 1500.0f) // highRadiiM
                    .putIVec4(1, 0, 512, 0)                // weatherFlagsAndFrame
                    .finish(WeatherSimulationManager.PARAMS_BYTES);

            assertThrows(IllegalStateException.class, () -> writer.finish(PostProcessManager.PARAMS_BYTES + 4));
            assertThrows(IllegalStateException.class, () -> writer.finish(PostProcessManager.PARAMS_BYTES - 4));
        } finally {
            MemoryUtil.memFree(buf);
        }
    }

    @Test
    void sequentialWritesAndPadToProduceExpectedNativeBytes() {
        ByteBuffer buf = MemoryUtil.memAlloc(128);
        try {
            MemoryUtil.memSet(MemoryUtil.memAddress(buf), 0xAB, 128);
            long ptr = MemoryUtil.memAddress(buf);
            ParamWriter writer = new ParamWriter();

            writer.reset(ptr)
                    .putMat4(null)
                    .putVec4(1.5f, -2.5f, 3.0f, 4.25f)
                    .putIVec4(10, -20, 30, 40)
                    .putFloat(6.5f)
                    .putInt(99)
                    .padTo(128)
                    .finish(128);

            // Identity matrix written for null mat4
            assertEquals(1.0f, MemoryUtil.memGetFloat(ptr));
            assertEquals(0.0f, MemoryUtil.memGetFloat(ptr + 4));
            assertEquals(1.0f, MemoryUtil.memGetFloat(ptr + 20));
            assertEquals(1.0f, MemoryUtil.memGetFloat(ptr + 40));
            assertEquals(1.0f, MemoryUtil.memGetFloat(ptr + 60));

            // vec4 at offset 64
            assertEquals(1.5f, MemoryUtil.memGetFloat(ptr + 64));
            assertEquals(-2.5f, MemoryUtil.memGetFloat(ptr + 68));
            assertEquals(3.0f, MemoryUtil.memGetFloat(ptr + 72));
            assertEquals(4.25f, MemoryUtil.memGetFloat(ptr + 76));

            // ivec4 at offset 80
            assertEquals(10, MemoryUtil.memGetInt(ptr + 80));
            assertEquals(-20, MemoryUtil.memGetInt(ptr + 84));
            assertEquals(30, MemoryUtil.memGetInt(ptr + 88));
            assertEquals(40, MemoryUtil.memGetInt(ptr + 92));

            // scalar float & int at offsets 96, 100
            assertEquals(6.5f, MemoryUtil.memGetFloat(ptr + 96));
            assertEquals(99, MemoryUtil.memGetInt(ptr + 100));

            // padTo must zero-fill [104, 128)
            for (int off = 104; off < 128; off++) {
                assertEquals((byte) 0, MemoryUtil.memGetByte(ptr + off), "padding byte at offset " + off);
            }

            assertThrows(IllegalArgumentException.class, () -> writer.padTo(64));
            assertThrows(IllegalArgumentException.class, () -> writer.reset(0L));
        } finally {
            MemoryUtil.memFree(buf);
        }
    }
}
