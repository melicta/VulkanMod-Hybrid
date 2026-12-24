package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtSpecularManager;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ShaderContractTest {

    private static final Path HYBRID_SHADERS_DIR = Path.of("src/main/resources/assets/vulkanmod/shaders/hybrid");
    private static final Path HYBRID_INCLUDES_DIR = Path.of("src/main/resources/assets/vulkanmod/shaders/include/hybrid");
    private static final Path PARAMS_GLSL = HYBRID_INCLUDES_DIR.resolve("params.glsl");

    private static final Pattern INCLUDE_PATTERN = Pattern.compile("(?m)^\\s*#include\\s+\"([^\"]+)\"");
    private static final Pattern FIELD_PATTERN = Pattern.compile("\\b(mat4|vec4|ivec4|uvec4|float|int|uint)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*;");

    @Test
    void allHybridIncludesResolveViaSpirvCompilerClasspath() throws IOException {
        int checkedIncludes = 0;

        try (Stream<Path> shaderFiles = listMatching(HYBRID_SHADERS_DIR, ".comp", ".vsh", ".fsh");
             Stream<Path> includeFiles = listMatching(HYBRID_INCLUDES_DIR, ".glsl")) {
            List<Path> allFiles = Stream.concat(shaderFiles, includeFiles).toList();
            assertFalse(allFiles.isEmpty(), "Expected hybrid shader/include files to exist");

            for (Path file : allFiles) {
                String src = Files.readString(file);
                Matcher m = INCLUDE_PATTERN.matcher(src);
                while (m.find()) {
                    String target = m.group(1);
                    String resourcePath = "/assets/vulkanmod/shaders/include/" + target;
                    try (InputStream in = SpirvCompiler.class.getResourceAsStream(resourcePath)) {
                        assertNotNull(
                                in,
                                () -> "Missing classpath include " + resourcePath + " referenced by " + file
                        );
                    }
                    checkedIncludes++;
                }
            }
        }

        assertTrue(checkedIncludes > 0, "Expected at least one #include directive in hybrid shaders");
    }

    @Test
    void deadShadersDoNotExist() {
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("step1_test.comp")), "step1_test.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("tonemap.comp")), "tonemap.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("weather_sim.comp")), "weather_sim.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("cloud_macro_update.comp")), "cloud_macro_update.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("cloud_shadow_bsm.comp")), "cloud_shadow_bsm.comp must remain deleted");
    }

    @Test
    void allHybridShadersCompileToValidSpirv() throws IOException {
        int compiled = 0;
        try (Stream<Path> shaderFiles = listMatching(HYBRID_SHADERS_DIR, ".comp", ".vsh", ".fsh")) {
            List<Path> sorted = shaderFiles.sorted().toList();
            assertFalse(sorted.isEmpty(), "Expected hybrid shader files to exist");

            for (Path file : sorted) {
                String name = file.getFileName().toString();
                SpirvCompiler.ShaderKind kind;
                if (name.endsWith(".comp")) {
                    kind = SpirvCompiler.ShaderKind.COMPUTE_SHADER;
                } else if (name.endsWith(".vsh")) {
                    kind = SpirvCompiler.ShaderKind.VERTEX_SHADER;
                } else {
                    kind = SpirvCompiler.ShaderKind.FRAGMENT_SHADER;
                }
                String src = Files.readString(file);
                if (src.contains("HYBRID_USE_RT")) {
                    compileAndAssertValid(name, src, kind, Map.of("HYBRID_USE_RT", "0"));
                    compileAndAssertValid(name, src, kind, Map.of("HYBRID_USE_RT", "1"));
                    compiled += 2;
                } else {
                    compileAndAssertValid(name, src, kind, null);
                    compiled++;
                }
            }
        }
        assertTrue(compiled > 0, "Expected at least one hybrid shader compilation");
    }

    private static void compileAndAssertValid(
            String name,
            String src,
            SpirvCompiler.ShaderKind kind,
            Map<String, String> defines
    ) {
        SpirvCompiler.SPIRV spirv = (defines == null)
                ? SpirvCompiler.compileShader(name, src, kind)
                : SpirvCompiler.compileShader(name, src, kind, defines);
        try {
            assertNotNull(spirv, () -> "Null SPIRV returned for " + name + " defines=" + defines);
            assertNotNull(spirv.bytecode(), () -> "Null SPIRV bytecode for " + name + " defines=" + defines);
            assertTrue(spirv.bytecode().remaining() > 0, () -> "Empty SPIRV bytecode for " + name + " defines=" + defines);
        } finally {
            if (spirv != null) {
                spirv.free();
            }
        }
    }

    @Test
    void b10g11r11WritersSanitizeBeforeImageStore() throws IOException {
        List<String> shaders = List.of(
                "direct_lighting.comp",
                "diffuse_gi_dda.comp",
                "gi_prefilter.comp",
                "block_fog_volume_update.comp"
        );
        for (String name : shaders) {
            Path path = HYBRID_SHADERS_DIR.resolve(name);
            assertTrue(Files.isRegularFile(path), "Missing shader: " + path);
            String src = Files.readString(path);
            int sanitizeIdx = Math.min(indexOrMax(src, "sanitizeRgb("), indexOrMax(src, "sanitizeFloat("));
            int lastStoreIdx = src.lastIndexOf("imageStore(");
            assertTrue(sanitizeIdx < Integer.MAX_VALUE, name + " must call sanitizeRgb or sanitizeFloat");
            assertTrue(lastStoreIdx >= 0, name + " must call imageStore");
            assertTrue(sanitizeIdx < lastStoreIdx, name + " must sanitize values before imageStore to B10G11R11 image");
        }
    }

    @Test
    void rtCommonDefinesMaskConstantsWithoutRayQueryParameterBug() throws IOException {
        Path rtCommon = HYBRID_INCLUDES_DIR.resolve("rt_common.glsl");
        assertTrue(Files.isRegularFile(rtCommon), "Missing header: " + rtCommon);
        String src = Files.readString(rtCommon);
        assertTrue(src.contains("RT_MASK_SOLID"), "rt_common.glsl must define RT_MASK_SOLID");
        assertTrue(src.contains("RT_MASK_LEAVES"), "rt_common.glsl must define RT_MASK_LEAVES");
        assertTrue(src.contains("RT_MASK_GLASS"), "rt_common.glsl must define RT_MASK_GLASS");
        assertTrue(src.contains("RT_MASK_ENTITY"), "rt_common.glsl must define RT_MASK_ENTITY");
        assertFalse(
                Pattern.compile("\\b(bool|vec3|void|float)\\s+rt[A-Za-z0-9_]*\\s*\\([^)]*accelerationStructureEXT").matcher(src).find(),
                "rt_common.glsl must reference global tlas instead of passing accelerationStructureEXT as a parameter"
        );
    }

    @Test
    void rtHitFetchDefinesBdaContractsWithoutRayQueryParameterBug() throws IOException {
        Path rtHitFetch = HYBRID_INCLUDES_DIR.resolve("rt_hit_fetch.glsl");
        assertTrue(Files.isRegularFile(rtHitFetch), "Missing header: " + rtHitFetch);
        String src = Files.readString(rtHitFetch);
        assertTrue(src.contains("RtSectionVertexMeta"), "rt_hit_fetch.glsl must define RtSectionVertexMeta");
        assertTrue(src.contains("RtTerrainVertexWords"), "rt_hit_fetch.glsl must define RtTerrainVertexWords");
        assertTrue(src.contains("rtTraceDetailedOpaque"), "rt_hit_fetch.glsl must define rtTraceDetailedOpaque");
        assertTrue(src.contains("rtSampleDistantSurface"), "rt_hit_fetch.glsl must define rtSampleDistantSurface");
        assertTrue(src.contains("RT_META_BINDING"), "rt_hit_fetch.glsl must use RT_META_BINDING");
        assertFalse(
                Pattern.compile("\\b(bool|vec3|void|float)\\s+rt[A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                "rt_hit_fetch.glsl must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
        );
    }

    @Test
    void phase4SpecularAndSharcContractsAreValid() throws IOException {
        List<String> headers = List.of("specular_common.glsl", "sharc_common.glsl");
        for (String name : headers) {
            Path path = HYBRID_INCLUDES_DIR.resolve(name);
            assertTrue(Files.isRegularFile(path), "Missing header: " + path);
            String src = Files.readString(path);
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        List<String> shaders = List.of(
                "rt_specular_half.comp",
                "specular_denoise.comp",
                "sharc_update.comp",
                "sharc_resolve.comp",
                "hiz_build_p1.comp",
                "hiz_build_p2.comp",
                "spec_tile_classify.comp"
        );
        for (String name : shaders) {
            Path path = HYBRID_SHADERS_DIR.resolve(name);
            assertTrue(Files.isRegularFile(path), "Missing shader: " + path);
            String src = Files.readString(path);
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        for (String name : List.of("rain_streak.fsh", "rain_splash_drop.fsh", "rain_splash_jet.fsh", "rain_splash_sub.fsh", "rain_sim.comp")) {
            String src = Files.readString(HYBRID_SHADERS_DIR.resolve(name));
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        for (String name : List.of("rt_specular_half.comp", "specular_denoise.comp")) {
            String src = Files.readString(HYBRID_SHADERS_DIR.resolve(name));
            int sanitizeIdx = src.indexOf("sanitizeRgb(");
            int lastStoreIdx = src.lastIndexOf("imageStore(");
            assertTrue(sanitizeIdx >= 0, name + " must call sanitizeRgb");
            assertTrue(lastStoreIdx >= 0, name + " must call imageStore");
            assertTrue(sanitizeIdx < lastStoreIdx, name + " must sanitize RGB before imageStore");
        }
    }

    @Test
    void paramsGlslMacroByteSizesMatchJavaManagerConstants() throws IOException {
        String src = Files.readString(PARAMS_GLSL);
        Map<String, Integer> expected = Map.ofEntries(
                Map.entry("HYBRID_DIRECT_LIGHT_PARAMS_FIELDS", DirectLightManager.PARAMS_BYTES),
                Map.entry("HYBRID_GI_PARAMS_FIELDS", GiManager.PARAMS_BYTES),
                Map.entry("HYBRID_VOLUMETRIC_PARAMS_FIELDS", VolumetricManager.PARAMS_BYTES),
                Map.entry("HYBRID_SVGF_PARAMS_FIELDS", SvgfDenoiserManager.PARAMS_BYTES),
                Map.entry("HYBRID_UPSCALER_PARAMS_FIELDS", PostProcessManager.PARAMS_BYTES),
                Map.entry("HYBRID_SPECULAR_PARAMS_FIELDS", RtSpecularManager.PARAMS_BYTES),
                Map.entry("HYBRID_SHARC_PARAMS_FIELDS", SharcRadianceCache.PARAMS_BYTES),
                Map.entry("HYBRID_RAIN_PARAMS_FIELDS", RainParticleManager.PARAMS_BYTES),
                Map.entry("HYBRID_ATMOSPHERE_PARAMS_FIELDS", AtmosphereManager.PARAMS_BYTES),
                Map.entry("HYBRID_WEATHER_PARAMS_FIELDS", WeatherSimulationManager.PARAMS_BYTES)
        );

        for (Map.Entry<String, Integer> entry : expected.entrySet()) {
            String macroName = entry.getKey();
            int javaBytes = entry.getValue();
            int glslBytes = computeMacroByteSize(src, macroName);
            assertEquals(javaBytes, glslBytes, "std430 byte size mismatch for " + macroName);
        }
    }

    private static int computeMacroByteSize(String glslSource, String macroName) {
        Pattern macroPattern = Pattern.compile("(?m)^#define\\s+" + Pattern.quote(macroName) + "\\s*\\\\\\R((?:.*\\\\\\R)*.*)");
        Matcher m = macroPattern.matcher(glslSource);
        assertTrue(m.find(), "Macro " + macroName + " not found in " + PARAMS_GLSL);
        String body = m.group(1);

        int totalBytes = 0;
        Matcher fieldMatcher = FIELD_PATTERN.matcher(body);
        while (fieldMatcher.find()) {
            String type = fieldMatcher.group(1);
            totalBytes += switch (type) {
                case "mat4" -> 64;
                case "vec4", "ivec4", "uvec4" -> 16;
                case "float", "int", "uint" -> 4;
                default -> throw new IllegalStateException("Unsupported type in " + macroName + ": " + type);
            };
        }
        assertTrue(totalBytes > 0, "Parsed 0 bytes for macro " + macroName);
        return totalBytes;
    }

    private static int indexOrMax(String src, String needle) {
        int idx = src.indexOf(needle);
        return idx >= 0 ? idx : Integer.MAX_VALUE;
    }

    private static Stream<Path> listMatching(Path dir, String... extensions) throws IOException {
        return Files.list(dir).filter(p -> {
            if (!Files.isRegularFile(p)) {
                return false;
            }
            String name = p.getFileName().toString();
            for (String ext : extensions) {
                if (name.endsWith(ext)) {
                    return true;
                }
            }
            return false;
        });
    }
}
