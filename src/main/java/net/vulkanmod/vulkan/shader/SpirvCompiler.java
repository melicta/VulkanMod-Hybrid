package net.vulkanmod.vulkan.shader;

import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.NativeResource;
import org.lwjgl.util.shaderc.Shaderc;
import org.lwjgl.util.shaderc.ShadercIncludeResolveI;
import org.lwjgl.util.shaderc.ShadercIncludeResult;
import org.lwjgl.util.shaderc.ShadercIncludeResultReleaseI;
import org.lwjgl.vulkan.VK12;

import java.io.IOException;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import static org.lwjgl.system.MemoryUtil.*;
import static org.lwjgl.util.shaderc.Shaderc.*;

public class SpirvCompiler {
    private static final boolean DEBUG = Boolean.getBoolean("vulkanmod.shaderDebug");
    private static final boolean REFLECTION_DEBUG = true;

    private static long compiler;
    private static long reflectionOptions;
    private static long optimizedOptions;

    //The dedicated Includer and Releaser Inner Classes used to Initialise #include Support for ShaderC
    private static final ShaderIncluder SHADER_INCLUDER = new ShaderIncluder();
    private static final ShaderReleaser SHADER_RELEASER = new ShaderReleaser();
    private static final long pUserData = 0;

    private static ObjectArrayList<String> includePaths;

    static {
        init();
    }

    private static void init() {
        compiler = shaderc_compiler_initialize();

        if (compiler == NULL) {
            throw new RuntimeException("Failed to create shader compiler");
        }

        reflectionOptions = createOptions(REFLECTION_DEBUG, false);
        optimizedOptions = createOptions(DEBUG, true);

        includePaths = new ObjectArrayList<>();
        addIncludePath("/assets/vulkanmod/shaders/include/");
    }

    private static long createOptions(boolean generateDebugInfo, boolean optimize) {
        long opts = shaderc_compile_options_initialize();

        if (opts == NULL) {
            throw new RuntimeException("Failed to create compiler options");
        }

        if (optimize)
            shaderc_compile_options_set_optimization_level(opts, shaderc_optimization_level_performance);

        if (generateDebugInfo)
            shaderc_compile_options_set_generate_debug_info(opts);

        shaderc_compile_options_set_target_env(opts, shaderc_env_version_vulkan_1_2, VK12.VK_API_VERSION_1_2);
        shaderc_compile_options_set_include_callbacks(opts, SHADER_INCLUDER, SHADER_RELEASER, pUserData);

        Shaderc.shaderc_compile_options_set_auto_bind_uniforms(opts, true);
        Shaderc.shaderc_compile_options_set_auto_map_locations(opts, true);
        return opts;
    }

    public static void addIncludePath(String path) {
        URL url = SpirvCompiler.class.getResource(path);

        if (url != null)
            includePaths.add(url.toExternalForm());
    }

    public static SPIRV compileShader(String filename, String source, ShaderKind shaderKind) {
        return compileShader(filename, source, shaderKind, false);
    }

    public static SPIRV compileShaderOptimized(String filename, String source, ShaderKind shaderKind) {
        return compileShader(filename, source, shaderKind, true);
    }

    private static SPIRV compileShader(String filename, String source, ShaderKind shaderKind, boolean optimize) {
        if (source == null) {
            throw new NullPointerException("Source for %s.%s is null".formatted(filename, shaderKind));
        }

        long opts = optimize ? optimizedOptions : reflectionOptions;
        long result = shaderc_compile_into_spv(compiler, source, shaderKind.kind, filename, "main", opts);

        if (result == NULL) {
            throw new RuntimeException("Failed to compile shader %s into SPRI-V".formatted(filename ));
        }

        if (shaderc_result_get_compilation_status(result) != shaderc_compilation_status_success) {
            String errorMessage = shaderc_result_get_error_message(result);
            shaderc_result_release(result);
            throw new RuntimeException("Failed to compile shader %s into SPIR-V:\n\t%s".formatted(filename, errorMessage));
        }

        return new SPIRV(result, shaderc_result_get_bytes(result));
    }

    public enum ShaderKind {
        VERTEX_SHADER(shaderc_glsl_vertex_shader),
        GEOMETRY_SHADER(shaderc_glsl_geometry_shader),
        FRAGMENT_SHADER(shaderc_glsl_fragment_shader),
        COMPUTE_SHADER(shaderc_glsl_compute_shader);

        private final int kind;

        ShaderKind(int kind) {
            this.kind = kind;
        }
    }

    private static class ShaderIncluder implements ShadercIncludeResolveI {

        private static final int MAX_PATH_LENGTH = 4096; //Maximum Linux/Unix Path Length

        @Override
        public long invoke(long user_data, long requested_source, int type, long requesting_source, long include_depth) {
            var requesting = memASCII(requesting_source);
            var requested = memASCII(requested_source);

            try {
                Path path;

                for (String includePath : includePaths) {
                    path = Paths.get(new URI(String.format("%s%s", includePath, requested)));

                    if (Files.exists(path)) {
                        byte[] bytes = Files.readAllBytes(path);
                        ByteBuffer sourceNameBuf = memASCII(requested, true);
                        ByteBuffer contentBuf = memAlloc(bytes.length);
                        contentBuf.put(bytes).flip();

                        return ShadercIncludeResult.malloc()
                                                   .source_name(sourceNameBuf)
                                                   .content(contentBuf)
                                                   .user_data(user_data).address();
                    }
                }
            } catch (IOException | URISyntaxException e) {
                throw new RuntimeException(e);
            }

            throw new RuntimeException(String.format("%s: Unable to find %s in include paths", requesting, requested));
        }
    }

    private static class ShaderReleaser implements ShadercIncludeResultReleaseI {

        @Override
        public void invoke(long user_data, long include_result) {
            if (include_result == NULL) {
                return;
            }
            ShadercIncludeResult res = ShadercIncludeResult.create(include_result);
            ByteBuffer nameBuf = res.source_name();
            if (nameBuf != null) {
                memFree(nameBuf);
            }
            ByteBuffer contentBuf = res.content();
            if (contentBuf != null) {
                memFree(contentBuf);
            }
            res.free();
        }
    }

    public static final class SPIRV implements NativeResource {

        private long handle;
        private ByteBuffer bytecode;

        public SPIRV(long handle, ByteBuffer bytecode) {
            this.handle = handle;
            this.bytecode = bytecode;
        }

        public ByteBuffer bytecode() {
            return bytecode;
        }

        @Override
        public void free() {
            if (handle != NULL) {
                shaderc_result_release(handle);
                handle = NULL;
            }
            bytecode = null; // Help the GC
        }
    }

}