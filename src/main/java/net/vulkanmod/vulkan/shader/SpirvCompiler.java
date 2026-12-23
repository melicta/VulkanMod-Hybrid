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
import java.io.InputStream;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Map;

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
    private static ObjectArrayList<String> uriIncludePaths;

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
        uriIncludePaths = new ObjectArrayList<>();
        addIncludePath("/assets/vulkanmod/shaders/include");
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

        shaderc_compile_options_set_target_env(opts, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
        shaderc_compile_options_set_target_spirv(opts, shaderc_spirv_version_1_5);
        shaderc_compile_options_set_include_callbacks(opts, SHADER_INCLUDER, SHADER_RELEASER, pUserData);

        Shaderc.shaderc_compile_options_set_auto_bind_uniforms(opts, true);
        Shaderc.shaderc_compile_options_set_auto_map_locations(opts, true);
        return opts;
    }

    public static void addIncludePath(String path) {
        if (path == null || path.isEmpty()) {
            return;
        }
        if (path.contains("://") || path.startsWith("file:") || path.startsWith("jar:")) {
            String normalizedUri = path.endsWith("/") ? path : path + "/";
            if (!uriIncludePaths.contains(normalizedUri)) {
                uriIncludePaths.add(normalizedUri);
            }
            return;
        }
        String normalized = path.replace('\\', '/');
        if (!normalized.startsWith("/")) {
            normalized = "/" + normalized;
        }
        if (!normalized.endsWith("/")) {
            normalized = normalized + "/";
        }
        if (!includePaths.contains(normalized)) {
            includePaths.add(normalized);
        }
    }

    public static SPIRV compileShader(String filename, String source, ShaderKind shaderKind) {
        return compileShader(filename, source, shaderKind, false);
    }

    public static SPIRV compileShader(String filename, String source, ShaderKind shaderKind, Map<String, String> defines) {
        if (defines == null || defines.isEmpty()) {
            return compileShader(filename, source, shaderKind, false);
        }
        return compileShaderWithDefines(filename, source, shaderKind, REFLECTION_DEBUG, false, defines);
    }

    public static SPIRV compileShaderOptimized(String filename, String source, ShaderKind shaderKind) {
        return compileShader(filename, source, shaderKind, true);
    }

    public static SPIRV compileShaderOptimized(String filename, String source, ShaderKind shaderKind, Map<String, String> defines) {
        if (defines == null || defines.isEmpty()) {
            return compileShader(filename, source, shaderKind, true);
        }
        return compileShaderWithDefines(filename, source, shaderKind, DEBUG, true, defines);
    }

    private static SPIRV compileShader(String filename, String source, ShaderKind shaderKind, boolean optimize) {
        long opts = optimize ? optimizedOptions : reflectionOptions;
        return compileShaderWithOptions(filename, source, shaderKind, opts);
    }

    private static SPIRV compileShaderWithDefines(
            String filename,
            String source,
            ShaderKind shaderKind,
            boolean generateDebugInfo,
            boolean optimize,
            Map<String, String> defines
    ) {
        long tempOpts = createOptions(generateDebugInfo, optimize);
        try {
            for (Map.Entry<String, String> entry : defines.entrySet()) {
                String k = entry.getKey();
                String v = entry.getValue();
                if (k != null && !k.isEmpty() && v != null) {
                    shaderc_compile_options_add_macro_definition(tempOpts, k, v);
                }
            }
            return compileShaderWithOptions(filename, source, shaderKind, tempOpts);
        } finally {
            shaderc_compile_options_release(tempOpts);
        }
    }

    private static SPIRV compileShaderWithOptions(String filename, String source, ShaderKind shaderKind, long opts) {
        if (source == null) {
            throw new NullPointerException("Source for %s.%s is null".formatted(filename, shaderKind));
        }

        long result = shaderc_compile_into_spv(compiler, source, shaderKind.kind, filename, "main", opts);

        if (result == NULL) {
            throw new RuntimeException("Failed to compile shader %s into SPIR-V".formatted(filename));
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

        private static String normalizeRelativePath(String baseDir, String rawPath) {
            if (rawPath == null || rawPath.isEmpty() || rawPath.indexOf('\0') >= 0) {
                return null;
            }
            String cleaned = rawPath.replace('\\', '/');
            if (cleaned.startsWith("/")) {
                return null;
            }
            String combined = (baseDir != null && !baseDir.isEmpty()) ? (baseDir + cleaned) : cleaned;
            Deque<String> segments = new ArrayDeque<>();
            for (String seg : combined.split("/")) {
                if (seg.isEmpty() || ".".equals(seg)) {
                    continue;
                }
                if ("..".equals(seg)) {
                    if (segments.isEmpty()) {
                        return null;
                    }
                    segments.removeLast();
                } else {
                    segments.addLast(seg);
                }
            }
            if (segments.isEmpty()) {
                return null;
            }
            return String.join("/", segments);
        }

        private static String extractDirPrefix(String path) {
            if (path == null || path.isEmpty()) {
                return "";
            }
            String normalized = path.replace('\\', '/');
            int slash = normalized.lastIndexOf('/');
            return (slash >= 0) ? normalized.substring(0, slash + 1) : "";
        }

        private static long createSuccessResult(long user_data, String sourceName, byte[] bytes) {
            ByteBuffer sourceNameBuf = memUTF8(sourceName, false);
            ByteBuffer contentBuf = memAlloc(bytes.length);
            contentBuf.put(bytes).flip();
            return ShadercIncludeResult.malloc()
                    .source_name(sourceNameBuf)
                    .content(contentBuf)
                    .user_data(user_data)
                    .address();
        }

        private static long createErrorResult(long user_data, String message) {
            // Per libshaderc C API: empty source_name signals an include resolution error with message in content.
            ByteBuffer sourceNameBuf = memAlloc(1);
            sourceNameBuf.limit(0);
            ByteBuffer contentBuf = memUTF8(message, false);
            return ShadercIncludeResult.malloc()
                    .source_name(sourceNameBuf)
                    .content(contentBuf)
                    .user_data(user_data)
                    .address();
        }

        private static byte[] readClasspathResource(String resourcePath) throws IOException {
            try (InputStream in = SpirvCompiler.class.getResourceAsStream(resourcePath)) {
                return (in != null) ? in.readAllBytes() : null;
            }
        }

        private static byte[] tryLoadFromIncludePaths(String candidate) throws IOException, URISyntaxException {
            for (String includePath : includePaths) {
                byte[] bytes = readClasspathResource(includePath + candidate);
                if (bytes != null) {
                    return bytes;
                }
            }
            for (String uriPrefix : uriIncludePaths) {
                URI uri = new URI(uriPrefix + candidate);
                if ("file".equalsIgnoreCase(uri.getScheme())) {
                    Path path = Paths.get(uri);
                    if (Files.isRegularFile(path)) {
                        return Files.readAllBytes(path);
                    }
                } else {
                    URL url = uri.toURL();
                    try (InputStream in = url.openStream()) {
                        return in.readAllBytes();
                    } catch (IOException ignored) {
                        // Try next include path.
                    }
                }
            }
            return null;
        }

        @Override
        public long invoke(long user_data, long requested_source, int type, long requesting_source, long include_depth) {
            String requesting = (requesting_source != NULL) ? memUTF8(requesting_source) : "";
            String requested = (requested_source != NULL) ? memUTF8(requested_source) : "";

            try {
                if (requested.isEmpty() || requested.indexOf('\0') >= 0) {
                    return createErrorResult(user_data, requesting + ": Invalid include path '" + requested + "'");
                }

                String normalizedRequested = normalizeRelativePath("", requested);
                if (normalizedRequested == null) {
                    return createErrorResult(user_data, requesting + ": Blocked invalid/traversal include '" + requested + "'");
                }

                if (type == shaderc_include_type_relative) {
                    String requestingDir = extractDirPrefix(requesting);
                    String relativeCandidate = normalizeRelativePath(requestingDir, requested);
                    if (relativeCandidate != null && !relativeCandidate.equals(normalizedRequested)) {
                        byte[] relBytes = tryLoadFromIncludePaths(relativeCandidate);
                        if (relBytes != null) {
                            return createSuccessResult(user_data, relativeCandidate, relBytes);
                        }
                    }
                }

                byte[] bytes = tryLoadFromIncludePaths(normalizedRequested);
                if (bytes != null) {
                    return createSuccessResult(user_data, normalizedRequested, bytes);
                }

                return createErrorResult(user_data, requesting + ": Unable to find '" + requested + "' in include paths");
            } catch (Throwable t) {
                String detail = (t.getMessage() != null && !t.getMessage().isEmpty()) ? t.getMessage() : t.getClass().getSimpleName();
                return createErrorResult(user_data, requesting + ": Failed to load include '" + requested + "': " + detail);
            }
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