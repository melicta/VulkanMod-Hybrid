package net.vulkanmod.render.engine;

import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.opengl.*;
import com.mojang.blaze3d.pipeline.CompiledRenderPipeline;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.preprocessor.GlslPreprocessor;
import com.mojang.blaze3d.shaders.ShaderSource;
import com.mojang.blaze3d.shaders.ShaderType;
import com.mojang.blaze3d.systems.CommandEncoder;
import com.mojang.blaze3d.systems.GpuDevice;
import com.mojang.blaze3d.textures.*;
import com.mojang.logging.LogUtils;
import net.fabricmc.api.EnvType;
import net.fabricmc.api.Environment;
import net.minecraft.client.renderer.ShaderDefines;
import net.minecraft.resources.Identifier;
import net.vulkanmod.gl.VkGlTexture;
import net.vulkanmod.interfaces.shader.ExtendedRenderPipeline;
import net.vulkanmod.render.shader.ShaderLoadUtil;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.Pipeline;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.converter.*;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.shader.layout.AlignedStruct;
import net.vulkanmod.vulkan.shader.layout.Uniform;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.apache.commons.lang3.StringUtils;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VK10;
import org.slf4j.Logger;

import java.nio.ByteBuffer;
import java.util.*;
import java.util.function.BiFunction;
import java.util.function.Supplier;

@SuppressWarnings("NullableProblems")
public class VkGpuDevice implements GpuDevice {
    private static final Logger LOGGER = LogUtils.getLogger();

    private static final ShaderDefines GLOBAL_DEFINES = ShaderDefines.builder()
                                                                     .define("gl_VertexID", "gl_VertexIndex")
                                                                     .define("gl_InstanceID", "gl_InstanceIndex")
                                                                     .define("sample", "sample1")
                                                                     .define("sampler", "sampler1")
                                                                     .build();

    private final VkCommandEncoder encoder;
    private final VkDebugLabel debugLabels;
    private final int maxSupportedTextureSize;
    private final int uniformOffsetAlignment;
    private final ShaderSource defaultShaderSource;
    private final Map<RenderPipeline, GlRenderPipeline> pipelineCache = new IdentityHashMap<>();
    private final Map<ShaderCompilationKey, GlShaderModule> shaderCache = new HashMap<>();
    private final Set<String> enabledExtensions = new HashSet<>();

    private final Map<ShaderCompilationKey, String> shaderSrcCache = new HashMap<>();

    public VkGpuDevice(long l, int i, boolean bl, ShaderSource shaderSource, boolean bl2) {
        this.debugLabels = VkDebugLabel.create(bl2, this.enabledExtensions);
        this.maxSupportedTextureSize = VRenderSystem.maxSupportedTextureSize();
        this.uniformOffsetAlignment = (int) DeviceManager.deviceProperties().limits().minUniformBufferOffsetAlignment();
        this.defaultShaderSource = shaderSource;

        this.encoder = new VkCommandEncoder(this);
    }

    public VkDebugLabel debugLabels() {
        return this.debugLabels;
    }

    @Override
    public CommandEncoder createCommandEncoder() {
        return this.encoder;
    }

    @Override
    public GpuSampler createSampler(AddressMode addressMode, AddressMode addressMode2, FilterMode filterMode,
                                    FilterMode filterMode2, int maxAnisotropy, OptionalDouble maxLod) {
        return new VkSampler(addressMode, addressMode2, filterMode, filterMode2, maxAnisotropy, maxLod);
    }

    @Override
    public GpuTexture createTexture(@Nullable Supplier<String> supplier, int usage, TextureFormat textureFormat, int width, int height, int layers, int mipLevels) {
        return this.createTexture(this.debugLabels.exists() && supplier != null ? supplier.get() : null, usage, textureFormat, width, height, layers, mipLevels);
    }

    @Override
    public GpuTexture createTexture(@Nullable String string, int usage, TextureFormat textureFormat, int width, int height, int layers, int mipLevels) {
        if (mipLevels < 1) {
            throw new IllegalArgumentException("mipLevels must be at least 1");
        } else {
            int id = VkGlTexture.genTextureId();
            if (string == null) {
                string = String.valueOf(id);
            }

            int format = VkGpuTexture.vkFormat(textureFormat);
            int viewType = VkGpuTexture.vkImageViewType(usage);
            boolean depthFormat = VulkanImage.isDepthFormat(format);
            int attachmentUsage = depthFormat ? VK10.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK10.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

            VulkanImage texture = VulkanImage.builder(width, height)
                                             .setName(string)
                                             .setFormat(format)
                                             .setArrayLayers(layers)
                                             .setMipLevels(mipLevels)
                                             .addUsage(attachmentUsage)
                                             .setViewType(viewType)
                                             .createVulkanImage();

            VkGlTexture vGlTexture = VkGlTexture.getTexture(id);
            vGlTexture.setVulkanImage(texture);
            VkGlTexture.bindTexture(id);

            VkGpuTexture glTexture = new VkGpuTexture(usage, string, textureFormat, width, height, layers, mipLevels, id, vGlTexture);
            this.debugLabels.applyLabel(glTexture);
            return glTexture;
        }
    }

    public VkGpuTexture gpuTextureFromVulkanImage(VulkanImage image) {
        int id = VkGlTexture.genTextureId();
        VkGlTexture glTexture = VkGlTexture.getTexture(id);
        glTexture.setVulkanImage(image);
        TextureFormat textureFormat = VkGpuTexture.textureFormat(image.format);
        VkGpuTexture gpuTexture = new VkGpuTexture(0, image.name, textureFormat, image.width, image.height, 1, image.mipLevels, id, glTexture);
        this.debugLabels.applyLabel(gpuTexture);
        return gpuTexture;
    }

    @Override
    public GpuTextureView createTextureView(GpuTexture gpuTexture) {
        return this.createTextureView(gpuTexture, 0, gpuTexture.getMipLevels());
    }

    @Override
    public GpuTextureView createTextureView(GpuTexture gpuTexture, int startLevel, int levels) {
        if (gpuTexture.isClosed()) {
            throw new IllegalArgumentException("Can't create texture view with closed texture");
        } else if (startLevel >= 0 && startLevel + levels <= gpuTexture.getMipLevels()) {

            // Try to convert gpuTexture to VkGpuTexture in case it's not
            if (gpuTexture.getClass() != VkGpuTexture.class) {
                gpuTexture = VkGpuTexture.fromGlTexture((GlTexture) gpuTexture);
            }

            return new VkTextureView((VkGpuTexture) gpuTexture, startLevel, levels);
        } else {
            throw new IllegalArgumentException(
                    levels + " mip levels starting from " + startLevel + " would be out of range for texture with only " + gpuTexture.getMipLevels() + " mip levels"
            );
        }
    }

    @Override
    public GpuBuffer createBuffer(@Nullable Supplier<String> supplier, @GpuBuffer.Usage int usage, long size) {
        if (size <= 0) {
            throw new IllegalArgumentException("Buffer size must be greater than zero");
        } else {
            return new VkGpuBuffer(this.debugLabels, supplier, usage, size);
        }
    }

    @Override
    public GpuBuffer createBuffer(@Nullable Supplier<String> supplier, int usage, ByteBuffer byteBuffer) {
        if (!byteBuffer.hasRemaining()) {
            throw new IllegalArgumentException("Buffer source must not be empty");
        } else {
            VkGpuBuffer glBuffer = new VkGpuBuffer(this.debugLabels, supplier, usage, byteBuffer.remaining());
            this.encoder.writeToBuffer(glBuffer.slice(), byteBuffer);
            return glBuffer;
        }
    }

    @Override
    public String getImplementationInformation() {
        return "Vulkan " + Vulkan.getDevice().vkVersion + ", " + Vulkan.getDevice().vendorIdString;
    }

    @Override
    public List<String> getLastDebugMessages() {
        return Collections.emptyList();
    }

    @Override
    public boolean isDebuggingEnabled() {
        return false;
    }

    @Override
    public String getRenderer() {
        return DeviceManager.device.deviceName;
    }

    @Override
    public String getVendor() {
        return Vulkan.getDevice().vendorIdString;
    }

    @Override
    public String getBackendName() {
        return "Vulkan";
    }

    @Override
    public String getVersion() {
        return Vulkan.getDevice().vkVersion;
    }

    private static int getMaxSupportedTextureSize() {
        int i = GlStateManager._getInteger(3379);

        for (int j = Math.max(32768, i); j >= 1024; j >>= 1) {
            GlStateManager._texImage2D(32868, 0, 6408, j, j, 0, 6408, 5121, null);
            int k = GlStateManager._getTexLevelParameter(32868, 0, 4096);
            if (k != 0) {
                return j;
            }
        }

        int jx = Math.max(i, 1024);
        LOGGER.info("Failed to determine maximum texture size by probing, trying GL_MAX_TEXTURE_SIZE = {}", jx);
        return jx;
    }

    @Override
    public int getMaxTextureSize() {
        return this.maxSupportedTextureSize;
    }

    @Override
    public int getUniformOffsetAlignment() {
        return this.uniformOffsetAlignment;
    }

    @Override
    public void clearPipelineCache() {
        for (GlRenderPipeline glRenderPipeline : this.pipelineCache.values()) {
            if (glRenderPipeline.program() != GlProgram.INVALID_PROGRAM) {
                glRenderPipeline.program().close();
            }
        }

        this.pipelineCache.clear();

        for (GlShaderModule glShaderModule : this.shaderCache.values()) {
            if (glShaderModule != GlShaderModule.INVALID_SHADER) {
                glShaderModule.close();
            }
        }

        this.shaderCache.clear();
    }

    @Override
    public List<String> getEnabledExtensions() {
        return new ArrayList(this.enabledExtensions);
    }

    @Override
    public int getMaxSupportedAnisotropy() {
        // TODO query max supported anisotropy
        return 16;
    }

    @Override
    public void close() {
        this.clearPipelineCache();
    }

    protected GlShaderModule getOrCompileShader(
            Identifier resourceLocation, ShaderType shaderType, ShaderDefines shaderDefines, BiFunction<Identifier, ShaderType, String> biFunction
    ) {
        ShaderCompilationKey shaderCompilationKey = new ShaderCompilationKey(resourceLocation, shaderType, shaderDefines);
        return this.shaderCache.computeIfAbsent(shaderCompilationKey, shaderCompilationKey2 -> this.compileShader(shaderCompilationKey, biFunction));
    }

    protected String getCachedShaderSrc(Identifier resourceLocation, ShaderType shaderType, ShaderDefines shaderDefines, ShaderSource shaderSourceGetter) {
        ShaderCompilationKey shaderCompilationKey = new ShaderCompilationKey(resourceLocation, shaderType, shaderDefines);

        return this.shaderSrcCache.computeIfAbsent(shaderCompilationKey, compilationKey -> {
            String shaderExtension = switch (shaderType) {
                case VERTEX -> ".vsh";
                case FRAGMENT -> ".fsh";
            };

            String shaderName = resourceLocation.getPath() + shaderExtension;

            if (ShaderLoadUtil.REMAPPED_SHADERS.contains(shaderName)) {
                String src = ShaderLoadUtil.getShaderSource(resourceLocation, shaderType);

                if (src == null) {
                    throw new RuntimeException("shader: (%s) not found.".formatted(src));
                }

                return src;
            }

            return shaderSourceGetter.get(compilationKey.id, compilationKey.type);
        });
    }

    public CompiledRenderPipeline precompilePipeline(RenderPipeline renderPipeline, @Nullable ShaderSource shaderSourceGetter) {
        shaderSourceGetter = shaderSourceGetter == null ? this.defaultShaderSource : shaderSourceGetter;

        try {
            compilePipeline(renderPipeline, shaderSourceGetter);
        } catch (Exception e) {
            throw new RuntimeException("Caught exception compiling pipeline: %s".formatted(renderPipeline.toString()), e);
        }


        return new VkRenderPipeline(renderPipeline);
    }

    public void compilePipeline(RenderPipeline renderPipeline) {
        this.compilePipeline(renderPipeline, this.defaultShaderSource);
    }

    private GlShaderModule compileShader(ShaderCompilationKey shaderCompilationKey, BiFunction<Identifier, ShaderType, String> biFunction) {
        String string = biFunction.apply(shaderCompilationKey.id, shaderCompilationKey.type);
        if (string == null) {
            LOGGER.error("Couldn't find source for {} shader ({})", shaderCompilationKey.type, shaderCompilationKey.id);
            return GlShaderModule.INVALID_SHADER;
        } else {
            String string2 = GlslPreprocessor.injectDefines(string, shaderCompilationKey.defines);
            int i = GlStateManager.glCreateShader(GlConst.toGl(shaderCompilationKey.type));
            GlStateManager.glShaderSource(i, string2);
            GlStateManager.glCompileShader(i);
            if (GlStateManager.glGetShaderi(i, 35713) == 0) {
                String string3 = StringUtils.trim(GlStateManager.glGetShaderInfoLog(i, 32768));
                LOGGER.error("Couldn't compile {} shader ({}): {}", shaderCompilationKey.type.getName(), shaderCompilationKey.id, string3);
                return GlShaderModule.INVALID_SHADER;
            } else {
                GlShaderModule glShaderModule = new GlShaderModule(i, shaderCompilationKey.id, shaderCompilationKey.type);
                this.debugLabels.applyLabel(glShaderModule);
                return glShaderModule;
            }
        }
    }

    private void compilePipeline(RenderPipeline renderPipeline, ShaderSource shaderSrcGetter) {
        String locationPath = renderPipeline.getLocation().getPath();

        String configName;
        if (locationPath.contains("core")) {
            configName = locationPath.split("/")[1];
        } else {
            configName = locationPath;
        }

        Pipeline.Builder builder = new Pipeline.Builder(renderPipeline.getVertexFormat(), configName);
        GraphicsPipeline pipeline;
        ExtendedRenderPipeline extPipeline = ExtendedRenderPipeline.of(renderPipeline);

        Identifier vertexShaderLocation = renderPipeline.getVertexShader();
        Identifier fragmentShaderLocation = renderPipeline.getFragmentShader();

        ShaderDefines shaderDefines = renderPipeline.getShaderDefines();

        String vshSrc = this.getCachedShaderSrc(vertexShaderLocation, ShaderType.VERTEX, shaderDefines, shaderSrcGetter);
        String fshSrc = this.getCachedShaderSrc(fragmentShaderLocation, ShaderType.FRAGMENT, shaderDefines, shaderSrcGetter);

        vshSrc = GlslPreprocessor.injectDefines(vshSrc, GLOBAL_DEFINES);
        fshSrc = GlslPreprocessor.injectDefines(fshSrc, GLOBAL_DEFINES);
        vshSrc = GlslPreprocessor.injectDefines(vshSrc, shaderDefines);
        fshSrc = GlslPreprocessor.injectDefines(fshSrc, shaderDefines);

        String mrtFshSrc = null;
        if (shouldWrapMrt(renderPipeline, fragmentShaderLocation, fshSrc)) {
            mrtFshSrc = buildMrtFragmentShader(renderPipeline, fragmentShaderLocation, fshSrc);
            fshSrc = injectHybridCamKeepAlive(fshSrc);
        }

        try {
            var vsCompiled = SpirvCompiler.compileShader(vertexShaderLocation.getPath(), vshSrc, SpirvCompiler.ShaderKind.VERTEX_SHADER);
            ByteBuffer vsBytecodeCopy = null;
            if (mrtFshSrc != null) {
                ByteBuffer srcBuf = vsCompiled.bytecode().duplicate();
                vsBytecodeCopy = MemoryUtil.memAlloc(srcBuf.remaining());
                vsBytecodeCopy.put(srcBuf).flip();
            }
            var vsSpirv = SpirvShader.createFromSpirv(vertexShaderLocation.getPath(), vsCompiled.bytecode());

            var fsCompiled = SpirvCompiler.compileShader(fragmentShaderLocation.getPath(), fshSrc, SpirvCompiler.ShaderKind.FRAGMENT_SHADER);
            var fsSpirv = SpirvShader.createFromSpirv(fragmentShaderLocation.getPath(), fsCompiled.bytecode());

            SpirvPipeline spirvPipeline = new SpirvPipeline(vsSpirv, fsSpirv);
            spirvPipeline.updateLocations(renderPipeline.getVertexFormat().getElementAttributeNames());

            List<ImageDescriptor> samplers = spirvPipeline.getSamplerList();
            List<UBO> ubos = spirvPipeline.createUBOs();
            if (mrtFshSrc != null) {
                patchHybridEntityCamUbo(ubos);
                var mrtCompiled = SpirvCompiler.compileShader(
                        fragmentShaderLocation.getPath() + ".mrt", mrtFshSrc, SpirvCompiler.ShaderKind.FRAGMENT_SHADER);
                var vsMrtCopy = SpirvShader.createFromSpirv(vertexShaderLocation.getPath() + ".mrt", vsBytecodeCopy);
                var mrtFsSpirv = SpirvShader.createFromSpirv(fragmentShaderLocation.getPath() + ".mrt", mrtCompiled.bytecode());
                SpirvPipeline mrtPipeline = new SpirvPipeline(vsMrtCopy, mrtFsSpirv);
                mrtPipeline.updateLocations(renderPipeline.getVertexFormat().getElementAttributeNames());
                builder.setMrtFragSpirv(mrtFsSpirv.spirv());
                if (vsBytecodeCopy != null) {
                    MemoryUtil.memFree(vsBytecodeCopy);
                }
            }

            builder.setShaderSpirv(SpirvCompiler.ShaderKind.VERTEX_SHADER, vsSpirv.spirv());
            builder.setShaderSpirv(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, fsSpirv.spirv());

            builder.setUniforms(ubos, samplers);

        } catch (ShaderCompileException e) {
            throw new RuntimeException(e);
        }

        try {
            pipeline = builder.createGraphicsPipeline();
        } catch (Exception e) {
            e.printStackTrace();
            throw new RuntimeException("Exception while compiling pipeline %s".formatted(renderPipeline));
        }

        EGlProgram eGlProgram = new EGlProgram(1, configName);
        eGlProgram.setupUniforms(pipeline, renderPipeline.getUniforms(), renderPipeline.getSamplers());
        extPipeline.setProgram(eGlProgram);

        extPipeline.setPipeline(pipeline);
    }

    private static final java.util.regex.Pattern VOID_MAIN_PATTERN =
            java.util.regex.Pattern.compile("\\bvoid\\s+main\\s*\\(\\s*\\)\\s*\\{");

    private static final String HYBRID_ENTITY_CAM_UBO = """
            layout(std140) uniform HybridEntityCam {
                mat4 InvCurrMVP;
                mat4 CurrUnjitteredVP;
                mat4 PrevUnjitteredVP;
                vec4 HybridCamDelta4;
                vec4 HybridRenderSize4;
            };
            """;

    private static boolean shouldWrapMrt(RenderPipeline renderPipeline, Identifier fragId, String fshSrc) {
        if (!HybridConfig.ENABLED || !fshSrc.contains("out vec4 fragColor;") || !VOID_MAIN_PATTERN.matcher(fshSrc).find()) {
            return false;
        }
        String p = (renderPipeline.getLocation().getPath() + "/" + fragId.getPath()).toLowerCase(Locale.ROOT);
        return !(p.contains("gui")
                || p.contains("blit")
                || p.contains("animate_sprite")
                || p.contains("lightmap")
                || p.contains("panorama")
                || p.contains("sky")
                || p.contains("stars")
                || p.contains("cloud")
                || p.contains("water_mask")
                || p.contains("outline")
                || p.contains("world_border")
                || p.contains("sunrise")
                || p.contains("sunset")
                || p.contains("moon")
                || p.contains("sun"));
    }

    private static String insertAfterVersion(String src, String insertion, boolean bumpTo450) {
        int vIdx = src.indexOf("#version");
        if (vIdx < 0) {
            return insertion + "\n" + src;
        }
        int lineEnd = src.indexOf('\n', vIdx);
        if (lineEnd < 0) {
            return src + "\n" + insertion;
        }
        String versionLine = src.substring(0, lineEnd + 1);
        if (bumpTo450) {
            versionLine = versionLine.replace("#version 330", "#version 450");
        }
        return versionLine + insertion + src.substring(lineEnd + 1);
    }

    private static String injectHybridCamKeepAlive(String fshSrc) {
        String withUbo = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO, false);
        var m = VOID_MAIN_PATTERN.matcher(withUbo);
        if (!m.find()) {
            return fshSrc;
        }
        String renamed = withUbo.substring(0, m.start()) + "void _orig_main() {" + withUbo.substring(m.end());
        return renamed + """

                void main() {
                    _orig_main();
                    if (HybridRenderSize4.x < -1.0) { fragColor.r += HybridCamDelta4.x; }
                }
                """;
    }

    private static String buildMrtFragmentShader(RenderPipeline renderPipeline, Identifier fragId, String fshSrc) {
        String path = (renderPipeline.getLocation().getPath() + "/" + fragId.getPath()).toLowerCase(Locale.ROOT);
        boolean isEntityShadow = path.contains("entity_shadow");
        boolean hasLightMap = fshSrc.contains("in vec4 lightMapColor;");
        boolean isFullEmissive = path.contains("end_portal") || path.contains("beacon_beam") || path.contains("lightning");
        boolean forceOpaqueAlpha = renderPipeline.getBlendFunction().isEmpty();

        StringBuilder defines = new StringBuilder();
        if (hasLightMap) {
            defines.append("#define HYBRID_HAS_LIGHTMAP 1\n");
        }
        if (isFullEmissive) {
            defines.append("#define HYBRID_FULL_EMISSIVE 1\n");
        }
        if (forceOpaqueAlpha) {
            defines.append("#define HYBRID_OPAQUE_ALPHA 1\n");
        }
        if (isEntityShadow) {
            defines.append("#define HYBRID_DISCARD_SHADOW 1\n");
        }

        String src = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO + defines, true);
        src = src.replace("out vec4 fragColor;", """
                vec4 fragColor;
                layout(location = 0) out vec4 _mrtAlbedo;
                layout(location = 1) out vec4 _mrtNormalMat;
                layout(location = 2) out vec2 _mrtMotion;
                layout(location = 3) out vec4 _mrtEmissive;
                """);
        src = src.replace("color *= lightMapColor;", "/* hybrid: unlit */");

        var m = VOID_MAIN_PATTERN.matcher(src);
        if (!m.find()) {
            return src;
        }
        String fogMacro = "#define apply_fog(inC, sd, cd, es, ee, rs, re, fc) ((fc.a < -10.0) ? vec4(sd + cd + es + ee + rs + re) : (inC))\n";
        src = src.substring(0, m.start()) + fogMacro + "void _orig_main() {" + src.substring(m.end());

        return src + """

                void main() {
                    fragColor = vec4(0.0);
                    _orig_main();
                #ifdef HYBRID_DISCARD_SHADOW
                    if (HybridRenderSize4.x < -1.0) {
                        _mrtAlbedo = fragColor;
                        _mrtNormalMat = vec4(0.0);
                        _mrtMotion = vec2(0.0);
                        _mrtEmissive = vec4(0.0);
                    }
                    discard;
                #else
                    vec2 _uv = gl_FragCoord.xy / max(HybridRenderSize4.xy, vec2(1.0));
                    vec4 _clip = vec4(_uv.x * 2.0 - 1.0, 1.0 - _uv.y * 2.0, gl_FragCoord.z, 1.0);
                    vec4 _worldH = InvCurrMVP * _clip;
                    float _wSafe = abs(_worldH.w) > 1e-6 ? _worldH.w : 1e-6;
                    vec3 _camRel = _worldH.xyz / _wSafe;

                    vec3 _dpdx = dFdx(_camRel);
                    vec3 _dpdy = dFdy(_camRel);
                    vec3 _N = cross(_dpdx, _dpdy);
                    float _nLen = length(_N);
                    _N = _nLen > 1e-10 ? (_N / _nLen) : vec3(0.0, 1.0, 0.0);
                    vec3 _V = normalize(-_camRel);
                    if (dot(_N, _V) < 0.0) {
                        _N = -_N;
                    }

                    vec4 _prevClip = PrevUnjitteredVP * vec4(_camRel + HybridCamDelta4.xyz, 1.0);
                    vec2 _currUV = _uv + HybridRenderSize4.zw;
                    vec2 _prevUV = vec2(_prevClip.x, -_prevClip.y) / max(abs(_prevClip.w), 1e-6) * 0.5 + 0.5;

                    uint _matId = 1u;
                    float _skyLight = 1.0;
                    vec3 _emit = vec3(0.0);
                    float _emitA = 0.0;

                #ifdef HYBRID_HAS_LIGHTMAP
                    _skyLight = clamp((lightMapColor.b - 0.05) / 0.90, 0.0, 1.0);
                #endif

                #ifdef EMISSIVE
                    if (dot(fragColor.rgb, vec3(1.0)) < 0.02 && fragColor.a < 0.05) {
                        discard;
                    }
                    _matId = 4u;
                    _emit = pow(max(fragColor.rgb, vec3(0.0)), vec3(2.2)) * 2.5;
                    _emitA = 1.0;
                #elif defined(HYBRID_FULL_EMISSIVE)
                    _matId = 4u;
                    _emit = pow(max(fragColor.rgb, vec3(0.0)), vec3(2.2)) * 2.2;
                    _emitA = 1.0;
                #endif

                    float _outAlpha = fragColor.a;
                #ifdef HYBRID_OPAQUE_ALPHA
                    _outAlpha = 1.0;
                #endif

                    _mrtAlbedo = vec4(fragColor.rgb, _outAlpha);
                    _mrtNormalMat = vec4(_N, float(_matId) + floor(_skyLight * 15.0 + 0.5) * (1.0 / 16.0));
                    _mrtMotion = _currUV - _prevUV;
                    _mrtEmissive = vec4(_emit, _emitA);
                #endif
                }
                """;
    }

    private static void patchHybridEntityCamUbo(List<UBO> ubos) {
        for (int i = 0; i < ubos.size(); i++) {
            UBO ubo = ubos.get(i);
            if ("HybridEntityCam".equals(ubo.name)) {
                AlignedStruct.Builder camStruct = new AlignedStruct.Builder();
                String[][] fields = {
                        {"mat4", "InvCurrMVP"},
                        {"mat4", "CurrUnjitteredVP"},
                        {"mat4", "PrevUnjitteredVP"},
                        {"vec4", "HybridCamDelta4"},
                        {"vec4", "HybridRenderSize4"}
                };
                for (String[] f : fields) {
                    Uniform.Info info = Uniform.createUniformInfo(f[0], f[1]);
                    info.setupSupplier();
                    camStruct.addUniform(info);
                }
                ubos.set(i, camStruct.buildUBO("HybridEntityCam", ubo.getBinding(), ubo.getStages()));
                return;
            }
        }
    }

    @Environment(EnvType.CLIENT)
    record ShaderCompilationKey(Identifier id, ShaderType type, ShaderDefines defines) {

        public String toString() {
            String string = this.id + " (" + this.type + ")";
            return !this.defines.isEmpty() ? string + " with " + this.defines : string;
        }
    }

    private static class VkRenderPipeline implements CompiledRenderPipeline {
        final RenderPipeline renderPipeline;

        public VkRenderPipeline(RenderPipeline renderPipeline) {
            this.renderPipeline = renderPipeline;
        }

        @Override
        public boolean isValid() {
            return true;
        }
    }
}
