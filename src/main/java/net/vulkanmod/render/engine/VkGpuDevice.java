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

        boolean hasUv2SkyLight = false;
        String mrtFshSrc = null;
        if (shouldWrapMrt(renderPipeline, fragmentShaderLocation, fshSrc)) {
            boolean formatHasUv2 = renderPipeline.getVertexFormat().getElementAttributeNames().contains("UV2");
            hasUv2SkyLight = formatHasUv2
                    && hasUncommented(vshSrc, IN_UV2_PATTERN)
                    && hasUncommented(vshSrc, VOID_MAIN_PATTERN);
            mrtFshSrc = buildMrtFragmentShader(renderPipeline, fragmentShaderLocation, fshSrc, hasUv2SkyLight);
            fshSrc = injectHybridCamKeepAlive(fshSrc);
            if (hasUv2SkyLight) {
                vshSrc = injectHybridSkyLightOutput(vshSrc);
            }
        }

        SpirvCompiler.SPIRV vsCompiled = null;
        SpirvCompiler.SPIRV fsCompiled = null;
        SpirvCompiler.SPIRV mrtCompiled = null;
        try {
            vsCompiled = SpirvCompiler.compileShader(vertexShaderLocation.getPath(), vshSrc, SpirvCompiler.ShaderKind.VERTEX_SHADER);
            var vsSpirv = SpirvShader.createFromSpirv(vertexShaderLocation.getPath(), vsCompiled.bytecode());

            fsCompiled = SpirvCompiler.compileShader(fragmentShaderLocation.getPath(), fshSrc, SpirvCompiler.ShaderKind.FRAGMENT_SHADER);
            var fsSpirv = SpirvShader.createFromSpirv(fragmentShaderLocation.getPath(), fsCompiled.bytecode());

            SpirvPipeline spirvPipeline = new SpirvPipeline(vsSpirv, fsSpirv);
            spirvPipeline.updateLocations(renderPipeline.getVertexFormat().getElementAttributeNames());

            if (mrtFshSrc != null) {
                mrtCompiled = SpirvCompiler.compileShader(
                        fragmentShaderLocation.getPath() + ".mrt", mrtFshSrc, SpirvCompiler.ShaderKind.FRAGMENT_SHADER);
                var mrtFsSpirv = SpirvShader.createFromSpirv(fragmentShaderLocation.getPath() + ".mrt", mrtCompiled.bytecode());
                if (spirvPipeline.syncFragmentShader(mrtFsSpirv)) {
                    builder.setMrtFragSpirv(mrtFsSpirv.spirv());
                } else {
                    LOGGER.warn("Skipping MRT fragment shader for pipeline {} due to descriptor binding mismatch",
                            renderPipeline.getLocation());
                }
            }

            List<ImageDescriptor> samplers = spirvPipeline.getSamplerList();
            List<UBO> ubos = spirvPipeline.createUBOs();
            if (mrtFshSrc != null) {
                patchHybridEntityCamUbo(ubos);
            }

            builder.setShaderSpirv(SpirvCompiler.ShaderKind.VERTEX_SHADER, vsSpirv.spirv());
            builder.setShaderSpirv(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, fsSpirv.spirv());

            builder.setUniforms(ubos, samplers);

            try {
                pipeline = builder.createGraphicsPipeline();
            } catch (Exception e) {
                e.printStackTrace();
                throw new RuntimeException("Exception while compiling pipeline %s".formatted(renderPipeline));
            }
        } catch (ShaderCompileException e) {
            throw new RuntimeException(e);
        } finally {
            if (mrtCompiled != null) {
                mrtCompiled.free();
            }
            if (fsCompiled != null) {
                fsCompiled.free();
            }
            if (vsCompiled != null) {
                vsCompiled.free();
            }
        }

        EGlProgram eGlProgram = new EGlProgram(1, configName);
        eGlProgram.setupUniforms(pipeline, renderPipeline.getUniforms(), renderPipeline.getSamplers());
        extPipeline.setProgram(eGlProgram);

        extPipeline.setPipeline(pipeline);
    }

    private static final java.util.regex.Pattern VERSION_LINE_PATTERN =
            java.util.regex.Pattern.compile("^\\s*#version\\s+(\\d+)([^\\r\\n]*)", java.util.regex.Pattern.MULTILINE);
    private static final java.util.regex.Pattern VOID_MAIN_PATTERN =
            java.util.regex.Pattern.compile("\\bvoid\\s+main\\s*\\(\\s*\\)\\s*\\{");
    private static final java.util.regex.Pattern OUT_FRAG_COLOR_PATTERN =
            java.util.regex.Pattern.compile("\\bout\\s+vec4\\s+fragColor\\s*;");
    private static final java.util.regex.Pattern IN_LIGHTMAP_COLOR_PATTERN =
            java.util.regex.Pattern.compile("\\bin\\s+vec4\\s+lightMapColor\\s*;");
    private static final java.util.regex.Pattern MUL_LIGHTMAP_PATTERN =
            java.util.regex.Pattern.compile("\\bcolor\\s*\\*=\\s*lightMapColor\\s*;");
    private static final java.util.regex.Pattern IN_UV2_PATTERN =
            java.util.regex.Pattern.compile("\\bin\\s+ivec2\\s+UV2\\s*;");

    private static final Set<String> MRT_EXCLUDED_SEGMENTS = Set.of(
            "gui",
            "gui_invert",
            "gui_nausea_overlay",
            "gui_opaque_textured_background",
            "gui_text",
            "gui_text_highlight",
            "gui_text_intensity",
            "gui_textured",
            "gui_textured_premultiplied_alpha",
            "animate_sprite",
            "animate_sprite_blit",
            "animate_sprite_interpolate",
            "blit_screen",
            "tracy_blit",
            "entity_outline_blit",
            "lightmap",
            "panorama",
            "sky",
            "end_sky",
            "stars",
            "celestial",
            "sunrise_sunset",
            "sunrise",
            "sunset",
            "sun",
            "moon",
            "clouds",
            "flat_clouds",
            "rendertype_clouds",
            "water_mask",
            "rendertype_water_mask",
            "outline_cull",
            "outline_no_cull",
            "secondary_block_outline",
            "rendertype_outline",
            "world_border",
            "rendertype_world_border"
    );

    private static final Set<String> MRT_ENTITY_SHADOW_SEGMENTS = Set.of(
            "entity_shadow",
            "rendertype_entity_shadow"
    );

    private static final Set<String> MRT_PARTICLE_SEGMENTS = Set.of(
            "particle",
            "opaque_particle",
            "translucent_particle"
    );

    private static final Set<String> MRT_ENTITY_SEGMENTS = Set.of(
            "entity",
            "entity_solid",
            "entity_solid_z_offset_forward",
            "entity_cutout",
            "entity_cutout_no_cull",
            "entity_cutout_no_cull_z_offset",
            "entity_smooth_cutout",
            "entity_no_outline",
            "entity_translucent",
            "entity_translucent_emissive",
            "entity_decal",
            "armor_cutout_no_cull",
            "armor_decal_cutout_no_cull",
            "armor_translucent",
            "breeze_wind",
            "energy_swirl",
            "eyes",
            "item_entity_translucent_cull",
            "rendertype_entity_decal",
            "rendertype_item_entity_translucent_cull",
            "rendertype_entity_alpha",
            "rendertype_leash",
            "leash"
    );

    private static final Set<String> MRT_FULL_EMISSIVE_SEGMENTS = Set.of(
            "end_portal",
            "rendertype_end_portal",
            "end_gateway",
            "beacon_beam_opaque",
            "beacon_beam_translucent",
            "rendertype_beacon_beam",
            "lightning",
            "rendertype_lightning"
    );

    private static final String HYBRID_ENTITY_CAM_UBO = """
            layout(std140) uniform HybridEntityCam {
                mat4 InvCurrMVP;
                mat4 CurrUnjitteredVP;
                mat4 PrevUnjitteredVP;
                vec4 HybridCamDelta4;
                vec4 HybridRenderSize4;
                vec4 HybridMovingEntityMeta;
                vec4 HybridMovingEntities[96];
            };
            """;

    private static boolean hasAnySegment(String path, Set<String> segments) {
        String lower = path.toLowerCase(Locale.ROOT);
        for (String seg : lower.split("/")) {
            if (!seg.isEmpty() && segments.contains(seg)) {
                return true;
            }
        }
        return false;
    }

    private static boolean[] computeCommentMask(String src) {
        int len = src.length();
        boolean[] masked = new boolean[len];
        boolean inLine = false;
        boolean inBlock = false;
        for (int i = 0; i < len; i++) {
            char c = src.charAt(i);
            char next = (i + 1 < len) ? src.charAt(i + 1) : '\0';
            if (inLine) {
                masked[i] = true;
                if (c == '\n') {
                    inLine = false;
                }
            } else if (inBlock) {
                masked[i] = true;
                if (c == '*' && next == '/') {
                    masked[i + 1] = true;
                    i++;
                    inBlock = false;
                }
            } else if (c == '/' && next == '/') {
                masked[i] = true;
                masked[i + 1] = true;
                i++;
                inLine = true;
            } else if (c == '/' && next == '*') {
                masked[i] = true;
                masked[i + 1] = true;
                i++;
                inBlock = true;
            }
        }
        return masked;
    }

    private static int[] findUncommented(String src, java.util.regex.Pattern pattern) {
        boolean[] masked = computeCommentMask(src);
        var m = pattern.matcher(src);
        while (m.find()) {
            if (!masked[m.start()]) {
                return new int[]{m.start(), m.end()};
            }
        }
        return null;
    }

    private static boolean hasUncommented(String src, java.util.regex.Pattern pattern) {
        return findUncommented(src, pattern) != null;
    }

    private static String replaceUncommentedAll(String src, java.util.regex.Pattern pattern, String replacement) {
        boolean[] masked = computeCommentMask(src);
        var m = pattern.matcher(src);
        StringBuilder out = null;
        int lastEnd = 0;
        while (m.find()) {
            if (masked[m.start()]) {
                continue;
            }
            if (out == null) {
                out = new StringBuilder(src.length() + replacement.length());
            }
            out.append(src, lastEnd, m.start()).append(replacement);
            lastEnd = m.end();
        }
        if (out == null) {
            return src;
        }
        return out.append(src, lastEnd, src.length()).toString();
    }

    private static boolean shouldWrapMrt(RenderPipeline renderPipeline, Identifier fragId, String fshSrc) {
        if (!HybridConfig.ENABLED
                || !hasUncommented(fshSrc, OUT_FRAG_COLOR_PATTERN)
                || !hasUncommented(fshSrc, VOID_MAIN_PATTERN)) {
            return false;
        }
        return !hasAnySegment(renderPipeline.getLocation().getPath(), MRT_EXCLUDED_SEGMENTS)
                && !hasAnySegment(fragId.getPath(), MRT_EXCLUDED_SEGMENTS);
    }

    private static String insertAfterVersion(String src, String insertion, boolean bumpTo450) {
        var m = VERSION_LINE_PATTERN.matcher(src);
        if (!m.find()) {
            return insertion + "\n" + src;
        }
        int lineEnd = m.end();
        if (lineEnd < src.length() && src.charAt(lineEnd) == '\r') {
            lineEnd++;
        }
        if (lineEnd < src.length() && src.charAt(lineEnd) == '\n') {
            lineEnd++;
        }
        String versionLine = src.substring(0, lineEnd);
        if (bumpTo450) {
            int ver = Integer.parseInt(m.group(1));
            if (ver < 450) {
                String trailing = m.group(2);
                int commentIdx = trailing.indexOf("//");
                String suffix = commentIdx >= 0 ? " " + trailing.substring(commentIdx) : "";
                versionLine = src.substring(0, m.start()) + "#version 450" + suffix + "\n";
            }
        }
        return versionLine + insertion + src.substring(lineEnd);
    }

    private static String injectHybridSkyLightOutput(String vshSrc) {
        if (vshSrc.contains("_hybridSkyLight")) {
            return vshSrc;
        }
        String withOut = insertAfterVersion(vshSrc, "out float _hybridSkyLight;\n", false);
        int[] mainSpan = findUncommented(withOut, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return vshSrc;
        }
        String renamed = withOut.substring(0, mainSpan[0])
                + "void _hybrid_orig_vs_main() {"
                + withOut.substring(mainSpan[1]);
        return renamed + """

                void main() {
                    _hybridSkyLight = clamp(float(UV2.y) * (1.0 / 240.0), 0.0, 1.0);
                    _hybrid_orig_vs_main();
                }
                """;
    }

    private static String injectHybridCamKeepAlive(String fshSrc) {
        String withUbo = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO, false);
        int[] mainSpan = findUncommented(withUbo, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return fshSrc;
        }
        String renamed = withUbo.substring(0, mainSpan[0])
                + "void _orig_main() {"
                + withUbo.substring(mainSpan[1]);
        return renamed + """

                void main() {
                    _orig_main();
                    if (HybridRenderSize4.x < -1.0) {
                        fragColor.r += HybridCamDelta4.x + HybridMovingEntityMeta.x + HybridMovingEntities[0].x;
                    }
                }
                """;
    }

    private static String buildMrtFragmentShader(
            RenderPipeline renderPipeline, Identifier fragId, String fshSrc, boolean hasUv2SkyLight) {
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragId.getPath();
        boolean isEntityShadow = hasAnySegment(pipePath, MRT_ENTITY_SHADOW_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SHADOW_SEGMENTS);
        boolean hasLightMap = hasUncommented(fshSrc, IN_LIGHTMAP_COLOR_PATTERN);
        boolean isFullEmissive = hasAnySegment(pipePath, MRT_FULL_EMISSIVE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_FULL_EMISSIVE_SEGMENTS);
        boolean isParticle = hasAnySegment(pipePath, MRT_PARTICLE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_PARTICLE_SEGMENTS);
        boolean isEntity = !isParticle && !isEntityShadow
                && (hasAnySegment(pipePath, MRT_ENTITY_SEGMENTS) || hasAnySegment(fragPath, MRT_ENTITY_SEGMENTS));
        boolean forceOpaqueAlpha = renderPipeline.getBlendFunction().isEmpty();

        StringBuilder defines = new StringBuilder();
        if (hasUv2SkyLight) {
            defines.append("#define HYBRID_HAS_UV2_SKYLIGHT 1\n");
            defines.append("in float _hybridSkyLight;\n");
        }
        if (hasLightMap) {
            defines.append("#define HYBRID_HAS_LIGHTMAP 1\n");
        }
        if (isFullEmissive) {
            defines.append("#define HYBRID_FULL_EMISSIVE 1\n");
        }
        if (isParticle) {
            defines.append("#define HYBRID_IS_PARTICLE 1\n");
        }
        if (isEntity) {
            defines.append("#define HYBRID_IS_ENTITY 1\n");
        }
        if (forceOpaqueAlpha) {
            defines.append("#define HYBRID_OPAQUE_ALPHA 1\n");
        }
        if (isEntityShadow) {
            defines.append("#define HYBRID_DISCARD_SHADOW 1\n");
        }

        String src = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO + defines, true);
        int[] fragOutSpan = findUncommented(src, OUT_FRAG_COLOR_PATTERN);
        if (fragOutSpan != null) {
            src = src.substring(0, fragOutSpan[0]) + """
                    vec4 fragColor;
                    layout(location = 0) out vec4 _mrtAlbedo;
                    layout(location = 1) out vec4 _mrtNormalMat;
                    layout(location = 2) out vec2 _mrtMotion;
                    layout(location = 3) out vec4 _mrtEmissive;
                    """ + src.substring(fragOutSpan[1]);
        }
        src = replaceUncommentedAll(src, MUL_LIGHTMAP_PATTERN, "/* hybrid: unlit */");

        int[] mainSpan = findUncommented(src, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return src;
        }
        String fogMacro = "#define apply_fog(inC, sd, cd, es, ee, rs, re, fc) ((fc.a < -10.0) ? vec4(sd + cd + es + ee + rs + re) : (inC))\n";
        src = src.substring(0, mainSpan[0]) + fogMacro + "void _orig_main() {" + src.substring(mainSpan[1]);

        return src + """

                void main() {
                #ifndef HYBRID_DISCARD_SHADOW
                    vec2 _uv = gl_FragCoord.xy / max(HybridRenderSize4.xy, vec2(1.0));
                    vec4 _clip = vec4(_uv.x * 2.0 - 1.0, 1.0 - _uv.y * 2.0, gl_FragCoord.z, 1.0);
                    vec4 _worldH = InvCurrMVP * _clip;
                    float _wSafe = abs(_worldH.w) > 1e-6 ? _worldH.w : 1e-6;
                    vec3 _camRel = _worldH.xyz / _wSafe;
                    vec3 _dpdx = dFdx(_camRel);
                    vec3 _dpdy = dFdy(_camRel);
                #endif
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
                    vec3 _N = cross(_dpdx, _dpdy);
                    float _nLen = length(_N);
                    _N = _nLen > 1e-10 ? (_N / _nLen) : vec3(0.0, 1.0, 0.0);
                    float _camLen = length(_camRel);
                    if (_camLen > 1e-6) {
                        vec3 _V = -_camRel / _camLen;
                        if (dot(_N, _V) < 0.0) {
                            _N = -_N;
                        }
                    }

                    vec3 _entityDelta = vec3(0.0);
                #ifdef HYBRID_IS_ENTITY
                    int _entCnt = int(HybridMovingEntityMeta.x + 0.5);
                    if (_entCnt > 0) {
                        int _lim = min(_entCnt, 32);
                        for (int _ei = 0; _ei < _lim; ++_ei) {
                            vec3 _emin = HybridMovingEntities[_ei * 3].xyz;
                            vec3 _emax = HybridMovingEntities[_ei * 3 + 1].xyz;
                            if (all(greaterThanEqual(_camRel, _emin)) && all(lessThanEqual(_camRel, _emax))) {
                                _entityDelta = HybridMovingEntities[_ei * 3 + 2].xyz;
                                break;
                            }
                        }
                    }
                #endif

                    vec4 _prevClip = PrevUnjitteredVP * vec4(_camRel - _entityDelta + HybridCamDelta4.xyz, 1.0);
                    vec2 _currUV = _uv + HybridRenderSize4.zw;
                    vec2 _motion;
                    if (_prevClip.w > 1e-5) {
                        vec2 _prevUV = vec2(_prevClip.x, -_prevClip.y) / _prevClip.w * 0.5 + 0.5;
                        _motion = clamp(_currUV - _prevUV, vec2(-16.0), vec2(16.0));
                    } else {
                        _motion = vec2(2.0, 2.0);
                    }

                    uint _matId = 1u;
                #ifdef HYBRID_IS_PARTICLE
                    _matId = 0u;
                #elif defined(HYBRID_IS_ENTITY)
                    _matId = 8u;
                #endif
                    float _skyLight = 1.0;
                    vec3 _emit = vec3(0.0);
                    float _emitA = 0.0;

                #ifdef HYBRID_HAS_UV2_SKYLIGHT
                    _skyLight = clamp(_hybridSkyLight, 0.0, 1.0);
                #elif defined(HYBRID_HAS_LIGHTMAP)
                    _skyLight = clamp((lightMapColor.b - 0.05) / 0.90, 0.0, 1.0);
                #endif

                #ifdef EMISSIVE
                    if (dot(fragColor.rgb, vec3(1.0)) < 0.02 && fragColor.a < 0.05) {
                        discard;
                    }
                #ifndef HYBRID_IS_ENTITY
                    _matId = 4u;
                #endif
                    _emit = pow(max(fragColor.rgb, vec3(0.0)), vec3(2.2)) * 2.5;
                    _emitA = 1.0;
                #elif defined(HYBRID_FULL_EMISSIVE)
                #ifndef HYBRID_IS_ENTITY
                    _matId = 4u;
                #endif
                    _emit = pow(max(fragColor.rgb, vec3(0.0)), vec3(2.2)) * 2.2;
                    _emitA = 1.0;
                #endif

                    float _outAlpha = fragColor.a;
                #ifdef HYBRID_OPAQUE_ALPHA
                    _outAlpha = 1.0;
                #endif

                    _mrtAlbedo = vec4(fragColor.rgb, _outAlpha);
                    _mrtNormalMat = vec4(_N, float(_matId) + floor(_skyLight * 15.0 + 0.5) * (1.0 / 16.0));
                    _mrtMotion = _motion;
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
                Uniform.Info metaInfo = Uniform.createUniformInfo("vec4", "HybridMovingEntityMeta");
                metaInfo.setupSupplier();
                camStruct.addUniform(metaInfo);
                Uniform.Info entInfo = Uniform.createUniformInfoArray("vec4", "HybridMovingEntities", 4, 96 * 4);
                entInfo.setupSupplier();
                camStruct.addUniform(entInfo);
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
