package net.vulkanmod.vulkan.hybrid;

import net.fabricmc.loader.api.FabricLoader;
import net.vulkanmod.Initializer;
import net.vulkanmod.config.Platform;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.queue.Queue;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.Set;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Manages Step 7 temporal upscaling (FSR 3.1 primary, DLSS 3 optional via NGX,
 * bilinear fallback when disabled/unavailable). Exposure, bloom, and AgX tonemap
 * presentation live in {@link PostProcessManager}.
 */
public class UpscalerManager {

    private static final int PARAMS_BYTES = 48; // HYBRID_UPSCALER_PARAMS_FIELDS (used by upscale_fallback.comp)

    private int renderWidth;
    private int renderHeight;
    private int displayWidth;
    private int displayHeight;

    private VulkanImage depthR32f;
    private VulkanImage reactiveMask;
    private VulkanImage upscaledHdr;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private ComputePipeline fallbackPipeline;
    private StorageBufferDescriptor fParamsDesc;
    private ImageDescriptor fInHdrDesc;
    private ImageDescriptor fOutHdrDesc;

    private ComputePipeline extractReactivePipeline;
    private ImageDescriptor erInHdrDesc;
    private ImageDescriptor erOutReactiveDesc;
    private ImageDescriptor erNormalDesc;
    private ImageDescriptor erPrevNormalDesc;
    private ImageDescriptor erMotionDesc;

    private long nativeHandle = 0L;
    private int activeMode = NativeUpscaler.MODE_NONE;
    private String activeInfo = "BilinearFallback";
    private boolean forceReset = true;
    private long lastFrameNs = 0L;

    public void init(int renderWidth, int renderHeight, int displayWidth, int displayHeight, int framesNum) {
        this.renderWidth = Math.max(1, renderWidth);
        this.renderHeight = Math.max(1, renderHeight);
        this.displayWidth = Math.max(1, displayWidth);
        this.displayHeight = Math.max(1, displayHeight);

        initNativeContext();
        createTargets();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid UpscalerParams", PARAMS_BYTES, framesNum);
        createPipelines();
    }

    private void createTargets() {
        boolean needFsrInputs = (this.activeMode == NativeUpscaler.MODE_FSR3);
        int fsrInputW = needFsrInputs ? this.renderWidth : 1;
        int fsrInputH = needFsrInputs ? this.renderHeight : 1;
        this.depthR32f = HybridResourceUtil.createComputeTarget2D(
                "Hybrid UpscalerDepthR32f", fsrInputW, fsrInputH, VK_FORMAT_R32_SFLOAT, false, true);

        boolean needReactiveMask = (this.activeMode == NativeUpscaler.MODE_FSR3);
        int reactiveW = needReactiveMask ? this.renderWidth : 1;
        int reactiveH = needReactiveMask ? this.renderHeight : 1;
        this.reactiveMask = VulkanImage.builder(reactiveW, reactiveH)
                .setName("Hybrid UpscalerReactiveMask")
                .setFormat(VK_FORMAT_R8_UNORM)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();

        this.upscaledHdr = VulkanImage.builder(this.displayWidth, this.displayHeight)
                .setName("Hybrid UpscaledHdr")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();

        this.forceReset = true;
    }

    public void requestReset() {
        this.forceReset = true;
    }

    private void createPipelines() {
        this.fParamsDesc = new StorageBufferDescriptor(0, "UpscaleParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fInHdrDesc = new ImageDescriptor(1, "sampler2D", "inHdrColor", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fOutHdrDesc = new ImageDescriptor(2, "image2D", "outUpscaledHdr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.fallbackPipeline = ComputePipeline.builder("upscale_fallback")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/upscale_fallback.comp")
                .addStorageBuffer(this.fParamsDesc)
                .addImageDescriptor(this.fInHdrDesc)
                .addImageDescriptor(this.fOutHdrDesc)
                .build();

        this.erInHdrDesc = new ImageDescriptor(0, "sampler2D", "inHdrColor", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.erOutReactiveDesc = new ImageDescriptor(1, "image2D", "outReactiveMask", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.erNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.erPrevNormalDesc = new ImageDescriptor(3, "sampler2D", "prevNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.erMotionDesc = new ImageDescriptor(4, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.extractReactivePipeline = ComputePipeline.builder("extract_reactive")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/extract_reactive.comp")
                .addImageDescriptor(this.erInHdrDesc)
                .addImageDescriptor(this.erOutReactiveDesc)
                .addImageDescriptor(this.erNormalDesc)
                .addImageDescriptor(this.erPrevNormalDesc)
                .addImageDescriptor(this.erMotionDesc)
                .build();
    }

    private void initNativeContext() {
        destroyNativeContext();
        if (HybridConfig.UPSCALER_MODE == HybridConfig.UpscalerMode.NONE || !NativeUpscaler.isLoaded()) {
            this.activeMode = NativeUpscaler.MODE_NONE;
            this.activeInfo = "BilinearFallback";
            Initializer.LOGGER.info("[UpscalerManager] Active upscaler = {}", this.activeInfo);
            return;
        }

        int requested = HybridConfig.UPSCALER_MODE == HybridConfig.UpscalerMode.DLSS
                ? NativeUpscaler.MODE_DLSS
                : NativeUpscaler.MODE_FSR3;
        int queueFamily = Queue.getQueueFamilies().graphicsFamily;
        long queueHandle = DeviceManager.getGraphicsQueue().vkQueue().address();
        String dlssPluginPath = requested == NativeUpscaler.MODE_DLSS
                ? NativeUpscaler.resolveDlssPluginPath()
                : "";
        if (requested == NativeUpscaler.MODE_DLSS && dlssPluginPath.isEmpty()) {
            String pluginName = NativeUpscaler.getExpectedDlssPluginFileName();
            String runtimeHint = Platform.isWindows() ? " and nvngx_dlss.dll" : "";
            Path dlssDir = FabricLoader.getInstance()
                    .getGameDir()
                    .resolve("config")
                    .resolve("vulkanmod")
                    .resolve("dlss")
                    .toAbsolutePath()
                    .normalize();
            Initializer.LOGGER.warn(
                    "[UpscalerManager] DLSS requested, but {} was not found. Place {}{} into {} (or config/vulkanmod/, mods/, natives/), or set -Dvulkanmod.hybrid.dlssPluginPath.",
                    pluginName, pluginName, runtimeHint, dlssDir);
        }
        String dlssLibDir = requested == NativeUpscaler.MODE_DLSS
                ? NativeUpscaler.resolveDlssLibDir(dlssPluginPath)
                : "";
        String appDir = (requested == NativeUpscaler.MODE_DLSS && !dlssPluginPath.isEmpty())
                ? prepareNgxCacheDir()
                : "";

        this.nativeHandle = NativeUpscaler.createContext(
                requested,
                Vulkan.getVkInstance(),
                DeviceManager.physicalDevice,
                DeviceManager.vkDevice,
                queueFamily,
                queueHandle,
                this.renderWidth,
                this.renderHeight,
                this.displayWidth,
                this.displayHeight,
                appDir,
                dlssLibDir,
                HybridConfig.DLSS_PRESET,
                dlssPluginPath,
                HybridConfig.NGX_DEBUG_LOGGING
        );
        if (this.nativeHandle != 0L) {
            this.activeMode = NativeUpscaler.getActiveMode(this.nativeHandle);
            String rawInfo = NativeUpscaler.getActiveInfo(this.nativeHandle);
            if (this.activeMode == NativeUpscaler.MODE_FSR3) {
                String label = rawInfo.startsWith("FSR") ? rawInfo : ("FSR " + rawInfo);
                this.activeInfo = (requested == NativeUpscaler.MODE_DLSS)
                        ? (label + " (DLSS fallback)")
                        : label;
                if (requested == NativeUpscaler.MODE_DLSS && !dlssPluginPath.isEmpty()) {
                    String runtimeName = Platform.isWindows() ? "nvngx_dlss.dll" : "libnvidia-ngx-dlss.so.*";
                    Initializer.LOGGER.warn(
                            "[UpscalerManager] DLSS init fell back to FSR 3 (plugin={}, libDir={}). Make sure {} is placed in {} (or set -Dvulkanmod.hybrid.dlssLibDir / VULKANMOD_DLSS_LIB_DIR); check stderr for [DLSS] details.",
                            dlssPluginPath, dlssLibDir, runtimeName, dlssLibDir);
                }
            } else {
                this.activeInfo = rawInfo;
            }
        } else {
            this.activeMode = NativeUpscaler.MODE_NONE;
            this.activeInfo = "BilinearFallback";
        }
        Initializer.LOGGER.info("[UpscalerManager] Active upscaler = {} ({}x{} -> {}x{})",
                this.activeInfo, this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight);
        this.forceReset = true;
    }

    private static String prepareNgxCacheDir() {
        Path cacheDir = FabricLoader.getInstance()
                .getGameDir()
                .resolve("cache/vulkanmod/ngx")
                .toAbsolutePath();
        Set<PosixFilePermission> perms = PosixFilePermissions.fromString("rwx------");
        try {
            try {
                Files.createDirectories(cacheDir, PosixFilePermissions.asFileAttribute(perms));
            } catch (UnsupportedOperationException e) {
                Files.createDirectories(cacheDir);
            }
            try {
                Files.setPosixFilePermissions(cacheDir, perms);
            } catch (UnsupportedOperationException | IOException ignored) {
            }
            return cacheDir.toString();
        } catch (IOException e) {
            Initializer.LOGGER.warn("[UpscalerManager] Failed to create NGX cache dir {}: {}", cacheDir, e.getMessage());
            return "";
        }
    }

    private void destroyNativeContext() {
        if (this.nativeHandle != 0L) {
            NativeUpscaler.destroyContext(this.nativeHandle);
            this.nativeHandle = 0L;
        }
    }

    public void reinitBackend() {
        Vulkan.waitIdle();
        freeTargets();
        initNativeContext();
        createTargets();
        this.forceReset = true;
    }

    public void resize(int newRenderW, int newRenderH, int newDisplayW, int newDisplayH) {
        int rw = Math.max(1, newRenderW);
        int rh = Math.max(1, newRenderH);
        int dw = Math.max(1, newDisplayW);
        int dh = Math.max(1, newDisplayH);
        if (rw == this.renderWidth && rh == this.renderHeight
                && dw == this.displayWidth && dh == this.displayHeight) {
            return;
        }
        Vulkan.waitIdle();
        freeTargets();

        this.renderWidth = rw;
        this.renderHeight = rh;
        this.displayWidth = dw;
        this.displayHeight = dh;

        if (this.nativeHandle != 0L && NativeUpscaler.resizeContext(this.nativeHandle, rw, rh, dw, dh)) {
            this.forceReset = true;
        } else {
            destroyNativeContext();
            initNativeContext();
        }
        createTargets();
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid UpscalerParams", PARAMS_BYTES, newFramesNum);
        }
    }

    public void upscale(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage hdrColor,
            float jitterX,
            float jitterY,
            float fovVerticalRad,
            boolean cameraCut
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || hdrColor == null) {
            return;
        }

        writeUpscaleParams(paramsBuf);

        long nowNs = System.nanoTime();
        float frameTimeMs = this.lastFrameNs != 0L
                ? Math.clamp((nowNs - this.lastFrameNs) / 1_000_000.0f, 1.0f, 100.0f)
                : 16.67f;
        this.lastFrameNs = nowNs;

        boolean reset = this.forceReset || cameraCut;
        this.forceReset = false;

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.UPSCALER);
        Renderer.pushDebugSection("Hybrid_Upscaler");
        boolean upscaledByNative = false;
        try (MemoryStack stack = stackPush()) {
            if (this.nativeHandle != 0L) {
                boolean isDlss = (this.activeMode == NativeUpscaler.MODE_DLSS);
                // Note: dlss_backend.cpp passes rw=false for color/depth/motion and rw=true for output.
                // NGX/DLSS expects GENERAL layout on active inputs on current Linux drivers; we keep
                // GENERAL here for VVL/driver compatibility and unconditionally restore
                // SHADER_READ_ONLY_OPTIMAL in the finally block below even if dispatch returns false or throws.
                // (FSR 3 always uses SHADER_READ_ONLY_OPTIMAL / PIXEL_COMPUTE_READ for inputs.)
                int inputLayout = isDlss
                        ? VK_IMAGE_LAYOUT_GENERAL
                        : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                boolean depthTransitioned = false;
                boolean hdrTransitioned = false;
                boolean motionTransitioned = false;
                boolean upscaledTransitioned = false;
                try {
                    long reactiveImg = 0L;
                    long reactiveView = 0L;
                    int reactiveFmt = VK_FORMAT_UNDEFINED;
                    if (!isDlss && this.reactiveMask != null && this.extractReactivePipeline != null
                            && this.reactiveMask.width == this.renderWidth && this.reactiveMask.height == this.renderHeight) {
                        ensureComputeReadLayout(stack, cmd, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        ensureComputeReadLayout(stack, cmd, gbuffer.getMotion(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        ensureComputeReadLayout(stack, cmd, gbuffer.getNormalMat(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        ensureComputeReadLayout(stack, cmd, gbuffer.getPrevNormalMat(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        transitionToLayout(
                                stack, cmd, this.reactiveMask,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                VK_IMAGE_LAYOUT_GENERAL
                        );
                        this.erInHdrDesc.setImage(hdrColor);
                        this.erOutReactiveDesc.setImage(this.reactiveMask);
                        this.erNormalDesc.setImage(gbuffer.getNormalMat());
                        this.erPrevNormalDesc.setImage(gbuffer.getPrevNormalMat());
                        this.erMotionDesc.setImage(gbuffer.getMotion());
                        int rx = HybridResourceUtil.divUp(this.renderWidth, 8);
                        int ry = HybridResourceUtil.divUp(this.renderHeight, 8);
                        this.extractReactivePipeline.dispatch(cmd, frameIndex, rx, ry, 1);

                        transitionToLayout(
                                stack, cmd, this.reactiveMask,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                        );
                        reactiveImg = this.reactiveMask.getId();
                        reactiveView = this.reactiveMask.getImageView();
                        reactiveFmt = this.reactiveMask.format;
                    }

                    VulkanImage depthInput = gbuffer.getDepth();
                    if (!isDlss && this.depthR32f != null && this.depthR32f.width == this.renderWidth && this.depthR32f.height == this.renderHeight) {
                        // depthR32f was already written and transitioned to SHADER_READ_ONLY_OPTIMAL by volumetric_composite.comp
                        ensureComputeReadLayout(stack, cmd, this.depthR32f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        depthInput = this.depthR32f;
                    } else {
                        ensureComputeReadLayout(stack, cmd, gbuffer.getDepth(), inputLayout);
                        depthTransitioned = isDlss;
                    }

                    ensureComputeReadLayout(stack, cmd, hdrColor, inputLayout);
                    hdrTransitioned = isDlss;
                    ensureComputeReadLayout(stack, cmd, gbuffer.getMotion(), inputLayout);
                    motionTransitioned = isDlss;
                    transitionToLayout(
                            stack, cmd, this.upscaledHdr,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                            VK_ACCESS_2_SHADER_READ_BIT_KHR,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                            VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR,
                            VK_IMAGE_LAYOUT_GENERAL
                    );
                    upscaledTransitioned = true;

                    upscaledByNative = NativeUpscaler.dispatch(
                            this.nativeHandle,
                            cmd.address(),
                            hdrColor.getId(), hdrColor.getImageView(), hdrColor.format,
                            depthInput.getId(), depthInput.getImageView(), depthInput.format,
                            gbuffer.getMotion().getId(), gbuffer.getMotion().getImageView(), gbuffer.getMotion().format,
                            this.upscaledHdr.getId(), this.upscaledHdr.getImageView(), this.upscaledHdr.format,
                            this.renderWidth, this.renderHeight,
                            this.displayWidth, this.displayHeight,
                            jitterX, jitterY,
                            -(float) this.renderWidth, -(float) this.renderHeight,
                            HybridConfig.SHARPNESS,
                            frameTimeMs,
                            1.0f,
                            0.05f,
                            Float.MAX_VALUE,
                            fovVerticalRad,
                            reset,
                            reactiveImg, reactiveView, reactiveFmt
                    );
                } finally {
                    // Native SDKs leave upscaledHdr in GENERAL; DLSS inputs must also be restored unconditionally.
                    if (upscaledTransitioned) {
                        this.upscaledHdr.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                    }
                    if (isDlss) {
                        if (hdrTransitioned) {
                            hdrColor.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                            restoreFromNativeToShaderRead(stack, cmd, hdrColor);
                        }
                        if (depthTransitioned) {
                            gbuffer.getDepth().setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                            restoreFromNativeToShaderRead(stack, cmd, gbuffer.getDepth());
                        }
                        if (motionTransitioned) {
                            gbuffer.getMotion().setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                            restoreFromNativeToShaderRead(stack, cmd, gbuffer.getMotion());
                        }
                    }
                }
            }

            if (!upscaledByNative) {
                ensureComputeReadLayout(stack, cmd, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                transitionToLayout(
                        stack, cmd, this.upscaledHdr,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                        VK_IMAGE_LAYOUT_GENERAL
                );
                this.fParamsDesc.setBuffer(paramsBuf);
                this.fInHdrDesc.setImage(hdrColor);
                this.fOutHdrDesc.setImage(this.upscaledHdr);
                int gx = HybridResourceUtil.divUp(this.displayWidth, 8);
                int gy = HybridResourceUtil.divUp(this.displayHeight, 8);
                this.fallbackPipeline.dispatch(cmd, frameIndex, gx, gy, 1);
            }

            // Native SDKs leave upscaledHdr in GENERAL; ensure shader-read layout for exposure, tonemap, and fragment present.
            long upSrcStage = upscaledByNative
                    ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR
                    : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
            long upSrcAccess = upscaledByNative
                    ? VK_ACCESS_2_MEMORY_WRITE_BIT_KHR
                    : VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
            transitionToLayout(
                    stack, cmd, this.upscaledHdr,
                    upSrcStage,
                    upSrcAccess,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
        } finally {
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.UPSCALER);
        }
    }

    private void writeUpscaleParams(StorageBuffer paramsBuf) {
        this.paramWriter.reset(paramsBuf)
                .putIVec4(this.displayWidth, this.displayHeight, this.renderWidth, this.renderHeight)
                .padTo(PARAMS_BYTES)
                .finish(PARAMS_BYTES);
    }

    public float getLastAdaptedExposure() {
        HybridWorldRenderer hybrid = HybridWorldRenderer.getInstance();
        PostProcessManager pp = hybrid != null ? hybrid.getPostProcessManager() : null;
        return pp != null ? pp.getLastAdaptedExposure() : 0.85f;
    }

    public float getLastAvgLum() {
        HybridWorldRenderer hybrid = HybridWorldRenderer.getInstance();
        PostProcessManager pp = hybrid != null ? hybrid.getPostProcessManager() : null;
        return pp != null ? pp.getLastAvgLum() : 0.0f;
    }

    private static void restoreFromNativeToShaderRead(MemoryStack stack, VkCommandBuffer cmd, VulkanImage img) {
        int cur = img.getCurrentLayout();
        if (cur == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }
        long srcStage = (cur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR;
        long srcAccess = (cur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? 0L
                : VK_ACCESS_2_MEMORY_WRITE_BIT_KHR;
        img.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                cur, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private static void ensureComputeReadLayout(MemoryStack stack, VkCommandBuffer cmd, VulkanImage img, int targetLayout) {
        int cur = img.getCurrentLayout();
        if (cur == targetLayout) {
            return;
        }
        long srcStage = (cur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                   | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                   | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR
                   | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                   | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                   | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
        long srcAccess = (cur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? 0L
                : (VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                   | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                   | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
                   | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
        long dstStage = (targetLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
        img.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                dstStage, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                cur, targetLayout
        );
    }

    private static void transitionToLayout(
            MemoryStack stack,
            VkCommandBuffer cmd,
            VulkanImage img,
            long srcStage,
            long srcAccess,
            long dstStage,
            long dstAccess,
            int newLayout
    ) {
        int old = img.getCurrentLayout();
        if (old == VK_IMAGE_LAYOUT_UNDEFINED) {
            srcStage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
            srcAccess = 0L;
        }
        img.transitionLayout2(stack, cmd, srcStage, srcAccess, dstStage, dstAccess, old, newLayout);
    }

    public VulkanImage getDepthR32f() {
        return this.depthR32f;
    }

    public VulkanImage getUpscaledHdr() {
        return this.upscaledHdr;
    }

    public String getActiveInfo() {
        return this.activeInfo;
    }

    private void freeTargets() {
        this.depthR32f = HybridResourceUtil.freeImage(this.depthR32f);
        this.reactiveMask = HybridResourceUtil.freeImage(this.reactiveMask);
        this.upscaledHdr = HybridResourceUtil.freeImage(this.upscaledHdr);
    }

    public void cleanUp() {
        destroyNativeContext();
        this.fallbackPipeline = HybridResourceUtil.cleanUpPipeline(this.fallbackPipeline);
        this.extractReactivePipeline = HybridResourceUtil.cleanUpPipeline(this.extractReactivePipeline);
        freeTargets();
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
    }
}
