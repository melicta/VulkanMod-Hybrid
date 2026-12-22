package net.vulkanmod.vulkan.hybrid;

import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.queue.Queue;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;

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
 * bilinear fallback when disabled/unavailable) and native-resolution AgX tonemapping.
 */
public class UpscalerManager {

    private static final int PARAMS_BYTES = 48; // ivec4 displayAndRenderSize + vec4 exposureParams + ivec4 swapchainFlags
    private static final float EXPOSURE_SCALE = 0.85f;

    private int renderWidth;
    private int renderHeight;
    private int displayWidth;
    private int displayHeight;

    private VulkanImage depthR32f;
    private VulkanImage reactiveMask;
    private VulkanImage upscaledHdr;
    private VulkanImage ldrDisplay;
    private VulkanImage bloomMip0;
    private VulkanImage bloomMip1;
    private VulkanImage bloomMip2;
    private VulkanImage bloomUp1;
    private VulkanImage bloomUp0;

    private StorageBuffer[] paramsBuffers;
    private StorageBuffer exposureStateBuffer;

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

    private ComputePipeline exposurePipeline;
    private StorageBufferDescriptor eParamsDesc;
    private ImageDescriptor eInHdrDesc;
    private StorageBufferDescriptor eStateDesc;

    private ComputePipeline bloomDownPipeline;
    private StorageBufferDescriptor bdParamsDesc;
    private ImageDescriptor bdInDesc;
    private ImageDescriptor bdOutDesc;

    private ComputePipeline bloomUpPipeline;
    private ImageDescriptor buLowDesc;
    private ImageDescriptor buHighDesc;
    private ImageDescriptor buOutDesc;

    private ComputePipeline tonemapPipeline;
    private StorageBufferDescriptor tParamsDesc;
    private ImageDescriptor tInHdrDesc;
    private ImageDescriptor tOutLdrDesc;
    private StorageBufferDescriptor tExposureDesc;
    private ImageDescriptor tInBloomDesc;

    private final VulkanImage[] bloomReadBatch = new VulkanImage[1];
    private final VulkanImage[] bloomWriteBatch = new VulkanImage[1];

    private long nativeHandle = 0L;
    private int activeMode = NativeUpscaler.MODE_NONE;
    private String activeInfo = "BilinearFallback";
    private boolean forceReset = true;
    private boolean pendingExposureReset = true;
    private long lastFrameNs = 0L;
    private float lastFrameTimeSec = 1.0f / 60.0f;

    public void init(int renderWidth, int renderHeight, int displayWidth, int displayHeight, int framesNum) {
        this.renderWidth = Math.max(1, renderWidth);
        this.renderHeight = Math.max(1, renderHeight);
        this.displayWidth = Math.max(1, displayWidth);
        this.displayHeight = Math.max(1, displayHeight);

        initNativeContext();
        createTargets();
        allocateParamsBuffers(framesNum);
        createPipelines();
    }

    private void createTargets() {
        boolean needFsrInputs = (this.activeMode == NativeUpscaler.MODE_FSR3);
        int fsrInputW = needFsrInputs ? this.renderWidth : 1;
        int fsrInputH = needFsrInputs ? this.renderHeight : 1;
        this.depthR32f = VulkanImage.builder(fsrInputW, fsrInputH)
                .setName("Hybrid UpscalerDepthR32f")
                .setFormat(VK_FORMAT_R32_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();

        this.reactiveMask = VulkanImage.builder(fsrInputW, fsrInputH)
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
                        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();

        // Always allocate the 1x1 dummy so toggling DEBUG_VIEW away from LIT at runtime never binds null.
        this.ldrDisplay = VulkanImage.builder(1, 1)
                .setName("Hybrid LdrDisplayDummy")
                .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();

        int bw0 = Math.max(1, this.renderWidth / 2);
        int bh0 = Math.max(1, this.renderHeight / 2);
        int bw1 = Math.max(1, bw0 / 2);
        int bh1 = Math.max(1, bh0 / 2);
        int bw2 = Math.max(1, bw1 / 2);
        int bh2 = Math.max(1, bh1 / 2);
        this.bloomMip0 = createBloomTarget("Hybrid BloomMip0", bw0, bh0);
        this.bloomMip1 = createBloomTarget("Hybrid BloomMip1", bw1, bh1);
        this.bloomMip2 = createBloomTarget("Hybrid BloomMip2", bw2, bh2);
        this.bloomUp1 = createBloomTarget("Hybrid BloomUp1", bw1, bh1);
        this.bloomUp0 = createBloomTarget("Hybrid BloomUp0", bw0, bh0);
        this.forceReset = true;
    }

    private static VulkanImage createBloomTarget(String name, int w, int h) {
        return VulkanImage.builder(w, h)
                .setName(name)
                .setFormat(VK_FORMAT_B10G11R11_UFLOAT_PACK32)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new StorageBuffer[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.paramsBuffers[i] = new StorageBuffer("Hybrid UpscalerParams_" + i, PARAMS_BYTES, MemoryTypes.HOST_MEM);
        }
        if (this.exposureStateBuffer == null) {
            this.exposureStateBuffer = new StorageBuffer("Hybrid ExposureState", 16, MemoryTypes.HOST_MEM);
            resetExposureState();
        }
    }

    public void requestReset(boolean resetExposure) {
        this.forceReset = true;
        if (resetExposure) {
            this.pendingExposureReset = true;
            this.lastFrameNs = 0L;
        }
    }

    private void resetExposureState() {
        if (this.exposureStateBuffer != null) {
            long ptr = this.exposureStateBuffer.getDataPtr();
            MemoryUtil.memPutFloat(ptr, EXPOSURE_SCALE);
            MemoryUtil.memPutFloat(ptr + 4L, 0.26f);
            MemoryUtil.memPutFloat(ptr + 8L, 0.0f);
            MemoryUtil.memPutFloat(ptr + 12L, 1.90f);
        }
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

        this.eParamsDesc = new StorageBufferDescriptor(0, "ExposureParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.eInHdrDesc = new ImageDescriptor(1, "sampler2D", "inUpscaledHdr", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.eStateDesc = new StorageBufferDescriptor(2, "ExposureState", VK_SHADER_STAGE_COMPUTE_BIT);

        this.exposurePipeline = ComputePipeline.builder("exposure_adapt")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/exposure_adapt.comp")
                .addStorageBuffer(this.eParamsDesc)
                .addImageDescriptor(this.eInHdrDesc)
                .addStorageBuffer(this.eStateDesc)
                .build();

        this.bdParamsDesc = new StorageBufferDescriptor(0, "BloomParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.bdInDesc = new ImageDescriptor(1, "sampler2D", "inSrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bdOutDesc = new ImageDescriptor(2, "image2D", "outDst", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.bloomDownPipeline = ComputePipeline.builder("bloom_down")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/bloom_downsample.comp")
                .addStorageBuffer(this.bdParamsDesc)
                .addImageDescriptor(this.bdInDesc)
                .addImageDescriptor(this.bdOutDesc)
                .build();

        this.buLowDesc = new ImageDescriptor(0, "sampler2D", "inLowMip", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.buHighDesc = new ImageDescriptor(1, "sampler2D", "inHighMip", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.buOutDesc = new ImageDescriptor(2, "image2D", "outUp", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.bloomUpPipeline = ComputePipeline.builder("bloom_up")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/bloom_upsample.comp")
                .addImageDescriptor(this.buLowDesc)
                .addImageDescriptor(this.buHighDesc)
                .addImageDescriptor(this.buOutDesc)
                .build();

        this.tParamsDesc = new StorageBufferDescriptor(0, "TonemapParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tInHdrDesc = new ImageDescriptor(1, "sampler2D", "inUpscaledHdr", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tOutLdrDesc = new ImageDescriptor(2, "image2D", "outLdrDisplay", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tExposureDesc = new StorageBufferDescriptor(3, "ExposureState", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tInBloomDesc = new ImageDescriptor(4, "sampler2D", "inBloom", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.tonemapPipeline = ComputePipeline.builder("tonemap")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/tonemap.comp")
                .addStorageBuffer(this.tParamsDesc)
                .addImageDescriptor(this.tInHdrDesc)
                .addImageDescriptor(this.tOutLdrDesc)
                .addStorageBuffer(this.tExposureDesc)
                .addImageDescriptor(this.tInBloomDesc)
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
                HybridConfig.DLSS_LIB_DIR,
                HybridConfig.DLSS_PRESET,
                dlssPluginPath,
                HybridConfig.NGX_DEBUG_LOGGING
        );
        if (this.nativeHandle != 0L) {
            this.activeMode = NativeUpscaler.getActiveMode(this.nativeHandle);
            this.activeInfo = NativeUpscaler.getActiveInfo(this.nativeHandle);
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
            for (StorageBuffer buf : this.paramsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.paramsBuffers = null;
        }
        allocateParamsBuffers(newFramesNum);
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
        if (this.paramsBuffers == null || frameIndex < 0 || frameIndex >= this.paramsBuffers.length || hdrColor == null) {
            return;
        }

        StorageBuffer paramsBuf = this.paramsBuffers[frameIndex];
        writeUpscaleParams(paramsBuf);

        long nowNs = System.nanoTime();
        float frameTimeMs = this.lastFrameNs != 0L
                ? Math.clamp((nowNs - this.lastFrameNs) / 1_000_000.0f, 1.0f, 100.0f)
                : 16.67f;
        this.lastFrameNs = nowNs;
        this.lastFrameTimeSec = frameTimeMs * 0.001f;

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

                    long reactiveImg = 0L;
                    long reactiveView = 0L;
                    int reactiveFmt = VK_FORMAT_UNDEFINED;
                    if (!isDlss && this.reactiveMask != null && this.extractReactivePipeline != null
                            && this.reactiveMask.width == this.renderWidth && this.reactiveMask.height == this.renderHeight) {
                        transitionToLayout(
                                stack, cmd, this.reactiveMask,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                VK_IMAGE_LAYOUT_GENERAL
                        );
                        ensureComputeReadLayout(stack, cmd, gbuffer.getNormalMat(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        ensureComputeReadLayout(stack, cmd, gbuffer.getPrevNormalMat(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        this.erInHdrDesc.setImage(hdrColor);
                        this.erOutReactiveDesc.setImage(this.reactiveMask);
                        this.erNormalDesc.setImage(gbuffer.getNormalMat());
                        this.erPrevNormalDesc.setImage(gbuffer.getPrevNormalMat());
                        this.erMotionDesc.setImage(gbuffer.getMotion());
                        int rx = (this.renderWidth + 7) / 8;
                        int ry = (this.renderHeight + 7) / 8;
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
                int gx = (this.displayWidth + 7) / 8;
                int gy = (this.displayHeight + 7) / 8;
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

    public void tonemap(VkCommandBuffer cmd, int frameIndex, VulkanImage hdrColor, float sunElevation, boolean cameraCut) {
        tonemap(cmd, frameIndex, hdrColor, sunElevation, cameraCut, this.ldrDisplay != null);
    }

    public void tonemap(VkCommandBuffer cmd, int frameIndex, VulkanImage hdrColor, float sunElevation, boolean cameraCut, boolean writeLdrDisplay) {
        if (this.paramsBuffers == null || frameIndex < 0 || frameIndex >= this.paramsBuffers.length
                || this.exposureStateBuffer == null || hdrColor == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers[frameIndex];
        writeTonemapParams(paramsBuf, sunElevation, cameraCut);
        try (MemoryStack stack = stackPush()) {
            ensureComputeReadLayout(stack, cmd, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            // Barrier 1: transition bloomMip0 -> GENERAL and add WAR/WAW barrier on exposureStateBuffer
            // before exposure_adapt and bloom_down0 dispatch.
            {
                int oldLayout = this.bloomMip0.getCurrentLayout();
                long srcStage;
                long srcAccess;
                if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
                    srcStage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
                    srcAccess = 0L;
                } else if (oldLayout == VK_IMAGE_LAYOUT_GENERAL) {
                    srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                    srcAccess = VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
                } else {
                    srcStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                    srcAccess = VK_ACCESS_2_SHADER_READ_BIT_KHR;
                }

                VkImageMemoryBarrier2.Buffer imgBarrier = VkImageMemoryBarrier2.calloc(1, stack);
                imgBarrier.sType$Default();
                imgBarrier.srcStageMask(srcStage);
                imgBarrier.srcAccessMask(srcAccess);
                imgBarrier.dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
                imgBarrier.dstAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
                imgBarrier.oldLayout(oldLayout);
                imgBarrier.newLayout(VK_IMAGE_LAYOUT_GENERAL);
                imgBarrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                imgBarrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                imgBarrier.image(this.bloomMip0.getId());
                imgBarrier.subresourceRange().aspectMask(this.bloomMip0.aspect);
                imgBarrier.subresourceRange().baseMipLevel(0);
                imgBarrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
                imgBarrier.subresourceRange().baseArrayLayer(0);
                imgBarrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
                this.bloomMip0.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);

                VkBufferMemoryBarrier2.Buffer bufBarrier = VkBufferMemoryBarrier2.calloc(1, stack);
                bufBarrier.sType$Default();
                bufBarrier.srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR);
                bufBarrier.srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
                bufBarrier.dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
                bufBarrier.dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
                bufBarrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                bufBarrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                bufBarrier.buffer(this.exposureStateBuffer.getId());
                bufBarrier.offset(0L);
                bufBarrier.size(16L);

                VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
                depInfo.sType$Default();
                depInfo.pImageMemoryBarriers(imgBarrier);
                depInfo.pBufferMemoryBarriers(bufBarrier);
                vkCmdPipelineBarrier2KHR(cmd, depInfo);
            }

            // 1. Kick off 1-WG exposure reduction on upscaledHdr BEFORE bloom so it overlaps
            // completely with the 5 bloom passes on render-res hdrColor.
            if (this.exposurePipeline != null) {
                this.eParamsDesc.setBuffer(paramsBuf);
                this.eInHdrDesc.setImage(this.upscaledHdr);
                this.eStateDesc.setBuffer(this.exposureStateBuffer);
                this.exposurePipeline.dispatch(cmd, frameIndex, 1, 1, 1);
            }

            // 2. Half/quarter/eighth-res bloom on render-res hdrColor (~0.08ms)
            this.bdParamsDesc.setBuffer(paramsBuf);
            this.bdInDesc.setImage(hdrColor);
            this.bdOutDesc.setImage(this.bloomMip0);
            this.bloomDownPipeline.dispatch(cmd, frameIndex, (this.bloomMip0.width + 7) / 8, (this.bloomMip0.height + 7) / 8, 1);

            // Barrier 2: down0 -> down1
            this.bloomReadBatch[0] = this.bloomMip0;
            this.bloomWriteBatch[0] = this.bloomMip1;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.bloomReadBatch, this.bloomWriteBatch);
            this.bdParamsDesc.setBuffer(paramsBuf);
            this.bdInDesc.setImage(this.bloomMip0);
            this.bdOutDesc.setImage(this.bloomMip1);
            this.bloomDownPipeline.dispatch(cmd, frameIndex, (this.bloomMip1.width + 7) / 8, (this.bloomMip1.height + 7) / 8, 1);

            // Barrier 3: down1 -> down2
            this.bloomReadBatch[0] = this.bloomMip1;
            this.bloomWriteBatch[0] = this.bloomMip2;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.bloomReadBatch, this.bloomWriteBatch);
            this.bdParamsDesc.setBuffer(paramsBuf);
            this.bdInDesc.setImage(this.bloomMip1);
            this.bdOutDesc.setImage(this.bloomMip2);
            this.bloomDownPipeline.dispatch(cmd, frameIndex, (this.bloomMip2.width + 7) / 8, (this.bloomMip2.height + 7) / 8, 1);

            // Barrier 4: down2 -> up1 (bloomMip1 is already SHADER_READ_ONLY_OPTIMAL)
            this.bloomReadBatch[0] = this.bloomMip2;
            this.bloomWriteBatch[0] = this.bloomUp1;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.bloomReadBatch, this.bloomWriteBatch);
            this.buLowDesc.setImage(this.bloomMip2);
            this.buHighDesc.setImage(this.bloomMip1);
            this.buOutDesc.setImage(this.bloomUp1);
            this.bloomUpPipeline.dispatch(cmd, frameIndex, (this.bloomUp1.width + 7) / 8, (this.bloomUp1.height + 7) / 8, 1);

            // Barrier 5: up1 -> up0 (bloomMip0 is already SHADER_READ_ONLY_OPTIMAL)
            this.bloomReadBatch[0] = this.bloomUp1;
            this.bloomWriteBatch[0] = this.bloomUp0;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.bloomReadBatch, this.bloomWriteBatch);
            this.buLowDesc.setImage(this.bloomUp1);
            this.buHighDesc.setImage(this.bloomMip0);
            this.buOutDesc.setImage(this.bloomUp0);
            this.bloomUpPipeline.dispatch(cmd, frameIndex, (this.bloomUp0.width + 7) / 8, (this.bloomUp0.height + 7) / 8, 1);

            // Barrier 6: bloomUp0 -> SHADER_READ_ONLY_OPTIMAL (+ exposureStateBuffer write -> read)
            {
                VkImageMemoryBarrier2.Buffer imgBarrier = VkImageMemoryBarrier2.calloc(1, stack);
                imgBarrier.sType$Default();
                imgBarrier.srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
                imgBarrier.srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
                imgBarrier.dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR);
                imgBarrier.dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR);
                imgBarrier.oldLayout(VK_IMAGE_LAYOUT_GENERAL);
                imgBarrier.newLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                imgBarrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                imgBarrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                imgBarrier.image(this.bloomUp0.getId());
                imgBarrier.subresourceRange().aspectMask(this.bloomUp0.aspect);
                imgBarrier.subresourceRange().baseMipLevel(0);
                imgBarrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
                imgBarrier.subresourceRange().baseArrayLayer(0);
                imgBarrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
                this.bloomUp0.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

                VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
                depInfo.sType$Default();
                depInfo.pImageMemoryBarriers(imgBarrier);

                if (this.exposurePipeline != null) {
                    VkBufferMemoryBarrier2.Buffer bufBarrier = VkBufferMemoryBarrier2.calloc(1, stack);
                    bufBarrier.sType$Default();
                    bufBarrier.srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
                    bufBarrier.srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
                    bufBarrier.dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR);
                    bufBarrier.dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR);
                    bufBarrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                    bufBarrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                    bufBarrier.buffer(this.exposureStateBuffer.getId());
                    bufBarrier.offset(0L);
                    bufBarrier.size(16L);
                    depInfo.pBufferMemoryBarriers(bufBarrier);
                }

                vkCmdPipelineBarrier2KHR(cmd, depInfo);
            }

            if (this.ldrDisplay != null && this.ldrDisplay.width <= 1) {
                if (this.ldrDisplay.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED) {
                    transitionToLayout(
                            stack, cmd, this.ldrDisplay,
                            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                    );
                }
            } else if (writeLdrDisplay && this.ldrDisplay != null && this.ldrDisplay.width > 1) {
                transitionToLayout(
                        stack, cmd, this.ldrDisplay,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                        VK_IMAGE_LAYOUT_GENERAL
                );
                this.tParamsDesc.setBuffer(paramsBuf);
                this.tInHdrDesc.setImage(this.upscaledHdr);
                this.tOutLdrDesc.setImage(this.ldrDisplay);
                this.tExposureDesc.setBuffer(this.exposureStateBuffer);
                this.tInBloomDesc.setImage(this.bloomUp0);
                int gx = (this.displayWidth + 7) / 8;
                int gy = (this.displayHeight + 7) / 8;
                this.tonemapPipeline.dispatch(cmd, frameIndex, gx, gy, 1);

                transitionToLayout(
                        stack, cmd, this.ldrDisplay,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                );
            }
        }
    }

    private void writeUpscaleParams(StorageBuffer paramsBuf) {
        long ptr = paramsBuf.getDataPtr();
        MemoryUtil.memPutInt(ptr, this.displayWidth);
        MemoryUtil.memPutInt(ptr + 4L, this.displayHeight);
        MemoryUtil.memPutInt(ptr + 8L, this.renderWidth);
        MemoryUtil.memPutInt(ptr + 12L, this.renderHeight);
    }

    private void writeTonemapParams(StorageBuffer paramsBuf, float sunElevation, boolean cameraCut) {
        long ptr = paramsBuf.getDataPtr();
        MemoryUtil.memPutInt(ptr, this.displayWidth);
        MemoryUtil.memPutInt(ptr + 4L, this.displayHeight);
        MemoryUtil.memPutInt(ptr + 8L, this.renderWidth);
        MemoryUtil.memPutInt(ptr + 12L, this.renderHeight);
        boolean instantReset = cameraCut || this.pendingExposureReset;
        this.pendingExposureReset = false;
        float emaAlpha = Math.clamp((float) (1.0 - Math.exp(-this.lastFrameTimeSec / 0.40)), 0.005f, 0.35f);
        var swapChain = Renderer.getInstance().getSwapChain();
        int isSrgb = (swapChain != null && swapChain.isSrgbFormat()) ? 1 : 0;
        MemoryUtil.memPutFloat(ptr + 16L, sunElevation);
        MemoryUtil.memPutFloat(ptr + 20L, instantReset ? 1.0f : 0.0f);
        MemoryUtil.memPutFloat(ptr + 24L, EXPOSURE_SCALE);
        MemoryUtil.memPutFloat(ptr + 28L, emaAlpha);
        Minecraft mc = Minecraft.getInstance();
        int dimMode = ShadowMap.getDimensionMode(mc != null ? mc.level : null);
        int hasSkyLight = (dimMode == ShadowMap.DIM_OVERWORLD) ? 1 : 0;
        MemoryUtil.memPutInt(ptr + 32L, isSrgb);
        MemoryUtil.memPutInt(ptr + 36L, hasSkyLight);
        MemoryUtil.memPutInt(ptr + 40L, dimMode);
        MemoryUtil.memPutInt(ptr + 44L, 0);
    }

    public float getLastAdaptedExposure() {
        return this.exposureStateBuffer != null ? MemoryUtil.memGetFloat(this.exposureStateBuffer.getDataPtr()) : EXPOSURE_SCALE;
    }

    public float getLastAvgLum() {
        return this.exposureStateBuffer != null ? MemoryUtil.memGetFloat(this.exposureStateBuffer.getDataPtr() + 4L) : 0.0f;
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

    public VulkanImage getBloomUp0() {
        return this.bloomUp0;
    }

    public StorageBuffer getParamsBuffer(int frameIndex) {
        return (this.paramsBuffers != null && frameIndex >= 0 && frameIndex < this.paramsBuffers.length)
                ? this.paramsBuffers[frameIndex]
                : null;
    }

    public StorageBuffer getExposureStateBuffer() {
        return this.exposureStateBuffer;
    }

    public VulkanImage getLdrDisplay() {
        return this.ldrDisplay;
    }

    public String getActiveInfo() {
        return this.activeInfo;
    }

    private void freeTargets() {
        if (this.depthR32f != null) {
            this.depthR32f.free();
            this.depthR32f = null;
        }
        if (this.reactiveMask != null) {
            this.reactiveMask.free();
            this.reactiveMask = null;
        }
        if (this.upscaledHdr != null) {
            this.upscaledHdr.free();
            this.upscaledHdr = null;
        }
        if (this.ldrDisplay != null) {
            this.ldrDisplay.free();
            this.ldrDisplay = null;
        }
        if (this.bloomMip0 != null) {
            this.bloomMip0.free();
            this.bloomMip0 = null;
        }
        if (this.bloomMip1 != null) {
            this.bloomMip1.free();
            this.bloomMip1 = null;
        }
        if (this.bloomMip2 != null) {
            this.bloomMip2.free();
            this.bloomMip2 = null;
        }
        if (this.bloomUp1 != null) {
            this.bloomUp1.free();
            this.bloomUp1 = null;
        }
        if (this.bloomUp0 != null) {
            this.bloomUp0.free();
            this.bloomUp0 = null;
        }
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            for (StorageBuffer buf : this.paramsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.paramsBuffers = null;
        }
        if (this.exposureStateBuffer != null) {
            this.exposureStateBuffer.scheduleFree();
            this.exposureStateBuffer = null;
        }
    }

    public void cleanUp() {
        destroyNativeContext();
        if (this.fallbackPipeline != null) {
            this.fallbackPipeline.cleanUp();
            this.fallbackPipeline = null;
        }
        if (this.extractReactivePipeline != null) {
            this.extractReactivePipeline.cleanUp();
            this.extractReactivePipeline = null;
        }
        if (this.exposurePipeline != null) {
            this.exposurePipeline.cleanUp();
            this.exposurePipeline = null;
        }
        if (this.bloomDownPipeline != null) {
            this.bloomDownPipeline.cleanUp();
            this.bloomDownPipeline = null;
        }
        if (this.bloomUpPipeline != null) {
            this.bloomUpPipeline.cleanUp();
            this.bloomUpPipeline = null;
        }
        if (this.tonemapPipeline != null) {
            this.tonemapPipeline.cleanUp();
            this.tonemapPipeline = null;
        }
        freeTargets();
        freeParamsBuffers();
    }
}
