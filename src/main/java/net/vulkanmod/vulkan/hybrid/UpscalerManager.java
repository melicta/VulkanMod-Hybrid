package net.vulkanmod.vulkan.hybrid;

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

import java.nio.file.Path;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Manages Step 7 temporal upscaling (FSR 3.1 primary, DLSS 3 optional via NGX,
 * bilinear fallback when disabled/unavailable) and native-resolution ACES tonemapping.
 */
public class UpscalerManager {

    private static final int PARAMS_BYTES = 32; // ivec4 displayAndRenderSize + vec4 exposureParams
    private static final float EXPOSURE_SCALE = 0.85f;

    private int renderWidth;
    private int renderHeight;
    private int displayWidth;
    private int displayHeight;

    private VulkanImage depthR32f;
    private VulkanImage upscaledHdr;
    private VulkanImage ldrDisplay;
    private VulkanImage bloomMip0;
    private VulkanImage bloomMip1;
    private VulkanImage bloomMip2;
    private VulkanImage bloomUp1;
    private VulkanImage bloomUp0;

    private StorageBuffer[] paramsBuffers;
    private StorageBuffer exposureStateBuffer;

    private ComputePipeline depthCopyPipeline;
    private StorageBufferDescriptor dParamsDesc;
    private ImageDescriptor dInDepthDesc;
    private ImageDescriptor dOutDepthDesc;

    private ComputePipeline fallbackPipeline;
    private StorageBufferDescriptor fParamsDesc;
    private ImageDescriptor fInHdrDesc;
    private ImageDescriptor fOutHdrDesc;

    private ComputePipeline exposurePipeline;
    private StorageBufferDescriptor eParamsDesc;
    private ImageDescriptor eInHdrDesc;
    private StorageBufferDescriptor eStateDesc;

    private ComputePipeline bloomDown0Pipeline;
    private StorageBufferDescriptor bd0ParamsDesc;
    private ImageDescriptor bd0InDesc;
    private ImageDescriptor bd0OutDesc;

    private ComputePipeline bloomDown1Pipeline;
    private StorageBufferDescriptor bd1ParamsDesc;
    private ImageDescriptor bd1InDesc;
    private ImageDescriptor bd1OutDesc;

    private ComputePipeline bloomDown2Pipeline;
    private StorageBufferDescriptor bd2ParamsDesc;
    private ImageDescriptor bd2InDesc;
    private ImageDescriptor bd2OutDesc;

    private ComputePipeline bloomUp1Pipeline;
    private ImageDescriptor bu1LowDesc;
    private ImageDescriptor bu1HighDesc;
    private ImageDescriptor bu1OutDesc;

    private ComputePipeline bloomUp0Pipeline;
    private ImageDescriptor bu0LowDesc;
    private ImageDescriptor bu0HighDesc;
    private ImageDescriptor bu0OutDesc;

    private ComputePipeline tonemapPipeline;
    private StorageBufferDescriptor tParamsDesc;
    private ImageDescriptor tInHdrDesc;
    private ImageDescriptor tOutLdrDesc;
    private StorageBufferDescriptor tExposureDesc;
    private ImageDescriptor tInBloomDesc;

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

        createTargets();
        allocateParamsBuffers(framesNum);
        createPipelines();
        initNativeContext();
    }

    private void createTargets() {
        int depthW = HybridConfig.UPSCALER_MODE != HybridConfig.UpscalerMode.NONE ? this.renderWidth : 1;
        int depthH = HybridConfig.UPSCALER_MODE != HybridConfig.UpscalerMode.NONE ? this.renderHeight : 1;
        this.depthR32f = VulkanImage.builder(depthW, depthH)
                .setName("Hybrid UpscalerDepthR32f")
                .setFormat(VK_FORMAT_R32_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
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

        if (HybridConfig.DEBUG_VIEW != HybridConfig.DebugView.LIT) {
            this.ldrDisplay = VulkanImage.builder(this.displayWidth, this.displayHeight)
                    .setName("Hybrid LdrDisplay")
                    .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                            | VK_IMAGE_USAGE_STORAGE_BIT
                            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                            | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .setLinearFiltering(true)
                    .setClamp(true)
                    .createVulkanImage();
        }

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
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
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
        this.exposureStateBuffer = new StorageBuffer("Hybrid ExposureState", 16, MemoryTypes.HOST_MEM);
        resetExposureState();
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
        this.dParamsDesc = new StorageBufferDescriptor(0, "UpscaleParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dInDepthDesc = new ImageDescriptor(1, "sampler2D", "inDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutDepthDesc = new ImageDescriptor(2, "image2D", "outDepthR32f", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.depthCopyPipeline = ComputePipeline.builder("depth_to_r32f")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/depth_to_r32f.comp")
                .addStorageBuffer(this.dParamsDesc)
                .addImageDescriptor(this.dInDepthDesc)
                .addImageDescriptor(this.dOutDepthDesc)
                .build();

        this.fParamsDesc = new StorageBufferDescriptor(0, "UpscaleParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fInHdrDesc = new ImageDescriptor(1, "sampler2D", "inHdrColor", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fOutHdrDesc = new ImageDescriptor(2, "image2D", "outUpscaledHdr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.fallbackPipeline = ComputePipeline.builder("upscale_fallback")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/upscale_fallback.comp")
                .addStorageBuffer(this.fParamsDesc)
                .addImageDescriptor(this.fInHdrDesc)
                .addImageDescriptor(this.fOutHdrDesc)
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

        this.bd0ParamsDesc = new StorageBufferDescriptor(0, "BloomParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.bd0InDesc = new ImageDescriptor(1, "sampler2D", "inSrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bd0OutDesc = new ImageDescriptor(2, "image2D", "outDst", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.bloomDown0Pipeline = ComputePipeline.builder("bloom_down0")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/bloom_downsample.comp")
                .addStorageBuffer(this.bd0ParamsDesc)
                .addImageDescriptor(this.bd0InDesc)
                .addImageDescriptor(this.bd0OutDesc)
                .build();

        this.bd1ParamsDesc = new StorageBufferDescriptor(0, "BloomParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.bd1InDesc = new ImageDescriptor(1, "sampler2D", "inSrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bd1OutDesc = new ImageDescriptor(2, "image2D", "outDst", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.bloomDown1Pipeline = ComputePipeline.builder("bloom_down1")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/bloom_downsample.comp")
                .addStorageBuffer(this.bd1ParamsDesc)
                .addImageDescriptor(this.bd1InDesc)
                .addImageDescriptor(this.bd1OutDesc)
                .build();

        this.bd2ParamsDesc = new StorageBufferDescriptor(0, "BloomParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.bd2InDesc = new ImageDescriptor(1, "sampler2D", "inSrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bd2OutDesc = new ImageDescriptor(2, "image2D", "outDst", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.bloomDown2Pipeline = ComputePipeline.builder("bloom_down2")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/bloom_downsample.comp")
                .addStorageBuffer(this.bd2ParamsDesc)
                .addImageDescriptor(this.bd2InDesc)
                .addImageDescriptor(this.bd2OutDesc)
                .build();

        this.bu1LowDesc = new ImageDescriptor(0, "sampler2D", "inLowMip", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bu1HighDesc = new ImageDescriptor(1, "sampler2D", "inHighMip", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bu1OutDesc = new ImageDescriptor(2, "image2D", "outUp", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.bloomUp1Pipeline = ComputePipeline.builder("bloom_up1")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/bloom_upsample.comp")
                .addImageDescriptor(this.bu1LowDesc)
                .addImageDescriptor(this.bu1HighDesc)
                .addImageDescriptor(this.bu1OutDesc)
                .build();

        this.bu0LowDesc = new ImageDescriptor(0, "sampler2D", "inLowMip", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bu0HighDesc = new ImageDescriptor(1, "sampler2D", "inHighMip", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.bu0OutDesc = new ImageDescriptor(2, "image2D", "outUp", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.bloomUp0Pipeline = ComputePipeline.builder("bloom_up0")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/bloom_upsample.comp")
                .addImageDescriptor(this.bu0LowDesc)
                .addImageDescriptor(this.bu0HighDesc)
                .addImageDescriptor(this.bu0OutDesc)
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
        String appDir = Path.of("hybrid_ngx_cache").toAbsolutePath().toString();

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
                HybridConfig.DLSS_PRESET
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
        destroyNativeContext();
        freeTargets();

        this.renderWidth = rw;
        this.renderHeight = rh;
        this.displayWidth = dw;
        this.displayHeight = dh;

        createTargets();
        initNativeContext();
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.depthCopyPipeline != null) {
            this.depthCopyPipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.fallbackPipeline != null) {
            this.fallbackPipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.exposurePipeline != null) {
            this.exposurePipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.bloomDown0Pipeline != null) {
            this.bloomDown0Pipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.bloomDown1Pipeline != null) {
            this.bloomDown1Pipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.bloomDown2Pipeline != null) {
            this.bloomDown2Pipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.bloomUp1Pipeline != null) {
            this.bloomUp1Pipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.bloomUp0Pipeline != null) {
            this.bloomUp0Pipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.tonemapPipeline != null) {
            this.tonemapPipeline.recreateDescriptorSets(newFramesNum);
        }
        freeParamsBuffers();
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
        writeParams(paramsBuf, 0.2f, false);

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
                int inputLayout = isDlss
                        ? VK_IMAGE_LAYOUT_GENERAL
                        : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                VulkanImage depthInput = gbuffer.getDepth();
                if (!isDlss && this.depthR32f != null && this.depthR32f.width == this.renderWidth && this.depthR32f.height == this.renderHeight) {
                    // depthR32f was already written and transitioned to SHADER_READ_ONLY_OPTIMAL by volumetric_composite.comp
                    ensureComputeReadLayout(stack, cmd, this.depthR32f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    depthInput = this.depthR32f;
                } else {
                    ensureComputeReadLayout(stack, cmd, gbuffer.getDepth(), inputLayout);
                }

                ensureComputeReadLayout(stack, cmd, hdrColor, inputLayout);
                ensureComputeReadLayout(stack, cmd, gbuffer.getMotion(), inputLayout);
                transitionToLayout(
                        stack, cmd, this.upscaledHdr,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR,
                        VK_IMAGE_LAYOUT_GENERAL
                );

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
                        reset
                );
            }

            if (!upscaledByNative) {
                ensureComputeReadLayout(stack, cmd, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                transitionToLayout(
                        stack, cmd, this.upscaledHdr,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                        VK_IMAGE_LAYOUT_GENERAL
                );
                this.fParamsDesc.setBuffer(paramsBuf);
                this.fInHdrDesc.setImage(hdrColor);
                this.fOutHdrDesc.setImage(this.upscaledHdr);
                int gx = (this.displayWidth + 7) / 8;
                int gy = (this.displayHeight + 7) / 8;
                this.fallbackPipeline.dispatch(cmd, frameIndex, gx, gy, 1);
            }

            // Native SDKs leave upscaledHdr in GENERAL; ensure shader-read layout for exposure & tonemap
            this.upscaledHdr.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
            transitionToLayout(
                    stack, cmd, this.upscaledHdr,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
            if (upscaledByNative && this.activeMode == NativeUpscaler.MODE_DLSS) {
                hdrColor.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                gbuffer.getDepth().setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                gbuffer.getMotion().setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                ensureComputeReadLayout(stack, cmd, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                ensureComputeReadLayout(stack, cmd, gbuffer.getDepth(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                ensureComputeReadLayout(stack, cmd, gbuffer.getMotion(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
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
        writeParams(paramsBuf, sunElevation, cameraCut);
        try (MemoryStack stack = stackPush()) {
            // 1. Kick off 1-WG exposure reduction on upscaledHdr BEFORE bloom so it overlaps
            // completely with the 5 bloom passes on render-res hdrColor.
            if (this.exposurePipeline != null) {
                this.eParamsDesc.setBuffer(paramsBuf);
                this.eInHdrDesc.setImage(this.upscaledHdr);
                this.eStateDesc.setBuffer(this.exposureStateBuffer);
                this.exposurePipeline.dispatch(cmd, frameIndex, 1, 1, 1);
            }

            // 2. Half/quarter/eighth-res bloom on render-res hdrColor (~0.08ms)
            ensureComputeReadLayout(stack, cmd, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            dispatchBloomDown(stack, cmd, frameIndex, paramsBuf, this.bloomDown0Pipeline, this.bd0ParamsDesc, this.bd0InDesc, this.bd0OutDesc, hdrColor, this.bloomMip0);
            dispatchBloomDown(stack, cmd, frameIndex, paramsBuf, this.bloomDown1Pipeline, this.bd1ParamsDesc, this.bd1InDesc, this.bd1OutDesc, this.bloomMip0, this.bloomMip1);
            dispatchBloomDown(stack, cmd, frameIndex, paramsBuf, this.bloomDown2Pipeline, this.bd2ParamsDesc, this.bd2InDesc, this.bd2OutDesc, this.bloomMip1, this.bloomMip2);
            dispatchBloomUp(stack, cmd, frameIndex, this.bloomUp1Pipeline, this.bu1LowDesc, this.bu1HighDesc, this.bu1OutDesc, this.bloomMip2, this.bloomMip1, this.bloomUp1);
            dispatchBloomUp(stack, cmd, frameIndex, this.bloomUp0Pipeline, this.bu0LowDesc, this.bu0HighDesc, this.bu0OutDesc, this.bloomUp1, this.bloomMip0, this.bloomUp0);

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

                VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
                depInfo.sType$Default();
                depInfo.pBufferMemoryBarriers(bufBarrier);
                vkCmdPipelineBarrier2KHR(cmd, depInfo);
            }

            if (writeLdrDisplay && this.ldrDisplay != null) {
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

    private static void dispatchBloomDown(
            MemoryStack stack, VkCommandBuffer cmd, int frameIndex, StorageBuffer paramsBuf,
            ComputePipeline pipeline, StorageBufferDescriptor pDesc, ImageDescriptor inDesc, ImageDescriptor outDesc,
            VulkanImage src, VulkanImage dst
    ) {
        transitionToLayout(
                stack, cmd, dst,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_GENERAL
        );
        pDesc.setBuffer(paramsBuf);
        inDesc.setImage(src);
        outDesc.setImage(dst);
        pipeline.dispatch(cmd, frameIndex, (dst.width + 7) / 8, (dst.height + 7) / 8, 1);
        transitionToLayout(
                stack, cmd, dst,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private static void dispatchBloomUp(
            MemoryStack stack, VkCommandBuffer cmd, int frameIndex,
            ComputePipeline pipeline, ImageDescriptor lowDesc, ImageDescriptor highDesc, ImageDescriptor outDesc,
            VulkanImage low, VulkanImage high, VulkanImage dst
    ) {
        transitionToLayout(
                stack, cmd, dst,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_GENERAL
        );
        lowDesc.setImage(low);
        highDesc.setImage(high);
        outDesc.setImage(dst);
        pipeline.dispatch(cmd, frameIndex, (dst.width + 7) / 8, (dst.height + 7) / 8, 1);
        transitionToLayout(
                stack, cmd, dst,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private void writeParams(StorageBuffer paramsBuf, float sunElevation, boolean cameraCut) {
        long ptr = paramsBuf.getDataPtr();
        MemoryUtil.memPutInt(ptr, this.displayWidth);
        MemoryUtil.memPutInt(ptr + 4L, this.displayHeight);
        MemoryUtil.memPutInt(ptr + 8L, this.renderWidth);
        MemoryUtil.memPutInt(ptr + 12L, this.renderHeight);
        MemoryUtil.memPutFloat(ptr + 16L, sunElevation);
        MemoryUtil.memPutFloat(ptr + 20L, cameraCut ? 1.0f : 0.0f);
        MemoryUtil.memPutFloat(ptr + 24L, EXPOSURE_SCALE);
        MemoryUtil.memPutFloat(ptr + 28L, 0.04f);
    }

    public float getLastAdaptedExposure() {
        return this.exposureStateBuffer != null ? MemoryUtil.memGetFloat(this.exposureStateBuffer.getDataPtr()) : EXPOSURE_SCALE;
    }

    public float getLastAvgLum() {
        return this.exposureStateBuffer != null ? MemoryUtil.memGetFloat(this.exposureStateBuffer.getDataPtr() + 4L) : 0.0f;
    }

    private static void ensureComputeReadLayout(MemoryStack stack, VkCommandBuffer cmd, VulkanImage img, int targetLayout) {
        int cur = img.getCurrentLayout();
        if (cur == targetLayout) {
            return;
        }
        long srcStage = (cur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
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
        img.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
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
        if (this.depthCopyPipeline != null) {
            this.depthCopyPipeline.cleanUp();
            this.depthCopyPipeline = null;
        }
        if (this.fallbackPipeline != null) {
            this.fallbackPipeline.cleanUp();
            this.fallbackPipeline = null;
        }
        if (this.exposurePipeline != null) {
            this.exposurePipeline.cleanUp();
            this.exposurePipeline = null;
        }
        if (this.bloomDown0Pipeline != null) {
            this.bloomDown0Pipeline.cleanUp();
            this.bloomDown0Pipeline = null;
        }
        if (this.bloomDown1Pipeline != null) {
            this.bloomDown1Pipeline.cleanUp();
            this.bloomDown1Pipeline = null;
        }
        if (this.bloomDown2Pipeline != null) {
            this.bloomDown2Pipeline.cleanUp();
            this.bloomDown2Pipeline = null;
        }
        if (this.bloomUp1Pipeline != null) {
            this.bloomUp1Pipeline.cleanUp();
            this.bloomUp1Pipeline = null;
        }
        if (this.bloomUp0Pipeline != null) {
            this.bloomUp0Pipeline.cleanUp();
            this.bloomUp0Pipeline = null;
        }
        if (this.tonemapPipeline != null) {
            this.tonemapPipeline.cleanUp();
            this.tonemapPipeline = null;
        }
        freeTargets();
        freeParamsBuffers();
    }
}
