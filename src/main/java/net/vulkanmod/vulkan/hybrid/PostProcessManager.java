package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.vertex.CustomVertexFormat;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.framebuffer.Framebuffer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.opengl.GL11;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Owns post-upscale exposure adaptation, render-res bloom pyramid, and direct-to-SwapChain
 * AgX tonemap presentation (extracted from {@link UpscalerManager} and {@link HybridWorldRenderer}).
 */
public final class PostProcessManager {

    public static final int PARAMS_BYTES = 48; // HYBRID_UPSCALER_PARAMS_FIELDS
    private static final float EXPOSURE_SCALE = 0.85f;

    private int renderWidth;
    private int renderHeight;
    private int displayWidth;
    private int displayHeight;

    private VulkanImage bloomMip0;
    private VulkanImage bloomMip1;
    private VulkanImage bloomMip2;
    private VulkanImage bloomUp1;
    private VulkanImage bloomUp0;

    private PerFrameParamBuffer paramsBuffers;
    private StorageBuffer exposureStateBuffer;
    private final ParamWriter paramWriter = new ParamWriter();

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

    private GraphicsPipeline tonemapPresentPipeline;
    private StorageBufferDescriptor presentParamsDesc;
    private StorageBufferDescriptor presentExposureDesc;
    private int bakedColorFormat = VK_FORMAT_UNDEFINED;
    private int bakedDepthFormat = VK_FORMAT_UNDEFINED;

    private final VulkanImage[] bloomReadBatch = new VulkanImage[1];
    private final VulkanImage[] bloomWriteBatch = new VulkanImage[1];

    private boolean pendingExposureReset = true;
    private long lastFrameNs = 0L;
    private float lastFrameTimeSec = 1.0f / 60.0f;

    public void init(int renderW, int renderH, int displayW, int displayH, int framesNum, int swapchainFormat) {
        this.renderWidth = Math.max(1, renderW);
        this.renderHeight = Math.max(1, renderH);
        this.displayWidth = Math.max(1, displayW);
        this.displayHeight = Math.max(1, displayH);

        createBloomTargets();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid PostProcessParams", PARAMS_BYTES, framesNum);
        ensureExposureStateBuffer();
        createComputePipelines();
        ensurePresentPipelineMatchesFormat(swapchainFormat);
    }

    private void createBloomTargets() {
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
    }

    private static VulkanImage createBloomTarget(String name, int w, int h) {
        return HybridResourceUtil.createComputeTarget2D(
                name, w, h, VK_FORMAT_B10G11R11_UFLOAT_PACK32, true, true);
    }

    private void ensureExposureStateBuffer() {
        if (this.exposureStateBuffer == null) {
            this.exposureStateBuffer = new StorageBuffer("Hybrid ExposureState", 16, MemoryTypes.HOST_MEM);
            long ptr = this.exposureStateBuffer.getDataPtr();
            MemoryUtil.memPutFloat(ptr, EXPOSURE_SCALE);
            MemoryUtil.memPutFloat(ptr + 4L, 0.26f);
            MemoryUtil.memPutFloat(ptr + 8L, 0.0f);
            MemoryUtil.memPutFloat(ptr + 12L, 1.90f);
        }
    }

    private void createComputePipelines() {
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
    }

    private void createPresentPipeline(int colorFormat, int depthFormat) {
        this.tonemapPresentPipeline = HybridResourceUtil.cleanUpPipeline(this.tonemapPresentPipeline);

        // Lean 4-binding SwapChain tonemap pass for normal LIT mode: eliminates separate LDR intermediate
        // target and full-res write+readback bandwidth (-37.8 MiB/frame @ 3440x1440).
        PipelineConfig presentConfig = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "gbuffer_debug")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "tonemap_present")
                .addImageDescriptor(1, "sampler2D", "InUpscaledHdr", 0)
                .addImageDescriptor(2, "sampler2D", "InBloom", 1)
                .build();
        this.presentParamsDesc = new StorageBufferDescriptor(0, "TonemapParams", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.presentExposureDesc = new StorageBufferDescriptor(3, "ExposureState", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.tonemapPresentPipeline = PipelineManager.createHybridPipeline(
                "tonemap_present",
                "hybrid",
                presentConfig,
                CustomVertexFormat.NONE,
                new int[]{colorFormat},
                depthFormat,
                this.presentParamsDesc,
                this.presentExposureDesc
        );
        this.bakedColorFormat = colorFormat;
        this.bakedDepthFormat = depthFormat;
    }

    public void ensurePresentPipelineMatchesFormat(int swapchainFormat) {
        if (swapchainFormat == VK_FORMAT_UNDEFINED) {
            return;
        }
        Framebuffer mainFb = Renderer.getInstance().getMainPass().getMainFramebuffer();
        int depthFormat = mainFb != null ? mainFb.getDepthFormat() : VK_FORMAT_UNDEFINED;
        if (depthFormat == VK_FORMAT_UNDEFINED) {
            return;
        }
        if (this.tonemapPresentPipeline == null
                || swapchainFormat != this.bakedColorFormat
                || depthFormat != this.bakedDepthFormat) {
            if (this.tonemapPresentPipeline != null) {
                Vulkan.waitIdle();
            }
            createPresentPipeline(swapchainFormat, depthFormat);
        }
    }

    public void resize(int renderW, int renderH, int displayW, int displayH) {
        int rw = Math.max(1, renderW);
        int rh = Math.max(1, renderH);
        int dw = Math.max(1, displayW);
        int dh = Math.max(1, displayH);
        this.displayWidth = dw;
        this.displayHeight = dh;
        if (rw == this.renderWidth && rh == this.renderHeight) {
            return;
        }
        Vulkan.waitIdle();
        freeBloomTargets();
        this.renderWidth = rw;
        this.renderHeight = rh;
        createBloomTargets();
    }

    public void recreateForFrames(int framesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(framesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid PostProcessParams", PARAMS_BYTES, framesNum);
        }
        // Single GPU-owned exposureStateBuffer is intentionally preserved across frame-ring recreation.
        ensureExposureStateBuffer();
    }

    public void requestReset(boolean resetExposure) {
        if (resetExposure) {
            this.pendingExposureReset = true;
            this.lastFrameNs = 0L;
        }
    }

    public void writeParams(
            int frameIndex,
            int displayW,
            int displayH,
            int renderW,
            int renderH,
            float sunElevation,
            boolean cameraCut,
            int dimMode,
            boolean hasSkyLight,
            boolean isSrgbSwapchain
    ) {
        writeParams(frameIndex, displayW, displayH, renderW, renderH,
                sunElevation, cameraCut, dimMode, hasSkyLight, isSrgbSwapchain, 0.0f);
    }

    public void writeParams(
            int frameIndex,
            int displayW,
            int displayH,
            int renderW,
            int renderH,
            float sunElevation,
            boolean cameraCut,
            int dimMode,
            boolean hasSkyLight,
            boolean isSrgbSwapchain,
            float stormStrength
    ) {
        StorageBuffer paramsBuf = getParamsBuffer(frameIndex);
        if (paramsBuf == null) {
            return;
        }
        boolean instantReset = cameraCut || this.pendingExposureReset;
        this.pendingExposureReset = false;
        float emaAlpha = Math.clamp((float) (1.0 - Math.exp(-this.lastFrameTimeSec / 0.40)), 0.005f, 0.35f);
        int stormByte = Math.round(Math.max(0.0f, Math.min(1.0f, Float.isFinite(stormStrength) ? stormStrength : 0.0f)) * 255.0f);
        this.paramWriter.reset(paramsBuf)
                .putIVec4(displayW, displayH, renderW, renderH)
                .putVec4(sunElevation, instantReset ? 1.0f : 0.0f, EXPOSURE_SCALE, emaAlpha)
                .putIVec4(isSrgbSwapchain ? 1 : 0, hasSkyLight ? 1 : 0, dimMode, stormByte)
                .finish(PARAMS_BYTES);
    }

    public void runExposureAndBloom(
            VkCommandBuffer cmd,
            int frameIndex,
            VulkanImage hdrColor,
            VulkanImage upscaledHdr,
            int displayW,
            int displayH,
            int renderW,
            int renderH,
            float sunElevation,
            boolean cameraCut,
            int dimMode,
            boolean hasSkyLight
    ) {
        runExposureAndBloom(cmd, frameIndex, hdrColor, upscaledHdr,
                displayW, displayH, renderW, renderH,
                sunElevation, cameraCut, dimMode, hasSkyLight, 0.0f);
    }

    public void runExposureAndBloom(
            VkCommandBuffer cmd,
            int frameIndex,
            VulkanImage hdrColor,
            VulkanImage upscaledHdr,
            int displayW,
            int displayH,
            int renderW,
            int renderH,
            float sunElevation,
            boolean cameraCut,
            int dimMode,
            boolean hasSkyLight,
            float stormStrength
    ) {
        StorageBuffer paramsBuf = getParamsBuffer(frameIndex);
        if (paramsBuf == null || this.exposureStateBuffer == null || hdrColor == null || upscaledHdr == null
                || this.bloomMip0 == null || this.bloomMip1 == null || this.bloomMip2 == null
                || this.bloomUp1 == null || this.bloomUp0 == null) {
            return;
        }

        long nowNs = System.nanoTime();
        float frameTimeMs = this.lastFrameNs != 0L
                ? Math.clamp((nowNs - this.lastFrameNs) / 1_000_000.0f, 1.0f, 100.0f)
                : 16.67f;
        this.lastFrameNs = nowNs;
        this.lastFrameTimeSec = frameTimeMs * 0.001f;

        var swapChain = Renderer.getInstance().getSwapChain();
        boolean isSrgb = swapChain != null && swapChain.isSrgbFormat();
        writeParams(frameIndex, displayW, displayH, renderW, renderH,
                sunElevation, cameraCut, dimMode, hasSkyLight, isSrgb, stormStrength);

        try (MemoryStack stack = stackPush()) {
            ensureComputeReadLayout(stack, cmd, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            ensureComputeReadLayout(stack, cmd, upscaledHdr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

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
                this.eInHdrDesc.setImage(upscaledHdr);
                this.eStateDesc.setBuffer(this.exposureStateBuffer);
                this.exposurePipeline.dispatch(cmd, frameIndex, 1, 1, 1);
            }

            // 2. Half/quarter/eighth-res bloom on render-res hdrColor (~0.08ms)
            this.bdParamsDesc.setBuffer(paramsBuf);
            this.bdInDesc.setImage(hdrColor);
            this.bdOutDesc.setImage(this.bloomMip0);
            this.bloomDownPipeline.dispatch(
                    cmd, frameIndex,
                    HybridResourceUtil.divUp(this.bloomMip0.width, 8),
                    HybridResourceUtil.divUp(this.bloomMip0.height, 8),
                    1
            );

            // Barrier 2: down0 -> down1
            this.bloomReadBatch[0] = this.bloomMip0;
            this.bloomWriteBatch[0] = this.bloomMip1;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.bloomReadBatch, this.bloomWriteBatch);
            this.bdParamsDesc.setBuffer(paramsBuf);
            this.bdInDesc.setImage(this.bloomMip0);
            this.bdOutDesc.setImage(this.bloomMip1);
            this.bloomDownPipeline.dispatch(
                    cmd, frameIndex,
                    HybridResourceUtil.divUp(this.bloomMip1.width, 8),
                    HybridResourceUtil.divUp(this.bloomMip1.height, 8),
                    1
            );

            // Barrier 3: down1 -> down2
            this.bloomReadBatch[0] = this.bloomMip1;
            this.bloomWriteBatch[0] = this.bloomMip2;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.bloomReadBatch, this.bloomWriteBatch);
            this.bdParamsDesc.setBuffer(paramsBuf);
            this.bdInDesc.setImage(this.bloomMip1);
            this.bdOutDesc.setImage(this.bloomMip2);
            this.bloomDownPipeline.dispatch(
                    cmd, frameIndex,
                    HybridResourceUtil.divUp(this.bloomMip2.width, 8),
                    HybridResourceUtil.divUp(this.bloomMip2.height, 8),
                    1
            );

            // Barrier 4: down2 -> up1 (bloomMip1 is already SHADER_READ_ONLY_OPTIMAL)
            this.bloomReadBatch[0] = this.bloomMip2;
            this.bloomWriteBatch[0] = this.bloomUp1;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.bloomReadBatch, this.bloomWriteBatch);
            this.buLowDesc.setImage(this.bloomMip2);
            this.buHighDesc.setImage(this.bloomMip1);
            this.buOutDesc.setImage(this.bloomUp1);
            this.bloomUpPipeline.dispatch(
                    cmd, frameIndex,
                    HybridResourceUtil.divUp(this.bloomUp1.width, 8),
                    HybridResourceUtil.divUp(this.bloomUp1.height, 8),
                    1
            );

            // Barrier 5: up1 -> up0 (bloomMip0 is already SHADER_READ_ONLY_OPTIMAL)
            this.bloomReadBatch[0] = this.bloomUp1;
            this.bloomWriteBatch[0] = this.bloomUp0;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.bloomReadBatch, this.bloomWriteBatch);
            this.buLowDesc.setImage(this.bloomUp1);
            this.buHighDesc.setImage(this.bloomMip0);
            this.buOutDesc.setImage(this.bloomUp0);
            this.bloomUpPipeline.dispatch(
                    cmd, frameIndex,
                    HybridResourceUtil.divUp(this.bloomUp0.width, 8),
                    HybridResourceUtil.divUp(this.bloomUp0.height, 8),
                    1
            );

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
        }
    }

    public void drawPresent(VkCommandBuffer cmd, int frameIndex, VulkanImage upscaledHdr, int displayW, int displayH) {
        StorageBuffer paramsBuf = getParamsBuffer(frameIndex);
        if (this.tonemapPresentPipeline == null || paramsBuf == null || this.exposureStateBuffer == null
                || upscaledHdr == null || this.bloomUp0 == null) {
            return;
        }
        Renderer renderer = Renderer.getInstance();
        GlStateManager._disableBlend();
        GlStateManager._disableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        VRenderSystem.disableCull();
        VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

        renderer.bindGraphicsPipeline(this.tonemapPresentPipeline);
        this.presentParamsDesc.setBuffer(paramsBuf);
        this.presentExposureDesc.setBuffer(this.exposureStateBuffer);
        VTextureSelector.bindTexture(0, upscaledHdr);
        VTextureSelector.bindTexture(1, this.bloomUp0);
        renderer.uploadAndBindUBOs(this.tonemapPresentPipeline);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        VRenderSystem.enableCull();
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(true);
    }

    public boolean isPresentReady() {
        return this.tonemapPresentPipeline != null && this.bloomUp0 != null && this.exposureStateBuffer != null;
    }

    public StorageBuffer getParamsBuffer(int frameIndex) {
        return this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
    }

    public StorageBuffer getExposureStateBuffer() {
        return this.exposureStateBuffer;
    }

    public VulkanImage getBloomUp0() {
        return this.bloomUp0;
    }

    public float getLastAdaptedExposure() {
        return this.exposureStateBuffer != null
                ? MemoryUtil.memGetFloat(this.exposureStateBuffer.getDataPtr())
                : EXPOSURE_SCALE;
    }

    public float getLastAvgLum() {
        return this.exposureStateBuffer != null
                ? MemoryUtil.memGetFloat(this.exposureStateBuffer.getDataPtr() + 4L)
                : 0.0f;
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

    private void freeBloomTargets() {
        this.bloomMip0 = HybridResourceUtil.freeImage(this.bloomMip0);
        this.bloomMip1 = HybridResourceUtil.freeImage(this.bloomMip1);
        this.bloomMip2 = HybridResourceUtil.freeImage(this.bloomMip2);
        this.bloomUp1 = HybridResourceUtil.freeImage(this.bloomUp1);
        this.bloomUp0 = HybridResourceUtil.freeImage(this.bloomUp0);
    }

    public void cleanUp() {
        this.tonemapPresentPipeline = HybridResourceUtil.cleanUpPipeline(this.tonemapPresentPipeline);
        this.exposurePipeline = HybridResourceUtil.cleanUpPipeline(this.exposurePipeline);
        this.bloomDownPipeline = HybridResourceUtil.cleanUpPipeline(this.bloomDownPipeline);
        this.bloomUpPipeline = HybridResourceUtil.cleanUpPipeline(this.bloomUpPipeline);
        freeBloomTargets();
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        if (this.exposureStateBuffer != null) {
            this.exposureStateBuffer.scheduleFree();
            this.exposureStateBuffer = null;
        }
    }
}
