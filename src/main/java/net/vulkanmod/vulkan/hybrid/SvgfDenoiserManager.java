package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.FloatBuffer;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 5 lightweight compute SVGF denoiser operating strictly on demodulated irradiance
 * ({@code directIrradiance + jointUpsampled(giDiffuseHalf)}):
 * <ol>
 *     <li>{@code svgf_temporal.comp}: joint depth/normal bilateral upsample + temporal reprojection + moments/variance</li>
 *     <li>3x {@code svgf_atrous.comp} iterations ({@code stepSize = 1, 2, 4})</li>
 * </ol>
 */
public class SvgfDenoiserManager {

    private static final int[] ATROUS_STEPS = {1, 2, 4};
    // ivec4 renderAndGiSize [0..15] + ivec4 flags [16..31] + vec4 cameraDelta [32..47] + mat4 invCurrMVP [48..111] + vec4 jitterDelta [112..127]
    private static final int PARAMS_BYTES = 128;

    private int width;
    private int height;

    private final VulkanImage[] history = new VulkanImage[2];
    private final VulkanImage[] moments = new VulkanImage[2];
    private final VulkanImage[] atrous = new VulkanImage[2];

    private StorageBuffer[] temporalParamsBuffers;
    private final StorageBuffer[][] atrousParamsBuffers = new StorageBuffer[ATROUS_STEPS.length][];

    private ComputePipeline temporalPipeline;
    private StorageBufferDescriptor tParamsDesc;
    private ImageDescriptor tDepthDesc;
    private ImageDescriptor tNormalDesc;
    private ImageDescriptor tMotionDesc;
    private ImageDescriptor tDirectDesc;
    private ImageDescriptor tGiHalfDesc;
    private ImageDescriptor tCurrDistDesc;
    private ImageDescriptor tPrevDistDesc;
    private ImageDescriptor tPrevNormDesc;
    private ImageDescriptor tHistPrevDesc;
    private ImageDescriptor tMomPrevDesc;
    private ImageDescriptor tOutHistCurrDesc;
    private ImageDescriptor tOutMomCurrDesc;
    private ImageDescriptor tOutAtrousInitDesc;

    private final ComputePipeline[] atrousPipelines = new ComputePipeline[ATROUS_STEPS.length];
    private final StorageBufferDescriptor[] aParamsDescs = new StorageBufferDescriptor[ATROUS_STEPS.length];
    private final ImageDescriptor[] aNormalDescs = new ImageDescriptor[ATROUS_STEPS.length];
    private final ImageDescriptor[] aCurrDistDescs = new ImageDescriptor[ATROUS_STEPS.length];
    private final ImageDescriptor[] aInAtrousDescs = new ImageDescriptor[ATROUS_STEPS.length];
    private final ImageDescriptor[] aOutAtrousDescs = new ImageDescriptor[ATROUS_STEPS.length];

    private final VulkanImage[] temporalReadBatch = new VulkanImage[2];
    private final VulkanImage[] temporalWriteBatch = new VulkanImage[3];
    private final VulkanImage[] atrousReadBatch = new VulkanImage[1];
    private final VulkanImage[] atrousWriteBatch = new VulkanImage[1];
    private final VulkanImage[] finalReadBatch = new VulkanImage[1];

    private int histPing = 0;
    private int frameCounter = 0;
    private boolean hasHistory = false;

    public void init(int width, int height, int framesNum) {
        this.width = Math.max(1, width);
        this.height = Math.max(1, height);

        createImages();
        allocateParamsBuffers(framesNum);
        createPipelines();
    }

    private void createImages() {
        for (int i = 0; i < 2; i++) {
            this.history[i] = createTarget("Hybrid SvgfHistory_" + i, VK_FORMAT_R16G16B16A16_SFLOAT, false);
            this.moments[i] = createTarget("Hybrid SvgfMoments_" + i, VK_FORMAT_R32G32_SFLOAT, false);
            this.atrous[i] = createTarget("Hybrid SvgfAtrous_" + i, VK_FORMAT_R16G16B16A16_SFLOAT, true);
        }
        this.histPing = 0;
        this.hasHistory = false;
    }

    private VulkanImage createTarget(String name, int format, boolean linear) {
        return VulkanImage.builder(this.width, this.height)
                .setName(name)
                .setFormat(format)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(linear)
                .setClamp(true)
                .createVulkanImage();
    }

    private void allocateParamsBuffers(int framesNum) {
        this.temporalParamsBuffers = new StorageBuffer[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.temporalParamsBuffers[i] = new StorageBuffer("Hybrid SvgfTemporalParams_" + i, PARAMS_BYTES, MemoryTypes.HOST_MEM);
        }
        for (int s = 0; s < ATROUS_STEPS.length; s++) {
            this.atrousParamsBuffers[s] = new StorageBuffer[framesNum];
            for (int i = 0; i < framesNum; i++) {
                this.atrousParamsBuffers[s][i] = new StorageBuffer(
                        "Hybrid SvgfAtrousParams_s" + ATROUS_STEPS[s] + "_" + i, PARAMS_BYTES, MemoryTypes.HOST_MEM
                );
            }
        }
    }

    private void createPipelines() {
        this.tParamsDesc = new StorageBufferDescriptor(0, "SvgfParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tMotionDesc = new ImageDescriptor(3, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tDirectDesc = new ImageDescriptor(4, "sampler2D", "directIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tGiHalfDesc = new ImageDescriptor(5, "sampler2D", "giDiffuseHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tCurrDistDesc = new ImageDescriptor(6, "sampler2D", "currDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevDistDesc = new ImageDescriptor(7, "sampler2D", "prevDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevNormDesc = new ImageDescriptor(8, "sampler2D", "prevNormalHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tHistPrevDesc = new ImageDescriptor(9, "sampler2D", "svgfHistoryPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tMomPrevDesc = new ImageDescriptor(10, "sampler2D", "svgfMomentsPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tOutHistCurrDesc = new ImageDescriptor(11, "image2D", "outHistoryCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tOutMomCurrDesc = new ImageDescriptor(12, "image2D", "outMomentsCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tOutAtrousInitDesc = new ImageDescriptor(13, "image2D", "outAtrousInit", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.temporalPipeline = ComputePipeline.builder("svgf_temporal")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/svgf_temporal.comp")
                .addStorageBuffer(this.tParamsDesc)
                .addImageDescriptor(this.tDepthDesc)
                .addImageDescriptor(this.tNormalDesc)
                .addImageDescriptor(this.tMotionDesc)
                .addImageDescriptor(this.tDirectDesc)
                .addImageDescriptor(this.tGiHalfDesc)
                .addImageDescriptor(this.tCurrDistDesc)
                .addImageDescriptor(this.tPrevDistDesc)
                .addImageDescriptor(this.tPrevNormDesc)
                .addImageDescriptor(this.tHistPrevDesc)
                .addImageDescriptor(this.tMomPrevDesc)
                .addImageDescriptor(this.tOutHistCurrDesc)
                .addImageDescriptor(this.tOutMomCurrDesc)
                .addImageDescriptor(this.tOutAtrousInitDesc)
                .build();

        for (int s = 0; s < ATROUS_STEPS.length; s++) {
            this.aParamsDescs[s] = new StorageBufferDescriptor(0, "SvgfParams", VK_SHADER_STAGE_COMPUTE_BIT);
            this.aNormalDescs[s] = new ImageDescriptor(1, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            this.aCurrDistDescs[s] = new ImageDescriptor(2, "sampler2D", "currDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            this.aInAtrousDescs[s] = new ImageDescriptor(3, "sampler2D", "inAtrous", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            this.aOutAtrousDescs[s] = new ImageDescriptor(4, "image2D", "outAtrous", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

            this.atrousPipelines[s] = ComputePipeline.builder("svgf_atrous_s" + ATROUS_STEPS[s])
                    .setShaderResource("/assets/vulkanmod/shaders/hybrid/svgf_atrous.comp")
                    .addStorageBuffer(this.aParamsDescs[s])
                    .addImageDescriptor(this.aNormalDescs[s])
                    .addImageDescriptor(this.aCurrDistDescs[s])
                    .addImageDescriptor(this.aInAtrousDescs[s])
                    .addImageDescriptor(this.aOutAtrousDescs[s])
                    .build();
        }
    }

    public void resize(int newWidth, int newHeight) {
        int w = Math.max(1, newWidth);
        int h = Math.max(1, newHeight);
        if (w == this.width && h == this.height) {
            return;
        }
        freeImages();
        this.width = w;
        this.height = h;
        createImages();
    }

    public void recreateForFrames(int newFramesNum) {
        freeParamsBuffers();
        allocateParamsBuffers(newFramesNum);
    }

    public void resetHistory() {
        this.hasHistory = false;
        this.histPing = 0;
        this.frameCounter = 0;
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            GiManager giManager,
            Matrix4f invCurrMVP,
            Vector3f cameraDelta,
            float jitterDeltaX,
            float jitterDeltaY
    ) {
        if (this.temporalParamsBuffers == null || frameIndex < 0 || frameIndex >= this.temporalParamsBuffers.length) {
            return;
        }

        int prevPing = 1 - this.histPing;
        VulkanImage histPrev = this.history[prevPing];
        VulkanImage momPrev = this.moments[prevPing];
        VulkanImage histCurr = this.history[this.histPing];
        VulkanImage momCurr = this.moments[this.histPing];

        boolean validPrev = this.hasHistory && directLight.hasPrevFrameHistory();
        int giW = giManager.getGiWidth();
        int giH = giManager.getGiHeight();

        writeParams(this.temporalParamsBuffers[frameIndex], giW, giH, 0, validPrev, invCurrMVP, cameraDelta, jitterDeltaX, jitterDeltaY);
        for (int s = 0; s < ATROUS_STEPS.length; s++) {
            writeParams(this.atrousParamsBuffers[s][frameIndex], giW, giH, ATROUS_STEPS[s], validPrev, null, null, 0.0f, 0.0f);
        }

        int gx = (this.width + 7) / 8;
        int gy = (this.height + 7) / 8;

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.SVGF_DENOISE);
        Renderer.pushDebugSection("Hybrid_SVGF");

        try (MemoryStack stack = stackPush()) {
            // 1. Temporal accumulation & joint bilateral GI upsample
            this.temporalReadBatch[0] = histPrev;
            this.temporalReadBatch[1] = momPrev;
            this.temporalWriteBatch[0] = histCurr;
            this.temporalWriteBatch[1] = momCurr;
            this.temporalWriteBatch[2] = this.atrous[0];
            VulkanImage.batchTransitionToCompute(stack, cmd, this.temporalReadBatch, this.temporalWriteBatch);

            this.tParamsDesc.setBuffer(this.temporalParamsBuffers[frameIndex]);
            this.tDepthDesc.setImage(gbuffer.getDepth());
            this.tNormalDesc.setImage(gbuffer.getNormalMat());
            this.tMotionDesc.setImage(gbuffer.getMotion());
            this.tDirectDesc.setImage(directLight.getBlockIrradiance());
            this.tGiHalfDesc.setImage(giManager.getGiPrefilteredHalf());
            this.tCurrDistDesc.setImage(directLight.getCurrDistHistory());
            this.tPrevDistDesc.setImage(directLight.getPrevDistHistory());
            this.tPrevNormDesc.setImage(gbuffer.getPrevNormalMat());
            this.tHistPrevDesc.setImage(histPrev);
            this.tMomPrevDesc.setImage(momPrev);
            this.tOutHistCurrDesc.setImage(histCurr);
            this.tOutMomCurrDesc.setImage(momCurr);
            this.tOutAtrousInitDesc.setImage(this.atrous[0]);

            this.temporalPipeline.dispatch(cmd, frameIndex, gx, gy, 1);

            // 2. 3x A-Trous edge-stopping iterations (step = 1, 2, 4):
            // atrous[0] -> atrous[1] -> atrous[0] -> atrous[1]
            // (histCurr and momCurr are only read next frame; their GENERAL->SHADER_READ_ONLY
            // transition happens at the start of next frame's render without stalling A-Trous.)
            for (int s = 0; s < ATROUS_STEPS.length; s++) {
                VulkanImage src = this.atrous[s & 1];
                VulkanImage dst = this.atrous[1 - (s & 1)];

                this.atrousReadBatch[0] = src;
                this.atrousWriteBatch[0] = dst;
                VulkanImage.batchTransitionToCompute(stack, cmd, this.atrousReadBatch, this.atrousWriteBatch);

                this.aParamsDescs[s].setBuffer(this.atrousParamsBuffers[s][frameIndex]);
                this.aNormalDescs[s].setImage(gbuffer.getNormalMat());
                this.aCurrDistDescs[s].setImage(directLight.getCurrDistHistory());
                this.aInAtrousDescs[s].setImage(src);
                this.aOutAtrousDescs[s].setImage(dst);

                this.atrousPipelines[s].dispatch(cmd, frameIndex, gx, gy, 1);
            }

            // Final output lives in atrous[(ATROUS_STEPS.length) & 1]
            this.finalReadBatch[0] = getDenoisedIrradiance();
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.finalReadBatch);
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.SVGF_DENOISE);

        this.histPing = prevPing;
        this.hasHistory = true;
        this.frameCounter++;
    }

    private void writeParams(
            StorageBuffer buf, int giW, int giH, int stepSize, boolean validPrev,
            Matrix4f invCurrMVP, Vector3f cameraDelta,
            float jitterDeltaX, float jitterDeltaY
    ) {
        long ptr = buf.getDataPtr();
        MemoryUtil.memPutInt(ptr, this.width);
        MemoryUtil.memPutInt(ptr + 4L, this.height);
        MemoryUtil.memPutInt(ptr + 8L, giW);
        MemoryUtil.memPutInt(ptr + 12L, giH);
        MemoryUtil.memPutInt(ptr + 16L, stepSize);
        MemoryUtil.memPutInt(ptr + 20L, validPrev ? 1 : 0);
        MemoryUtil.memPutInt(ptr + 24L, this.frameCounter);
        MemoryUtil.memPutInt(ptr + 28L, 0);
        if (cameraDelta != null) {
            MemoryUtil.memPutFloat(ptr + 32L, cameraDelta.x);
            MemoryUtil.memPutFloat(ptr + 36L, cameraDelta.y);
            MemoryUtil.memPutFloat(ptr + 40L, cameraDelta.z);
            MemoryUtil.memPutFloat(ptr + 44L, 0.0f);
        }
        if (invCurrMVP != null) {
            FloatBuffer fb = MemoryUtil.memFloatBuffer(ptr + 48L, 16);
            invCurrMVP.get(0, fb);
        }
        MemoryUtil.memPutFloat(ptr + 112L, jitterDeltaX);
        MemoryUtil.memPutFloat(ptr + 116L, jitterDeltaY);
        MemoryUtil.memPutFloat(ptr + 120L, 0.0f);
        MemoryUtil.memPutFloat(ptr + 124L, 0.0f);
    }

    private void freeImages() {
        for (int i = 0; i < 2; i++) {
            if (this.history[i] != null) {
                this.history[i].free();
                this.history[i] = null;
            }
            if (this.moments[i] != null) {
                this.moments[i].free();
                this.moments[i] = null;
            }
            if (this.atrous[i] != null) {
                this.atrous[i].free();
                this.atrous[i] = null;
            }
        }
    }

    private void freeParamsBuffers() {
        if (this.temporalParamsBuffers != null) {
            for (StorageBuffer buf : this.temporalParamsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.temporalParamsBuffers = null;
        }
        for (int s = 0; s < ATROUS_STEPS.length; s++) {
            if (this.atrousParamsBuffers[s] != null) {
                for (StorageBuffer buf : this.atrousParamsBuffers[s]) {
                    if (buf != null) {
                        buf.scheduleFree();
                    }
                }
                this.atrousParamsBuffers[s] = null;
            }
        }
    }

    public void cleanUp() {
        if (this.temporalPipeline != null) {
            this.temporalPipeline.cleanUp();
            this.temporalPipeline = null;
        }
        for (int s = 0; s < ATROUS_STEPS.length; s++) {
            if (this.atrousPipelines[s] != null) {
                this.atrousPipelines[s].cleanUp();
                this.atrousPipelines[s] = null;
            }
        }
        freeParamsBuffers();
        freeImages();
    }

    public VulkanImage getDenoisedIrradiance() {
        return this.atrous[ATROUS_STEPS.length & 1];
    }
}
