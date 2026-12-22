package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 5 lightweight compute SVGF denoiser operating strictly on demodulated irradiance
 * ({@code directIrradiance + jointUpsampled(giDiffuseHalf)}):
 * <ol>
 *     <li>{@code svgf_temporal.comp}: joint depth/normal bilateral upsample + temporal reprojection + moments/variance</li>
 *     <li>3x {@code svgf_atrous.comp} iterations ({@code stepSize = 1, 2, 5})</li>
 * </ol>
 */
public class SvgfDenoiserManager {

    private static final int[] ATROUS_STEPS = {1, 2, 5};
    // ivec4 renderAndGiSize [0..15] + ivec4 flags [16..31] + vec4 cameraDelta [32..47] + mat4 invCurrMVP [48..111] + vec4 jitterDelta [112..127]
    public static final int PARAMS_BYTES = 128;

    private int width;
    private int height;

    private final VulkanImage[] history = new VulkanImage[2];
    private final VulkanImage[] moments = new VulkanImage[2];
    private final VulkanImage[] atrous = new VulkanImage[2];

    private PerFrameParamBuffer temporalParamsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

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

    private ComputePipeline atrousPipeline;
    private ImageDescriptor aNormalDesc;
    private ImageDescriptor aCurrDistDesc;
    private ImageDescriptor aInAtrousDesc;
    private ImageDescriptor aOutAtrousDesc;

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
            this.history[i] = HybridResourceUtil.createComputeTarget2D("Hybrid SvgfHistory_" + i, this.width, this.height, VK_FORMAT_R16G16B16A16_SFLOAT, false, true);
            this.moments[i] = HybridResourceUtil.createComputeTarget2D("Hybrid SvgfMoments_" + i, this.width, this.height, VK_FORMAT_R32G32_SFLOAT, false, true);
            this.atrous[i] = HybridResourceUtil.createComputeTarget2D("Hybrid SvgfAtrous_" + i, this.width, this.height, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        }
        this.histPing = 0;
        this.hasHistory = false;
    }

    private void allocateParamsBuffers(int framesNum) {
        this.temporalParamsBuffers = new PerFrameParamBuffer("Hybrid SvgfTemporalParams", PARAMS_BYTES, framesNum);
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

        this.aNormalDesc = new ImageDescriptor(0, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aCurrDistDesc = new ImageDescriptor(1, "sampler2D", "currDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aInAtrousDesc = new ImageDescriptor(2, "sampler2D", "inAtrous", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aOutAtrousDesc = new ImageDescriptor(3, "image2D", "outAtrous", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.atrousPipeline = ComputePipeline.builder("svgf_atrous")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/svgf_atrous.comp")
                .setPushConstantSize(16)
                .addImageDescriptor(this.aNormalDesc)
                .addImageDescriptor(this.aCurrDistDesc)
                .addImageDescriptor(this.aInAtrousDesc)
                .addImageDescriptor(this.aOutAtrousDesc)
                .build();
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
        if (this.temporalParamsBuffers != null) {
            this.temporalParamsBuffers.recreateForFrames(newFramesNum);
        } else {
            allocateParamsBuffers(newFramesNum);
        }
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
        StorageBuffer paramsBuf = this.temporalParamsBuffers != null ? this.temporalParamsBuffers.get(frameIndex) : null;
        if (paramsBuf == null) {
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

        writeParams(paramsBuf, giW, giH, 0, validPrev, invCurrMVP, cameraDelta, jitterDeltaX, jitterDeltaY);

        int gx = HybridResourceUtil.divUp(this.width, 8);
        int gy = HybridResourceUtil.divUp(this.height, 8);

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

            this.tParamsDesc.setBuffer(paramsBuf);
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

            // 2. 3x A-Trous edge-stopping iterations (step = 1, 2, 5):
            // atrous[0] -> atrous[1] -> atrous[0] -> atrous[1]
            // (histCurr and momCurr are only read next frame; their GENERAL->SHADER_READ_ONLY
            // transition happens at the start of next frame's render without stalling A-Trous.)
            for (int s = 0; s < ATROUS_STEPS.length; s++) {
                VulkanImage src = this.atrous[s & 1];
                VulkanImage dst = this.atrous[1 - (s & 1)];

                this.atrousReadBatch[0] = src;
                this.atrousWriteBatch[0] = dst;
                VulkanImage.batchTransitionToCompute(stack, cmd, this.atrousReadBatch, this.atrousWriteBatch);

                this.aNormalDesc.setImage(gbuffer.getNormalMat());
                this.aCurrDistDesc.setImage(directLight.getCurrDistHistory());
                this.aInAtrousDesc.setImage(src);
                this.aOutAtrousDesc.setImage(dst);

                this.atrousPipeline.bind(cmd, frameIndex);
                this.atrousPipeline.pushConstantsInt4(cmd, this.width, this.height, ATROUS_STEPS[s], 0);
                this.atrousPipeline.dispatch(cmd, gx, gy, 1);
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
        float cdx = cameraDelta != null ? cameraDelta.x : 0.0f;
        float cdy = cameraDelta != null ? cameraDelta.y : 0.0f;
        float cdz = cameraDelta != null ? cameraDelta.z : 0.0f;

        this.paramWriter.reset(buf)
                // offset 0: renderAndGiSize
                .putIVec4(this.width, this.height, giW, giH)
                // offset 16: flags (stepSize kept explicit at 0 for unused slot)
                .putIVec4(stepSize, validPrev ? 1 : 0, this.frameCounter, 0)
                // offset 32: cameraDelta (zeroed if null)
                .putVec4(cdx, cdy, cdz, 0.0f)
                // offset 48: invCurrMVP (identity if null)
                .putMat4(invCurrMVP)
                // offset 112: jitterDelta
                .putVec4(jitterDeltaX, jitterDeltaY, 0.0f, 0.0f)
                .finish(PARAMS_BYTES);
    }

    private void freeImages() {
        for (int i = 0; i < 2; i++) {
            this.history[i] = HybridResourceUtil.freeImage(this.history[i]);
            this.moments[i] = HybridResourceUtil.freeImage(this.moments[i]);
            this.atrous[i] = HybridResourceUtil.freeImage(this.atrous[i]);
        }
    }

    private void freeParamsBuffers() {
        if (this.temporalParamsBuffers != null) {
            this.temporalParamsBuffers.free();
            this.temporalParamsBuffers = null;
        }
    }

    public void cleanUp() {
        this.temporalPipeline = HybridResourceUtil.cleanUpPipeline(this.temporalPipeline);
        this.atrousPipeline = HybridResourceUtil.cleanUpPipeline(this.atrousPipeline);
        freeParamsBuffers();
        freeImages();
    }

    public VulkanImage getDenoisedIrradiance() {
        return this.atrous[ATROUS_STEPS.length & 1];
    }
}
