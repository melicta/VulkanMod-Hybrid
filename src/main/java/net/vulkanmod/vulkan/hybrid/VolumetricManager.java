package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.world.level.material.FogType;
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
 * Step 6 volumetric atmosphere manager:
 * <ul>
 *     <li>Half-res volumetric NUBIS clouds ({@code cloud_halfres.comp}) with temporal sky reprojection</li>
 *     <li>{@code 128x64x128} froxel volumetric fog ({@code froxel_inject.comp} + {@code froxel_raymarch.comp})
 *         with directional sun god-rays, ambient sky haze and the height density profile</li>
 *     <li>World-anchored near-field block-light volume ({@link BlockFogManager})</li>
 *     <li>Full-render-res HDR composition ({@code volumetric_composite.comp}) -> {@code hdrColor}</li>
 * </ul>
 */
public class VolumetricManager {

    private static final int FROXEL_X = 128;
    private static final int FROXEL_Y = 64;
    private static final int FROXEL_Z = 64;
    private static final float FROXEL_NEAR = 0.5f;
    private static final float FROXEL_FAR = 320.0f;
    private static final float CLOUD_BOTTOM_Y = 150.0f;
    private static final float CLOUD_TOP_Y = 215.0f;
    private static final int CLOUD_NOISE_DIM = 64;

    // VolumetricParams std430 size: 3 mat4 (192) + 6 vec4 (96) + 3 ivec4 (48) + vec4 (16) + ivec4 (16)
    // + block-fog tail: ivec4 (16) + 3 vec4 (48) = 432 bytes
    private static final int PARAMS_BYTES = 432;

    private int renderWidth;
    private int renderHeight;
    private int giWidth;
    private int giHeight;

    private final VulkanImage[] cloudHistory = new VulkanImage[2];
    private final VulkanImage[] froxelRaw = new VulkanImage[2];
    private VulkanImage froxelAccum;
    private VulkanImage hdrColor;
    private VulkanImage cloudNoise3D;
    private boolean cloudNoiseReady = false;

    private StorageBuffer[] paramsBuffers;
    private BlockFogManager blockFog;

    // Absolute camera position in 0.5-block cells (block-fog world anchoring, double precision in Java)
    private int camCellX;
    private int camCellY;
    private int camCellZ;
    private float camFracCellX;
    private float camFracCellY;
    private float camFracCellZ;

    private ComputePipeline cloudNoiseInitPipeline;
    private ImageDescriptor cnOutDesc;

    private ComputePipeline cloudPipeline;
    private StorageBufferDescriptor cParamsDesc;
    private ImageDescriptor cDepthDesc;
    private ImageDescriptor cInCloudDesc;
    private ImageDescriptor cOutCloudDesc;
    private ImageDescriptor cNoiseDesc;

    private ComputePipeline froxelInjectPipeline;
    private StorageBufferDescriptor fParamsDesc;
    private ImageDescriptor fShadowDesc;
    private ImageDescriptor fInFroxelDesc;
    private ImageDescriptor fOutFroxelDesc;
    private ImageDescriptor fVoxelOccDesc;

    private ComputePipeline froxelRaymarchPipeline;
    private StorageBufferDescriptor rParamsDesc;
    private ImageDescriptor rInFroxelRawDesc;
    private ImageDescriptor rOutFroxelAccumDesc;

    private ComputePipeline compositePipeline;
    private StorageBufferDescriptor mParamsDesc;
    private ImageDescriptor mDepthDesc;
    private ImageDescriptor mAlbedoDesc;
    private ImageDescriptor mNormalDesc;
    private ImageDescriptor mEmissiveDesc;
    private ImageDescriptor mSunDesc;
    private ImageDescriptor mDenoisedDesc;
    private ImageDescriptor mOutDepthR32fDesc;
    private ImageDescriptor mCloudDesc;
    private ImageDescriptor mFroxelAccumDesc;
    private ImageDescriptor mBlockFogDesc;
    private ImageDescriptor mOutHdrDesc;

    private int ping = 0;
    private int lastCurrPing = 0;
    private int frameCounter = 0;
    private boolean hasHistory = false;

    public void init(int renderWidth, int renderHeight, int framesNum) {
        updateDimensions(renderWidth, renderHeight);
        createFroxelImages();
        createScreenTargets();
        allocateParamsBuffers(framesNum);
        createPipelines();

        this.blockFog = new BlockFogManager();
        this.blockFog.init(this.renderWidth, this.renderHeight, framesNum);
    }

    private void updateDimensions(int w, int h) {
        this.renderWidth = Math.max(1, w);
        this.renderHeight = Math.max(1, h);
        this.giWidth = Math.max(1, this.renderWidth / 2);
        this.giHeight = Math.max(1, this.renderHeight / 2);
    }

    private void createFroxelImages() {
        for (int i = 0; i < 2; i++) {
            this.froxelRaw[i] = VulkanImage.builder(FROXEL_X, FROXEL_Y, FROXEL_Z)
                    .setName("Hybrid FroxelRaw_" + i)
                    .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                    .setLinearFiltering(true)
                    .setClamp(true)
                    .createVulkanImage();
        }
        this.froxelAccum = VulkanImage.builder(FROXEL_X, FROXEL_Y, FROXEL_Z)
                .setName("Hybrid FroxelAccum")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
        this.cloudNoise3D = VulkanImage.builder(CLOUD_NOISE_DIM, CLOUD_NOISE_DIM, CLOUD_NOISE_DIM)
                .setName("Hybrid CloudNoise3D")
                .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(true)
                .setClamp(false)
                .createVulkanImage();
        this.cloudNoiseReady = false;
    }

    private void createScreenTargets() {
        for (int i = 0; i < 2; i++) {
            this.cloudHistory[i] = VulkanImage.builder(this.giWidth, this.giHeight)
                    .setName("Hybrid CloudHalf_" + i)
                    .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                    .setLinearFiltering(true)
                    .setClamp(true)
                    .createVulkanImage();
        }
        this.hdrColor = VulkanImage.builder(this.renderWidth, this.renderHeight)
                .setName("Hybrid HdrColor")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
        this.ping = 0;
        this.lastCurrPing = 0;
        this.hasHistory = false;
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new StorageBuffer[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.paramsBuffers[i] = new StorageBuffer("Hybrid VolumetricParams_" + i, PARAMS_BYTES, MemoryTypes.HOST_MEM);
        }
    }

    private void createPipelines() {
        this.cnOutDesc = new ImageDescriptor(0, "image3D", "outCloudNoise", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.cloudNoiseInitPipeline = ComputePipeline.builder("cloud_noise_init")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_noise_init.comp")
                .addImageDescriptor(this.cnOutDesc)
                .build();

        this.cParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.cDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.cInCloudDesc = new ImageDescriptor(2, "sampler2D", "inCloudHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.cOutCloudDesc = new ImageDescriptor(3, "image2D", "outCloudCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.cNoiseDesc = new ImageDescriptor(4, "sampler3D", "cloudNoise3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.cloudPipeline = ComputePipeline.builder("cloud_halfres")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_halfres.comp")
                .addStorageBuffer(this.cParamsDesc)
                .addImageDescriptor(this.cDepthDesc)
                .addImageDescriptor(this.cInCloudDesc)
                .addImageDescriptor(this.cOutCloudDesc)
                .addImageDescriptor(this.cNoiseDesc)
                .build();

        this.fParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fShadowDesc = new ImageDescriptor(1, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fInFroxelDesc = new ImageDescriptor(2, "sampler3D", "inFroxelPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fOutFroxelDesc = new ImageDescriptor(3, "image3D", "outFroxelRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.fVoxelOccDesc = new ImageDescriptor(4, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.froxelInjectPipeline = ComputePipeline.builder("froxel_inject")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/froxel_inject.comp")
                .addStorageBuffer(this.fParamsDesc)
                .addImageDescriptor(this.fShadowDesc)
                .addImageDescriptor(this.fInFroxelDesc)
                .addImageDescriptor(this.fOutFroxelDesc)
                .addImageDescriptor(this.fVoxelOccDesc)
                .build();

        this.rParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rInFroxelRawDesc = new ImageDescriptor(1, "sampler3D", "inFroxelRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rOutFroxelAccumDesc = new ImageDescriptor(2, "image3D", "outFroxelAccum", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.froxelRaymarchPipeline = ComputePipeline.builder("froxel_raymarch")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/froxel_raymarch.comp")
                .addStorageBuffer(this.rParamsDesc)
                .addImageDescriptor(this.rInFroxelRawDesc)
                .addImageDescriptor(this.rOutFroxelAccumDesc)
                .build();

        this.mParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.mDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mAlbedoDesc = new ImageDescriptor(2, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mNormalDesc = new ImageDescriptor(3, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mEmissiveDesc = new ImageDescriptor(4, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mSunDesc = new ImageDescriptor(5, "sampler2D", "sunIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mDenoisedDesc = new ImageDescriptor(6, "sampler2D", "denoisedIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mOutDepthR32fDesc = new ImageDescriptor(7, "image2D", "outDepthR32f", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.mCloudDesc = new ImageDescriptor(8, "sampler2D", "cloudHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mFroxelAccumDesc = new ImageDescriptor(9, "sampler3D", "froxelAccum", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mBlockFogDesc = new ImageDescriptor(11, "sampler2D", "blockFogHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mOutHdrDesc = new ImageDescriptor(10, "image2D", "outHdrColor", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.compositePipeline = ComputePipeline.builder("volumetric_composite")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/volumetric_composite.comp")
                .addStorageBuffer(this.mParamsDesc)
                .addImageDescriptor(this.mDepthDesc)
                .addImageDescriptor(this.mAlbedoDesc)
                .addImageDescriptor(this.mNormalDesc)
                .addImageDescriptor(this.mEmissiveDesc)
                .addImageDescriptor(this.mSunDesc)
                .addImageDescriptor(this.mDenoisedDesc)
                .addImageDescriptor(this.mOutDepthR32fDesc)
                .addImageDescriptor(this.mCloudDesc)
                .addImageDescriptor(this.mFroxelAccumDesc)
                .addImageDescriptor(this.mBlockFogDesc)
                .addImageDescriptor(this.mOutHdrDesc)
                .build();
    }

    public void resize(int newRenderWidth, int newRenderHeight) {
        int w = Math.max(1, newRenderWidth);
        int h = Math.max(1, newRenderHeight);
        if (w == this.renderWidth && h == this.renderHeight) {
            return;
        }
        freeScreenTargets();
        updateDimensions(w, h);
        createScreenTargets();
        if (this.blockFog != null) {
            this.blockFog.resize(this.renderWidth, this.renderHeight);
        }
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.cloudNoiseInitPipeline != null) {
            this.cloudNoiseInitPipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.cloudPipeline != null) {
            this.cloudPipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.froxelInjectPipeline != null) {
            this.froxelInjectPipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.froxelRaymarchPipeline != null) {
            this.froxelRaymarchPipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.compositePipeline != null) {
            this.compositePipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.blockFog != null) {
            this.blockFog.recreateForFrames(newFramesNum);
        }
        freeParamsBuffers();
        allocateParamsBuffers(newFramesNum);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            DirectLightManager directLight,
            GiManager giManager,
            SvgfDenoiserManager svgf,
            VulkanImage depthR32f,
            Matrix4f invCurrMVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float timeSec
    ) {
        if (this.paramsBuffers == null || frameIndex < 0 || frameIndex >= this.paramsBuffers.length) {
            return;
        }

        updateCameraCells(camX, camY, camZ);

        StorageBuffer paramsBuf = this.paramsBuffers[frameIndex];
        writeParams(paramsBuf, shadowMap, voxelWorld, lightGrid, invCurrMVP, prevUnjitteredVP, cameraDelta, camX, camY, camZ, timeSec);

        int prevPing = 1 - this.ping;
        VulkanImage inCloud = this.cloudHistory[prevPing];
        VulkanImage outCloud = this.cloudHistory[this.ping];
        VulkanImage inFroxel = this.froxelRaw[prevPing];
        VulkanImage outFroxel = this.froxelRaw[this.ping];

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.CLOUDS_FOG);
        Renderer.pushDebugSection("Hybrid_Volumetrics");

        try (MemoryStack stack = stackPush()) {
            // 0. One-time 64^3 4-octave periodic cloud noise LUT initialization
            if (!this.cloudNoiseReady && this.cloudNoise3D != null && this.cloudNoiseInitPipeline != null) {
                transitionToComputeWrite(cmd, stack, this.cloudNoise3D);
                this.cnOutDesc.setImage(this.cloudNoise3D);
                int ng = CLOUD_NOISE_DIM / 8;
                this.cloudNoiseInitPipeline.dispatch(cmd, frameIndex, ng, ng, ng);
                transitionComputeWriteToShaderRead(cmd, stack, this.cloudNoise3D);
                this.cloudNoiseReady = true;
            }

            // 1. Half-res NUBIS clouds
            transitionToComputeRead(cmd, stack, inCloud);
            transitionToComputeWrite(cmd, stack, outCloud);

            this.cParamsDesc.setBuffer(paramsBuf);
            this.cDepthDesc.setImage(gbuffer.getDepth());
            this.cInCloudDesc.setImage(inCloud);
            this.cOutCloudDesc.setImage(outCloud);
            this.cNoiseDesc.setImage(this.cloudNoise3D);

            int giGx = (this.giWidth + 7) / 8;
            int giGy = (this.giHeight + 7) / 8;
            this.cloudPipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);

            // 2. 128x64x64 froxel injection (overlaps with cloud_halfres; outCloud transitioned before composite)
            transitionToComputeRead(cmd, stack, inFroxel);
            transitionToComputeWrite(cmd, stack, outFroxel);

            this.fParamsDesc.setBuffer(paramsBuf);
            this.fShadowDesc.setImage(shadowMap.getDepthImage());
            this.fInFroxelDesc.setImage(inFroxel);
            this.fOutFroxelDesc.setImage(outFroxel);
            this.fVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());

            this.froxelInjectPipeline.dispatch(cmd, frameIndex, FROXEL_X / 8, FROXEL_Y / 8, FROXEL_Z / 4);

            transitionComputeWriteToShaderRead(cmd, stack, outFroxel);

            // 3. Front-to-back froxel Beer-Lambert raymarch integration
            transitionToComputeWrite(cmd, stack, this.froxelAccum);

            this.rParamsDesc.setBuffer(paramsBuf);
            this.rInFroxelRawDesc.setImage(outFroxel);
            this.rOutFroxelAccumDesc.setImage(this.froxelAccum);

            this.froxelRaymarchPipeline.dispatch(cmd, frameIndex, FROXEL_X / 8, FROXEL_Y / 8, 1);

            transitionComputeWriteToShaderRead(cmd, stack, this.froxelAccum);

            // 4. World-anchored near-field block-light volume (1/16 refresh + half-res march)
            if (this.blockFog != null) {
                GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.BLOCK_FOG);
                Renderer.pushDebugSection("Hybrid_BlockFog");
                this.blockFog.render(cmd, frameIndex, paramsBuf, gbuffer, voxelWorld, lightGrid,
                        this.camCellX, this.camCellY, this.camCellZ);
                Renderer.popDebugSection();
                GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.BLOCK_FOG);
            }

            // 5. Full-render-res HDR composition into hdrColor (+ fused depth_to_r32f for FSR3)
            transitionComputeWriteToShaderRead(cmd, stack, outCloud);
            transitionToComputeWrite(cmd, stack, this.hdrColor);
            if (depthR32f != null) {
                transitionToComputeWrite(cmd, stack, depthR32f);
            }

            this.mParamsDesc.setBuffer(paramsBuf);
            this.mDepthDesc.setImage(gbuffer.getDepth());
            this.mAlbedoDesc.setImage(gbuffer.getAlbedo());
            this.mNormalDesc.setImage(gbuffer.getNormalMat());
            this.mEmissiveDesc.setImage(gbuffer.getEmissive());
            this.mSunDesc.setImage(directLight.getSunIrradiance());
            this.mDenoisedDesc.setImage(svgf.getDenoisedIrradiance());
            this.mOutDepthR32fDesc.setImage(depthR32f != null ? depthR32f : this.hdrColor);
            this.mCloudDesc.setImage(outCloud);
            this.mFroxelAccumDesc.setImage(this.froxelAccum);
            this.mBlockFogDesc.setImage(this.blockFog != null ? this.blockFog.getHalfFog() : this.hdrColor);
            this.mOutHdrDesc.setImage(this.hdrColor);

            int fullGx = (this.renderWidth + 7) / 8;
            int fullGy = (this.renderHeight + 7) / 8;
            this.compositePipeline.dispatch(cmd, frameIndex, fullGx, fullGy, 1);

            transitionComputeWriteToShaderRead(cmd, stack, this.hdrColor);
            if (depthR32f != null) {
                transitionComputeWriteToShaderRead(cmd, stack, depthR32f);
            }
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.CLOUDS_FOG);

        this.lastCurrPing = this.ping;
        this.ping = prevPing;
        this.hasHistory = true;
        this.frameCounter++;
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            Matrix4f invCurrMVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float timeSec
    ) {
        long ptr = paramsBuf.getDataPtr();
        FloatBuffer fb = MemoryUtil.memFloatBuffer(ptr, 48);
        invCurrMVP.get(0, fb);
        prevUnjitteredVP.get(16, fb);
        shadowMap.getShadowVPMatrix().get(32, fb);

        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        boolean isUnderwater = false;
        Minecraft mc = Minecraft.getInstance();
        if (mc.gameRenderer != null && mc.gameRenderer.getMainCamera() != null) {
            isUnderwater = mc.gameRenderer.getMainCamera().getFluidInCamera() == FogType.WATER;
        }

        // offset 192: sunDirAndElev
        MemoryUtil.memPutFloat(ptr + 192L, sunDir.x);
        MemoryUtil.memPutFloat(ptr + 196L, sunDir.y);
        MemoryUtil.memPutFloat(ptr + 200L, sunDir.z);
        MemoryUtil.memPutFloat(ptr + 204L, shadowMap.getRawSunElevation());

        // offset 208: sunColorAndIntensity
        MemoryUtil.memPutFloat(ptr + 208L, sunColor.x);
        MemoryUtil.memPutFloat(ptr + 212L, sunColor.y);
        MemoryUtil.memPutFloat(ptr + 216L, sunColor.z);
        MemoryUtil.memPutFloat(ptr + 220L, shadowMap.getSunIntensity());

        // offset 224: camWorldPosAndTime (mod-1024 XZ avoids float precision drift in procedural cloud noise)
        MemoryUtil.memPutFloat(ptr + 224L, (float) (camX - Math.floor(camX / 1024.0) * 1024.0));
        MemoryUtil.memPutFloat(ptr + 228L, (float) camY);
        MemoryUtil.memPutFloat(ptr + 232L, (float) (camZ - Math.floor(camZ / 1024.0) * 1024.0));
        MemoryUtil.memPutFloat(ptr + 236L, timeSec);

        // offset 240: lightGridCamOffset + activeLightCount
        MemoryUtil.memPutFloat(ptr + 240L, (float) (camX - lightGrid.getGridOriginBlockX()));
        MemoryUtil.memPutFloat(ptr + 244L, (float) (camY - lightGrid.getGridOriginBlockY()));
        MemoryUtil.memPutFloat(ptr + 248L, (float) (camZ - lightGrid.getGridOriginBlockZ()));
        MemoryUtil.memPutFloat(ptr + 252L, (float) lightGrid.getActiveLightCount());

        // offset 256: cameraDeltaAndNear
        MemoryUtil.memPutFloat(ptr + 256L, cameraDelta.x);
        MemoryUtil.memPutFloat(ptr + 260L, cameraDelta.y);
        MemoryUtil.memPutFloat(ptr + 264L, cameraDelta.z);
        MemoryUtil.memPutFloat(ptr + 268L, FROXEL_NEAR);

        // offset 272: fogParams (w = isUnderwater)
        MemoryUtil.memPutFloat(ptr + 272L, FROXEL_FAR);
        MemoryUtil.memPutFloat(ptr + 276L, CLOUD_BOTTOM_Y);
        MemoryUtil.memPutFloat(ptr + 280L, CLOUD_TOP_Y);
        MemoryUtil.memPutFloat(ptr + 284L, isUnderwater ? 1.0f : 0.0f);

        // offset 288: lightGridOriginCell + hasHistory
        MemoryUtil.memPutInt(ptr + 288L, lightGrid.getGridOriginCellX());
        MemoryUtil.memPutInt(ptr + 292L, lightGrid.getGridOriginCellY());
        MemoryUtil.memPutInt(ptr + 296L, lightGrid.getGridOriginCellZ());
        MemoryUtil.memPutInt(ptr + 300L, this.hasHistory ? 1 : 0);

        // offset 304: renderAndGiSize
        MemoryUtil.memPutInt(ptr + 304L, this.renderWidth);
        MemoryUtil.memPutInt(ptr + 308L, this.renderHeight);
        MemoryUtil.memPutInt(ptr + 312L, this.giWidth);
        MemoryUtil.memPutInt(ptr + 316L, this.giHeight);

        // offset 320: froxelSize + frameCounter
        MemoryUtil.memPutInt(ptr + 320L, FROXEL_X);
        MemoryUtil.memPutInt(ptr + 324L, FROXEL_Y);
        MemoryUtil.memPutInt(ptr + 328L, FROXEL_Z);
        MemoryUtil.memPutInt(ptr + 332L, this.frameCounter);

        // offset 336: voxelCamOffset
        MemoryUtil.memPutFloat(ptr + 336L, (float) (camX - voxelWorld.getOriginBlockX()));
        MemoryUtil.memPutFloat(ptr + 340L, (float) (camY - voxelWorld.getOriginBlockY()));
        MemoryUtil.memPutFloat(ptr + 344L, (float) (camZ - voxelWorld.getOriginBlockZ()));
        MemoryUtil.memPutFloat(ptr + 348L, 0.0f);

        // offset 352: voxelOriginMod
        MemoryUtil.memPutInt(ptr + 352L, voxelWorld.getOriginBlockX() & 127);
        MemoryUtil.memPutInt(ptr + 356L, voxelWorld.getOriginBlockY() & 127);
        MemoryUtil.memPutInt(ptr + 360L, voxelWorld.getOriginBlockZ() & 127);
        MemoryUtil.memPutInt(ptr + 364L, 0);

        // offset 368: blockFogCamCell (absolute 0.5-block cell of the camera, world anchored)
        MemoryUtil.memPutInt(ptr + 368L, this.camCellX);
        MemoryUtil.memPutInt(ptr + 372L, this.camCellY);
        MemoryUtil.memPutInt(ptr + 376L, this.camCellZ);
        MemoryUtil.memPutInt(ptr + 380L, 0);

        // offset 384: blockFogAnchor (continuous volume texel space origin, cell units)
        MemoryUtil.memPutFloat(ptr + 384L, (float) (this.camCellX & (BlockFogManager.EXTENT_X - 1)) + this.camFracCellX);
        MemoryUtil.memPutFloat(ptr + 388L, (float) (this.camCellY & (BlockFogManager.EXTENT_Y - 1)) + this.camFracCellY);
        MemoryUtil.memPutFloat(ptr + 392L, (float) (this.camCellZ & (BlockFogManager.EXTENT_Z - 1)) + this.camFracCellZ);
        MemoryUtil.memPutFloat(ptr + 396L, 0.0f);

        // offset 400: blockFogFrac (camera position inside its 0.5-block cell, [0,1) per axis)
        MemoryUtil.memPutFloat(ptr + 400L, this.camFracCellX);
        MemoryUtil.memPutFloat(ptr + 404L, this.camFracCellY);
        MemoryUtil.memPutFloat(ptr + 408L, this.camFracCellZ);
        MemoryUtil.memPutFloat(ptr + 412L, 0.0f);

        // offset 416: blockFogParams (calibration, enabled)
        MemoryUtil.memPutFloat(ptr + 416L, HybridConfig.BLOCK_FOG_CALIBRATION);
        MemoryUtil.memPutFloat(ptr + 420L, HybridConfig.BLOCK_FOG_ENABLED ? 1.0f : 0.0f);
        MemoryUtil.memPutFloat(ptr + 424L, 0.0f);
        MemoryUtil.memPutFloat(ptr + 428L, 0.0f);
    }

    private void updateCameraCells(double camX, double camY, double camZ) {
        double cellX = Math.floor(camX * (double) (1.0f / BlockFogManager.CELL_SIZE));
        double cellY = Math.floor(camY * (double) (1.0f / BlockFogManager.CELL_SIZE));
        double cellZ = Math.floor(camZ * (double) (1.0f / BlockFogManager.CELL_SIZE));
        this.camCellX = (int) cellX;
        this.camCellY = (int) cellY;
        this.camCellZ = (int) cellZ;
        this.camFracCellX = (float) (camX * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellX);
        this.camFracCellY = (float) (camY * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellY);
        this.camFracCellZ = (float) (camZ * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellZ);
    }

    private static void transitionToComputeRead(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image) {
        int oldLayout = image.getCurrentLayout();
        if (oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }
        long srcStage = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
        long srcAccess = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? 0L
                : VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
        image.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                oldLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private static void transitionToComputeWrite(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image) {
        int oldLayout = image.getCurrentLayout();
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
        image.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                oldLayout, VK_IMAGE_LAYOUT_GENERAL
        );
    }

    private static void transitionComputeWriteToShaderRead(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image) {
        image.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private void freeScreenTargets() {
        for (int i = 0; i < 2; i++) {
            if (this.cloudHistory[i] != null) {
                this.cloudHistory[i].free();
                this.cloudHistory[i] = null;
            }
        }
        if (this.hdrColor != null) {
            this.hdrColor.free();
            this.hdrColor = null;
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
    }

    public void cleanUp() {
        if (this.cloudNoiseInitPipeline != null) {
            this.cloudNoiseInitPipeline.cleanUp();
            this.cloudNoiseInitPipeline = null;
        }
        if (this.cloudPipeline != null) {
            this.cloudPipeline.cleanUp();
            this.cloudPipeline = null;
        }
        if (this.froxelInjectPipeline != null) {
            this.froxelInjectPipeline.cleanUp();
            this.froxelInjectPipeline = null;
        }
        if (this.froxelRaymarchPipeline != null) {
            this.froxelRaymarchPipeline.cleanUp();
            this.froxelRaymarchPipeline = null;
        }
        if (this.compositePipeline != null) {
            this.compositePipeline.cleanUp();
            this.compositePipeline = null;
        }
        if (this.blockFog != null) {
            this.blockFog.cleanUp();
            this.blockFog = null;
        }
        freeParamsBuffers();
        freeScreenTargets();
        for (int i = 0; i < 2; i++) {
            if (this.froxelRaw[i] != null) {
                this.froxelRaw[i].free();
                this.froxelRaw[i] = null;
            }
        }
        if (this.froxelAccum != null) {
            this.froxelAccum.free();
            this.froxelAccum = null;
        }
        if (this.cloudNoise3D != null) {
            this.cloudNoise3D.free();
            this.cloudNoise3D = null;
            this.cloudNoiseReady = false;
        }
    }

    public VulkanImage getHdrColor() {
        return this.hdrColor;
    }

    public VulkanImage getCloudHalf() {
        return this.cloudHistory[this.lastCurrPing];
    }

    public VulkanImage getFroxelAccum() {
        return this.froxelAccum;
    }
}
