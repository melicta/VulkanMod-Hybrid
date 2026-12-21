package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageSubresourceRange;
import org.lwjgl.vulkan.VkMemoryBarrier2;

import java.util.Arrays;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Manages the GPU 128x128x128 toroidal 3D voxel volumes ({@code voxel_occupancy},
 * {@code voxel_albedo_emit}) and 32x32x32 4x4x4-brick {@code voxel_supermask} via incremental
 * section uploads and {@code voxel_supermask.comp} rebuilds.
 */
public class VoxelWorldManager {

    private static final int VOLUME_DIM = HybridConfig.VOXEL_VOLUME_DIM;
    private static final int SUPERMASK_DIM = HybridConfig.VOXEL_SUPERMASK_DIM;
    private static final int WINDOW_SECTIONS = HybridConfig.VOXEL_WINDOW_SECTIONS;
    private static final int TOTAL_SLOTS = WINDOW_SECTIONS * WINDOW_SECTIONS * WINDOW_SECTIONS;

    private static final int MAX_BATCH_SECTIONS = 128;
    private static final int MAX_DATA_UPLOADS_PER_FRAME = 32;

    private static final long REVISION_UNCOMPILED = -1L;
    private static final long REVISION_OUT_OF_WORLD = 0L;

    private VulkanImage voxelOccupancy;
    private VulkanImage voxelAlbedoEmit;
    private VulkanImage voxelSupermask;

    private ComputePipeline uploadPipeline;
    private ComputePipeline supermaskPipeline;

    private StorageBufferDescriptor uploadHeaderDesc;
    private StorageBufferDescriptor uploadPayloadDesc;
    private ImageDescriptor uploadOccDesc;
    private ImageDescriptor uploadAlbedoDesc;
    private StorageBufferDescriptor supermaskHeaderDesc;
    private ImageDescriptor supermaskOccDesc;
    private ImageDescriptor supermaskOutDesc;

    private StorageBuffer[] uploadHeaderBuffers;
    private StorageBuffer[] uploadPayloadBuffers;

    private final int[] slotWorldSecX = new int[TOTAL_SLOTS];
    private final int[] slotWorldSecY = new int[TOTAL_SLOTS];
    private final int[] slotWorldSecZ = new int[TOTAL_SLOTS];
    private final long[] slotRevision = new long[TOTAL_SLOTS];

    private int originSecX;
    private int originSecY;
    private int originSecZ;
    private boolean initializedLayouts = false;

    public void init(int framesNum) {
        this.voxelOccupancy = VulkanImage.builder(VOLUME_DIM, VOLUME_DIM, VOLUME_DIM)
                .setName("Hybrid VoxelOccupancy")
                .setFormat(VK_FORMAT_R32_UINT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(false)
                .createVulkanImage();

        this.voxelAlbedoEmit = VulkanImage.builder(VOLUME_DIM, VOLUME_DIM, VOLUME_DIM)
                .setName("Hybrid VoxelAlbedoEmit")
                .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(false)
                .createVulkanImage();

        this.voxelSupermask = VulkanImage.builder(SUPERMASK_DIM, SUPERMASK_DIM, SUPERMASK_DIM)
                .setName("Hybrid VoxelSupermask")
                .setFormat(VK_FORMAT_R32_UINT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(false)
                .createVulkanImage();

        this.uploadHeaderDesc = new StorageBufferDescriptor(0, "UploadBatchBuffer", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uploadPayloadDesc = new StorageBufferDescriptor(1, "UploadPayloadBuffer", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uploadOccDesc = new ImageDescriptor(2, "uimage3D", "uVoxelOccupancy", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.uploadAlbedoDesc = new ImageDescriptor(3, "image3D", "uVoxelAlbedoEmit", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.uploadPipeline = ComputePipeline.builder("voxel_upload_section")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/voxel_upload_section.comp")
                .addStorageBuffer(this.uploadHeaderDesc)
                .addStorageBuffer(this.uploadPayloadDesc)
                .addImageDescriptor(this.uploadOccDesc)
                .addImageDescriptor(this.uploadAlbedoDesc)
                .build();

        this.supermaskHeaderDesc = new StorageBufferDescriptor(0, "UploadBatchBuffer", VK_SHADER_STAGE_COMPUTE_BIT);
        this.supermaskOccDesc = new ImageDescriptor(1, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.supermaskOutDesc = new ImageDescriptor(2, "uimage3D", "uVoxelSupermask", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.supermaskPipeline = ComputePipeline.builder("voxel_supermask")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/voxel_supermask.comp")
                .addStorageBuffer(this.supermaskHeaderDesc)
                .addImageDescriptor(this.supermaskOccDesc)
                .addImageDescriptor(this.supermaskOutDesc)
                .build();

        allocateStagingBuffers(framesNum);
        resetTracking();
    }

    private void allocateStagingBuffers(int framesNum) {
        long headerBytes = (long) MAX_BATCH_SECTIONS * 4L * Integer.BYTES;
        long payloadBytes = (long) MAX_DATA_UPLOADS_PER_FRAME * VoxelSectionData.VOXELS_PER_SECTION * 2L * Integer.BYTES;
        this.uploadHeaderBuffers = new StorageBuffer[framesNum];
        this.uploadPayloadBuffers = new StorageBuffer[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.uploadHeaderBuffers[i] = new StorageBuffer("Hybrid VoxelHeader_" + i, headerBytes, MemoryTypes.HOST_MEM);
            this.uploadPayloadBuffers[i] = new StorageBuffer("Hybrid VoxelPayload_" + i, payloadBytes, MemoryTypes.HOST_MEM);
        }
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.uploadPipeline != null) {
            this.uploadPipeline.recreateDescriptorSets(newFramesNum);
        }
        if (this.supermaskPipeline != null) {
            this.supermaskPipeline.recreateDescriptorSets(newFramesNum);
        }
        freeStagingBuffers();
        allocateStagingBuffers(newFramesNum);
    }

    public void resetTracking() {
        Arrays.fill(this.slotRevision, Long.MIN_VALUE);
        Arrays.fill(this.slotWorldSecX, Integer.MIN_VALUE);
        Arrays.fill(this.slotWorldSecY, Integer.MIN_VALUE);
        Arrays.fill(this.slotWorldSecZ, Integer.MIN_VALUE);
    }

    public void update(VkCommandBuffer cmd, int frameIndex, ClientLevel level, double camX, double camY, double camZ) {
        if (this.voxelOccupancy == null || level == null) {
            return;
        }

        if (!this.initializedLayouts) {
            clearInitialVolumes(cmd);
        }

        SectionGrid sectionGrid = WorldRenderer.getInstance().getSectionGrid();
        if (sectionGrid == null) {
            ensureShaderReadLayouts(cmd);
            return;
        }

        int camBlockX = Mth.floor(camX);
        int camBlockY = Mth.floor(camY);
        int camBlockZ = Mth.floor(camZ);

        // Snap 128^3 window origin to 16-block section boundaries ensuring >=56 blocks margin in all directions.
        this.originSecX = Math.floorDiv(camBlockX - 56, 16);
        this.originSecY = Math.floorDiv(camBlockY - 56, 16);
        this.originSecZ = Math.floorDiv(camBlockZ - 56, 16);

        int camSecX = camBlockX >> 4;
        int camSecZ = camBlockZ >> 4;
        int minSecY = level.getMinSectionY();
        int gridHalfWidth = (sectionGrid.getGridWidth() - 1) >> 1;

        StorageBuffer headerBuf = this.uploadHeaderBuffers[frameIndex];
        StorageBuffer payloadBuf = this.uploadPayloadBuffers[frameIndex];
        long headerPtr = headerBuf.getDataPtr();
        long payloadPtr = payloadBuf.getDataPtr();

        int batchCount = 0;
        int dataUploads = 0;

        for (int sy = this.originSecY; sy < this.originSecY + WINDOW_SECTIONS; sy++) {
            for (int sz = this.originSecZ; sz < this.originSecZ + WINDOW_SECTIONS; sz++) {
                for (int sx = this.originSecX; sx < this.originSecX + WINDOW_SECTIONS; sx++) {
                    if (batchCount >= MAX_BATCH_SECTIONS) {
                        break;
                    }

                    int slot = slotIndex(sx, sy, sz);
                    boolean sameCoords = (this.slotWorldSecX[slot] == sx
                            && this.slotWorldSecY[slot] == sy
                            && this.slotWorldSecZ[slot] == sz);

                    RenderSection section = null;
                    if (Math.abs(sx - camSecX) <= gridHalfWidth && Math.abs(sz - camSecZ) <= gridHalfWidth) {
                        RenderSection candidate = sectionGrid.getSectionAtSectionPos(sx, sy - minSecY, sz);
                        if (candidate != null
                                && candidate.xOffset == (sx << 4)
                                && candidate.yOffset == (sy << 4)
                                && candidate.zOffset == (sz << 4)) {
                            section = candidate;
                        }
                    }

                    if (section == null) {
                        if (!sameCoords || this.slotRevision[slot] != REVISION_OUT_OF_WORLD) {
                            writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                            setSlotState(slot, sx, sy, sz, REVISION_OUT_OF_WORLD);
                        }
                        continue;
                    }

                    VoxelSectionData vox = section.getVoxelSectionData();
                    if (vox == null) {
                        if (!sameCoords || this.slotRevision[slot] == Long.MIN_VALUE) {
                            writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                            setSlotState(slot, sx, sy, sz, REVISION_UNCOMPILED);
                        }
                        continue;
                    }

                    if (!sameCoords || this.slotRevision[slot] != vox.revision) {
                        if (!vox.nonEmpty) {
                            writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                            setSlotState(slot, sx, sy, sz, vox.revision);
                        } else if (dataUploads < MAX_DATA_UPLOADS_PER_FRAME) {
                            int payloadIntOffset = dataUploads * VoxelSectionData.VOXELS_PER_SECTION * 2;
                            long dstAddr = payloadPtr + (long) payloadIntOffset * Integer.BYTES;
                            int[] aabbData = vox.aabbData;
                            for (int i = 0; i < VoxelSectionData.VOXELS_PER_SECTION; i++) {
                                long pairAddr = dstAddr + (long) i * 2L * Integer.BYTES;
                                MemoryUtil.memPutInt(pairAddr, vox.voxelData[i]);
                                MemoryUtil.memPutInt(pairAddr + Integer.BYTES,
                                        aabbData != null ? aabbData[i] : VoxelSectionData.FULL_AABB);
                            }
                            writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, payloadIntOffset);
                            setSlotState(slot, sx, sy, sz, vox.revision);
                            dataUploads++;
                        }
                    }
                }
            }
        }

        if (batchCount == 0) {
            ensureShaderReadLayouts(cmd);
            return;
        }

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.VOXEL_UPLOAD);
        Renderer.pushDebugSection("Hybrid_VoxelUpload");

        try (MemoryStack stack = stackPush()) {
            transitionForComputeWrite(cmd, stack, this.voxelOccupancy);
            transitionForComputeWrite(cmd, stack, this.voxelAlbedoEmit);

            this.uploadHeaderDesc.setBuffer(headerBuf);
            this.uploadPayloadDesc.setBuffer(payloadBuf);
            this.uploadOccDesc.setImage(this.voxelOccupancy);
            this.uploadAlbedoDesc.setImage(this.voxelAlbedoEmit);

            this.uploadPipeline.dispatch(cmd, frameIndex, 2, 2, batchCount * 2);

            // Transition voxelOccupancy GENERAL -> SHADER_READ_ONLY_OPTIMAL: acts as both the
            // compute-write -> compute-read barrier for dirty supermask rebuild and leaves it ready
            // for downstream GI/DirectLight/Froxel sampling.
            transitionFromComputeToShaderRead(cmd, stack, this.voxelOccupancy);
            transitionForComputeWrite(cmd, stack, this.voxelSupermask);

            this.supermaskHeaderDesc.setBuffer(headerBuf);
            this.supermaskOccDesc.setImage(this.voxelOccupancy);
            this.supermaskOutDesc.setImage(this.voxelSupermask);
            this.supermaskPipeline.dispatch(cmd, frameIndex, 1, 1, batchCount);

            transitionFromComputeToShaderRead(cmd, stack, this.voxelAlbedoEmit);
            transitionFromComputeToShaderRead(cmd, stack, this.voxelSupermask);
            this.initializedLayouts = true;
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.VOXEL_UPLOAD);
    }

    private void clearInitialVolumes(VkCommandBuffer cmd) {
        try (MemoryStack stack = stackPush()) {
            transitionForTransferDst(cmd, stack, this.voxelOccupancy);
            transitionForTransferDst(cmd, stack, this.voxelAlbedoEmit);
            transitionForTransferDst(cmd, stack, this.voxelSupermask);

            VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
            range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
            range.baseMipLevel(0);
            range.levelCount(1);
            range.baseArrayLayer(0);
            range.layerCount(1);

            VkClearColorValue clearUint = VkClearColorValue.calloc(stack);
            clearUint.uint32().put(0, 0).put(1, 0).put(2, 0).put(3, 0);
            vkCmdClearColorImage(cmd, this.voxelOccupancy.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearUint, range);
            vkCmdClearColorImage(cmd, this.voxelSupermask.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearUint, range);

            VkClearColorValue clearFloat = VkClearColorValue.calloc(stack);
            clearFloat.float32().put(0, 0.0f).put(1, 0.0f).put(2, 0.0f).put(3, 0.0f);
            vkCmdClearColorImage(cmd, this.voxelAlbedoEmit.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearFloat, range);

            transitionTransferDstToShaderRead(cmd, stack, this.voxelOccupancy);
            transitionTransferDstToShaderRead(cmd, stack, this.voxelAlbedoEmit);
            transitionTransferDstToShaderRead(cmd, stack, this.voxelSupermask);
            this.initializedLayouts = true;
        }
    }

    private static void transitionForTransferDst(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image) {
        int oldLayout = image.getCurrentLayout();
        long srcStage = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
        long srcAccess = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;
        image.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                oldLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
    }

    private static void transitionTransferDstToShaderRead(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image) {
        image.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private void ensureShaderReadLayouts(VkCommandBuffer cmd) {
        if (this.initializedLayouts) {
            return;
        }
        try (MemoryStack stack = stackPush()) {
            transitionUndefinedToShaderRead(cmd, stack, this.voxelOccupancy);
            transitionUndefinedToShaderRead(cmd, stack, this.voxelAlbedoEmit);
            transitionUndefinedToShaderRead(cmd, stack, this.voxelSupermask);
            this.initializedLayouts = true;
        }
    }

    private static void writeBatchHeader(long headerPtr, int index, int sx, int sy, int sz, int payloadOffset) {
        long base = headerPtr + (long) index * 4L * Integer.BYTES;
        MemoryUtil.memPutInt(base, (sx & 7) * 16);
        MemoryUtil.memPutInt(base + 4L, (sy & 7) * 16);
        MemoryUtil.memPutInt(base + 8L, (sz & 7) * 16);
        MemoryUtil.memPutInt(base + 12L, payloadOffset);
    }

    private void setSlotState(int slot, int sx, int sy, int sz, long revision) {
        this.slotWorldSecX[slot] = sx;
        this.slotWorldSecY[slot] = sy;
        this.slotWorldSecZ[slot] = sz;
        this.slotRevision[slot] = revision;
    }

    private static int slotIndex(int sx, int sy, int sz) {
        return (sx & 7) | ((sy & 7) << 3) | ((sz & 7) << 6);
    }

    private static void transitionForComputeWrite(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image) {
        int oldLayout = image.getCurrentLayout();
        if (oldLayout == VK_IMAGE_LAYOUT_GENERAL) {
            return;
        }
        long srcStage = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
        long srcAccess = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;
        image.transitionLayout2(
                stack, cmd,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                oldLayout, VK_IMAGE_LAYOUT_GENERAL
        );
    }

    private static void transitionFromComputeToShaderRead(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image) {
        image.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private static void transitionUndefinedToShaderRead(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image) {
        int oldLayout = image.getCurrentLayout();
        if (oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }
        image.transitionLayout2(
                stack, cmd,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                oldLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
    }

    private void freeStagingBuffers() {
        if (this.uploadHeaderBuffers != null) {
            for (StorageBuffer buf : this.uploadHeaderBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.uploadHeaderBuffers = null;
        }
        if (this.uploadPayloadBuffers != null) {
            for (StorageBuffer buf : this.uploadPayloadBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.uploadPayloadBuffers = null;
        }
    }

    public void cleanUp() {
        if (this.uploadPipeline != null) {
            this.uploadPipeline.cleanUp();
            this.uploadPipeline = null;
        }
        if (this.supermaskPipeline != null) {
            this.supermaskPipeline.cleanUp();
            this.supermaskPipeline = null;
        }
        freeStagingBuffers();
        if (this.voxelOccupancy != null) {
            this.voxelOccupancy.free();
            this.voxelOccupancy = null;
        }
        if (this.voxelAlbedoEmit != null) {
            this.voxelAlbedoEmit.free();
            this.voxelAlbedoEmit = null;
        }
        if (this.voxelSupermask != null) {
            this.voxelSupermask.free();
            this.voxelSupermask = null;
        }
    }

    public VulkanImage getVoxelOccupancy() {
        return this.voxelOccupancy;
    }

    public VulkanImage getVoxelAlbedoEmit() {
        return this.voxelAlbedoEmit;
    }

    public VulkanImage getVoxelSupermask() {
        return this.voxelSupermask;
    }

    public int getOriginBlockX() {
        return this.originSecX << 4;
    }

    public int getOriginBlockY() {
        return this.originSecY << 4;
    }

    public int getOriginBlockZ() {
        return this.originSecZ << 4;
    }

    public int getOriginSecX() {
        return this.originSecX;
    }

    public int getOriginSecY() {
        return this.originSecY;
    }

    public int getOriginSecZ() {
        return this.originSecZ;
    }
}
