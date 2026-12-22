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
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageSubresourceRange;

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
    private final int[] sortedSlotOffsets = new int[TOTAL_SLOTS];
    private final int[] sortedSlotDistSq = new int[TOTAL_SLOTS];

    private final VulkanImage[] uploadWriteBatch = new VulkanImage[2];
    private final VulkanImage[] supermaskReadBatch = new VulkanImage[1];
    private final VulkanImage[] supermaskWriteBatch = new VulkanImage[1];
    private final VulkanImage[] postSupermaskReadBatch = new VulkanImage[2];

    private int originSecX;
    private int originSecY;
    private int originSecZ;
    private int prevOriginSecX;
    private int prevOriginSecY;
    private int prevOriginSecZ;
    private boolean hasPrevOrigin = false;
    private boolean initializedLayouts = false;
    private boolean pendingVolumeClear = true;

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

        int initIdx = 0;
        for (int dy = 0; dy < WINDOW_SECTIONS; dy++) {
            for (int dz = 0; dz < WINDOW_SECTIONS; dz++) {
                for (int dx = 0; dx < WINDOW_SECTIONS; dx++) {
                    this.sortedSlotOffsets[initIdx++] = dx | (dy << 4) | (dz << 8);
                }
            }
        }

        allocateStagingBuffers(framesNum);
        this.pendingVolumeClear = true;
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
        freeStagingBuffers();
        allocateStagingBuffers(newFramesNum);
    }

    public void resetTracking() {
        Arrays.fill(this.slotRevision, Long.MIN_VALUE);
        Arrays.fill(this.slotWorldSecX, Integer.MIN_VALUE);
        Arrays.fill(this.slotWorldSecY, Integer.MIN_VALUE);
        Arrays.fill(this.slotWorldSecZ, Integer.MIN_VALUE);
        this.hasPrevOrigin = false;
        this.pendingVolumeClear = true;
    }

    public void update(VkCommandBuffer cmd, int frameIndex, ClientLevel level, double camX, double camY, double camZ) {
        if (this.voxelOccupancy == null || level == null) {
            return;
        }

        if (!this.initializedLayouts || this.pendingVolumeClear) {
            clearInitialVolumes(cmd);
        }

        SectionGrid sectionGrid = WorldRenderer.getInstance().getSectionGrid();
        if (sectionGrid == null) {
            return;
        }

        int camBlockX = Mth.floor(camX);
        int camBlockY = Mth.floor(camY);
        int camBlockZ = Mth.floor(camZ);

        // Snap 128^3 window origin to 16-block section boundaries ensuring >=56 blocks margin in all directions.
        this.originSecX = Math.floorDiv(camBlockX - 56, 16);
        this.originSecY = Math.floorDiv(camBlockY - 56, 16);
        this.originSecZ = Math.floorDiv(camBlockZ - 56, 16);

        if (this.hasPrevOrigin
                && (Math.abs(this.originSecX - this.prevOriginSecX) >= 4
                || Math.abs(this.originSecY - this.prevOriginSecY) >= 4
                || Math.abs(this.originSecZ - this.prevOriginSecZ) >= 4)) {
            resetTracking();
            clearInitialVolumes(cmd);
        }
        this.prevOriginSecX = this.originSecX;
        this.prevOriginSecY = this.originSecY;
        this.prevOriginSecZ = this.originSecZ;
        this.hasPrevOrigin = true;

        int camSecX = camBlockX >> 4;
        int camSecY = camBlockY >> 4;
        int camSecZ = camBlockZ >> 4;
        int minSecY = level.getMinSectionY();
        int gridHalfWidth = (sectionGrid.getGridWidth() - 1) >> 1;

        for (int i = 0; i < TOTAL_SLOTS; i++) {
            int off = this.sortedSlotOffsets[i];
            int dx = (this.originSecX + (off & 0xF)) - camSecX;
            int dy = (this.originSecY + ((off >> 4) & 0xF)) - camSecY;
            int dz = (this.originSecZ + ((off >> 8) & 0xF)) - camSecZ;
            this.sortedSlotDistSq[i] = dx * dx + dy * dy + dz * dz;
        }
        for (int i = 1; i < TOTAL_SLOTS; i++) {
            int keyDist = this.sortedSlotDistSq[i];
            int keyOff = this.sortedSlotOffsets[i];
            int j = i - 1;
            while (j >= 0 && this.sortedSlotDistSq[j] > keyDist) {
                this.sortedSlotDistSq[j + 1] = this.sortedSlotDistSq[j];
                this.sortedSlotOffsets[j + 1] = this.sortedSlotOffsets[j];
                j--;
            }
            this.sortedSlotDistSq[j + 1] = keyDist;
            this.sortedSlotOffsets[j + 1] = keyOff;
        }

        StorageBuffer headerBuf = this.uploadHeaderBuffers[frameIndex];
        StorageBuffer payloadBuf = this.uploadPayloadBuffers[frameIndex];
        long headerPtr = headerBuf.getDataPtr();
        long payloadPtr = payloadBuf.getDataPtr();

        int batchCount = 0;
        int dataUploads = 0;
        int payloadIntOffset = 0;

        for (int i = 0; i < TOTAL_SLOTS; i++) {
            if (batchCount >= MAX_BATCH_SECTIONS) {
                break;
            }
            int off = this.sortedSlotOffsets[i];
            int sx = this.originSecX + (off & 0xF);
            int sy = this.originSecY + ((off >> 4) & 0xF);
            int sz = this.originSecZ + ((off >> 8) & 0xF);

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
                if (!sameCoords || this.slotRevision[slot] != REVISION_UNCOMPILED) {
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
                    int[] aabbData = vox.aabbData;
                    long dstAddr = payloadPtr + (long) payloadIntOffset * Integer.BYTES;
                    MemoryUtil.memIntBuffer(dstAddr, VoxelSectionData.VOXELS_PER_SECTION).put(vox.voxelData);
                    int headerOffset;
                    if (aabbData != null) {
                        MemoryUtil.memIntBuffer(dstAddr + (long) VoxelSectionData.VOXELS_PER_SECTION * Integer.BYTES,
                                VoxelSectionData.VOXELS_PER_SECTION).put(aabbData);
                        headerOffset = payloadIntOffset | 0x40000000;
                        payloadIntOffset += VoxelSectionData.VOXELS_PER_SECTION * 2;
                    } else {
                        headerOffset = payloadIntOffset;
                        payloadIntOffset += VoxelSectionData.VOXELS_PER_SECTION;
                    }
                    writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, headerOffset);
                    setSlotState(slot, sx, sy, sz, vox.revision);
                    dataUploads++;
                } else if (!sameCoords && batchCount < MAX_BATCH_SECTIONS) {
                    writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                    setSlotState(slot, sx, sy, sz, REVISION_UNCOMPILED);
                }
            }
        }

        if (batchCount == 0) {
            return;
        }

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.VOXEL_UPLOAD);
        Renderer.pushDebugSection("Hybrid_VoxelUpload");

        try (MemoryStack stack = stackPush()) {
            this.uploadWriteBatch[0] = this.voxelOccupancy;
            this.uploadWriteBatch[1] = this.voxelAlbedoEmit;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.uploadWriteBatch);

            this.uploadHeaderDesc.setBuffer(headerBuf);
            this.uploadPayloadDesc.setBuffer(payloadBuf);
            this.uploadOccDesc.setImage(this.voxelOccupancy);
            this.uploadAlbedoDesc.setImage(this.voxelAlbedoEmit);

            this.uploadPipeline.dispatch(cmd, frameIndex, 2, 2, batchCount * 2);

            // Transition voxelOccupancy GENERAL -> SHADER_READ_ONLY_OPTIMAL (keeping fragment visibility)
            // batched with voxelSupermask -> GENERAL for dirty supermask rebuild.
            this.supermaskReadBatch[0] = this.voxelOccupancy;
            this.supermaskWriteBatch[0] = this.voxelSupermask;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.supermaskReadBatch, this.supermaskWriteBatch, true);

            this.supermaskHeaderDesc.setBuffer(headerBuf);
            this.supermaskOccDesc.setImage(this.voxelOccupancy);
            this.supermaskOutDesc.setImage(this.voxelSupermask);
            this.supermaskPipeline.dispatch(cmd, frameIndex, 1, 1, batchCount);

            this.postSupermaskReadBatch[0] = this.voxelAlbedoEmit;
            this.postSupermaskReadBatch[1] = this.voxelSupermask;
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.postSupermaskReadBatch);
            this.initializedLayouts = true;
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.VOXEL_UPLOAD);
    }

    private void clearInitialVolumes(VkCommandBuffer cmd) {
        try (MemoryStack stack = stackPush()) {
            VkImageMemoryBarrier2.Buffer preBarriers = VkImageMemoryBarrier2.calloc(3, stack);
            fillTransferDstBarrier(preBarriers.get(0), this.voxelOccupancy);
            fillTransferDstBarrier(preBarriers.get(1), this.voxelAlbedoEmit);
            fillTransferDstBarrier(preBarriers.get(2), this.voxelSupermask);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
            depInfo.sType$Default();
            depInfo.pImageMemoryBarriers(preBarriers);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);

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

            VkImageMemoryBarrier2.Buffer postBarriers = VkImageMemoryBarrier2.calloc(3, stack);
            fillTransferDstToShaderReadBarrier(postBarriers.get(0), this.voxelOccupancy);
            fillTransferDstToShaderReadBarrier(postBarriers.get(1), this.voxelAlbedoEmit);
            fillTransferDstToShaderReadBarrier(postBarriers.get(2), this.voxelSupermask);

            depInfo.pImageMemoryBarriers(postBarriers);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);

            this.initializedLayouts = true;
            this.pendingVolumeClear = false;
        }
    }

    private static void fillTransferDstBarrier(VkImageMemoryBarrier2 barrier, VulkanImage image) {
        int oldLayout = image.getCurrentLayout();
        long srcStage = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
        long srcAccess = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR);
        barrier.srcStageMask(srcStage);
        barrier.srcAccessMask(srcAccess);
        barrier.dstStageMask(VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR);
        barrier.dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
        barrier.oldLayout(oldLayout);
        barrier.newLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.image(image.getId());
        barrier.subresourceRange().aspectMask(image.aspect);
        barrier.subresourceRange().baseMipLevel(0);
        barrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
        barrier.subresourceRange().baseArrayLayer(0);
        barrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
        image.setCurrentLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    }

    private static void fillTransferDstToShaderReadBarrier(VkImageMemoryBarrier2 barrier, VulkanImage image) {
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR);
        barrier.srcStageMask(VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR);
        barrier.srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
        barrier.dstStageMask(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
        barrier.dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR);
        barrier.oldLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        barrier.newLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.image(image.getId());
        barrier.subresourceRange().aspectMask(image.aspect);
        barrier.subresourceRange().baseMipLevel(0);
        barrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
        barrier.subresourceRange().baseArrayLayer(0);
        barrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
        image.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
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
        this.hasPrevOrigin = false;
        this.initializedLayouts = false;
        this.pendingVolumeClear = true;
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
