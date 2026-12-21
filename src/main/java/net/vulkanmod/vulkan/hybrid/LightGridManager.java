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
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkMemoryBarrier2;

import java.util.ArrayList;
import java.util.Arrays;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Gathers active {@code EmissiveBlock}s around the camera into {@code EmissiveLights}
 * and builds the toroidal {@code 64x32x64} (2x2x2-block cell) {@code LightGrid} SSBO via
 * {@code light_grid_build.comp}.
 *
 * <p>In parallel it fills a per-frame host-mapped {@code EmissiveFogBuf} holding
 * {@code vec4(strength, radius, 0, 0)} per light index (from each emissive block's fog
 * profile) for {@code block_fog_volume_update.comp}. Surface lighting/GI keep reading the
 * unmodified {@code EmissiveLightsBuf}.</p>
 */
public class LightGridManager {

    private static final int GRID_XZ = HybridConfig.LIGHT_GRID_XZ;
    private static final int GRID_Y = HybridConfig.LIGHT_GRID_Y;
    private static final int CELL_SIZE = HybridConfig.LIGHT_GRID_CELL_SIZE;
    private static final int ORIGIN_SNAP_CELLS = 4; // 8-block snap -> 4x fewer rebuilds while walking
    private static final int ORIGIN_SNAP_BLOCKS = CELL_SIZE * ORIGIN_SNAP_CELLS;
    private static final int CELL_INTS = HybridConfig.LIGHT_GRID_CELL_INTS;
    private static final int MAX_LIGHTS = HybridConfig.MAX_EMISSIVE_LIGHTS;

    private static final float[] SRGB_TO_LINEAR_LUT = new float[256];
    static {
        for (int i = 0; i < 256; i++) {
            SRGB_TO_LINEAR_LUT[i] = (float) Math.pow(i / 255.0, 2.2);
        }
    }

    // 32 bytes per EmissiveLight: vec4 posAndRadius, vec4 colorAndPower
    private static final int LIGHT_STRUCT_BYTES = 8 * Float.BYTES;

    private StorageBuffer lightGridBuffer;
    private StorageBuffer[] paramsBuffers;
    private StorageBuffer[] emissiveLightBuffers;
    private StorageBuffer[] emissiveFogBuffers;

    private ComputePipeline buildPipeline;
    private StorageBufferDescriptor paramsDesc;
    private StorageBufferDescriptor lightsDesc;
    private StorageBufferDescriptor gridDesc;

    private int gridOriginCellX;
    private int gridOriginCellY;
    private int gridOriginCellZ;
    private int activeLightCount = 0;
    private final float[] cachedLightData = new float[MAX_LIGHTS * 8];
    // 16 bytes per light: vec4(fogStrength, fogRadius, 0, 0) parallel to emissiveLightBuffers.
    private final float[] cachedFogData = new float[MAX_LIGHTS * 4];
    private long[] frameLightSig = new long[0];

    private final ArrayList<RenderSection> activeEmissiveSections = new ArrayList<>(128);
    private double[] activeEmissiveDistSq = new double[256];
    private long lastSignature = Long.MIN_VALUE;
    private boolean builtOnce = false;
    private boolean clearedOnce = false;

    public void init(int framesNum) {
        long gridBytes = (long) HybridConfig.LIGHT_GRID_CELL_COUNT * CELL_INTS * Integer.BYTES;
        this.lightGridBuffer = new StorageBuffer("Hybrid LightGrid", gridBytes, MemoryTypes.GPU_MEM);

        this.paramsDesc = new StorageBufferDescriptor(0, "LightGridParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.lightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.buildPipeline = ComputePipeline.builder("light_grid_build")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/light_grid_build.comp")
                .addStorageBuffer(this.paramsDesc)
                .addStorageBuffer(this.lightsDesc)
                .addStorageBuffer(this.gridDesc)
                .build();

        allocatePerFrameBuffers(framesNum);
    }

    private void allocatePerFrameBuffers(int framesNum) {
        this.paramsBuffers = new StorageBuffer[framesNum];
        this.emissiveLightBuffers = new StorageBuffer[framesNum];
        this.emissiveFogBuffers = new StorageBuffer[framesNum];
        this.frameLightSig = new long[framesNum];
        Arrays.fill(this.frameLightSig, Long.MIN_VALUE);
        long lightsBytes = (long) MAX_LIGHTS * LIGHT_STRUCT_BYTES;
        long fogBytes = (long) MAX_LIGHTS * 4L * Float.BYTES;
        for (int i = 0; i < framesNum; i++) {
            this.paramsBuffers[i] = new StorageBuffer("Hybrid LightGridParams_" + i, 4L * Integer.BYTES, MemoryTypes.HOST_MEM);
            this.emissiveLightBuffers[i] = new StorageBuffer("Hybrid EmissiveLights_" + i, lightsBytes, MemoryTypes.HOST_MEM);
            this.emissiveFogBuffers[i] = new StorageBuffer("Hybrid EmissiveFog_" + i, fogBytes, MemoryTypes.HOST_MEM);
        }
    }

    public void recreateForFrames(int newFramesNum) {
        freePerFrameBuffers();
        allocatePerFrameBuffers(newFramesNum);
        this.builtOnce = false;
    }

    public void resetTracking() {
        this.builtOnce = false;
        this.clearedOnce = false;
        this.lastSignature = Long.MIN_VALUE;
        this.activeLightCount = 0;
        Arrays.fill(this.frameLightSig, Long.MIN_VALUE);
        this.activeEmissiveSections.clear();
    }

    public void update(VkCommandBuffer cmd, int frameIndex, ClientLevel level, double camX, double camY, double camZ) {
        if (this.lightGridBuffer == null || level == null) {
            return;
        }

        if (!this.clearedOnce) {
            vkCmdFillBuffer(cmd, this.lightGridBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
            try (MemoryStack stack = stackPush()) {
                VkMemoryBarrier2.Buffer barrier = VkMemoryBarrier2.calloc(1, stack);
                barrier.sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR);
                barrier.srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
                barrier.srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
                barrier.dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR);
                barrier.dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);

                VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
                depInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
                depInfo.pMemoryBarriers(barrier);
                vkCmdPipelineBarrier2KHR(cmd, depInfo);
            }
            this.clearedOnce = true;
        }

        SectionGrid sectionGrid = WorldRenderer.getInstance().getSectionGrid();
        if (sectionGrid == null) {
            return;
        }

        int camBlockX = Mth.floor(camX);
        int camBlockY = Mth.floor(camY);
        int camBlockZ = Mth.floor(camZ);

        int originCellX = Math.floorDiv(camBlockX - 64, ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
        int originCellY = Math.floorDiv(camBlockY - 32, ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
        int originCellZ = Math.floorDiv(camBlockZ - 64, ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;

        int originBlockX = originCellX * CELL_SIZE;
        int originBlockY = originCellY * CELL_SIZE;
        int originBlockZ = originCellZ * CELL_SIZE;

        // Include +/-48 block border around the 128x64x128 LightGrid so distant bright emitters (radius up to 48m) reach edge cells.
        int minSecX = Math.floorDiv(originBlockX - 48, 16);
        int maxSecX = Math.floorDiv(originBlockX + 128 + 47, 16);
        int minSecY = Math.floorDiv(originBlockY - 48, 16);
        int maxSecY = Math.floorDiv(originBlockY + 64 + 47, 16);
        int minSecZ = Math.floorDiv(originBlockZ - 48, 16);
        int maxSecZ = Math.floorDiv(originBlockZ + 128 + 47, 16);

        int camSecX = camBlockX >> 4;
        int camSecZ = camBlockZ >> 4;
        int levelMinSecY = level.getMinSectionY();
        int gridHalfWidth = (sectionGrid.getGridWidth() - 1) >> 1;

        long sig = 1469598103934665603L;
        sig = (sig ^ originCellX) * 1099511628211L;
        sig = (sig ^ originCellY) * 1099511628211L;
        sig = (sig ^ originCellZ) * 1099511628211L;

        this.activeEmissiveSections.clear();
        for (int sy = minSecY; sy <= maxSecY; sy++) {
            for (int sz = minSecZ; sz <= maxSecZ; sz++) {
                for (int sx = minSecX; sx <= maxSecX; sx++) {
                    if (Math.abs(sx - camSecX) > gridHalfWidth || Math.abs(sz - camSecZ) > gridHalfWidth) {
                        continue;
                    }
                    RenderSection section = sectionGrid.getSectionAtSectionPos(sx, sy - levelMinSecY, sz);
                    if (section == null || section.xOffset != (sx << 4) || section.yOffset != (sy << 4) || section.zOffset != (sz << 4)) {
                        continue;
                    }
                    VoxelSectionData vox = section.getVoxelSectionData();
                    if (vox != null && vox.emissiveCount() > 0) {
                        this.activeEmissiveSections.add(section);
                        long packedCoord = ((long) (sx & 0xFFFFF) << 40) | ((long) (sy & 0xFFFFF) << 20) | (sz & 0xFFFFF);
                        sig = (sig ^ packedCoord) * 1099511628211L;
                        sig = (sig ^ vox.revision) * 1099511628211L;
                    }
                }
            }
        }

        if (this.builtOnce && sig == this.lastSignature) {
            this.activeEmissiveSections.clear();
            syncPerFrameLightsBuffer(frameIndex);
            return;
        }

        this.gridOriginCellX = originCellX;
        this.gridOriginCellY = originCellY;
        this.gridOriginCellZ = originCellZ;
        this.lastSignature = sig;
        this.builtOnce = true;

        // Sort emissive sections nearest-first so nearby torches/glowstone/fire/portals always win over distant lava oceans.
        sortActiveEmissiveSections(camX, camY, camZ);

        // Two-pass gather: inner sections within 40 blocks first so nearby lights are never starved by distant lava.
        int count = 0;
        count = gatherPass(originBlockX, originBlockY, originBlockZ, camX, camY, camZ, true, count);
        if (count < MAX_LIGHTS) {
            count = gatherPass(originBlockX, originBlockY, originBlockZ, camX, camY, camZ, false, count);
        }
        this.activeEmissiveSections.clear();
        this.activeLightCount = count;
        syncPerFrameLightsBuffer(frameIndex);
        StorageBuffer lightsBuf = this.emissiveLightBuffers[frameIndex];

        StorageBuffer paramsBuf = this.paramsBuffers[frameIndex];
        long paramsPtr = paramsBuf.getDataPtr();
        MemoryUtil.memPutInt(paramsPtr, originCellX);
        MemoryUtil.memPutInt(paramsPtr + 4L, originCellY);
        MemoryUtil.memPutInt(paramsPtr + 8L, originCellZ);
        MemoryUtil.memPutInt(paramsPtr + 12L, count);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.LIGHT_GRID);
        Renderer.pushDebugSection("Hybrid_LightGrid");

        this.paramsDesc.setBuffer(paramsBuf);
        this.lightsDesc.setBuffer(lightsBuf);
        this.gridDesc.setBuffer(this.lightGridBuffer);

        try (MemoryStack stack = stackPush()) {
            VkMemoryBarrier2.Buffer barrier = VkMemoryBarrier2.calloc(1, stack);
            barrier.sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR);
            barrier.srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR);
            barrier.srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR);
            barrier.dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
            barrier.dstAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
            depInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            depInfo.pMemoryBarriers(barrier);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }

        this.buildPipeline.dispatch(cmd, frameIndex, GRID_XZ / 4, GRID_Y / 4, GRID_XZ / 4);

        try (MemoryStack stack = stackPush()) {
            VkMemoryBarrier2.Buffer barrier = VkMemoryBarrier2.calloc(1, stack);
            barrier.sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR);
            barrier.srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
            barrier.srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
            barrier.dstStageMask(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR);
            barrier.dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
            depInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            depInfo.pMemoryBarriers(barrier);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.LIGHT_GRID);
    }

    private void syncPerFrameLightsBuffer(int frameIndex) {
        if (this.emissiveLightBuffers == null || this.emissiveFogBuffers == null
                || frameIndex < 0
                || frameIndex >= this.emissiveLightBuffers.length
                || frameIndex >= this.emissiveFogBuffers.length) {
            return;
        }
        if (this.frameLightSig[frameIndex] == this.lastSignature) {
            return;
        }
        if (this.activeLightCount > 0) {
            StorageBuffer lightsBuf = this.emissiveLightBuffers[frameIndex];
            int floatCount = this.activeLightCount * 8;
            MemoryUtil.memFloatBuffer(lightsBuf.getDataPtr(), floatCount)
                    .put(this.cachedLightData, 0, floatCount);
            StorageBuffer fogBuf = this.emissiveFogBuffers[frameIndex];
            int fogFloatCount = this.activeLightCount * 4;
            MemoryUtil.memFloatBuffer(fogBuf.getDataPtr(), fogFloatCount)
                    .put(this.cachedFogData, 0, fogFloatCount);
        }
        this.frameLightSig[frameIndex] = this.lastSignature;
    }

    private void sortActiveEmissiveSections(double camX, double camY, double camZ) {
        int n = this.activeEmissiveSections.size();
        if (n <= 1) {
            return;
        }
        if (this.activeEmissiveDistSq.length < n) {
            this.activeEmissiveDistSq = new double[Math.max(n, this.activeEmissiveDistSq.length * 2)];
        }
        double[] dists = this.activeEmissiveDistSq;
        for (int i = 0; i < n; i++) {
            RenderSection section = this.activeEmissiveSections.get(i);
            double dx = (section.xOffset + 8.0) - camX;
            double dy = (section.yOffset + 8.0) - camY;
            double dz = (section.zOffset + 8.0) - camZ;
            dists[i] = dx * dx + dy * dy + dz * dz;
        }
        for (int i = 1; i < n; i++) {
            double keyDist = dists[i];
            RenderSection keySec = this.activeEmissiveSections.get(i);
            int j = i - 1;
            while (j >= 0 && dists[j] > keyDist) {
                dists[j + 1] = dists[j];
                this.activeEmissiveSections.set(j + 1, this.activeEmissiveSections.get(j));
                j--;
            }
            dists[j + 1] = keyDist;
            this.activeEmissiveSections.set(j + 1, keySec);
        }
    }

    private int gatherPass(
            int originBlockX, int originBlockY, int originBlockZ,
            double camX, double camY, double camZ,
            boolean nearRing, int count
    ) {
        final double nearThresholdSq = 40.0 * 40.0;

        for (int s = 0, n = this.activeEmissiveSections.size(); s < n && count < MAX_LIGHTS; s++) {
            RenderSection section = this.activeEmissiveSections.get(s);
            VoxelSectionData vox = section.getVoxelSectionData();
            if (vox == null || vox.emissiveCount() == 0) {
                continue;
            }

            double cx = (section.xOffset + 8.0) - camX;
            double cy = (section.yOffset + 8.0) - camY;
            double cz = (section.zOffset + 8.0) - camZ;
            boolean isNear = (cx * cx + cy * cy + cz * cz) <= nearThresholdSq;
            if (isNear != nearRing) {
                continue;
            }

            int[] packed = vox.packedEmissives;
            int emissiveCount = vox.emissiveCount();
            for (int i = 0; i < emissiveCount && count < MAX_LIGHTS; i++) {
                int packedBase = i * 3;
                int meta = packed[packedBase];
                int rgb24 = packed[packedBase + 1];
                int fogParams = packed[packedBase + 2];

                int lx = meta & 0xF;
                int ly = (meta >> 4) & 0xF;
                int lz = (meta >> 8) & 0xF;
                int emission = (meta >> 12) & 0xF;
                if (emission <= 0) {
                    continue;
                }

                boolean hasSubOffset = (meta & (1 << 28)) != 0;
                float offX = hasSubOffset ? (((meta >> 16) & 0xF) + 0.5f) / 16.0f : 0.5f;
                float offY = hasSubOffset ? (((meta >> 20) & 0xF) + 0.5f) / 16.0f : 0.5f;
                float offZ = hasSubOffset ? (((meta >> 24) & 0xF) + 0.5f) / 16.0f : 0.5f;

                float relX = (section.xOffset + lx - originBlockX) + offX;
                float relY = (section.yOffset + ly - originBlockY) + offY;
                float relZ = (section.zOffset + lz - originBlockZ) + offZ;
                float radius = Math.min(48.0f, 10.0f + emission * 2.5f);

                float r = SRGB_TO_LINEAR_LUT[(rgb24 >> 16) & 0xFF];
                float g = SRGB_TO_LINEAR_LUT[(rgb24 >> 8) & 0xFF];
                float b = SRGB_TO_LINEAR_LUT[rgb24 & 0xFF];

                int baseIdx = count * 8;
                this.cachedLightData[baseIdx] = relX;
                this.cachedLightData[baseIdx + 1] = relY;
                this.cachedLightData[baseIdx + 2] = relZ;
                this.cachedLightData[baseIdx + 3] = radius;
                this.cachedLightData[baseIdx + 4] = r;
                this.cachedLightData[baseIdx + 5] = g;
                this.cachedLightData[baseIdx + 6] = b;
                this.cachedLightData[baseIdx + 7] = (float) emission;

                int fogBaseIdx = count * 4;
                this.cachedFogData[fogBaseIdx] = VoxelSectionData.unpackFogStrength(fogParams);
                this.cachedFogData[fogBaseIdx + 1] = VoxelSectionData.unpackFogRadius(fogParams);
                this.cachedFogData[fogBaseIdx + 2] = 0.0f;
                this.cachedFogData[fogBaseIdx + 3] = 0.0f;
                count++;
            }
        }
        return count;
    }

    private void freePerFrameBuffers() {
        if (this.paramsBuffers != null) {
            for (StorageBuffer buf : this.paramsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.paramsBuffers = null;
        }
        if (this.emissiveLightBuffers != null) {
            for (StorageBuffer buf : this.emissiveLightBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveLightBuffers = null;
        }
        if (this.emissiveFogBuffers != null) {
            for (StorageBuffer buf : this.emissiveFogBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveFogBuffers = null;
        }
    }

    public void cleanUp() {
        if (this.buildPipeline != null) {
            this.buildPipeline.cleanUp();
            this.buildPipeline = null;
        }
        freePerFrameBuffers();
        if (this.lightGridBuffer != null) {
            this.lightGridBuffer.scheduleFree();
            this.lightGridBuffer = null;
        }
        this.clearedOnce = false;
        this.activeEmissiveSections.clear();
    }

    public StorageBuffer getLightGridBuffer() {
        return this.lightGridBuffer;
    }

    public StorageBuffer getActiveEmissiveLightsBuffer(int frameIndex) {
        return this.emissiveLightBuffers != null ? this.emissiveLightBuffers[frameIndex] : null;
    }

    public StorageBuffer getActiveEmissiveFogBuffer(int frameIndex) {
        return this.emissiveFogBuffers != null ? this.emissiveFogBuffers[frameIndex] : null;
    }

    public int getActiveLightCount() {
        return this.activeLightCount;
    }

    public int getGridOriginCellX() {
        return this.gridOriginCellX;
    }

    public int getGridOriginCellY() {
        return this.gridOriginCellY;
    }

    public int getGridOriginCellZ() {
        return this.gridOriginCellZ;
    }

    public int getGridOriginBlockX() {
        return this.gridOriginCellX * CELL_SIZE;
    }

    public int getGridOriginBlockY() {
        return this.gridOriginCellY * CELL_SIZE;
    }

    public int getGridOriginBlockZ() {
        return this.gridOriginCellZ * CELL_SIZE;
    }
}
