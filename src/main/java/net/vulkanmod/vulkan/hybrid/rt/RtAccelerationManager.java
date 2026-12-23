package net.vulkanmod.vulkan.hybrid.rt;

import net.minecraft.client.multiplayer.ClientLevel;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.ShadowMap;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.util.Arrays;

/**
 * Facade coordinating terrain BLAS management, colored-glass vertex extraction,
 * section vertex metadata, and per-frame TLAS construction.
 */
public final class RtAccelerationManager {

    private final SectionBlasPool blasPool = new SectionBlasPool();
    private final TlasBuilder tlasBuilder = new TlasBuilder();
    private final ColoredGlassBlasBuffer coloredGlassBuffer = new ColoredGlassBlasBuffer();
    private final SectionVertexMetaBuffer sectionVertexMetaBuffer = new SectionVertexMetaBuffer();

    private final int[] freeMetaSlots = new int[SectionVertexMetaBuffer.MAX_SLOTS];
    private int freeMetaSlotTop = SectionVertexMetaBuffer.MAX_SLOTS;
    private final boolean[] slotInUse = new boolean[SectionVertexMetaBuffer.MAX_SLOTS];

    private boolean active = false;
    private boolean sharcRuntimeActive = false;
    private boolean tlasAnchorInitialized = false;
    private double tlasAnchorX = 0.0;
    private double tlasAnchorY = 0.0;
    private double tlasAnchorZ = 0.0;
    private ClientLevel lastLevel = null;

    public void init(int framesNum) {
        cleanUp();
        if (!HybridConfig.isRtActive() || framesNum <= 0 || DeviceManager.vkDevice == null) {
            return;
        }
        resetMetaSlots();
        this.coloredGlassBuffer.init(HybridConfig.useRtAsyncBuild());
        this.sectionVertexMetaBuffer.init(framesNum);
        this.blasPool.init(framesNum);
        this.tlasBuilder.init(framesNum);
        this.active = true;
        Initializer.LOGGER.info(
                "[RtAccelerationManager] Initialized (mode={}, radius={}, posFetch={}, omm={}, async={}, caps={})",
                HybridConfig.RT_MODE.name(),
                HybridConfig.RT_RADIUS_CHUNKS,
                HybridConfig.useRtPositionFetch(),
                HybridConfig.useRtOmm(),
                HybridConfig.useRtAsyncBuild(),
                DeviceManager.rtCapabilities.summary()
        );
    }

    public void recreateForFrames(int framesNum) {
        if (!HybridConfig.isRtActive()) {
            cleanUp();
            return;
        }
        if (!this.active) {
            init(framesNum);
            return;
        }
        this.sectionVertexMetaBuffer.recreateForFrames(framesNum);
        this.blasPool.recreateForFrames(framesNum);
        this.tlasBuilder.recreateForFrames(framesNum);
    }

    public void resetWorldState() {
        this.lastLevel = null;
        if (!this.active) {
            return;
        }
        this.blasPool.resetWorldState();
        this.coloredGlassBuffer.clear();
        this.sectionVertexMetaBuffer.clearAll();
        this.tlasBuilder.resetAnchor();
        this.tlasAnchorInitialized = false;
        this.tlasAnchorX = 0.0;
        this.tlasAnchorY = 0.0;
        this.tlasAnchorZ = 0.0;
        resetMetaSlots();
    }

    public void cleanUp() {
        this.active = false;
        this.sharcRuntimeActive = false;
        this.tlasAnchorInitialized = false;
        this.tlasAnchorX = 0.0;
        this.tlasAnchorY = 0.0;
        this.tlasAnchorZ = 0.0;
        this.lastLevel = null;
        this.tlasBuilder.cleanUp();
        this.blasPool.cleanUp();
        this.coloredGlassBuffer.cleanUp();
        this.sectionVertexMetaBuffer.cleanUp();
        resetMetaSlots();
    }

    public void onSectionUploaded(
            int areaIndex,
            int inAreaIndex,
            int secX,
            int secY,
            int secZ,
            TerrainRenderType renderType,
            long vertBufId,
            long vertDevAddr,
            long vertBufSize,
            int vertexOffset,
            int vertexCount,
            boolean hasColoredGlass,
            UploadBuffer uploadBuffer
    ) {
        if (!this.active || renderType == null || renderType == TerrainRenderType.TRIPWIRE) {
            return;
        }
        if (renderType == TerrainRenderType.TRANSLUCENT) {
            if (hasColoredGlass && uploadBuffer != null) {
                long beforeAddr = this.coloredGlassBuffer.getCurrentDeviceAddress();
                ColoredGlassBlasBuffer.Entry entry = this.coloredGlassBuffer.uploadSection(areaIndex, inAreaIndex, uploadBuffer);
                long afterAddr = this.coloredGlassBuffer.getCurrentDeviceAddress();
                if (afterAddr != 0L && beforeAddr != 0L && afterAddr != beforeAddr) {
                    long afterSize = this.coloredGlassBuffer.getCurrentBufferSize();
                    this.blasPool.updatePendingLayerAddress(SectionBlasPool.LAYER_COLORED_GLASS, afterAddr, afterSize);
                    this.sectionVertexMetaBuffer.updateLayerBufferAddress(SectionBlasPool.LAYER_COLORED_GLASS, afterAddr);
                }
                if (entry != null && entry.vertexCount() >= 4) {
                    int firstVert = entry.byteOffset() / RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                    int slot = acquireOrReuseSlot(areaIndex, inAreaIndex, SectionBlasPool.LAYER_COLORED_GLASS);
                    this.blasPool.enqueueBuild(
                            areaIndex,
                            inAreaIndex,
                            secX,
                            secY,
                            secZ,
                            SectionBlasPool.LAYER_COLORED_GLASS,
                            slot,
                            entry.deviceAddress(),
                            this.coloredGlassBuffer.getCurrentBufferSize(),
                            firstVert,
                            entry.vertexCount()
                    );
                    if (slot >= 0) {
                        this.sectionVertexMetaBuffer.updateSlotWithArea(
                                slot, areaIndex, SectionBlasPool.LAYER_COLORED_GLASS,
                                entry.deviceAddress(), firstVert, 0x4, secX, secY, secZ
                        );
                    }
                    return;
                }
            }
            long key = ColoredGlassBlasBuffer.packSectionKey(areaIndex, inAreaIndex);
            this.coloredGlassBuffer.removeSection(key);
            int freedSlot = this.blasPool.removeEntry(areaIndex, inAreaIndex, SectionBlasPool.LAYER_COLORED_GLASS);
            releaseMetaSlot(freedSlot);
            return;
        }

        int layer = (renderType == TerrainRenderType.CUTOUT)
                ? SectionBlasPool.LAYER_CUTOUT
                : SectionBlasPool.LAYER_SOLID;
        if (vertDevAddr == 0L || vertexCount < 4) {
            int freedSlot = this.blasPool.removeEntry(areaIndex, inAreaIndex, layer);
            releaseMetaSlot(freedSlot);
            return;
        }
        int slot = acquireOrReuseSlot(areaIndex, inAreaIndex, layer);
        this.blasPool.enqueueBuild(
                areaIndex,
                inAreaIndex,
                secX,
                secY,
                secZ,
                layer,
                slot,
                vertDevAddr,
                vertBufSize,
                vertexOffset,
                vertexCount
        );
        if (slot >= 0) {
            int flags = (layer & 0x3) | (hasColoredGlass ? 0x4 : 0);
            this.sectionVertexMetaBuffer.updateSlotWithArea(
                    slot, areaIndex, layer, vertDevAddr, vertexOffset, flags, secX, secY, secZ
            );
        }
    }

    public void onAreaBufferReallocated(int areaIndex, TerrainRenderType renderType, long newVertBufId, long newVertDevAddr, long newVertBufSize) {
        if (!this.active || renderType == null || newVertDevAddr == 0L) {
            return;
        }
        int layer = switch (renderType) {
            case CUTOUT -> SectionBlasPool.LAYER_CUTOUT;
            case SOLID -> SectionBlasPool.LAYER_SOLID;
            default -> -1;
        };
        if (layer < 0) {
            return;
        }
        this.blasPool.updatePendingAreaAddress(areaIndex, layer, newVertDevAddr, newVertBufSize);
        this.sectionVertexMetaBuffer.updateAreaBufferAddress(areaIndex, layer, newVertDevAddr);
    }

    public void onSectionReset(int areaIndex, int inAreaIndex, TerrainRenderType renderType) {
        if (!this.active || renderType == null || renderType == TerrainRenderType.TRIPWIRE) {
            return;
        }
        int layer = switch (renderType) {
            case CUTOUT -> SectionBlasPool.LAYER_CUTOUT;
            case TRANSLUCENT -> {
                this.coloredGlassBuffer.removeSection(ColoredGlassBlasBuffer.packSectionKey(areaIndex, inAreaIndex));
                yield SectionBlasPool.LAYER_COLORED_GLASS;
            }
            default -> SectionBlasPool.LAYER_SOLID;
        };
        int freedSlot = this.blasPool.removeEntry(areaIndex, inAreaIndex, layer);
        releaseMetaSlot(freedSlot);
    }

    public void onChunkAreaReleased(int areaIndex) {
        if (!this.active) {
            return;
        }
        this.coloredGlassBuffer.removeArea(areaIndex);
        this.blasPool.removeAreaEntries(areaIndex, this::releaseMetaSlot);
    }

    public void update(
            VkCommandBuffer cmd,
            int frameIndex,
            ClientLevel level,
            double camX,
            double camY,
            double camZ,
            ShadowMap shadowMap
    ) {
        if (!this.active || cmd == null) {
            return;
        }
        if (level != this.lastLevel) {
            if (this.lastLevel != null) {
                resetWorldState();
            }
            this.lastLevel = level;
        }

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.RT_AS_BUILD);
        try {
            this.blasPool.processQueue(cmd, frameIndex, camX, camY, camZ);
            this.sectionVertexMetaBuffer.syncToFrame(frameIndex);
            int proxyCount = shadowMap != null ? shadowMap.getProxyCount() : 0;
            long proxyPtr = shadowMap != null ? shadowMap.getProxyDataPtr() : 0L;
            this.tlasBuilder.build(cmd, frameIndex, this.blasPool, camX, camY, camZ, proxyCount, proxyPtr);
            this.tlasAnchorX = Math.rint((camX - this.tlasBuilder.getCamOffsetX()) / TlasBuilder.ANCHOR_SNAP_BLOCKS) * TlasBuilder.ANCHOR_SNAP_BLOCKS;
            this.tlasAnchorY = Math.rint((camY - this.tlasBuilder.getCamOffsetY()) / TlasBuilder.ANCHOR_SNAP_BLOCKS) * TlasBuilder.ANCHOR_SNAP_BLOCKS;
            this.tlasAnchorZ = Math.rint((camZ - this.tlasBuilder.getCamOffsetZ()) / TlasBuilder.ANCHOR_SNAP_BLOCKS) * TlasBuilder.ANCHOR_SNAP_BLOCKS;
            this.tlasAnchorInitialized = true;
        } finally {
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.RT_AS_BUILD);
        }
    }

    public boolean isActive() {
        return this.active && HybridConfig.isRtActive();
    }

    public long getCurrentTlasHandle(int frameIndex) {
        return this.active ? this.tlasBuilder.getCurrentTlasHandle(frameIndex) : 0L;
    }

    public long getCurrentTlasGeneration(int frameIndex) {
        return this.active ? this.tlasBuilder.getCurrentTlasGeneration(frameIndex) : 0L;
    }

    public float getTlasCamOffsetX() {
        return this.tlasBuilder.getCamOffsetX();
    }

    public float getTlasCamOffsetY() {
        return this.tlasBuilder.getCamOffsetY();
    }

    public float getTlasCamOffsetZ() {
        return this.tlasBuilder.getCamOffsetZ();
    }

    public double getTlasAnchorX() {
        return this.tlasAnchorX;
    }

    public double getTlasAnchorY() {
        return this.tlasAnchorY;
    }

    public double getTlasAnchorZ() {
        return this.tlasAnchorZ;
    }

    public boolean isTlasAnchorInitialized() {
        return this.tlasAnchorInitialized;
    }

    public void setSharcRuntimeActive(boolean active) {
        this.sharcRuntimeActive = active;
    }

    public int getRtFlags() {
        if (!isActive()) {
            return 0;
        }
        int flags = RtBufferUtil.RT_FLAG_ACTIVE;
        if (HybridConfig.useRtPositionFetch()) {
            flags |= RtBufferUtil.RT_FLAG_POSITION_FETCH;
        }
        if (this.coloredGlassBuffer.hasAnyGlass()) {
            flags |= RtBufferUtil.RT_FLAG_HAS_COLORED_GLASS;
        }
        if (HybridConfig.useRtOmm()) {
            flags |= RtBufferUtil.RT_FLAG_USE_OMM;
        }
        if (HybridConfig.isRtFullSun()) {
            flags |= RtBufferUtil.RT_FLAG_FULL_SUN;
        }
        if (this.active && this.sharcRuntimeActive) {
            flags |= RtBufferUtil.RT_FLAG_SHARC_ACTIVE;
        }
        return flags;
    }

    public StorageBuffer getSectionVertexMetaBuffer(int frameIndex) {
        return this.active ? this.sectionVertexMetaBuffer.getBuffer(frameIndex) : null;
    }

    private int acquireOrReuseSlot(int areaIndex, int inAreaIndex, int layer) {
        int existing = this.blasPool.getSlotForKey(areaIndex, inAreaIndex, layer);
        if (existing >= 0) {
            return existing;
        }
        if (this.freeMetaSlotTop == 0) {
            return -1;
        }
        int slot = this.freeMetaSlots[--this.freeMetaSlotTop];
        this.slotInUse[slot] = true;
        return slot;
    }

    private void releaseMetaSlot(int slot) {
        if (slot < 0 || slot >= SectionVertexMetaBuffer.MAX_SLOTS || !this.slotInUse[slot]) {
            return;
        }
        this.slotInUse[slot] = false;
        this.sectionVertexMetaBuffer.clearSlot(slot);
        this.freeMetaSlots[this.freeMetaSlotTop++] = slot;
    }

    private void resetMetaSlots() {
        Arrays.fill(this.slotInUse, false);
        this.freeMetaSlotTop = SectionVertexMetaBuffer.MAX_SLOTS;
        for (int i = 0; i < SectionVertexMetaBuffer.MAX_SLOTS; i++) {
            this.freeMetaSlots[i] = SectionVertexMetaBuffer.MAX_SLOTS - 1 - i;
        }
    }
}
