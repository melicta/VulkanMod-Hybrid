package net.vulkanmod.vulkan.hybrid.rt;

import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;

import java.nio.IntBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.KHRAccelerationStructure.*;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.VK12.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

/**
 * Per-frame ring-buffered TLAS builder with a 64-block snapped anchor,
 * fixed TLAS handles for zero descriptor churn, and a shared unit-cube BLAS
 * for dynamic entity/block-entity proxy AABBs.
 */
public final class TlasBuilder {

    public static final int INITIAL_INSTANCE_CAPACITY = 4096;
    public static final int MAX_ENTITY_PROXIES = 64;
    public static final float ANCHOR_SNAP_BLOCKS = 64.0f;
    public static final float ANCHOR_RECENTER_DIST = 128.0f;

    private static final int INSTANCE_SIZE = VkAccelerationStructureInstanceKHR.SIZEOF;
    private static final int PROXY_STRIDE_BYTES = 32;

    private static final int AS_STORAGE_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int INPUT_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int SCRATCH_USAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    private static final float[] UNIT_CUBE_VERTS = {
            0f, 0f, 0f,
            1f, 0f, 0f,
            1f, 1f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f,
            1f, 0f, 1f,
            1f, 1f, 1f,
            0f, 1f, 1f
    };

    private static final short[] UNIT_CUBE_INDICES = {
            0, 2, 1, 0, 3, 2, // -Z
            4, 5, 6, 4, 6, 7, // +Z
            0, 4, 7, 0, 7, 3, // -X
            1, 2, 6, 1, 6, 5, // +X
            0, 1, 5, 0, 5, 4, // -Y
            3, 7, 6, 3, 6, 2  // +Y
    };

    private int framesNum = 0;
    private long[] tlasHandles;
    private long[] tlasDevAddrs;
    private Buffer[] tlasBuffers;
    private Buffer[] instanceBuffers;
    private int[] instanceCapacities;
    private long[] tlasGeneration;

    private Buffer scratchBuffer;
    private long scratchSize = 0L;

    // Shared unit-cube [0,1]^3 BLAS for entity/BE proxies
    private long entityBoxBlasHandle = VK_NULL_HANDLE;
    private long entityBoxBlasDevAddr = 0L;
    private Buffer entityBoxBlasBuffer;
    private Buffer entityBoxVertBuffer;
    private Buffer entityBoxIdxBuffer;
    private boolean entityBoxBuilt = false;

    private double anchorX = 0.0;
    private double anchorY = 0.0;
    private double anchorZ = 0.0;
    private boolean anchorInitialized = false;
    private float camOffsetX = 0.0f;
    private float camOffsetY = 0.0f;
    private float camOffsetZ = 0.0f;
    private int lastInstanceCount = 0;
    private boolean loggedFirstNonEmptyTlas = false;

    public void init(int framesNum) {
        cleanUp();
        if (framesNum <= 0 || DeviceManager.vkDevice == null || !DeviceManager.rayQuerySupported) {
            return;
        }
        this.framesNum = framesNum;
        this.tlasHandles = new long[framesNum];
        this.tlasDevAddrs = new long[framesNum];
        this.tlasBuffers = new Buffer[framesNum];
        this.instanceBuffers = new Buffer[framesNum];
        this.instanceCapacities = new int[framesNum];
        this.tlasGeneration = new long[framesNum];

        this.scratchSize = 4L * 1024L * 1024L;
        this.scratchBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtTlasScratch",
                this.scratchSize,
                SCRATCH_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );

        for (int i = 0; i < framesNum; i++) {
            this.instanceCapacities[i] = INITIAL_INSTANCE_CAPACITY;
            this.instanceBuffers[i] = RtBufferUtil.createRtBuffer(
                    "Hybrid RtInstances_" + i,
                    (long) INITIAL_INSTANCE_CAPACITY * INSTANCE_SIZE,
                    INPUT_USAGE,
                    MemoryTypes.HOST_MEM,
                    false
            );
            allocateTlasForFrame(i, INITIAL_INSTANCE_CAPACITY);
        }

        createUnitCubeBuffers();
    }

    public void recreateForFrames(int framesNum) {
        init(framesNum);
    }

    public void resetAnchor() {
        this.anchorInitialized = false;
        this.camOffsetX = 0.0f;
        this.camOffsetY = 0.0f;
        this.camOffsetZ = 0.0f;
    }

    public void build(
            VkCommandBuffer cmd,
            int frameIndex,
            SectionBlasPool blasPool,
            double camX,
            double camY,
            double camZ,
            int proxyCount,
            long proxyDataPtr
    ) {
        if (this.framesNum <= 0 || frameIndex < 0 || frameIndex >= this.framesNum || DeviceManager.vkDevice == null) {
            return;
        }

        updateAnchor(camX, camY, camZ);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            if (!this.entityBoxBuilt) {
                buildUnitCubeBlas(cmd, stack);
            }

            // First count visible ready instances so we only grow the instance buffer if needed.
            double radiusBlocks = (HybridConfig.RT_RADIUS_CHUNKS + 1) * 16.0;
            double radiusSq = radiusBlocks * radiusBlocks;
            int maxTerrain = blasPool != null ? blasPool.getActiveEntryCount() : 0;
            int maxProxies = (this.entityBoxBuilt && proxyDataPtr != 0L && proxyCount > 0)
                    ? Math.min(proxyCount, MAX_ENTITY_PROXIES)
                    : 0;
            int maxNeeded = Math.min(
                    maxTerrain + maxProxies,
                    (int) Math.min(Integer.MAX_VALUE, DeviceManager.rtCapabilities.maxInstanceCount())
            );
            if (maxNeeded > this.instanceCapacities[frameIndex]) {
                growInstanceBuffer(frameIndex, maxNeeded);
            }

            long dstBase = this.instanceBuffers[frameIndex].getDataPtr();
            int instanceCount = 0;
            int cap = this.instanceCapacities[frameIndex];

            if (dstBase != 0L && blasPool != null) {
                for (int i = 0; i < maxTerrain && instanceCount < cap; i++) {
                    int e = blasPool.getActiveEntryIndex(i);
                    if (!blasPool.isEntryReady(e)) {
                        continue;
                    }
                    int secX = blasPool.getEntrySecX(e);
                    int secY = blasPool.getEntrySecY(e);
                    int secZ = blasPool.getEntrySecZ(e);
                    double dx = (secX * 16.0 + 8.0) - camX;
                    double dz = (secZ * 16.0 + 8.0) - camZ;
                    if (dx * dx + dz * dz > radiusSq) {
                        continue;
                    }

                    long blasAddr = blasPool.getEntryAsDevAddr(e);
                    if (blasAddr == 0L) {
                        continue;
                    }
                    int layer = blasPool.getEntryLayer(e);
                    int mask = switch (layer) {
                        case SectionBlasPool.LAYER_CUTOUT -> RtBufferUtil.MASK_LEAVES;
                        case SectionBlasPool.LAYER_COLORED_GLASS -> RtBufferUtil.MASK_COLORED_GLASS;
                        default -> RtBufferUtil.MASK_SOLID;
                    };
                    int rawSlot = blasPool.getEntrySlot(e);
                    int slot = rawSlot >= 0 ? rawSlot : RtBufferUtil.ENTITY_INSTANCE_CUSTOM_INDEX;

                    float tx = (float) (secX * 16.0 - this.anchorX) + RtBufferUtil.SECTION_POS_OFFSET;
                    float ty = (float) (secY * 16.0 - this.anchorY) + RtBufferUtil.SECTION_POS_OFFSET;
                    float tz = (float) (secZ * 16.0 - this.anchorZ) + RtBufferUtil.SECTION_POS_OFFSET;

                    writeInstanceRaw(
                            dstBase + (long) instanceCount * INSTANCE_SIZE,
                            RtBufferUtil.SNORM_POSITION_SCALE,
                            RtBufferUtil.SNORM_POSITION_SCALE,
                            RtBufferUtil.SNORM_POSITION_SCALE,
                            tx, ty, tz,
                            slot,
                            mask,
                            0,
                            VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
                            blasAddr
                    );
                    instanceCount++;
                }

                if (maxProxies > 0 && this.entityBoxBlasDevAddr != 0L) {
                    for (int p = 0; p < maxProxies && instanceCount < cap; p++) {
                        long ptr = proxyDataPtr + (long) p * PROXY_STRIDE_BYTES;
                        float minX = MemoryUtil.memGetFloat(ptr + 0L) + this.camOffsetX;
                        float minY = MemoryUtil.memGetFloat(ptr + 4L) + this.camOffsetY;
                        float minZ = MemoryUtil.memGetFloat(ptr + 8L) + this.camOffsetZ;
                        float maxX = MemoryUtil.memGetFloat(ptr + 16L) + this.camOffsetX;
                        float maxY = MemoryUtil.memGetFloat(ptr + 20L) + this.camOffsetY;
                        float maxZ = MemoryUtil.memGetFloat(ptr + 24L) + this.camOffsetZ;
                        if (!Float.isFinite(minX) || !Float.isFinite(minY) || !Float.isFinite(minZ)
                                || !Float.isFinite(maxX) || !Float.isFinite(maxY) || !Float.isFinite(maxZ)
                                || maxX <= minX || maxY <= minY || maxZ <= minZ) {
                            continue;
                        }
                        writeInstanceRaw(
                                dstBase + (long) instanceCount * INSTANCE_SIZE,
                                maxX - minX, maxY - minY, maxZ - minZ,
                                minX, minY, minZ,
                                RtBufferUtil.ENTITY_INSTANCE_CUSTOM_INDEX,
                                RtBufferUtil.MASK_ENTITY,
                                0,
                                VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
                                this.entityBoxBlasDevAddr
                        );
                        instanceCount++;
                    }
                }
            }

            this.lastInstanceCount = instanceCount;
            if (instanceCount > 0 && !this.loggedFirstNonEmptyTlas) {
                Initializer.LOGGER.info(
                        "[TlasBuilder] First non-empty TLAS built: instances={}, anchor=({}, {}, {}), entityProxies={}",
                        instanceCount, this.anchorX, this.anchorY, this.anchorZ, maxProxies);
                this.loggedFirstNonEmptyTlas = true;
            }

            VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
            geomBuf.get(0)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                    .geometryType(VK_GEOMETRY_TYPE_INSTANCES_KHR)
                    .flags(0);
            geomBuf.get(0).geometry().instances()
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
                    .arrayOfPointers(false);
            geomBuf.get(0).geometry().instances().data()
                    .deviceAddress(this.instanceBuffers[frameIndex].getDeviceAddress());

            VkAccelerationStructureBuildGeometryInfoKHR.Buffer buildInfoBuf =
                    VkAccelerationStructureBuildGeometryInfoKHR.calloc(1, stack);
            VkAccelerationStructureBuildGeometryInfoKHR buildInfo = buildInfoBuf.get(0);
            buildInfo.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                    .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
                    .flags(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
                    .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                    .geometryCount(1)
                    .pGeometries(geomBuf);

            IntBuffer maxPrimCount = stack.ints(instanceCount);
            VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
            vkGetAccelerationStructureBuildSizesKHR(
                    DeviceManager.vkDevice,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    buildInfo,
                    maxPrimCount,
                    sizesInfo
            );

            if (sizesInfo.accelerationStructureSize() > this.tlasBuffers[frameIndex].getBufferSize()) {
                allocateTlasForFrame(frameIndex, Math.max(this.instanceCapacities[frameIndex], Math.max(instanceCount, 1)));
            }
            if (sizesInfo.buildScratchSize() > this.scratchSize) {
                growScratchBuffer(Math.max(this.scratchSize * 2L, sizesInfo.buildScratchSize()));
            }

            long scratchAlign = Math.max(1L, DeviceManager.rtCapabilities.minScratchOffsetAlignment());
            long scratchAddr = RtBufferUtil.alignUp(this.scratchBuffer.getDeviceAddress(), scratchAlign);
            if (scratchAddr - this.scratchBuffer.getDeviceAddress() + sizesInfo.buildScratchSize() > this.scratchSize) {
                growScratchBuffer(sizesInfo.buildScratchSize() + scratchAlign);
                scratchAddr = RtBufferUtil.alignUp(this.scratchBuffer.getDeviceAddress(), scratchAlign);
            }

            buildInfo.dstAccelerationStructure(this.tlasHandles[frameIndex]);
            buildInfo.scratchData().deviceAddress(scratchAddr);

            VkAccelerationStructureBuildRangeInfoKHR rangeInfo = VkAccelerationStructureBuildRangeInfoKHR.calloc(stack)
                    .primitiveCount(instanceCount)
                    .primitiveOffset(0)
                    .firstVertex(0)
                    .transformOffset(0);
            PointerBuffer ppRangeInfo = stack.pointers(rangeInfo.address());

            vkCmdBuildAccelerationStructuresKHR(cmd, buildInfoBuf, ppRangeInfo);
            RtBufferUtil.barrierAsBuildToRead(stack, cmd);
        }
    }

    public long getCurrentTlasHandle(int frameIndex) {
        if (this.tlasHandles == null || frameIndex < 0 || frameIndex >= this.tlasHandles.length) {
            return VK_NULL_HANDLE;
        }
        return this.tlasHandles[frameIndex];
    }

    public long getCurrentTlasGeneration(int frameIndex) {
        if (this.tlasGeneration == null || frameIndex < 0 || frameIndex >= this.tlasGeneration.length) {
            return 0L;
        }
        return this.tlasGeneration[frameIndex];
    }

    public float getCamOffsetX() {
        return this.camOffsetX;
    }

    public float getCamOffsetY() {
        return this.camOffsetY;
    }

    public float getCamOffsetZ() {
        return this.camOffsetZ;
    }

    public int getLastInstanceCount() {
        return this.lastInstanceCount;
    }

    public void cleanUp() {
        if (DeviceManager.vkDevice != null) {
            if (this.tlasHandles != null) {
                for (int i = 0; i < this.tlasHandles.length; i++) {
                    if (this.tlasHandles[i] != VK_NULL_HANDLE) {
                        vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.tlasHandles[i], null);
                        this.tlasHandles[i] = VK_NULL_HANDLE;
                    }
                }
            }
            if (this.entityBoxBlasHandle != VK_NULL_HANDLE) {
                vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.entityBoxBlasHandle, null);
                this.entityBoxBlasHandle = VK_NULL_HANDLE;
            }
        }
        if (this.tlasBuffers != null) {
            for (Buffer b : this.tlasBuffers) {
                if (b != null) b.scheduleFree();
            }
            this.tlasBuffers = null;
        }
        if (this.instanceBuffers != null) {
            for (Buffer b : this.instanceBuffers) {
                if (b != null) b.scheduleFree();
            }
            this.instanceBuffers = null;
        }
        if (this.scratchBuffer != null) {
            this.scratchBuffer.scheduleFree();
            this.scratchBuffer = null;
        }
        if (this.entityBoxBlasBuffer != null) {
            this.entityBoxBlasBuffer.scheduleFree();
            this.entityBoxBlasBuffer = null;
        }
        if (this.entityBoxVertBuffer != null) {
            this.entityBoxVertBuffer.scheduleFree();
            this.entityBoxVertBuffer = null;
        }
        if (this.entityBoxIdxBuffer != null) {
            this.entityBoxIdxBuffer.scheduleFree();
            this.entityBoxIdxBuffer = null;
        }
        this.tlasHandles = null;
        this.tlasDevAddrs = null;
        this.instanceCapacities = null;
        this.tlasGeneration = null;
        this.scratchSize = 0L;
        this.entityBoxBlasDevAddr = 0L;
        this.entityBoxBuilt = false;
        this.framesNum = 0;
        this.anchorInitialized = false;
        this.lastInstanceCount = 0;
    }

    private void updateAnchor(double camX, double camY, double camZ) {
        if (!this.anchorInitialized
                || Math.abs(camX - this.anchorX) > ANCHOR_RECENTER_DIST
                || Math.abs(camY - this.anchorY) > ANCHOR_RECENTER_DIST
                || Math.abs(camZ - this.anchorZ) > ANCHOR_RECENTER_DIST) {
            this.anchorX = Math.floor(camX / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorY = Math.floor(camY / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorZ = Math.floor(camZ / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorInitialized = true;
        }
        this.camOffsetX = (float) (camX - this.anchorX);
        this.camOffsetY = (float) (camY - this.anchorY);
        this.camOffsetZ = (float) (camZ - this.anchorZ);
    }

    private void allocateTlasForFrame(int frameIndex, int capacity) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
            geomBuf.get(0)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                    .geometryType(VK_GEOMETRY_TYPE_INSTANCES_KHR);
            geomBuf.get(0).geometry().instances()
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
                    .arrayOfPointers(false);

            VkAccelerationStructureBuildGeometryInfoKHR buildInfo =
                    VkAccelerationStructureBuildGeometryInfoKHR.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                            .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
                            .flags(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
                            .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                            .geometryCount(1)
                            .pGeometries(geomBuf);

            VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
            vkGetAccelerationStructureBuildSizesKHR(
                    DeviceManager.vkDevice,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    buildInfo,
                    stack.ints(Math.max(1, capacity)),
                    sizesInfo
            );

            long asSize = RtBufferUtil.alignUp(Math.max(256L, sizesInfo.accelerationStructureSize()), 256L);
            long oldTlasHandle = this.tlasHandles[frameIndex];
            if (oldTlasHandle != VK_NULL_HANDLE) {
                MemoryManager.getInstance().addFrameOp(() -> {
                    if (DeviceManager.vkDevice != null) {
                        vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, oldTlasHandle, null);
                    }
                });
            }
            if (this.tlasBuffers[frameIndex] != null) {
                this.tlasBuffers[frameIndex].scheduleFree();
            }

            Buffer buf = RtBufferUtil.createRtBuffer(
                    "Hybrid RtTlas_" + frameIndex,
                    asSize,
                    AS_STORAGE_USAGE,
                    MemoryTypes.GPU_MEM,
                    false
            );
            VkAccelerationStructureCreateInfoKHR createInfo = VkAccelerationStructureCreateInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
                    .buffer(buf.getId())
                    .offset(0L)
                    .size(asSize)
                    .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
            LongBuffer pAs = stack.mallocLong(1);
            int res = vkCreateAccelerationStructureKHR(DeviceManager.vkDevice, createInfo, null, pAs);
            if (res != VK_SUCCESS) {
                Initializer.LOGGER.warn("[TlasBuilder] Failed to create TLAS for frame {}: {}", frameIndex, res);
                buf.scheduleFree();
                this.tlasBuffers[frameIndex] = null;
                this.tlasHandles[frameIndex] = VK_NULL_HANDLE;
                this.tlasDevAddrs[frameIndex] = 0L;
                return;
            }
            this.tlasBuffers[frameIndex] = buf;
            this.tlasHandles[frameIndex] = pAs.get(0);
            this.tlasDevAddrs[frameIndex] = RtBufferUtil.getAsDeviceAddress(this.tlasHandles[frameIndex]);
            this.tlasGeneration[frameIndex]++;
        }
    }

    private void growInstanceBuffer(int frameIndex, int neededCapacity) {
        int newCap = Math.max(INITIAL_INSTANCE_CAPACITY, this.instanceCapacities[frameIndex]);
        while (newCap < neededCapacity) {
            newCap *= 2;
        }
        if (this.instanceBuffers[frameIndex] != null) {
            this.instanceBuffers[frameIndex].scheduleFree();
        }
        this.instanceBuffers[frameIndex] = RtBufferUtil.createRtBuffer(
                "Hybrid RtInstances_" + frameIndex,
                (long) newCap * INSTANCE_SIZE,
                INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        this.instanceCapacities[frameIndex] = newCap;
    }

    private void growScratchBuffer(long newSize) {
        long aligned = RtBufferUtil.alignUp(newSize, Math.max(256L, DeviceManager.rtCapabilities.minScratchOffsetAlignment()));
        if (this.scratchBuffer != null) {
            this.scratchBuffer.scheduleFree();
        }
        this.scratchBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtTlasScratch",
                aligned,
                SCRATCH_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );
        this.scratchSize = aligned;
    }

    private void createUnitCubeBuffers() {
        long vertBytes = (long) UNIT_CUBE_VERTS.length * Float.BYTES;
        long idxBytes = (long) UNIT_CUBE_INDICES.length * Short.BYTES;
        this.entityBoxVertBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeVB",
                vertBytes,
                INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        this.entityBoxIdxBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeIB",
                idxBytes,
                INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        long vPtr = this.entityBoxVertBuffer.getDataPtr();
        for (int i = 0; i < UNIT_CUBE_VERTS.length; i++) {
            MemoryUtil.memPutFloat(vPtr + (long) i * Float.BYTES, UNIT_CUBE_VERTS[i]);
        }
        long iPtr = this.entityBoxIdxBuffer.getDataPtr();
        for (int i = 0; i < UNIT_CUBE_INDICES.length; i++) {
            MemoryUtil.memPutShort(iPtr + (long) i * Short.BYTES, UNIT_CUBE_INDICES[i]);
        }
    }

    private void buildUnitCubeBlas(VkCommandBuffer cmd, MemoryStack stack) {
        if (this.entityBoxVertBuffer == null || this.entityBoxIdxBuffer == null) {
            return;
        }
        VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
        VkAccelerationStructureGeometryKHR geom = geomBuf.get(0);
        geom.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                .flags(VK_GEOMETRY_OPAQUE_BIT_KHR);
        geom.geometry().triangles()
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                .vertexFormat(VK_FORMAT_R32G32B32_SFLOAT)
                .vertexStride(12L)
                .maxVertex(7)
                .indexType(VK_INDEX_TYPE_UINT16);
        geom.geometry().triangles().vertexData().deviceAddress(this.entityBoxVertBuffer.getDeviceAddress());
        geom.geometry().triangles().indexData().deviceAddress(this.entityBoxIdxBuffer.getDeviceAddress());
        geom.geometry().triangles().transformData().deviceAddress(0L);

        VkAccelerationStructureBuildGeometryInfoKHR.Buffer buildInfoBuf =
                VkAccelerationStructureBuildGeometryInfoKHR.calloc(1, stack);
        VkAccelerationStructureBuildGeometryInfoKHR buildInfo = buildInfoBuf.get(0);
        buildInfo.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
                .flags(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
                .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                .geometryCount(1)
                .pGeometries(geomBuf);

        VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
        vkGetAccelerationStructureBuildSizesKHR(
                DeviceManager.vkDevice,
                VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                buildInfo,
                stack.ints(12),
                sizesInfo
        );

        long asSize = RtBufferUtil.alignUp(Math.max(256L, sizesInfo.accelerationStructureSize()), 256L);
        this.entityBoxBlasBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeBLAS",
                asSize,
                AS_STORAGE_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );

        VkAccelerationStructureCreateInfoKHR createInfo = VkAccelerationStructureCreateInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
                .buffer(this.entityBoxBlasBuffer.getId())
                .offset(0L)
                .size(asSize)
                .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
        LongBuffer pAs = stack.mallocLong(1);
        int res = vkCreateAccelerationStructureKHR(DeviceManager.vkDevice, createInfo, null, pAs);
        if (res != VK_SUCCESS) {
            Initializer.LOGGER.warn("[TlasBuilder] Failed to create unit-cube BLAS: {}", res);
            return;
        }
        this.entityBoxBlasHandle = pAs.get(0);
        this.entityBoxBlasDevAddr = RtBufferUtil.getAsDeviceAddress(this.entityBoxBlasHandle);

        long scratchAlign = Math.max(1L, DeviceManager.rtCapabilities.minScratchOffsetAlignment());
        if (sizesInfo.buildScratchSize() + scratchAlign > this.scratchSize) {
            growScratchBuffer(sizesInfo.buildScratchSize() + scratchAlign);
        }
        long scratchAddr = RtBufferUtil.alignUp(this.scratchBuffer.getDeviceAddress(), scratchAlign);

        buildInfo.dstAccelerationStructure(this.entityBoxBlasHandle);
        buildInfo.scratchData().deviceAddress(scratchAddr);

        VkAccelerationStructureBuildRangeInfoKHR rangeInfo = VkAccelerationStructureBuildRangeInfoKHR.calloc(stack)
                .primitiveCount(12)
                .primitiveOffset(0)
                .firstVertex(0)
                .transformOffset(0);
        PointerBuffer ppRangeInfo = stack.pointers(rangeInfo.address());

        vkCmdBuildAccelerationStructuresKHR(cmd, buildInfoBuf, ppRangeInfo);
        RtBufferUtil.barrierAsBuildToCompaction(stack, cmd);
        this.entityBoxBuilt = true;
    }

    private static void writeInstanceRaw(
            long addr,
            float sx, float sy, float sz,
            float tx, float ty, float tz,
            int customIndex,
            int mask,
            int sbtOffset,
            int flags,
            long blasDevAddr
    ) {
        long tPtr = addr + VkAccelerationStructureInstanceKHR.TRANSFORM;
        MemoryUtil.memPutFloat(tPtr + 0L, sx);
        MemoryUtil.memPutFloat(tPtr + 4L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 8L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 12L, tx);
        MemoryUtil.memPutFloat(tPtr + 16L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 20L, sy);
        MemoryUtil.memPutFloat(tPtr + 24L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 28L, ty);
        MemoryUtil.memPutFloat(tPtr + 32L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 36L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 40L, sz);
        MemoryUtil.memPutFloat(tPtr + 44L, tz);
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD0,
                (customIndex & 0x00FFFFFF) | ((mask & 0xFF) << 24));
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD1,
                (sbtOffset & 0x00FFFFFF) | ((flags & 0xFF) << 24));
        MemoryUtil.memPutLong(addr + VkAccelerationStructureInstanceKHR.ACCELERATIONSTRUCTUREREFERENCE, blasDevAddr);
    }
}
