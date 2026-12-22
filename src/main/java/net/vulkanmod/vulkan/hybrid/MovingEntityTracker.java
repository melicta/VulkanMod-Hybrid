package net.vulkanmod.vulkan.hybrid;

import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.phys.AABB;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.lwjgl.system.MemoryUtil;

import java.util.Arrays;

/**
 * Tracks moving entities near the camera across frames to emit per-entity motion vectors
 * with zero steady-state heap allocations.
 */
public final class MovingEntityTracker {

    public static final int MAX_TRACKED_ENTITIES = 32;
    private static final double MAX_DIST_SQ = 48.0 * 48.0;
    private static final double MIN_MOVE_SQ = 1e-8;
    private static final int INITIAL_POS_POOL = 64;

    private static final class PrevPos {
        double x;
        double y;
        double z;

        void set(double x, double y, double z) {
            this.x = x;
            this.y = y;
            this.z = z;
        }
    }

    private static final class MovingEntityEntry {
        double dist2;
        float minX, minY, minZ;
        float maxX, maxY, maxZ;
        float dx, dy, dz;

        void set(
                double dist2,
                float minX, float minY, float minZ,
                float maxX, float maxY, float maxZ,
                float dx, float dy, float dz
        ) {
            this.dist2 = dist2;
            this.minX = minX;
            this.minY = minY;
            this.minZ = minZ;
            this.maxX = maxX;
            this.maxY = maxY;
            this.maxZ = maxZ;
            this.dx = dx;
            this.dy = dy;
            this.dz = dz;
        }
    }

    private final MovingEntityEntry[] topEntries = new MovingEntityEntry[MAX_TRACKED_ENTITIES];
    private Int2ObjectOpenHashMap<PrevPos> prevEntityPositions = new Int2ObjectOpenHashMap<>(INITIAL_POS_POOL);
    private Int2ObjectOpenHashMap<PrevPos> currEntityPositions = new Int2ObjectOpenHashMap<>(INITIAL_POS_POOL);
    private PrevPos[] freeStack = new PrevPos[INITIAL_POS_POOL];
    private int freeTop = 0;

    public MovingEntityTracker() {
        for (int i = 0; i < MAX_TRACKED_ENTITIES; i++) {
            this.topEntries[i] = new MovingEntityEntry();
        }
        for (int i = 0; i < INITIAL_POS_POOL; i++) {
            this.freeStack[i] = new PrevPos();
        }
        this.freeTop = INITIAL_POS_POOL;
    }

    public void reset() {
        releaseAll(this.prevEntityPositions);
        releaseAll(this.currEntityPositions);
    }

    public void update(
            ClientLevel level,
            double camX,
            double camY,
            double camZ,
            MappedBuffer metaBuf,
            MappedBuffer entitiesBuf
    ) {
        Minecraft mc = Minecraft.getInstance();
        float partialTick = (mc != null && mc.getDeltaTracker() != null)
                ? mc.getDeltaTracker().getGameTimeDeltaPartialTick(false)
                : 0.0f;
        update(level, camX, camY, camZ, partialTick, metaBuf, entitiesBuf);
    }

    public void update(
            ClientLevel level,
            double camX,
            double camY,
            double camZ,
            float partialTick,
            MappedBuffer metaBuf,
            MappedBuffer entitiesBuf
    ) {
        if (metaBuf == null || entitiesBuf == null) {
            return;
        }
        if (level == null || !HybridConfig.ENABLED) {
            releaseAll(this.prevEntityPositions);
            MemoryUtil.memPutFloat(metaBuf.ptr, 0.0f);
            return;
        }

        int count = 0;
        int farthestIdx = 0;
        double farthestDist2 = -1.0;

        for (Entity entity : level.entitiesForRendering()) {
            if (entity == null || entity.isRemoved()) {
                continue;
            }
            double ex = Mth.lerp(partialTick, entity.xo, entity.getX());
            double ey = Mth.lerp(partialTick, entity.yo, entity.getY());
            double ez = Mth.lerp(partialTick, entity.zo, entity.getZ());
            double rx = ex - camX;
            double ry = ey - camY;
            double rz = ez - camZ;
            double dist2 = rx * rx + ry * ry + rz * rz;
            if (dist2 > MAX_DIST_SQ) {
                continue;
            }

            int id = entity.getId();
            PrevPos prev = this.prevEntityPositions.remove(id);
            if (prev == null) {
                if (!this.currEntityPositions.containsKey(id)) {
                    this.currEntityPositions.put(id, acquirePrevPos(ex, ey, ez));
                }
                continue;
            }

            double dx = ex - prev.x;
            double dy = ey - prev.y;
            double dz = ez - prev.z;
            prev.set(ex, ey, ez);
            this.currEntityPositions.put(id, prev);

            if (dx * dx + dy * dy + dz * dz < MIN_MOVE_SQ) {
                continue;
            }

            int slot;
            if (count < MAX_TRACKED_ENTITIES) {
                slot = count++;
            } else if (dist2 < farthestDist2) {
                slot = farthestIdx;
            } else {
                continue;
            }

            AABB bb = entity.getBoundingBox();
            double bxOff = ex - entity.getX();
            double byOff = ey - entity.getY();
            double bzOff = ez - entity.getZ();
            this.topEntries[slot].set(
                    dist2,
                    (float) (bb.minX + bxOff - camX - 0.25),
                    (float) (bb.minY + byOff - camY - 0.25),
                    (float) (bb.minZ + bzOff - camZ - 0.25),
                    (float) (bb.maxX + bxOff - camX + 0.25),
                    (float) (bb.maxY + byOff - camY + 0.25),
                    (float) (bb.maxZ + bzOff - camZ + 0.25),
                    (float) dx,
                    (float) dy,
                    (float) dz
            );

            if (count == MAX_TRACKED_ENTITIES) {
                farthestIdx = 0;
                farthestDist2 = this.topEntries[0].dist2;
                for (int i = 1; i < MAX_TRACKED_ENTITIES; i++) {
                    double d = this.topEntries[i].dist2;
                    if (d > farthestDist2) {
                        farthestDist2 = d;
                        farthestIdx = i;
                    }
                }
            }
        }

        long entPtr = entitiesBuf.ptr;
        for (int i = 0; i < count; i++) {
            MovingEntityEntry e = this.topEntries[i];
            long base = entPtr + (long) i * 48L;
            MemoryUtil.memPutFloat(base, e.minX);
            MemoryUtil.memPutFloat(base + 4L, e.minY);
            MemoryUtil.memPutFloat(base + 8L, e.minZ);
            MemoryUtil.memPutFloat(base + 12L, 0.0f);
            MemoryUtil.memPutFloat(base + 16L, e.maxX);
            MemoryUtil.memPutFloat(base + 20L, e.maxY);
            MemoryUtil.memPutFloat(base + 24L, e.maxZ);
            MemoryUtil.memPutFloat(base + 28L, 0.0f);
            MemoryUtil.memPutFloat(base + 32L, e.dx);
            MemoryUtil.memPutFloat(base + 36L, e.dy);
            MemoryUtil.memPutFloat(base + 40L, e.dz);
            MemoryUtil.memPutFloat(base + 44L, 0.0f);
        }

        long metaPtr = metaBuf.ptr;
        MemoryUtil.memPutFloat(metaPtr, (float) count);
        MemoryUtil.memPutFloat(metaPtr + 4L, 0.0f);
        MemoryUtil.memPutFloat(metaPtr + 8L, 0.0f);
        MemoryUtil.memPutFloat(metaPtr + 12L, 0.0f);

        // Return any expired / out-of-range previous entity positions to the free stack.
        releaseAll(this.prevEntityPositions);

        Int2ObjectOpenHashMap<PrevPos> tmp = this.prevEntityPositions;
        this.prevEntityPositions = this.currEntityPositions;
        this.currEntityPositions = tmp;
    }

    private PrevPos acquirePrevPos(double x, double y, double z) {
        PrevPos pos = (this.freeTop > 0) ? this.freeStack[--this.freeTop] : new PrevPos();
        if (this.freeTop >= 0 && this.freeTop < this.freeStack.length && this.freeStack[this.freeTop] == pos) {
            this.freeStack[this.freeTop] = null;
        }
        pos.set(x, y, z);
        return pos;
    }

    private void releasePrevPos(PrevPos pos) {
        if (pos == null) {
            return;
        }
        if (this.freeTop >= this.freeStack.length) {
            this.freeStack = Arrays.copyOf(this.freeStack, this.freeStack.length * 2);
        }
        this.freeStack[this.freeTop++] = pos;
    }

    private void releaseAll(Int2ObjectOpenHashMap<PrevPos> map) {
        if (map.isEmpty()) {
            return;
        }
        for (PrevPos p : map.values()) {
            releasePrevPos(p);
        }
        map.clear();
    }
}
