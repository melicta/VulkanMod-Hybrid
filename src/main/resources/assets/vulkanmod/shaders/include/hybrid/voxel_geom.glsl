#ifndef HYBRID_VOXEL_GEOM_GLSL
#define HYBRID_VOXEL_GEOM_GLSL

vec3 safeInvDir(vec3 d) {
    return 1.0 / vec3(
        abs(d.x) < 1e-6 ? (d.x < 0.0 ? -1e-6 : 1e-6) : d.x,
        abs(d.y) < 1e-6 ? (d.y < 0.0 ? -1e-6 : 1e-6) : d.y,
        abs(d.z) < 1e-6 ? (d.z < 0.0 ? -1e-6 : 1e-6) : d.z
    );
}

bool isVoxelWaterOcc(uint occ) {
    return ((occ >> 28u) == 3u) && ((occ & 1u) != 0u);
}

bool intersectSubVoxelAabb(vec3 p, vec3 invDir, ivec3 vCoord, uint occ, out float hitT) {
    vec3 bmin = vec3(vCoord) + vec3(
        float(occ & 0xFu),
        float((occ >> 4u) & 0xFu),
        float((occ >> 8u) & 0xFu)
    ) * (1.0 / 16.0);
    vec3 bmax = vec3(vCoord) + vec3(
        float(((occ >> 12u) & 0xFu) + 1u),
        float(((occ >> 16u) & 0xFu) + 1u),
        float(((occ >> 20u) & 0xFu) + 1u)
    ) * (1.0 / 16.0);

    vec3 t0 = (bmin - p) * invDir;
    vec3 t1 = (bmax - p) * invDir;
    vec3 tSmall = min(t0, t1);
    vec3 tBig = max(t0, t1);
    float tEnter = max(tSmall.x, max(tSmall.y, tSmall.z));
    float tExit = min(tBig.x, min(tBig.y, tBig.z));
    if (tExit < max(tEnter, 0.0)) {
        return false;
    }
    hitT = max(tEnter, 0.0);
    return true;
}

bool intersectSubVoxelAabb(vec3 p, vec3 invDir, ivec3 vCoord, uint occ, vec3 fallbackNormal, out float hitT, out vec3 hitN) {
    vec3 bmin = vec3(vCoord) + vec3(
        float(occ & 0xFu),
        float((occ >> 4u) & 0xFu),
        float((occ >> 8u) & 0xFu)
    ) * (1.0 / 16.0);
    vec3 bmax = vec3(vCoord) + vec3(
        float(((occ >> 12u) & 0xFu) + 1u),
        float(((occ >> 16u) & 0xFu) + 1u),
        float(((occ >> 20u) & 0xFu) + 1u)
    ) * (1.0 / 16.0);

    vec3 t0 = (bmin - p) * invDir;
    vec3 t1 = (bmax - p) * invDir;
    vec3 tSmall = min(t0, t1);
    vec3 tBig = max(t0, t1);
    float tEnter = max(tSmall.x, max(tSmall.y, tSmall.z));
    float tExit = min(tBig.x, min(tBig.y, tBig.z));
    if (tExit < max(tEnter, 0.0)) {
        return false;
    }
    hitT = max(tEnter, 0.0);
    if (tEnter <= 0.0) {
        hitN = fallbackNormal;
    } else if (tSmall.x >= tSmall.y && tSmall.x >= tSmall.z) {
        hitN = vec3(invDir.x >= 0.0 ? -1.0 : 1.0, 0.0, 0.0);
    } else if (tSmall.y >= tSmall.z) {
        hitN = vec3(0.0, invDir.y >= 0.0 ? -1.0 : 1.0, 0.0);
    } else {
        hitN = vec3(0.0, 0.0, invDir.z >= 0.0 ? -1.0 : 1.0);
    }
    return true;
}

bool intersectSubVoxelOctants(vec3 p, vec3 rayDir, vec3 invDir, ivec3 vCoord, uint occ, out float hitT) {
    uint mask = occ & 0xFFu;
    if (mask == 0u) {
        return false;
    }
    vec3 bmin = vec3(vCoord);
    vec3 bmax = bmin + vec3(1.0);
    vec3 t0 = (bmin - p) * invDir;
    vec3 t1 = (bmax - p) * invDir;
    vec3 tSmall = min(t0, t1);
    vec3 tBig = max(t0, t1);
    float tEnter = max(tSmall.x, max(tSmall.y, tSmall.z));
    float tExit = min(tBig.x, min(tBig.y, tBig.z));
    if (tExit < max(tEnter, 0.0)) {
        return false;
    }

    float tCurr = max(tEnter, 0.0);
    vec3 entryPos = p + rayDir * tCurr;
    vec3 localPos = clamp(entryPos - bmin, vec3(0.0), vec3(0.99999)) * 2.0;
    ivec3 cell = ivec3(floor(localPos));
    ivec3 stepDir = ivec3(
        rayDir.x >= 0.0 ? 1 : -1,
        rayDir.y >= 0.0 ? 1 : -1,
        rayDir.z >= 0.0 ? 1 : -1
    );

    vec3 nextBoundary = bmin + vec3(
        rayDir.x >= 0.0 ? float(cell.x + 1) : float(cell.x),
        rayDir.y >= 0.0 ? float(cell.y + 1) : float(cell.y),
        rayDir.z >= 0.0 ? float(cell.z + 1) : float(cell.z)
    ) * 0.5;
    vec3 tMax = vec3(
        abs(rayDir.x) < 1e-5 ? 1e30 : (nextBoundary.x - p.x) * invDir.x,
        abs(rayDir.y) < 1e-5 ? 1e30 : (nextBoundary.y - p.y) * invDir.y,
        abs(rayDir.z) < 1e-5 ? 1e30 : (nextBoundary.z - p.z) * invDir.z
    );
    vec3 tDelta = abs(invDir) * 0.5;

    for (int i = 0; i < 4; ++i) {
        uint bit = uint(cell.x | (cell.y << 1) | (cell.z << 2));
        if (((mask >> bit) & 1u) != 0u) {
            hitT = tCurr;
            return true;
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
            tCurr = max(tMax.x, tCurr);
            tMax.x += tDelta.x;
            cell.x += stepDir.x;
            if (cell.x < 0 || cell.x > 1) break;
        } else if (tMax.y <= tMax.z) {
            tCurr = max(tMax.y, tCurr);
            tMax.y += tDelta.y;
            cell.y += stepDir.y;
            if (cell.y < 0 || cell.y > 1) break;
        } else {
            tCurr = max(tMax.z, tCurr);
            tMax.z += tDelta.z;
            cell.z += stepDir.z;
            if (cell.z < 0 || cell.z > 1) break;
        }
    }
    return false;
}

bool intersectSubVoxelOctants(vec3 p, vec3 rayDir, vec3 invDir, ivec3 vCoord, uint occ, vec3 fallbackNormal, out float hitT, out vec3 hitN) {
    uint mask = occ & 0xFFu;
    if (mask == 0u) {
        return false;
    }
    vec3 bmin = vec3(vCoord);
    vec3 bmax = bmin + vec3(1.0);
    vec3 t0 = (bmin - p) * invDir;
    vec3 t1 = (bmax - p) * invDir;
    vec3 tSmall = min(t0, t1);
    vec3 tBig = max(t0, t1);
    float tEnter = max(tSmall.x, max(tSmall.y, tSmall.z));
    float tExit = min(tBig.x, min(tBig.y, tBig.z));
    if (tExit < max(tEnter, 0.0)) {
        return false;
    }

    float tCurr = max(tEnter, 0.0);
    vec3 currN;
    if (tEnter <= 0.0) {
        currN = fallbackNormal;
    } else if (tSmall.x >= tSmall.y && tSmall.x >= tSmall.z) {
        currN = vec3(invDir.x >= 0.0 ? -1.0 : 1.0, 0.0, 0.0);
    } else if (tSmall.y >= tSmall.z) {
        currN = vec3(0.0, invDir.y >= 0.0 ? -1.0 : 1.0, 0.0);
    } else {
        currN = vec3(0.0, 0.0, invDir.z >= 0.0 ? -1.0 : 1.0);
    }

    vec3 entryPos = p + rayDir * tCurr;
    vec3 localPos = clamp(entryPos - bmin, vec3(0.0), vec3(0.99999)) * 2.0;
    ivec3 cell = ivec3(floor(localPos));
    ivec3 stepDir = ivec3(
        rayDir.x >= 0.0 ? 1 : -1,
        rayDir.y >= 0.0 ? 1 : -1,
        rayDir.z >= 0.0 ? 1 : -1
    );

    vec3 nextBoundary = bmin + vec3(
        rayDir.x >= 0.0 ? float(cell.x + 1) : float(cell.x),
        rayDir.y >= 0.0 ? float(cell.y + 1) : float(cell.y),
        rayDir.z >= 0.0 ? float(cell.z + 1) : float(cell.z)
    ) * 0.5;
    vec3 tMax = vec3(
        abs(rayDir.x) < 1e-5 ? 1e30 : (nextBoundary.x - p.x) * invDir.x,
        abs(rayDir.y) < 1e-5 ? 1e30 : (nextBoundary.y - p.y) * invDir.y,
        abs(rayDir.z) < 1e-5 ? 1e30 : (nextBoundary.z - p.z) * invDir.z
    );
    vec3 tDelta = abs(invDir) * 0.5;

    for (int i = 0; i < 4; ++i) {
        uint bit = uint(cell.x | (cell.y << 1) | (cell.z << 2));
        if (((mask >> bit) & 1u) != 0u) {
            hitT = tCurr;
            hitN = currN;
            return true;
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
            tCurr = max(tMax.x, tCurr);
            tMax.x += tDelta.x;
            cell.x += stepDir.x;
            currN = vec3(float(-stepDir.x), 0.0, 0.0);
            if (cell.x < 0 || cell.x > 1) break;
        } else if (tMax.y <= tMax.z) {
            tCurr = max(tMax.y, tCurr);
            tMax.y += tDelta.y;
            cell.y += stepDir.y;
            currN = vec3(0.0, float(-stepDir.y), 0.0);
            if (cell.y < 0 || cell.y > 1) break;
        } else {
            tCurr = max(tMax.z, tCurr);
            tMax.z += tDelta.z;
            cell.z += stepDir.z;
            currN = vec3(0.0, 0.0, float(-stepDir.z));
            if (cell.z < 0 || cell.z > 1) break;
        }
    }
    return false;
}

#endif
