#ifndef HYBRID_SHARC_COMMON_GLSL
#define HYBRID_SHARC_COMMON_GLSL

const uint SHARC_CAPACITY = 262144u; // 1 << 18
const uint SHARC_MASK = 262143u;
const uint SHARC_PROBE_LEN = 4u;
const float SHARC_FIXED_SCALE = 1024.0;

// Self-contained avalanche hash so sharc_common.glsl has no hidden include-order dependency.
uint sharcHashU(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// Dominant-axis 6-face quantization (+X=0, -X=1, +Y=2, -Y=3, +Z=4, -Z=5).
// Guarantees opposite sides of 1-block walls never share a cache entry.
uint sharcFaceIndex(vec3 n) {
    vec3 a = abs(n);
    if (a.x >= a.y && a.x >= a.z) {
        return (n.x >= 0.0) ? 0u : 1u;
    } else if (a.y >= a.z) {
        return (n.y >= 0.0) ? 2u : 3u;
    } else {
        return (n.z >= 0.0) ? 4u : 5u;
    }
}

// Distance-adaptive world-locked hash key. key.x is always non-zero (| 1u) so 0u marks empty slots.
uvec2 sharcComputeKey(vec3 posTlas, vec3 normal, float camDist) {
    uint lod = (camDist < 24.0) ? 0u : ((camDist < 64.0) ? 1u : ((camDist < 128.0) ? 2u : 3u));
    float cellSize = 0.5 * float(1u << lod);
    ivec3 cell = ivec3(floor(posTlas / cellSize));
    uint face = sharcFaceIndex(normal);

    uint cx = uint(cell.x);
    uint cy = uint(cell.y);
    uint cz = uint(cell.z);
    uint h1 = sharcHashU(
            cx * 0x8da6b343u ^ cy * 0xd8163841u ^ cz * 0xcb1ab31fu
            ^ (lod * 0x9e3779b9u) ^ (face * 0x85ebca6bu));
    uint h2 = sharcHashU(
            cx * 0x27d4eb2du ^ cy * 0x165667b1u ^ cz * 0xd3a2646cu
            ^ (lod * 0xc2b2ae35u) ^ (face * 0x2545f491u) ^ h1);
    return uvec2(h1 | 1u, h2 | 1u);
}

#ifdef SHARC_KEYS_BINDING
#ifdef SHARC_ACCUM_BINDING
layout (binding = SHARC_KEYS_BINDING, std430) coherent buffer SharcKeysBuf {
    uvec2 sharcKeys[];
};
#else
layout (binding = SHARC_KEYS_BINDING, std430) readonly buffer SharcKeysBuf {
    uvec2 sharcKeys[];
};
#endif
#endif

#ifdef SHARC_ACCUM_BINDING
layout (binding = SHARC_ACCUM_BINDING, std430) coherent buffer SharcAccumBuf {
    uvec4 sharcAccum[];
};
#endif

#ifdef SHARC_RESOLVED_BINDING
#ifdef SHARC_RESOLVE_WRITE
layout (binding = SHARC_RESOLVED_BINDING, std430) buffer SharcResolvedBuf {
    vec4 sharcResolved[];
};
#else
layout (binding = SHARC_RESOLVED_BINDING, std430) readonly buffer SharcResolvedBuf {
    vec4 sharcResolved[];
};
#endif
#endif

#if defined(SHARC_KEYS_BINDING) && defined(SHARC_RESOLVED_BINDING)
bool sharcQuery(vec3 posTlas, vec3 normal, float camDist, out vec3 outRad, out float outConf) {
    outRad = vec3(0.0);
    outConf = 0.0;
    if (any(isnan(posTlas)) || any(isnan(normal)) || isnan(camDist)
            || any(isinf(posTlas)) || any(isinf(normal)) || isinf(camDist)) {
        return false;
    }
    uvec2 key = sharcComputeKey(posTlas, normal, camDist);
    uint baseSlot = key.x & SHARC_MASK;
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = (baseSlot + i) & SHARC_MASK;
#ifdef SHARC_ACCUM_BINDING
        uvec2 k = uvec2(atomicOr(sharcKeys[slot].x, 0u), atomicOr(sharcKeys[slot].y, 0u));
#else
        uvec2 k = sharcKeys[slot];
#endif
        if (k.x == key.x && k.y == key.y) {
            vec4 v = sharcResolved[slot];
            if (v.a > 0.01 && !any(isnan(v.rgb)) && !any(isinf(v.rgb))) {
                outRad = max(v.rgb, vec3(0.0));
                outConf = v.a;
                return true;
            }
            return false;
        }
    }
    return false;
}
#endif

#if defined(SHARC_KEYS_BINDING) && defined(SHARC_ACCUM_BINDING)
void sharcAccumulate(vec3 posTlas, vec3 normal, float camDist, vec3 radiance) {
    if (any(isnan(posTlas)) || any(isnan(normal)) || isnan(camDist)
            || any(isinf(posTlas)) || any(isinf(normal)) || isinf(camDist)
            || any(isnan(radiance)) || any(isinf(radiance))) {
        return;
    }
    vec3 clamped = clamp(max(radiance, vec3(0.0)), vec3(0.0), vec3(256.0));
    uvec3 q = uvec3(clamped * SHARC_FIXED_SCALE + 0.5);
    uvec2 key = sharcComputeKey(posTlas, normal, camDist);
    uint baseSlot = key.x & SHARC_MASK;
    // Pass 1: match any existing entry across the full probe window so earlier evictions cannot cause duplicates.
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = (baseSlot + i) & SHARC_MASK;
        uint kx = atomicOr(sharcKeys[slot].x, 0u);
        uint ky = atomicOr(sharcKeys[slot].y, 0u);
        if (kx == key.x && ky == key.y) {
            atomicAdd(sharcAccum[slot].x, q.x);
            atomicAdd(sharcAccum[slot].y, q.y);
            atomicAdd(sharcAccum[slot].z, q.z);
            atomicAdd(sharcAccum[slot].w, 1u);
            return;
        }
    }
    // Pass 2: claim the first empty slot.
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = (baseSlot + i) & SHARC_MASK;
        uint prevX = atomicCompSwap(sharcKeys[slot].x, 0u, key.x);
        if (prevX == 0u || prevX == key.x) {
            uint prevY = atomicCompSwap(sharcKeys[slot].y, 0u, key.y);
            if (prevY == 0u || prevY == key.y) {
                atomicAdd(sharcAccum[slot].x, q.x);
                atomicAdd(sharcAccum[slot].y, q.y);
                atomicAdd(sharcAccum[slot].z, q.z);
                atomicAdd(sharcAccum[slot].w, 1u);
                return;
            }
        }
    }
}
#endif

#endif // HYBRID_SHARC_COMMON_GLSL
