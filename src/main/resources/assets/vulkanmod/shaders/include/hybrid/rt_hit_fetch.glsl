#ifndef HYBRID_RT_HIT_FETCH_GLSL
#define HYBRID_RT_HIT_FETCH_GLSL

// NOTE: Shaders including this header with HYBRID_USE_RT=1 MUST:
//   1. Enable GL_EXT_ray_query, GL_EXT_buffer_reference, GL_EXT_buffer_reference_uvec2
//      (and GL_EXT_ray_tracing_position_fetch when HYBRID_RT_POSITION_FETCH == 1).
//   2. Declare global `uniform accelerationStructureEXT tlas;` before #include.
//   3. Define `RT_META_BINDING` to the SSBO binding index for SectionVertexMetaBuffer.

#if defined(HYBRID_USE_RT) && HYBRID_USE_RT

#ifndef RT_META_BINDING
#error "RT_META_BINDING must be defined before including hybrid/rt_hit_fetch.glsl"
#endif

const uint RT_MAX_META_SLOTS = 8192u;
const uint RT_ENTITY_CUSTOM_INDEX = 0x00FFFFFFu;

layout (buffer_reference, std430, buffer_reference_align = 4) readonly buffer RtTerrainVertexWords {
    uint words[];
};

struct RtSectionVertexMeta {
    uvec4 addrAndMeta; // xy = uint64 vertDevAddr (lo, hi), z = firstVert, w = flags (bits 0..1 = layer)
    ivec4 secOrigin;   // xyz = section coords, w = pad
};

layout (binding = RT_META_BINDING, std430) readonly buffer RtSectionMetaBuf {
    RtSectionVertexMeta sectionMeta[];
};

struct RtHitInfo {
    float hitT;
    vec3 normal;
    uint customIndex;
    uint primIndex;
    vec2 bary;
    uint layer;
};

// Detailed opaque closest-hit query with geometric/vertex normal extraction.
bool rtTraceDetailedOpaque(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask,
    out RtHitInfo hit
) {
    hit.hitT = tMax;
    hit.normal = vec3(0.0, 1.0, 0.0);
    hit.customIndex = RT_ENTITY_CUSTOM_INDEX;
    hit.primIndex = 0u;
    hit.bary = vec2(0.0);
    hit.layer = 3u;

    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || tMax <= max(tMin, 1e-4)) {
        return false;
    }

    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsOpaqueEXT,
        mask, originTlas, tMin, dir, tMax
    );
    while (rayQueryProceedEXT(rq)) {}
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        return false;
    }

    hit.hitT = rayQueryGetIntersectionTEXT(rq, true);
    hit.customIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
    hit.primIndex = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    hit.bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    hit.layer = (hit.customIndex < RT_MAX_META_SLOTS)
            ? (sectionMeta[hit.customIndex].addrAndMeta.w & 3u)
            : 3u;

    vec3 outN = -normalize(dir);
#if defined(HYBRID_RT_POSITION_FETCH) && HYBRID_RT_POSITION_FETCH
    vec3 triPos[3];
    rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, triPos);
    vec3 geoN = cross(triPos[1] - triPos[0], triPos[2] - triPos[0]);
    float geoLen = length(geoN);
    if (geoLen > 1e-6) {
        geoN /= geoLen;
        outN = (dot(geoN, dir) > 0.0) ? -geoN : geoN;
    }
#else
    if (hit.customIndex < RT_MAX_META_SLOTS) {
        RtSectionVertexMeta meta = sectionMeta[hit.customIndex];
        if ((meta.addrAndMeta.x | meta.addrAndMeta.y) != 0u) {
            RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
            uint v0 = meta.addrAndMeta.z + (hit.primIndex >> 1u) * 4u;
            uint packedAttr = vbuf.words[v0 * 5u + 4u];
            vec3 n = unpackSnorm4x8(packedAttr).xyz;
            float nLen = length(n);
            if (nLen > 1e-4) {
                n /= nLen;
                outN = (dot(n, dir) > 0.0) ? -n : n;
            }
        }
    }
#endif
    hit.normal = outN;
    return true;
}

vec2 rtInterpolateVertexUv(RtSectionVertexMeta meta, uint primIndex, vec2 bary) {
    RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
    uint qBase = meta.addrAndMeta.z + (primIndex >> 1u) * 4u;
    uint i0 = qBase;
    uint i1 = qBase + ((primIndex & 1u) == 0u ? 1u : 2u);
    uint i2 = qBase + ((primIndex & 1u) == 0u ? 2u : 3u);

    uint uv0Packed = vbuf.words[i0 * 5u + 2u];
    uint uv1Packed = vbuf.words[i1 * 5u + 2u];
    uint uv2Packed = vbuf.words[i2 * 5u + 2u];

    const float uvInv = 1.0 / 32768.0;
    vec2 uv0 = vec2(float(uv0Packed & 0xFFFFu), float(uv0Packed >> 16u)) * uvInv;
    vec2 uv1 = vec2(float(uv1Packed & 0xFFFFu), float(uv1Packed >> 16u)) * uvInv;
    vec2 uv2 = vec2(float(uv2Packed & 0xFFFFu), float(uv2Packed >> 16u)) * uvInv;

    float b1 = clamp(bary.x, 0.0, 1.0);
    float b2 = clamp(bary.y, 0.0, 1.0);
    float b0 = max(1.0 - b1 - b2, 0.0);
    return uv0 * b0 + uv1 * b1 + uv2 * b2;
}

// Detailed alpha-tested closest-hit query with candidate cutout alpha test and normal extraction.
bool rtTraceDetailedAlphaTested(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask,
    sampler2D blockAtlas,
    out RtHitInfo hit
) {
    hit.hitT = tMax;
    hit.normal = vec3(0.0, 1.0, 0.0);
    hit.customIndex = RT_ENTITY_CUSTOM_INDEX;
    hit.primIndex = 0u;
    hit.bary = vec2(0.0);
    hit.layer = 3u;

    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || tMax <= max(tMin, 1e-4)) {
        return false;
    }

    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsNoneEXT,
        mask, originTlas, tMin, dir, tMax
    );
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint cIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            if (cIdx >= RT_MAX_META_SLOTS) {
                rayQueryConfirmIntersectionEXT(rq);
                continue;
            }
            RtSectionVertexMeta meta = sectionMeta[cIdx];
            if ((meta.addrAndMeta.x | meta.addrAndMeta.y) == 0u || (meta.addrAndMeta.w & 3u) != 1u) {
                rayQueryConfirmIntersectionEXT(rq);
                continue;
            }
            uint pIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, false);
            vec2 uv = rtInterpolateVertexUv(meta, pIdx, b);
            if (textureLod(blockAtlas, uv, 0.0).a >= 0.5) {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        return false;
    }

    hit.hitT = rayQueryGetIntersectionTEXT(rq, true);
    hit.customIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
    hit.primIndex = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    hit.bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    hit.layer = (hit.customIndex < RT_MAX_META_SLOTS)
            ? (sectionMeta[hit.customIndex].addrAndMeta.w & 3u)
            : 3u;

    vec3 outN = -normalize(dir);
#if defined(HYBRID_RT_POSITION_FETCH) && HYBRID_RT_POSITION_FETCH
    vec3 triPos[3];
    rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, triPos);
    vec3 geoN = cross(triPos[1] - triPos[0], triPos[2] - triPos[0]);
    float geoLen = length(geoN);
    if (geoLen > 1e-6) {
        geoN /= geoLen;
        outN = (dot(geoN, dir) > 0.0) ? -geoN : geoN;
    }
#else
    if (hit.customIndex < RT_MAX_META_SLOTS) {
        RtSectionVertexMeta meta = sectionMeta[hit.customIndex];
        if ((meta.addrAndMeta.x | meta.addrAndMeta.y) != 0u) {
            RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
            uint v0 = meta.addrAndMeta.z + (hit.primIndex >> 1u) * 4u;
            uint packedAttr = vbuf.words[v0 * 5u + 4u];
            vec3 n = unpackSnorm4x8(packedAttr).xyz;
            float nLen = length(n);
            if (nLen > 1e-4) {
                n /= nLen;
                outN = (dot(n, dir) > 0.0) ? -n : n;
            }
        }
    }
#endif
    hit.normal = outN;
    return true;
}

// Fetch linear albedo, emission level [0..1], and material ID from COMPRESSED_TERRAIN_HYBRID (20 B/vert) via BDA.
bool rtSampleDistantSurface(
    RtHitInfo hit,
    sampler2D blockAtlas,
    float mipLod,
    out vec3 outAlbedoLinear,
    out float outEmitNorm,
    out uint outMatId
) {
    outAlbedoLinear = vec3(0.0);
    outEmitNorm = 0.0;
    outMatId = 1u;

    if (hit.customIndex >= RT_MAX_META_SLOTS) {
        return false;
    }
    RtSectionVertexMeta meta = sectionMeta[hit.customIndex];
    if ((meta.addrAndMeta.x | meta.addrAndMeta.y) == 0u) {
        return false;
    }

    vec2 uv = rtInterpolateVertexUv(meta, hit.primIndex, hit.bary);

    RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
    uint i0 = meta.addrAndMeta.z + (hit.primIndex >> 1u) * 4u;
    vec3 vtxCol = unpackUnorm4x8(vbuf.words[i0 * 5u + 3u]).rgb;
    uint packedAttr = vbuf.words[i0 * 5u + 4u];
    outMatId = (packedAttr >> 24u) & 0xFu;
    outEmitNorm = (outMatId == 15u) ? 0.0 : float((packedAttr >> 28u) & 0xFu) * (1.0 / 15.0);

    vec3 texCol = textureLod(blockAtlas, uv, mipLod).rgb;
    outAlbedoLinear = pow(max(texCol * vtxCol, vec3(0.0)), vec3(2.2));
    return true;
}

bool rtSampleDistantSurface(
    RtHitInfo hit,
    sampler2D blockAtlas,
    out vec3 outAlbedoLinear,
    out float outEmitNorm,
    out uint outMatId
) {
    return rtSampleDistantSurface(hit, blockAtlas, 3.0, outAlbedoLinear, outEmitNorm, outMatId);
}

#endif // defined(HYBRID_USE_RT) && HYBRID_USE_RT

#endif // HYBRID_RT_HIT_FETCH_GLSL
