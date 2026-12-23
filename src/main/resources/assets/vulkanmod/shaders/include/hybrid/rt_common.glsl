#ifndef HYBRID_RT_COMMON_GLSL
#define HYBRID_RT_COMMON_GLSL

// NOTE: Shaders that compile with HYBRID_USE_RT=1 MUST enable GL_EXT_ray_query and
// declare global `uniform accelerationStructureEXT tlas;` BEFORE including this header
// so we never pass accelerationStructureEXT as a function parameter (avoids a known
// glslang/shaderc SPIR-V pointer-type mismatch validation error).

// Instance culling masks (shared between RT=0 and RT=1 builds).
const uint RT_MASK_SOLID  = 0x01u;
const uint RT_MASK_LEAVES = 0x02u;
const uint RT_MASK_GLASS  = 0x04u;
const uint RT_MASK_ENTITY = 0x08u;

// Runtime feature/status flags packed into tlasCamOffset.w / TranslucentTlasOffset4.w.
const uint RT_FLAG_ACTIVE            = 1u;
const uint RT_FLAG_POSITION_FETCH    = 2u;
const uint RT_FLAG_HAS_COLORED_GLASS = 4u;
const uint RT_FLAG_USE_OMM           = 8u;

#if defined(HYBRID_USE_RT) && HYBRID_USE_RT

// Pure opaque any-hit query: zero candidate loop, terminates on first hit in RT cores.
bool rtIsOccludedOpaque(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask
) {
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || tMax <= max(tMin, 1e-4)) {
        return false;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
        mask, originTlas, tMin, dir, tMax
    );
    while (rayQueryProceedEXT(rq)) {}
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// Pure opaque closest-hit query: empty proceed loop compiles to fixed-function RT core traversal.
bool rtTraceClosestOpaque(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask,
    out float hitT
) {
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || tMax <= max(tMin, 1e-4)) {
        hitT = tMax;
        return false;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsOpaqueEXT,
        mask, originTlas, tMin, dir, tMax
    );
    while (rayQueryProceedEXT(rq)) {}
    if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
        hitT = rayQueryGetIntersectionTEXT(rq, true);
        return true;
    }
    hitT = tMax;
    return false;
}

// Turing-friendly 3-stage visibility query matching voxel DDA attenuation semantics:
//   Stage 1: Opaque solid/entity early-out (terminate-on-first-hit).
//   Stage 2: Up to two opaque leaf hits (* 0.45 each, matching vtype == 2).
//   Stage 3: Optional colored glass tint via voxelAlbedoEmit when RT_FLAG_HAS_COLORED_GLASS is set.
vec3 rtTraceVisibilityTuring(
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint rtFlags,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    if (rtIsOccludedOpaque(originTlas, dir, tMin, tMax, RT_MASK_SOLID | RT_MASK_ENTITY)) {
        return vec3(0.0);
    }

    vec3 transmittance = vec3(1.0);
    float leafT;
    if (rtTraceClosestOpaque(originTlas, dir, tMin, tMax, RT_MASK_LEAVES, leafT)) {
        transmittance *= 0.45;
        if (leafT + 0.35 < tMax
            && rtIsOccludedOpaque(originTlas, dir, leafT + 0.35, tMax, RT_MASK_LEAVES)) {
            transmittance *= 0.45;
        }
    }

    if ((rtFlags & RT_FLAG_HAS_COLORED_GLASS) != 0u) {
        float glassT;
        if (rtTraceClosestOpaque(originTlas, dir, tMin, tMax, RT_MASK_GLASS, glassT)) {
            vec3 hitCamRel = (originTlas - tlasCamOffset) + dir * glassT;
            vec3 hitWin = hitCamRel + voxelCamOffset;
            if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
                vec3 glassCol = texelFetch(
                    voxelAlbedoEmit,
                    (ivec3(floor(hitWin)) + voxelOriginMod) & 127,
                    0
                ).rgb;
                transmittance *= mix(vec3(1.0), glassCol, 0.82);
            }
        }
    }

    return transmittance;
}

#endif // defined(HYBRID_USE_RT) && HYBRID_USE_RT

#endif // HYBRID_RT_COMMON_GLSL