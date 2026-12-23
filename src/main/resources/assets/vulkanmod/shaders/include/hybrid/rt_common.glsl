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
const uint RT_FLAG_FULL_SUN          = 16u;
const uint RT_FLAG_SHARC_ACTIVE      = 32u;

#if defined(HYBRID_USE_RT) && HYBRID_USE_RT

// Pure opaque any-hit query: zero candidate loop, terminates on first hit in RT cores.
bool rtIsOccludedOpaque(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask
) {
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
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
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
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

// Clip ray tMax to just outside the target emitter's voxel AABB so emissive geometry
// never self-occludes rays terminating at its light center.
float rtClipTMaxToTargetVoxel(vec3 originWin, vec3 rayDir, vec3 lightPosWin, float currentTMax) {
    vec3 bmin = floor(lightPosWin);
    vec3 bmax = bmin + vec3(1.0);
    vec3 t0, t1;

    if (abs(rayDir.x) > 1e-6) {
        float invX = 1.0 / rayDir.x;
        float ta = (bmin.x - originWin.x) * invX;
        float tb = (bmax.x - originWin.x) * invX;
        t0.x = min(ta, tb);
        t1.x = max(ta, tb);
    } else {
        if (originWin.x < bmin.x || originWin.x > bmax.x) {
            return currentTMax;
        }
        t0.x = -1e30;
        t1.x = 1e30;
    }

    if (abs(rayDir.y) > 1e-6) {
        float invY = 1.0 / rayDir.y;
        float ta = (bmin.y - originWin.y) * invY;
        float tb = (bmax.y - originWin.y) * invY;
        t0.y = min(ta, tb);
        t1.y = max(ta, tb);
    } else {
        if (originWin.y < bmin.y || originWin.y > bmax.y) {
            return currentTMax;
        }
        t0.y = -1e30;
        t1.y = 1e30;
    }

    if (abs(rayDir.z) > 1e-6) {
        float invZ = 1.0 / rayDir.z;
        float ta = (bmin.z - originWin.z) * invZ;
        float tb = (bmax.z - originWin.z) * invZ;
        t0.z = min(ta, tb);
        t1.z = max(ta, tb);
    } else {
        if (originWin.z < bmin.z || originWin.z > bmax.z) {
            return currentTMax;
        }
        t0.z = -1e30;
        t1.z = 1e30;
    }

    float tEnter = max(t0.x, max(t0.y, t0.z));
    float tExit = min(t1.x, min(t1.y, t1.z));
    if (tExit < max(tEnter, 0.0)) {
        return currentTMax;
    }
    if (tEnter <= 0.0) {
        return 0.0;
    }
    return min(currentTMax, max(tEnter - 0.005, 0.0));
}

// Classify RT_MASK_LEAVES hits against voxelOccupancy so solid cutouts (grass_block, doors,
// trapdoors, hoppers, mangrove_roots, etc.) hard-block while foliage attenuates and glass tints.
vec3 rtEvalCutoutTransmittance(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    if (!(tMax > max(tMin, 1e-4))) {
        return vec3(1.0);
    }
    vec3 originWin = (originTlas - tlasCamOffset) + voxelCamOffset;
    float tCur = tMin;
    vec3 transmittance = vec3(1.0);

    for (int iter = 0; iter < 8; ++iter) {
        float hitT;
        if (!rtTraceClosestOpaque(originTlas, dir, tCur, tMax, RT_MASK_LEAVES, hitT)) {
            break;
        }
        vec3 hitWin = originWin + dir * (hitT + 0.001);
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            ivec3 vCoord = ivec3(floor(hitWin));
            ivec3 tc = (vCoord + voxelOriginMod) & 127;
            uint occ = texelFetch(voxelOccupancy, tc, 0).r;
            uint vtype = occ >> 28u;
            if (vtype == 1u || vtype == 4u || vtype == 5u || vtype == 8u) {
                return vec3(0.0);
            }
            if (vtype == 0u) {
                vec3 backWin = originWin + dir * max(hitT - 0.001, tCur);
                if (all(greaterThanEqual(backWin, vec3(0.0))) && all(lessThan(backWin, vec3(128.0)))) {
                    uint backType = texelFetch(voxelOccupancy, (ivec3(floor(backWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (backType == 1u || backType == 4u || backType == 5u || backType == 8u) {
                        return vec3(0.0);
                    }
                }
                tCur = hitT + 0.004;
            } else {
                if (vtype == 2u) {
                    transmittance *= 0.45;
                    if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 0.04) {
                        return vec3(0.0);
                    }
                } else if (vtype == 7u) {
                    vec3 glassCol = texelFetch(voxelAlbedoEmit, tc, 0).rgb;
                    transmittance *= mix(vec3(1.0), glassCol, 0.82);
                    if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 0.04) {
                        return vec3(0.0);
                    }
                }
                vec3 nextPlane = vec3(vCoord) + vec3(greaterThanEqual(dir, vec3(0.0)));
                float tx = (abs(dir.x) > 1e-6) ? ((nextPlane.x - hitWin.x) / dir.x) : 1e6;
                float ty = (abs(dir.y) > 1e-6) ? ((nextPlane.y - hitWin.y) / dir.y) : 1e6;
                float tz = (abs(dir.z) > 1e-6) ? ((nextPlane.z - hitWin.z) / dir.z) : 1e6;
                float tExit = max(min(tx, min(ty, tz)), 0.0);
                float tStepPast = hitT + 0.001 + tExit + 0.001;
                if (tStepPast >= tMax) {
                    break;
                }
                vec3 nextWin = originWin + dir * tStepPast;
                if (all(greaterThanEqual(nextWin, vec3(0.0))) && all(lessThan(nextWin, vec3(128.0)))) {
                    uint nextType = texelFetch(voxelOccupancy, (ivec3(floor(nextWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (nextType == 1u || nextType == 4u) {
                        return vec3(0.0);
                    } else if (nextType == 0u) {
                        tCur = tStepPast;
                    } else {
                        tCur = hitT + 0.001 + max(tExit - 0.002, 0.001);
                    }
                } else {
                    tCur = tStepPast;
                }
            }
        } else {
            return vec3(0.0);
        }
        if (tCur >= tMax) {
            break;
        }
    }

    return transmittance;
}

// Fast binary occlusion check against solidMask plus opaque cutout vtypes in RT_MASK_LEAVES.
bool rtIsSolidOrOpaqueCutoutOccluded(
    usampler3D voxelOccupancy,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint solidMask,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    if (rtIsOccludedOpaque(originTlas, dir, tMin, tMax, solidMask)) {
        return true;
    }
    if (!(tMax > max(tMin, 1e-4))) {
        return false;
    }
    vec3 originWin = (originTlas - tlasCamOffset) + voxelCamOffset;
    float tCur = tMin;

    for (int iter = 0; iter < 6; ++iter) {
        float hitT;
        if (!rtTraceClosestOpaque(originTlas, dir, tCur, tMax, RT_MASK_LEAVES, hitT)) {
            break;
        }
        vec3 hitWin = originWin + dir * (hitT + 0.001);
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            ivec3 vCoord = ivec3(floor(hitWin));
            uint occ = texelFetch(voxelOccupancy, (vCoord + voxelOriginMod) & 127, 0).r;
            uint vtype = occ >> 28u;
            if (vtype == 1u || vtype == 4u || vtype == 5u || vtype == 8u) {
                return true;
            }
            if (vtype == 0u) {
                vec3 backWin = originWin + dir * max(hitT - 0.001, tCur);
                if (all(greaterThanEqual(backWin, vec3(0.0))) && all(lessThan(backWin, vec3(128.0)))) {
                    uint backType = texelFetch(voxelOccupancy, (ivec3(floor(backWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (backType == 1u || backType == 4u || backType == 5u || backType == 8u) {
                        return true;
                    }
                }
                tCur = hitT + 0.004;
            } else {
                vec3 nextPlane = vec3(vCoord) + vec3(greaterThanEqual(dir, vec3(0.0)));
                float tx = (abs(dir.x) > 1e-6) ? ((nextPlane.x - hitWin.x) / dir.x) : 1e6;
                float ty = (abs(dir.y) > 1e-6) ? ((nextPlane.y - hitWin.y) / dir.y) : 1e6;
                float tz = (abs(dir.z) > 1e-6) ? ((nextPlane.z - hitWin.z) / dir.z) : 1e6;
                float tExit = max(min(tx, min(ty, tz)), 0.0);
                float tStepPast = hitT + 0.001 + tExit + 0.001;
                if (tStepPast >= tMax) {
                    break;
                }
                vec3 nextWin = originWin + dir * tStepPast;
                if (all(greaterThanEqual(nextWin, vec3(0.0))) && all(lessThan(nextWin, vec3(128.0)))) {
                    uint nextType = texelFetch(voxelOccupancy, (ivec3(floor(nextWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (nextType == 1u || nextType == 4u) {
                        return true;
                    } else if (nextType == 0u) {
                        tCur = tStepPast;
                    } else {
                        tCur = hitT + 0.001 + max(tExit - 0.002, 0.001);
                    }
                } else {
                    tCur = tStepPast;
                }
            }
        } else {
            return true;
        }
        if (tCur >= tMax) {
            break;
        }
    }

    return false;
}

// Turing-friendly 3-stage visibility query matching voxel DDA attenuation semantics:
//   Stage 1: Opaque solid/entity early-out (terminate-on-first-hit).
//   Stage 2: Cutout classification via voxelOccupancy (solid cutouts block, leaves * 0.45, glass tints).
//   Stage 3: Optional colored glass tint via voxelAlbedoEmit when RT_FLAG_HAS_COLORED_GLASS is set.
vec3 rtTraceVisibilityTuring(
    usampler3D voxelOccupancy,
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
    if (!(tMax > max(tMin, 1e-4))) {
        return vec3(1.0);
    }
    if (rtIsOccludedOpaque(originTlas, dir, tMin, tMax, RT_MASK_SOLID | RT_MASK_ENTITY)) {
        return vec3(0.0);
    }

    vec3 transmittance = rtEvalCutoutTransmittance(
        voxelOccupancy, voxelAlbedoEmit, originTlas, dir, tMin, tMax,
        voxelCamOffset, tlasCamOffset, voxelOriginMod);
    if (max(transmittance.r, max(transmittance.g, transmittance.b)) <= 0.0) {
        return vec3(0.0);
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

// Single closest-hit stained-glass tint lookup along the sun ray (replaces ColoredShadowMap in RT modes).
vec3 rtEvalGlassSunTint(
    sampler3D voxelAlbedoEmit,
    vec3 origTlas,
    vec3 sunDir,
    float tMin,
    float tMax,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    float glassT;
    if (rtTraceClosestOpaque(origTlas, sunDir, tMin, tMax, RT_MASK_GLASS, glassT)) {
        vec3 hitWin = (origTlas - tlasCamOffset) + sunDir * glassT + voxelCamOffset;
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            vec3 glassCol = texelFetch(
                voxelAlbedoEmit,
                (ivec3(floor(hitWin)) + voxelOriginMod) & 127,
                0
            ).rgb;
            return mix(vec3(1.0), glassCol, 0.85);
        }
    }
    return vec3(1.0);
}

// Turing-friendly 3-stage sun shadow query (replaces far CSM and ColoredShadowMap; full sun replaces near CSM too).
//   Stage 1: Opaque solid/entity early-out (terminate-on-first-hit).
//   Stage 2: Cutout classification via voxelOccupancy (solid cutouts block, leaves * 0.45, glass tints).
//   Stage 3: Optional colored glass tint via voxelAlbedoEmit when RT_FLAG_HAS_COLORED_GLASS is set.
float rtEvalSunShadowTuring(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 origTlas,
    vec3 sunDir,
    float tMin,
    float tMax,
    uint rtFlags,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    out vec3 outColorTint
) {
    outColorTint = vec3(1.0);
    if (rtIsOccludedOpaque(origTlas, sunDir, tMin, tMax, RT_MASK_SOLID | RT_MASK_ENTITY)) {
        return 0.0;
    }

    vec3 cutoutVis = rtEvalCutoutTransmittance(
        voxelOccupancy, voxelAlbedoEmit, origTlas, sunDir, tMin, tMax,
        voxelCamOffset, tlasCamOffset, voxelOriginMod);
    float vis = max(cutoutVis.r, max(cutoutVis.g, cutoutVis.b));
    if (vis <= 0.0) {
        return 0.0;
    }
    outColorTint *= cutoutVis / vis;

    if ((rtFlags & RT_FLAG_HAS_COLORED_GLASS) != 0u) {
        outColorTint *= rtEvalGlassSunTint(
            voxelAlbedoEmit, origTlas, sunDir, tMin, tMax,
            voxelCamOffset, tlasCamOffset, voxelOriginMod);
    }

    return vis;
}

#endif // defined(HYBRID_USE_RT) && HYBRID_USE_RT

#endif // HYBRID_RT_COMMON_GLSL