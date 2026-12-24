#version 460
#extension GL_GOOGLE_include_directive : enable
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#if defined(HYBRID_RT_POSITION_FETCH) && HYBRID_RT_POSITION_FETCH
#extension GL_EXT_ray_tracing_position_fetch : require
#endif
layout (binding = 17) uniform accelerationStructureEXT tlas;
#define RT_META_BINDING 18
#endif

#include "hybrid/rt_common.glsl"
#include "hybrid/rt_hit_fetch.glsl"
#include "hybrid/common.glsl"
#include "hybrid/voxel_geom.glsl"
#include "hybrid/light_common.glsl"
#include "hybrid/atmosphere.glsl"
#include "hybrid/atmosphere_physical.glsl"
#include "hybrid/clouds_common.glsl"
#include "hybrid/translucent_water_waves.glsl"
#include "hybrid/translucent_water_optics.glsl"
#define RAIN_RIPPLE_READ_BINDING 19
#include "hybrid/rain_ripples.glsl"

struct EmissiveLight {
    vec4 posAndRadius;
    vec4 colorAndPower;
};

layout (binding = 0) uniform TranslucentUB {
    mat4 MVP;
    mat4 ShadowVP;
    mat4 InvCurrMVP;
    vec4 SunColorAndElev;
    vec4 TranslucentSunDir4;    // xyz = sunDir, w = isUnderwater
    vec4 TranslucentCamTime4;   // xyz = mod1024 camPos, w = timeSec
    vec4 TranslucentRenderSize4;// xy = renderSize, z = hasColoredShadow, w = eyeSkyLight
    vec4 VoxelCamOffset;
    vec4 VoxelOriginMod;
    vec4 LightGridCamOffset;
    vec4 LightGridOriginInfo;
    mat4 ModelViewMat;
    vec4 TranslucentEnvFog4;    // rgb = envFogColor (sRGB), w = nightVisionScale
    vec4 TranslucentEnvMeta4;   // x = dimMode (0=OW,1=Nether,2=End), y = fogMode, z = hasSkyLight, w = renderDistBlocks
    vec4 TranslucentBlockFog4;  // xyz = blockFogAnchor, w = calibration (0 when inactive)
    vec4 TranslucentTlasOffset4;// xyz = tlasCamOffset, w = float(rtFlags)
    vec4 TranslucentRainRipple4;// x = rainLevel, y = rippleGridActive, zw = visualSunDir.xz
    mat4 CloudShadowVP;
    vec4 CloudShadowBounds;     // x = originX, y = originZ, z = halfExtent, w = active
};

layout (binding = 3) uniform sampler2D Sampler0;
layout (binding = 4) uniform sampler2D HdrOpaqueBg;
layout (binding = 5) uniform sampler2D GDepth;
layout (binding = 6) uniform sampler2D ShadowMap;
layout (binding = 7) uniform sampler2D ColoredShadowMap;
layout (binding = 8) uniform sampler3D InIrc;
layout (binding = 11) uniform sampler3D FroxelAccum;
layout (binding = 12) uniform sampler2D SkyViewLUT;
layout (binding = 13) uniform usampler3D VoxelOccupancy;
layout (binding = 14) uniform sampler2D BlockFogHalf;
layout (binding = 15) uniform sampler3D VoxelAlbedoEmit;
layout (binding = 16) uniform sampler3D BlockFogVolume;
layout (binding = 20) uniform sampler2D SkyCloudEnvLUT;
layout (binding = 21) uniform sampler3D AerialPerspectiveLUT;
layout (binding = 22) uniform sampler2D BeerShadowMap;

layout (binding = 9, std430) readonly buffer EmissiveLightsBuf {
    EmissiveLight lights[];
};

layout (binding = 10, std430) readonly buffer LightGridBuf {
    uint cells[];
};

layout (location = 0) in vec4 vertexColor;
layout (location = 1) in vec2 texCoord0;
layout (location = 2) in vec3 worldNormal;
layout (location = 3) in vec3 camRelPos;
layout (location = 4) in flat uint materialAttr;
layout (location = 5) in float skyLightNorm;
layout (location = 6) in flat float fadeFactor;

layout (location = 0, index = 0) out vec4 outHdrAdd;
layout (location = 0, index = 1) out vec4 outHdrMul;

const uint MAT_WATER = 3u;
const uint MAT_EMISSIVE = 4u;
const uint MAT_STAINED_GLASS = 6u;
const uint MAT_TRANSLUCENT_GEL = 7u;
const uint MAT_SLIME = 9u;
const uint MAT_HONEY = 10u;

const float HDR_CLAMP_MAX = 60000.0;

vec3 getEnvFogLinear() {
    return pow(clamp(TranslucentEnvFog4.rgb, vec3(0.0), vec3(1.0)), vec3(2.2));
}

bool isVoxelWater(vec3 posCamRel, bool fallbackUnderwater) {
    vec3 p = posCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        return fallbackUnderwater;
    }
    ivec3 tc = (ivec3(floor(p)) + ivec3(VoxelOriginMod.xyz)) & 127;
    return isVoxelWaterOcc(texelFetch(VoxelOccupancy, tc, 0).r);
}

#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
vec3 sampleIrcAir(vec3 posCamRel, vec3 N);
#endif

// 24-step 3D voxel DDA reflection fallback when SSR misses; skips startVoxel unconditionally
// to prevent self-hits on waterlogged partial blocks (vtype 5/6/8).
vec3 traceWaterVoxelRefl(vec3 originCamRel, vec3 R, float dayFactor, float skyLight, out float voxelSkyVis) {
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        float origDist = length(originCamRel);
        vec3 toCam = -originCamRel / max(origDist, 1e-4);
        vec3 rtOrigCamRel = originCamRel + toCam * 0.015;
        vec3 originTlas = rtOrigCamRel + TranslucentTlasOffset4.xyz;
        RtHitInfo hit;
        if (rtTraceDetailedOpaque(originTlas, R, 0.005, 192.0,
                RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY, hit)) {
            voxelSkyVis = 0.0;
            vec3 hitCamRel = rtOrigCamRel + R * hit.hitT;
            vec3 hitWin = hitCamRel + VoxelCamOffset.xyz;
            float amb = 0.055 * mix(0.12, 1.0, dayFactor) * smoothstep(0.0, 0.45, skyLight) + 0.008;
            if (all(greaterThanEqual(hitWin, vec3(0.5))) && all(lessThan(hitWin, vec3(127.5)))) {
                vec3 sampleBlockWin = clamp(hitWin - hit.normal * 0.08, vec3(0.0), vec3(127.999));
                ivec3 tc = (ivec3(floor(sampleBlockWin)) + ivec3(VoxelOriginMod.xyz)) & 127;
                vec4 ae = texelFetch(VoxelAlbedoEmit, tc, 0);
                vec3 irc = sampleIrcAir(hitCamRel, hit.normal);
                return ae.rgb * (amb + irc * 0.85) + ae.rgb * (ae.a * 1.4);
            }
            // Distant off-screen terrain (> +-64m): fetch atlas color & emission via BDA metadata table.
            vec3 distAlb = vec3(0.28, 0.34, 0.42);
            float distEmit = 0.0;
            uint distMatId = 1u;
            rtSampleDistantSurface(hit, Sampler0, distAlb, distEmit, distMatId);
            vec3 distSun = vec3(0.0);
            if (TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.15) {
                vec3 sunDir = normalize(TranslucentSunDir4.xyz);
                float ndotl = (hit.layer == 1u)
                    ? (max(dot(hit.normal, sunDir), 0.0) * 0.80 + max(-dot(hit.normal, sunDir), 0.0) * 0.18)
                    : max(dot(hit.normal, sunDir), 0.0);
                if (ndotl > 0.0 && !rtIsOccludedOpaque(originTlas + R * hit.hitT + hit.normal * 0.10,
                        sunDir, 0.01, 192.0, RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY)) {
                    distSun = SunColorAndElev.rgb * (ndotl * 0.45);
                }
            }
            return distAlb * (amb + distSun) + distAlb * (distEmit * 1.4);
        }
        voxelSkyVis = 1.0;
        return vec3(0.0);
    }
#endif
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    vec3 p = originCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        voxelSkyVis = 1.0;
        return vec3(0.0);
    }
    ivec3 voxel, stepDir;
    vec3 tMax, tDelta;
    initWaterDda(p, R, voxel, stepDir, tMax, tDelta);
    ivec3 startVoxel = voxel;

    for (int i = 0; i < 24; ++i) {
        if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(128)))) {
            break;
        }
        if (voxel != startVoxel) {
            ivec3 tc = (voxel + originMod) & 127;
            uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
            if (occ != 0u) {
                uint vtype = occ >> 28u;
                if (vtype != 3u && vtype != 7u) {
                    vec4 ae = texelFetch(VoxelAlbedoEmit, tc, 0);
                    voxelSkyVis = 0.0;
                    return ae.rgb * (0.045 * mix(0.12, 1.0, dayFactor) * smoothstep(0.0, 0.45, skyLight) + 0.006)
                            + ae.rgb * (ae.a * 1.4);
                }
            }
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) { voxel.x += stepDir.x; tMax.x += tDelta.x; }
        else if (tMax.y <= tMax.z) { voxel.y += stepDir.y; tMax.y += tDelta.y; }
        else { voxel.z += stepDir.z; tMax.z += tDelta.z; }
    }
    voxelSkyVis = 1.0;
    return vec3(0.0);
}

// Fast 28-step 3D voxel DDA visibility check for water LightGrid specular glints.
float traceWaterVoxelVis(vec3 startCamRel, vec3 targetCamRel) {
    vec3 delta = targetCamRel - startCamRel;
    float totalDist = length(delta);
    if (totalDist <= 0.2) return 1.0;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        float origDist = length(startCamRel);
        vec3 toCam = -startCamRel / max(origDist, 1e-4);
        vec3 rtOrigCamRel = startCamRel + toCam * 0.015;
        vec3 rayDelta = targetCamRel - rtOrigCamRel;
        float rayDist = length(rayDelta);
        if (rayDist <= 0.15) return 1.0;
        vec3 dir = rayDelta / rayDist;
        vec3 originWin = rtOrigCamRel + VoxelCamOffset.xyz;
        vec3 targetWin = targetCamRel + VoxelCamOffset.xyz;
        float tMax = rtClipTMaxToTargetVoxel(originWin, dir, targetWin, rayDist - 0.05);
        if (tMax <= 0.002) return 1.0;
        vec3 originTlas = rtOrigCamRel + TranslucentTlasOffset4.xyz;
        vec3 vis3 = rtTraceVisibilityTuring(
            VoxelOccupancy, VoxelAlbedoEmit, originTlas, dir, 0.002, tMax,
            rtFlags & ~RT_FLAG_HAS_COLORED_GLASS,
            VoxelCamOffset.xyz, TranslucentTlasOffset4.xyz, ivec3(VoxelOriginMod.xyz));
        return max(vis3.r, max(vis3.g, vis3.b));
    }
#endif
    vec3 p = startCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) return 1.0;

    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    ivec3 voxel, stepDir;
    vec3 tMax, tDelta;
    initWaterDda(p, delta / totalDist, voxel, stepDir, tMax, tDelta);
    ivec3 startVoxel = voxel;
    ivec3 targetVoxel = ivec3(floor(targetCamRel + VoxelCamOffset.xyz));
    float targetDist = totalDist - 0.1;
    float vis = 1.0;
    float t = 0.0;

    for (int i = 0; i < 28; ++i) {
        if (voxel == targetVoxel || t >= targetDist) return vis;
        if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(128)))) return vis;
        if (voxel != startVoxel) {
            ivec3 tc = (voxel + originMod) & 127;
            uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
            if (occ != 0u) {
                uint vtype = occ >> 28u;
                if (vtype == 2u) {
                    vis *= 0.45;
                    if (vis < 0.05) return 0.0;
                } else if (vtype != 3u && vtype != 6u && vtype != 7u) {
                    return 0.0;
                }
            }
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) { t = tMax.x; voxel.x += stepDir.x; tMax.x += tDelta.x; }
        else if (tMax.y <= tMax.z) { t = tMax.y; voxel.y += stepDir.y; tMax.y += tDelta.y; }
        else { t = tMax.z; voxel.z += stepDir.z; tMax.z += tDelta.z; }
    }
    return vis;
}

// 6-step voxel water-thickness probe for vertical waterfall columns (uses water bit 0).
float probeWaterfallThickness(vec3 posCamRel, vec3 V) {
    float thick = 0.0;
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    for (int k = 0; k < 6; ++k) {
        vec3 sp = posCamRel - V * (0.35 + float(k)) + VoxelCamOffset.xyz;
        if (any(lessThan(sp, vec3(0.0))) || any(greaterThanEqual(sp, vec3(128.0)))) { thick += 0.8; break; }
        if (isVoxelWaterOcc(texelFetch(VoxelOccupancy, (ivec3(floor(sp)) + originMod) & 127, 0).r)) thick += 1.0;
        else break;
    }
    return max(thick, 0.45);
}

float evalSunShadow(vec3 posCamRel, vec3 N, float skyLight, out vec3 colorTint) {
    colorTint = vec3(1.0);
    if (TranslucentEnvMeta4.z < 0.5) return 0.0;
    if (skyLight <= 0.01) return 0.0;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & RT_FLAG_FULL_SUN) != 0u) {
        return rtEvalSunShadowTuring(
            VoxelOccupancy,
            VoxelAlbedoEmit,
            posCamRel + N * 0.04 + TranslucentTlasOffset4.xyz,
            normalize(TranslucentSunDir4.xyz),
            0.002, 256.0, rtFlags,
            VoxelCamOffset.xyz, TranslucentTlasOffset4.xyz, ivec3(VoxelOriginMod.xyz), colorTint);
    }
#endif
    float fallback = (skyLight <= 0.01) ? 0.0 : smoothstep(0.08, 0.65, skyLight);
    vec4 sc = ShadowVP * vec4(posCamRel + N * 0.05, 1.0);
    vec3 ndc = sc.xyz / sc.w;
    float edgeDist = max(abs(ndc.x), abs(ndc.y));
    if (edgeDist >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) return fallback;

    vec2 texSize = vec2(max(textureSize(ShadowMap, 0), ivec2(1)));
    vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    vec2 fCoord = suv * texSize - 0.5;
    ivec2 basePx = ivec2(floor(fCoord));
    vec2 frac = fCoord - vec2(basePx);
    ivec2 maxPx = ivec2(texSize) - ivec2(1);
    float refZ = ndc.z - 0.00065;
    float m00 = texelFetch(ShadowMap, clamp(basePx, ivec2(0), maxPx), 0).r;
    float m10 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 0), ivec2(0), maxPx), 0).r;
    float m01 = texelFetch(ShadowMap, clamp(basePx + ivec2(0, 1), ivec2(0), maxPx), 0).r;
    float m11 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 1), ivec2(0), maxPx), 0).r;
    if (max(max(m00, m10), max(m01, m11)) >= 0.99999 && skyLight < 0.15) return smoothstep(0.05, 0.45, skyLight);
    float vis = mix(
        mix((refZ <= m00) ? 1.0 : 0.0, (refZ <= m10) ? 1.0 : 0.0, frac.x),
        mix((refZ <= m01) ? 1.0 : 0.0, (refZ <= m11) ? 1.0 : 0.0, frac.x),
        frac.y
    );
    vis = mix(vis, fallback, smoothstep(0.90, 1.0, max(edgeDist, ndc.z)));
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        if (vis > 0.01 && (rtFlags & RT_FLAG_HAS_COLORED_GLASS) != 0u) {
            colorTint = rtEvalGlassSunTint(
                VoxelAlbedoEmit,
                posCamRel + N * 0.04 + TranslucentTlasOffset4.xyz,
                normalize(TranslucentSunDir4.xyz),
                0.002, 256.0,
                VoxelCamOffset.xyz, TranslucentTlasOffset4.xyz, ivec3(VoxelOriginMod.xyz));
        }
    } else
#endif
    if (TranslucentRenderSize4.z > 0.5 && vis > 0.01) colorTint = texture(ColoredShadowMap, suv).rgb;
    return vis;
}

uint getLightGridCellBase(vec3 posCamRel, out int totalLights, out uint count) {
    totalLights = int(LightGridOriginInfo.w + 0.5);
    count = 0u;
    if (totalLights <= 0) return 0u;
    ivec3 relCell = ivec3(floor((posCamRel + LightGridCamOffset.xyz) * 0.5));
    if (any(lessThan(relCell, ivec3(0))) || any(greaterThanEqual(relCell, ivec3(64, 32, 64)))) return 0u;
    ivec3 originCell = ivec3(LightGridOriginInfo.xyz);
    uint cellFlat = (uint((originCell.y + relCell.y) & 31) * 64u + uint((originCell.z + relCell.z) & 63)) * 64u
            + uint((originCell.x + relCell.x) & 63);
    uint cellBase = cellFlat * 16u;
    count = min(cells[cellBase], 15u);
    return cellBase;
}

vec3 evalLightGrid(vec3 posCamRel, vec3 N, bool wrapDiffuse) {
    int totalLights;
    uint count;
    uint cellBase = getLightGridCellBase(posCamRel, totalLights, count);
    if (count == 0u) return vec3(0.0);
    vec3 accum = vec3(0.0);
    uint checks = min(count, 4u);
    for (uint i = 0u; i < checks; ++i) {
        uint lightIdx = cells[cellBase + 1u + ((count <= 4u) ? i : ((i * 3u) % count))];
        if (int(lightIdx) >= totalLights) continue;
        EmissiveLight l = lights[lightIdx];
        vec3 toL = (l.posAndRadius.xyz - LightGridCamOffset.xyz) - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) continue;
        float dist = sqrt(max(dist2, 0.25));
        vec3 L = toL / dist;
        float rawNdotL = dot(N, L);
        float ndotl = wrapDiffuse ? clamp((rawNdotL + 0.35) / 1.35, 0.0, 1.0) : max(rawNdotL, 0.0);
        if (ndotl <= 0.0) continue;
        float dirW = evalDirectionalEmitterWeight(l.posAndRadius.xyz, -L);
        if (dirW <= 0.001) continue;
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float win = clamp(1.0 - r4, 0.0, 1.0);
        accum += l.colorAndPower.rgb * (l.colorAndPower.w * 0.28 * ndotl * win * win * dirW / max(dist2, 0.5));
    }
    return accum * ((count > 4u) ? (float(count) * 0.25) : 1.0);
}

vec3 evalWaterLightGridSpec(vec3 posCamRel, vec3 rawN, vec3 Nw, vec3 V, float ssrAlpha) {
    int totalLights;
    uint count;
    uint cellBase = getLightGridCellBase(posCamRel, totalLights, count);
    if (count == 0u) return vec3(0.0);
    vec3 accum = vec3(0.0);
    uint checks = min(count, 4u);
    for (uint i = 0u; i < checks; ++i) {
        uint lightIdx = cells[cellBase + 1u + ((count <= 4u) ? i : ((i * 3u) % count))];
        if (int(lightIdx) >= totalLights) continue;
        EmissiveLight l = lights[lightIdx];
        vec3 lPosCamRel = l.posAndRadius.xyz - LightGridCamOffset.xyz;
        vec3 toL = lPosCamRel - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) continue;
        float dist = sqrt(max(dist2, 0.25));
        vec3 L = toL / dist;
        if (dot(Nw, L) <= 0.0) continue;
        float dirW = evalDirectionalEmitterWeight(l.posAndRadius.xyz, -L);
        if (dirW <= 0.001) continue;
        float ggx = evalWaterSunGGX(Nw, V, L, 0.065);
        if (ggx <= 0.001) continue;
        float vis = traceWaterVoxelVis(posCamRel + rawN * 0.08, lPosCamRel);
        if (vis <= 0.001) continue;
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float win = clamp(1.0 - r4, 0.0, 1.0);
        accum += l.colorAndPower.rgb * (l.colorAndPower.w * vis * dirW * win * win * min(ggx, 8.0) * 0.065 / (dist2 + 0.65));
    }
    return accum * (((count > 4u) ? (float(count) * 0.25) : 1.0) * (1.0 - ssrAlpha * 0.85));
}

// Return zero outside the 128^3 IRC volume instead of clamping to the boundary (>64m leak fix).
vec3 sampleIrcAir(vec3 posCamRel, vec3 N) {
    vec3 winPos = posCamRel + VoxelCamOffset.xyz + N * 0.65;
    if (any(lessThan(winPos, vec3(0.0))) || any(greaterThanEqual(winPos, vec3(128.0)))) return vec3(0.0);
    vec4 val = texture(InIrc, (winPos + VoxelOriginMod.xyz) / 128.0);
    return (val.a > 0.02) ? (val.rgb / val.a) : vec3(0.0);
}

vec3 evalOpenSkyIrcFallback(float skyLight, int dimMode, vec3 envFogLin) {
    if (dimMode == 1) {
        return getDimBackdrop(1, envFogLin) * 0.30;
    }
    if (dimMode == 2) {
        return getDimBackdrop(2, envFogLin) * 0.25;
    }
    float sg = evalSkyGate(skyLight);
    if (sg <= 0.001) return vec3(0.0);
    float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
    // Matches irc_update.comp open-sky hemisphere average (strictly 0.0 in sealed caves).
    return mix(vec3(0.065, 0.095, 0.175), vec3(0.28, 0.40, 0.62), dayFactor) * (0.55 * sg);
}

// Alpha-blended IRC lookup for non-water translucents (ice/glass/slime/honey):
// eliminates the 1-pixel step-function cliff across 4x4x4 culled IRC brick boundaries.
vec3 sampleIrcAirSmooth(vec3 posCamRel, vec3 N, float skyLight, int dimMode, vec3 envFogLin) {
    vec3 skyAmb = evalOpenSkyIrcFallback(skyLight, dimMode, envFogLin);
    vec3 winPos = posCamRel + VoxelCamOffset.xyz + N * 0.65;
    if (any(lessThan(winPos, vec3(0.0))) || any(greaterThanEqual(winPos, vec3(128.0)))) return skyAmb;
    vec4 val = texture(InIrc, (winPos + VoxelOriginMod.xyz) / 128.0);
    vec3 ircVal = (val.a > 0.02) ? (val.rgb / val.a) : skyAmb;
    return mix(skyAmb, ircVal, smoothstep(0.05, 0.70, val.a));
}

vec4 sampleFroxelFog(vec2 uv, float dist, int froxelZ) {
    float minW = 0.5 / float(froxelZ);
    float fogW = clamp(sqrt(clamp((dist - 0.5) / (320.0 - 0.5), 0.0, 1.0)), minW, 1.0 - minW);
    return texture(FroxelAccum, vec3(uv, fogW));
}

// Lightweight depth-aware 2x2 upsample of BlockFogHalf for non-TIR underwater paths.
vec3 sampleBlockFogHalfDepthAware(vec2 uv, float surfDist) {
    vec2 halfSize = vec2(max(textureSize(BlockFogHalf, 0), ivec2(1)));
    vec2 hp = uv * halfSize - 0.5;
    ivec2 base = ivec2(floor(hp));
    vec2 f = hp - vec2(base);
    ivec2 maxTap = ivec2(halfSize) - ivec2(1);
    float refDist = min(surfDist, 32.0);
    vec3 weightedSum = vec3(0.0);
    float wSum = 0.0;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            vec4 s = texelFetch(BlockFogHalf, clamp(base + ivec2(dx, dy), ivec2(0), maxTap), 0);
            float bl = ((dx == 0) ? (1.0 - f.x) : f.x) * ((dy == 0) ? (1.0 - f.y) : f.y);
            float dw = (s.a + 0.35 >= refDist) ? 1.0 : exp(-(refDist - s.a) * 1.6);
            weightedSum += s.rgb * (bl * dw);
            wSum += bl * dw;
        }
    }
    return (wSum > 1e-4) ? (weightedSum / wSum) : vec3(0.0);
}

// 8-step midpoint march of BlockFogVolume matching block_fog_march.comp per-step water occupancy.
vec3 marchFrontBlockFog(vec3 surfacePos, float surfDist, int dimMode, int fogMode, bool isUnderwater) {
    float calib = TranslucentBlockFog4.w;
    if (calib <= 0.0 || fogMode >= 2 || surfDist <= 0.05) return vec3(0.0);
    const int STEPS = 8;
    const float INV_4PI = 0.0795774715;
    float tEnd = min(surfDist, 32.0);
    float dt = tEnd / float(STEPS);
    vec3 rayDir = surfacePos / max(surfDist, 1e-4);
    vec3 accum = vec3(0.0);
    float transmittance = 1.0;

    for (int i = 0; i < STEPS; ++i) {
        vec3 pos = rayDir * ((float(i) + 0.5) * dt);
        float worldY = TranslucentCamTime4.y + pos.y;
        bool posInWater = (dimMode == 0) ? isVoxelWater(pos, isUnderwater) : isUnderwater;
        float stepCalib = posInWater ? (calib * 0.85) : calib;
        float density = posInWater ? 0.020
                : (dimMode == 1) ? (0.0045 + 0.0035 * exp(-max(worldY - 32.0, 0.0) * 0.022))
                : (dimMode == 2) ? 0.0022
                : (0.00065 + 0.0014 * exp(-max(worldY - 62.0, 0.0) * 0.045));
        vec3 margin = vec3(29.0, 13.5, 29.0) - abs(pos);
        float edgeFade = smoothstep(0.0, 4.0, min(margin.x, min(margin.y, margin.z)));
        if (edgeFade > 0.0) {
            vec3 q = TranslucentBlockFog4.xyz + pos * 2.0;
            vec3 bfUv = vec3(q.x * (1.0 / 128.0), q.y * (1.0 / 64.0), q.z * (1.0 / 128.0));
            accum += transmittance * (texture(BlockFogVolume, bfUv).rgb * edgeFade) * (density * dt * INV_4PI * stepCalib);
        }
        transmittance *= exp(-density * dt);
    }
    return sanitizeRgb(accum, HDR_CLAMP_MAX);
}

vec3 sampleSkyCloudEnv(vec3 dir) {
    return sanitizeRgb(textureLod(SkyCloudEnvLUT, atmoOctEncodeHemi(dir), 0.0).rgb, HDR_CLAMP_MAX);
}

vec3 sampleTranslucentSkyView(vec3 dir) {
    vec2 sXZ = TranslucentRainRipple4.zw;
    vec3 visSun = (dot(sXZ, sXZ) > 1e-6) ? vec3(sXZ.x, 0.0, sXZ.y) : vec3(0.0, 0.0, 1.0);
    vec2 uvSky = atmoSkyViewUvFromDir(dir, visSun, ATMO_BOTTOM_RADIUS_KM + 0.2);
    return sanitizeRgb(textureLod(SkyViewLUT, uvSky, 0.0).rgb, 64.0);
}

// Overworld sky sourced directly from SkyCloudEnvLUT (includes 6-step macro clouds from atmo_env_oct.comp);
// cloud transmittance comes from the Beer Shadow Map instead of a redundant 3D noise ray-plane loop.
vec3 evalWaterSkyAndCloudsFromEnv(
    vec3 R, vec3 sunDir, float rawElev,
    int dimMode, vec3 envFogLin, vec3 worldPos, float timeSec, float skyGate,
    bool brightSnell, out float cloudTrans
) {
    cloudTrans = 1.0;
    if (dimMode == 1) {
        return getDimBackdrop(1, envFogLin) * mix(1.05, 0.55, clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
    }
    if (dimMode == 2) {
        return getDimBackdrop(2, envFogLin) * 0.85;
    }
    if (skyGate <= 0.001) {
        return vec3(0.0);
    }
    vec3 sky = sampleSkyCloudEnv(R);
    if (CloudShadowBounds.w > 0.5) {
        cloudTrans = sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, camRelPos, CloudShadowBounds);
    }
    return sky * skyGate;
}

vec3 evalOverworldBorderFogColor(vec3 rayDir) {
    vec3 skyAtRay = sampleTranslucentSkyView(rayDir);
    if (rayDir.y > 0.0) {
        vec3 envAtRay = sampleSkyCloudEnv(rayDir);
        float envBlend = smoothstep(0.0, 0.06, rayDir.y);
        skyAtRay = mix(skyAtRay, envAtRay, envBlend);
    }
    vec3 horizXZ = (length(rayDir.xz) > 1e-4)
            ? normalize(vec3(rayDir.x, 0.0, rayDir.z))
            : vec3(1.0, 0.0, 0.0);
    vec3 belowHorizDir = normalize(vec3(horizXZ.x, -0.10, horizXZ.z));
    float hWeight = evalOverworldBorderFogHorizonWeight(rayDir, SunColorAndElev.w, TranslucentRainRipple4.x);
    return mix(skyAtRay, sampleTranslucentSkyView(belowHorizDir), hWeight);
}

void evalAerialPerspectiveTranslucent(
    vec2 uv, float dist, int dimMode, int fogMode, bool isUnderwater,
    out vec3 apScatter, out float apTrans
) {
    apScatter = vec3(0.0);
    apTrans = 1.0;
    if (dimMode != 0 || fogMode != 0 || isUnderwater || dist <= 280.0) {
        return;
    }
    float apGate = evalSkyGate(clamp(skyLightNorm, 0.0, 1.0)) * smoothstep(280.0, 480.0, dist) * 0.55;
    if (apGate <= 0.001) {
        return;
    }
    float apW = clamp(sqrt(clamp(dist / 2048.0, 0.0, 1.0)), 0.5 / 32.0, 1.0 - 0.5 / 32.0);
    vec4 ap = texture(AerialPerspectiveLUT, vec3(uv, apW));
    vec3 rawScatter = sanitizeRgb(ap.rgb, HDR_CLAMP_MAX);
    float rawTrans = (isnan(ap.a) || isinf(ap.a)) ? 1.0 : clamp(ap.a, 0.0, 1.0);
    apScatter = rawScatter * apGate;
    apTrans = mix(1.0, rawTrans, apGate);
}

float evalDistanceHorizonFade(vec2 uv, float dist, int froxelZ, int dimMode, int fogMode, vec3 sunDir, vec3 envFogLin, bool isUnderwater, float uwDist, out vec3 haze) {
    if (fogMode == 2) { haze = max(envFogLin * 1.4, vec3(0.45, 0.09, 0.015)); return exp(-max(dist - 1.5, 0.0) * 0.45); }
    if (fogMode == 3) { haze = mix(vec3(0.42, 0.54, 0.68), envFogLin * 1.25, 0.5); return exp(-max(dist - 2.0, 0.0) * 0.30); }
    if (fogMode == 4) { haze = vec3(0.002, 0.002, 0.003); return exp(-max(dist - 2.5, 0.0) * 0.42); }
    if (fogMode == 5) { haze = vec3(0.004, 0.005, 0.008); return exp(-max(dist - 6.0, 0.0) * 0.16); }
    if (isUnderwater) {
        float tailBlend = smoothstep(24.0, 48.0, uwDist);
        if (tailBlend <= 0.0) { haze = vec3(0.0); return 1.0; }
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
        float uwLitMask = max(evalSkyGate(clamp(skyLightNorm, 0.0, 1.0)), smoothstep(0.05, 0.45, clamp(TranslucentRenderSize4.w, 0.0, 1.0)));
        vec3 abyss = (dimMode == 0)
                ? (vec3(0.005, 0.044, 0.092) * mix(0.20, 1.0, dayFactor) * mix(0.002, 1.0, uwLitMask))
                : (getDimBackdrop(dimMode, envFogLin) * 0.45);
        vec3 uwSunScatter = (dimMode == 0)
                ? (vec3(0.035, 0.145, 0.245) * mix(0.15, 1.0, dayFactor) * uwLitMask)
                : vec3(0.0);
        vec4 skyFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(max(froxelZ, 1))));
        vec3 uwBlockFog = (dimMode == 0) ? sampleBlockFogHalfDepthAware(uv, uwDist) : vec3(0.0);
        haze = (abyss + uwSunScatter) * skyFog.a + skyFog.rgb + uwBlockFog;
        float tailTrans = exp(-max(uwDist - 24.0, 0.0) * 0.035);
        return mix(1.0, tailTrans, tailBlend);
    }
    float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
    if (dimMode == 1 || dimMode == 2) {
        float fogEnd = max(renderDistBlocks - 20.0, 32.0);
        float cylDist = max(length(camRelPos.xz), abs(camRelPos.y));
        float fogStart = (dimMode == 1) ? (fogEnd * 0.40) : (fogEnd * 0.55);
        if (cylDist <= fogStart) { haze = vec3(0.0); return 1.0; }
        float t = clamp((cylDist - fogStart) / max(fogEnd - fogStart, 1.0), 0.0, 1.0);
        float s = t * t * (3.0 - 2.0 * t);
        float farFade = (1.0 - s) * (1.0 - s * 0.35);
        vec4 skyFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(max(froxelZ, 1))));
        haze = getDimBackdrop(dimMode, envFogLin) * skyFog.a + skyFog.rgb;
        return farFade;
    }
    // Overworld unified Photon border fog matching volumetric_composite.comp (cloud-free border fog -> AP -> FroxelAccum).
    float fogEnd = max(renderDistBlocks - 8.0, 32.0);
    float skyBorderGate = max(evalSkyGate(clamp(skyLightNorm, 0.0, 1.0)), smoothstep(0.05, 0.45, clamp(TranslucentRenderSize4.w, 0.0, 1.0)));
    vec3 rayDir = camRelPos / max(dist, 1e-4);
    float farFade = evalOverworldBorderFogTrans(camRelPos, rayDir, fogEnd, TranslucentRainRipple4.x, skyBorderGate);
    if (farFade >= 0.9999) { haze = vec3(0.0); return 1.0; }
    vec3 borderFogColor = evalOverworldBorderFogColor(rayDir);
    vec3 apScatter;
    float apTrans;
    evalAerialPerspectiveTranslucent(uv, dist, dimMode, fogMode, false, apScatter, apTrans);
    borderFogColor = borderFogColor * apTrans + apScatter;
    float skyFogDist = min(320.0, renderDistBlocks);
    vec4 skyFog = sampleFroxelFog(uv, skyFogDist, froxelZ);
    haze = borderFogColor * skyFog.a + skyFog.rgb;
    return farFade;
}

vec3 applyDistanceHorizonFade(vec3 col, vec2 uv, float dist, int froxelZ, int dimMode, int fogMode, vec3 sunDir, vec3 envFogLin, bool isUnderwater, float uwDist) {
    vec3 apScatter;
    float apTrans;
    evalAerialPerspectiveTranslucent(uv, dist, dimMode, fogMode, isUnderwater, apScatter, apTrans);
    col = col * apTrans + apScatter;
    vec3 haze = vec3(0.0);
    float farFade = evalDistanceHorizonFade(uv, dist, froxelZ, dimMode, fogMode, sunDir, envFogLin, isUnderwater, uwDist, haze);
    return mix(haze, col, farFade);
}

void main() {
    uint matId = materialAttr & 0xFu;
    vec4 tex = texture(Sampler0, texCoord0) * vertexColor;
    if (tex.a < 0.01) discard;

    vec2 uv = clamp(gl_FragCoord.xy / max(TranslucentRenderSize4.xy, vec2(1.0)), vec2(0.001), vec2(0.999));
    float bgDepth = texture(GDepth, uv).r;
    float surfDist = length(camRelPos);
    float thickness = 8.0;
    vec3 bgCamRel = camRelPos;
    if (bgDepth < 0.999999) {
        bgCamRel = reconstructCamRelPos(InvCurrMVP, uv, bgDepth);
        thickness = clamp(length(bgCamRel) - surfDist, 0.0, 48.0);
    }

    bool isClosedGel = (matId == MAT_TRANSLUCENT_GEL || matId == MAT_SLIME || matId == MAT_HONEY);
    bool isInnerCore = ((materialAttr & 0x10u) != 0u);
    bool isUnderwater = (TranslucentSunDir4.w > 0.5);
    float eyeSkyLight = clamp(TranslucentRenderSize4.w, 0.0, 1.0);

    float rawNLen = length(worldNormal);
    vec3 rawN = (rawNLen > 1e-6) ? (worldNormal / rawNLen) : vec3(0.0, 1.0, 0.0);
    vec3 V = (surfDist > 1e-6) ? (-camRelPos / surfDist) : vec3(0.0, 0.0, 1.0);
    if (matId == MAT_WATER && (dot(rawN, V) < 0.0 || (!isUnderwater && ((materialAttr & 0x20u) != 0u)))) discard;
    vec3 N = rawN;
    if (isClosedGel && dot(N, V) < 0.0) discard;
    if (dot(N, V) < 0.0) N = -N;

    float skyLight = clamp(skyLightNorm, 0.0, 1.0);
    float sunDirLen = length(TranslucentSunDir4.xyz);
    vec3 sunDir = (sunDirLen > 1e-6) ? (TranslucentSunDir4.xyz / sunDirLen) : vec3(0.0, 1.0, 0.0);
    float timeSec = TranslucentCamTime4.w;
    vec3 worldPos = TranslucentCamTime4.xyz + camRelPos;
    vec3 texLin = pow(max(tex.rgb, vec3(0.0)), vec3(2.2));
    vec3 envFogLin = getEnvFogLinear();
    int dimMode = int(floor(TranslucentEnvMeta4.x + 0.5));
    int fogMode = int(floor(TranslucentEnvMeta4.y + 0.5));
    int froxelZ = max(textureSize(FroxelAccum, 0).z, 1);

    float waterSurfaceY = VoxelCamOffset.w;
    float uwDist = surfDist;
    if (isUnderwater && dimMode == 0 && worldPos.y > waterSurfaceY && (-V.y) > 1e-4) {
        uwDist = min(surfDist, max(waterSurfaceY - TranslucentCamTime4.y, 0.0) / (-V.y));
    }
    vec3 uwAbs = (isUnderwater && fogMode < 2)
            ? pow(vec3(0.10, 0.56, 0.94), vec3(((dimMode == 0) ? uwDist : surfDist) * 0.045))
            : vec3(1.0);

    if (matId == MAT_EMISSIVE) {
        vec3 frontBf = marchFrontBlockFog(camRelPos, surfDist, dimMode, fogMode, isUnderwater);
        vec3 portalGlow = texLin * (2.60 + 1.40 * dot(texLin, vec3(0.2126, 0.7152, 0.0722)));
        if (dimMode == 0 && fogMode == 0 && !isUnderwater) {
            float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
            float fogEnd = max(renderDistBlocks - 8.0, 32.0);
            float skyFogDist = min(320.0, renderDistBlocks);
            float skyBorderGate = max(evalSkyGate(skyLight), smoothstep(0.05, 0.45, eyeSkyLight));
            vec3 rayDir = camRelPos / max(surfDist, 1e-4);
            float farFade = evalOverworldBorderFogTrans(camRelPos, rayDir, fogEnd, TranslucentRainRipple4.x, skyBorderGate);
            if (farFade < 0.9999) {
                portalGlow = mix(evalOverworldBorderFogColor(rayDir), portalGlow, farFade);
            }
            vec3 apScatter;
            float apTrans;
            evalAerialPerspectiveTranslucent(uv, surfDist, dimMode, fogMode, false, apScatter, apTrans);
            portalGlow = portalGlow * apTrans + apScatter;
            float effFogDist = mix(skyFogDist, min(surfDist, skyFogDist), farFade);
            vec4 effFog = sampleFroxelFog(uv, effFogDist, froxelZ);
            portalGlow = portalGlow * effFog.a + effFog.rgb + frontBf;
        } else {
            vec4 surfFog = sampleFroxelFog(uv, surfDist, froxelZ);
            portalGlow = applyDistanceHorizonFade(portalGlow * uwAbs * surfFog.a + surfFog.rgb + frontBf, uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin, isUnderwater, uwDist);
        }
        float a = clamp(tex.a, 0.45, 0.90) * fadeFactor;
        outHdrAdd = vec4(sanitizeRgb(portalGlow * a, HDR_CLAMP_MAX), clamp(0.85 * fadeFactor, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - a)), 1.0);
        return;
    }

    // Underwater water exits BEFORE evalSunShadow (avoids 5 unused shadow fetches).
    if (matId == MAT_WATER && isUnderwater) {
        vec3 Nw = evalWaveNormalAnalytical(worldPos, rawN, V, timeSec, surfDist, true);
        if (dimMode == 0 && rawN.y < -0.7 && skyLight > 0.55 && surfDist < 18.0 && TranslucentRainRipple4.y > 0.5) {
            vec2 rainRip = evalRainImpactRippleGrad(mod(worldPos.xz, 1024.0), worldPos.y, timeSec, true)
                    * (1.0 - smoothstep(12.0, 17.5, surfDist))
                    * smoothstep(0.55, 0.85, skyLight);
            Nw = normalize(vec3(Nw.x + rainRip.x * 0.44, Nw.y, Nw.z + rainRip.y * 0.44));
        }
        float skyGate = evalSkyGate(skyLight);
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);

        vec2 refrUV = uv;
        float refrDepth = bgDepth;
        vec3 dNView = mat3(ModelViewMat) * (Nw - rawN);
        vec2 candUV = clamp(uv + vec2(dNView.x, -dNView.y) * (0.045 / (surfDist + 1.5)), vec2(0.002), vec2(0.998));
        float candD = texture(GDepth, candUV).r;
        bool acceptCand = (candD >= gl_FragCoord.z) && ((bgDepth >= 0.999999) == (candD >= 0.999999));
        if (acceptCand && bgDepth < 0.999999) {
            acceptCand = abs(length(reconstructCamRelPos(InvCurrMVP, candUV, candD)) - length(bgCamRel)) <= 1.5;
        }
        if (acceptCand) { refrUV = candUV; refrDepth = candD; }

        float refrThickness = (refrDepth < 0.999999)
                ? clamp(length(reconstructCamRelPos(InvCurrMVP, refrUV, refrDepth)) - surfDist, 0.0, 48.0) : 8.0;
        vec3 refrDir = (dot(Nw, V) > 0.001) ? refract(-V, Nw, 1.2) : vec3(0.0);
        vec4 farUwFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(froxelZ)));
        vec4 surfFog = sampleFroxelFog(uv, surfDist, froxelZ);
        vec3 uwBlockFog = (dimMode == 0) ? sampleBlockFogHalfDepthAware(uv, surfDist) : vec3(0.0);
        float uwLitMask = max(skyGate, smoothstep(0.05, 0.45, eyeSkyLight));
        vec3 uwAbyss = (dimMode == 0)
                ? (vec3(0.005, 0.044, 0.092) * mix(0.20, 1.0, dayFactor) * mix(0.002, 1.0, uwLitMask))
                : (getDimBackdrop(dimMode, envFogLin) * 0.45);
        vec3 uwSunScatter = (dimMode == 0)
                ? (vec3(0.035, 0.145, 0.245) * mix(0.15, 1.0, dayFactor) * uwLitMask)
                : vec3(0.0);
        vec3 uwHorizonCol = (uwAbyss + uwSunScatter) * farUwFog.a + farUwFog.rgb;
        vec3 R_tir = reflect(-V, Nw);
        if (rawN.y < -0.5) R_tir.y = min(R_tir.y, -0.02);
        R_tir = normalize(R_tir);

        vec3 winLit = vec3(0.0);
        float tirMix = 1.0;
        if (length(refrDir) > 0.5) {
            if (refrDepth < 0.999999) {
                winLit = texture(HdrOpaqueBg, refrUV).rgb;
            } else {
                float cloudTrans;
                vec3 winCol = evalWaterSkyAndCloudsFromEnv(refrDir, sunDir, SunColorAndElev.w,
                        dimMode, envFogLin, worldPos, timeSec, skyGate, true, cloudTrans);
                if (dimMode == 0 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001) {
                    float sa = max(dot(normalize(refrDir), sunDir), 0.0);
                    winCol += SunColorAndElev.rgb * ((pow(sa, 48.0) * 0.45 + pow(sa, 512.0) * 14.0) * 0.35 * cloudTrans * skyGate);
                }
                winLit = winCol * pow(vec3(0.32, 0.78, 1.00), vec3(surfDist * 0.035)) * surfFog.a + surfFog.rgb + uwBlockFog;
            }
            float cosT = max(dot(normalize(refrDir), -Nw), 0.0);
            tirMix = clamp(0.02 + 0.98 * fresnelPow5(cosT), 0.0, 1.0);
        }
        vec3 tirCol = vec3(0.0);
        if (tirMix > 0.01) {
            vec4 ssr = traceWaterSSR(GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + rawN * 0.04, R_tir, surfDist, gl_FragCoord.xy, uv);
            float ssrDistFade = exp2(-surfDist * 0.032);
            vec3 tirBase = mix(uwHorizonCol, ssr.rgb, ssr.a * ssrDistFade);
            float missW = 1.0 - ssr.a * ssrDistFade;
            tirCol = tirBase * mix(1.0, surfFog.a, missW * 0.5) + surfFog.rgb * (missW * 0.5) + uwBlockFog * mix(0.35, 1.0, missW);
        }
        vec3 waterCol = (tirMix >= 0.999) ? tirCol : ((tirMix > 0.01) ? mix(winLit, tirCol, tirMix) : winLit);

        float shoreAlpha = smoothstep(0.0, 0.06, refrThickness) * fadeFactor;
        outHdrAdd = vec4(sanitizeRgb(waterCol * shoreAlpha, HDR_CLAMP_MAX), clamp(0.70 * shoreAlpha, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
        return;
    }

    float surfFogDist = surfDist;
    if (dimMode == 0 && fogMode == 0 && !isUnderwater) {
        float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
        float fogEnd = max(renderDistBlocks - 8.0, 32.0);
        float skyFogDist = min(320.0, renderDistBlocks);
        float skyBorderGate = max(evalSkyGate(skyLight), smoothstep(0.05, 0.45, eyeSkyLight));
        float surfFarFade = evalOverworldBorderFogTrans(camRelPos, camRelPos / max(surfDist, 1e-4), fogEnd, TranslucentRainRipple4.x, skyBorderGate);
        surfFogDist = mix(skyFogDist, min(surfDist, skyFogDist), surfFarFade);
    }
    vec4 surfFog = sampleFroxelFog(uv, surfFogDist, froxelZ);
    vec3 sunColorTint;
    float sunVis = evalSunShadow(camRelPos, N, skyLight, sunColorTint);
    if (sunVis > 0.001 && CloudShadowBounds.w > 0.5) {
        sunVis *= sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, camRelPos, CloudShadowBounds);
    }
    vec3 frontBf = marchFrontBlockFog(camRelPos, surfDist, dimMode, fogMode, isUnderwater);

    if (matId == MAT_WATER) {
        vec3 Nw = evalWaveNormalAnalytical(worldPos, rawN, V, timeSec, surfDist, false);
        if (dimMode == 0 && !isUnderwater && rawN.y > 0.7 && skyLight > 0.65 && surfDist < 18.0 && TranslucentRainRipple4.y > 0.5) {
            vec2 rainRip = evalRainImpactRippleGrad(mod(worldPos.xz, 1024.0), worldPos.y, timeSec, true)
                    * (1.0 - smoothstep(12.0, 17.5, surfDist))
                    * smoothstep(0.65, 0.90, skyLight);
            Nw = normalize(vec3(Nw.x - rainRip.x * 0.42, Nw.y, Nw.z - rainRip.y * 0.42));
        }
        bool isHoriz = (abs(rawN.y) > 0.5);
        float skyCurve = curveSkyLight(skyLight);
        float skyGate = evalSkyGate(skyLight);
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);

        vec2 refrUV = uv;
        float refrDepth = bgDepth;
        ivec2 gSize = max(textureSize(GDepth, 0), ivec2(1));
        ivec2 maxG = gSize - 1;
        if (isHoriz) {
            vec3 dNView = mat3(ModelViewMat) * (Nw - rawN);
            vec2 candUV = clamp(uv + vec2(dNView.x, -dNView.y) * (clamp(thickness, 0.0, 1.0) * 0.28 / (surfDist + 1.0)), vec2(0.002), vec2(0.998));
            float candD = texture(GDepth, candUV).r;
            bool acceptCand = (candD >= gl_FragCoord.z) && ((bgDepth >= 0.999999) == (candD >= 0.999999));
            if (acceptCand && bgDepth < 0.999999) {
                acceptCand = (length(bgCamRel) - length(reconstructCamRelPos(InvCurrMVP, candUV, candD))) <= max(1.0, 0.15 * thickness);
            }
            if (acceptCand) {
                ivec2 basePx = ivec2(candUV * vec2(gSize));
                float dMin = min(
                    min(texelFetch(GDepth, clamp(basePx + ivec2(-1, 0), ivec2(0), maxG), 0).r,
                        texelFetch(GDepth, clamp(basePx + ivec2(1, 0), ivec2(0), maxG), 0).r),
                    min(texelFetch(GDepth, clamp(basePx + ivec2(0, -1), ivec2(0), maxG), 0).r,
                        texelFetch(GDepth, clamp(basePx + ivec2(0, 1), ivec2(0), maxG), 0).r)
                );
                acceptCand = (dMin >= gl_FragCoord.z);
            }
            if (acceptCand) { refrUV = candUV; refrDepth = candD; }
        }
        vec3 refrBgCamRel = (refrDepth < 0.999999) ? reconstructCamRelPos(InvCurrMVP, refrUV, refrDepth) : bgCamRel;
        float refrThickness = (refrDepth < 0.999999) ? clamp(length(refrBgCamRel) - surfDist, 0.0, 48.0) : 8.0;
        if (!isHoriz) refrThickness = min(refrThickness, probeWaterfallThickness(camRelPos, V));

        vec3 bg = texture(HdrOpaqueBg, refrUV).rgb;
        if (refrUV == uv) {
            ivec2 basePx = ivec2(refrUV * vec2(gSize));
            float dMin = min(
                min(texelFetch(GDepth, clamp(basePx + ivec2(-1, 0), ivec2(0), maxG), 0).r,
                    texelFetch(GDepth, clamp(basePx + ivec2(1, 0), ivec2(0), maxG), 0).r),
                min(texelFetch(GDepth, clamp(basePx + ivec2(0, -1), ivec2(0), maxG), 0).r,
                    texelFetch(GDepth, clamp(basePx + ivec2(0, 1), ivec2(0), maxG), 0).r)
            );
            if (dMin < gl_FragCoord.z) {
                bg = texelFetch(HdrOpaqueBg, clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(textureSize(HdrOpaqueBg, 0), ivec2(1)) - 1), 0).rgb;
            }
        }
        float subDepth = (isHoriz && refrDepth < 0.999999) ? max(camRelPos.y - refrBgCamRel.y, 0.0) : 0.0;
        float lightPath = subDepth * mix(1.45, 0.85, dayFactor);
        float optDepth = refrThickness + lightPath;
        vec3 biomeTint = clamp(pow(max(vertexColor.rgb, vec3(0.08)), vec3(2.2)), vec3(0.15), vec3(1.0));
        vec3 waterAbs = pow(mix(vec3(0.20, 0.50, 0.65), biomeTint, 0.16), vec3(optDepth * 0.30));
        float vis = exp2(-optDepth * 0.22);
        vec3 scatterCol = mix(vec3(0.04, 0.48, 0.84), biomeTint, 0.22)
                * ((0.036 + 0.048 * max(dot(-V, sunDir), 0.0) * sunVis * mix(0.25, 1.0, dayFactor))
                    * mix(0.10, 1.0, dayFactor) * skyCurve);

        vec3 litBg = max(bg - frontBf, vec3(0.0)) * waterAbs;
        float caustDepth = smoothstep(0.95, 2.60, refrThickness) * exp(-max(refrThickness - 2.60, 0.0) * 0.18);
        if (caustDepth > 0.001 && refrDepth < 0.999999 && TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.02) {
            vec3 bgTint;
            float bgSun = evalSunShadow(refrBgCamRel, vec3(0.0, 1.0, 0.0), skyLight, bgTint);
            if (bgSun > 0.001 && CloudShadowBounds.w > 0.5) {
                bgSun *= sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, refrBgCamRel, CloudShadowBounds);
            }
            if (bgSun > 0.01) {
                vec3 rawRefr = refract(-sunDir, vec3(0.0, 1.0, 0.0), 1.0 / 1.2);
                vec3 refrSun = (length(rawRefr) > 0.1) ? normalize(rawRefr) : -sunDir;
                vec3 bedWorld = TranslucentCamTime4.xyz + refrBgCamRel;
                float caust = evalSurfaceCaustics(bedWorld.xz - (-refrSun.xz / max(-refrSun.y, 0.25)) * bedWorld.y, timeSec);
                litBg *= clamp(1.0 + (caust - 0.22) * caustDepth * bgSun * 0.65, 0.80, 1.75);
            }
        }
        vec3 apScatter;
        float apTrans;
        evalAerialPerspectiveTranslucent(uv, surfDist, dimMode, fogMode, false, apScatter, apTrans);

        // Photon order: AP (dist > 280) before FroxelAccum on un-fogged scatter/reflections/glints; litBg and ssr already carry opaque fog + AP.
        vec3 refrCol = mix((scatterCol * apTrans + apScatter) * surfFog.a + surfFog.rgb, litBg, vis);

        vec3 R = reflect(-V, Nw);
        vec4 ssr = traceWaterSSR(GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + rawN * 0.03, R, surfDist, gl_FragCoord.xy, uv);
        float cloudTrans = 1.0;
        float voxelSkyVis = 1.0;
        float reflSkyGate = skyGate * smoothstep(-0.08, 0.08, R.y);
        vec3 foggedRefl = ssr.rgb;
        if (ssr.a < 0.99) {
            vec3 voxRefl = traceWaterVoxelRefl(camRelPos + rawN * 0.08, R, dayFactor, skyLight, voxelSkyVis);
            vec3 fallbackCol;
            if (voxelSkyVis > 0.5) {
                vec3 skyCol = (dimMode != 0 || reflSkyGate > 0.001)
                        ? evalWaterSkyAndCloudsFromEnv(R, sunDir, SunColorAndElev.w,
                                dimMode, envFogLin, worldPos, timeSec, reflSkyGate, false, cloudTrans)
                        : vec3(0.0);
                vec3 ircFallback = (dimMode == 0 && reflSkyGate < 0.99)
                        ? (sampleIrcAir(camRelPos, rawN) * (0.28 * (1.0 - reflSkyGate)))
                        : vec3(0.0);
                fallbackCol = skyCol + ircFallback;
            } else {
                fallbackCol = voxRefl;
            }
            vec3 foggedFallback = (fallbackCol * apTrans + apScatter) * surfFog.a + surfFog.rgb;
            foggedRefl = mix(foggedFallback, ssr.rgb, ssr.a);
        }

        vec3 sunGlint = (dimMode == 0 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001 && skyGate > 0.001 && voxelSkyVis > 0.5 && sunVis > 0.001)
                ? (SunColorAndElev.rgb * (evalWaterSunGGX(Nw, V, sunDir, 0.036) * sunVis * skyGate * cloudTrans * (1.0 - ssr.a) * 1.35))
                : vec3(0.0);
        vec3 foggedGlints = (sunGlint + evalWaterLightGridSpec(camRelPos, rawN, Nw, V, ssr.a)) * (apTrans * surfFog.a);
        vec3 waterCol = mix(refrCol, foggedRefl, evalWaterFresnel(Nw, V, refrCol, foggedRefl)) + foggedGlints + frontBf;
        vec3 waterHaze;
        float waterFarFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin, false, surfDist, waterHaze);
        waterCol = mix(waterHaze, waterCol, waterFarFade);

        float shoreAlpha = smoothstep(0.0, 0.08, refrThickness) * fadeFactor;
        outHdrAdd = vec4(sanitizeRgb(waterCol * shoreAlpha, HDR_CLAMP_MAX), clamp(0.70 * shoreAlpha, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
        return;
    }

    vec3 ircIrr = sampleIrcAirSmooth(camRelPos, N, skyLight, dimMode, envFogLin);
    bool isSlimeOrHoney = (matId == MAT_SLIME || matId == MAT_HONEY);
    float rawSunNdotL = dot(N, sunDir);
    vec3 sunIrr = SunColorAndElev.rgb * sunColorTint * ((isSlimeOrHoney ? clamp((rawSunNdotL + 0.35) / 1.35, 0.0, 1.0) : max(rawSunNdotL, 0.0)) * sunVis);
    vec3 blockIrr = evalLightGrid(camRelPos, N, isSlimeOrHoney);
    float ndotv = max(dot(N, V), 0.001);
    vec3 reflDir = reflect(-V, N);
    vec3 skyRefl;
    if (dimMode == 1) {
        skyRefl = getDimBackdrop(1, envFogLin) * mix(1.05, 0.55, clamp(reflDir.y * 0.5 + 0.5, 0.0, 1.0));
    } else if (dimMode == 2) {
        skyRefl = getDimBackdrop(2, envFogLin) * 0.85;
    } else {
        float reflGate = evalSkyGate(skyLight);
        if (reflGate > 0.001) {
            vec3 envSky = sampleSkyCloudEnv(reflDir);
            float sunCos = max(dot(reflDir, sunDir), 0.0);
            float sc2 = sunCos * sunCos;
            float sc4 = sc2 * sc2;
            float sc8 = sc4 * sc4;
            float sc16 = sc8 * sc8;
            float sc32 = sc16 * sc16;
            float sc64 = sc32 * sc32;
            float sc128 = sc64 * sc64;
            float sunGlint = (sc128 * sc128) * 6.0 + sc32 * 0.15;
            float hasLightCol = step(0.001, dot(SunColorAndElev.rgb, vec3(1.0)));
            skyRefl = (envSky + SunColorAndElev.rgb * (sunGlint * sunVis * hasLightCol)) * reflGate;
        } else {
            skyRefl = vec3(0.0);
        }
    }
    if (isUnderwater && dimMode == 0) {
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
        float uwLitMask = max(evalSkyGate(skyLight), smoothstep(0.05, 0.45, eyeSkyLight));
        vec3 uwReflFallback = vec3(0.008, 0.055, 0.110) * mix(0.20, 1.0, dayFactor) * mix(0.002, 1.0, uwLitMask);
        skyRefl = mix(uwReflFallback, skyRefl * vec3(0.32, 0.78, 1.00), smoothstep(0.0, 0.45, reflDir.y));
    }
    vec3 apScatter;
    float apTrans;
    evalAerialPerspectiveTranslucent(uv, surfDist, dimMode, fogMode, isUnderwater, apScatter, apTrans);
    vec3 horizonHaze;
    float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin, isUnderwater, uwDist, horizonHaze);

    if (matId == MAT_STAINED_GLASS) {
        vec3 T = mix(vec3(1.0), texLin, clamp(tex.a * 1.15, 0.30, 0.90));
        float fresnel = 0.04 + 0.96 * fresnelPow5(ndotv);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
        if ((uint(TranslucentTlasOffset4.w + 0.5) & RT_FLAG_ACTIVE) != 0u && fresnel > 0.14) {
            float gelSkyVis;
            vec3 gelRtRefl = traceWaterVoxelRefl(camRelPos + N * 0.06, reflDir, clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0), skyLight, gelSkyVis);
            if (gelSkyVis < 0.5) {
                skyRefl = mix(skyRefl, gelRtRefl, 0.72);
            }
        }
#endif
        vec3 apLit = ((texLin * (sunIrr + blockIrr + ircIrr) * 0.14 + (skyRefl + ircIrr * 0.25) * clamp(fresnel, 0.04, 0.65)) * uwAbs) * apTrans + apScatter * (vec3(1.0) - T);
        vec3 add = apLit * surfFog.a + (surfFog.rgb + frontBf) * (vec3(1.0) - T);
        if (bgDepth < 0.999999) {
            float effFade = fadeFactor * farFade;
            outHdrAdd = vec4(sanitizeRgb(add * effFade, HDR_CLAMP_MAX), clamp(0.40 * effFade, 0.0, 1.0));
            outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), T, effFade)), 1.0);
        } else {
            outHdrAdd = vec4(sanitizeRgb((add * farFade + horizonHaze * (1.0 - farFade)) * fadeFactor, HDR_CLAMP_MAX), clamp(0.40 * fadeFactor, 0.0, 1.0));
            outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), T * farFade, fadeFactor)), 1.0);
        }
        return;
    }

    if (isSlimeOrHoney) {
        bool isHoney = (matId == MAT_HONEY);
        vec3 gelTrans = exp(-(isHoney ? vec3(0.55, 1.25, 2.85) : vec3(1.85, 0.65, 2.15)) * (isInnerCore ? 1.65 : clamp(thickness, 0.35, 1.15)));
        float fresnel = 0.04 + 0.96 * fresnelPow5(ndotv);
        vec3 hRaw = V + sunDir;
        float ndoth = (length(hRaw) > 1e-5) ? max(dot(N, normalize(hRaw)), 0.0) : 0.0;
        float clearcoat = (pow(ndoth, 48.0) * 0.45 + pow(ndoth, 160.0) * 1.15) * sunVis;
        vec3 refl = isInnerCore ? (skyRefl * 0.12)
                : (skyRefl * clamp(fresnel, 0.06, 0.65) + SunColorAndElev.rgb * sunColorTint * (clearcoat * (0.45 + 0.55 * fresnel)));
        vec3 sss = texLin * (SunColorAndElev.rgb * sunColorTint * ((pow(clamp(dot(V, -sunDir), 0.0, 1.0), 4.0) * 0.65 + 0.18) * sunVis * (isInnerCore ? 0.40 : 0.65)));
        vec3 diffuseLit = texLin * (sunIrr + blockIrr + ircIrr * 0.95 + vec3(0.005)) * (isInnerCore ? 0.95 : 0.62) + sss;
        vec3 apLit = ((diffuseLit + refl) * uwAbs) * apTrans + apScatter * (vec3(1.0) - gelTrans);
        vec3 add = apLit * surfFog.a + (surfFog.rgb + frontBf) * (vec3(1.0) - gelTrans);
        float gelFade = (isInnerCore ? (isHoney ? 0.88 : 0.84) : (isHoney ? 0.62 : 0.58)) * fadeFactor;
        if (bgDepth < 0.999999) {
            float effFade = gelFade * farFade;
            outHdrAdd = vec4(sanitizeRgb(add * effFade, HDR_CLAMP_MAX), clamp(0.45 * effFade, 0.0, 1.0));
            outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), gelTrans, effFade)), 1.0);
        } else {
            outHdrAdd = vec4(sanitizeRgb((add * farFade + horizonHaze * (1.0 - farFade)) * gelFade, HDR_CLAMP_MAX), clamp(0.45 * gelFade, 0.0, 1.0));
            outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), gelTrans * farFade, gelFade)), 1.0);
        }
        return;
    }

    // MAT_TRANSLUCENT_GEL (ice / frosted ice): crisp cool refraction & reflection.
    // Vertical ice faces sit directly at the water/air interface with no water surface behind them;
    // keep them properly frosted/semi-opaque so air, distant terrain, and unloaded chunks do not
    // show straight through like clear window glass.
    bool isVertIce = abs(rawN.y) < 0.5;
    vec3 iceExt = clamp(vec3(1.0) - texLin, isVertIce ? vec3(0.62) : vec3(0.28), vec3(0.95));
    float iceThick = isVertIce ? clamp(thickness * 0.95, 2.35, 3.2) : clamp(thickness * 0.95, 1.15, 2.2);
    vec3 gelTrans = exp(-iceExt * iceThick);
    if (isVertIce && isUnderwater) {
        // Underwater vertical ice faces look into air/unloaded horizon above water; damp transmission further.
        gelTrans *= 0.45;
    }
    float fresnel = 0.045 + 0.955 * fresnelPow5(ndotv);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    if ((uint(TranslucentTlasOffset4.w + 0.5) & RT_FLAG_ACTIVE) != 0u && fresnel > 0.14) {
        float gelSkyVis;
        vec3 gelRtRefl = traceWaterVoxelRefl(camRelPos + N * 0.06, reflDir, clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0), skyLight, gelSkyVis);
        if (gelSkyVis < 0.5) {
            skyRefl = mix(skyRefl, gelRtRefl, 0.72);
        }
    }
#endif
    vec3 gelDiffWeight = clamp(vec3(1.0) - gelTrans * 0.55, vec3(0.35), vec3(1.0));
    vec3 gelDiffuse = texLin * gelDiffWeight * (sunIrr + blockIrr + ircIrr * 0.90 + vec3(0.005)) * (isVertIce ? 0.62 : 0.52);
    vec3 uwIceFog = (isUnderwater && dimMode == 0 && fogMode < 2)
            ? (sampleBlockFogHalfDepthAware(uv, uwDist) * clamp(uwDist / 16.0, 0.0, 1.0))
            : vec3(0.0);
    vec3 apLit = ((gelDiffuse + (skyRefl + ircIrr * 0.25) * clamp(fresnel, 0.04, 0.65)) * uwAbs) * apTrans + apScatter * (vec3(1.0) - gelTrans);
    vec3 add = apLit * surfFog.a + (surfFog.rgb + frontBf + uwIceFog) * (vec3(1.0) - gelTrans);
    float gelFade = (isVertIce ? clamp(tex.a * 1.25 + 0.20, 0.88, 0.97) : clamp(tex.a * 1.1, 0.55, 0.94)) * fadeFactor;
    if (bgDepth < 0.999999) {
        float effFade = gelFade * farFade;
        outHdrAdd = vec4(sanitizeRgb(add * effFade, HDR_CLAMP_MAX), clamp(0.45 * effFade, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), gelTrans, effFade)), 1.0);
    } else {
        outHdrAdd = vec4(sanitizeRgb((add * farFade + horizonHaze * (1.0 - farFade)) * gelFade, HDR_CLAMP_MAX), clamp(0.45 * gelFade, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), gelTrans * farFade, gelFade)), 1.0);
    }
}
