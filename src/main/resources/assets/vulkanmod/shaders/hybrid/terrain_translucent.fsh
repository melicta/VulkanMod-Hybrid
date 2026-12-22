#version 460
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/common.glsl"
#include "hybrid/voxel_geom.glsl"
#include "hybrid/light_common.glsl"
#include "hybrid/atmosphere.glsl"
#include "hybrid/translucent_water_waves.glsl"
#include "hybrid/translucent_water_optics.glsl"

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
};

layout (binding = 3) uniform sampler2D Sampler0;
layout (binding = 4) uniform sampler2D HdrOpaqueBg;
layout (binding = 5) uniform sampler2D GDepth;
layout (binding = 6) uniform sampler2D ShadowMap;
layout (binding = 7) uniform sampler2D ColoredShadowMap;
layout (binding = 8) uniform sampler3D InIrc;
layout (binding = 11) uniform sampler3D FroxelAccum;
layout (binding = 12) uniform sampler3D CloudNoise3D;
layout (binding = 13) uniform usampler3D VoxelOccupancy;
layout (binding = 14) uniform sampler2D BlockFogHalf;
layout (binding = 15) uniform sampler3D VoxelAlbedoEmit;
layout (binding = 16) uniform sampler3D BlockFogVolume;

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

// 16-step 3D voxel DDA reflection fallback when SSR misses; skips startVoxel unconditionally
// to prevent self-hits on waterlogged partial blocks (vtype 5/6/8).
vec3 traceWaterVoxelRefl(vec3 originCamRel, vec3 R, float dayFactor, float skyLight, out float voxelSkyVis) {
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

    for (int i = 0; i < 16; ++i) {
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

// 4-ray diagonal-up open-air check (only called when skyGate < 0.99).
float evalVoxelOpenAir4(vec3 originCamRel) {
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    const vec3 DIRS[4] = vec3[](
        vec3(0.727, 0.686, 0.0), vec3(-0.727, 0.686, 0.0),
        vec3(0.0, 0.686, 0.727), vec3(0.0, 0.686, -0.727)
    );
    const float DISTS[6] = float[](1.5, 3.5, 7.0, 12.0, 20.0, 32.0);
    float openCount = 0.0;
    for (int d = 0; d < 4; ++d) {
        bool blocked = false;
        for (int s = 0; s < 6; ++s) {
            vec3 sp = originCamRel + DIRS[d] * DISTS[s] + VoxelCamOffset.xyz;
            if (any(lessThan(sp, vec3(0.0))) || any(greaterThanEqual(sp, vec3(128.0)))) break;
            uint occ = texelFetch(VoxelOccupancy, (ivec3(floor(sp)) + originMod) & 127, 0).r;
            if (occ != 0u) {
                uint vtype = occ >> 28u;
                if (vtype != 3u && vtype != 7u) { blocked = true; break; }
            }
        }
        if (!blocked) openCount += 0.25;
    }
    return openCount;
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
            weightedSum += (s.rgb * clamp(surfDist / max(s.a, 0.5), 0.0, 1.0)) * (bl * dw);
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

float evalDistanceHorizonFade(vec2 uv, float dist, int froxelZ, int dimMode, int fogMode, vec3 sunDir, vec3 envFogLin, out vec3 haze) {
    if (fogMode == 2) { haze = max(envFogLin * 1.4, vec3(0.45, 0.09, 0.015)); return exp(-max(dist - 1.5, 0.0) * 0.45); }
    if (fogMode == 3) { haze = mix(vec3(0.42, 0.54, 0.68), envFogLin * 1.25, 0.5); return exp(-max(dist - 2.0, 0.0) * 0.30); }
    if (fogMode == 4) { haze = vec3(0.002, 0.002, 0.003); return exp(-max(dist - 2.5, 0.0) * 0.42); }
    if (fogMode == 5) { haze = vec3(0.004, 0.005, 0.008); return exp(-max(dist - 6.0, 0.0) * 0.16); }
    float cylDist = max(length(camRelPos.xz), abs(camRelPos.y));
    float fogEnd = max(((TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0) - 16.0, 32.0);
    float fogStart = (dimMode == 1) ? (fogEnd * 0.40) : (dimMode == 2) ? (fogEnd * 0.55) : min(fogEnd * 0.68, max(fogEnd - 32.0, 16.0));
    if (cylDist <= fogStart) { haze = vec3(0.0); return 1.0; }
    float t = clamp((cylDist - fogStart) / max(fogEnd - fogStart, 1.0), 0.0, 1.0);
    float s = t * t * (3.0 - 2.0 * t);
    float farFade = (1.0 - s) * (1.0 - s * 0.35);
    vec4 skyFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(max(froxelZ, 1))));
    if (dimMode == 1 || dimMode == 2) {
        haze = getDimBackdrop(dimMode, envFogLin) * skyFog.a + skyFog.rgb;
        return farFade;
    }
    vec3 horizonSky = evalOverworldSkyColor(camRelPos / max(dist, 1e-4), sunDir, SunColorAndElev.rgb, SunColorAndElev.w, 1.0);
    haze = horizonSky * skyFog.a + skyFog.rgb;
    return farFade;
}

vec3 applyDistanceHorizonFade(vec3 col, vec2 uv, float dist, int froxelZ, int dimMode, int fogMode, vec3 sunDir, vec3 envFogLin) {
    vec3 haze = vec3(0.0);
    float farFade = evalDistanceHorizonFade(uv, dist, froxelZ, dimMode, fogMode, sunDir, envFogLin, haze);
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

    if (matId == MAT_EMISSIVE) {
        vec4 surfFog = sampleFroxelFog(uv, surfDist, froxelZ);
        vec3 frontBf = marchFrontBlockFog(camRelPos, surfDist, dimMode, fogMode, isUnderwater);
        vec3 portalGlow = texLin * (2.60 + 1.40 * dot(texLin, vec3(0.2126, 0.7152, 0.0722)));
        portalGlow = applyDistanceHorizonFade(portalGlow * surfFog.a + surfFog.rgb + frontBf, uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin);
        float a = clamp(tex.a, 0.45, 0.90) * fadeFactor;
        outHdrAdd = vec4(sanitizeRgb(portalGlow * a, HDR_CLAMP_MAX), clamp(0.85 * fadeFactor, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - a)), 1.0);
        return;
    }

    // Underwater water exits BEFORE evalSunShadow (avoids 5 unused shadow fetches).
    if (matId == MAT_WATER && isUnderwater) {
        vec3 Nw = evalWaveNormalAnalytical(worldPos, rawN, V, timeSec, surfDist, true);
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
        vec3 refrDir = refract(-V, Nw, 1.2);
        vec4 farUwFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(froxelZ)));
        vec3 uwAbyss = (dimMode == 0)
                ? (vec3(0.005, 0.044, 0.092) * mix(0.20, 1.0, dayFactor) * mix(0.03, 1.0, max(skyGate, smoothstep(0.05, 0.45, eyeSkyLight))))
                : (getDimBackdrop(dimMode, envFogLin) * 0.45);
        vec3 uwHorizonCol = uwAbyss * farUwFog.a + farUwFog.rgb;

        vec3 waterCol;
        if (length(refrDir) > 0.5) {
            vec3 winLit;
            if (refrDepth < 0.999999) {
                winLit = texture(HdrOpaqueBg, refrUV).rgb * pow(vec3(0.76, 0.92, 1.00), vec3(min(surfDist, 10.0) * 0.035));
            } else {
                vec4 surfFog = sampleFroxelFog(uv, surfDist, froxelZ);
                float cloudTrans;
                vec3 winCol = evalWaterSkyAndClouds(CloudNoise3D, refrDir, sunDir, SunColorAndElev.rgb, SunColorAndElev.w,
                        dimMode, envFogLin, worldPos, timeSec, skyGate, true, cloudTrans);
                if (dimMode == 0 && SunColorAndElev.w > -0.02) {
                    float sa = max(dot(normalize(refrDir), sunDir), 0.0);
                    winCol += SunColorAndElev.rgb * ((pow(sa, 48.0) * 0.45 + pow(sa, 512.0) * 14.0) * 0.35 * cloudTrans * skyGate);
                }
                winLit = winCol * pow(vec3(0.32, 0.78, 1.00), vec3(surfDist * 0.035)) * mix(1.0, surfFog.a, 0.35) + surfFog.rgb * 0.35;
                if (dimMode == 0) winLit += sampleBlockFogHalfDepthAware(uv, surfDist);
            }
            float critEdge = smoothstep(0.62, 0.545, max(dot(Nw, V), 0.0));
            if (critEdge > 0.01) {
                vec4 ssr = traceWaterSSR(GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + rawN * 0.04, reflect(-V, Nw), surfDist, gl_FragCoord.xy, uv);
                waterCol = mix(winLit, mix(uwHorizonCol, mix(uwHorizonCol, ssr.rgb, ssr.a), exp2(-surfDist * 0.040)), critEdge);
            } else {
                waterCol = winLit;
            }
        } else {
            // TIR: SSR already carries underwater fog/god-rays -> never add BlockFogHalf.
            vec4 ssr = traceWaterSSR(GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + rawN * 0.04, reflect(-V, Nw), surfDist, gl_FragCoord.xy, uv);
            waterCol = mix(uwHorizonCol, mix(uwHorizonCol, ssr.rgb, ssr.a), exp2(-surfDist * 0.040));
        }

        float shoreAlpha = smoothstep(0.0, 0.06, refrThickness) * fadeFactor;
        outHdrAdd = vec4(sanitizeRgb(waterCol * shoreAlpha, HDR_CLAMP_MAX), clamp(0.70 * shoreAlpha, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
        return;
    }

    vec4 surfFog = sampleFroxelFog(uv, surfDist, froxelZ);
    vec3 sunColorTint;
    float sunVis = evalSunShadow(camRelPos, N, skyLight, sunColorTint);
    vec3 frontBf = marchFrontBlockFog(camRelPos, surfDist, dimMode, fogMode, isUnderwater);

    if (matId == MAT_WATER) {
        vec3 Nw = evalWaveNormalAnalytical(worldPos, rawN, V, timeSec, surfDist, false);
        bool isHoriz = (abs(rawN.y) > 0.5);
        float skyCurve = curveSkyLight(skyLight);
        float skyGate = evalSkyGate(skyLight);
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);

        vec2 refrUV = uv;
        float refrDepth = bgDepth;
        if (isHoriz) {
            vec3 dNView = mat3(ModelViewMat) * (Nw - rawN);
            vec2 candUV = clamp(uv + vec2(dNView.x, -dNView.y) * (clamp(thickness, 0.0, 1.0) * 0.28 / (surfDist + 1.0)), vec2(0.002), vec2(0.998));
            float candD = texture(GDepth, candUV).r;
            if (candD >= gl_FragCoord.z) { refrUV = candUV; refrDepth = candD; }
        }
        vec3 refrBgCamRel = (refrDepth < 0.999999) ? reconstructCamRelPos(InvCurrMVP, refrUV, refrDepth) : bgCamRel;
        float refrThickness = (refrDepth < 0.999999) ? clamp(length(refrBgCamRel) - surfDist, 0.0, 48.0) : 8.0;
        if (!isHoriz) refrThickness = min(refrThickness, probeWaterfallThickness(camRelPos, V));

        vec3 bg = texture(HdrOpaqueBg, refrUV).rgb;
        float openAir = (skyGate < 0.99) ? max(skyGate, evalVoxelOpenAir4(camRelPos + rawN * 0.12)) : 1.0;
        vec3 biomeTint = clamp(pow(max(vertexColor.rgb, vec3(0.08)), vec3(2.2)), vec3(0.15), vec3(1.0));
        vec3 waterAbs = pow(mix(vec3(0.22, 0.56, 0.76), biomeTint, 0.16), vec3(refrThickness * 0.25));
        float vis = exp2(-refrThickness * 0.19);
        vec3 scatterCol = mix(vec3(0.04, 0.48, 0.84), biomeTint, 0.22)
                * ((0.036 + 0.048 * max(dot(-V, sunDir), 0.0) * sunVis) * mix(0.08, 1.0, dayFactor) * max(skyCurve, openAir * 0.55));

        vec3 litBg = max(bg - frontBf, vec3(0.0)) * waterAbs;
        float caustDepth = smoothstep(0.95, 2.60, refrThickness) * exp(-max(refrThickness - 2.60, 0.0) * 0.18);
        if (caustDepth > 0.001 && refrDepth < 0.999999 && TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.02) {
            vec3 bgTint;
            float bgSun = evalSunShadow(refrBgCamRel, vec3(0.0, 1.0, 0.0), skyLight, bgTint);
            if (bgSun > 0.01) {
                vec3 rawRefr = refract(-sunDir, vec3(0.0, 1.0, 0.0), 1.0 / 1.2);
                vec3 refrSun = (length(rawRefr) > 0.1) ? normalize(rawRefr) : -sunDir;
                vec3 bedWorld = TranslucentCamTime4.xyz + refrBgCamRel;
                float caust = evalSurfaceCaustics(bedWorld.xz - (-refrSun.xz / max(-refrSun.y, 0.25)) * bedWorld.y, timeSec);
                litBg *= clamp(1.0 + (caust - 0.22) * caustDepth * bgSun * 0.65, 0.80, 1.75);
            }
        }
        // Fog scatter/reflections/glints so distant water fades cleanly; litBg already carries opaque fog.
        vec3 refrCol = mix(scatterCol * surfFog.a + surfFog.rgb, litBg, vis);

        vec3 R = reflect(-V, Nw);
        vec4 ssr = traceWaterSSR(GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + rawN * 0.03, R, surfDist, gl_FragCoord.xy, uv);
        float cloudTrans = 1.0;
        float voxelSkyVis = 1.0;
        vec3 refl = ssr.rgb;
        if (ssr.a < 0.99) {
            vec3 voxRefl = traceWaterVoxelRefl(camRelPos + rawN * 0.08, R, dayFactor, max(skyLight, openAir * 0.6), voxelSkyVis);
            vec3 skyFallback = (voxelSkyVis > 0.5)
                    ? evalWaterSkyAndClouds(CloudNoise3D, R, sunDir, SunColorAndElev.rgb, SunColorAndElev.w,
                            dimMode, envFogLin, worldPos, timeSec, openAir * voxelSkyVis, false, cloudTrans)
                    : voxRefl;
            refl = mix(skyFallback, ssr.rgb, ssr.a);
        }
        vec3 foggedRefl = refl * surfFog.a + surfFog.rgb;

        vec3 sunGlint = (dimMode == 0 && SunColorAndElev.w > -0.02 && openAir > 0.001 && voxelSkyVis > 0.5 && sunVis > 0.001)
                ? (SunColorAndElev.rgb * (evalWaterSunGGX(Nw, V, sunDir, 0.036) * sunVis * openAir * cloudTrans * (1.0 - ssr.a) * 1.35))
                : vec3(0.0);
        vec3 foggedGlints = (sunGlint + evalWaterLightGridSpec(camRelPos, rawN, Nw, V, ssr.a)) * surfFog.a;
        vec3 waterCol = mix(refrCol, foggedRefl, evalWaterFresnel(Nw, V, refrCol, foggedRefl)) + foggedGlints;
        waterCol = applyDistanceHorizonFade(waterCol + frontBf, uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin);

        float shoreAlpha = smoothstep(0.0, 0.08, refrThickness) * fadeFactor;
        outHdrAdd = vec4(sanitizeRgb(waterCol * shoreAlpha, HDR_CLAMP_MAX), clamp(0.70 * shoreAlpha, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
        return;
    }

    vec3 ircIrr = sampleIrcAir(camRelPos, N);
    bool isSlimeOrHoney = (matId == MAT_SLIME || matId == MAT_HONEY);
    float rawSunNdotL = dot(N, sunDir);
    vec3 sunIrr = SunColorAndElev.rgb * sunColorTint * ((isSlimeOrHoney ? clamp((rawSunNdotL + 0.35) / 1.35, 0.0, 1.0) : max(rawSunNdotL, 0.0)) * sunVis);
    vec3 blockIrr = evalLightGrid(camRelPos, N, isSlimeOrHoney);
    float ndotv = max(dot(N, V), 0.001);
    vec3 skyRefl = sampleTranslucentSkyReflection(reflect(-V, N), sunDir, SunColorAndElev.rgb, SunColorAndElev.w, dimMode, envFogLin, skyLight, sunVis);
    vec3 horizonHaze;
    float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin, horizonHaze);

    if (matId == MAT_STAINED_GLASS) {
        vec3 T = mix(vec3(1.0), texLin, clamp(tex.a * 1.15, 0.30, 0.90));
        float fresnel = 0.04 + 0.96 * fresnelPow5(ndotv);
        vec3 add = (texLin * (sunIrr + blockIrr + ircIrr) * 0.14 + (skyRefl + ircIrr * 0.25) * clamp(fresnel, 0.04, 0.65)) * surfFog.a
                + (surfFog.rgb + frontBf) * (vec3(1.0) - T);
        outHdrAdd = vec4(sanitizeRgb((add * farFade + horizonHaze * (1.0 - farFade)) * fadeFactor, HDR_CLAMP_MAX), clamp(0.40 * fadeFactor, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), T * farFade, fadeFactor)), 1.0);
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
        vec3 add = (diffuseLit + refl) * surfFog.a + (surfFog.rgb + frontBf) * (vec3(1.0) - gelTrans);
        float gelFade = (isInnerCore ? (isHoney ? 0.88 : 0.84) : (isHoney ? 0.62 : 0.58)) * fadeFactor;
        outHdrAdd = vec4(sanitizeRgb((add * farFade + horizonHaze * (1.0 - farFade)) * gelFade, HDR_CLAMP_MAX), clamp(0.45 * gelFade, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), gelTrans * farFade, gelFade)), 1.0);
        return;
    }

    // MAT_TRANSLUCENT_GEL (ice / frosted ice): crisp cool refraction & reflection.
    vec3 gelTrans = exp(-clamp(vec3(1.0) - texLin, vec3(0.08), vec3(0.95)) * clamp(thickness * 0.95, 0.35, 2.2));
    float fresnel = 0.045 + 0.955 * fresnelPow5(ndotv);
    vec3 add = (texLin * (sunIrr + blockIrr + ircIrr * 0.90 + vec3(0.005)) * 0.48 + (skyRefl + ircIrr * 0.25) * clamp(fresnel, 0.04, 0.65)) * surfFog.a
            + (surfFog.rgb + frontBf) * (vec3(1.0) - gelTrans);
    float gelFade = clamp(tex.a * 1.1, 0.55, 0.94) * fadeFactor;
    outHdrAdd = vec4(sanitizeRgb((add * farFade + horizonHaze * (1.0 - farFade)) * gelFade, HDR_CLAMP_MAX), clamp(0.45 * gelFade, 0.0, 1.0));
    outHdrMul = vec4(sanitizeMul(mix(vec3(1.0), gelTrans * farFade, gelFade)), 1.0);
}
