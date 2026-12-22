#version 460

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
    vec4 TranslucentRenderSize4;// xy = renderSize, z = hasColoredShadow, w = reserved (kept for UBO layout compatibility)
    vec4 VoxelCamOffset;
    vec4 VoxelOriginMod;
    vec4 LightGridCamOffset;
    vec4 LightGridOriginInfo;
    mat4 ModelViewMat;
    vec4 TranslucentEnvFog4;     // rgb = envFogColor (sRGB), w = nightVisionScale
    vec4 TranslucentEnvMeta4;    // x = dimMode (0=OW,1=Nether,2=End), y = fogMode, z = hasSkyLight, w = renderDistBlocks
    vec4 TranslucentBlockFog4;   // xyz = blockFogAnchor, w = calibration (0 when inactive)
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

const mat2 ROT_GA = mat2(-0.737368878, 0.675490294, -0.675490294, -0.737368878);
const mat2 CAUSTIC_ROT = mat2(-0.73736888, 0.67549029, -0.67549029, -0.73736888);

float waterHash21(ivec2 p) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

// Single-pass quintic value noise returning vec3(value, dVal/dx, dVal/dy).
vec3 waterNoise2DGrad(vec2 p) {
    ivec2 i = ivec2(floor(p));
    vec2 f = p - vec2(i);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float a = waterHash21(i);
    float b = waterHash21(i + ivec2(1, 0));
    float c = waterHash21(i + ivec2(0, 1));
    float d = waterHash21(i + ivec2(1, 1));
    float k0 = b - a;
    float k1 = c - a;
    float k2 = a - b - c + d;
    float val = a + k0 * u.x + k1 * u.y + k2 * u.x * u.y;
    vec2 grad = du * vec2(k0 + k2 * u.y, k1 + k2 * u.x);
    return vec3(val, grad);
}

// Smooth C-infinity rounded trochoid crest shaping (IterationT AlmostIdentity ridge analog).
// Returns vec2(value, dValue/dn).
vec2 ridgeShapeGrad(float n, float m) {
    float t = 2.0 * n - 1.0;
    float r = sqrt(t * t + m * m);
    float invDen = 1.0 / (1.0 - m);
    float val = clamp(1.0 - (r - m) * invDen, 0.0, 1.0);
    float dval = -(t / r) * (2.0 * invDen);
    return vec2(val, dval);
}

// Single-pass analytical-gradient IterationT-inspired 6-octave anisotropic sheared wave normal
// with distance-based octave band-limiting to eliminate noisy distant ripples.
vec3 evalWaveNormalAnalytical(vec3 worldPos, vec3 rawN, vec3 V, float timeSec, float surfDist, bool isUnderwater) {
    float wt = timeSec * 0.32;
    bool isHoriz = (abs(rawN.y) > 0.5) || isUnderwater;
    float waveAmp = isHoriz ? 0.38 : 0.24;
    float flatWeight = mix(0.07, 0.22, smoothstep(20.0, 90.0, surfDist));

    if (!isHoriz) {
        // Vertical flowing waterfall face: calm downward-scrolling anisotropic ripples in face tangent space.
        vec3 tangent = normalize(cross(vec3(0.0, 1.0, 0.0), rawN));
        float u = dot(worldPos.xz, tangent.xz);
        vec2 p1 = vec2(u * 1.15, worldPos.y * 0.55 + timeSec * 1.35);
        vec2 p2 = vec2(u * 2.10 + 3.7, worldPos.y * 1.05 + timeSec * 2.10);
        vec3 n1 = waterNoise2DGrad(p1);
        vec3 n2 = waterNoise2DGrad(p2);
        vec2 g = n1.yz * vec2(1.15, 0.55) * 0.65 + n2.yz * vec2(2.10, 1.05) * 0.35;
        vec3 Nw = normalize(rawN - (tangent * g.x + vec3(0.0, 1.0, 0.0) * g.y) * waveAmp);
        return normalize(Nw + rawN * (flatWeight / (max(dot(rawN, V), 0.0) + 0.001)));
    }

    float hiFade = smoothstep(38.0, 8.0, surfDist);
    float midFade = smoothstep(75.0, 18.0, surfDist);

    // Horizontal water (top, floating bottom, or underwater underside):
    // 6 anisotropic sheared octaves with rounded ridge sharpening on the two swell octaves.
    vec2 p = (worldPos.xz - worldPos.y) * 2.40;
    p += vec2(-3.875 * wt);
    p.x = -p.x;

    // Track exact 2x2 Jacobian P = dp/d(worldPos.xz) through each octave transform.
    // Initially p = 2.40 * vec2(-x, z).
    mat2 P = mat2(-2.40, 0.0, 0.0, 2.40);
    vec2 grad = vec2(0.0);

    // Octave 1 (weight 1): capillary ripples, shear +2.1
    if (hiFade > 0.01) {
        mat2 M = mat2(2.0, 2.1, 0.0, 1.2);
        vec3 n = waterNoise2DGrad(M * p);
        mat2 MP = M * P;
        grad += (hiFade / 79.0) * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }
    // Octave 2 (weight 4): shear -2.1
    p *= 0.475; P *= 0.475;
    p += vec2(-5.16, -7.75) * wt;
    if (hiFade > 0.01) {
        mat2 M = mat2(2.0, -2.1, 0.0, 1.4);
        vec3 n = waterNoise2DGrad(M * p);
        mat2 MP = M * P;
        grad += (4.0 * hiFade / 79.0) * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }
    // Octave 3 (weight 8): shear +1.1
    p *= 0.67; P *= 0.67;
    p.x += 7.75 * wt;
    if (midFade > 0.01) {
        mat2 M = mat2(1.0, 1.1, 0.0, 1.0);
        vec3 n = waterNoise2DGrad(M * p);
        mat2 MP = M * P;
        grad += (8.0 * midFade / 79.0) * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }
    // Octave 4 (weight 16): shear -1.7
    p *= 0.70; P *= 0.70;
    p.x -= 2.82 * wt;
    if (midFade > 0.01) {
        mat2 M = mat2(1.0, -1.7, 0.0, 0.75);
        vec3 n = waterNoise2DGrad(M * p);
        mat2 MP = M * P;
        grad += (16.0 * midFade / 79.0) * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }
    // Octave 5 (weight 30): primary swell, shear -1.7, ridge-sharpened
    p *= 0.45; P *= 0.45;
    p.x += 1.0 * wt;
    {
        mat2 M = mat2(1.0, -1.7, 0.0, 0.8);
        vec3 n = waterNoise2DGrad(M * p);
        vec2 sh = ridgeShapeGrad(n.x, 0.22);
        mat2 MP = M * P;
        grad += (30.0 / 79.0) * sh.y * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }
    // Octave 6 (weight 20): cross swell, shear +1.7, ridge-sharpened
    p *= 0.50; P *= 0.50;
    p.x += 1.0 * wt;
    {
        mat2 M = mat2(1.0, 1.7, 0.0, 0.8);
        vec3 n = waterNoise2DGrad(M * p);
        vec2 sh = ridgeShapeGrad(n.x, 0.22);
        mat2 MP = M * P;
        grad += (20.0 / 79.0) * sh.y * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }

    float signY = (rawN.y >= 0.0) ? 1.0 : -1.0;
    vec3 Nw = normalize(vec3(-grad.x * waveAmp, signY, -grad.y * waveAmp));
    // Grazing-angle horizon flattening (IterationT Water_FS.glsl:186): prevents inverted rays & aliasing.
    return normalize(Nw + rawN * (flatWeight / (max(dot(rawN, V), 0.0) + 0.001)));
}

// Exact 16-step 3D voxel DDA reflection fallback when SSR misses (cannot tunnel through 1-block walls).
vec3 traceWaterVoxelRefl(vec3 originCamRel, vec3 R, float dayFactor, float skyLight, out float voxelSkyVis) {
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    vec3 p = originCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        voxelSkyVis = 1.0;
        return vec3(0.0);
    }
    ivec3 voxel = ivec3(floor(p));
    ivec3 startVoxel = voxel;
    ivec3 stepDir = ivec3(
        R.x >= 0.0 ? 1 : -1,
        R.y >= 0.0 ? 1 : -1,
        R.z >= 0.0 ? 1 : -1
    );
    vec3 invR = vec3(
        abs(R.x) > 1e-5 ? (1.0 / R.x) : 1e30,
        abs(R.y) > 1e-5 ? (1.0 / R.y) : 1e30,
        abs(R.z) > 1e-5 ? (1.0 / R.z) : 1e30
    );
    vec3 nextBoundary = vec3(
        R.x >= 0.0 ? float(voxel.x + 1) : float(voxel.x),
        R.y >= 0.0 ? float(voxel.y + 1) : float(voxel.y),
        R.z >= 0.0 ? float(voxel.z + 1) : float(voxel.z)
    );
    vec3 tMax = vec3(
        abs(R.x) > 1e-5 ? (nextBoundary.x - p.x) * invR.x : 1e30,
        abs(R.y) > 1e-5 ? (nextBoundary.y - p.y) * invR.y : 1e30,
        abs(R.z) > 1e-5 ? (nextBoundary.z - p.z) * invR.z : 1e30
    );
    vec3 tDelta = vec3(
        abs(R.x) > 1e-5 ? abs(invR.x) : 1e30,
        abs(R.y) > 1e-5 ? abs(invR.y) : 1e30,
        abs(R.z) > 1e-5 ? abs(invR.z) : 1e30
    );

    for (int i = 0; i < 16; ++i) {
        if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(128)))) {
            break;
        }
        ivec3 tc = (voxel + originMod) & 127;
        uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
        if (occ != 0u) {
            uint vtype = occ >> 28u;
            bool skipStart = (voxel == startVoxel) && (vtype == 0u || vtype == 3u);
            if (!skipStart && vtype != 3u && vtype != 7u) {
                vec4 ae = texelFetch(VoxelAlbedoEmit, tc, 0);
                voxelSkyVis = 0.0;
                return ae.rgb * (0.045 * mix(0.12, 1.0, dayFactor) * smoothstep(0.0, 0.45, skyLight) + 0.006)
                        + ae.rgb * (ae.a * 1.4);
            }
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
            voxel.x += stepDir.x;
            tMax.x += tDelta.x;
        } else if (tMax.y <= tMax.z) {
            voxel.y += stepDir.y;
            tMax.y += tDelta.y;
        } else {
            voxel.z += stepDir.z;
            tMax.z += tDelta.z;
        }
    }
    voxelSkyVis = 1.0;
    return vec3(0.0);
}

// Fast 28-step 3D voxel DDA visibility check for water LightGrid specular reflections.
// Always skips startVoxel to prevent self-shadowing on slabs/snow/water edges.
float traceWaterVoxelVis(vec3 startCamRel, vec3 targetCamRel) {
    vec3 delta = targetCamRel - startCamRel;
    float totalDist = length(delta);
    if (totalDist <= 0.2) {
        return 1.0;
    }
    vec3 rayDir = delta / totalDist;
    float targetDist = totalDist - 0.1;
    vec3 p = startCamRel + VoxelCamOffset.xyz;
    vec3 tp = targetCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        return 1.0;
    }
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    ivec3 voxel = ivec3(floor(p));
    ivec3 startVoxel = voxel;
    ivec3 targetVoxel = ivec3(floor(tp));
    ivec3 stepDir = ivec3(
        rayDir.x >= 0.0 ? 1 : -1,
        rayDir.y >= 0.0 ? 1 : -1,
        rayDir.z >= 0.0 ? 1 : -1
    );
    vec3 invDir = vec3(
        abs(rayDir.x) > 1e-5 ? (1.0 / rayDir.x) : 1e30,
        abs(rayDir.y) > 1e-5 ? (1.0 / rayDir.y) : 1e30,
        abs(rayDir.z) > 1e-5 ? (1.0 / rayDir.z) : 1e30
    );
    vec3 nextBoundary = vec3(
        rayDir.x >= 0.0 ? float(voxel.x + 1) : float(voxel.x),
        rayDir.y >= 0.0 ? float(voxel.y + 1) : float(voxel.y),
        rayDir.z >= 0.0 ? float(voxel.z + 1) : float(voxel.z)
    );
    vec3 tMax = vec3(
        abs(rayDir.x) > 1e-5 ? (nextBoundary.x - p.x) * invDir.x : 1e30,
        abs(rayDir.y) > 1e-5 ? (nextBoundary.y - p.y) * invDir.y : 1e30,
        abs(rayDir.z) > 1e-5 ? (nextBoundary.z - p.z) * invDir.z : 1e30
    );
    vec3 tDelta = vec3(
        abs(rayDir.x) > 1e-5 ? abs(invDir.x) : 1e30,
        abs(rayDir.y) > 1e-5 ? abs(invDir.y) : 1e30,
        abs(rayDir.z) > 1e-5 ? abs(invDir.z) : 1e30
    );

    float vis = 1.0;
    float t = 0.0;
    for (int i = 0; i < 28; ++i) {
        if (voxel == targetVoxel || t >= targetDist) {
            return vis;
        }
        if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(128)))) {
            return vis;
        }
        if (voxel != startVoxel) {
            ivec3 tc = (voxel + originMod) & 127;
            uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
            if (occ != 0u) {
                uint vtype = occ >> 28u;
                if (vtype == 2u) {
                    vis *= 0.45;
                    if (vis < 0.05) {
                        return 0.0;
                    }
                } else if (vtype != 3u && vtype != 6u && vtype != 7u) {
                    return 0.0;
                }
            }
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
            t = tMax.x;
            voxel.x += stepDir.x;
            tMax.x += tDelta.x;
        } else if (tMax.y <= tMax.z) {
            t = tMax.y;
            voxel.y += stepDir.y;
            tMax.y += tDelta.y;
        } else {
            t = tMax.z;
            voxel.z += stepDir.z;
            tMax.z += tDelta.z;
        }
    }
    return vis;
}

// 4-ray diagonal-up open-air check (only called when skyGate < 0.99).
// Sealed caves hit stone in all 4 directions -> 0.0 (preserves 0% cave_leak).
// High floating platforms over open ocean escape sideways-up -> 0.75..1.0 (fixes #000000 shadow void).
float evalVoxelOpenAir4(vec3 originCamRel) {
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    const vec3 DIRS[4] = vec3[](
        vec3( 0.727, 0.686,  0.0),
        vec3(-0.727, 0.686,  0.0),
        vec3( 0.0,   0.686,  0.727),
        vec3( 0.0,   0.686, -0.727)
    );
    const float DISTS[6] = float[](1.5, 3.5, 7.0, 12.0, 20.0, 32.0);
    float openCount = 0.0;
    for (int d = 0; d < 4; ++d) {
        bool blocked = false;
        for (int s = 0; s < 6; ++s) {
            vec3 sp = originCamRel + DIRS[d] * DISTS[s] + VoxelCamOffset.xyz;
            if (any(lessThan(sp, vec3(0.0))) || any(greaterThanEqual(sp, vec3(128.0)))) {
                break;
            }
            ivec3 tc = (ivec3(floor(sp)) + originMod) & 127;
            uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
            if (occ != 0u) {
                uint vtype = occ >> 28u;
                if (vtype != 3u && vtype != 7u) {
                    blocked = true;
                    break;
                }
            }
        }
        if (!blocked) {
            openCount += 0.25;
        }
    }
    return openCount;
}

float curveSkyLight(float s) {
    return pow(smoothstep(0.02, 0.90, clamp(s, 0.0, 1.0)), 1.5);
}

float evalSkyGate(float skyLight) {
    return smoothstep(0.04, 0.35, clamp(skyLight, 0.0, 1.0));
}

vec3 reconstructCamRel(vec2 uv, float depth) {
    vec4 clip = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    vec4 worldH = InvCurrMVP * clip;
    return worldH.xyz / max(abs(worldH.w), 1e-6);
}

float evalSunShadow(vec3 posCamRel, vec3 N, float skyLight, out vec3 colorTint) {
    colorTint = vec3(1.0);
    if (TranslucentEnvMeta4.z < 0.5) {
        return 0.0;
    }
    float fallback = (skyLight <= 0.01) ? 0.0 : smoothstep(0.08, 0.65, skyLight);
    vec4 sc = ShadowVP * vec4(posCamRel + N * 0.05, 1.0);
    vec3 ndc = sc.xyz / sc.w;
    float edgeDist = max(abs(ndc.x), abs(ndc.y));
    if (edgeDist >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return fallback;
    }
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
    if (max(max(m00, m10), max(m01, m11)) >= 0.99999 && skyLight < 0.15) {
        return smoothstep(0.05, 0.45, skyLight);
    }
    float v00 = (refZ <= m00) ? 1.0 : 0.0;
    float v10 = (refZ <= m10) ? 1.0 : 0.0;
    float v01 = (refZ <= m01) ? 1.0 : 0.0;
    float v11 = (refZ <= m11) ? 1.0 : 0.0;
    float vis = mix(mix(v00, v10, frac.x), mix(v01, v11, frac.x), frac.y);
    float border = smoothstep(0.90, 1.0, max(edgeDist, ndc.z));
    vis = mix(vis, fallback, border);
    if (TranslucentRenderSize4.z > 0.5 && vis > 0.01) {
        colorTint = texture(ColoredShadowMap, suv).rgb;
    }
    return vis;
}

float evalDirectionalEmitterWeight(vec3 lightPosGrid, vec3 lightToSurfDir) {
    vec3 f = fract(lightPosGrid);
    vec3 emitDir = vec3(0.0);
    if (f.x < 0.08) emitDir.x = -1.0;
    else if (f.x > 0.92) emitDir.x = 1.0;
    else if (f.z < 0.08) emitDir.z = -1.0;
    else if (f.z > 0.92) emitDir.z = 1.0;
    else return 1.0;
    return smoothstep(-0.02, 0.28, dot(lightToSurfDir, emitDir));
}

vec3 evalLightGrid(vec3 posCamRel, vec3 N, bool wrapDiffuse) {
    int totalLights = int(LightGridOriginInfo.w + 0.5);
    if (totalLights <= 0) {
        return vec3(0.0);
    }
    vec3 posGridLocal = posCamRel + LightGridCamOffset.xyz;
    ivec3 relCell = ivec3(floor(posGridLocal * 0.5));
    if (any(lessThan(relCell, ivec3(0))) || any(greaterThanEqual(relCell, ivec3(64, 32, 64)))) {
        return vec3(0.0);
    }
    ivec3 originCell = ivec3(LightGridOriginInfo.xyz);
    ivec3 toroidalCell = ivec3(
        (originCell.x + relCell.x) & 63,
        (originCell.y + relCell.y) & 31,
        (originCell.z + relCell.z) & 63
    );
    uint cellFlat = (uint(toroidalCell.y) * 64u + uint(toroidalCell.z)) * 64u + uint(toroidalCell.x);
    uint cellBase = cellFlat * 16u;
    uint count = min(cells[cellBase], 15u);
    if (count == 0u) {
        return vec3(0.0);
    }
    vec3 accum = vec3(0.0);
    uint checks = min(count, 4u);
    float scale = (count > 4u) ? (float(count) * 0.25) : 1.0;
    for (uint i = 0u; i < checks; ++i) {
        uint slot = (count <= 4u) ? i : ((i * 3u) % count);
        uint lightIdx = cells[cellBase + 1u + slot];
        if (int(lightIdx) >= totalLights) {
            continue;
        }
        EmissiveLight l = lights[lightIdx];
        vec3 lPosCamRel = l.posAndRadius.xyz - LightGridCamOffset.xyz;
        vec3 toL = lPosCamRel - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) {
            continue;
        }
        float dist = sqrt(max(dist2, 0.25));
        vec3 L = toL / dist;
        float rawNdotL = dot(N, L);
        float ndotl = wrapDiffuse ? clamp((rawNdotL + 0.35) / 1.35, 0.0, 1.0) : max(rawNdotL, 0.0);
        if (ndotl <= 0.0) {
            continue;
        }
        float dirW = evalDirectionalEmitterWeight(l.posAndRadius.xyz, -L);
        if (dirW <= 0.001) {
            continue;
        }
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float window = clamp(1.0 - r4, 0.0, 1.0);
        window *= window;
        accum += l.colorAndPower.rgb * (l.colorAndPower.w * 0.28 * ndotl * window * dirW / max(dist2, 0.5));
    }
    return accum * scale;
}

vec3 sampleIrcAir(vec3 posCamRel, vec3 N) {
    vec3 winPos = clamp(posCamRel + VoxelCamOffset.xyz + N * 0.65, vec3(0.5), vec3(127.5));
    vec3 uv = (winPos + VoxelOriginMod.xyz) / 128.0;
    vec4 val = texture(InIrc, uv);
    return (val.a > 0.02) ? (val.rgb / val.a) : vec3(0.0);
}

vec3 getEnvFogLinear() {
    return pow(clamp(TranslucentEnvFog4.rgb, vec3(0.0), vec3(1.0)), vec3(2.2));
}

vec3 getDimBackdrop(int dimMode) {
    vec3 envFogLin = getEnvFogLinear();
    if (dimMode == 1) {
        return max(envFogLin * 1.15, vec3(0.085, 0.018, 0.012));
    }
    if (dimMode == 2) {
        return max(envFogLin * 0.85, vec3(0.018, 0.012, 0.032));
    }
    return vec3(0.0);
}

vec3 sampleSkyReflection(vec3 R, float skyLight, float sunVis) {
    int dimMode = int(floor(TranslucentEnvMeta4.x + 0.5));
    if (dimMode == 1) {
        float vGrad = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
        return getDimBackdrop(1) * mix(1.05, 0.55, vGrad);
    }
    if (dimMode == 2) {
        return getDimBackdrop(2) * 0.85;
    }
    float skyGate = evalSkyGate(skyLight);
    if (skyGate <= 0.001) {
        return vec3(0.0);
    }
    float rawElev = SunColorAndElev.w;
    float dayFactor = clamp((rawElev + 0.08) * 2.5, 0.0, 1.0);
    vec3 horizon = mix(vec3(0.03, 0.045, 0.11), vec3(0.55, 0.72, 0.94), dayFactor);
    vec3 zenith = mix(vec3(0.012, 0.02, 0.065), vec3(0.18, 0.42, 0.88), dayFactor);
    vec3 sky = mix(horizon, zenith, pow(clamp(R.y, 0.0, 1.0), 0.58));

    vec3 sunDir = normalize(TranslucentSunDir4.xyz);
    float sunCos = max(dot(R, sunDir), 0.0);
    float sc2 = sunCos * sunCos;
    float sc4 = sc2 * sc2;
    float sc8 = sc4 * sc4;
    float sc16 = sc8 * sc8;
    float sc32 = sc16 * sc16;
    float sc64 = sc32 * sc32;
    float sc128 = sc64 * sc64;
    float sunGlint = (sc128 * sc128) * 6.0 + sc32 * 0.15;
    vec3 sunDisc = SunColorAndElev.rgb * (sunGlint * sunVis * step(-0.02, rawElev));
    return (sky + sunDisc) * skyGate;
}

// Analytical cloud reflection matching cloud_halfres.comp wind & noise scale 1:1.
// Uses 4 slices with brighter sunlit scattering when viewed through underwater Snell's window.
vec3 evalWaterSkyAndClouds(vec3 R, vec3 worldPos, float timeSec, float skyGate, bool brightSnell, out float cloudTrans) {
    cloudTrans = 1.0;
    int dimMode = int(floor(TranslucentEnvMeta4.x + 0.5));
    if (dimMode == 1) {
        float vGrad = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
        return getDimBackdrop(1) * mix(1.05, 0.55, vGrad);
    }
    if (dimMode == 2) {
        return getDimBackdrop(2) * 0.85;
    }
    if (skyGate <= 0.001) {
        return vec3(0.0);
    }
    float rawElev = SunColorAndElev.w;
    float dayFactor = clamp((rawElev + 0.08) * 2.5, 0.0, 1.0);
    vec3 horizon = mix(vec3(0.03, 0.045, 0.11), vec3(0.55, 0.72, 0.94), dayFactor);
    vec3 zenith = mix(vec3(0.012, 0.02, 0.065), vec3(0.18, 0.42, 0.88), dayFactor);
    float upMask = clamp(R.y, 0.0, 1.0);
    vec3 sky = mix(horizon, zenith, pow(upMask, 0.58));

    vec3 sunDir = normalize(TranslucentSunDir4.xyz);
    float twilight = clamp(1.0 - abs(rawElev) * 4.0, 0.0, 1.0);
    float sunAlign = max(dot(R, sunDir), 0.0);
    sky += vec3(0.85, 0.38, 0.14) * (twilight * pow(sunAlign, 4.0) * pow(1.0 - upMask, 2.5) * 0.65);

    if (R.y > 0.02) {
        vec3 wind = vec3(timeSec * (1024.0 / 600.0), 0.0, timeSec * (1024.0 / 600.0));
        vec3 cloudLit = brightSnell
                ? mix(vec3(0.04, 0.06, 0.14), vec3(1.45, 1.42, 1.38), dayFactor)
                : mix(vec3(0.04, 0.06, 0.14), vec3(1.10, 1.08, 1.05), dayFactor);
        vec3 cloudDark = mix(vec3(0.015, 0.02, 0.05), vec3(0.28, 0.36, 0.48), dayFactor);
        float cAlpha = 0.0;
        vec3 cColor = vec3(0.0);
        int sliceCount = brightSnell ? 4 : 2;
        const float SNELL_Y[4] = float[](158.0, 174.0, 190.0, 206.0);
        const float REFL_Y[2] = float[](165.0, 192.0);
        for (int i = 0; i < sliceCount; ++i) {
            float sliceY = brightSnell ? SNELL_Y[i] : REFL_Y[i];
            float t = (sliceY - worldPos.y) / R.y;
            if (t > 0.0 && t < 1600.0) {
                vec3 wp = worldPos + R * t;
                float h = clamp((sliceY - 150.0) / 65.0, 0.0, 1.0);
                float hProf = smoothstep(0.0, 0.22, h) * smoothstep(1.0, 0.42, h);
                vec3 uvw = (wp + wind) * vec3(0.0009765625, 0.00275, 0.0009765625);
                vec4 oct = texture(CloudNoise3D, uvw);
                float n = oct.r * 0.58 + oct.g * 0.28 + oct.b * 0.14;
                float d = clamp((n - 0.49) * (1.0 / 0.51), 0.0, 1.0) * hProf;
                d = clamp(d - (1.0 - oct.a) * 0.16, 0.0, 1.0);
                float a = clamp(d * (brightSnell ? 1.15 : 1.45), 0.0, 1.0) * smoothstep(0.02, 0.16, R.y) * smoothstep(1600.0, 450.0, t);
                vec3 lit = mix(cloudDark, cloudLit, clamp(0.42 + 0.58 * h + 0.22 * pow(sunAlign, 4.0), 0.0, 1.0));
                cColor += (1.0 - cAlpha) * lit * a;
                cAlpha += (1.0 - cAlpha) * a;
            }
        }
        cloudTrans = clamp(1.0 - cAlpha, 0.0, 1.0);
        sky = sky * cloudTrans + cColor;
    }
    return sky * skyGate;
}

// Fast clip-space linear + binary-search SSR using already-bound GDepth & HdrOpaqueBg (zero new copies/barriers).
vec4 traceWaterSSR(vec3 originCamRel, vec3 R, float surfDist, vec2 fragCoord, vec2 uv0) {
    vec4 clip0 = MVP * vec4(originCamRel, 1.0);
    vec4 clipDir = MVP * vec4(R, 0.0);
    float ign = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));

    float stepLen = max(0.10, surfDist * 0.016);
    float tPrev = 0.0;
    float tCurr = stepLen * (0.45 + 0.55 * ign);

    for (int i = 0; i < 20; ++i) {
        vec4 c = clip0 + clipDir * tCurr;
        if (c.w <= 0.05) {
            return vec4(0.0);
        }
        vec3 ndc = c.xyz / c.w;
        vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (suv.x <= 0.001 || suv.x >= 0.999 || suv.y <= 0.001 || suv.y >= 0.999 || ndc.z <= 0.0 || ndc.z >= 0.999999) {
            return vec4(0.0);
        }
        float sceneD = textureLod(GDepth, suv, 0.0).r;
        if (sceneD < 0.999999 && ndc.z >= sceneD) {
            // 4-step binary refinement between tPrev and tCurr
            float lo = tPrev;
            float hi = tCurr;
            vec2 hitUV = suv;
            float hitD = sceneD;
            for (int b = 0; b < 4; ++b) {
                float mid = 0.5 * (lo + hi);
                vec4 cm = clip0 + clipDir * mid;
                if (cm.w <= 0.05) {
                    hi = mid;
                    continue;
                }
                vec3 nm = cm.xyz / cm.w;
                vec2 uvm = vec2(nm.x * 0.5 + 0.5, 0.5 - nm.y * 0.5);
                float dm = textureLod(GDepth, clamp(uvm, vec2(0.001), vec2(0.999)), 0.0).r;
                if (dm < 0.999999 && nm.z >= dm) {
                    hi = mid;
                    hitUV = uvm;
                    hitD = dm;
                } else {
                    lo = mid;
                }
            }
            if (dot(hitUV - uv0, hitUV - uv0) < 1e-6) {
                return vec4(0.0);
            }
            vec3 hitCamRel = reconstructCamRel(hitUV, hitD);
            float rayDist = length(originCamRel + R * hi);
            float sceneDist = length(hitCamRel);
            float thicknessTol = max(0.20, min(hi * 0.085, 0.75));
            if (rayDist >= sceneDist - 0.12 && (rayDist - sceneDist) < thicknessTol) {
                float edge = min(min(hitUV.x, 1.0 - hitUV.x), min(hitUV.y, 1.0 - hitUV.y));
                float edgeFade = smoothstep(0.0, 0.07, edge);
                return vec4(textureLod(HdrOpaqueBg, hitUV, 0.0).rgb, edgeFade);
            }
            return vec4(0.0);
        }
        tPrev = tCurr;
        stepLen *= 1.20;
        tCurr += stepLen;
    }
    return vec4(0.0);
}

// Dual-layer 3x3 Voronoi filament caustics (organic crisp web, zero zebra blobs).
vec2 causticHash22(ivec2 p) {
    uvec2 q = uvec2(p) * uvec2(1597334673u, 3812015801u);
    q = (q.x ^ q.y) * uvec2(1597334673u, 3812015801u);
    return vec2(q & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float voronoiCaustic(vec2 p, float t) {
    ivec2 n = ivec2(floor(p));
    vec2 f = p - vec2(n);
    float md = 1.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 g = ivec2(i, j);
            vec2 h = causticHash22(n + g);
            vec2 o = 0.5 + 0.42 * sin(t * 1.15 + 6.2831853 * h);
            vec2 r = vec2(g) + o - f;
            md = min(md, dot(r, r));
        }
    }
    return sqrt(md);
}

float evalSurfaceCaustics(vec2 p, float t) {
    float d1 = voronoiCaustic(p * 0.42 + vec2(t * 0.12, -t * 0.08), t);
    float d2 = voronoiCaustic(CAUSTIC_ROT * p * 0.58 + vec2(-t * 0.09, t * 0.14), t * 1.15 + 3.1);
    float w1 = pow(clamp(d1 * 1.35, 0.0, 1.0), 3.6);
    float w2 = pow(clamp(d2 * 1.35, 0.0, 1.0), 3.6);
    return clamp((w1 + w2) * 0.72, 0.0, 1.8);
}

// Compact GGX sun sparkle BRDF for water surface glints.
float evalWaterSunGGX(vec3 N, vec3 V, vec3 L, float roughness) {
    vec3 H = normalize(V + L);
    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 0.001);
    float ndoth = max(dot(N, H), 0.0);
    float vdoth = max(dot(V, H), 0.0);
    if (ndotl <= 0.0) {
        return 0.0;
    }
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-6);
    float k = a * 0.5;
    float G = (ndotl / (ndotl * (1.0 - k) + k)) * (ndotv / (ndotv * (1.0 - k) + k));
    float f = 1.0 - vdoth;
    float f2 = f * f;
    float F = 0.04 + 0.96 * (f2 * f2 * f);
    return min((D * G * F) / max(4.0 * ndotv, 1e-4), 18.0);
}

// Physical GGX specular glints from visible nearby LightGrid point lights on water.
vec3 evalWaterLightGridSpec(vec3 posCamRel, vec3 rawN, vec3 Nw, vec3 V, float ssrAlpha) {
    int totalLights = int(LightGridOriginInfo.w + 0.5);
    if (totalLights <= 0) {
        return vec3(0.0);
    }
    vec3 posGridLocal = posCamRel + LightGridCamOffset.xyz;
    ivec3 relCell = ivec3(floor(posGridLocal * 0.5));
    if (any(lessThan(relCell, ivec3(0))) || any(greaterThanEqual(relCell, ivec3(64, 32, 64)))) {
        return vec3(0.0);
    }
    ivec3 originCell = ivec3(LightGridOriginInfo.xyz);
    ivec3 toroidalCell = ivec3(
        (originCell.x + relCell.x) & 63,
        (originCell.y + relCell.y) & 31,
        (originCell.z + relCell.z) & 63
    );
    uint cellFlat = (uint(toroidalCell.y) * 64u + uint(toroidalCell.z)) * 64u + uint(toroidalCell.x);
    uint cellBase = cellFlat * 16u;
    uint count = min(cells[cellBase], 15u);
    if (count == 0u) {
        return vec3(0.0);
    }
    vec3 accum = vec3(0.0);
    uint checks = min(count, 4u);
    float scale = (count > 4u) ? (float(count) * 0.25) : 1.0;
    for (uint i = 0u; i < checks; ++i) {
        uint slot = (count <= 4u) ? i : ((i * 3u) % count);
        uint lightIdx = cells[cellBase + 1u + slot];
        if (int(lightIdx) >= totalLights) {
            continue;
        }
        EmissiveLight l = lights[lightIdx];
        vec3 lPosCamRel = l.posAndRadius.xyz - LightGridCamOffset.xyz;
        vec3 toL = lPosCamRel - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) {
            continue;
        }
        float dist = sqrt(max(dist2, 0.25));
        vec3 L = toL / dist;
        float ndotl = max(dot(Nw, L), 0.0);
        if (ndotl <= 0.0) {
            continue;
        }
        float dirW = evalDirectionalEmitterWeight(l.posAndRadius.xyz, -L);
        if (dirW <= 0.001) {
            continue;
        }
        float ggx = evalWaterSunGGX(Nw, V, L, 0.065);
        if (ggx <= 0.001) {
            continue;
        }
        float vis = traceWaterVoxelVis(posCamRel + rawN * 0.08, lPosCamRel);
        if (vis <= 0.001) {
            continue;
        }
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float win = clamp(1.0 - r4, 0.0, 1.0);
        accum += l.colorAndPower.rgb * (l.colorAndPower.w * vis * dirW * win * win * min(ggx, 8.0) * 0.065 / (dist2 + 0.65));
    }
    return accum * (scale * (1.0 - ssrAlpha * 0.85));
}

// 6-step voxel water-thickness probe for vertical waterfall columns (avoids measuring 48m of air behind them).
float probeWaterfallThickness(vec3 posCamRel, vec3 V) {
    float thick = 0.0;
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    for (int k = 0; k < 6; ++k) {
        vec3 sp = posCamRel - V * (0.35 + float(k)) + VoxelCamOffset.xyz;
        if (any(lessThan(sp, vec3(0.0))) || any(greaterThanEqual(sp, vec3(128.0)))) {
            thick += 0.8;
            break;
        }
        ivec3 tc = (ivec3(floor(sp)) + originMod) & 127;
        uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
        if (occ != 0u && (occ >> 28u) == 3u) {
            thick += 1.0;
        } else {
            break;
        }
    }
    return max(thick, 0.45);
}

float fresnelPow5(float ndotv) {
    float f = 1.0 - ndotv;
    float f2 = f * f;
    return f2 * f2 * f;
}

vec4 sampleFroxelFog(vec2 uv, float dist, out int froxelZ) {
    froxelZ = max(textureSize(FroxelAccum, 0).z, 1);
    float minW = 0.5 / float(froxelZ);
    float maxW = 1.0 - minW;
    float fogW = clamp(sqrt(clamp((dist - 0.5) / (320.0 - 0.5), 0.0, 1.0)), minW, maxW);
    return texture(FroxelAccum, vec3(uv, fogW));
}

vec3 sanitizeHdr(vec3 c) {
    return vec3(
        (isnan(c.r) || isinf(c.r)) ? 0.0 : clamp(c.r, 0.0, 60000.0),
        (isnan(c.g) || isinf(c.g)) ? 0.0 : clamp(c.g, 0.0, 60000.0),
        (isnan(c.b) || isinf(c.b)) ? 0.0 : clamp(c.b, 0.0, 60000.0)
    );
}

vec3 sanitizeMul(vec3 m) {
    return vec3(
        (isnan(m.r) || isinf(m.r)) ? 1.0 : clamp(m.r, 0.0, 1.0),
        (isnan(m.g) || isinf(m.g)) ? 1.0 : clamp(m.g, 0.0, 1.0),
        (isnan(m.b) || isinf(m.b)) ? 1.0 : clamp(m.b, 0.0, 1.0)
    );
}

// 8-step midpoint march of the world-anchored BlockFogVolume from camera to the translucent surface,
// matching block_fog_march.comp density/calibration so foreground light halos are never erased by water/glass.
vec3 marchFrontBlockFog(vec3 camRelPos, float surfDist, int dimMode, int fogMode, bool isUnderwater) {
    float calib = TranslucentBlockFog4.w;
    if (calib <= 0.0 || fogMode >= 2 || surfDist <= 0.05) {
        return vec3(0.0);
    }
    const int STEPS = 8;
    const float INV_4PI = 0.0795774715;
    const float UNDERWATER_DENSITY = 0.020;
    const float UNDERWATER_CALIBRATION = 0.85;
    float tEnd = min(surfDist, 32.0);
    float dt = tEnd / float(STEPS);
    vec3 rayDir = camRelPos / max(surfDist, 1e-4);
    vec3 accum = vec3(0.0);
    float transmittance = 1.0;

    for (int i = 0; i < STEPS; ++i) {
        vec3 pos = rayDir * ((float(i) + 0.5) * dt);
        float worldY = TranslucentCamTime4.y + pos.y;
        float density;
        float stepCalib = calib;
        if (isUnderwater) {
            density = UNDERWATER_DENSITY;
            stepCalib *= UNDERWATER_CALIBRATION;
        } else if (dimMode == 1) {
            float heightMask = exp(-max(worldY - 32.0, 0.0) * 0.022);
            density = 0.0045 + 0.0035 * heightMask;
        } else if (dimMode == 2) {
            density = 0.0022;
        } else {
            float heightMask = exp(-max(worldY - 62.0, 0.0) * 0.045);
            density = 0.00065 + 0.0014 * heightMask;
        }

        vec3 margin = vec3(29.0, 13.5, 29.0) - abs(pos);
        float edgeFade = smoothstep(0.0, 4.0, min(margin.x, min(margin.y, margin.z)));
        if (edgeFade > 0.0) {
            vec3 q = TranslucentBlockFog4.xyz + pos * 2.0;
            vec3 bfUv = vec3(q.x * (1.0 / 128.0), q.y * (1.0 / 64.0), q.z * (1.0 / 128.0));
            vec3 field = texture(BlockFogVolume, bfUv).rgb * edgeFade;
            accum += transmittance * field * (density * dt * INV_4PI * stepCalib);
        }
        transmittance *= exp(-density * dt);
    }
    return sanitizeHdr(accum);
}

float evalDistanceHorizonFade(vec2 uv, float dist, int froxelZ, out vec3 haze) {
    int dimMode = int(floor(TranslucentEnvMeta4.x + 0.5));
    int fogMode = int(floor(TranslucentEnvMeta4.y + 0.5));
    vec3 envFogLin = getEnvFogLinear();

    if (fogMode == 2) {
        haze = max(envFogLin * 1.4, vec3(0.45, 0.09, 0.015));
        return exp(-max(dist - 1.5, 0.0) * 0.45);
    }
    if (fogMode == 3) {
        haze = mix(vec3(0.42, 0.54, 0.68), envFogLin * 1.25, 0.5);
        return exp(-max(dist - 2.0, 0.0) * 0.30);
    }
    if (fogMode == 4) {
        haze = vec3(0.002, 0.002, 0.003);
        return exp(-max(dist - 2.5, 0.0) * 0.42);
    }
    if (fogMode == 5) {
        haze = vec3(0.004, 0.005, 0.008);
        return exp(-max(dist - 6.0, 0.0) * 0.16);
    }
    float cylDist = max(length(camRelPos.xz), abs(camRelPos.y));
    float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
    float fogEnd = max(renderDistBlocks - 16.0, 32.0);
    if (dimMode == 1 || dimMode == 2) {
        float fogStart = (dimMode == 1) ? (fogEnd * 0.40) : (fogEnd * 0.55);
        if (cylDist <= fogStart) {
            haze = vec3(0.0);
            return 1.0;
        }
        float t = clamp((cylDist - fogStart) / max(fogEnd - fogStart, 1.0), 0.0, 1.0);
        float s = t * t * (3.0 - 2.0 * t);
        float farFade = (1.0 - s) * (1.0 - s * 0.35);
        float maxW = 1.0 - 0.5 / float(max(froxelZ, 1));
        vec4 skyFog = texture(FroxelAccum, vec3(uv, maxW));
        haze = getDimBackdrop(dimMode) * skyFog.a + skyFog.rgb;
        return farFade;
    }

    float fogStart = min(fogEnd * 0.68, max(fogEnd - 32.0, 16.0));
    if (cylDist <= fogStart) {
        haze = vec3(0.0);
        return 1.0;
    }
    float t = clamp((cylDist - fogStart) / max(fogEnd - fogStart, 1.0), 0.0, 1.0);
    float s = t * t * (3.0 - 2.0 * t);
    float farFade = (1.0 - s) * (1.0 - s * 0.35);
    float maxW = 1.0 - 0.5 / float(max(froxelZ, 1));
    vec4 skyFog = texture(FroxelAccum, vec3(uv, maxW));
    vec3 rayDir = camRelPos / max(length(camRelPos), 1e-4);
    float rawElev = SunColorAndElev.w;
    float dayFactor = clamp((rawElev + 0.08) * 2.5, 0.0, 1.0);
    vec3 horizon = mix(vec3(0.03, 0.045, 0.11), vec3(0.55, 0.72, 0.94), dayFactor);
    vec3 zenith = mix(vec3(0.012, 0.02, 0.065), vec3(0.18, 0.42, 0.88), dayFactor);
    float upMask = clamp(rayDir.y, 0.0, 1.0);
    vec3 horizonSky = mix(horizon, zenith, pow(upMask, 0.58));
    vec3 sunDir = normalize(TranslucentSunDir4.xyz);
    float twilight = clamp(1.0 - abs(rawElev) * 4.0, 0.0, 1.0);
    float sunAlign = max(dot(rayDir, sunDir), 0.0);
    horizonSky += vec3(0.85, 0.38, 0.14) * (twilight * pow(sunAlign, 4.0) * pow(1.0 - upMask, 2.5) * 0.65);
    if (rawElev > -0.05) {
        float sunGlow = pow(sunAlign, 48.0) * 0.45 + pow(sunAlign, 512.0) * 14.0;
        horizonSky += SunColorAndElev.rgb * (sunGlow * 0.35);
    }
    haze = horizonSky * skyFog.a + skyFog.rgb;
    return farFade;
}

vec3 applyDistanceHorizonFade(vec3 col, vec2 uv, float dist, int froxelZ) {
    vec3 haze;
    float farFade = evalDistanceHorizonFade(uv, dist, froxelZ, haze);
    return mix(haze, col, farFade);
}

void main() {
    uint matId = materialAttr & 0xFu;

    vec4 tex = texture(Sampler0, texCoord0) * vertexColor;
    if (tex.a < 0.01) {
        discard;
    }

    vec2 uv = clamp(gl_FragCoord.xy / max(TranslucentRenderSize4.xy, vec2(1.0)), vec2(0.001), vec2(0.999));
    float bgDepth = texture(GDepth, uv).r;
    float surfDist = length(camRelPos);
    float thickness = 8.0;
    vec3 bgCamRel = camRelPos;
    if (bgDepth < 0.999999) {
        bgCamRel = reconstructCamRel(uv, bgDepth);
        thickness = clamp(length(bgCamRel) - surfDist, 0.0, 48.0);
    }

    bool isClosedGel = (matId == MAT_TRANSLUCENT_GEL || matId == MAT_SLIME || matId == MAT_HONEY);
    bool isInnerCore = ((materialAttr & 0x10u) != 0u);
    bool isUnderwater = (TranslucentSunDir4.w > 0.5);
    float eyeSkyLight = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
    vec3 rawN = normalize(worldNormal);
    vec3 V = normalize(-camRelPos);
    if (matId == MAT_WATER) {
        // Exact 1x water draw: cull back-faces everywhere (lakes 2x->1x) and inward flip=true quads above water (waterfalls 4x->1x).
        if (dot(rawN, V) < 0.0) {
            discard;
        }
        if (!isUnderwater && ((materialAttr & 0x20u) != 0u)) {
            discard;
        }
    }
    vec3 N = rawN;
    if (isClosedGel && dot(N, V) < 0.0) {
        // Closed gel cubes (ice, slime, honey) discard interior back-faces to eliminate 2x overdraw
        // and bogus flipped-normal sky specular inside nested inner cores.
        discard;
    }
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    float skyLight = clamp(skyLightNorm, 0.0, 1.0);
    vec3 sunDir = normalize(TranslucentSunDir4.xyz);
    float timeSec = TranslucentCamTime4.w;
    vec3 worldPos = TranslucentCamTime4.xyz + camRelPos;
    vec3 texLin = pow(max(tex.rgb, vec3(0.0)), vec3(2.2));

    int froxelZ;
    vec4 surfFog = sampleFroxelFog(uv, surfDist, froxelZ);

    if (matId == MAT_EMISSIVE) {
        float luma = dot(texLin, vec3(0.2126, 0.7152, 0.0722));
        vec3 portalGlow = texLin * (2.60 + 1.40 * luma);
        portalGlow = applyDistanceHorizonFade(portalGlow * surfFog.a + surfFog.rgb, uv, surfDist, froxelZ);
        float a = clamp(tex.a, 0.45, 0.90) * fadeFactor;
        float reactive = clamp(0.85 * fadeFactor, 0.0, 1.0);
        outHdrAdd = vec4(sanitizeHdr(portalGlow * a), reactive);
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - a)), 1.0);
        return;
    }

    vec3 sunColorTint;
    float sunVis = evalSunShadow(camRelPos, N, skyLight, sunColorTint);

    if (matId == MAT_WATER) {
        vec3 Nw = evalWaveNormalAnalytical(worldPos, rawN, V, timeSec, surfDist, isUnderwater);
        bool isHoriz = (abs(rawN.y) > 0.5) || isUnderwater;
        float skyCurve = curveSkyLight(skyLight);
        float skyGate = evalSkyGate(skyLight);
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
        int dimMode = int(floor(TranslucentEnvMeta4.x + 0.5));

        vec2 refrUV = uv;
        float refrDepth = bgDepth;
        if (isHoriz) {
            // Transform world-space wave normal offset into view space (VulkanMod inverted-Y viewport: +view.y -> -uv.y)
            vec3 dNView = mat3(ModelViewMat) * (Nw - rawN);
            float warpScale = isUnderwater
                    ? (0.045 / (surfDist + 1.5))
                    : (clamp(thickness, 0.0, 1.0) * 0.28 / (surfDist + 1.0));
            vec2 candidateUV = clamp(uv + vec2(dNView.x, -dNView.y) * warpScale, vec2(0.002), vec2(0.998));
            float candidateD = texture(GDepth, candidateUV).r;
            bool bgIsSky = (bgDepth >= 0.999999);
            bool candIsSky = (candidateD >= 0.999999);
            bool acceptCand = (candidateD >= gl_FragCoord.z) && (!isUnderwater || (bgIsSky == candIsSky));
            if (acceptCand && isUnderwater && !bgIsSky) {
                vec3 candCamRel = reconstructCamRel(candidateUV, candidateD);
                if (abs(length(candCamRel) - length(bgCamRel)) > 1.5) {
                    acceptCand = false;
                }
            }
            if (acceptCand) {
                refrUV = candidateUV;
                refrDepth = candidateD;
            }
        }

        vec3 refrBgCamRel = bgCamRel;
        float refrThickness = 8.0;
        if (refrDepth < 0.999999) {
            refrBgCamRel = reconstructCamRel(refrUV, refrDepth);
            refrThickness = clamp(length(refrBgCamRel) - surfDist, 0.0, 48.0);
        }
        if (!isHoriz && !isUnderwater) {
            // Avoid measuring 48m of empty air behind a 1-block waterfall column.
            refrThickness = min(refrThickness, probeWaterfallThickness(camRelPos, V));
        }

        vec3 bg = texture(HdrOpaqueBg, refrUV).rgb;
        if (isUnderwater) {
            // Physical Snell's window & Total Internal Reflection with underwater SSR (IOR 1.2 -> theta_c = 56.44 deg, cos=0.5528).
            vec3 refrDir = refract(-V, Nw, 1.2);
            float uwSurfaceGate = max(skyGate, smoothstep(0.05, 0.45, eyeSkyLight));
            float maxW = 1.0 - 0.5 / float(max(froxelZ, 1));
            vec4 farUwFog = texture(FroxelAccum, vec3(uv, maxW));
            vec3 uwAbyss = (dimMode == 0)
                    ? (vec3(0.005, 0.044, 0.092) * mix(0.20, 1.0, dayFactor) * mix(0.03, 1.0, uwSurfaceGate))
                    : (getDimBackdrop(dimMode) * 0.45);
            vec3 uwHorizonCol = uwAbyss * farUwFog.a + farUwFog.rgb;

            vec3 waterCol;
            bool inSnellObj = false;
            if (length(refrDir) > 0.5) {
                vec3 winLit;
                if (refrDepth < 0.999999) {
                    // Real object in AIR above water: bg already has water-segment fog & god-rays -> do NOT double-add!
                    inSnellObj = true;
                    winLit = bg * pow(vec3(0.76, 0.92, 1.00), vec3(min(surfDist, 10.0) * 0.035));
                } else {
                    float cloudTrans;
                    vec3 winCol = evalWaterSkyAndClouds(refrDir, worldPos, timeSec, skyGate, true, cloudTrans);
                    if (dimMode == 0 && SunColorAndElev.w > -0.02) {
                        float sunAlign = max(dot(normalize(refrDir), sunDir), 0.0);
                        float sunGlow = pow(sunAlign, 48.0) * 0.45 + pow(sunAlign, 512.0) * 14.0;
                        winCol += SunColorAndElev.rgb * (sunGlow * 0.35 * cloudTrans * skyGate);
                    }
                    // Light tint on refracted sky & clouds keeps Snell's window bright and readable.
                    vec3 winAbs = pow(vec3(0.32, 0.78, 1.00), vec3(surfDist * 0.035));
                    winLit = winCol * winAbs * mix(1.0, surfFog.a, 0.35) + surfFog.rgb * 0.35;
                }

                // Smooth critical-angle rim transition (cos(56.44 deg) = 0.5528).
                float critEdge = smoothstep(0.62, 0.545, max(dot(Nw, V), 0.0));
                if (critEdge > 0.01) {
                    vec3 R = reflect(-V, Nw);
                    vec4 ssr = traceWaterSSR(camRelPos + rawN * 0.04, R, surfDist, gl_FragCoord.xy, uv);
                    vec3 tirCol = mix(uwHorizonCol, ssr.rgb, ssr.a);
                    float tirDistFade = exp2(-surfDist * 0.040);
                    tirCol = mix(uwHorizonCol, tirCol, tirDistFade);
                    waterCol = mix(winLit, tirCol, critEdge);
                } else {
                    waterCol = winLit;
                }
            } else {
                // Total Internal Reflection: SSR already carries underwater fog -> do NOT double-attenuate!
                vec3 R = reflect(-V, Nw);
                vec4 ssr = traceWaterSSR(camRelPos + rawN * 0.04, R, surfDist, gl_FragCoord.xy, uv);
                vec3 tirCol = mix(uwHorizonCol, ssr.rgb, ssr.a);
                float tirDistFade = exp2(-surfDist * 0.040);
                waterCol = mix(uwHorizonCol, tirCol, tirDistFade);
            }

            // Continuous underwater volumetric god-rays across open sky Snell's window & TIR ceiling only
            // (avoid double-adding god-rays onto trees/bridges in air above water).
            if (dimMode == 0 && !inSnellObj) {
                vec4 bf = texture(BlockFogHalf, uv);
                float bfFrac = clamp(surfDist / max(bf.a, 0.5), 0.0, 1.0);
                waterCol += bf.rgb * bfFrac;
            }

            float shoreAlpha = smoothstep(0.0, 0.06, refrThickness) * fadeFactor;
            float reactive = clamp(0.70 * shoreAlpha, 0.0, 1.0);
            outHdrAdd = vec4(sanitizeHdr(waterCol * shoreAlpha), reactive);
            outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
            return;
        }

        // Above water (Option 4A): unified ocean turquoise-blue matching underwater visual profile.
        int fogMode = int(floor(TranslucentEnvMeta4.y + 0.5));
        vec3 frontBf = marchFrontBlockFog(camRelPos, surfDist, dimMode, fogMode, false);
        float openAir = (skyGate < 0.99) ? max(skyGate, evalVoxelOpenAir4(camRelPos + rawN * 0.12)) : 1.0;
        vec3 biomeTint = clamp(pow(max(vertexColor.rgb, vec3(0.08)), vec3(2.2)), vec3(0.15), vec3(1.0));
        vec3 baseAtt = vec3(0.22, 0.56, 0.76);
        vec3 waterAbs = pow(mix(baseAtt, biomeTint, 0.16), vec3(refrThickness * 0.25));
        float vis = exp2(-refrThickness * 0.19);

        float vDotS = max(dot(-V, sunDir), 0.0);
        vec3 scatterTint = mix(vec3(0.04, 0.48, 0.84), biomeTint, 0.22);
        float scatterSky = max(skyCurve, openAir * 0.55);
        vec3 scatterCol = scatterTint * ((0.036 + 0.048 * vDotS * sunVis) * mix(0.08, 1.0, dayFactor) * scatterSky);

        // Energy-conserving multiplicative caustics peaking at focal depth (~2-5m), zero at shoreline (0..0.95m).
        vec3 cleanBg = max(bg - frontBf, vec3(0.0));
        vec3 litBg = cleanBg * waterAbs;
        float caustDepth = smoothstep(0.95, 2.60, refrThickness) * exp(-max(refrThickness - 2.60, 0.0) * 0.18);
        if (caustDepth > 0.001 && refrDepth < 0.999999 && TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.02) {
            vec3 bgTint;
            float bgSun = evalSunShadow(refrBgCamRel, vec3(0.0, 1.0, 0.0), skyLight, bgTint);
            if (bgSun > 0.01) {
                vec3 rawRefr = refract(-sunDir, vec3(0.0, 1.0, 0.0), 1.0 / 1.2);
                vec3 refrSun = (length(rawRefr) > 0.1) ? normalize(rawRefr) : -sunDir;
                vec3 bedWorld = TranslucentCamTime4.xyz + refrBgCamRel;
                vec2 cUV = bedWorld.xz - (-refrSun.xz / max(-refrSun.y, 0.25)) * bedWorld.y;
                float caust = evalSurfaceCaustics(cUV, timeSec);
                float caustMod = 1.0 + (caust - 0.22) * caustDepth * bgSun * 0.65;
                litBg *= clamp(caustMod, 0.80, 1.75);
            }
        }
        // bg from HdrOpaqueBg already carries opaque fog -> do not add duplicate surfFog here.
        vec3 refrCol = mix(scatterCol, litBg, vis);

        // Hybrid SSR + 8-step voxel fallback (fixes fake bright sky in dark hollows & black voids under platforms).
        vec3 R = reflect(-V, Nw);
        vec4 ssr = traceWaterSSR(camRelPos + rawN * 0.03, R, surfDist, gl_FragCoord.xy, uv);
        float cloudTrans = 1.0;
        float voxelSkyVis = 1.0;
        vec3 refl;
        if (ssr.a < 0.99) {
            vec3 voxRefl = traceWaterVoxelRefl(camRelPos + rawN * 0.08, R, dayFactor, max(skyLight, openAir * 0.6), voxelSkyVis);
            float reflSkyGate = openAir * voxelSkyVis;
            vec3 skyFallback = (voxelSkyVis > 0.5)
                    ? evalWaterSkyAndClouds(R, worldPos, timeSec, reflSkyGate, false, cloudTrans)
                    : voxRefl;
            refl = mix(skyFallback, ssr.rgb, ssr.a);
        } else {
            refl = ssr.rgb;
        }

        // Sharp GGX sun sparkles dancing across high-frequency elongated wind ripples.
        vec3 sunGlint = vec3(0.0);
        if (dimMode == 0 && SunColorAndElev.w > -0.02 && openAir > 0.001 && voxelSkyVis > 0.5 && sunVis > 0.001) {
            float ggx = evalWaterSunGGX(Nw, V, sunDir, 0.036);
            sunGlint = SunColorAndElev.rgb * (ggx * sunVis * openAir * cloudTrans * (1.0 - ssr.a) * 1.35);
        }

        // Shimmering visible torch / lantern / lava GGX glints from LightGrid.
        vec3 blockSpec = evalWaterLightGridSpec(camRelPos, rawN, Nw, V, ssr.a);

        float ndotv = max(dot(Nw, V), 0.001);
        float fresnel = 0.02 + 0.98 * fresnelPow5(ndotv);
        float rLen = length(refrCol);
        float lLen = length(refl);
        float diff = (rLen + lLen > 1e-4) ? ((rLen - lLen) / (rLen + lLen)) : 0.0;
        diff = sign(diff) * sqrt(abs(diff));
        fresnel = clamp(fresnel + 0.55 * diff * (1.0 - fresnel) * fresnel, 0.02, 0.95);

        vec3 waterCol = mix(refrCol, refl, fresnel) + sunGlint + blockSpec;
        waterCol = applyDistanceHorizonFade(waterCol + frontBf, uv, surfDist, froxelZ);
        float shoreAlpha = smoothstep(0.0, 0.08, refrThickness) * fadeFactor;
        float reactive = clamp(0.70 * shoreAlpha, 0.0, 1.0);
        outHdrAdd = vec4(sanitizeHdr(waterCol * shoreAlpha), reactive);
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
        return;
    }

    int envDimMode = int(floor(TranslucentEnvMeta4.x + 0.5));
    int envFogMode = int(floor(TranslucentEnvMeta4.y + 0.5));
    vec3 frontBf = marchFrontBlockFog(camRelPos, surfDist, envDimMode, envFogMode, isUnderwater);
    vec3 ircIrr = sampleIrcAir(camRelPos, N);
    bool isSlimeOrHoney = (matId == MAT_SLIME || matId == MAT_HONEY);
    float rawSunNdotL = dot(N, sunDir);
    float sunDiff = isSlimeOrHoney ? clamp((rawSunNdotL + 0.35) / 1.35, 0.0, 1.0) : max(rawSunNdotL, 0.0);
    vec3 sunIrr = SunColorAndElev.rgb * sunColorTint * (sunDiff * sunVis);
    vec3 blockIrr = evalLightGrid(camRelPos, N, isSlimeOrHoney);

    if (matId == MAT_STAINED_GLASS) {
        vec3 T = mix(vec3(1.0), texLin, clamp(tex.a * 1.15, 0.30, 0.90));

        float ndotv = max(dot(N, V), 0.001);
        float fresnel = 0.04 + 0.96 * fresnelPow5(ndotv);
        vec3 R = reflect(-V, N);
        vec3 refl = sampleSkyReflection(R, skyLight, sunVis) + ircIrr * 0.25;
        vec3 surfScatter = texLin * (sunIrr + blockIrr + ircIrr) * 0.14;

        vec3 add = (surfScatter + refl * clamp(fresnel, 0.04, 0.65)) * surfFog.a
                + (surfFog.rgb + frontBf) * (vec3(1.0) - T);
        vec3 horizonHaze;
        float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, horizonHaze);
        vec3 addTotal = add * farFade + horizonHaze * (1.0 - farFade);
        vec3 mulTotal = mix(vec3(1.0), T * farFade, fadeFactor);
        float reactive = clamp(0.40 * fadeFactor, 0.0, 1.0);
        outHdrAdd = vec4(sanitizeHdr(addTotal * fadeFactor), reactive);
        outHdrMul = vec4(sanitizeMul(mulTotal), 1.0);
        return;
    }

    if (isSlimeOrHoney) {
        bool isHoney = (matId == MAT_HONEY);
        // Block-scale optical thickness so cubes sitting on sunlit stone never look paper-thin.
        vec3 baseAbs = isHoney ? vec3(0.55, 1.25, 2.85) : vec3(1.85, 0.65, 2.15);
        float optThick = isInnerCore ? 1.65 : clamp(thickness, 0.35, 1.15);
        vec3 gelTrans = exp(-baseAbs * optThick);

        float ndotv = max(dot(N, V), 0.001);
        float fresnel = 0.04 + 0.96 * fresnelPow5(ndotv);
        vec3 R = reflect(-V, N);
        vec3 H = normalize(V + sunDir);
        float clearcoat = (pow(max(dot(N, H), 0.0), 48.0) * 0.45 + pow(max(dot(N, H), 0.0), 160.0) * 1.15) * sunVis;
        vec3 refl = isInnerCore
                ? (sampleSkyReflection(R, skyLight, sunVis) * 0.12)
                : (sampleSkyReflection(R, skyLight, sunVis) * clamp(fresnel, 0.06, 0.65)
                   + SunColorAndElev.rgb * sunColorTint * (clearcoat * (0.45 + 0.55 * fresnel)));

        // Forward backlit subsurface scattering gives jelly/amber warmth against sunlight.
        float sssPhase = pow(clamp(dot(V, -sunDir), 0.0, 1.0), 4.0) * 0.65 + 0.18;
        vec3 sss = texLin * (SunColorAndElev.rgb * sunColorTint * (sssPhase * sunVis * (isInnerCore ? 0.40 : 0.65)));

        float diffScale = isInnerCore ? 0.95 : 0.62;
        vec3 diffuseLit = texLin * (sunIrr + blockIrr + ircIrr * 0.95 + vec3(0.005)) * diffScale + sss;

        vec3 add = (diffuseLit + refl) * surfFog.a + (surfFog.rgb + frontBf) * (vec3(1.0) - gelTrans);
        vec3 horizonHaze;
        float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, horizonHaze);
        float gelFade = (isInnerCore ? (isHoney ? 0.88 : 0.84) : (isHoney ? 0.62 : 0.58)) * fadeFactor;
        vec3 addTotal = add * farFade + horizonHaze * (1.0 - farFade);
        vec3 mulTotal = mix(vec3(1.0), gelTrans * farFade, gelFade);
        float reactive = clamp(0.45 * gelFade, 0.0, 1.0);
        outHdrAdd = vec4(sanitizeHdr(addTotal * gelFade), reactive);
        outHdrMul = vec4(sanitizeMul(mulTotal), 1.0);
        return;
    }

    // MAT_TRANSLUCENT_GEL (ice / frosted ice): crisp cool refraction & reflection
    vec3 absorbCoeff = clamp(vec3(1.0) - texLin, vec3(0.08), vec3(0.95));
    vec3 gelTrans = exp(-absorbCoeff * clamp(thickness * 0.95, 0.35, 2.2));

    float ndotv = max(dot(N, V), 0.001);
    float fresnel = 0.045 + 0.955 * fresnelPow5(ndotv);
    vec3 R = reflect(-V, N);
    vec3 refl = sampleSkyReflection(R, skyLight, sunVis) + ircIrr * 0.25;
    vec3 diffuseLit = texLin * (sunIrr + blockIrr + ircIrr * 0.90 + vec3(0.005)) * 0.48;

    vec3 add = (diffuseLit + refl * clamp(fresnel, 0.04, 0.65)) * surfFog.a
            + (surfFog.rgb + frontBf) * (vec3(1.0) - gelTrans);
    vec3 horizonHaze;
    float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, horizonHaze);
    float gelFade = clamp(tex.a * 1.1, 0.55, 0.94) * fadeFactor;
    vec3 addTotal = add * farFade + horizonHaze * (1.0 - farFade);
    vec3 mulTotal = mix(vec3(1.0), gelTrans * farFade, gelFade);
    float reactive = clamp(0.45 * gelFade, 0.0, 1.0);
    outHdrAdd = vec4(sanitizeHdr(addTotal * gelFade), reactive);
    outHdrMul = vec4(sanitizeMul(mulTotal), 1.0);
}
