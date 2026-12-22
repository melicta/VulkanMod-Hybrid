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
};

layout (binding = 3) uniform sampler2D Sampler0;
layout (binding = 4) uniform sampler2D HdrOpaqueBg;
layout (binding = 5) uniform sampler2D GDepth;
layout (binding = 6) uniform sampler2D ShadowMap;
layout (binding = 7) uniform sampler2D ColoredShadowMap;
layout (binding = 8) uniform sampler3D InIrc;
layout (binding = 11) uniform sampler3D FroxelAccum;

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

float curveTop(float x) {
    float t = x - 1.0;
    return 1.0 - t * t;
}

float waterHash21(ivec2 p) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float waterNoise2D(vec2 p) {
    ivec2 i = ivec2(floor(p));
    vec2 f = p - vec2(i);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = waterHash21(i);
    float b = waterHash21(i + ivec2(1, 0));
    float c = waterHash21(i + ivec2(0, 1));
    float d = waterHash21(i + ivec2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// IterationRP-inspired 5-octave golden-angle rotated domain-warped wave heightfield.
float evalWaveHeight(vec3 wavePos, float timeSec, bool detail, float detailFade) {
    vec2 waveTime = vec2(timeSec * 0.42, timeSec * 0.14);
    vec2 waveCoord = (wavePos.xz - wavePos.y * 0.1) * 0.36;

    float bw = waterNoise2D(wavePos.xz * 0.085 + waveTime * 0.15);

    float wave = 0.0;
    wave += waterNoise2D(waveCoord * vec2(1.0, 0.6) + waveTime + bw * 0.45) * 16.0;

    waveCoord = ROT_GA * (waveCoord * 2.0);
    wave += curveTop(waterNoise2D(waveCoord * vec2(1.0, 0.32) - waveTime - bw * 0.32)) * 12.0;

    if (detail && detailFade > 0.01) {
        float distortion = wave * 0.022;
        waveCoord += waveTime * -0.2;

        waveCoord = ROT_GA * (waveCoord * 1.8);
        float d1 = waterNoise2D(waveCoord * vec2(1.0, 0.45) + waveTime + distortion) * 2.2;

        waveCoord = ROT_GA * (waveCoord * 1.4);
        float d2 = waterNoise2D(waveCoord * vec2(1.0, 0.45) + waveTime + distortion) * 0.90;

        waveCoord = ROT_GA * (waveCoord * 1.4);
        float d3 = waterNoise2D(waveCoord * vec2(1.0, 0.65) + waveTime + distortion) * 1.35;

        wave += (d1 + d2 + d3) * detailFade;
    }

    float calmMask = clamp(bw * 2.0 - 0.65, 0.0, 1.0) * 0.65 + 0.35;
    return (1.0 - wave * (1.0 / 32.0)) * calmMask;
}

vec3 evalWaveParallax(vec3 wavePos, vec3 viewDirFromCam, float timeSec) {
    float invY = -1.0 / min(viewDirFromCam.y, -0.22);
    vec2 stepXZ = viewDirFromCam.xz * invY * 0.11;
    vec3 p = vec3(wavePos.x - stepXZ.x * 2.0, wavePos.y, wavePos.z - stepXZ.y * 2.0);
    for (int i = 0; i < 4; ++i) {
        float s = float(i) - 1.5;
        vec3 candidate = vec3(wavePos.x + stepXZ.x * s, wavePos.y, wavePos.z + stepXZ.y * s);
        float ch = evalWaveHeight(candidate, timeSec, false, 0.0);
        p = candidate;
        if (ch > 0.55 - float(i) * 0.12) {
            break;
        }
    }
    return p;
}

vec3 evalWaveNormal(vec3 wavePos, vec3 baseN, float timeSec, float surfDist) {
    float detailFade = smoothstep(85.0, 12.0, surfDist);
    float distFade = smoothstep(145.0, 14.0, surfDist);
    if (distFade <= 0.005) {
        return baseN;
    }
    const float eps = 0.09;
    if (abs(baseN.y) > 0.5) {
        float h0 = evalWaveHeight(wavePos, timeSec, true, detailFade);
        float hx = evalWaveHeight(wavePos + vec3(eps, 0.0, 0.0), timeSec, true, detailFade);
        float hz = evalWaveHeight(wavePos + vec3(0.0, 0.0, eps), timeSec, true, detailFade);
        float strength = 1.65 * distFade;
        vec2 slope = vec2(h0 - hx, h0 - hz) * (strength / eps * 0.08);
        return normalize(baseN + vec3(slope.x, 0.0, slope.y));
    }
    // Gentle vertical ripple on flowing waterfall side faces
    vec2 sp = vec2(wavePos.x + wavePos.z, wavePos.y - timeSec * 1.15) * 1.35;
    float s0 = waterNoise2D(sp);
    float sx = waterNoise2D(sp + vec2(0.18, 0.0));
    float sy = waterNoise2D(sp + vec2(0.0, 0.18));
    vec3 tangent = normalize(cross(vec3(0.0, 1.0, 0.0), baseN));
    return normalize(baseN + (tangent * (s0 - sx) + vec3(0.0, 1.0, 0.0) * (s0 - sy)) * (0.28 * distFade));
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
    float rawElev = SunColorAndElev.w;
    float dayFactor = clamp((rawElev + 0.08) * 2.5, 0.0, 1.0);
    vec3 horizon = mix(vec3(0.03, 0.05, 0.12), vec3(0.58, 0.72, 0.90), dayFactor);
    vec3 zenith = mix(vec3(0.015, 0.025, 0.07), vec3(0.24, 0.46, 0.82), dayFactor);
    vec3 sky = mix(horizon, zenith, clamp(R.y * 0.85 + 0.15, 0.0, 1.0));
    float visMask = mix(0.08, 1.0, clamp(skyLight * 1.1, 0.0, 1.0));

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
    return sky * visMask + sunDisc;
}

// Physical refraction-convergence caustics via 2D Laplacian of rotated wave heightfield
// (convex wave crests focus refracted sunlight into organic caustic filaments; zero checkerboard periodicity).
float evalWaterCaustics(vec3 bedWorldPos, vec3 sunDir, float timeSec) {
    float sunY = max(sunDir.y, 0.28);
    vec2 cPos = bedWorldPos.xz - (sunDir.xz / sunY) * bedWorldPos.y;
    const float e = 0.22;
    float h0 = evalWaveHeight(vec3(cPos.x, 0.0, cPos.y), timeSec, false, 0.0);
    float hpx = evalWaveHeight(vec3(cPos.x + e, 0.0, cPos.y), timeSec, false, 0.0);
    float hmx = evalWaveHeight(vec3(cPos.x - e, 0.0, cPos.y), timeSec, false, 0.0);
    float hpz = evalWaveHeight(vec3(cPos.x, 0.0, cPos.y + e), timeSec, false, 0.0);
    float hmz = evalWaveHeight(vec3(cPos.x, 0.0, cPos.y - e), timeSec, false, 0.0);
    float conv1 = clamp((4.0 * h0 - hpx - hmx - hpz - hmz) * 4.8, 0.0, 1.8);

    // Second rotated ripple scale breaks up large cells into shimmering natural webs
    vec2 c2 = ROT_GA * cPos * 1.85;
    const float e2 = 0.18;
    float g0 = waterNoise2D(c2 + vec2(timeSec * 0.52, -timeSec * 0.31));
    float gpx = waterNoise2D(c2 + vec2(e2 + timeSec * 0.52, -timeSec * 0.31));
    float gmx = waterNoise2D(c2 + vec2(-e2 + timeSec * 0.52, -timeSec * 0.31));
    float gpz = waterNoise2D(c2 + vec2(timeSec * 0.52, e2 - timeSec * 0.31));
    float gmz = waterNoise2D(c2 + vec2(timeSec * 0.52, -e2 - timeSec * 0.31));
    float conv2 = clamp((4.0 * g0 - gpx - gmx - gpz - gmz) * 5.2, 0.0, 1.4);

    float web = conv1 + conv2 * 0.42;
    return web * (0.45 + 0.35 * web) * 0.52;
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
    vec3 N = normalize(worldNormal);
    vec3 V = normalize(-camRelPos);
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
    vec3 ircIrr = sampleIrcAir(camRelPos, N);

    if (matId == MAT_WATER) {
        vec3 wavePos = worldPos;
        if (abs(N.y) > 0.85 && surfDist < 32.0) {
            wavePos = evalWaveParallax(wavePos, -V, timeSec);
        }
        vec3 Nw = evalWaveNormal(wavePos, N, timeSec, surfDist);

        // Transform world-space wave normal offset into view space (VulkanMod inverted-Y viewport: +view.y -> -uv.y)
        vec3 dNView = mat3(ModelViewMat) * (Nw - N);
        vec2 refrUV = clamp(uv + vec2(dNView.x, -dNView.y) * (min(thickness, 4.0) * 0.022), vec2(0.002), vec2(0.998));
        float refrDepth = texture(GDepth, refrUV).r;
        if (refrDepth < gl_FragCoord.z) {
            refrUV = uv;
            refrDepth = bgDepth;
        }

        vec3 refrBgCamRel = bgCamRel;
        float refrThickness = 8.0;
        if (refrDepth < 0.999999) {
            refrBgCamRel = reconstructCamRel(refrUV, refrDepth);
            refrThickness = clamp(length(refrBgCamRel) - surfDist, 0.0, 48.0);
        }

        vec3 bg = texture(HdrOpaqueBg, refrUV).rgb;
        bool isUnderwater = (TranslucentSunDir4.w > 0.5);
        if (isUnderwater) {
            // Snell's window & total internal reflection when looking up from underwater (cos(theta_c) ~= 0.661)
            float cosTheta = abs(dot(Nw, V));
            float critical = smoothstep(0.65, 0.72, cosTheta);
            vec3 lookDir = -V;
            vec3 skyDir = normalize(vec3(lookDir.x, max(lookDir.y, 0.05), lookDir.z));
            vec3 refractedSky = mix(bg, sampleSkyReflection(skyDir, skyLight, sunVis) * 0.95 + bg * 0.25, 0.55);
            vec3 R = reflect(-V, Nw);
            vec3 tirRefl = mix(vec3(0.012, 0.055, 0.11), sampleSkyReflection(R, skyLight, sunVis) * 0.22, 0.35) + ircIrr * 0.15;
            vec3 waterCol = mix(tirRefl, refractedSky, critical);
            waterCol = waterCol * surfFog.a + surfFog.rgb;
            float shoreAlpha = smoothstep(0.0, 0.08, refrThickness) * fadeFactor;
            float reactive = clamp(0.70 * shoreAlpha, 0.0, 1.0);
            outHdrAdd = vec4(sanitizeHdr(waterCol * shoreAlpha), reactive);
            outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
            return;
        }

        // IterationRP-inspired Beer-Lambert absorption + biome tint + turquoise volumetric scattering
        vec3 biomeTint = clamp(pow(max(vertexColor.rgb, vec3(0.08)), vec3(2.2)), vec3(0.15), vec3(1.0));
        vec3 baseAtt = vec3(0.35, 0.13, 0.11);
        vec3 waterAtt = mix(baseAtt, mix(vec3(0.42), vec3(0.08), biomeTint) * 1.15, 0.22);
        vec3 waterAbs = exp2(-waterAtt * refrThickness);

        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
        float scatterAmt = 1.0 - exp2(-refrThickness * 0.20);
        vec3 scatterColor = mix(vec3(0.10, 0.60, 1.00), biomeTint, 0.25);
        float vDotS = max(dot(-V, sunDir), 0.0);
        vec3 waterScatter = scatterColor * ((0.032 + 0.048 * vDotS * sunVis) * mix(0.12, 1.0, dayFactor) * mix(0.20, 1.0, skyLight));
        bg = bg * waterAbs + waterScatter * scatterAmt * surfFog.a + surfFog.rgb * (vec3(1.0) - waterAbs);

        if (refrDepth < 0.999999 && refrThickness > 0.06 && TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.02) {
            vec3 bgTint;
            float bgSun = evalSunShadow(refrBgCamRel, vec3(0.0, 1.0, 0.0), skyLight, bgTint);
            if (bgSun > 0.001) {
                float depthEnv = smoothstep(0.08, 0.85, refrThickness) * exp(-refrThickness * 0.11);
                float bedLum = clamp(dot(bg, vec3(0.2126, 0.7152, 0.0722)) * 2.4 + 0.18, 0.18, 1.15);
                float caustics = evalWaterCaustics(TranslucentCamTime4.xyz + refrBgCamRel, sunDir, timeSec);
                bg += SunColorAndElev.rgb * bgTint * (caustics * depthEnv * bedLum * bgSun * waterAbs * surfFog.a * 0.42);
            }
        }

        float ndotv = max(dot(Nw, V), 0.001);
        float fresnel = 0.02 + 0.98 * fresnelPow5(ndotv);
        vec3 R = reflect(-V, Nw);
        vec3 refl = (sampleSkyReflection(R, skyLight, sunVis) + ircIrr * 0.35) * surfFog.a + surfFog.rgb;

        vec3 waterCol = mix(bg, refl, clamp(fresnel, 0.02, 0.92));
        waterCol = applyDistanceHorizonFade(waterCol, uv, surfDist, froxelZ);
        float shoreAlpha = smoothstep(0.0, 0.08, refrThickness) * fadeFactor;
        float reactive = clamp(0.70 * shoreAlpha, 0.0, 1.0);
        outHdrAdd = vec4(sanitizeHdr(waterCol * shoreAlpha), reactive);
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
        return;
    }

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
                + surfFog.rgb * (vec3(1.0) - T);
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
        vec3 diffuseLit = texLin * (sunIrr + blockIrr + ircIrr * 0.95 + vec3(0.025)) * diffScale + sss;

        vec3 add = (diffuseLit + refl) * surfFog.a + surfFog.rgb * (vec3(1.0) - gelTrans);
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
    vec3 diffuseLit = texLin * (sunIrr + blockIrr + ircIrr * 0.90 + vec3(0.02)) * 0.48;

    vec3 add = (diffuseLit + refl * clamp(fresnel, 0.04, 0.65)) * surfFog.a
            + surfFog.rgb * (vec3(1.0) - gelTrans);
    vec3 horizonHaze;
    float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, horizonHaze);
    float gelFade = clamp(tex.a * 1.1, 0.55, 0.94) * fadeFactor;
    vec3 addTotal = add * farFade + horizonHaze * (1.0 - farFade);
    vec3 mulTotal = mix(vec3(1.0), gelTrans * farFade, gelFade);
    float reactive = clamp(0.45 * gelFade, 0.0, 1.0);
    outHdrAdd = vec4(sanitizeHdr(addTotal * gelFade), reactive);
    outHdrMul = vec4(sanitizeMul(mulTotal), 1.0);
}
