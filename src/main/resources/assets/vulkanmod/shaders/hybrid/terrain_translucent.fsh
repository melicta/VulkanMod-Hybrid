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
    vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float mapZ = texture(ShadowMap, suv).r;
    if (mapZ >= 0.99999 && skyLight < 0.15) {
        return smoothstep(0.05, 0.45, skyLight);
    }
    float vis = ((ndc.z - 0.00065) <= mapZ) ? 1.0 : 0.0;
    if (TranslucentRenderSize4.z > 0.5 && vis > 0.01) {
        colorTint = texture(ColoredShadowMap, suv).rgb;
    }
    return vis;
}

vec3 evalLightGrid(vec3 posCamRel, vec3 N) {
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
        float ndotl = max(dot(N, toL / dist), 0.0);
        if (ndotl <= 0.0) {
            continue;
        }
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float window = clamp(1.0 - r4, 0.0, 1.0);
        window *= window;
        accum += l.colorAndPower.rgb * (l.colorAndPower.w * 0.28 * ndotl * window / max(dist2, 0.5));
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

float evalWaterCaustics(vec3 worldPos, float timeSec) {
    vec2 p = worldPos.xz * 1.45;
    float a = sin(p.x * 2.1 + timeSec * 1.8) * cos(p.y * 2.3 - timeSec * 1.4);
    float b = sin((p.x + p.y) * 1.9 - timeSec * 1.3) * cos((p.x - p.y) * 2.0 + timeSec * 1.6);
    float c = clamp(0.5 + 0.5 * (a + b), 0.0, 1.0);
    return (c * c * c) * 0.55;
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
    if (dimMode == 1 || dimMode == 2) {
        float renderDistBlocks = (TranslucentEnvMeta4.w > 0.0) ? TranslucentEnvMeta4.w : 256.0;
        float horizonStart = (dimMode == 1)
                ? max(renderDistBlocks * 0.45, 48.0)
                : max(renderDistBlocks * 0.65, 64.0);
        float falloff = (dimMode == 1) ? 0.016 : 0.010;
        float farFade = exp(-max(dist - horizonStart, 0.0) * falloff);
        if (farFade >= 0.999) {
            haze = vec3(0.0);
            return 1.0;
        }
        float maxW = 1.0 - 0.5 / float(max(froxelZ, 1));
        vec4 skyFog = texture(FroxelAccum, vec3(uv, maxW));
        haze = getDimBackdrop(dimMode) * skyFog.a + skyFog.rgb;
        return farFade;
    }

    float farFade = exp(-max(dist - 210.0, 0.0) * 0.0055);
    if (farFade >= 0.999) {
        haze = vec3(0.0);
        return 1.0;
    }
    float maxW = 1.0 - 0.5 / float(max(froxelZ, 1));
    vec4 skyFog = texture(FroxelAccum, vec3(uv, maxW));
    vec3 horizonDir = normalize(vec3(camRelPos.x, max(camRelPos.y, 0.015), camRelPos.z));
    float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
    vec3 horizon = mix(vec3(0.03, 0.045, 0.11), vec3(0.55, 0.72, 0.94), dayFactor);
    vec3 zenith = mix(vec3(0.012, 0.02, 0.065), vec3(0.18, 0.42, 0.88), dayFactor);
    vec3 horizonSky = mix(horizon, zenith, pow(clamp(horizonDir.y, 0.0, 1.0), 0.58));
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

    vec3 N = normalize(worldNormal);
    vec3 V = normalize(-camRelPos);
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
        vec3 Nw = N;
        if (abs(N.y) > 0.5) {
            float wx = sin(worldPos.x * 2.8 + timeSec * 2.4) * 0.045 + cos(worldPos.z * 3.7 - timeSec * 1.9) * 0.032;
            float wz = cos(worldPos.z * 3.1 + timeSec * 2.1) * 0.045 + sin(worldPos.x * 4.2 + timeSec * 1.7) * 0.030;
            Nw = normalize(N + vec3(wx, 0.0, wz));
        }

        // Transform world-space wave normal offset into view space (VulkanMod inverted-Y viewport: +view.y -> -uv.y)
        vec3 dNView = mat3(ModelViewMat) * (Nw - N);
        vec2 refrUV = clamp(uv + vec2(dNView.x, -dNView.y) * (min(thickness, 4.0) * 0.018), vec2(0.002), vec2(0.998));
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

        vec3 waterAbs = exp(-vec3(0.26, 0.09, 0.045) * refrThickness);
        bg = bg * waterAbs + surfFog.rgb * (vec3(1.0) - waterAbs);

        if (refrDepth < 0.999999 && refrThickness > 0.05 && TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.02) {
            vec3 bgTint;
            float bgSun = evalSunShadow(refrBgCamRel, vec3(0.0, 1.0, 0.0), skyLight, bgTint);
            if (bgSun > 0.001) {
                float caustics = evalWaterCaustics(TranslucentCamTime4.xyz + refrBgCamRel, timeSec);
                bg += SunColorAndElev.rgb * bgTint * (caustics * bgSun * waterAbs * surfFog.a * 0.35);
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

    vec3 sunIrr = SunColorAndElev.rgb * sunColorTint * (max(dot(N, sunDir), 0.0) * sunVis);
    vec3 blockIrr = evalLightGrid(camRelPos, N);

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

    // MAT_TRANSLUCENT_GEL (slime, honey, ice)
    vec3 absorbCoeff = clamp(vec3(1.0) - texLin, vec3(0.05), vec3(0.95));
    vec3 gelTrans = exp(-absorbCoeff * clamp(thickness * 0.95, 0.35, 2.2));

    float ndotv = max(dot(N, V), 0.001);
    float fresnel = 0.035 + 0.965 * fresnelPow5(ndotv);
    vec3 R = reflect(-V, N);
    vec3 refl = sampleSkyReflection(R, skyLight, sunVis) + ircIrr * 0.25;
    vec3 diffuseLit = texLin * (sunIrr + blockIrr + ircIrr * 0.90 + vec3(0.02)) * 0.42;

    vec3 add = (diffuseLit + refl * clamp(fresnel, 0.03, 0.60)) * surfFog.a
            + surfFog.rgb * (vec3(1.0) - gelTrans);
    vec3 horizonHaze;
    float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, horizonHaze);
    float gelFade = clamp(tex.a * 1.1, 0.55, 0.96) * fadeFactor;
    vec3 addTotal = add * farFade + horizonHaze * (1.0 - farFade);
    vec3 mulTotal = mix(vec3(1.0), gelTrans * farFade, gelFade);
    float reactive = clamp(0.45 * gelFade, 0.0, 1.0);
    outHdrAdd = vec4(sanitizeHdr(addTotal * gelFade), reactive);
    outHdrMul = vec4(sanitizeMul(mulTotal), 1.0);
}
