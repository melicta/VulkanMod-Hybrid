#ifndef HYBRID_CLOUDS_COMMON_GLSL
#define HYBRID_CLOUDS_COMMON_GLSL

#include "hybrid/common.glsl"
#include "hybrid/atmosphere_physical.glsl"

// Unified 4-level volumetric cloud math, spherical shell intersection,
// HG-Draine Mie phase function (Jendersie & d'Eon, SIGGRAPH 2023),
// 3-octave Wrenninge/Hillaire multi-scattering + Nubis^3 powder glow,
// and Beer Shadow Map sampling.
// Pure leaf functions: NO bindings, NO imageStore.

struct CloudEvalContext {
    float macroOriginY;
    float macroHeightM;
    vec2 macroAnchorXZ;
    float macroExtentXZ;
    vec2 weatherOriginXZ;
    vec2 windOffsetXZ;
    vec2 windShearXZ;
    float coverageBias;
    float weatherExtentM;
    float shapeScale;
    float detailScale;
    float capeGlobal;
};

CloudEvalContext makeCloudEvalContext(
    float macroOriginY,
    float macroHeightM,
    vec2 macroAnchorXZ,
    float macroExtentXZ,
    vec2 weatherOriginXZ,
    vec2 windOffsetXZ,
    vec2 windShearXZ,
    float coverageBias
) {
    CloudEvalContext ctx;
    ctx.macroOriginY = macroOriginY;
    ctx.macroHeightM = macroHeightM;
    ctx.macroAnchorXZ = macroAnchorXZ;
    ctx.macroExtentXZ = macroExtentXZ;
    ctx.weatherOriginXZ = weatherOriginXZ;
    ctx.windOffsetXZ = windOffsetXZ;
    ctx.windShearXZ = windShearXZ;
    ctx.coverageBias = coverageBias;
    ctx.weatherExtentM = 16384.0;
    ctx.shapeScale = 1.0 / 1600.0;
    ctx.detailScale = 1.0 / 140.0;
    ctx.capeGlobal = 0.35;
    return ctx;
}

float cloudRemap(float v, float lo0, float hi0, float lo1, float hi1) {
    float denom = hi0 - lo0;
    if (abs(denom) < 1e-6) {
        return lo1;
    }
    float t = clamp((v - lo0) / denom, 0.0, 1.0);
    return mix(lo1, hi1, t);
}

// Spherical cloud shell intersection handling camera below, inside, and above the shell.
// All inputs/outputs are in planetary kilometers centered at Earth origin.
bool intersectCloudShell(
    vec3 roPlanetKm,
    vec3 rd,
    float botRadiusKm,
    float topRadiusKm,
    out float tNearKm,
    out float tFarKm
) {
    tNearKm = 0.0;
    tFarKm = 0.0;

    float r2 = dot(roPlanetKm, roPlanetKm);
    float rBot2 = botRadiusKm * botRadiusKm;
    float rTop2 = topRadiusKm * topRadiusKm;
    float b = dot(roPlanetKm, rd);

    float discTop = b * b - (r2 - rTop2);
    if (discTop < 0.0) {
        return false;
    }
    float sTop = sqrt(max(discTop, 0.0));
    float tTop0 = -b - sTop;
    float tTop1 = -b + sTop;
    if (tTop1 <= 0.0) {
        return false;
    }

    float discBot = b * b - (r2 - rBot2);
    float sBot = (discBot >= 0.0) ? sqrt(max(discBot, 0.0)) : 0.0;
    float tBot0 = -b - sBot;
    float tBot1 = -b + sBot;

    if (r2 < rBot2) {
        // Camera below shell: enter inner sphere going outward, exit outer sphere.
        tNearKm = max(tBot1, 0.0);
        tFarKm = tTop1;
        return tFarKm > tNearKm;
    } else if (r2 <= rTop2) {
        // Camera inside shell: march from origin to inner boundary (if looking down) or outer sphere.
        tNearKm = 0.0;
        if (discBot >= 0.0 && tBot0 >= 0.0 && b < 0.0) {
            tFarKm = tBot0;
        } else {
            tFarKm = tTop1;
        }
        return tFarKm > 0.0;
    } else {
        // Camera above shell: enter outer sphere, exit at inner sphere (if hit) or far outer sphere.
        if (tTop0 <= 0.0) {
            return false;
        }
        tNearKm = tTop0;
        if (discBot >= 0.0 && tBot0 > 0.0) {
            tFarKm = tBot0;
        } else {
            tFarKm = tTop1;
        }
        return tFarKm > tNearKm;
    }
}

// Continuous morphological vertical profile blending across:
//   0.00 = Stratus (St), 0.35 = Stratocumulus (Sc),
//   0.65 = Cumulus (Cu), 1.00 = Cumulonimbus (Cb with anvil broadening for h > 0.75).
float evalCloudHeightProfile(float h, float cloudType, float cape) {
    float hc = clamp(h, 0.0, 1.0);
    float ct = clamp(cloudType, 0.0, 1.0);
    float c = clamp(cape, 0.0, 1.0);

    float pSt = smoothstep(0.03, 0.10, hc) * smoothstep(0.32, 0.20, hc);
    float pSc = smoothstep(0.06, 0.16, hc) * smoothstep(0.48, 0.32, hc);
    float pCu = smoothstep(0.10, 0.22, hc) * smoothstep(0.76, 0.50, hc);

    // Cb: strong vertical column plus wide anvil crown above h = 0.75 scaled by CAPE.
    float cbColumn = smoothstep(0.06, 0.14, hc) * smoothstep(0.98, 0.84, hc);
    float cbAnvil = smoothstep(0.73, 0.82, hc) * smoothstep(0.99, 0.90, hc) * (0.65 + 0.35 * c);
    float pCb = clamp(max(cbColumn * (0.85 + 0.15 * c), cbAnvil * 1.10), 0.0, 1.0);

    if (ct <= 0.35) {
        return mix(pSt, pSc, ct / 0.35);
    } else if (ct <= 0.65) {
        return mix(pSc, pCu, (ct - 0.35) / 0.30);
    } else {
        return mix(pCu, pCb, (ct - 0.65) / 0.35);
    }
}

// 4-level cloud density evaluation:
//   Level 1: 3D macro volume blended over distXZ in [1700, 2000] m into 2D weatherMap
//   Level 2: 128^3 Perlin-Worley + Worley FBM shaping (skipped if D_macro <= 0.005)
//   Level 3: 64^3 Worley erosion warped by curlNoise2D, fading [9000, 12000] m
//   Level 4: micro-detail .a channel for distCam < 1800 m, fading [900, 1800] m
float evalCloudDensity4Level(
    vec3 posW,
    vec3 camW,
    float distCam,
    CloudEvalContext ctx,
    sampler3D macroVol,
    sampler2D weatherMap,
    sampler3D shape3D,
    sampler3D detail3D,
    sampler2D curl2D,
    out float outDimProfile,
    out float outHeightFrac,
    out float outStormAO,
    out float outPrecipPot,
    out float outAnvilMask
) {
    outDimProfile = 0.0;
    outHeightFrac = 0.0;
    outStormAO = 1.0;
    outPrecipPot = 0.0;
    outAnvilMask = 0.0;

    float invH = 1.0 / max(ctx.macroHeightM, 1.0);
    float h = (posW.y - ctx.macroOriginY) * invH;
    if (h <= 0.0 || h >= 1.0) {
        return 0.0;
    }
    outHeightFrac = h;

    vec2 shearDisp = ctx.windShearXZ * (pow(h, 1.5) * 320.0);
    vec2 shearedXZ = posW.xz - shearDisp;

    float weatherExt = max(ctx.weatherExtentM, 1.0);
    vec2 wUv = (shearedXZ - ctx.weatherOriginXZ) / weatherExt;
    vec4 wTex = textureLod(weatherMap, wUv, 0.0);

    float cov2D = clamp(wTex.r + ctx.coverageBias, 0.0, 1.0);
    float cType2D = clamp(wTex.g, 0.0, 1.0);
    float precip2D = clamp(wTex.b, 0.0, 1.0);
    float hProf = evalCloudHeightProfile(h, cType2D, ctx.capeGlobal);
    float d2D = clamp(cov2D * 1.10 * hProf, 0.0, 1.0);
    float anvil2D = smoothstep(0.72, 0.85, h) * smoothstep(0.65, 0.90, cType2D) * smoothstep(0.25, 0.65, cov2D);
    float stormAO2D = clamp(1.0 - d2D * (0.45 + 0.55 * (1.0 - h)) * 0.52 - precip2D * 0.24, 0.0, 1.0);

    float distXZ = length(posW.xz - camW.xz);
    float wMacro = 1.0 - smoothstep(1700.0, 2000.0, distXZ);

    float dMacro = d2D;
    float anvilMask = anvil2D;
    float stormAO = stormAO2D;
    float precipPot = precip2D;

    if (wMacro > 0.001) {
        float macroExt = max(ctx.macroExtentXZ, 1.0);
        vec2 mXZ = (posW.xz - ctx.macroAnchorXZ) / macroExt;
        float borderDist = max(abs(mXZ.x - 0.5), abs(mXZ.y - 0.5)) * 2.0;
        float borderFade = 1.0 - smoothstep(0.90, 1.0, borderDist);
        float wBlend = wMacro * borderFade;

        if (wBlend > 0.001) {
            vec2 mClamped = clamp(mXZ, vec2(0.0), vec2(1.0));
            vec4 macroTex = textureLod(macroVol, vec3(mClamped.x, h, mClamped.y), 0.0);
            float mDim = clamp(macroTex.r, 0.0, 1.0);
            if (abs(ctx.coverageBias) > 1e-4) {
                mDim = clamp(mDim + ctx.coverageBias * 0.25 * smoothstep(0.01, 0.18, mDim), 0.0, 1.0);
            }
            float mAnvil = clamp((macroTex.b - 0.5 * cType2D) * 2.0, 0.0, 1.0);
            float mStormAO = clamp(macroTex.a, 0.0, 1.0);

            dMacro = mix(d2D, mDim, wBlend);
            anvilMask = mix(anvil2D, mAnvil, wBlend);
            stormAO = mix(stormAO2D, mStormAO, wBlend);
            precipPot = mix(precip2D, max(precip2D, (1.0 - mStormAO) * 0.8), wBlend);
        }
    }

    outDimProfile = dMacro;
    outStormAO = stormAO;
    outPrecipPot = precipPot;
    outAnvilMask = anvilMask;

    // Early out before 3D noise fetches.
    if (dMacro <= 0.005) {
        return 0.0;
    }

    // Level 2: 128^3 Perlin-Worley + Worley FBM shaping (Schneider-Nubis curve)
    // with low-frequency incommensurate curl domain warp to break distant repetition.
    float shapeScale = max(ctx.shapeScale, 1e-6);
    vec3 advPos = vec3(shearedXZ.x - ctx.windOffsetXZ.x, posW.y, shearedXZ.y - ctx.windOffsetXZ.y);
    vec2 macroCurl = textureLod(curl2D, advPos.xz * (1.0 / 4700.0) + vec2(0.17, 0.31), 0.0).rg * 2.0 - 1.0;
    vec3 warpedShapePos = advPos + vec3(macroCurl.x * 340.0, macroCurl.y * 45.0, macroCurl.y * 340.0);
    vec4 sn = textureLod(shape3D, warpedShapePos * shapeScale, 0.0);
    float macroVar = clamp(0.90 + 0.14 * (wTex.a - 0.5) + 0.10 * (macroCurl.x * macroCurl.y), 0.78, 1.16);
    float lowFreqFbm = sn.g * 0.625 + sn.b * 0.25 + sn.a * 0.125;
    float baseNoise = clamp(cloudRemap(sn.r, (1.0 - lowFreqFbm) * 0.18 - 0.14, 1.0, 0.0, 1.0) * macroVar, 0.0, 1.0);
    float baseCloud = cloudRemap(baseNoise, 1.0 - dMacro, 1.0, 0.0, 1.0);
    if (baseCloud <= 0.002) {
        return 0.0;
    }

    // Level 3: 64^3 Worley erosion warped by curlNoise2D, faded over [3200, 6800] m to prevent far aliasing.
    float detailLod = 1.0 - smoothstep(3200.0, 6800.0, distCam);
    if (detailLod > 0.01) {
        float detailScale = max(ctx.detailScale, 1e-6);
        vec2 curl = textureLod(curl2D, advPos.xz * (detailScale * 0.30), 0.0).rg * 2.0 - 1.0;
        vec3 curlDisp = vec3(curl.x, 0.35 * (curl.x - curl.y), curl.y) * 45.0;
        vec4 dn = textureLod(detail3D, (advPos + curlDisp) * detailScale, 0.0);

        float highFreqFbm = dn.r * 0.625 + dn.g * 0.25 + dn.b * 0.125;
        // Full-amplitude Worley cauliflower carving across the cloud crown; gently softer at the very base.
        float detailMod = (1.0 - highFreqFbm) * mix(0.70, 1.0, smoothstep(0.0, 0.22, h));
        float erosionAmt = 0.44 * (1.0 - 0.35 * baseCloud) * detailLod;
        baseCloud = cloudRemap(baseCloud, detailMod * erosionAmt, 1.0, 0.0, 1.0);

        // Level 4: micro-detail (.a channel, period-24 Worley) faded over [800, 1800] m.
        if (distCam < 1800.0 && baseCloud > 0.001) {
            float microLod = 1.0 - smoothstep(800.0, 1800.0, distCam);
            float microErode = (1.0 - dn.a) * 0.18 * (1.0 - 0.50 * baseCloud) * microLod;
            baseCloud = cloudRemap(baseCloud, microErode, 1.0, 0.0, 1.0);
        }
    }
    baseCloud *= (0.45 + 0.55 * dMacro);
    return sanitizeFloatMax(baseCloud, 1.0);
}

// Jendersie & d'Eon (SIGGRAPH 2023) normalized Henyey-Greenstein + Draine phase function.
float phaseHGDraine(float cosTheta, float gHG, float gD, float alphaD, float wD) {
    float mu = clamp(cosTheta, -1.0, 1.0);
    float pHG = phaseHG(mu, gHG);

    float g2 = gD * gD;
    float denomD = max(1.0 + g2 - 2.0 * gD * mu, 1e-4);
    float pD = ((1.0 - g2) / (4.0 * ATMO_PI * denomD * sqrt(denomD)))
             * ((1.0 + alphaD * mu * mu) / max(1.0 + alphaD * (1.0 + 2.0 * g2) * (1.0 / 3.0), 1e-6));

    return mix(pHG, pD, clamp(wD, 0.0, 1.0));
}

float phaseCloudMie(float cosTheta) {
    return phaseHGDraine(cosTheta, 0.858, 0.562, 12.2, 0.43);
}

// 4-octave Wrenninge/Hillaire multi-scattering (dual-lobe single scatter + isotropic tail)
// with gentle edge powder modulation and lifted daylight cloud ambient.
vec3 evalCloudMultiScatter3Oct(
    float tauSun,
    float tauLocal,
    float cosTheta,
    float dimProfile,
    float hFrac,
    vec3 sunRad,
    vec3 skyAmb,
    vec3 groundAmb,
    float stormAO
) {
    float tauS = max(tauSun, 0.0);
    float tauL = max(tauLocal, 0.0);
    float mu = clamp(cosTheta, -1.0, 1.0);

    float pSingle = 0.82 * phaseCloudMie(mu) + 0.18 * phaseHG(mu, -0.32);
    float pIso = 1.0 / (4.0 * ATMO_PI);

    float energy = 0.0;
    float aPow = 1.0;
    float bPow = 1.0;
    float cPow = 1.0;
    for (int o = 0; o < 4; ++o) {
        float phaseO = (o == 0) ? pSingle : mix(phaseHG(mu, 0.65 * cPow), pIso, 0.45);
        energy += bPow * exp(-tauS * aPow) * phaseO;
        aPow *= 0.48;
        bPow *= 0.62;
        cPow *= 0.45;
    }

    // Gentle Nubis^3 powder modulation on edges + soft forward sunlit glow inside clouds.
    float powder = 1.0 - exp(-tauL * 2.0);
    float powderBlend = mix(0.72 + 0.28 * powder, 1.0, smoothstep(0.15, 0.90, mu));
    float muPos = max(mu, 0.0);
    float mu8 = muPos * muPos * muPos * muPos;
    mu8 *= mu8;
    float mu32 = mu8 * mu8;
    mu32 *= mu32;
    float sunFwdGlow = (mu8 * exp(-tauS * 0.38) * 0.28
                      + mu32 * exp(-tauS * 0.62) * 0.45) * (1.0 / (4.0 * ATMO_PI));
    energy += sunFwdGlow;
    energy *= (2.6 * powderBlend);

    float hClamped = clamp(hFrac, 0.0, 1.0);
    float hAo = mix(0.36, 1.0, smoothstep(0.0, 0.72, hClamped));
    float stormDark = clamp(stormAO, 0.20, 1.0);
    float dimDark = mix(1.0, 0.72, clamp(dimProfile * (1.0 - hClamped), 0.0, 1.0));

    vec3 ambient = mix(groundAmb, skyAmb, clamp(hClamped * 0.9 + 0.1, 0.0, 1.0))
                 * (hAo * stormDark * dimDark);
    return sanitizeRgb(sunRad * energy * stormDark + ambient, 32.0);
}

// Samples the cloud Beer Shadow Map (BSM) transmittance in [0.08, 1.0].
// Fades smoothly to 1.0 across edgeDist in [0.85, 1.0] and returns 1.0 when inactive.
float sampleBeerShadowMap(sampler2D bsmTex, mat4 bsmVP, vec3 camRelPos, vec4 bsmBounds) {
    if (bsmBounds.w < 0.5) {
        return 1.0;
    }
    vec4 clip = bsmVP * vec4(camRelPos, 1.0);
    if (abs(clip.w) < 1e-6) {
        return 1.0;
    }
    vec3 ndc = clip.xyz / clip.w;
    float edgeDist = max(abs(ndc.x), abs(ndc.y));
    if (edgeDist >= 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    // Inverted-Y Vulkan viewport convention; BSM stores (frontDepth, opticalDepth, meanSigma, baseTransmittance).
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float rawTrans = textureLod(bsmTex, uv, 0.0).a;
    float safeTrans = (isnan(rawTrans) || isinf(rawTrans)) ? 1.0 : clamp(rawTrans, 0.08, 1.0);
    float edgeMask = smoothstep(1.0, 0.85, edgeDist);
    return mix(1.0, safeTrans, edgeMask);
}

// Height-aware optical depth strictly above a point inside the cloud shell along the sun ray.
// Subtracts the local secondary-ray march length so sunlit cloud tops are never self-shadowed.
// Uses fallbackTau outside BSM bounds to prevent dark/bright circular rings around the player.
float sampleBsmAboveOpticalDepth(
    sampler2D bsmTex,
    mat4 bsmVP,
    vec3 camRelPos,
    vec4 bsmBounds,
    float localRayLenM,
    float fallbackTau
) {
    if (bsmBounds.w < 0.5) {
        return fallbackTau;
    }
    vec4 clip = bsmVP * vec4(camRelPos, 1.0);
    if (abs(clip.w) < 1e-6) {
        return fallbackTau;
    }
    vec3 ndc = clip.xyz / clip.w;
    float edgeDist = max(abs(ndc.x), abs(ndc.y));
    if (edgeDist >= 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return fallbackTau;
    }
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    vec4 bsm = textureLod(bsmTex, uv, 0.0);
    if (any(isnan(bsm)) || any(isinf(bsm))) {
        return fallbackTau;
    }
    // BSM orthoSymmetric zZeroToOne=true maps [-2560, +2560] -> [1, 0] (5120 m total span).
    float sampleDepthM = ndc.z * 5120.0;
    float depthAboveM = max((sampleDepthM - max(bsm.r, 0.0)) - max(localRayLenM, 0.0), 0.0);
    float tauAbove = min(depthAboveM * clamp(bsm.b, 0.0, 2.0), clamp(bsm.g, 0.0, 24.0));
    float edgeMask = smoothstep(1.0, 0.85, edgeDist);
    return mix(fallbackTau, tauAbove, edgeMask);
}

#endif
