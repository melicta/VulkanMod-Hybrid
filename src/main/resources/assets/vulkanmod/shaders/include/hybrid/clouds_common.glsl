#ifndef HYBRID_CLOUDS_COMMON_GLSL
#define HYBRID_CLOUDS_COMMON_GLSL

#include "hybrid/common.glsl"
#include "hybrid/atmosphere_physical.glsl"

// Photon v1.4-inspired 5-layer volumetric cloud math, spherical/cylindrical shell
// intersection, Klein-Nishina + HG phase functions, strictly convergent 8-octave
// multi-scattering cascade, aerial perspective, and warped Beer Shadow Map sampling.
// Pure leaf functions: NO bindings, NO imageStore, NO global SSBO references.

const float CLOUD_SCALE = 10.0;
const float CLOUD_SEA_LEVEL_Y = 63.0;
const float CLOUD_PLANET_RADIUS_M = 6360000.0;
const float CLOUD_COVERAGE_MAP_SCALE = 150000.0;
const float CLOUD_COVERAGE_MAP_DISTORTION = 0.8;

struct CloudLayerResult {
    vec3 scattering;
    float ambientScatter;
    float transmittance;
    float apparentDistM;
};

CloudLayerResult makeEmptyCloudResult() {
    CloudLayerResult r;
    r.scattering = vec3(0.0);
    r.ambientScatter = 0.0;
    r.transmittance = 1.0;
    r.apparentDistM = 1e6;
    return r;
}

CloudLayerResult blendCloudLayers(CloudLayerResult oldL, CloudLayerResult newL) {
    bool newInFront = newL.apparentDistM < oldL.apparentDistM;

    vec3 scatBehind = newInFront ? oldL.scattering : newL.scattering;
    vec3 scatFront  = newInFront ? newL.scattering : oldL.scattering;
    float ambBehind = newInFront ? oldL.ambientScatter : newL.ambientScatter;
    float ambFront  = newInFront ? newL.ambientScatter : oldL.ambientScatter;
    float tFront    = newInFront ? newL.transmittance : oldL.transmittance;

    CloudLayerResult outR;
    outR.scattering     = scatFront + tFront * scatBehind;
    outR.ambientScatter = ambFront + tFront * ambBehind;
    outR.transmittance  = oldL.transmittance * newL.transmittance;
    float tBehind = newInFront ? oldL.transmittance : newL.transmittance;
    float wFront  = clamp(1.0 - tFront, 0.0, 1.0);
    float wBehind = tFront * clamp(1.0 - tBehind, 0.0, 1.0);
    float wSum    = wFront + wBehind;
    float dFront  = newInFront ? newL.apparentDistM : oldL.apparentDistM;
    float dBehind = newInFront ? oldL.apparentDistM : newL.apparentDistM;
    outR.apparentDistM = (wSum > 1e-4) ? ((wFront * dFront + wBehind * dBehind) / wSum) : 1e6;
    return outR;
}

// ---------- Photon Shaping Primitives ----------

float cloudLinearStep(float edge0, float edge1, float x) {
    float denom = edge1 - edge0;
    if (abs(denom) < 1e-6) {
        return (x >= edge1) ? 1.0 : 0.0;
    }
    return clamp((x - edge0) / denom, 0.0, 1.0);
}

float cloudDampen(float x) {
    x = clamp(x, 0.0, 1.0);
    return x * (2.0 - x);
}

float cloudLift(float x, float amount) {
    x = max(x, 0.0);
    return (x + x * amount) / (1.0 + x * amount);
}

float cloudCubicSmooth(float x) {
    x = clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

vec2 cloudRot2D(vec2 p, float c, float s) {
    return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
}

// Analytical 2D Perlin gradient & curl (Inigo Quilez / Photon curl2D).
vec2 cloudHash22(vec2 p) {
    uvec2 q = uvec2(ivec2(floor(p)));
    uint h0 = hashUint(q.x * 0x9E3779B9u ^ hashUint(q.y * 0x85EBCA6Bu + 17u));
    uint h1 = hashUint(h0 + 0xC2B2AE35u);
    vec2 r = vec2(h0 & 0x00FFFFFFu, h1 & 0x00FFFFFFu) * (1.0 / 16777216.0);
    return r * 2.0 - 1.0;
}

vec2 cloudPerlinGrad2D(vec2 coord, int period) {
    vec2 i = floor(coord);
    vec2 f = fract(coord);

    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

    ivec2 ip = ivec2(i);
    int x0 = (period > 0) ? (((ip.x % period) + period) % period) : ip.x;
    int y0 = (period > 0) ? (((ip.y % period) + period) % period) : ip.y;
    int x1 = (period > 0) ? ((x0 + 1 >= period) ? 0 : (x0 + 1)) : (ip.x + 1);
    int y1 = (period > 0) ? ((y0 + 1 >= period) ? 0 : (y0 + 1)) : (ip.y + 1);

    vec2 g0 = cloudHash22(vec2(float(x0), float(y0)));
    vec2 g1 = cloudHash22(vec2(float(x1), float(y0)));
    vec2 g2 = cloudHash22(vec2(float(x0), float(y1)));
    vec2 g3 = cloudHash22(vec2(float(x1), float(y1)));

    float v0 = dot(g0, f - vec2(0.0, 0.0));
    float v1 = dot(g1, f - vec2(1.0, 0.0));
    float v2 = dot(g2, f - vec2(0.0, 1.0));
    float v3 = dot(g3, f - vec2(1.0, 1.0));

    return g0
         + u.x * (g1 - g0)
         + u.y * (g2 - g0)
         + u.x * u.y * (g0 - g1 - g2 + g3)
         + du * (u.yx * (v0 - v1 - v2 + v3) + vec2(v1, v2) - v0);
}

vec2 cloudCurl2D(vec2 coord, int period) {
    vec2 gradient = cloudPerlinGrad2D(coord, period);
    return vec2(gradient.y, -gradient.x);
}

// ---------- Phase Functions & Scattering ----------

float phaseKleinNishina(float cosTheta, float e) {
    float mu = clamp(cosTheta, -1.0, 1.0);
    float eSafe = max(e, 1e-3);
    return eSafe / (2.0 * ATMO_PI * max(eSafe - eSafe * mu + 1.0, 1e-4) * log(2.0 * eSafe + 1.0));
}

float evalCloudPhaseSingle(float cosTheta) {
    float mu = clamp(cosTheta, -1.0, 1.0);
    float fwdA = phaseKleinNishina(mu, 2600.0);
    float fwdB = phaseHG(mu, 0.8);
    return 0.8 * max(fwdA, fwdB) + 0.2 * phaseHG(mu, -0.2);
}

float evalCloudPhaseMulti(float cosTheta, vec3 g) {
    float mu = clamp(cosTheta, -1.0, 1.0);
    return 0.65 * phaseHG(mu, g.x)
         + 0.10 * phaseHG(mu, g.y)
         + 0.25 * phaseHG(mu, -g.z);
}

// Strictly convergent powder factor: clamps ATMO_PI * d / (d + 0.15) to [0.0, 1.48]
// so 0.55 * powder <= 0.814 < 1.0 across the 8-octave geometric series.
float evalCloudPowder(float dEff, float cosTheta) {
    float d = max(dEff, 0.0);
    float powder = clamp(ATMO_PI * d / (d + 0.15), 0.0, 1.48);
    float f = clamp(cosTheta * 0.5 + 0.5, 0.0, 1.0);
    return mix(powder, 1.0, 0.8 * f * f);
}

vec2 evalCloudScattering8Oct(
    float density,
    float tauLight,
    float tauSky,
    float tauGround,
    float extCoeff,
    float scatCoeff,
    float stepT,
    float cosTheta,
    float bouncedLight,
    float l0Shadow,
    float stratusBlend,
    float anisoDecay,
    float extDecay,
    float octScale
) {
    vec2 scattering = vec2(0.0);

    float scatterAmount = max(scatCoeff, 0.0);
    float extinctAmount = max(extCoeff, 0.0);
    float scatIntegral = (1.0 - clamp(stepT, 0.0, 1.0)) / max(extCoeff, 1e-5);

    float dEff = density + density * max(stratusBlend, 0.0);
    float powder = evalCloudPowder(dEff, cosTheta);
    float mu = clamp(cosTheta, -1.0, 1.0);

    float scatNorm = cloudLift(clamp(scatCoeff / 0.1, 0.0, 1.0), 0.33);
    float scatFalloff = clamp(octScale, 0.0, 0.55) * mix(scatNorm, 1.0, mu * 0.5 + 0.5);

    const float isoPhase = 1.0 / (4.0 * ATMO_PI);
    float phase = evalCloudPhaseSingle(mu);
    float tL = max(tauLight, 0.0);
    float tK = max(tauSky, 0.0);
    float tG = max(tauGround, 0.0);
    vec3 phaseG = pow(vec3(0.6, 0.9, 0.3), vec3(1.0 + tL));
    float shadowMix = clamp(l0Shadow, 0.0, 1.0);

    for (int i = 0; i < 8; ++i) {
        float eL = exp(-extinctAmount * tL);
        float eK = exp(-extinctAmount * tK);
        float eG = exp(-extinctAmount * tG);

        scattering.x += scatterAmount * eL * phase * (1.0 - 0.5 * shadowMix);
        scattering.x += scatterAmount * eG * isoPhase * bouncedLight;
        scattering.x += scatterAmount * eK * isoPhase * shadowMix * 0.5;
        scattering.y += scatterAmount * eK * isoPhase;

        scatterAmount *= scatFalloff * powder;
        extinctAmount *= extDecay;
        phaseG *= anisoDecay;
        powder = mix(powder, sqrt(max(powder, 0.0)), 0.5);
        phase = evalCloudPhaseMulti(mu, phaseG);
    }

    return scattering * scatIntegral;
}

// ---------- Cloud-Space Geometry Intersection (Meters, Planet-Centered) ----------

// Numerically stable Lagrange-identity sphere intersection for R ~ 6.36e6 m in float32.
bool intersectCloudSphereM(vec3 roM, vec3 rd, float radM, out float t0, out float t1) {
    float b = dot(roM, rd);
    vec3 perp = roM - b * rd;
    float dPerp = length(perp);
    float diff = radM - dPerp;
    if (diff < 0.0) {
        t0 = -1.0;
        t1 = -1.0;
        return false;
    }
    float s = sqrt(max(diff * (radM + dPerp), 0.0));
    t0 = -b - s;
    t1 = -b + s;
    return (t1 >= 0.0);
}

bool intersectCloudShellM(
    vec3 roM,
    vec3 rd,
    float rBotM,
    float rTopM,
    out float tNearM,
    out float tFarM
) {
    tNearM = 0.0;
    tFarM = 0.0;

    float tTop0, tTop1;
    if (!intersectCloudSphereM(roM, rd, rTopM, tTop0, tTop1)) {
        return false;
    }

    float tBot0, tBot1;
    bool hitBot = intersectCloudSphereM(roM, rd, rBotM, tBot0, tBot1);
    float r = length(roM);
    float b = dot(roM, rd);

    if (r < rBotM) {
        // Below shell: enter bottom sphere going outward, exit top sphere.
        tNearM = max(tBot1, 0.0);
        tFarM = tTop1;
        return tFarM > tNearM;
    } else if (r <= rTopM) {
        // Inside shell: exit bottom sphere if looking down into it, else top sphere.
        tNearM = 0.0;
        if (hitBot && tBot0 >= 0.0 && b < 0.0) {
            tFarM = tBot0;
        } else {
            tFarM = tTop1;
        }
        return tFarM > 0.0;
    } else {
        // Above shell: enter top sphere, exit bottom sphere (if hit) or far top sphere.
        if (tTop0 <= 0.0) {
            return false;
        }
        tNearM = tTop0;
        if (hitBot && tBot0 > 0.0) {
            tFarM = tBot0;
        } else {
            tFarM = tTop1;
        }
        return tFarM > tNearM;
    }
}

bool intersectCylinderShellM(
    vec3 roM,
    vec3 rd,
    float rInnerM,
    float rOuterM,
    out float tNearM,
    out float tFarM
) {
    tNearM = 0.0;
    tFarM = 0.0;

    float a = dot(rd.xz, rd.xz);
    float rXZ = length(roM.xz);
    if (a < 1e-8) {
        if (rXZ >= rInnerM && rXZ <= rOuterM) {
            tNearM = 0.0;
            tFarM = 1e6;
            return true;
        }
        return false;
    }

    float invA = 1.0 / a;
    float b = dot(roM.xz, rd.xz);
    float discOut = b * b - a * (rXZ - rOuterM) * (rXZ + rOuterM);
    if (discOut < 0.0) {
        return false;
    }
    float sOut = sqrt(max(discOut, 0.0));
    float tOut0 = (-b - sOut) * invA;
    float tOut1 = (-b + sOut) * invA;
    if (tOut1 <= 0.0) {
        return false;
    }

    float discIn = b * b - a * (rXZ - rInnerM) * (rXZ + rInnerM);
    bool hitIn = (discIn >= 0.0);
    float sIn = hitIn ? sqrt(max(discIn, 0.0)) : 0.0;
    float tIn0 = (-b - sIn) * invA;
    float tIn1 = (-b + sIn) * invA;

    if (rXZ < rInnerM) {
        tNearM = max(tIn1, 0.0);
        tFarM = tOut1;
        return tFarM > tNearM;
    } else if (rXZ <= rOuterM) {
        tNearM = 0.0;
        tFarM = (hitIn && tIn0 > 0.0) ? tIn0 : tOut1;
        return tFarM > 0.0;
    } else {
        if (tOut0 <= 0.0) {
            return false;
        }
        tNearM = tOut0;
        tFarM = (hitIn && tIn0 > 0.0) ? tIn0 : tOut1;
        return tFarM > tNearM;
    }
}

// ---------- Coverage Map Projection ----------

vec2 projectCumulusCoverageMap(vec3 posCloud) {
    vec2 p = posCloud.xz / (0.5 * CLOUD_COVERAGE_MAP_SCALE);
    p /= CLOUD_COVERAGE_MAP_DISTORTION * length(p) + (1.0 - CLOUD_COVERAGE_MAP_DISTORTION);
    return p * 0.5 + 0.5;
}

vec2 unprojectCumulusCoverageMap(vec2 uv) {
    vec2 p = uv * 2.0 - 1.0;
    float d = CLOUD_COVERAGE_MAP_DISTORTION;
    float denom = max(1.0 - length(p) * d, 0.02);
    p *= (1.0 - d) / denom;
    return p * (0.5 * CLOUD_COVERAGE_MAP_SCALE);
}

// ---------- 5-Layer Cloud Density Evaluators ----------

float evalCumulusLocalCoverage(
    vec2 posXZ,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    sampler2D noise2D
) {
    vec2 p = posXZ + camCloudXZ + advectL0XZ;
    vec2 warp = (textureLod(noise2D, p * 0.000009 + vec2(0.31, 0.73), 0.0).ra - 0.5) * 14000.0;
    vec2 pw = p + warp;
    float nCov = textureLod(noise2D, p * 0.000002, 0.0).r;
    float nShape = textureLod(noise2D, cloudRot2D(pw, 0.8, 0.6) * 0.0000275, 0.0).a; // exact M=4e6 wrap (88, 66)

    float stratusBlend = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float covCu = 0.0;
    float covSt = 0.0;

    if (stratusBlend < 0.999) {
        float c = mix(l0CoverageAndBlend.x, l0CoverageAndBlend.y, nCov);
        covCu = cloudLinearStep(1.0 - c, 1.0, nShape);
    }
    if (stratusBlend > 0.001) {
        float nMesoCell = textureLod(noise2D, cloudRot2D(pw, -0.6, 0.8) * 0.0000375 + vec2(0.17, 0.43), 0.0).a; // exact M=4e6 wrap (-90, 120)
        float nRainBand = textureLod(noise2D, cloudRot2D(pw, 0.6, 0.8) * vec2(1.6, 0.85) * 0.000075 + vec2(0.61, 0.29), 0.0).r; // exact M=4e6 wrap (288,384; 153,204)
        float baseSt = cloudCubicSmooth(cloudLinearStep(
            0.82 - l0CoverageAndBlend.x * 0.68,
            1.05,
            1.35 * nCov * l0CoverageAndBlend.y
        ));
        float billowField = 0.40 * nShape + 0.35 * nMesoCell + 0.25 * nRainBand;
        float undulation = mix(0.22, 1.0, cloudLinearStep(0.24, 0.82, billowField));
        covSt = clamp(baseSt * undulation, 0.0, 1.0);
        // Maintain cohesive overcast at high rain/thunder while keeping strong core-vs-break relief
        covSt = mix(covSt, clamp(0.14 + 0.86 * covSt, 0.0, 1.0), smoothstep(0.72, 0.95, l0CoverageAndBlend.x));
    }

    return mix(covCu, covSt, stratusBlend);
}

float evalCumulusAltShaping(float density, float altFrac, float stratusBlend) {
    float sb = clamp(stratusBlend, 0.0, 1.0);
    if (sb > 1e-3) {
        float stProf = cloudDampen(
            clamp(2.0 * altFrac, 0.0, 1.0)
            * cloudLinearStep(0.0, 0.1, altFrac)
            * cloudLinearStep(0.0, 0.6, 1.0 - altFrac)
        );
        density = mix(density, clamp(density * stProf, 0.0, 1.0), sb);
    }
    density -= smoothstep(0.2, 1.0, altFrac) * (0.6 - 0.3 * sb);
    density *= smoothstep(0.0, 0.2, altFrac);
    return density;
}

float evalCumulusDensitySimple(
    vec3 posCloud,
    vec4 l0CoverageAndBlend,
    float rBot,
    float thick,
    sampler2D covMap
) {
    float r = length(posCloud);
    float rTop = rBot + thick;
    vec2 covUv = projectCumulusCoverageMap(posCloud);
    if (r < rBot || r > rTop || covUv.x < 0.0 || covUv.x > 1.0 || covUv.y < 0.0 || covUv.y > 1.0) {
        return 0.0;
    }

    float density = textureLod(covMap, covUv, 0.0).r;
    float altFrac = (r - rBot) / max(thick, 1.0);
    density = evalCumulusAltShaping(density, altFrac, l0CoverageAndBlend.z);
    if (density <= 1e-4) {
        return 0.0;
    }

    const float w0 = 0.5;
    const float w1 = 0.5;
    float detailFade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altFrac)
                     - 0.35 * smoothstep(0.05, 0.50, altFrac) + 0.60;
    float edge = cloudDampen(clamp(1.0 - density, 0.0, 1.0));
    density -= 0.22 * (w0 * w0) * edge;
    density -= 0.14 * (w1 * w1) * edge * detailFade;

    density = max(density, 0.0);
    density = cloudLift(density, mix(3.0, 12.0, altFrac));
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    return sanitizeFloatMax(density, 1.0);
}

float applyCumulusCarveAndLift(
    float density,
    float altFrac,
    float sb,
    float worley0,
    float worley1,
    float w1Fade,
    vec4 l0DetailAndSharp
) {
    float detailFade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altFrac)
                     - 0.35 * smoothstep(0.05, 0.50, altFrac) + 0.60;
    float edge = cloudDampen(clamp(1.0 - density, 0.0, 1.0));
    density -= l0DetailAndSharp.x * (worley0 * worley0) * edge;
    density -= l0DetailAndSharp.y * (worley1 * worley1) * edge * detailFade * w1Fade;

    density = max(density, 0.0);
    float liftAmt = mix(l0DetailAndSharp.z, l0DetailAndSharp.w, altFrac);
    liftAmt *= mix(1.0, 0.30, sb * smoothstep(0.65, 0.0, altFrac));
    density = cloudLift(density, liftAmt);
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    return sanitizeFloatMax(density, 1.0);
}

// Pure zero-fetch cumulus density evaluator using constant worley = 0.5 (Photon PROGRAM_PREPARE mode).
float evalCumulusDensityFromCov(
    float rawCov,
    float altFrac,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp
) {
    float sb = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float a = clamp(altFrac, 0.0, 1.0);
    float density = evalCumulusAltShaping(rawCov, a, sb);
    if (density <= 1e-4) {
        return 0.0;
    }
    return applyCumulusCarveAndLift(density, a, sb, 0.5, 0.5, 1.0, l0DetailAndSharp);
}

float evalCumulusDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float rBot,
    float thick,
    sampler2D covMap,
    sampler3D worleyBubbly,
    sampler3D worleySwirley
) {
    float r = length(posCloud);
    float effThick = (l0CoverageAndBlend.w > 1e-6) ? clamp(0.8 / l0CoverageAndBlend.w, 0.45 * thick, thick) : thick;
    vec2 covUv = projectCumulusCoverageMap(posCloud);
    if (r < rBot || r > rBot + effThick || covUv.x < 0.0 || covUv.x > 1.0 || covUv.y < 0.0 || covUv.y > 1.0) {
        return 0.0;
    }

    float density = textureLod(covMap, covUv, 0.0).r;
    float covRaw = density;
    float sb = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float baseLift = (1.0 - clamp(covRaw, 0.0, 1.0)) * 0.36 * mix(0.25, 1.0, sb);
    float altFrac = clamp((r - rBot) / max(effThick, 1.0) - baseLift, 0.0, 1.0);
    density = evalCumulusAltShaping(density, altFrac, sb);
    if (density <= 1e-4) {
        return 0.0;
    }

    // Differential advection: NO camXZ mixed into advect!
    vec3 samplePos = vec3(
        posCloud.x + camCloudXZ.x + advectL0XZ.x,
        posCloud.y,
        posCloud.z + camCloudXZ.y + advectL0XZ.y
    );
    vec3 w0Pos = samplePos + vec3(0.2 * advectL0XZ.x, 0.0, 0.2 * advectL0XZ.y);
    vec3 w1Pos = samplePos + vec3(0.4 * advectL0XZ.x, 0.0, 0.4 * advectL0XZ.y);
    vec2 w0WarpedXZ = w0Pos.xz + (vec2(covRaw - 0.5, 0.5 - covRaw) * 280.0 + altFrac * vec2(220.0, -170.0));
    vec2 w0RotXZ = cloudRot2D(w0WarpedXZ, 0.8, 0.6); // exact M=4e6 wrap (1760, 1320)
    float worley0 = textureLod(worleyBubbly, vec3(w0RotXZ.x, w0Pos.y, w0RotXZ.y) * 0.00055, 0.0).r;

    float w1Fade = smoothstep(6500.0, 1800.0, length(posCloud.xz));
    float worley1 = 0.0;
    if (w1Fade > 1e-3 && l0DetailAndSharp.y > 1e-4) {
        vec2 w1RotXZ = cloudRot2D(w1Pos.xz, -0.28, 0.96); // exact M=4e6 wrap (-5600, 19200)
        worley1 = textureLod(worleySwirley, vec3(w1RotXZ.x, w1Pos.y, w1RotXZ.y) * 0.005, 0.0).r;
    }

    return applyCumulusCarveAndLift(density, altFrac, sb, worley0, worley1, w1Fade, l0DetailAndSharp);
}

float evalAltocumulusBaseDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL1XZ,
    vec4 l1Params,
    float rBot,
    float thick,
    sampler2D noise2D,
    out float outAltFrac,
    out vec2 outAdvPosXZ
) {
    outAltFrac = 0.0;
    outAdvPosXZ = vec2(0.0);

    float r = length(posCloud);
    float rTop = rBot + thick;
    if (r < rBot || r > rTop) {
        return 0.0;
    }

    float dynThick = mix(0.5, 1.0, smoothstep(0.4, 0.6, l1Params.y));
    float altFrac = 0.8 * (r - rBot) / max(thick * dynThick, 1.0);
    outAltFrac = altFrac;

    vec2 pXZ = posCloud.xz + camCloudXZ + advectL1XZ;
    outAdvPosXZ = pXZ;

    float nCov = textureLod(noise2D, pXZ * 0.000005 + 0.01, 0.0).r;
    vec2 nAR = textureLod(noise2D, cloudRot2D(pXZ, 0.6, 0.8) * 0.0000475 + 0.30, 0.0).ar; // exact M=4e6 wrap (114, 152)
    float nDet = textureLod(noise2D, cloudRot2D(pXZ, -0.8, 0.6) * 0.000100 + 0.60, 0.0).a; // exact M=4e6 wrap (-320, 240)

    // Altocumulus
    float dAc = mix(l1Params.x, l1Params.y, cloudDampen(nCov));
    float oneMinusD = 1.0 - dAc;
    dAc = cloudLinearStep(oneMinusD * oneMinusD, 1.0, nAR.x);
    float oneMinusDet = 1.0 - nDet;
    dAc -= 1.9 * (oneMinusDet * oneMinusDet) * cloudDampen(clamp(1.0 - dAc, 0.0, 1.0));
    dAc -= smoothstep(0.2, 1.0, altFrac) * 0.6;
    dAc *= smoothstep(0.0, 0.2, altFrac);

    // Altostratus
    float dAs = cloudCubicSmooth(cloudLinearStep(
        0.9 - l1Params.x,
        1.0,
        2.0 * nCov * l1Params.y
    ));
    dAs = 0.5 * dAs + dAs * cloudLinearStep(0.3, 0.6, nAR.x);
    dAs = 0.5 * dAs + dAs * cloudLinearStep(0.3, 0.7, nAR.y);
    dAs = dAs / (dAs + 1.0);
    dAs *= cloudDampen(
        clamp(2.0 * altFrac, 0.0, 1.0)
        * cloudLinearStep(0.0, 0.1, altFrac)
        * cloudLinearStep(0.0, 0.6, 1.0 - altFrac)
    );
    dAs = clamp(dAs, 0.0, 1.0);

    return mix(dAc, dAs, clamp(l1Params.z, 0.0, 1.0));
}

float evalAltocumulusDensitySimple(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL1XZ,
    vec4 l1Params,
    float rBot,
    float thick,
    sampler2D noise2D
) {
    float altFrac;
    vec2 advXZ;
    float density = evalAltocumulusBaseDensity(
        posCloud, camCloudXZ, advectL1XZ, l1Params, rBot, thick, noise2D, altFrac, advXZ
    );
    if (density <= 1e-4) {
        return 0.0;
    }

    float sb = clamp(l1Params.z, 0.0, 1.0);
    const float worley = 0.5;
    density -= 0.2 * (worley * worley) * cloudDampen(clamp(1.0 - density, 0.0, 1.0)) * (1.0 - 0.85 * sb);

    vec2 sharp = mix(vec2(3.0, 14.0), vec2(2.0, 7.0), sb);
    density = max(density, 0.0);
    density = cloudLift(density, mix(sharp.x, sharp.y, altFrac));
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    return sanitizeFloatMax(density, 1.0);
}

float evalAltocumulusDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL1XZ,
    vec4 l1Params,
    float rBot,
    float thick,
    float rain,
    sampler2D noise2D,
    sampler3D worleySwirley
) {
    float altFrac;
    vec2 advXZ;
    float density = evalAltocumulusBaseDensity(
        posCloud, camCloudXZ, advectL1XZ, l1Params, rBot, thick, noise2D, altFrac, advXZ
    );
    if (density <= 1e-4) {
        return 0.0;
    }

    float sb = clamp(l1Params.z, 0.0, 1.0);
    vec3 wPos = vec3(advXZ.x + 0.2 * advectL1XZ.x, posCloud.y, advXZ.y + 0.2 * advectL1XZ.y);
    float worley = textureLod(worleySwirley, wPos * 0.003, 0.0).r;
    float detailStr = mix(1.0, 0.70, clamp(rain, 0.0, 1.0));
    density -= (0.2 * detailStr) * (worley * worley)
             * cloudDampen(clamp(1.0 - density, 0.0, 1.0))
             * (1.0 - 0.85 * sb);

    vec2 sharp = mix(vec2(3.0, 14.0), vec2(2.0, 7.0), sb);
    density = max(density, 0.0);
    density = cloudLift(density, mix(sharp.x, sharp.y, altFrac));
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    return sanitizeFloatMax(density, 1.0);
}

float evalCongestusDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectCongXZ,
    vec2 windCongXZ,
    float congBlend,
    float rBot,
    float thick,
    sampler2D noise2D,
    sampler3D worleySwirley
) {
    float r = length(posCloud);
    float rTop = rBot + thick;
    if (r < rBot || r > rTop) {
        return 0.0;
    }

    float altFrac = (r - rBot) / max(thick, 1.0);
    float distFrac = cloudLinearStep(30000.0, 50000.0, length(posCloud.xz));

    // Wind-sheared vertical towers leaning into upper-level wind.
    vec2 baseXZ = posCloud.xz + camCloudXZ + advectCongXZ + windCongXZ * (50.0 * altFrac * altFrac);
    float noise = textureLod(noise2D, baseXZ * 0.000003, 0.0).a;

    float cb = clamp(congBlend, 0.0, 1.0);
    float cov = cloudLinearStep(0.75 - 0.15 * cb, 1.0, sqrt(max(noise, 0.0)));
    float density = 1.5 * cov * cov;

    float eggCarve = cloudLinearStep(0.3, 1.0, altFrac);
    density -= (eggCarve * eggCarve) * clamp(1.0 - 0.2 * cb, 0.0, 1.0);
    density *= smoothstep(0.0, 0.1, altFrac);
    density *= smoothstep(0.0, 0.1, 1.0 - altFrac);
    density *= 4.0 * distFrac * (1.0 - distFrac);
    density *= cloudLinearStep(0.0, 0.3, cb);
    if (density <= 1e-4) {
        return 0.0;
    }

    vec3 advPos = vec3(posCloud.x + camCloudXZ.x + advectCongXZ.x, posCloud.y, posCloud.z + camCloudXZ.y + advectCongXZ.y);
    float w0 = textureLod(worleySwirley, (advPos + vec3(0.2 * advectCongXZ.x, 0.0, 0.2 * advectCongXZ.y)) * 0.00005, 0.0).r;
    float w1 = textureLod(worleySwirley, (advPos + vec3(0.4 * advectCongXZ.x, 0.0, 0.4 * advectCongXZ.y)) * 0.00023, 0.0).r;

    float detailFade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altFrac)
                     - 0.35 * smoothstep(0.05, 0.50, altFrac) + 0.80;
    float invD = clamp(1.0 - density, 0.0, 1.0);
    density -= 7.0 * (invD * invD) * (w0 * w0 * w0) * (altFrac * altFrac);
    density -= 0.2 * (w1 * w1) * cloudDampen(invD)
             * cloudDampen(cloudDampen(clamp(detailFade + 0.5 * altFrac * altFrac, 0.0, 1.0)));

    density = max(density, 0.0);
    density = cloudLift(clamp(density, 0.0, 1.0), mix(2.0, 10.0, altFrac));
    float botRamp = cloudLinearStep(0.0, 0.5, altFrac);
    density *= botRamp * botRamp;
    return sanitizeFloatMax(density, 1.0);
}

float evalCirrusDensity(
    vec2 posXZ,
    float altFrac,
    vec2 camCloudXZ,
    vec2 advectL2XZ,
    vec2 windL2XZ,
    float cirrusAmount,
    float ccAmount,
    float dayFactor,
    sampler2D noise2D
) {
    vec2 coord = posXZ + camCloudXZ + advectL2XZ;

    // 3-octave analytical curl field (exact integer lattice periods for M=4e6 wrap)
    vec2 curl = cloudCurl2D(0.00002 * coord, 80) * 0.50
              + cloudCurl2D(0.00004 * coord, 160) * 0.25
              + cloudCurl2D(0.00008 * coord, 320) * 0.125;

    float heightShaping = 1.0 - abs(1.0 - 2.0 * clamp(altFrac, 0.0, 1.0));

    // Cirrus wisps
    float dCi = 0.0;
    if (cirrusAmount > 1e-4) {
        dCi = 0.7 * textureLod(noise2D, 0.000001 * coord + 0.004 * curl, 0.0).r
            + 0.3 * textureLod(noise2D, 0.000008 * coord + 0.008 * curl, 0.0).r;
        dCi = cloudLinearStep(0.7 - cirrusAmount, 1.0, dCi);

        vec2 detailCoord = coord;
        float detailAmp = 0.20;
        float detailFreq = 0.00002;
        float curlStr = 0.10;
        for (int i = 0; i < 4; ++i) {
            float detail = textureLod(noise2D, detailCoord * detailFreq + curl * curlStr, 0.0).r;
            dCi -= detail * detailAmp;
            detailAmp *= 0.6;
            detailFreq *= 2.0;
            curlStr *= 4.0;
            detailCoord += 0.3 * advectL2XZ;
        }
        float cPos = max(dCi, 0.0);
        dCi = mix(1.0, 0.75, clamp(dayFactor, 0.0, 1.0)) * (cPos * cPos * cPos) * (heightShaping * heightShaping);
    }

    // Cirrocumulus ripples
    float dCc = 0.0;
    if (ccAmount > 1e-4) {
        float ccCov = textureLod(noise2D, 0.0000025 * coord + 0.25, 0.0).a; // exact M=4e6 wrap (10)
        ccCov = 5.0 * cloudLinearStep(0.25, 0.90, ccAmount * ccCov);

        dCc = cloudDampen(textureLod(noise2D, 0.000025 * coord + 0.033 * curl, 0.0).a);
        dCc = cloudLinearStep(1.0 - ccCov, 1.0, dCc);

        vec2 curlCc = cloudCurl2D(0.001 * coord, 4000);
        float g0 = textureLod(noise2D, coord * 0.00005 + 0.003 * curlCc, 0.0).g;
        float g1 = textureLod(noise2D, coord * 0.00020 + 0.007 * curlCc, 0.0).g;
        float g2 = textureLod(noise2D, coord * 0.00080 + 0.030 * curlCc, 0.0).g;
        dCc -= g0 * g0 * 1.0 + g1 * g1 * 0.5 + g2 * g2 * 0.1;

        dCc = max(dCc, 0.0);
        float d2 = dCc * dCc;
        dCc = 0.25 * (d2 * d2) * heightShaping;
    }

    return sanitizeFloatMax(dCi + dCc, 2.0);
}

float evalNoctilucentDensity(
    vec2 posXZ,
    vec2 camCloudXZ,
    vec2 advectL2XZ,
    float nlcAmount,
    sampler2D noise2D
) {
    vec2 coord = (posXZ + camCloudXZ + advectL2XZ * 1.0) * 0.25;

    vec2 curl = cloudCurl2D(0.00002 * coord, 20) * 0.50
              + cloudCurl2D(0.00004 * coord, 40) * 0.25
              + cloudCurl2D(0.00008 * coord, 80) * 0.125;

    float density = cloudDampen(textureLod(noise2D, 0.000001 * coord + 0.02 * curl, 0.0).g);
    float detailAmp = 0.30;
    float detailFreq = 0.00001;
    float curlStr = 0.05;
    for (int i = 0; i < 4; ++i) {
        float detail = textureLod(noise2D, coord * detailFreq + curl * curlStr, 0.0).g;
        density += detail * detailAmp;
        detailAmp *= 0.5;
        detailFreq *= 2.0;
        curlStr *= 4.0;
    }

    float hl = cloudDampen(textureLod(noise2D, 0.000004 * coord + 0.02 * curl, 0.0).g);
    hl -= (1.0 - textureLod(noise2D, 0.000014 * coord + 0.05 * curl, 0.0).g) * 0.15;
    float h = max(hl, 0.0);
    float h2 = h * h;
    float h4 = h2 * h2;
    density += 2.0 * (h4 * h4);

    float dPos = max(density, 0.0);
    return sanitizeFloatMax(dPos * dPos * max(nlcAmount, 0.0), 4.0);
}

// ---------- Aerial Perspective ----------

vec3 evalCloudAerialPerspective(
    vec3 cloudScat,
    float cloudTrans,
    vec3 roCloudM,
    vec3 rayEndCloudM,
    vec3 rayDir,
    vec3 clearSky,
    vec3 skyAmbBase,
    float rain,
    float thunder,
    sampler2D transLUT
) {
    vec3 boostedEndM = mix(roCloudM, rayEndCloudM, 1.6);
    float r0 = max(length(roCloudM), CLOUD_PLANET_RADIUS_M);
    float r1 = max(length(boostedEndM), CLOUD_PLANET_RADIUS_M);
    float r0Km = r0 * 0.001;
    float r1Km = r1 * 0.001;

    vec3 airTrans;
    if (r0 <= r1) {
        float mu0 = max(dot(roCloudM / r0, rayDir), 0.002);
        float mu1 = max(dot(boostedEndM / r1, rayDir), 0.002);
        vec3 t0 = atmoSampleTransmittance(transLUT, r0Km, mu0);
        vec3 t1 = atmoSampleTransmittance(transLUT, r1Km, mu1);
        airTrans = clamp(t0 / max(t1, vec3(1e-4)), vec3(0.0), vec3(1.0));
    } else {
        float mu0 = max(dot(roCloudM / r0, -rayDir), 0.002);
        float mu1 = max(dot(boostedEndM / r1, -rayDir), 0.002);
        vec3 t0 = atmoSampleTransmittance(transLUT, r0Km, mu0);
        vec3 t1 = atmoSampleTransmittance(transLUT, r1Km, mu1);
        airTrans = clamp(t1 / max(t0, vec3(1e-4)), vec3(0.0), vec3(1.0));
    }

    float rainC = clamp(rain, 0.0, 1.0);
    float thunderC = clamp(thunder, 0.0, 1.0);
    float distKm = length(rayEndCloudM - roCloudM) * 0.001;
    airTrans *= exp(-distKm * (0.055 * rainC + 0.045 * thunderC));

    // 75% desaturation toward monochrome transmittance & overcast haze hue in rain
    airTrans = mix(airTrans, vec3(airTrans.x), 0.75 * rainC);
    // Always fade distant horizon clouds into clearSky (skyViewLUT along rayDir) so
    // overcast storm clouds dissolve seamlessly into horizon mist with ZERO brightness cliff.
    return mix((1.0 - cloudTrans) * clearSky, cloudScat, airTrans);
}

// ---------- Warped Beer Shadow Map Sampling ----------

float sampleBeerShadowMapInternal(sampler2D bsmTex, mat4 bsmVP, vec3 camRelPos, vec4 bsmBounds, bool cumulusOnly) {
    if (bsmBounds.w < 0.5) {
        return 1.0;
    }
    vec4 clip = bsmVP * vec4(camRelPos, 1.0);
    if (abs(clip.w) < 1e-6) {
        return 1.0;
    }
    vec2 ndcXY = clip.xy / clip.w;
    vec2 warped = ndcXY / (1.0 + length(ndcXY));
    float r = length(warped);
    if (r >= 0.95) {
        return 1.0;
    }
    // Inverted-Y Vulkan viewport convention
    vec2 uv = vec2(warped.x * 0.5 + 0.5, 0.5 - warped.y * 0.5);
    vec4 tex = textureLod(bsmTex, uv, 0.0);
    float rawTrans = cumulusOnly ? tex.r : tex.a;
    float safeTrans = (isnan(rawTrans) || isinf(rawTrans)) ? 1.0 : clamp(rawTrans, 0.02, 1.0);
    float edgeMask = smoothstep(0.95, 0.88, r);
    return mix(1.0, safeTrans, edgeMask);
}

float sampleBeerShadowMap(sampler2D bsmTex, mat4 bsmVP, vec3 camRelPos, vec4 bsmBounds) {
    return sampleBeerShadowMapInternal(bsmTex, bsmVP, camRelPos, bsmBounds, false);
}

float sampleBeerShadowMapCumulus(sampler2D bsmTex, mat4 bsmVP, vec3 camRelPos, vec4 bsmBounds) {
    return sampleBeerShadowMapInternal(bsmTex, bsmVP, camRelPos, bsmBounds, true);
}

#endif
