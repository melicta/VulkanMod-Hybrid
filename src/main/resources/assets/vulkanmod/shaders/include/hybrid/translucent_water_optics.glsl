#ifndef HYBRID_TRANSLUCENT_WATER_OPTICS_GLSL
#define HYBRID_TRANSLUCENT_WATER_OPTICS_GLSL

#include "hybrid/common.glsl"
#include "hybrid/atmosphere.glsl"

float curveSkyLight(float s) {
    return pow(smoothstep(0.02, 0.90, clamp(s, 0.0, 1.0)), 1.5);
}

float evalSkyGate(float skyLight) {
    float s = clamp(skyLight, 0.0, 1.0);
    return pow(smoothstep(0.14, 0.88, s), 1.35);
}

float fresnelPow5(float ndotv) {
    float f = 1.0 - ndotv;
    float f2 = f * f;
    return f2 * f2 * f;
}

vec3 sanitizeMul(vec3 m) {
    return vec3(
        (isnan(m.r) || isinf(m.r)) ? 1.0 : clamp(m.r, 0.0, 1.0),
        (isnan(m.g) || isinf(m.g)) ? 1.0 : clamp(m.g, 0.0, 1.0),
        (isnan(m.b) || isinf(m.b)) ? 1.0 : clamp(m.b, 0.0, 1.0)
    );
}

// Compact GGX sun/point-light sparkle BRDF for water surface glints (F0 = 0.02 matching water Fresnel).
float evalWaterSunGGX(vec3 N, vec3 V, vec3 L, float roughness) {
    float ndotl = max(dot(N, L), 0.0);
    if (ndotl <= 0.0) {
        return 0.0;
    }
    vec3 hRaw = V + L;
    float hLen = length(hRaw);
    if (hLen <= 1e-5) {
        return 0.0;
    }
    vec3 H = hRaw / hLen;
    float ndotv = max(dot(N, V), 0.001);
    float ndoth = max(dot(N, H), 0.0);
    float vdoth = max(dot(V, H), 0.0);
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-6);
    float k = a * 0.5;
    float G = (ndotl / (ndotl * (1.0 - k) + k)) * (ndotv / (ndotv * (1.0 - k) + k));
    float F = 0.02 + 0.98 * fresnelPow5(vdoth);
    return min((D * G * F) / max(4.0 * ndotv, 1e-4), 18.0);
}

float evalWaterFresnel(vec3 Nw, vec3 V, vec3 refrCol, vec3 refl) {
    float ndotv = max(dot(Nw, V), 0.001);
    float fresnel = 0.02 + 0.98 * fresnelPow5(ndotv);
    float rLen = length(refrCol);
    float lLen = length(refl);
    float diff = (rLen + lLen > 1e-4) ? ((rLen - lLen) / (rLen + lLen)) : 0.0;
    diff = sign(diff) * sqrt(abs(diff));
    return clamp(fresnel + 0.55 * diff * (1.0 - fresnel) * fresnel, 0.02, 0.95);
}

void initWaterDda(vec3 p, vec3 dir, out ivec3 voxel, out ivec3 stepDir, out vec3 tMax, out vec3 tDelta) {
    voxel = ivec3(floor(p));
    stepDir = ivec3(dir.x >= 0.0 ? 1 : -1, dir.y >= 0.0 ? 1 : -1, dir.z >= 0.0 ? 1 : -1);
    vec3 invDir = vec3(
        abs(dir.x) > 1e-5 ? (1.0 / dir.x) : 1e30,
        abs(dir.y) > 1e-5 ? (1.0 / dir.y) : 1e30,
        abs(dir.z) > 1e-5 ? (1.0 / dir.z) : 1e30
    );
    vec3 nextB = vec3(
        dir.x >= 0.0 ? float(voxel.x + 1) : float(voxel.x),
        dir.y >= 0.0 ? float(voxel.y + 1) : float(voxel.y),
        dir.z >= 0.0 ? float(voxel.z + 1) : float(voxel.z)
    );
    tMax = vec3(
        abs(dir.x) > 1e-5 ? (nextB.x - p.x) * invDir.x : 1e30,
        abs(dir.y) > 1e-5 ? (nextB.y - p.y) * invDir.y : 1e30,
        abs(dir.z) > 1e-5 ? (nextB.z - p.z) * invDir.z : 1e30
    );
    tDelta = vec3(
        abs(dir.x) > 1e-5 ? abs(invDir.x) : 1e30,
        abs(dir.y) > 1e-5 ? abs(invDir.y) : 1e30,
        abs(dir.z) > 1e-5 ? abs(invDir.z) : 1e30
    );
}

vec3 sampleTranslucentSkyReflection(
    vec3 R, vec3 sunDir, vec3 sunColor, float rawElev,
    int dimMode, vec3 envFogLin, float skyLight, float sunVis
) {
    if (dimMode == 1) {
        return getDimBackdrop(1, envFogLin) * mix(1.05, 0.55, clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
    }
    if (dimMode == 2) {
        return getDimBackdrop(2, envFogLin) * 0.85;
    }
    float skyGate = evalSkyGate(skyLight);
    if (skyGate <= 0.001) {
        return vec3(0.0);
    }
    vec3 sky = evalOverworldSkyColor(R, sunDir, sunColor, rawElev, 0.0);
    float sunCos = max(dot(R, sunDir), 0.0);
    float sc2 = sunCos * sunCos;
    float sc4 = sc2 * sc2;
    float sc8 = sc4 * sc4;
    float sc16 = sc8 * sc8;
    float sc32 = sc16 * sc16;
    float sc64 = sc32 * sc32;
    float sc128 = sc64 * sc64;
    float sunGlint = (sc128 * sc128) * 6.0 + sc32 * 0.15;
    return (sky + sunColor * (sunGlint * sunVis * step(-0.02, rawElev))) * skyGate;
}

// Analytical cloud reflection matching cloud_raymarch.comp / clouds_common.glsl wind & noise scale 1:1.
vec3 evalWaterSkyAndClouds(
    sampler3D cloudNoiseTex, vec3 R, vec3 sunDir, vec3 sunColor, float rawElev,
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
    float dayFactor = clamp((rawElev + 0.08) * 2.5, 0.0, 1.0);
    vec3 sky = evalOverworldSkyColor(R, sunDir, sunColor, rawElev, 0.0);
    if (R.y > 0.02) {
        float sunAlign = max(dot(R, sunDir), 0.0);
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
                vec4 oct = texture(cloudNoiseTex, (wp + wind) * vec3(0.0009765625, 0.00275, 0.0009765625));
                float n = oct.r * 0.58 + oct.g * 0.28 + oct.b * 0.14;
                float d = clamp((n - 0.49) * (1.0 / 0.51), 0.0, 1.0) * hProf;
                d = clamp(d - (1.0 - oct.a) * 0.16, 0.0, 1.0);
                float a = clamp(d * (brightSnell ? 1.15 : 1.45), 0.0, 1.0)
                        * smoothstep(0.02, 0.16, R.y) * smoothstep(1600.0, 450.0, t);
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

// Screen-space perspective-correct linear + binary-search SSR using already-bound GDepth & HdrOpaqueBg.
// Continues marching past foreground occluders instead of terminating on the first failed thickness check.
vec4 traceWaterSSR(
    sampler2D gDepthTex, sampler2D hdrOpaqueBgTex, mat4 mvp, mat4 invCurrMVP,
    vec3 originCamRel, vec3 R, float surfDist, vec2 fragCoord, vec2 uv0
) {
    vec4 clip0 = mvp * vec4(originCamRel, 1.0);
    if (clip0.w <= 0.05) {
        return vec4(0.0);
    }
    vec4 clipDir = mvp * vec4(R, 0.0);
    float tFar = 220.0;
    if (clipDir.w < -1e-5) {
        tFar = min(tFar, (0.15 - clip0.w) / clipDir.w);
        if (tFar <= 0.05) {
            return vec4(0.0);
        }
    }
    vec4 clipEnd = clip0 + clipDir * tFar;
    float invW0 = 1.0 / clip0.w;
    float invW1 = 1.0 / clipEnd.w;
    float z0 = clip0.z * invW0;
    float z1 = clipEnd.z * invW1;
    vec2 uvStart = vec2(clip0.x * invW0 * 0.5 + 0.5, 0.5 - clip0.y * invW0 * 0.5);
    vec2 uvEnd = vec2(clipEnd.x * invW1 * 0.5 + 0.5, 0.5 - clipEnd.y * invW1 * 0.5);
    vec2 duv = uvEnd - uvStart;
    if (dot(duv, duv) < 1e-8) {
        return vec4(0.0);
    }

    float sMax = 1.0;
    if (duv.x > 1e-6) sMax = min(sMax, (0.999 - uvStart.x) / duv.x);
    else if (duv.x < -1e-6) sMax = min(sMax, (0.001 - uvStart.x) / duv.x);
    if (duv.y > 1e-6) sMax = min(sMax, (0.999 - uvStart.y) / duv.y);
    else if (duv.y < -1e-6) sMax = min(sMax, (0.001 - uvStart.y) / duv.y);
    if (sMax <= 1e-4) {
        return vec4(0.0);
    }

    const int STEPS = 28;
    float jitter = ignHash(fragCoord);
    float sPrev = 0.0;
    float tPrev = 0.0;
    int refineBudget = 3;

    for (int i = 0; i < STEPS; ++i) {
        float u = (float(i) + 0.35 + 0.65 * jitter) / float(STEPS);
        float sCurr = sMax * (u * u * 0.65 + u * 0.35);
        vec2 suv = uvStart + duv * sCurr;
        float rayZ = mix(z0, z1, sCurr);
        if (rayZ <= 0.0 || rayZ >= 0.999999) {
            break;
        }
        float invW = mix(invW0, invW1, sCurr);
        float tCurr = (sCurr * tFar * invW1) / max(invW, 1e-6);
        float sceneD = textureLod(gDepthTex, suv, 0.0).r;
        if (sceneD < 0.999999 && rayZ >= sceneD) {
            float stepWorld = max(tCurr - tPrev, 0.25);
            float rayDistC = length(originCamRel + R * tCurr);
            float sceneDistC = length(reconstructCamRelPos(invCurrMVP, suv, sceneD));
            float coarseTol = max(1.2, min(tCurr * 0.28 + stepWorld * 1.1, 14.0));
            if ((rayDistC - sceneDistC) <= coarseTol && refineBudget > 0) {
                refineBudget--;
                float lo = sPrev;
                float hi = sCurr;
                vec2 hitUV = suv;
                float hitD = sceneD;
                for (int b = 0; b < 5; ++b) {
                    float mid = 0.5 * (lo + hi);
                    vec2 uvm = uvStart + duv * mid;
                    float zm = mix(z0, z1, mid);
                    float dm = textureLod(gDepthTex, clamp(uvm, vec2(0.001), vec2(0.999)), 0.0).r;
                    if (dm < 0.999999 && zm >= dm) {
                        hi = mid;
                        hitUV = uvm;
                        hitD = dm;
                    } else {
                        lo = mid;
                    }
                }
                if (dot(hitUV - uv0, hitUV - uv0) >= 2.5e-7) {
                    float invWHit = mix(invW0, invW1, hi);
                    float tHit = (hi * tFar * invW1) / max(invWHit, 1e-6);
                    float rayDist = length(originCamRel + R * tHit);
                    float sceneDist = length(reconstructCamRelPos(invCurrMVP, hitUV, hitD));
                    float thicknessTol = max(0.35, min(tHit * 0.14 + stepWorld * 0.25, 3.5));
                    if (rayDist >= sceneDist - 0.18 && (rayDist - sceneDist) < thicknessTol) {
                        float edge = min(min(hitUV.x, 1.0 - hitUV.x), min(hitUV.y, 1.0 - hitUV.y));
                        return vec4(textureLod(hdrOpaqueBgTex, hitUV, 0.0).rgb, smoothstep(0.0, 0.07, edge));
                    }
                    // Fallback: if sPrev was behind a foreground occluder, check if coarse endpoint sCurr itself is a tight hit
                    float fineTolC = max(0.35, min(tCurr * 0.14 + stepWorld * 0.25, 3.5));
                    if (dot(suv - uv0, suv - uv0) >= 2.5e-7 && rayDistC >= sceneDistC - 0.18 && (rayDistC - sceneDistC) < fineTolC) {
                        float edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
                        return vec4(textureLod(hdrOpaqueBgTex, suv, 0.0).rgb, smoothstep(0.0, 0.07, edge));
                    }
                }
            }
            // Never abort on foreground occluders / failed thickness: continue marching!
        }
        sPrev = sCurr;
        tPrev = tCurr;
    }
    return vec4(0.0);
}

#endif
