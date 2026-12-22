#ifndef HYBRID_TRANSLUCENT_WATER_OPTICS_GLSL
#define HYBRID_TRANSLUCENT_WATER_OPTICS_GLSL

#include "hybrid/common.glsl"
#include "hybrid/atmosphere.glsl"

float curveSkyLight(float s) {
    return pow(smoothstep(0.02, 0.90, clamp(s, 0.0, 1.0)), 1.5);
}

float evalSkyGate(float skyLight) {
    return smoothstep(0.04, 0.35, clamp(skyLight, 0.0, 1.0));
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

// Analytical cloud reflection matching cloud_halfres.comp wind & noise scale 1:1.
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

// Fast clip-space linear + binary-search SSR using already-bound GDepth & HdrOpaqueBg.
vec4 traceWaterSSR(
    sampler2D gDepthTex, sampler2D hdrOpaqueBgTex, mat4 mvp, mat4 invCurrMVP,
    vec3 originCamRel, vec3 R, float surfDist, vec2 fragCoord, vec2 uv0
) {
    vec4 clip0 = mvp * vec4(originCamRel, 1.0);
    vec4 clipDir = mvp * vec4(R, 0.0);
    float stepLen = max(0.10, surfDist * 0.016);
    float tPrev = 0.0;
    float tCurr = stepLen * (0.45 + 0.55 * ignHash(fragCoord));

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
        float sceneD = textureLod(gDepthTex, suv, 0.0).r;
        if (sceneD < 0.999999 && ndc.z >= sceneD) {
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
                float dm = textureLod(gDepthTex, clamp(uvm, vec2(0.001), vec2(0.999)), 0.0).r;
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
            float rayDist = length(originCamRel + R * hi);
            float sceneDist = length(reconstructCamRelPos(invCurrMVP, hitUV, hitD));
            float thicknessTol = max(0.20, min(hi * 0.085, 0.75));
            if (rayDist >= sceneDist - 0.12 && (rayDist - sceneDist) < thicknessTol) {
                float edge = min(min(hitUV.x, 1.0 - hitUV.x), min(hitUV.y, 1.0 - hitUV.y));
                return vec4(textureLod(hdrOpaqueBgTex, hitUV, 0.0).rgb, smoothstep(0.0, 0.07, edge));
            }
            return vec4(0.0);
        }
        tPrev = tCurr;
        stepLen *= 1.20;
        tCurr += stepLen;
    }
    return vec4(0.0);
}

#endif
