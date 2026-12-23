#ifndef HYBRID_SPECULAR_COMMON_GLSL
#define HYBRID_SPECULAR_COMMON_GLSL

const uint SPEC_MAT_POLISHED = 11u;
const uint SPEC_MAT_METAL = 15u;

float specularHash21(vec2 p) {
    vec2 q = fract((p + vec2(17.31, 41.17)) * vec2(0.1031, 0.1030));
    q += dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}

float specularPeriodicNoise(vec2 p, float period) {
    vec2 i = floor(p);
    vec2 f = p - i;
    vec2 u = f * f * (3.0 - 2.0 * f);
    vec2 i0 = mod(i, period);
    vec2 i1 = mod(i + 1.0, period);
    float a = specularHash21(vec2(i0.x, i0.y));
    float b = specularHash21(vec2(i1.x, i0.y));
    float c = specularHash21(vec2(i0.x, i1.y));
    float d = specularHash21(vec2(i1.x, i1.y));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float evalRainPuddleMask(vec2 worldXZ) {
    if (any(isnan(worldXZ)) || any(isinf(worldXZ))) {
        return 0.0;
    }
    vec2 wrapped = mod(worldXZ, 1024.0);
    vec2 warp = vec2(
        specularPeriodicNoise(wrapped * (64.0 / 1024.0) + vec2(11.0, 3.0), 64.0),
        specularPeriodicNoise(wrapped * (64.0 / 1024.0) + vec2(37.0, 29.0), 64.0)
    ) - 0.5;
    vec2 p = wrapped + warp * 3.5;
    float n = specularPeriodicNoise(p * (96.0 / 1024.0), 96.0) * 0.55
            + specularPeriodicNoise(p * (224.0 / 1024.0) + vec2(17.0, 41.0), 224.0) * 0.30
            + specularPeriodicNoise(p * (480.0 / 1024.0) + vec2(61.0, 13.0), 480.0) * 0.15;
    return clamp(n, 0.0, 1.0);
}

void evalRainWetness(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    out float outDampFilm,
    out float outPuddle
) {
    outDampFilm = 0.0;
    outPuddle = 0.0;
    if (dimMode != 0 || !(rainWetness > 0.02)
            || !(matId == 1u || matId == SPEC_MAT_POLISHED || matId == SPEC_MAT_METAL)
            || !(skyLight > 0.58) || !(N.y > 0.35)
            || any(isnan(albedoLin)) || any(isinf(albedoLin))) {
        return;
    }

    float basin = evalRainPuddleMask(worldXZ);
    float albLuma = dot(albedoLin, vec3(0.2126, 0.7152, 0.0722));
    float microCrevice = (clamp(albLuma, 0.0, 0.85) - 0.30) * 0.045;
    float localWater = basin - microCrevice;

    float greenExcess = clamp((albedoLin.g - max(albedoLin.r, albedoLin.b)) / max(albedoLin.g, 0.04), 0.0, 1.0);
    float grassFactor = smoothstep(0.08, 0.28, greenExcess) * smoothstep(0.015, 0.045, albedoLin.g);
    float maxC = max(albedoLin.r, max(albedoLin.g, albedoLin.b));
    float minC = min(albedoLin.r, min(albedoLin.g, albedoLin.b));
    float snowSuppress = smoothstep(0.66, 0.78, albLuma) * (1.0 - smoothstep(0.04, 0.10, maxC - minC));

    float dampSkyMask = smoothstep(0.60, 0.88, skyLight);
    float puddleSkyMask = smoothstep(0.66, 0.92, skyLight);
    outDampFilm = (1.0 - 0.90 * snowSuppress) * rainWetness * dampSkyMask
            * smoothstep(0.35, 0.90, N.y)
            * mix(0.45, 1.0, smoothstep(0.28, 0.58, localWater));
    if ((matId == 1u || matId == SPEC_MAT_POLISHED) && N.y > 0.92 && skyLight > 0.62) {
        float puddleThresh = 0.45 + 0.065 * grassFactor;
        float puddleMatScale = mix(1.0, 0.72, grassFactor) * (1.0 - 0.88 * snowSuppress);
        outPuddle = smoothstep(puddleThresh, puddleThresh + 0.14, localWater)
                * rainWetness * puddleSkyMask
                * smoothstep(0.92, 0.98, N.y) * puddleMatScale;
    }
}

vec2 evalRainRippleLayerGrad(vec2 wrappedXZ, float scale, float period, float timeSec, vec2 seedOffset) {
    vec2 p = wrappedXZ * scale + seedOffset;
    vec2 f = floor(p);
    vec2 cell = mod(f, period);
    vec2 local = p - f;

    float seed = specularHash21(cell);
    float jitterX = specularHash21(cell + vec2(17.1, 31.7));
    float jitterZ = specularHash21(cell + vec2(59.3, 13.9));
    vec2 center = vec2(0.30 + 0.40 * jitterX, 0.30 + 0.40 * jitterZ);

    float phase = fract(timeSec * 0.85 + seed);
    vec2 d = local - center;
    float dist = length(d);
    float r = phase * 0.23;
    float dr = dist - r;
    float cellWindow = smoothstep(0.28, 0.18, dist);
    float wave = sin(dr * 58.0) * exp(-abs(dr) * 20.0) * (1.0 - phase) * smoothstep(0.0, 0.12, phase) * cellWindow;
    vec2 dir = (dist > 1e-4) ? (d / dist) : vec2(0.0);
    return dir * wave;
}

vec3 evalRainRippleNormal(vec2 worldXZ, float timeSec, float rainWetness, float puddle, float worldDist) {
    float distFade = 1.0 - smoothstep(10.0, 28.0, worldDist);
    if (distFade <= 0.001 || puddle <= 0.02 || rainWetness <= 0.05
            || any(isnan(worldXZ)) || any(isinf(worldXZ))
            || isnan(timeSec) || isinf(timeSec)
            || isnan(worldDist) || isinf(worldDist)) {
        return vec3(0.0, 1.0, 0.0);
    }

    vec2 wrapped = mod(worldXZ, 1024.0);
    vec2 grad = evalRainRippleLayerGrad(wrapped, 1536.0 / 1024.0, 1536.0, timeSec, vec2(0.0))
              + evalRainRippleLayerGrad(wrapped, 2560.0 / 1024.0, 2560.0, timeSec, vec2(37.0, 19.0));
    float gradLen = length(grad);
    if (isnan(gradLen) || isinf(gradLen)) {
        return vec3(0.0, 1.0, 0.0);
    }
    if (gradLen > 2.0) {
        grad *= (2.0 / gradLen);
    }

    float strength = 0.055 * rainWetness * smoothstep(0.02, 0.42, puddle) * distFade;
    return normalize(vec3(-grad.x * strength, 1.0, -grad.y * strength));
}

bool evalSpecularMaterial(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    out float outRoughness,
    out vec3 outF0,
    out float outMetallic,
    out float outSpecWeight
) {
    if (matId == SPEC_MAT_METAL) {
        outMetallic = 0.85;
        outRoughness = 0.14;
        outF0 = mix(vec3(0.05), max(albedoLin, vec3(0.18)), outMetallic);
        outSpecWeight = 1.0;
        return true;
    }
    if (matId == SPEC_MAT_POLISHED) {
        outMetallic = 0.0;
        outRoughness = 0.22;
        outF0 = vec3(0.05);
        outSpecWeight = 0.92;
        if (dimMode == 0 && rainWetness > 0.02 && N.y > 0.92 && skyLight > 0.62) {
            float dampFilm;
            float puddle;
            evalRainWetness(matId, albedoLin, N, skyLight, rainWetness, worldXZ, dimMode, dampFilm, puddle);
            outRoughness = mix(0.22, 0.04, puddle);
            outF0 = mix(vec3(0.05), vec3(0.025), puddle);
            outSpecWeight = mix(0.92, 0.96, puddle);
        }
        return true;
    }
    if (matId == 1u && dimMode == 0 && rainWetness > 0.02 && N.y > 0.92 && skyLight > 0.62) {
        float dampFilm;
        float puddle;
        evalRainWetness(matId, albedoLin, N, skyLight, rainWetness, worldXZ, dimMode, dampFilm, puddle);
        if (puddle > 0.02) {
            outMetallic = 0.0;
            outRoughness = mix(0.15, 0.035, puddle);
            outF0 = vec3(0.020);
            outSpecWeight = smoothstep(0.02, 0.48, puddle) * 0.95;
            return true;
        }
    }
    outRoughness = 0.0;
    outF0 = vec3(0.0);
    outMetallic = 0.0;
    outSpecWeight = 0.0;
    return false;
}

vec3 evalFresnelSchlick(float cosTheta, vec3 F0) {
    float c = clamp(1.0 - cosTheta, 0.0, 1.0);
    float c2 = c * c;
    return F0 + (vec3(1.0) - F0) * (c2 * c2 * c);
}

vec3 evalFresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    float c = clamp(1.0 - cosTheta, 0.0, 1.0);
    float c2 = c * c;
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * (c2 * c2 * c);
}

void buildSpecularOnb(vec3 n, out vec3 t, out vec3 b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bx = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * bx, -s * n.x);
    b = vec3(bx, s + n.y * n.y * a, -n.y);
}

vec3 sampleGgxReflection(vec3 N, vec3 V, float roughness, vec2 xi) {
    float r = clamp(roughness, 0.02, 1.0);
    float a = max(r * r, 1e-4);
    float a2 = a * a;
    float u1 = clamp(xi.x, 0.0, 0.99999);
    float u2 = xi.y;

    float cosTheta = sqrt(max((1.0 - u1) / max(1.0 + (a2 - 1.0) * u1, 1e-6), 0.0));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float phi = 6.2831853 * u2;

    vec3 t, b;
    buildSpecularOnb(N, t, b);
    vec3 H = t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + N * cosTheta;
    float hLen = length(H);
    H = (hLen > 1e-5) ? (H / hLen) : N;

    vec3 R = reflect(-V, H);
    if (dot(R, N) <= 0.02) {
        R = reflect(-V, N);
    }
    float rLen = length(R);
    return (rLen > 1e-5) ? (R / rLen) : N;
}

#endif
