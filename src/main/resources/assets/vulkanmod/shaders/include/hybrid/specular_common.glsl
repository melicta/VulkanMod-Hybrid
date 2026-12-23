#ifndef HYBRID_SPECULAR_COMMON_GLSL
#define HYBRID_SPECULAR_COMMON_GLSL

const uint SPEC_MAT_POLISHED = 11u;
const uint SPEC_MAT_METAL = 15u;

float specularHash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float specularValueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);

    float a = specularHash21(i);
    float b = specularHash21(i + vec2(1.0, 0.0));
    float c = specularHash21(i + vec2(0.0, 1.0));
    float d = specularHash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float evalRainPuddleMask(vec2 worldXZ) {
    if (any(isnan(worldXZ)) || any(isinf(worldXZ))) {
        return 0.0;
    }
    vec2 wrapped = mod(worldXZ, 1024.0);
    float n1 = specularValueNoise(wrapped * 0.14);
    float n2 = specularValueNoise(wrapped * 0.37 + vec2(17.3, 41.9));
    float n = n1 * 0.68 + n2 * 0.32;
    return smoothstep(0.42, 0.74, n);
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
        return true;
    }
    if (matId == 1u && dimMode == 0 && rainWetness > 0.02 && N.y > 0.75 && skyLight > 0.72) {
        float puddle = evalRainPuddleMask(worldXZ) * rainWetness * smoothstep(0.72, 0.92, skyLight);
        if (puddle > 0.05) {
            outMetallic = 0.0;
            outRoughness = mix(0.28, 0.08, puddle);
            outF0 = vec3(0.028);
            outSpecWeight = puddle * 0.85;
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
