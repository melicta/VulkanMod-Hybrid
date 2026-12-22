#ifndef HYBRID_LIGHT_COMMON_GLSL
#define HYBRID_LIGHT_COMMON_GLSL

bool sameMatClass(uint a, uint b) {
    if (a == 0u || b == 0u) {
        return false;
    }
    if ((a == 8u) != (b == 8u)) {
        return false;
    }
    bool aFol = (a == 2u || a == 5u);
    bool bFol = (b == 2u || b == 5u);
    return aFol == bFol;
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

// Q8.8 fixed-point reservoir packing anchored to lightGridOriginBlock - 64.
uvec4 packResState(vec3 lightPosCamRel, float power, vec3 lightGridCamOffset) {
    if (power <= 0.0) {
        return uvec4(0u);
    }
    vec3 gridPos = lightPosCamRel + lightGridCamOffset + vec3(64.0);
    uvec3 q = uvec3(clamp(round(gridPos * 256.0), 0.0, 65535.0));
    uint p = uint(clamp(round(power * 256.0), 1.0, 65535.0));
    return uvec4(q, p);
}

bool unpackResState(uvec4 raw, ivec3 originDeltaBlocks, vec3 lightGridCamOffset, out vec3 lightPosCamRel, out float power) {
    if (raw.w == 0u) {
        lightPosCamRel = vec3(0.0);
        power = 0.0;
        return false;
    }
    ivec3 q = ivec3(raw.xyz) - originDeltaBlocks * 256;
    if (any(lessThan(q, ivec3(0))) || any(greaterThan(q, ivec3(65535)))) {
        lightPosCamRel = vec3(0.0);
        power = 0.0;
        return false;
    }
    lightPosCamRel = vec3(q) * (1.0 / 256.0) - vec3(64.0) - lightGridCamOffset;
    power = float(raw.w) * (1.0 / 256.0);
    return true;
}

vec3 bounceReflectance(vec3 albedo) {
    float luma = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
    vec3 neutralTint = mix(albedo, vec3(luma), 0.30);
    return clamp(neutralTint * 0.96 + vec3(0.025), vec3(0.04), vec3(0.78));
}

// Shared sky-exit shadow map test (matches evalSunShadowFast in diffuse_gi_dda.comp / irc_update.comp).
// Pass useSkyLightFallback = true in diffuse_gi_dda, false (with skyLight = 0.0) in irc_update.
float isPointLitInShadowMap(
    sampler2D shadowMapTex,
    mat4 shadowVP,
    int dimMode,
    float sunIntensity,
    vec3 camRelPos,
    vec3 hitNormal,
    float skyLight,
    bool useSkyLightFallback
) {
    if (dimMode != 0 || sunIntensity <= 0.001) {
        return 0.0;
    }
    vec4 sc = shadowVP * vec4(camRelPos + hitNormal * 0.06, 1.0);
    vec3 ndc = sc.xyz / sc.w;
    vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) {
        return useSkyLightFallback ? smoothstep(0.15, 0.70, skyLight) : 0.0;
    }
    float mapDepth = texture(shadowMapTex, suv).r;
    if (mapDepth >= 0.99999) {
        if (!useSkyLightFallback) {
            return 0.0;
        }
        if (skyLight < 0.15) {
            return smoothstep(0.05, 0.45, skyLight);
        }
    }
    return ((ndc.z - 0.00065) <= mapDepth) ? 1.0 : 0.0;
}

#endif
