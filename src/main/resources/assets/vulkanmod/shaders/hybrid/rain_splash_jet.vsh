#version 450
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/params.glsl"
#include "hybrid/rain_common.glsl"

layout (binding = 0, std430) readonly buffer RainParamsBuf {
    HYBRID_RAIN_PARAMS_FIELDS
} params;

layout (binding = 1, std430) readonly buffer SplashParticlesBuf {
    SplashEvent splashEvents[];
};

layout (binding = 2, std430) readonly buffer VisibleSplashJetIndicesBuf {
    uint visibleSplashJetIndices[];
};

layout (location = 0) out vec2 vUv;            // x in [-1, 1], y in [0, 1] (0=surface base, 1=crown peak)
layout (location = 1) out vec3 vPosCamRel;
layout (location = 2) out float vLifeNorm;
layout (location = 3) out vec3 vAmbLocal;
layout (location = 4) out float vSunVis;
layout (location = 5) out float vViewDist;
layout (location = 6) out float vCoverage;
layout (location = 7) out float vIsWater;
layout (location = 8) out float vSeed;

// Two triangles forming a vertical quad (u in [-1,1], v in [0,1]).
const vec2 QUAD_CORNERS[6] = vec2[6](
    vec2(-1.0, 0.0),
    vec2( 1.0, 0.0),
    vec2( 1.0, 1.0),
    vec2(-1.0, 0.0),
    vec2( 1.0, 1.0),
    vec2(-1.0, 1.0)
);

void emitDegenerate() {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vUv = vec2(0.0);
    vPosCamRel = vec3(0.0);
    vLifeNorm = 1.0;
    vAmbLocal = vec3(0.0);
    vSunVis = 0.0;
    vViewDist = 100.0;
    vCoverage = 0.0;
    vIsWater = 0.0;
    vSeed = 0.0;
}

void main() {
    uint eventIdx = visibleSplashJetIndices[gl_InstanceIndex];
    SplashEvent ev = splashEvents[eventIdx];

    float age = ev.posAndAge.w;
    float maxLife = max(ev.paramsAndFlags.x, 1e-4);
    if (age < 0.0 || age > maxLife) {
        emitDegenerate();
        return;
    }

    vec3 base = ev.posAndAge.xyz;
    float energyScale = clamp(ev.paramsAndFlags.y, 0.35, 2.0);
    float seed = ev.paramsAndFlags.z;
    uint surfType = uint(floor(ev.paramsAndFlags.w + 0.5));
    bool isWater = (surfType == SPLASH_SURF_WATER);
    float surfScale = isWater ? 1.0 : 0.65;

    // Strictly vertical +Y Worthington micro-jet axis (NEVER tilt with camUp!).
    const vec3 upAxis = vec3(0.0, 1.0, 0.0);
    vec2 toCamRaw = params.eyeCamRelAndFov.xz - base.xz;
    float hLen = length(toCamRaw);
    vec2 toCamXZ = (hLen > 1e-4) ? (toCamRaw / hLen) : vec2(0.0, 1.0);
    vec3 rightAxis = vec3(-toCamXZ.y, 0.0, toCamXZ.x);

    float viewDist = max(length(params.eyeCamRelAndFov.xyz - base), 0.15);
    float peakHeight = mix(0.024, 0.054, seed) * energyScale * surfScale;
    float physRadius = mix(0.0030, 0.0058, fract(seed * 7.13 + 0.29)) * energyScale * surfScale;

    float tanHalfFovY = max(params.eyeCamRelAndFov.w, 0.1);
    float displayH = max(params.displaySizeAndJitter.y, 1.0);
    float pixelWorldSize = (2.0 * viewDist * tanHalfFovY) / displayH;
    float minHalfWidth = pixelWorldSize * 1.15;
    float halfWidth = max(physRadius, minHalfWidth);
    float rawCov = clamp(physRadius / halfWidth, 0.45, 1.0);
    float coverage = mix(rawCov, sqrt(rawCov), 0.50);

    // Extra vertical headroom above peakHeight so the pinched-off rising bead fits inside [0, 1].
    float quadHeight = peakHeight * 1.25;
    vec2 corner = QUAD_CORNERS[gl_VertexIndex];
    vec3 vertPos = base + rightAxis * (corner.x * halfWidth * 1.45) + upAxis * (corner.y * quadHeight);

    gl_Position = params.currUnjitteredVP * vec4(vertPos, 1.0);

    vec2 lightRG = unpackHalf2x16(floatBitsToUint(ev.windAndLight.z));
    vec2 lightBS = unpackHalf2x16(floatBitsToUint(ev.windAndLight.w));

    vUv = corner;
    vPosCamRel = vertPos;
    vLifeNorm = clamp(age / maxLife, 0.0, 1.0);
    vAmbLocal = max(vec3(lightRG, lightBS.x), vec3(0.0));
    vSunVis = clamp(lightBS.y, 0.0, 1.0);
    vViewDist = viewDist;
    vCoverage = coverage;
    vIsWater = isWater ? 1.0 : 0.0;
    vSeed = seed;
}
