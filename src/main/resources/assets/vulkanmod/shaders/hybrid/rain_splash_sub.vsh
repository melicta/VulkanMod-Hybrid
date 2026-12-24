#version 460
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/params.glsl"
#include "hybrid/common.glsl"
#include "hybrid/rain_common.glsl"

layout (binding = 0, std430) readonly buffer RainParamsBuf {
    HYBRID_RAIN_PARAMS_FIELDS
} params;

layout (binding = 1, std430) readonly buffer SplashParticlesBuf {
    SplashEvent splashEvents[];
};

layout (binding = 2, std430) readonly buffer VisibleSplashSubIndicesBuf {
    uint visibleSplashSubIndices[];
};

layout (location = 0) out vec2 vUv;
layout (location = 1) out vec3 vAmbLocal;
layout (location = 2) out float vDepthBelow;
layout (location = 3) out vec3 vViewPos;
layout (location = 4) out float vPhase;
layout (location = 5) out float vCoverage;
layout (location = 6) out float vSunVis;
layout (location = 7) flat out float vIsBubble;

// Two triangles forming a quad (u in [-1, 1], v in [0, 1]).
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
    vAmbLocal = vec3(0.0);
    vDepthBelow = 0.0;
    vViewPos = vec3(0.0);
    vPhase = 0.0;
    vCoverage = 0.0;
    vSunVis = 0.0;
    vIsBubble = 0.0;
}

void main() {
    uint eventIdx = visibleSplashSubIndices[gl_InstanceIndex];
    SplashEvent ev = splashEvents[eventIdx];

    uint subId = uint(gl_VertexIndex) / 6u;
    uint cornerIdx = uint(gl_VertexIndex) % 6u;
    uint surfType = rainUnpackSplashSurfType(ev.paramsAndFlags.w);
    float waterClearDepth = rainUnpackSplashWaterDepth(ev.paramsAndFlags.w);
    float maxLife = max(ev.paramsAndFlags.x, 1e-4);
    float energyScale = clamp(ev.paramsAndFlags.y, 0.35, 2.0);
    float seed = ev.paramsAndFlags.z;
    float age = ev.posAndAge.w;

    if (surfType != SPLASH_SURF_WATER || age < 0.0 || age >= maxLife || waterClearDepth <= 0.12) {
        emitDegenerate();
        return;
    }

    vec2 vInXZ = unpackHalf2x16(ev.velAndLight.x);
    vec2 vInYDiam = unpackHalf2x16(ev.velAndLight.y);
    vec3 vIn = vec3(vInXZ.x, vInYDiam.x, vInXZ.y);
    float diamMm = vInYDiam.y;
    vec2 lightRG = unpackHalf2x16(ev.velAndLight.z);
    vec2 lightBS = unpackHalf2x16(ev.velAndLight.w);
    vec3 ambLocal = max(vec3(lightRG, lightBS.x), vec3(0.0));
    float sunVis = clamp(lightBS.y, 0.0, 1.0);

    vec3 surfPos = ev.posAndAge.xyz - vec3(0.0, 0.005, 0.0);
    float dNorm = clamp((diamMm - 0.72) / 2.80, 0.0, 1.0);
    float maxAllowedDepth = max(waterClearDepth - 0.04, 0.03);

    vec3 eyePos = params.eyeCamRelAndFov.xyz;
    float tanHalfFovY = max(params.eyeCamRelAndFov.w, 0.1);
    float displayH = max(params.displaySizeAndJitter.y, 1.0);

    vec3 v0 = vec3(vIn.x * 0.42, vIn.y * 0.34, vIn.z * 0.42);
    float kSub = mix(34.0, 24.0, dNorm);

    if (subId == 0u) {
        // Quad 0: Subsurface oblique entry cavity plume.
        float tCav = mix(0.055, 0.095, dNorm);
        if (age >= tCav) {
            emitDegenerate();
            return;
        }

        float eCav = exp(-kSub * age);
        vec3 pTip = surfPos + (v0 / kSub) * (1.0 - eCav);
        float tipDepth = min(max(surfPos.y - pTip.y, 0.0), maxAllowedDepth);
        pTip.y = surfPos.y - tipDepth;

        float u = clamp(age / tCav, 0.0, 1.0);
        float topFrac = (u <= 0.48) ? 0.0 : smoothstep(0.48, 1.0, u) * 0.82;
        vec3 pTop = mix(surfPos, pTip, topFrac);
        vec3 axisVec = pTip - pTop;
        float axisLen = length(axisVec);
        if (axisLen < 0.004) {
            emitDegenerate();
            return;
        }

        vec3 midPos = 0.5 * (pTop + pTip);
        vec3 toCam = eyePos - midPos;
        float viewDist = max(length(toCam), 0.15);
        vec3 viewDir = toCam / viewDist;

        vec3 axis = axisVec / axisLen;
        vec3 side = cross(viewDir, axis);
        float sideLen = length(side);
        side = (sideLen > 1e-4) ? (side / sideLen) : params.camRightAndNear.xyz;

        float pixelWorldSize = (2.0 * viewDist * tanHalfFovY) / displayH;
        float physRad = mix(0.0045, 0.0095, dNorm) * (1.0 - 0.35 * smoothstep(0.48, 1.0, u));
        float halfWidth = max(physRad, pixelWorldSize * 0.90);
        float rawCov = clamp(physRad / halfWidth, 0.42, 1.0);
        float coverage = mix(rawCov, sqrt(rawCov), 0.35);

        vec2 corner = QUAD_CORNERS[cornerIdx]; // x in [-1, 1], y in [0, 1] (0=top, 1=tip)
        vec3 vertPos = mix(pTop, pTip, corner.y) + side * (corner.x * halfWidth);
        float depthBelow = max(surfPos.y - vertPos.y, 0.0);

        gl_Position = params.currUnjitteredVP * vec4(vertPos, 1.0);
        vUv = corner;
        vAmbLocal = ambLocal;
        vDepthBelow = depthBelow;
        vViewPos = vertPos;
        vPhase = u;
        vCoverage = coverage;
        vSunVis = sunVis;
        vIsBubble = 0.0;
        return;
    }

    // Quads 1..3: Entrained buoyant micro-bubbles.
    uint rngSeed = hashUint(eventIdx * 747796405u + floatBitsToUint(seed) * 1664525u + 1013904223u);
    float rSeed = nextRand(rngSeed);
    uint bubbleCount = 1u + uint(clamp(floor(dNorm * 2.4 + rSeed * 0.8), 0.0, 2.0));

    uint rng = hashUint(eventIdx * 747796405u + subId * 2891336453u + floatBitsToUint(seed) * 1664525u + 1013904223u);
    float r0 = nextRand(rng);
    float r1 = nextRand(rng);
    float r2 = nextRand(rng);
    float r3 = nextRand(rng);
    float r4 = nextRand(rng);
    float r5 = nextRand(rng);
    float r6 = nextRand(rng);
    float r7 = nextRand(rng);
    float r8 = nextRand(rng);

    float tDetach = mix(0.030, 0.056, dNorm) + r0 * 0.016;
    float tau = age - tDetach;
    if (subId > bubbleCount || tau <= 0.0) {
        emitDegenerate();
        return;
    }

    // Detachment origin near pTip(tDetach) with +-8..16 mm scatter and depth fraction 0.62..1.0.
    float eCavDet = exp(-kSub * tDetach);
    vec3 pTipDet = surfPos + (v0 / kSub) * (1.0 - eCavDet);
    float tipDepthDet = min(max(surfPos.y - pTipDet.y, 0.0), maxAllowedDepth);
    pTipDet.y = surfPos.y - tipDepthDet;

    float depthFrac = mix(0.62, 1.0, r5);
    float angle = r6 * 6.2831853;
    float cosA = cos(angle);
    float sinA = sin(angle);
    float scatterR = mix(0.008, 0.016, r7);
    vec3 pDet = vec3(
        pTipDet.x + cosA * scatterR,
        surfPos.y - min(tipDepthDet * depthFrac, maxAllowedDepth),
        pTipDet.z + sinA * scatterR
    );

    // Bubble radius & closed-form buoyant rise with damped pinch-off kick and helical wobble.
    float rPhys = (subId == 1u) ? mix(0.0022, 0.0038, dNorm) : mix(0.0013, 0.0025, r1);
    float rNorm = clamp((rPhys - 0.0013) / 0.0025, 0.0, 1.0);
    float vBuoy = mix(0.15, 0.27, rNorm);
    float kB = mix(22.0, 14.0, rNorm);

    vec3 vInit = vec3(cosA, -0.35, sinA) * mix(0.06, 0.16, r2);
    vInit.xz += vIn.xz * 0.08;

    float eB = exp(-kB * tau);
    vec3 pB = pDet + ((vInit - vec3(0.0, vBuoy, 0.0)) / kB) * (1.0 - eB) + vec3(0.0, vBuoy * tau, 0.0);
    float wAmp = mix(0.002, 0.005, r3) * (1.0 - exp(-8.0 * tau));
    float omega = mix(28.0, 46.0, r4);
    float phi0 = r8 * 6.2831853;
    float phi1 = fract(r8 * 3.71 + r5 * 1.93) * 6.2831853;
    pB.xz += wAmp * vec2(sin(omega * tau + phi0), cos(0.83 * omega * tau + phi1));

    float depthBelow = surfPos.y - pB.y;
    if (depthBelow <= 0.004 || depthBelow > maxAllowedDepth) {
        emitDegenerate();
        return;
    }

    float surfFade = smoothstep(0.004, 0.032, depthBelow)
                   * smoothstep(0.0, 0.020, tau)
                   * (1.0 - smoothstep(maxLife * 0.80, maxLife, age));

    vec3 toCam = eyePos - pB;
    float viewDist = max(length(toCam), 0.15);
    vec3 viewDir = toCam / viewDist;

    vec3 rightAxis = params.camRightAndNear.xyz;
    vec3 upAxis = cross(viewDir, rightAxis);
    float upLen = length(upAxis);
    if (upLen > 1e-4) {
        upAxis /= upLen;
        rightAxis = normalize(cross(upAxis, viewDir));
    } else {
        upAxis = vec3(0.0, 1.0, 0.0);
        rightAxis = normalize(cross(upAxis, viewDir));
    }

    float pixelWorldSize = (2.0 * viewDist * tanHalfFovY) / displayH;
    float halfW = max(rPhys, pixelWorldSize * 0.95);
    float rawCov = clamp(rPhys / halfW, 0.35, 1.0);
    float coverage = mix(rawCov, sqrt(rawCov), 0.35);

    vec2 corner = QUAD_CORNERS[cornerIdx];
    vec2 bUv = vec2(corner.x, corner.y * 2.0 - 1.0); // [-1, 1] x [-1, 1]
    vec3 vertPos = pB + rightAxis * (bUv.x * halfW) + upAxis * (bUv.y * halfW);

    // Keep energyScale referenced in case future tuning scales bubble visibility.
    float eVis = clamp(mix(0.88, 1.08, (energyScale - 0.55) / 1.10), 0.85, 1.10);

    gl_Position = params.currUnjitteredVP * vec4(vertPos, 1.0);
    vUv = bUv;
    vAmbLocal = ambLocal;
    vDepthBelow = depthBelow;
    vViewPos = vertPos;
    vPhase = surfFade;
    vCoverage = coverage * eVis;
    vSunVis = sunVis;
    vIsBubble = 1.0;
}
