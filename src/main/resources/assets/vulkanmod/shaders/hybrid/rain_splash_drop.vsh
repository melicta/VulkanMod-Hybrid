#version 450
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

layout (binding = 2, std430) readonly buffer VisibleSplashDropIndicesBuf {
    uint visibleSplashDropIndices[];
};

layout (location = 0) out vec2 vUv;            // x in [-1, 1], y in [0, 1] (0=tail, 1=head)
layout (location = 1) out vec3 vPosCamRel;
layout (location = 2) out float vLifeNorm;
layout (location = 3) out vec3 vAmbLocal;
layout (location = 4) out float vSunVis;
layout (location = 5) out float vViewDist;
layout (location = 6) out float vCoverage;
layout (location = 7) out float vSurfType;
layout (location = 8) out float vSeed;

// Two triangles forming a quad (u in [-1,1], v in [0,1]).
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
    vSurfType = 0.0;
    vSeed = 0.0;
}

void main() {
    uint eventIdx = visibleSplashDropIndices[gl_InstanceIndex];
    SplashEvent ev = splashEvents[eventIdx];

    uint subId = uint(gl_VertexIndex) / 6u;
    uint cornerIdx = uint(gl_VertexIndex) % 6u;
    uint surfType = rainUnpackSplashSurfType(ev.paramsAndFlags.w);
    uint faceId = rainUnpackSplashFaceId(ev.paramsAndFlags.w);
    vec3 surfN = rainFaceNormal(faceId);
    float energyScale = ev.paramsAndFlags.y;
    float dropLife = (surfType == SPLASH_SURF_WATER) ? rainWaterAboveDropLife(energyScale) : ev.paramsAndFlags.x;
    float age = ev.posAndAge.w;
    if (age < 0.0 || age >= dropLife) {
        emitDegenerate();
        return;
    }
    float lifeNorm = clamp(age / max(dropLife, 1e-4), 0.0, 1.0);
    vec2 vInXZ = unpackHalf2x16(ev.velAndLight.x);
    vec2 vInYDiam = unpackHalf2x16(ev.velAndLight.y);
    vec3 vIn = vec3(vInXZ.x, vInYDiam.x, vInXZ.y);
    vec2 ambRG = unpackHalf2x16(ev.velAndLight.z);
    vec2 ambBSun = unpackHalf2x16(ev.velAndLight.w);
    vec3 ambLocal = max(vec3(ambRG, ambBSun.x), vec3(0.0));
    float sunVis = clamp(ambBSun.y, 0.0, 1.0);
    float seed = ev.paramsAndFlags.z;

    // Unified surface-frame decomposition (works identically on horizontal floors/water AND vertical walls).
    float vN = max(-dot(vIn, surfN), 0.1);
    vec3 vTvec = vIn + vN * surfN;
    float vT = length(vTvec);
    vec3 fallbackT1 = (abs(surfN.y) > 0.5) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, -1.0, 0.0);
    vec3 t1 = (vT > 1e-3) ? (vTvec / vT) : fallbackT1;
    vec3 t2 = cross(surfN, t1);
    float slant = smoothstep(0.08, 1.15, vT / max(vN, 0.5));

    // Dynamic droplet count (vertexCount = 36, max 6 quads).
    float eNorm = clamp((energyScale - 0.55) / 1.10, 0.0, 1.0);
    uint dropCount;
    if (surfType == SPLASH_SURF_HARD) {
        dropCount = clamp(uint(round(mix(3.0, 6.0, eNorm))), 3u, 6u);
    } else if (surfType == SPLASH_SURF_WATER) {
        dropCount = clamp(uint(round(mix(3.0, 6.0, eNorm * (0.65 + 0.35 * slant)))), 3u, 6u);
    } else if (surfType == SPLASH_SURF_PUDDLE) {
        dropCount = clamp(uint(round(mix(2.0, 5.0, eNorm))), 2u, 5u);
    } else if (surfType == SPLASH_SURF_SOFT) {
        dropCount = (seed > 0.5) ? 3u : 2u;
    } else {
        dropCount = 1u;
    }

    if (subId >= dropCount) {
        emitDegenerate();
        return;
    }

    uint rng = hashUint(eventIdx * 747796405u + subId * 2891336453u + floatBitsToUint(seed) * 1664525u + 1013904223u);
    float r0 = nextRand(rng);
    float r1 = nextRand(rng);
    float r2 = nextRand(rng);
    float r3 = nextRand(rng);
    float r4 = nextRand(rng);

    vec3 base = ev.posAndAge.xyz;
    float t = age;
    const float g = RAIN_GRAVITY;

    vec3 p;
    vec3 v;
    if (surfType == SPLASH_SURF_FOLIAGE_DRIP) {
        vec3 v0 = vec3(0.0, -0.20, 0.0);
        p = base + v0 * t - vec3(0.0, 0.5 * g * t * t, 0.0);
        v = v0 - vec3(0.0, g * t, 0.0);
    } else {
        // Branchless Wrapped-Cauchy forward azimuth bias (Rioboo / Mundo / Gielen).
        float sector = 6.2831853 / float(dropCount);
        float theta0 = (float(subId) + 0.5 + (r0 - 0.5) * 0.65) * sector + (seed - 0.5) * sector - 3.14159265;
        float cos0 = cos(theta0);
        float sin0 = sin(theta0);
        float rho = slant * ((surfType == SPLASH_SURF_SOFT) ? 0.45 : 0.66);
        float denom = max(1.0 + rho * rho + 2.0 * rho * cos0, 1e-4);
        float cosPhi = ((1.0 + rho * rho) * cos0 + 2.0 * rho) / denom;
        float sinPhi = ((1.0 - rho * rho) * sin0) / denom;

        // Bird (2009) backward crown suppression.
        if (slant > 0.55 && cosPhi < -0.25 && r1 < (slant - 0.55) * (-cosPhi) * 1.8) {
            emitDegenerate();
            return;
        }

        // Asymmetric elevation angle and ejection speed.
        float b = cosPhi * slant;
        float eScale = clamp(energyScale, 0.35, 2.0);
        float eMin;
        float eMax;
        float baseSpeed;
        if (surfType == SPLASH_SURF_HARD) {
            eMin = radians(mix(26.0, 14.0, max(b, 0.0)) + 24.0 * max(-b, 0.0));
            eMax = radians(mix(62.0, 40.0, max(b, 0.0)) + 14.0 * max(-b, 0.0));
            baseSpeed = mix(0.85, 1.95, r1) * eScale;
        } else if (surfType == SPLASH_SURF_SOFT) {
            eMin = radians(mix(32.0, 24.0, max(b, 0.0)) + 18.0 * max(-b, 0.0));
            eMax = radians(mix(66.0, 50.0, max(b, 0.0)) + 8.0 * max(-b, 0.0));
            baseSpeed = mix(0.45, 1.05, r1) * eScale;
        } else {
            eMin = radians(mix(36.0, 20.0, max(b, 0.0)) + 18.0 * max(-b, 0.0));
            eMax = radians(mix(64.0, 46.0, max(b, 0.0)) + 12.0 * max(-b, 0.0));
            baseSpeed = mix(0.70, 1.45, r1) * eScale;
        }
        float elev = mix(eMin, eMax, r2);
        float kv = (surfType == SPLASH_SURF_SOFT) ? 0.40 : 0.65;
        float speed = baseSpeed * max(0.28, 1.0 + kv * slant * cosPhi);
        vec3 v0 = speed * (cos(elev) * (cosPhi * t1 + sinPhi * t2) + sin(elev) * surfN);

        // Closed-form drag toward boundary-layer air (drag coefficient k in [3.6, 5.2] s^-1).
        float k = mix(3.6, 5.2, r3);
        vec3 wAir = vec3(vIn.x, 0.0, vIn.z) * 0.38;
        if (faceId != 0u) {
            wAir -= surfN * min(dot(wAir, surfN), 0.0);
        }
        vec3 vInf = wAir + vec3(0.0, -g / k, 0.0);
        float e = exp(-k * age);
        p = base + vInf * age + ((v0 - vInf) / k) * (1.0 - e);
        v = vInf + (v0 - vInf) * e;

        if (dot(p - base, surfN) < -0.006) {
            emitDegenerate();
            return;
        }
    }

    vec3 eyePos = params.eyeCamRelAndFov.xyz;
    vec3 toCam = eyePos - p;
    float viewDist = max(length(toCam), 0.15);
    vec3 viewDir = toCam / viewDist;

    // Velocity-aligned stretched bead quad (tail along -v * 0.0085).
    vec3 tailVec = v * 0.0085;
    float tailLen = length(tailVec);
    vec3 dir = (tailLen > 1e-4) ? (tailVec / tailLen) : vec3(0.0, 1.0, 0.0);
    if (abs(dot(viewDir, dir)) > 0.98) {
        dir = normalize(params.camRightAndNear.xyz * 0.01 + vec3(0.0, 1.0, 0.0));
    }

    vec3 side = cross(viewDir, dir);
    float sideLen = length(side);
    side = (sideLen > 1e-4) ? (side / sideLen) : params.camRightAndNear.xyz;

    float physRadius = mix(0.0012, 0.0028, r4) * ((surfType == SPLASH_SURF_FOLIAGE_DRIP) ? 1.35 : 1.0);
    float tanHalfFovY = max(params.eyeCamRelAndFov.w, 0.1);
    float displayH = max(params.displaySizeAndJitter.y, 1.0);
    float pixelWorldSize = (2.0 * viewDist * tanHalfFovY) / displayH;
    float minHalfWidth = pixelWorldSize * 0.85;
    float halfWidth = max(physRadius, minHalfWidth);
    float rawCov = clamp(physRadius / halfWidth, 0.45, 1.0);
    float coverage = mix(rawCov, sqrt(rawCov), 0.50);

    float halfLen = max(tailLen * 0.5, halfWidth * 1.15);
    vec3 quadCenter = p - dir * (halfLen * 0.35);

    vec2 corner = QUAD_CORNERS[cornerIdx];
    vec3 vertPos = quadCenter + side * (corner.x * halfWidth) + dir * ((corner.y - 0.5) * (halfLen * 2.0));

    gl_Position = params.currUnjitteredVP * vec4(vertPos, 1.0);

    vUv = corner;
    vPosCamRel = vertPos;
    vLifeNorm = lifeNorm;
    vAmbLocal = ambLocal;
    vSunVis = sunVis;
    vViewDist = viewDist;
    vCoverage = coverage;
    vSurfType = float(surfType);
    vSeed = fract(seed + float(subId) * 0.173);
}
