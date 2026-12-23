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
    uint surfType = uint(floor(ev.paramsAndFlags.w + 0.5));
    float seed = ev.paramsAndFlags.z;
    float age = ev.posAndAge.w;
    float maxLife = max(ev.paramsAndFlags.x, 1e-4);
    float energyScale = clamp(ev.paramsAndFlags.y, 0.35, 2.0);

    uint dropCount;
    if (surfType == SPLASH_SURF_HARD) {
        dropCount = (seed > 0.45) ? 6u : 5u;
    } else if (surfType == SPLASH_SURF_SOFT) {
        dropCount = (seed > 0.50) ? 3u : 2u;
    } else if (surfType == SPLASH_SURF_WATER) {
        dropCount = 4u;
    } else if (surfType == SPLASH_SURF_PUDDLE) {
        dropCount = 3u;
    } else {
        dropCount = 1u;
    }

    if (subId >= dropCount || age < 0.0 || age > maxLife) {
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
        float sector = 6.2831853 / float(dropCount);
        float azimuth = float(subId) * sector + seed * 6.2831853 + (r0 - 0.5) * sector * 0.65;
        float speed;
        if (surfType == SPLASH_SURF_HARD) {
            speed = mix(0.85, 1.95, r1) * energyScale;
        } else if (surfType == SPLASH_SURF_SOFT) {
            speed = mix(0.45, 1.05, r1) * energyScale;
        } else {
            speed = mix(0.70, 1.45, r1) * energyScale;
        }
        float elev = mix(radians(28.0), radians(70.0), r2);
        float cosE = cos(elev);
        vec2 windXZ = ev.windAndLight.xy;
        vec3 v0 = vec3(cos(azimuth) * cosE * speed, sin(elev) * speed, sin(azimuth) * cosE * speed);
        v0.xz += windXZ * 0.18;

        // Closed-form damped ballistic kinematics (drag coefficient k in [3.6, 5.2] s^-1).
        float k = mix(3.6, 5.2, r3);
        float e = exp(-k * t);
        float oneMinusE = 1.0 - e;
        p = base + (v0 / k) * oneMinusE - vec3(0.0, (g / k) * (t - oneMinusE / k), 0.0);
        v = v0 * e - vec3(0.0, (g / k) * oneMinusE, 0.0);

        if (p.y < base.y - 0.006) {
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

    vec2 lightRG = unpackHalf2x16(floatBitsToUint(ev.windAndLight.z));
    vec2 lightBS = unpackHalf2x16(floatBitsToUint(ev.windAndLight.w));

    vUv = corner;
    vPosCamRel = vertPos;
    vLifeNorm = clamp(t / maxLife, 0.0, 1.0);
    vAmbLocal = max(vec3(lightRG, lightBS.x), vec3(0.0));
    vSunVis = clamp(lightBS.y, 0.0, 1.0);
    vViewDist = viewDist;
    vCoverage = coverage;
    vSurfType = float(surfType);
    vSeed = fract(seed + float(subId) * 0.173);
}
