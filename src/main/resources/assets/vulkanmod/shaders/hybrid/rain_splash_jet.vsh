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
layout (location = 9) out float vTiltSide;
layout (location = 10) out float vSunSide;
layout (location = 11) out float vQuadAspect;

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
    vIsWater = 0.0;
    vSeed = 0.0;
    vTiltSide = 0.0;
    vSunSide = 0.0;
    vQuadAspect = 1.0;
}

void main() {
    uint eventIdx = visibleSplashJetIndices[gl_InstanceIndex];
    SplashEvent ev = splashEvents[eventIdx];

    uint surfType = rainUnpackSplashSurfType(ev.paramsAndFlags.w);
    uint faceId = rainUnpackSplashFaceId(ev.paramsAndFlags.w);
    if (faceId != 0u) {
        emitDegenerate();
        return;
    }

    float energyScale = ev.paramsAndFlags.y;
    float jetLife = (surfType == SPLASH_SURF_WATER) ? rainWaterAboveJetLife(energyScale) : ev.paramsAndFlags.x;
    float age = ev.posAndAge.w;
    if (age < 0.0 || age >= jetLife) {
        emitDegenerate();
        return;
    }

    vec2 vInXZ = unpackHalf2x16(ev.velAndLight.x);
    vec2 vInYDiam = unpackHalf2x16(ev.velAndLight.y);
    vec3 vIn = vec3(vInXZ.x, vInYDiam.x, vInXZ.y);
    vec2 ambRG = unpackHalf2x16(ev.velAndLight.z);
    vec2 ambBSun = unpackHalf2x16(ev.velAndLight.w);
    vec3 ambLocal = max(vec3(ambRG, ambBSun.x), vec3(0.0));
    float sunVis = clamp(ambBSun.y, 0.0, 1.0);

    vec3 base = ev.posAndAge.xyz;
    float seed = ev.paramsAndFlags.z;
    bool isWater = (surfType == SPLASH_SURF_WATER);
    float surfScale = isWater ? 1.0 : 0.65;
    float eScale = clamp(energyScale, 0.35, 2.0);
    float eNorm = clamp((energyScale - 0.55) / 1.10, 0.0, 1.0);

    // Oblique Worthington jet tilt & downwind offset.
    float vN = max(-vIn.y, 0.1);
    float vH = length(vIn.xz);
    vec2 dirH = (vH > 1e-3) ? (vIn.xz / vH) : vec2(1.0, 0.0);
    float alpha = atan(vH, vN);
    float slant = smoothstep(0.08, 1.15, vH / max(vN, 0.5));
    float tiltRad = clamp(alpha * (isWater ? 0.48 : 0.36) + (fract(seed * 13.37) - 0.5) * radians(6.0), 0.0, radians(28.0));
    vec3 jetAxis = normalize(vec3(dirH.x * sin(tiltRad), cos(tiltRad), dirH.y * sin(tiltRad)));
    vec3 baseOff = base + vec3(dirH.x, 0.0, dirH.y) * ((0.018 + 0.024 * slant) * clamp(energyScale, 0.6, 1.3));

    vec3 toJet = baseOff - params.eyeCamRelAndFov.xyz;
    float viewDist = max(length(toJet), 0.15);
    vec3 viewDir = toJet / viewDist;
    vec3 rCross = cross(viewDir, jetAxis);
    vec3 rightAxis = (dot(rCross, rCross) > 1e-5) ? normalize(rCross) : normalize(params.camRightAndNear.xyz);

    // Slender photographic stem without artificial 0.45 coverage floor.
    float peakHeight = mix(0.024, 0.054, seed) * eScale * surfScale;
    float slantHeightScale = mix(1.0, 0.72, smoothstep(0.65, 1.0, slant));
    peakHeight *= slantHeightScale;
    float physRadius = mix(0.0014, 0.0028, eNorm) * clamp(energyScale, 0.65, 1.35) * surfScale;

    float tanHalfFovY = max(params.eyeCamRelAndFov.w, 0.1);
    float displayH = max(params.displaySizeAndJitter.y, 1.0);
    float pixelWorldSize = (2.0 * viewDist * tanHalfFovY) / displayH;
    float minHalfWidth = pixelWorldSize * 0.90;
    float halfWidth = max(physRadius, minHalfWidth);
    float rawCov = clamp(physRadius / max(halfWidth, 1e-5), 0.08, 1.0);
    float coverage = mix(rawCov, sqrt(rawCov), 0.35);

    // Extra headroom above peakHeight so the pinched-off rising bead fits inside [0, 1].
    float quadHeight = peakHeight * 1.25;
    float quadHalfW = halfWidth * 1.25;
    vec2 corner = QUAD_CORNERS[gl_VertexIndex];
    vec3 vertPos = baseOff + rightAxis * (corner.x * quadHalfW) + jetAxis * (corner.y * quadHeight);

    gl_Position = params.currUnjitteredVP * vec4(vertPos, 1.0);

    vec3 sunDir = normalize(params.sunDirAndElev.xyz);

    vUv = corner;
    vPosCamRel = vertPos;
    vLifeNorm = clamp(age / max(jetLife, 1e-4), 0.0, 1.0);
    vAmbLocal = ambLocal;
    vSunVis = sunVis;
    vViewDist = viewDist;
    vCoverage = coverage;
    vIsWater = isWater ? 1.0 : 0.0;
    vSeed = seed;
    vTiltSide = dot(rightAxis, vec3(dirH.x, 0.0, dirH.y)) * sin(tiltRad);
    vSunSide = clamp(dot(rightAxis, sunDir), -1.0, 1.0);
    vQuadAspect = quadHalfW / max(quadHeight, 1e-4);
}
