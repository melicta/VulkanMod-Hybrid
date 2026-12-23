#version 450
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/params.glsl"
#include "hybrid/rain_common.glsl"

layout (binding = 0, std430) readonly buffer RainParamsBuf {
    HYBRID_RAIN_PARAMS_FIELDS
} params;

layout (binding = 1, std430) readonly buffer RainParticlesBuf {
    RainParticle rainParticles[];
};

layout (binding = 2, std430) readonly buffer VisibleRainIndicesBuf {
    uint visibleRainIndices[];
};

layout (location = 0) out vec2 vUv;            // x in [-1, 1], y in [0, 1] (0=tail, 1=head)
layout (location = 1) out vec3 vPosCamRel;
layout (location = 2) out float vViewDist;
layout (location = 3) out float vDiam;
layout (location = 4) out float vOscPhase;
layout (location = 5) out float vCoverage;
layout (location = 6) out float vLod;
layout (location = 7) out float vSpeed;
layout (location = 8) out vec3 vStreakDir;
layout (location = 9) out float vSeed;
layout (location = 10) out float vSunSide;
layout (location = 11) flat out vec2 vPerpScreenUv;

// Two triangles forming a quad (u in [-1,1], v in [0,1]).
const vec2 QUAD_CORNERS[6] = vec2[6](
    vec2(-1.0, 0.0),
    vec2( 1.0, 0.0),
    vec2( 1.0, 1.0),
    vec2(-1.0, 0.0),
    vec2( 1.0, 1.0),
    vec2(-1.0, 1.0)
);

void main() {
    uint particleIdx = visibleRainIndices[gl_InstanceIndex];
    RainParticle p = rainParticles[particleIdx];

    vec3 centerPos = p.posAndDiam.xyz;
    float diamMm = p.posAndDiam.w;
    vec3 velWorld = p.velAndPhase.xyz;
    float oscPhase = p.velAndPhase.w;
    float seedNorm = p.auxAndState.z;
    uint lod = rainDecodeLod(p.auxAndState.w);

    vec3 eyePos = params.eyeCamRelAndFov.xyz;
    vec3 toCam = eyePos - centerPos;
    float viewDist = max(length(toCam), 0.25);
    vec3 viewDir = toCam / viewDist;

    // Camera-motion parallax (0.60 factor keeps wind slant readable while moving).
    vec3 relVel = velWorld - params.camVelAndShutter.xyz * 0.60;
    float speed = length(relVel);
    vec3 streakDir = (speed > 0.05) ? (relVel / speed) : vec3(0.0, -1.0, 0.0);

    // Camera-facing velocity-aligned billboard basis with robust degenerate fallback
    // when looking straight up/down along the streak direction.
    float alignAbs = abs(dot(viewDir, streakDir));
    vec3 side = cross(viewDir, streakDir);
    float sideLen = length(side);
    if (sideLen < 0.05) {
        vec3 fallback = params.camRightAndNear.xyz;
        side = cross(fallback, streakDir);
        sideLen = length(side);
        if (sideLen < 1e-4) {
            side = params.camRightAndNear.xyz;
        } else {
            side /= sideLen;
        }
    } else {
        side /= sideLen;
    }
    float sunSide = clamp(dot(side, normalize(params.sunDirAndElev.xyz)), -1.0, 1.0);

    float storm = params.windBaseAndStorm.w;
    float shutterSec = params.camVelAndShutter.w;

    // Natural motion-blur streak length + slight per-drop variation + LOD scaling.
    float lodLenScale = (lod == 0u) ? 1.05 : ((lod == 1u) ? 1.30 : 1.95);
    float dropVar = mix(0.80, 1.26, seedNorm);
    float rawLen = speed * shutterSec * mix(2.10, 2.80, storm) * lodLenScale * dropVar;
    float minLen = (lod == 2u) ? 0.55 : ((lod == 1u) ? 0.24 : 0.16);
    float maxLen = (lod == 2u) ? 1.55 : ((lod == 1u) ? 0.92 : 0.62);
    // Keep overhead drops readable when looking straight up into the sky.
    float headOnScale = mix(0.45, 1.0, clamp(1.0 - alignAbs * alignAbs, 0.0, 1.0));
    float streakLen = clamp(rawLen, minLen, maxLen) * headOnScale;
    streakLen = max(streakLen, mix(0.10, 0.30, float(lod) * 0.5));

    // Native display-resolution pixel-calibrated droplet width (post-upscale pass).
    float physHalfWidth = (diamMm * 0.00110) * mix(1.0, 1.50, float(lod) * 0.5);
    float tanHalfFovY = max(params.eyeCamRelAndFov.w, 0.1);
    float displayH = max(params.displaySizeAndJitter.y, 1.0);
    float pixelWorldSize = (2.0 * viewDist * tanHalfFovY) / displayH;
    float minHalfWidth = pixelWorldSize * ((lod == 0u) ? 1.05 : ((lod == 1u) ? 0.95 : 1.00));
    float halfWidth = max(physHalfWidth, minHalfWidth);
    float rawCov = clamp(physHalfWidth / halfWidth, 0.48, 1.0);
    float coverage = mix(rawCov, sqrt(rawCov), 0.50);

    // Derive exact perpendicular screen-space UV deflection axis directly from unjittered head/tail UVs
    // (Vulkan inverted-Y viewport: ndc -> uv = (ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)).
    vec4 headClip = params.currUnjitteredVP * vec4(centerPos + streakDir * (0.5 * streakLen), 1.0);
    vec4 tailClip = params.currUnjitteredVP * vec4(centerPos - streakDir * (0.5 * streakLen), 1.0);
    vec2 perpScreenUv = vec2(1.0, 0.0);
    if (headClip.w > 1e-4 && tailClip.w > 1e-4) {
        vec2 headNdc = headClip.xy / headClip.w;
        vec2 tailNdc = tailClip.xy / tailClip.w;
        vec2 headUv = vec2(headNdc.x * 0.5 + 0.5, 0.5 - headNdc.y * 0.5);
        vec2 tailUv = vec2(tailNdc.x * 0.5 + 0.5, 0.5 - tailNdc.y * 0.5);
        vec2 deltaUv = headUv - tailUv;
        float deltaLen = length(deltaUv);
        if (deltaLen > 1e-6) {
            vec2 dirUv = deltaUv / deltaLen;
            perpScreenUv = vec2(-dirUv.y, dirUv.x);
            vec4 ctrClip = params.currUnjitteredVP * vec4(centerPos, 1.0);
            vec4 sideClip = params.currUnjitteredVP * vec4(centerPos + side * halfWidth, 1.0);
            if (ctrClip.w > 1e-4 && sideClip.w > 1e-4) {
                vec2 ctrNdc = ctrClip.xy / ctrClip.w;
                vec2 sideNdc = sideClip.xy / sideClip.w;
                vec2 ctrUv = vec2(ctrNdc.x * 0.5 + 0.5, 0.5 - ctrNdc.y * 0.5);
                vec2 sideUv = vec2(sideNdc.x * 0.5 + 0.5, 0.5 - sideNdc.y * 0.5);
                if (dot(perpScreenUv, sideUv - ctrUv) < 0.0) {
                    perpScreenUv = -perpScreenUv;
                }
            }
        }
    }

    vec2 corner = QUAD_CORNERS[gl_VertexIndex];
    vec3 worldOffset = side * (corner.x * halfWidth) + streakDir * ((corner.y - 0.5) * streakLen);
    vec3 vertCamRel = centerPos + worldOffset;

    gl_Position = params.currUnjitteredVP * vec4(vertCamRel, 1.0);

    vUv = corner;
    vPosCamRel = vertCamRel;
    vViewDist = viewDist;
    vDiam = diamMm;
    vOscPhase = oscPhase;
    vCoverage = coverage;
    vLod = float(lod);
    vSpeed = speed;
    vStreakDir = streakDir;
    vSeed = seedNorm;
    vSunSide = sunSide;
    vPerpScreenUv = perpScreenUv;
}
