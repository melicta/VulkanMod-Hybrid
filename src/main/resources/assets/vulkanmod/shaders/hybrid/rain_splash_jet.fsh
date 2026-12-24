#version 460
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/params.glsl"
#include "hybrid/common.glsl"
#include "hybrid/rain_common.glsl"

const float HDR_CLAMP_MAX = 24.0;

layout (binding = 0, std430) readonly buffer RainParamsBuf {
    HYBRID_RAIN_PARAMS_FIELDS
} params;

layout (binding = 3) uniform sampler2D GDepth;
layout (binding = 4) uniform sampler3D FroxelAccum;
layout (binding = 5) uniform sampler3D BlockFogVolume;

layout (location = 0) in vec2 vUv;            // x in [-1, 1], y in [0, 1] (0=surface base, 1=crown peak)
layout (location = 1) in vec3 vPosCamRel;
layout (location = 2) in float vLifeNorm;
layout (location = 3) in vec3 vAmbLocal;
layout (location = 4) in float vSunVis;
layout (location = 5) in float vViewDist;
layout (location = 6) in float vCoverage;
layout (location = 7) in float vIsWater;
layout (location = 8) in float vSeed;
layout (location = 9) in float vTiltSide;
layout (location = 10) in float vSunSide;
layout (location = 11) in float vQuadAspect;

layout (location = 0) out vec4 outColor;

void main() {
    // Compute derivatives BEFORE any discard!
    vec2 uvFw = max(fwidth(vUv), vec2(0.001));
    float aaX = max(uvFw.x * 0.9, 0.035);
    float aaY = max(uvFw.y * 0.9, 0.035);

    // ALWAYS run jitter-aligned 2x2 depth gather occlusion so foreground bridges/walls occlude water jets.
    vec2 screenUv = gl_FragCoord.xy / max(params.displaySizeAndJitter.xy, vec2(1.0));
    float nearP = max(params.camRightAndNear.w, 0.02);
    float fragViewZ = rainLinearViewZ(gl_FragCoord.z, nearP);
    float minSceneZ = 1e6;
    float depthVis = rainSampleDepthGatherVisibility(
        GDepth, screenUv, vec2(params.renderAndPoolSize.xy), params.displaySizeAndJitter.zw,
        fragViewZ, nearP, 0.04, minSceneZ
    );
    if (depthVis <= 0.01) {
        discard;
    }

    float t = vLifeNorm;
    float y = vUv.y;
    // Gentle parabolic arch centerline for oblique Worthington jets.
    float centerX = vTiltSide * 0.26 * y * y;
    float dx = vUv.x - centerX;
    float ux = abs(dx);

    // Delayed emergence after cratering.
    float tJet = clamp((t - 0.04) / 0.96, 0.0, 1.0);
    if (tJet <= 0.001) {
        discard;
    }

    // Oblique photographic Worthington jet kinematics:
    //   tJet in [0.00, 0.42]: slender meniscus stem rises to peak.
    //   tJet in [0.38, 0.62]: Plateau-Rayleigh pinch-off collapses stem all the way to 0.0.
    //   tJet in [0.42, 1.00]: detached spherical crown bead continues rising & fades.
    float riseT = clamp(tJet / 0.42, 0.0, 1.0);
    float fallT = clamp((tJet - 0.42) / 0.58, 0.0, 1.0);

    float stemTop = (tJet < 0.42)
        ? mix(0.05, 0.72, sin(riseT * 1.5707963))
        : mix(0.72, 0.04, fallT * fallT);
    float stemInsideY = 1.0 - smoothstep(stemTop - aaY, stemTop + aaY, y);

    float pinch = 1.0 - smoothstep(0.38, 0.62, tJet);
    float baseFlare = 0.32 * exp(-y * 12.0) * pinch;
    float stemHalfW = (0.16 * pinch + baseFlare) * stemInsideY;
    float stemVis = (pinch > 0.001) ? smoothstep(0.0, 0.12, pinch) : 0.0;
    float stemMask = (1.0 - smoothstep(stemHalfW - aaX, stemHalfW + aaX, ux)) * stemInsideY * stemVis;

    // World-space spherical crown droplet attached during rise, detaching after tJet = 0.42.
    float beadY = (tJet < 0.42)
        ? (stemTop + 0.025)
        : (0.74 + 0.21 * sin(fallT * 1.5707963));
    float beadRadX = mix(0.24, 0.17, fallT) * (0.90 + 0.20 * vSeed);
    float beadRadY = max(beadRadX * vQuadAspect, 0.04);
    float bdx = dx / max(beadRadX, 0.05);
    float bdy = (y - beadY) / beadRadY;
    float beadDist = length(vec2(bdx, bdy));
    float beadAa = max(length(vec2(aaX / max(beadRadX, 0.05), aaY / beadRadY)), 0.08);
    float beadMask = 1.0 - smoothstep(1.0 - beadAa, 1.0 + beadAa * 0.6, beadDist);
    float beadTopRim = beadMask * smoothstep(0.15, 0.85, bdy);

    float shape = max(stemMask * mix(0.95, 0.60, fallT), beadMask);
    if (shape <= 0.01) {
        discard;
    }

    // Physical Schlick Fresnel (F0 = 0.02) + clear dark core (prevents flat white matchsticks on dark water).
    float localRad = max(mix(max(stemHalfW, 0.04), beadRadX, beadMask), 0.04);
    float nx = clamp(dx / localRad, -1.0, 1.0);
    float nz = sqrt(max(1.0 - nx * nx, 0.0));
    float omNz = max(1.0 - nz, 0.0);
    float omNz2 = omNz * omNz;
    float schlick = 0.02 + 0.98 * (omNz2 * omNz2);
    float opticalWeight = mix(0.25, 1.0, clamp(schlick * 1.45 + beadMask * 0.22, 0.0, 1.0));

    // Distance & lifetime fade.
    float distFade = 1.0 - smoothstep(12.0, 24.0, vViewDist);
    float lifeFade = smoothstep(0.0, 0.06, tJet) * (1.0 - smoothstep(0.72, 1.0, tJet));
    float alpha = clamp(shape * opticalWeight * lifeFade * distFade * depthVis * vCoverage * mix(0.26, 0.34, vIsWater), 0.0, 0.36);
    if (alpha <= 0.002) {
        discard;
    }

    vec3 rayToFrag = vPosCamRel - params.eyeCamRelAndFov.xyz;
    vec3 viewDir = rayToFrag / max(length(rayToFrag), 1e-4);
    vec3 sunDir = normalize(params.sunDirAndElev.xyz);
    vec3 sunCol = params.sunColorAndIntensity.rgb * params.sunColorAndIntensity.w;
    float cosFwd = dot(viewDir, sunDir);
    float backAmt = max(-cosFwd, 0.0);
    float phase = 0.55 + 0.35 * (backAmt * backAmt) + 0.35 * min(12.56637 * phaseHG(cosFwd, 0.55), 2.5);

    vec3 tint = mix(vec3(0.76, 0.87, 0.97), vec3(0.84, 0.93, 1.0), vIsWater * 0.75 + vSeed * 0.25);
    vec3 localGlass = vec3(0.95, 0.98, 1.0);
    vec3 bodyRad = vAmbLocal * (0.22 + 0.50 * schlick) * localGlass;
    float specDx = (nx - vSunSide * 0.55) / 0.32;
    float specEdge = exp(-(specDx * specDx));
    vec3 glintRad = sunCol * (vSunVis * phase * (specEdge * (0.55 + 0.85 * beadMask) + 0.25 * schlick)) * tint
            + vAmbLocal * (schlick * 0.62 + beadTopRim * 0.38) * localGlass;
    // Hue-preserving 0.08 HDR knee.
    glintRad = rainSoftKnee(glintRad, 0.08);
    vec3 L_glint = glintRad * (alpha * (0.18 + 0.75 * beadMask + 0.45 * schlick));

    // Apply volumetric fog (FroxelAccum) transmittance + in-scatter + 2-tap front BlockFog haze.
    float fogW = clamp(sqrt(clamp((vViewDist - 0.5) / 319.5, 0.0, 1.0)), 0.01, 0.99);
    vec4 froxel = texture(FroxelAccum, vec3(screenUv, fogW));
    float fogTrans = clamp(froxel.a, 0.25, 1.0);
    vec3 fogRgb = sanitizeRgb(froxel.rgb, HDR_CLAMP_MAX);
    vec3 frontBf = (params.blockFogAnchorAndCalib.w > 0.0)
            ? rainMarchFrontBlockFog(
                BlockFogVolume,
                params.blockFogAnchorAndCalib.xyz,
                params.blockFogAnchorAndCalib.w,
                params.eyeCamRelAndFov.xyz,
                viewDir,
                vViewDist,
                params.camWorldPosAndTime.y,
                false,
                2
            )
            : vec3(0.0);

    vec3 finalRgb = (bodyRad * alpha + L_glint) * fogTrans + (fogRgb + frontBf) * alpha;
    outColor = vec4(sanitizeRgb(finalRgb, HDR_CLAMP_MAX), alpha);
}
