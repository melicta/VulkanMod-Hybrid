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

layout (location = 0) in vec2 vUv;            // x in [-1, 1], y in [0, 1] (0=surface base, 1=crown peak)
layout (location = 1) in vec3 vPosCamRel;
layout (location = 2) in float vLifeNorm;
layout (location = 3) in vec3 vAmbLocal;
layout (location = 4) in float vSunVis;
layout (location = 5) in float vViewDist;
layout (location = 6) in float vCoverage;
layout (location = 7) in float vIsWater;
layout (location = 8) in float vSeed;

layout (location = 0) out vec4 outColor;

void main() {
    // Compute derivatives BEFORE any discard!
    vec2 uvFw = max(fwidth(vUv), vec2(0.001));
    float aaX = max(uvFw.x * 0.9, 0.04);
    float aaY = max(uvFw.y * 0.9, 0.04);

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
    float ux = abs(vUv.x);
    float y = vUv.y;

    // Worthington jet kinematics:
    //   t in [0.00, 0.45]: liquid stem rises from surface to peak with flared base.
    //   t in [0.45, 1.00]: neck pinches off; stem retracts while spherical crown bead rises & fades.
    float riseT = clamp(t / 0.45, 0.0, 1.0);
    float fallT = clamp((t - 0.45) / 0.55, 0.0, 1.0);

    float stemTop = (t < 0.45)
        ? mix(0.08, 0.72, sin(riseT * 1.5707963))
        : mix(0.72, 0.06, fallT * fallT);
    // Flared base, narrow liquid column, and pinched neck near stemTop.
    float baseFlare = 0.28 * exp(-y * 9.0);
    float dyNeck = (y - stemTop) / 0.14;
    float neckPinch = smoothstep(0.42, 0.78, t) * exp(-(dyNeck * dyNeck)) * 0.65;
    float stemHalfW = clamp(0.32 + baseFlare - 0.18 * smoothstep(0.10, max(stemTop, 0.12), y) * (1.0 + neckPinch), 0.10, 0.68);
    float stemInsideY = 1.0 - smoothstep(stemTop - aaY, stemTop + aaY, y);
    float stemMask = (1.0 - smoothstep(stemHalfW - aaX, stemHalfW + aaX, ux)) * stemInsideY;

    // Rising spherical crown bead attached during rise, detaching after t = 0.45.
    float beadY = (t < 0.45)
        ? (stemTop + 0.03)
        : (0.75 + 0.20 * sin(fallT * 1.5707963));
    float beadRadX = mix(0.40, 0.30, fallT * 0.6) * (0.90 + 0.20 * vSeed);
    float beadRadY = beadRadX * 0.34;
    float beadDist = length(vec2(vUv.x / max(beadRadX, 0.08), (y - beadY) / max(beadRadY, 0.06)));
    float beadAa = max(length(vec2(aaX / max(beadRadX, 0.08), aaY / max(beadRadY, 0.06))), 0.10);
    float beadMask = 1.0 - smoothstep(1.0 - beadAa, 1.0 + beadAa * 0.6, beadDist);

    float shape = max(stemMask * mix(0.95, 0.55, fallT), beadMask);
    if (shape <= 0.01) {
        discard;
    }

    // Distance & lifetime fade.
    float distFade = 1.0 - smoothstep(12.0, 24.0, vViewDist);
    float lifeFade = smoothstep(0.0, 0.06, t) * (1.0 - smoothstep(0.68, 1.0, t));
    float alpha = clamp(shape * lifeFade * distFade * depthVis * vCoverage * mix(0.30, 0.38, vIsWater), 0.0, 0.42);
    if (alpha <= 0.002) {
        discard;
    }

    // Fresnel rim across cylindrical stem / spherical bead + directional sun glint (0 RT/CSM/IRC/LightGrid taps).
    float localRad = max(mix(stemHalfW, beadRadX, beadMask), 0.10);
    float nx = clamp(vUv.x / localRad, -1.0, 1.0);
    float nz = sqrt(max(1.0 - nx * nx, 0.0));
    float fresnel = 0.22 + 0.78 * pow(1.0 - nz, 2.2);

    vec3 rayToFrag = vPosCamRel - params.eyeCamRelAndFov.xyz;
    vec3 viewDir = rayToFrag / max(length(rayToFrag), 1e-4);
    vec3 sunDir = normalize(params.sunDirAndElev.xyz);
    vec3 sunCol = params.sunColorAndIntensity.rgb * params.sunColorAndIntensity.w;
    float cosFwd = dot(viewDir, sunDir);
    float backAmt = max(-cosFwd, 0.0);
    float phase = 0.38 + 0.45 * (backAmt * backAmt) + 0.50 * min(12.56637 * phaseHG(cosFwd, 0.55), 3.0);

    vec3 tint = mix(vec3(0.76, 0.87, 0.97), vec3(0.84, 0.93, 1.0), vIsWater * 0.75 + vSeed * 0.25);
    vec3 bodyRad = (vAmbLocal * (0.36 + 0.50 * fresnel) + sunCol * (vSunVis * 0.14 * phase)) * tint;
    vec3 glintRad = (sunCol * (vSunVis * (0.90 * phase + 0.80 * beadMask)) + vAmbLocal * (0.90 * beadMask + 0.75 * fresnel)) * tint;
    // Soft 0.08 HDR knee.
    glintRad = glintRad / (vec3(1.0) + glintRad * 0.08);
    vec3 L_glint = glintRad * (alpha * (0.16 + 0.78 * beadMask + 0.42 * fresnel));

    // Apply volumetric fog (FroxelAccum) transmittance + in-scatter.
    float fogW = clamp(sqrt(clamp((vViewDist - 0.5) / 319.5, 0.0, 1.0)), 0.01, 0.99);
    vec4 froxel = texture(FroxelAccum, vec3(screenUv, fogW));
    float fogTrans = clamp(froxel.a, 0.25, 1.0);
    vec3 fogRgb = sanitizeRgb(froxel.rgb, HDR_CLAMP_MAX);

    vec3 finalRgb = (bodyRad * alpha + L_glint) * fogTrans + fogRgb * alpha;
    outColor = vec4(sanitizeRgb(finalRgb, HDR_CLAMP_MAX), alpha);
}
