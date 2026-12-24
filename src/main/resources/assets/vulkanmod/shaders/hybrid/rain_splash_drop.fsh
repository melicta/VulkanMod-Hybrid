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

layout (location = 0) in vec2 vUv;            // x in [-1, 1], y in [0, 1] (0=tail, 1=head)
layout (location = 1) in vec3 vPosCamRel;
layout (location = 2) in float vLifeNorm;
layout (location = 3) in vec3 vAmbLocal;
layout (location = 4) in float vSunVis;
layout (location = 5) in float vViewDist;
layout (location = 6) in float vCoverage;
layout (location = 7) in float vSurfType;
layout (location = 8) in float vSeed;

layout (location = 0) out vec4 outColor;

void main() {
    // Compute derivatives BEFORE any discard!
    vec2 uvFw = max(fwidth(vUv), vec2(0.001));

    // Jitter-aligned 2x2 depth gather occlusion test against internal gDepth.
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

    // Crisp fwidth()-antialiased glassy teardrop bead (rounded head, thin tapered tail).
    float headY = 0.72;
    float taper = smoothstep(0.0, headY, vUv.y);
    float radX = mix(0.22, 0.80, taper);
    float dyNorm = (vUv.y > headY) ? ((vUv.y - headY) / (1.0 - headY)) : ((vUv.y - headY) / headY);
    float dxNorm = vUv.x / max(radX, 0.05);
    float rNorm = length(vec2(dxNorm, dyNorm));
    float aa = max(length(uvFw) * 0.95, 0.05);
    float dropShape = 1.0 - smoothstep(1.0 - aa, 1.0 + aa * 0.65, rNorm);
    if (dropShape <= 0.01) {
        discard;
    }

    // Distance & lifetime envelope.
    float distFade = 1.0 - smoothstep(14.0, 26.0, vViewDist);
    float lifeFade = smoothstep(0.0, 0.06, vLifeNorm) * (1.0 - smoothstep(0.55, 1.0, vLifeNorm));
    float isWaterOrPuddle = step(1.5, vSurfType) * (1.0 - step(3.5, vSurfType));
    float isDrip = step(3.5, vSurfType);
    float baseAlpha = dropShape * lifeFade * distFade * depthVis * vCoverage
            * mix(0.30, 0.38, isWaterOrPuddle + isDrip * 0.5);
    float alpha = clamp(baseAlpha, 0.0, 0.42);
    if (alpha <= 0.002) {
        discard;
    }

    // Glassy Schlick Fresnel rim + directional sun glint using spawn-cached ambLocal & sunVis (0 RT/CSM/IRC/LightGrid taps).
    float nz = sqrt(max(1.0 - clamp(dxNorm * dxNorm, 0.0, 1.0), 0.0));
    float omNz = max(1.0 - nz, 0.0);
    float omNz2 = omNz * omNz;
    float fresnel = 0.02 + 0.98 * (omNz2 * omNz2);
    float dyHead = (vUv.y - 0.76) / 0.16;
    float headHighlight = exp(-(dyHead * dyHead)) * exp(-vUv.x * vUv.x * 5.5);

    vec3 rayToFrag = vPosCamRel - params.eyeCamRelAndFov.xyz;
    vec3 viewDir = rayToFrag / max(length(rayToFrag), 1e-4);
    vec3 sunDir = normalize(params.sunDirAndElev.xyz);
    vec3 sunCol = params.sunColorAndIntensity.rgb * params.sunColorAndIntensity.w;
    float cosFwd = dot(viewDir, sunDir);
    float backAmt = max(-cosFwd, 0.0);
    float phase = 0.35 + 0.45 * (backAmt * backAmt) + 0.55 * min(12.56637 * phaseHG(cosFwd, 0.55), 3.0);

    vec3 tint = mix(vec3(0.76, 0.86, 0.96), vec3(0.84, 0.92, 1.0), isWaterOrPuddle * 0.7 + vSeed * 0.3);
    vec3 localGlass = vec3(0.95, 0.98, 1.0);
    vec3 bodyRad = vAmbLocal * (0.32 + 0.62 * fresnel) * localGlass + sunCol * (vSunVis * 0.12 * phase) * tint;
    vec3 glintRad = sunCol * (vSunVis * (0.85 * phase + 0.95 * headHighlight)) * tint
            + vAmbLocal * (1.10 * headHighlight + 0.75 * fresnel) * localGlass;
    // Hue-preserving 0.08 HDR knee.
    glintRad = rainSoftKnee(glintRad, 0.08);
    vec3 L_glint = glintRad * (alpha * (0.18 + 0.85 * headHighlight + 0.35 * fresnel));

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
