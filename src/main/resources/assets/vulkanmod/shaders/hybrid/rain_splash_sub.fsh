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

layout (location = 0) in vec2 vUv;
layout (location = 1) in vec3 vAmbLocal;
layout (location = 2) in float vDepthBelow;
layout (location = 3) in vec3 vViewPos;
layout (location = 4) in float vPhase;
layout (location = 5) in float vCoverage;
layout (location = 6) in float vSunVis;
layout (location = 7) flat in float vIsBubble;

layout (location = 0) out vec4 outColor;

void main() {
    // Compute derivatives BEFORE any discard!
    vec2 uvFw = max(fwidth(vUv), vec2(0.001));

    // Jitter-aligned 2x2 textureGather occlusion against internal opaque gDepth.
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

    bool isUnderwater = rainIsCameraUnderwater(params.flagsAndFrame);
    vec3 toFrag = vViewPos - params.eyeCamRelAndFov.xyz;
    float viewDist = max(length(toFrag), 1e-4);
    vec3 viewDir = toFrag / viewDist;

    float sunLen = length(params.sunDirAndElev.xyz);
    vec3 sunDir = (sunLen > 1e-5) ? (params.sunDirAndElev.xyz / sunLen) : vec3(0.0, 1.0, 0.0);
    vec3 sunCol = params.sunColorAndIntensity.rgb * params.sunColorAndIntensity.w;

    float shape;
    float specHi = 0.0;
    float fadeFactor;

    if (vIsBubble < 0.5) {
        // Tapered liquid entry cavity streak along vUv.y in [0, 1] (0 = top, 1 = tip).
        float ux = abs(vUv.x);
        float y = clamp(vUv.y, 0.0, 1.0);
        float tipT = smoothstep(0.68, 1.0, y);
        float halfProfile = max(mix(0.86, 0.40, y * 0.65) * sqrt(max(1.0 - tipT * tipT, 0.0)), 0.08);
        float aaX = clamp(uvFw.x * 0.85, 0.04, 0.45);
        float aaY = clamp(uvFw.y * 0.85, 0.04, 0.45);
        float sideMask = 1.0 - smoothstep(halfProfile - aaX, halfProfile + aaX, ux);
        float endMask = smoothstep(0.0, 0.06 + aaY, y) * (1.0 - smoothstep(1.0 - aaY, 1.0, y));

        float nx = clamp(ux / halfProfile, 0.0, 1.0);
        float nz = sqrt(max(1.0 - nx * nx, 0.0));
        float omz = 1.0 - nz;
        float rimBoost = 0.25 + 0.75 * (omz * omz);
        shape = sideMask * endMask * rimBoost * mix(0.95, 0.45, y);
        fadeFactor = smoothstep(0.0, 0.06, vPhase) * (1.0 - smoothstep(0.60, 1.0, vPhase));
    } else {
        // Air-in-water spherical micro-bubble with hollow center and crisp TIR rim ring.
        float r = length(vUv);
        float aa = max(length(uvFw) * 0.75, 0.03);
        float disc = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, r);
        float nz = sqrt(max(1.0 - min(r * r, 1.0), 0.0));
        float rim = pow(max(1.0 - nz, 1e-4), 2.4);

        vec2 specBias = vec2(dot(sunDir, params.camRightAndNear.xyz) * 0.35, max(sunDir.y, 0.25));
        float specBiasLen = length(specBias);
        vec2 specCenter = ((specBiasLen > 1e-4) ? (specBias / specBiasLen) : vec2(0.0, 1.0)) * 0.50;
        vec2 ds = vUv - specCenter;
        specHi = exp(-dot(ds, ds) * 14.0) * smoothstep(0.05, 0.45, vUv.y);

        shape = disc * mix(0.24, 1.0, rim);
        fadeFactor = vPhase;
    }

    float alpha;
    vec3 col;
    vec3 localGlass = vec3(0.95, 0.98, 1.0);

    if (!isUnderwater) {
        // Viewed from ABOVE water: Snell transmission + downward/return Beer-Lambert water tint.
        float cosSurf = clamp(-viewDir.y, 0.0, 1.0);
        float omc = 1.0 - cosSurf;
        float omc2 = omc * omc;
        float fresnelSurf = 0.02 + 0.98 * (omc2 * omc2 * omc);
        float surfTrans = (1.0 - fresnelSurf) * smoothstep(0.06, 0.28, cosSurf);
        float optPath = vDepthBelow / max(cosSurf, 0.25) + vDepthBelow;
        vec3 waterTint = pow(vec3(0.24, 0.66, 0.94), vec3(optPath * 1.45));

        alpha = clamp(shape * vCoverage * depthVis * fadeFactor * surfTrans * mix(0.18, 0.26, vIsBubble), 0.0, 0.26);
        col = vAmbLocal * (0.48 + 0.78 * vIsBubble) * mix(localGlass, localGlass * waterTint, 0.35)
            + sunCol * vSunVis * (0.35 + 0.55 * vIsBubble + 0.60 * specHi) * waterTint;
    } else {
        // Viewed from UNDERWATER: backlit silver-cyan TIR sheen toward Snell's window.
        float distFade = 1.0 - smoothstep(9.0, 16.0, viewDist);
        vec3 uwTint = pow(vec3(0.10, 0.56, 0.94), vec3(viewDist * 0.045));
        float snellCos = clamp(dot(viewDir, sunDir), 0.0, 1.0);
        float snell2 = snellCos * snellCos;
        float snell4 = snell2 * snell2;

        alpha = clamp(shape * vCoverage * depthVis * fadeFactor * distFade * mix(0.26, 0.44, vIsBubble), 0.0, 0.44);
        col = vAmbLocal * localGlass * 1.05 * uwTint
            + sunCol * vSunVis * (0.45 + 0.95 * snell4 + 0.55 * specHi) * uwTint;
    }

    if (alpha <= 0.002) {
        discard;
    }

    // Hue-preserving 0.08 HDR knee.
    col = rainSoftKnee(col, 0.08);

    // Apply volumetric fog (FroxelAccum) transmittance + in-scatter + 2-tap front BlockFog haze.
    float fogW = clamp(sqrt(clamp((viewDist - 0.5) / 319.5, 0.0, 1.0)), 0.01, 0.99);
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
                viewDist,
                params.camWorldPosAndTime.y,
                isUnderwater,
                2
            )
            : vec3(0.0);
    col = col * fogTrans + fogRgb + frontBf;

    outColor = vec4(sanitizeRgb(col * alpha, HDR_CLAMP_MAX), alpha);
}
