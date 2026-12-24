#version 460
#extension GL_GOOGLE_include_directive : enable
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
#extension GL_EXT_ray_query : require
layout (binding = 11) uniform accelerationStructureEXT tlas;
#endif

#include "hybrid/rt_common.glsl"
#include "hybrid/params.glsl"
#include "hybrid/common.glsl"
#include "hybrid/atmosphere.glsl"
#include "hybrid/atmosphere_physical.glsl"
#include "hybrid/rain_common.glsl"

const float HDR_CLAMP_MAX = 24.0;

struct EmissiveLight {
    vec4 posAndRadius;
    vec4 colorAndPower;
};

layout (binding = 0, std430) readonly buffer RainParamsBuf {
    HYBRID_RAIN_PARAMS_FIELDS
} params;

layout (binding = 3) uniform sampler2D GDepth;
layout (binding = 4) uniform sampler2D ShadowMap;
layout (binding = 5) uniform sampler3D InIrc;
layout (binding = 6) uniform sampler3D FroxelAccum;
layout (binding = 9) uniform sampler2D ShadowMapFar;
layout (binding = 10) uniform usampler3D VoxelOccupancy;
layout (binding = 12) uniform sampler2D HdrSceneBg;
layout (binding = 13) uniform sampler3D BlockFogVolume;
layout (binding = 14) uniform sampler2D skyCloudEnvLUT;

layout (binding = 7, std430) readonly buffer EmissiveLightsBuf {
    EmissiveLight lights[];
};

layout (binding = 8, std430) readonly buffer LightGridBuf {
    uint cells[];
};

layout (location = 0) in vec2 vUv;            // x in [-1, 1], y in [0, 1]
layout (location = 1) in vec3 vPosCamRel;
layout (location = 2) in float vViewDist;
layout (location = 3) in float vDiam;
layout (location = 4) in float vOscPhase;
layout (location = 5) in float vCoverage;
layout (location = 6) in float vLod;
layout (location = 7) in float vSpeed;
layout (location = 8) in vec3 vStreakDir;
layout (location = 9) in float vSeed;
layout (location = 10) in float vSunSide;
layout (location = 11) flat in vec2 vPerpScreenUv;

layout (location = 0) out vec4 outColor;

vec3 sampleIrcAir(vec3 posCamRel) {
    vec3 winPos = posCamRel + params.voxelCamOffset.xyz;
    if (any(lessThan(winPos, vec3(0.0))) || any(greaterThanEqual(winPos, vec3(128.0)))) {
        return vec3(0.0);
    }
    vec4 val = texture(InIrc, (winPos + vec3(params.voxelOriginMod.xyz)) / 128.0);
    return (val.a > 0.02) ? (val.rgb / val.a) : vec3(0.0);
}

// Fast voxel visibility check preventing indoor torches/lanterns from lighting outdoor rain through walls.
// Uses lifted emitter target and exact sub-AABB / octant checks to prevent pit-lip & partial-block self-occlusion.
float evalVoxelLightVis(vec3 startCamRel, vec3 endCamRel, bool fastOneTap) {
    vec3 visEnd = endCamRel;
    if (startCamRel.y > endCamRel.y + 0.15) {
        visEnd.y += min(0.46, (startCamRel.y - endCamRel.y) * 0.40);
    }
    ivec3 startVoxel = ivec3(floor(startCamRel + params.voxelCamOffset.xyz));
    ivec3 targetVoxel = ivec3(floor(endCamRel + params.voxelCamOffset.xyz));
    float vis = 1.0;
    int tapCount = fastOneTap ? 1 : 3;
    for (int i = 0; i < tapCount; ++i) {
        float t = fastOneTap ? 0.50 : ((i == 0) ? 0.22 : ((i == 1) ? 0.48 : 0.72));
        vec3 sampleWinPos = mix(startCamRel, visEnd, t) + params.voxelCamOffset.xyz;
        if (any(lessThan(sampleWinPos, vec3(0.0))) || any(greaterThanEqual(sampleWinPos, vec3(128.0)))) {
            continue;
        }
        ivec3 sv = ivec3(floor(sampleWinPos));
        if (all(equal(sv, startVoxel)) || all(equal(sv, targetVoxel))) {
            continue;
        }
        ivec3 tc = (sv + params.voxelOriginMod.xyz) & 127;
        uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
        if (occ == 0u) {
            continue;
        }
        uint vtype = occ >> 28u;
        if (vtype == 2u) {
            vis *= 0.50;
            if (vis < 0.08) return 0.0;
        } else if (vtype == 1u) {
            return 0.0;
        } else if (vtype == 5u) {
            vec3 aabbMin = vec3(
                float(occ & 0xFu),
                float((occ >> 4u) & 0xFu),
                float((occ >> 8u) & 0xFu)
            ) * (1.0 / 16.0);
            vec3 aabbMax = vec3(
                float(((occ >> 12u) & 0xFu) + 1u),
                float(((occ >> 16u) & 0xFu) + 1u),
                float(((occ >> 20u) & 0xFu) + 1u)
            ) * (1.0 / 16.0);
            vec3 localP = fract(sampleWinPos);
            if (all(greaterThanEqual(localP, aabbMin)) && all(lessThanEqual(localP, aabbMax))) {
                return 0.0;
            }
        } else if (vtype == 8u) {
            vec3 localP = fract(sampleWinPos);
            ivec3 oct = ivec3(greaterThanEqual(localP, vec3(0.5)));
            if (((occ >> uint(oct.x | (oct.y << 1) | (oct.z << 2))) & 1u) != 0u) {
                return 0.0;
            }
        }
    }
    return vis;
}

float evalRainFarShadow(vec3 posCamRel, vec3 sunDir) {
    if (params.farShadowCamOffset.w > 0.5) {
        vec4 sc = params.shadowVP_far * vec4(posCamRel + params.farShadowCamOffset.xyz, 1.0);
        if (sc.w > 1e-4) {
            vec3 ndc = sc.xyz / sc.w;
            if (max(abs(ndc.x), abs(ndc.y)) < 0.99 && ndc.z > 0.0 && ndc.z < 1.0) {
                vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                float mapZ = texture(ShadowMapFar, suv).r;
                if (mapZ < 0.99999) {
                    return (ndc.z - 0.00065 <= mapZ) ? 1.0 : 0.0;
                }
            }
        }
    }
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    if ((uint(params.tlasCamOffset.w + 0.5) & RT_FLAG_ACTIVE) != 0u) {
        return rtIsOccludedOpaque(
            posCamRel + params.tlasCamOffset.xyz, sunDir, 0.05, 192.0,
            RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY) ? 0.0 : 1.0;
    }
#endif
    return 0.50;
}

// Accurate sun/moon shadow visibility across all LODs and RT modes (RT FULL, RT HYBRID, CSM-only).
float evalRainSunVis(vec3 posCamRel, vec3 sunDir) {
    if (params.sunColorAndIntensity.w <= 0.001) {
        return 0.0;
    }
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    if ((uint(params.tlasCamOffset.w + 0.5) & RT_FLAG_FULL_SUN) != 0u) {
        return rtIsOccludedOpaque(
            posCamRel + params.tlasCamOffset.xyz, sunDir, 0.05, 192.0,
            RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY) ? 0.0 : 1.0;
    }
#endif
    if (params.flagsAndFrame.y != 0) {
        vec4 sc = params.shadowVP * vec4(posCamRel, 1.0);
        if (sc.w > 1e-4) {
            vec3 ndc = sc.xyz / sc.w;
            if (max(abs(ndc.x), abs(ndc.y)) < 0.99 && ndc.z > 0.0 && ndc.z < 1.0) {
                vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                float mapZ = texture(ShadowMap, suv).r;
                if (mapZ < 0.99999) {
                    return (ndc.z - 0.00085 <= mapZ) ? 1.0 : 0.0;
                }
            }
        }
    }
    return evalRainFarShadow(posCamRel, sunDir);
}

// 3-lobe LightGrid illumination with body/glint split, dominant light direction, and hue-preserving knee.
void evalRainLightGrid(
    vec3 posCamRel,
    vec3 viewDir,
    int maxChecks,
    bool isFar,
    out vec3 outLocalBody,
    out vec3 outLocalGlint,
    out vec3 outDomLightDir
) {
    outLocalBody = vec3(0.0);
    outLocalGlint = vec3(0.0);
    outDomLightDir = vec3(0.0);
    int totalLights = params.lightGridOriginCell.w;
    if (totalLights <= 0 || maxChecks <= 0) {
        return;
    }
    ivec3 relCell = ivec3(floor((posCamRel + params.lightGridCamOffset.xyz) * 0.5));
    if (any(lessThan(relCell, ivec3(0))) || any(greaterThanEqual(relCell, ivec3(64, 32, 64)))) {
        return;
    }
    ivec3 originCell = params.lightGridOriginCell.xyz;
    uint cellFlat = (uint((originCell.y + relCell.y) & 31) * 64u + uint((originCell.z + relCell.z) & 63)) * 64u
            + uint((originCell.x + relCell.x) & 63);
    uint cellBase = cellFlat * 16u;
    uint count = min(cells[cellBase], 15u);
    if (count == 0u) {
        return;
    }
    uint checks = min(count, uint(maxChecks));
    vec3 bodyRaw = vec3(0.0);
    vec3 glintRaw = vec3(0.0);
    vec3 domLightDir = vec3(0.0);
    for (uint i = 0u; i < checks; ++i) {
        uint lightIdx = cells[cellBase + 1u + ((count <= checks) ? i : ((i * 3u) % count))];
        if (int(lightIdx) >= totalLights) continue;
        EmissiveLight l = lights[lightIdx];
        vec3 lPosCamRel = l.posAndRadius.xyz - params.lightGridCamOffset.xyz;
        vec3 toL = lPosCamRel - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) continue;
        float dist = sqrt(max(dist2, 0.04));
        vec3 L = toL / dist;
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float win = clamp(1.0 - r4, 0.0, 1.0);
        float vis = (dist > 1.25) ? evalVoxelLightVis(posCamRel, lPosCamRel, isFar) : 1.0;
        if (vis <= 0.02) continue;

        // Full 3-lobe spherical water-drop phase per light (viewDir = camera -> drop, L = drop -> light).
        float cosVL = dot(viewDir, L);
        float p1Fwd = min(12.56637 * phaseHG(cosVL, 0.58), 4.0);
        float dxD = (cosVL + 0.743) / 0.40;
        float p2Descartes = exp(-(dxD * dxD)) * 1.25;
        float negCos = max(-cosVL, 0.0);
        float p0Fresnel = 0.35 + 0.40 * (negCos * negCos);

        float dirW = rainEvalDirEmitterWeight(l.posAndRadius.xyz, -L);
        float atten = l.colorAndPower.w * vis * win * win * dirW / (dist2 + 0.85);
        vec3 col = l.colorAndPower.rgb;
        bodyRaw += col * (atten * (0.55 + 0.30 * p1Fwd + 0.25 * p2Descartes));
        glintRaw += col * (atten * (0.45 + 0.65 * p1Fwd + 0.90 * p2Descartes + 0.65 * p0Fresnel));
        float lw = atten * dot(col, vec3(0.2126, 0.7152, 0.0722));
        domLightDir += L * lw;
    }
    float normCount = (count > checks) ? (float(count) / float(checks)) : 1.0;
    bodyRaw *= normCount;
    glintRaw *= normCount;
    outLocalBody = rainSoftKnee(bodyRaw * 0.22, 0.28);
    outLocalGlint = rainSoftKnee(glintRaw * 0.28, 0.16);
    outDomLightDir = domLightDir;
}

void main() {
    // 1. Jitter-aligned 2x2 depth gather occlusion BEFORE lighting (native display resolution vs internal gDepth).
    vec2 screenUv = gl_FragCoord.xy / max(params.displaySizeAndJitter.xy, vec2(1.0));
    float nearP = max(params.camRightAndNear.w, 0.02);
    float fragViewZ = rainLinearViewZ(gl_FragCoord.z, nearP);
    float sceneZ = 1e6;
    float depthVis = rainSampleDepthGatherVisibility(
        GDepth, screenUv, vec2(params.renderAndPoolSize.xy), params.displaySizeAndJitter.zw,
        fragViewZ, nearP, 0.25, sceneZ
    );
    if (depthVis <= 0.005) {
        discard;
    }
    bool isSkyBg = (sceneZ >= 1e5);

    float rainStrength = params.camForwardAndRain.w;
    float storm = params.windBaseAndStorm.w;
    bool isFar = (vLod > 1.5);
    bool isMid = (vLod > 0.5 && vLod <= 1.5);
    float diamNorm = clamp((vDiam - 0.45) / 3.8, 0.0, 1.0);

    // 2. Cylindrical glass water cross-section & Garg & Nayar (2006) oscillatory streak profile.
    float ux = abs(vUv.x);
    float vy = vUv.y;

    float bodyCore = exp(-3.2 * ux * ux);

    float tailFade = smoothstep(0.0, isFar ? 0.24 : 0.18, vy);
    float headFade = 1.0 - smoothstep(isFar ? 0.74 : 0.89, 1.0, vy);
    float longEnv = tailFade * headFade;
    float dyLead = (vy - 0.84) / 0.11;
    float leadBead = exp(-(dyLead * dyLead)) * 0.85;

    float oscFreq = mix(8.5, 21.0, vSeed);
    float oscWave = sin(vy * oscFreq + vOscPhase) * 0.65
            + cos(vy * (oscFreq * 1.93) - vOscPhase * 0.8) * 0.35;
    float bodyShimmer = clamp(0.76 + 0.24 * mix(0.35, 1.0, diamNorm) * oscWave, 0.42, 1.20);
    // Crisp oscillatory caustic nodes alternating with dark refractive glass troughs.
    float ow = max(oscWave, 0.0);
    float glintNode = (ow * ow * ow) * mix(0.45, 1.25, diamNorm);

    float crossProfile = bodyCore;
    if (isFar) {
        float strand = 0.68 + 0.32 * sin(vUv.x * 7.5 + vSeed * 19.0 + vy * 2.0);
        crossProfile *= strand;
    }

    float shapeCore = crossProfile * longEnv * (0.78 + leadBead * 0.36) * bodyShimmer;
    if (shapeCore <= 0.012) {
        discard;
    }

    // 3. Distance shell fade (eliminates popping at shell boundaries).
    float nearFade = smoothstep(0.60, 1.65, vViewDist);
    float farFade = isFar
        ? (1.0 - smoothstep(32.0, 54.0, vViewDist))
        : (isMid ? (1.0 - smoothstep(19.5, 28.5, vViewDist)) : (1.0 - smoothstep(9.2, 13.0, vViewDist)));
    float innerShellFade = isFar ? smoothstep(13.0, 18.0, vViewDist) : (isMid ? smoothstep(5.0, 8.2, vViewDist) : 1.0);
    float distFade = nearFade * farFade * innerShellFade;

    // 4. 3-lobe Garg & Nayar spherical water-drop phase function + bipolar glass contrast.
    vec3 rayToFrag = vPosCamRel - params.eyeCamRelAndFov.xyz;
    float rayLen = max(length(rayToFrag), 1e-4);
    vec3 viewDir = rayToFrag / rayLen; // camera -> droplet

    // When underwater, airborne rain is only visible inside Snell's window looking up toward sky.
    bool camUnderwater = rainIsCameraUnderwater(params.flagsAndFrame);
    float snellVis = 1.0;
    if (camUnderwater) {
        snellVis = smoothstep(0.60, 0.78, viewDir.y);
        if (snellVis <= 0.005) {
            discard;
        }
    }

    vec3 sunDir = normalize(params.sunDirAndElev.xyz);
    vec3 sunCol = params.sunColorAndIntensity.rgb * params.sunColorAndIntensity.w;
    float rawElev = params.sunDirAndElev.w;
    float dayFactor = clamp((rawElev + 0.08) * 3.0, 0.0, 1.0);

    vec3 skyDayAmb = textureLod(skyCloudEnvLUT, atmoOctEncodeHemi(vec3(0.0, 0.55, 0.0)), 0.0).rgb;
    float skyDayLum = dot(skyDayAmb, vec3(0.2126, 0.7152, 0.0722));
    skyDayAmb = mix(skyDayAmb, vec3(skyDayLum * 0.80, skyDayLum * 0.86, skyDayLum * 0.96), mix(0.35, 0.70, storm));
    skyDayAmb *= mix(0.82, 0.55, storm);

    float eyeSky = float(params.flagsAndFrame.w & 0xFF) / 255.0;
    vec3 nightSkyAmb = vec3(0.068, 0.095, 0.160) * (0.40 + 0.60 * eyeSky);
    vec3 skyAmb = mix(nightSkyAmb, skyDayAmb, dayFactor);

    float sunVis = evalRainSunVis(vPosCamRel, sunDir);
    float cosFwd = dot(viewDir, sunDir);

    // p=1 forward Mie transmission lobe
    float p1Fwd = min(12.56637 * phaseHG(cosFwd, 0.60), 4.2);
    // p=2 138° primary rainbow / Descartes caustic with subtle RGB chromatic dispersion
    vec3 dRain = (vec3(cosFwd) + vec3(0.736, 0.743, 0.750)) / 0.36;
    vec3 p2Descartes = exp(-(dRain * dRain)) * 1.35;
    // p=0 all-angle spherical Fresnel external reflection
    float backAmt = max(-cosFwd, 0.0);
    float p0Fresnel = 0.30 + 0.45 * (backAmt * backAmt);

    float alignProj = dot(viewDir, vStreakDir);
    float perpSpec = sqrt(max(1.0 - alignProj * alignProj, 0.10));
    float motionGlint = mix(0.92, 1.22, clamp(vSpeed / 12.0, 0.0, 1.0));

    vec3 ircCol = sampleIrcAir(vPosCamRel);
    int lightChecks = isFar ? 2 : (isMid ? 4 : 6);
    vec3 localBody;
    vec3 localGlint;
    vec3 domLightDir;
    evalRainLightGrid(vPosCamRel, viewDir, lightChecks, isFar, localBody, localGlint, domLightDir);
    if (params.blockFogAnchorAndCalib.w > 0.0) {
        vec3 bfRaw = rainSampleBlockFogField(BlockFogVolume, params.blockFogAnchorAndCalib.xyz, vPosCamRel);
        vec3 bfAtDrop = rainSoftKnee(bfRaw, 0.35);
        localBody = max(localBody, bfAtDrop * 0.46);
        localGlint = max(localGlint, bfAtDrop * 0.42);
    }

    // Orient specular filament and refractive shadow toward dominant local light when it outweighs sun/moon.
    float localLum = dot(localGlint + localBody, vec3(0.2126, 0.7152, 0.0722));
    float sunLum = dot(sunCol, vec3(0.2126, 0.7152, 0.0722)) * sunVis;
    float effectiveSide = vSunSide;
    if (dot(domLightDir, domLightDir) > 1e-6 && localLum > sunLum * 0.35) {
        float localSide = clamp(dot(normalize(domLightDir), normalize(params.camRightAndNear.xyz)), -1.0, 1.0);
        effectiveSide = mix(vSunSide, localSide, clamp(localLum / (localLum + sunLum * 0.6 + 0.15), 0.0, 0.85));
    }
    float specOffset = vUv.x - effectiveSide * 0.28;
    float specFilament = exp(-specOffset * specOffset * (isFar ? 7.5 : 16.0));
    float refractOffset = vUv.x + effectiveSide * 0.30;
    float refractShadow = exp(-refractOffset * refractOffset * 9.0) * 0.42;

    vec3 waterTint = mix(vec3(0.76, 0.86, 0.98), vec3(0.90, 0.95, 1.0), vSeed);

    // Real background lens refraction from pre-upscale HdrSceneBg for close LOD0 drops.
    float refrW = (1.0 - smoothstep(6.5, 11.0, vViewDist)) * step(vLod, 0.5);
    vec3 refrBg = vec3(0.0);
    if (refrW > 0.01) {
        float refrShift = 0.0085 * refrW * (0.65 + 0.35 * clamp(vDiam, 0.45, 3.0) * 0.33);
        vec2 refrUv = clamp(screenUv + vPerpScreenUv * (vUv.x * refrShift) + vec2(0.0, -refrShift * 0.45), vec2(0.002), vec2(0.998));
        refrBg = min(sanitizeRgb(texture(HdrSceneBg, refrUv).rgb, 8.0), vec3(4.5));
    }

    float overcastDirect = 1.0 - rainStrength * mix(0.28, 0.62, storm) * mix(1.0, 0.40, dayFactor);
    float skyGlintSuppress = 1.0 / (1.0 + localLum * 2.5);

    // Restrained dark-glass refractive body (cool-tinted sky/sun; untinted localBody added after refraction mix).
    float skyAmbWeight = mix(0.34, 0.24, dayFactor);
    vec3 mildBodySun = sunCol * (sunVis * overcastDirect * (0.06 + 0.07 * p1Fwd) * perpSpec);
    vec3 baseSkyBody = (skyAmb * (skyAmbWeight * mix(0.42, 1.0, skyGlintSuppress)) + ircCol * 0.38 + mildBodySun) * waterTint;
    baseSkyBody *= (1.0 - refractShadow * mix(0.42, 0.25, sunVis));
    vec3 L_body = mix(baseSkyBody, refrBg * 0.72, refrW * 0.55) + localBody * 0.88;

    // Bright caustic glint layer: cool-tinted sun/moon 3-lobe caustic + sky Fresnel caustic + untinted local emissive lights.
    vec3 causticSun = sunCol * (sunVis * overcastDirect * (p0Fresnel * 1.15 + p2Descartes * 1.55 + vec3(p1Fwd * 0.62)) * perpSpec * motionGlint);
    vec3 causticSky = skyAmb * ((0.90 + 1.35 * glintNode) * skyGlintSuppress);
    vec3 localLightGlint = localGlint * (1.25 + 1.10 * glintNode);
    vec3 glintRad = (causticSun + causticSky) * waterTint + localLightGlint;
    // Hue-preserving 0.08 HDR knee (matching AgX shoulder).
    glintRad = rainSoftKnee(glintRad, 0.08);

    // 5. Recalibrated opacity: median D=0.80mm hits LOD0 0.15-0.24, LOD1 0.10-0.16, LOD2 0.06-0.11.
    float diamOpacity = mix(0.58, 0.96, diamNorm);
    float lodOpacity = isFar ? 0.36 : (isMid ? 0.54 : 0.78);
    float weatherOpacity = mix(0.75, 1.05, rainStrength) * mix(0.95, 1.18, storm);
    float skyBoost = isSkyBg ? 1.15 : 1.0;
    float litLift = localLum / (localLum + 0.45);
    float dayAlphaScale = mix(mix(0.65, 1.0, litLift), 1.0, dayFactor);
    float alphaBody = shapeCore * vCoverage * distFade * depthVis
            * diamOpacity * lodOpacity * weatherOpacity * skyBoost * dayAlphaScale * 0.92;
    if (camUnderwater) {
        alphaBody *= snellVis * 0.75;
    }
    alphaBody = clamp(alphaBody, 0.0, isFar ? 0.22 : (isMid ? 0.32 : 0.44));
    if (alphaBody <= 0.001) {
        discard;
    }

    // Specular filament concentrates glint asymmetrically on the sun-facing edge.
    float specMask = clamp(0.32 + 0.95 * specFilament, 0.0, 1.25);
    vec3 L_glint = glintRad * (alphaBody * (0.14 + 0.72 * glintNode + 0.45 * leadBead) * specMask);
    if (camUnderwater) {
        vec3 uwTint = vec3(0.45, 0.78, 0.95) * (0.55 * snellVis);
        L_body *= uwTint;
        L_glint *= uwTint;
    }

    // 6. Volumetric fog attenuation (FroxelAccum) + front BlockFog haze.
    float fogW = clamp(sqrt(clamp((vViewDist - 0.5) / 319.5, 0.0, 1.0)), 0.01, 0.99);
    vec4 froxel = texture(FroxelAccum, vec3(screenUv, fogW));
    float fogTrans = clamp(froxel.a, 0.20, 1.0);
    vec3 fogRgb = sanitizeRgb(froxel.rgb, HDR_CLAMP_MAX);
    vec3 frontBf = vec3(0.0);
    if (params.blockFogAnchorAndCalib.w > 0.0 && !camUnderwater) {
        int bfTaps = (vViewDist > 12.0) ? 3 : 2;
        frontBf = rainMarchFrontBlockFog(
            BlockFogVolume,
            params.blockFogAnchorAndCalib.xyz,
            params.blockFogAnchorAndCalib.w,
            params.eyeCamRelAndFov.xyz,
            viewDir,
            vViewDist,
            params.camWorldPosAndTime.y,
            false,
            bfTaps
        );
    }
    L_body = L_body * fogTrans + fogRgb + frontBf;
    L_glint = L_glint * fogTrans;

    outColor = vec4(sanitizeRgb(L_body * alphaBody + L_glint, HDR_CLAMP_MAX), clamp(alphaBody, 0.0, 0.55));
}
