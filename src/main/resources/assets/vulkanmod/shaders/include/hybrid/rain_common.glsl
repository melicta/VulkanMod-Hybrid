#ifndef HYBRID_RAIN_COMMON_GLSL
#define HYBRID_RAIN_COMMON_GLSL

// Shared GPU-driven rain simulation & rendering structs, constants, and physical models.
// Keep physical constants in lockstep with RainPhysicsModel.java.

const uint RAIN_MAX_PARTICLES = 32768u;
const uint RAIN_MAX_SPLASHES = 4096u;
const uint RAIN_TOTAL_SIM_THREADS = RAIN_MAX_PARTICLES + RAIN_MAX_SPLASHES;

// 3 observer-centric LOD shells (contiguous index ranges for branchless dispatch).
const uint RAIN_LOD0_BEGIN = 0u;
const uint RAIN_LOD0_COUNT = 11264u;   // Near: 0.7..12.5m (crisp streaks, full lighting, splashes)
const uint RAIN_LOD1_BEGIN = 11264u;
const uint RAIN_LOD1_COUNT = 13312u;   // Mid:  9.5..28.0m (medium streaks, LightGrid + sky, splashes)
const uint RAIN_LOD2_BEGIN = 24576u;
const uint RAIN_LOD2_COUNT = 8192u;    // Far:  22.0..54.0m (squall curtains, sky + fog)

const float RAIN_DIAM_MIN_MM = 0.45;
const float RAIN_DIAM_MAX_MM = 4.60;
const float RAIN_GRAVITY = 9.81;

struct RainParticle {
    vec4 posAndDiam;   // xyz = posCamRel (m), w = equivalent diameter (mm)
    vec4 velAndPhase;  // xyz = velWorld (m/s), w = aerodynamic oscillation phase (rad)
    vec4 auxAndState;  // x = ageSec, y = underRoofAgeSec, z = seedNorm [0,1], w = encoded lod + alive
};

const uint SPLASH_SURF_HARD = 0u;
const uint SPLASH_SURF_SOFT = 1u;
const uint SPLASH_SURF_WATER = 2u;
const uint SPLASH_SURF_PUDDLE = 3u;
const uint SPLASH_SURF_FOLIAGE_DRIP = 4u;

struct SplashEvent {
    vec4 posAndAge;       // xyz = posCamRel (m), w = ageSec (starts at -dt for 0-frame lockstep with RippleGridBuf)
    vec4 paramsAndFlags;  // x = maxLifeSec, y = energyScale [0.6..1.4], z = seedNorm [0,1], w = surfaceType (0=hard,1=soft,2=water,3=puddle,4=foliageDrip)
    vec4 windAndLight;    // x = windX, y = windZ, z = uintBitsToFloat(packHalf2x16(ambLocal.rg)), w = uintBitsToFloat(packHalf2x16(vec2(ambLocal.b, sunVis)))
};

// Encoding/decoding of auxAndState.w: 0.0 = dormant, (1.0 + lod) = alive in shell `lod`.
bool rainIsAlive(float stateVal) {
    return stateVal >= 0.5;
}

uint rainDecodeLod(float stateVal) {
    return uint(clamp(floor(stateVal - 0.5), 0.0, 2.0));
}

float rainEncodeState(uint lod, bool alive) {
    return alive ? (1.0 + float(lod)) : 0.0;
}

uint rainLodForIndex(uint idx) {
    if (idx < RAIN_LOD1_BEGIN) return 0u;
    if (idx < RAIN_LOD2_BEGIN) return 1u;
    return 2u;
}

void rainShellBounds(uint lod, out float innerR, out float outerR, out float halfH) {
    if (lod == 0u) {
        innerR = 0.55;
        outerR = 9.0;
        halfH = 8.0;
    } else if (lod == 1u) {
        innerR = 5.5;
        outerR = 24.0;
        halfH = 18.0;
    } else {
        innerR = 14.0;
        outerR = 52.0;
        halfH = 34.0;
    }
}

// Atlas & Ulbrich (1973) exponential fit to Gunn & Kinzer (1949) terminal velocity data.
// Strictly capped below 9.4 m/s regardless of storm intensity.
float rainTerminalVelocity(float diamMm) {
    float d = clamp(diamMm, RAIN_DIAM_MIN_MM, RAIN_DIAM_MAX_MM);
    return clamp(9.65 - 10.3 * exp(-0.6 * d), 1.8, 9.4);
}

// Drag relaxation time tau(D) = v_t(D) / g (seconds). Larger drops have more inertia.
float rainRelaxationTime(float diamMm) {
    return rainTerminalVelocity(diamMm) / RAIN_GRAVITY;
}

// Truncated inverse-CDF sampling of Marshall-Palmer DSD N(D) = N0 * exp(-lambda * D).
float sampleMarshallPalmerDiam(float u, float lambda) {
    float l = max(lambda, 0.5);
    float eMin = exp(-l * RAIN_DIAM_MIN_MM);
    float eMax = exp(-l * RAIN_DIAM_MAX_MM);
    float target = max(mix(eMin, eMax, clamp(u, 0.0, 1.0)), 1e-6);
    return clamp(-log(target) / l, RAIN_DIAM_MIN_MM, RAIN_DIAM_MAX_MM);
}

float rainHash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float rainValueNoise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);

    float n000 = rainHash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = rainHash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = rainHash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = rainHash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = rainHash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = rainHash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = rainHash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = rainHash31(i + vec3(1.0, 1.0, 1.0));

    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z) * 2.0 - 1.0;
}

// Smooth 2-octave advected gust field + isotropic micro-turbulence.
// Produces coherent wind sheets during storms while keeping organic local gusts.
vec3 evalRainWindField(
    vec3 worldPosMod,
    float timeSec,
    vec2 baseWindXZ,
    float gustStrength,
    float turbAmp,
    float stormStrength
) {
    float baseSpeed = length(baseWindXZ);
    vec2 windDir = (baseSpeed > 1e-4) ? (baseWindXZ / baseSpeed) : vec2(1.0, 0.0);
    vec2 windPerp = vec2(-windDir.y, windDir.x);

    // Advect gust fronts downwind; wrap coordinates mildly for seamless sampling.
    vec3 p1 = worldPosMod * 0.032 - vec3(baseWindXZ.x * 0.045, 0.0, baseWindXZ.y * 0.045) * timeSec;
    p1.y *= 0.55;
    float gustA = rainValueNoise3D(p1 + vec3(0.0, timeSec * 0.14, 0.0));
    float gustB = rainValueNoise3D(p1 * 2.15 + vec3(13.7, -timeSec * 0.28, 7.3));

    // Coherent travelling wave squall band aligned perpendicular to wind direction.
    float along = dot(worldPosMod.xz, windDir);
    float squallBand = sin(along * 0.055 - timeSec * (0.45 + stormStrength * 1.15) + gustA * 1.8);
    float gustAlong = gustStrength * (0.48 * gustA + 0.26 * gustB + 0.26 * squallBand);
    float gustCross = gustStrength * 0.30 * rainValueNoise3D(p1 * 1.35 + vec3(29.1, 4.7, -11.9));

    // High-frequency local micro-turbulence (smaller in coherent storms relative to base wind).
    vec3 tp = worldPosMod * 0.22 + vec3(timeSec * 0.40, timeSec * 0.25, -timeSec * 0.35);
    vec3 turb = vec3(
        rainValueNoise3D(tp),
        rainValueNoise3D(tp + vec3(17.3, 9.2, 4.1)) * 0.32,
        rainValueNoise3D(tp + vec3(-6.4, 21.8, 12.7))
    ) * turbAmp;

    vec2 horiz = baseWindXZ + windDir * gustAlong + windPerp * gustCross + turb.xz;
    // Slight downdraft inside strong gust peaks (never multiplies terminal velocity!).
    float vertGust = clamp(turb.y - max(gustAlong, 0.0) * 0.04 * stormStrength, -0.65, 0.45);
    return vec3(horiz.x, vertGust, horiz.y);
}

// Fast linear view-Z reconstruction for infinite-far-plane forward-Z Vulkan projection [0, 1].
float rainLinearViewZ(float ndcDepth, float nearPlane) {
    return nearPlane / max(1.0 - ndcDepth, 1e-6);
}

// Jitter-aligned 2x2 textureGather depth visibility test for post-upscale native-res rain rendering.
// gDepth was rendered with ndcJitter = (-2*jx/W, +2*jy/H), so unjittered screenUv maps to
// depthPos = screenUv * renderSize - jitterPx.
// Sky texels (depth >= 0.999999) are treated as infinitely far (visible = 1.0) so silhouettes never falsely clip.
float rainSampleDepthGatherVisibility(
    sampler2D depthTex,
    vec2 screenUv,
    vec2 renderSize,
    vec2 jitterPx,
    float fragViewZ,
    float nearPlane,
    float softBias,
    out float minSceneZ
) {
    vec2 safeSize = max(renderSize, vec2(1.0));
    vec2 depthPos = screenUv * safeSize - jitterPx;
    // textureGather samples the 2x2 footprint centered around the corner closest to the given UV.
    // Subtract 0.5 before floor so (floor(depthPos - 0.5) + 1.0) / safeSize lands on the shared corner of the 4 texels spanning depthPos.
    vec2 p = depthPos - 0.5;
    vec2 base = floor(p);
    vec2 f = clamp(p - base, 0.0, 1.0);
    vec2 gatherUv = clamp((base + vec2(1.0)) / safeSize, vec2(0.5) / safeSize, (safeSize - vec2(0.5)) / safeSize);
    vec4 depths = textureGather(depthTex, gatherUv, 0);
    // textureGather component order for a 2x2 quad:
    // .w = (i, j) [0,0], .z = (i+1, j) [1,0], .x = (i, j+1) [0,1], .y = (i+1, j+1) [1,1]
    float z00 = (depths.w >= 0.999999) ? 1e6 : rainLinearViewZ(depths.w, nearPlane);
    float z10 = (depths.z >= 0.999999) ? 1e6 : rainLinearViewZ(depths.z, nearPlane);
    float z01 = (depths.x >= 0.999999) ? 1e6 : rainLinearViewZ(depths.x, nearPlane);
    float z11 = (depths.y >= 0.999999) ? 1e6 : rainLinearViewZ(depths.y, nearPlane);

    minSceneZ = min(min(z00, z10), min(z01, z11));
    float invBias = 1.0 / max(softBias, 1e-4);
    float v00 = clamp((z00 - fragViewZ) * invBias, 0.0, 1.0);
    float v10 = clamp((z10 - fragViewZ) * invBias, 0.0, 1.0);
    float v01 = clamp((z01 - fragViewZ) * invBias, 0.0, 1.0);
    float v11 = clamp((z11 - fragViewZ) * invBias, 0.0, 1.0);
    float vx0 = mix(v00, v10, f.x);
    float vx1 = mix(v01, v11, f.x);
    return mix(vx0, vx1, f.y);
}

// Exact same LightGrid emissive cell lookup used by terrain_translucent.fsh.
float rainEvalDirEmitterWeight(vec3 emitterPosCellSpace, vec3 dirToTarget) {
    // Soft omnidirectional scattering for suspended falling raindrops (slight floor).
    float w = 0.72 + 0.28 * abs(dirToTarget.y);
    return w;
}

#endif
