#ifndef HYBRID_SPECULAR_COMMON_GLSL
#define HYBRID_SPECULAR_COMMON_GLSL

const uint SPEC_MAT_POLISHED = 11u;
const uint SPEC_MAT_METAL = 15u;

float specularHash21(vec2 p) {
    vec2 q = fract((p + vec2(17.31, 41.17)) * vec2(0.1031, 0.1030));
    q += dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}

float specularPeriodicNoise(vec2 p, float period) {
    vec2 i = floor(p);
    vec2 f = p - i;
    vec2 u = f * f * (3.0 - 2.0 * f);
    vec2 i0 = mod(i, period);
    vec2 i1 = mod(i + 1.0, period);
    float a = specularHash21(vec2(i0.x, i0.y));
    float b = specularHash21(vec2(i1.x, i0.y));
    float c = specularHash21(vec2(i0.x, i1.y));
    float d = specularHash21(vec2(i1.x, i1.y));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float evalRainPuddleMask(vec2 worldXZ) {
    if (any(isnan(worldXZ)) || any(isinf(worldXZ))) {
        return 0.0;
    }
    vec2 wrapped = mod(worldXZ, 1024.0);
    vec2 warp = vec2(
        specularPeriodicNoise(wrapped * (64.0 / 1024.0) + vec2(11.0, 3.0), 64.0),
        specularPeriodicNoise(wrapped * (64.0 / 1024.0) + vec2(37.0, 29.0), 64.0)
    ) - 0.5;
    vec2 p = wrapped + warp * 3.5;
    float n = specularPeriodicNoise(p * (96.0 / 1024.0), 96.0) * 0.55
            + specularPeriodicNoise(p * (224.0 / 1024.0) + vec2(17.0, 41.0), 224.0) * 0.30
            + specularPeriodicNoise(p * (480.0 / 1024.0) + vec2(61.0, 13.0), 480.0) * 0.15;
    return clamp(n, 0.0, 1.0);
}

struct WetSurfaceState {
    float dampFilm;
    float meniscus;
    float puddle;
    float puddleDepth;
    vec2 edgeGrad;
    float porosity;
};

WetSurfaceState evalWetSurfaceState(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    float voxelPoolBias,
    float voxelRoofBlock,
    bool computeEdgeGrad
) {
    WetSurfaceState ws;
    ws.dampFilm = 0.0;
    ws.meniscus = 0.0;
    ws.puddle = 0.0;
    ws.puddleDepth = 0.0;
    ws.edgeGrad = vec2(0.0);
    ws.porosity = 0.0;

    if (dimMode != 0 || !(rainWetness > 0.02) || voxelRoofBlock > 0.5
            || !(matId == 1u || matId == SPEC_MAT_POLISHED || matId == SPEC_MAT_METAL)
            || !(skyLight > 0.58) || !(N.y > 0.35)
            || any(isnan(albedoLin)) || any(isinf(albedoLin))) {
        return ws;
    }

    float albLuma = dot(albedoLin, vec3(0.2126, 0.7152, 0.0722));
    float microCrevice = (clamp(albLuma, 0.0, 0.85) - 0.30) * 0.040;
    float greenExcess = clamp((albedoLin.g - max(albedoLin.r, albedoLin.b)) / max(albedoLin.g, 0.04), 0.0, 1.0);
    float grassFactor = smoothstep(0.08, 0.28, greenExcess) * smoothstep(0.015, 0.045, albedoLin.g);
    float maxC = max(albedoLin.r, max(albedoLin.g, albedoLin.b));
    float minC = min(albedoLin.r, min(albedoLin.g, albedoLin.b));
    float snowSuppress = smoothstep(0.66, 0.78, albLuma) * (1.0 - smoothstep(0.04, 0.10, maxC - minC));

    if (matId == SPEC_MAT_METAL) {
        ws.porosity = 0.06;
    } else if (matId == SPEC_MAT_POLISHED) {
        ws.porosity = 0.25;
    } else {
        ws.porosity = mix(0.88, 0.60, snowSuppress);
    }

    float basin = evalRainPuddleMask(worldXZ);
    float localWater = basin - microCrevice + clamp(voxelPoolBias, 0.0, 0.09);

    ws.dampFilm = (1.0 - 0.90 * snowSuppress) * rainWetness
            * smoothstep(0.58, 0.88, skyLight)
            * smoothstep(0.35, 0.90, N.y)
            * smoothstep(0.20, 0.52, localWater);

    if ((matId == 1u || matId == SPEC_MAT_POLISHED) && N.y > 0.92 && skyLight > 0.72) {
        float thresh = 0.51 + 0.055 * grassFactor;
        float puddleMatScale = mix(1.0, 0.78, grassFactor) * (1.0 - 0.88 * snowSuppress);
        float puddleEnv = rainWetness
                * smoothstep(0.76, 0.95, skyLight)
                * smoothstep(0.92, 0.98, N.y)
                * puddleMatScale;
        ws.puddle = smoothstep(thresh, thresh + 0.045, localWater) * puddleEnv;
        ws.puddleDepth = smoothstep(thresh, thresh + 0.22, localWater) * ws.puddle;
        float dShore = (localWater - (thresh - 0.010)) / 0.026;
        ws.meniscus = exp(-dShore * dShore) * puddleEnv;
        if (computeEdgeGrad && ws.meniscus > 0.06) {
            float bx = evalRainPuddleMask(worldXZ + vec2(0.14, 0.0)) - basin;
            float bz = evalRainPuddleMask(worldXZ + vec2(0.0, 0.14)) - basin;
            vec2 g = vec2(bx, bz);
            float gl = length(g);
            ws.edgeGrad = (gl > 1e-4) ? (g / max(gl, 0.02)) : vec2(0.0);
            if (length(ws.edgeGrad) > 1.0) {
                ws.edgeGrad = normalize(ws.edgeGrad);
            }
        }
    }

    return ws;
}

WetSurfaceState evalWetSurfaceState(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    float voxelPoolBias,
    float voxelRoofBlock
) {
    return evalWetSurfaceState(
        matId, albedoLin, N, skyLight, rainWetness, worldXZ, dimMode,
        voxelPoolBias, voxelRoofBlock, true);
}

void evalRainWetness(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    out float outDampFilm,
    out float outPuddle
) {
    WetSurfaceState ws = evalWetSurfaceState(matId, albedoLin, N, skyLight, rainWetness, worldXZ, dimMode, 0.0, 0.0);
    outDampFilm = ws.dampFilm;
    outPuddle = ws.puddle;
}

void evalVoxelPuddleCues(
    usampler3D voxelOcc,
    vec3 camRelPos,
    vec3 voxelCamOffset,
    ivec3 voxelOriginMod,
    vec3 N,
    out float outPoolBias,
    out float outRoofBlock
) {
    outPoolBias = 0.0;
    outRoofBlock = 0.0;
    if (!(N.y > 0.92)) {
        return;
    }
    vec3 win = camRelPos + voxelCamOffset + N * 0.25;
    if (any(isnan(win)) || any(isinf(win))
            || any(lessThan(win, vec3(1.0))) || any(greaterThanEqual(win, vec3(127.0)))) {
        return;
    }
    ivec3 baseAir = ivec3(floor(win));
    uint occCenter = texelFetch(voxelOcc, (baseAir + voxelOriginMod) & 127, 0).r;
    uint vtypeC = occCenter >> 28u;
    if (vtypeC == 1u || vtypeC == 2u) {
        outRoofBlock = 1.0;
        return;
    }

    vec2 fracXZ = fract(win.xz);
    float curbWeight = 0.0;
    const ivec3 offs[4] = ivec3[4](
        ivec3(-1, 0, 0),
        ivec3(1, 0, 0),
        ivec3(0, 0, -1),
        ivec3(0, 0, 1)
    );
    float weights[4] = float[4](
        1.0 - smoothstep(0.0, 0.50, fracXZ.x),
        smoothstep(0.50, 1.0, fracXZ.x),
        1.0 - smoothstep(0.0, 0.50, fracXZ.y),
        smoothstep(0.50, 1.0, fracXZ.y)
    );
    for (int i = 0; i < 4; ++i) {
        uint occ = texelFetch(voxelOcc, (baseAir + offs[i] + voxelOriginMod) & 127, 0).r;
        uint vtype = occ >> 28u;
        if (vtype == 1u || vtype == 2u || vtype == 5u || vtype == 6u) {
            curbWeight += weights[i];
        }
    }
    outPoolBias = min(curbWeight * 0.035, 0.065);
}

vec3 evalWetMicroBumpNormal(
    vec2 worldXZ,
    vec3 albedoLin,
    vec3 N,
    float dampFilm,
    float puddle,
    float worldDist
) {
    float distFade = 1.0 - smoothstep(10.0, 22.0, worldDist);
    if (dampFilm <= 0.05 || puddle >= 0.85 || distFade <= 0.001
            || any(isnan(worldXZ)) || any(isinf(worldXZ))) {
        return N;
    }
    vec2 w = mod(worldXZ, 1024.0);
    float h0 = specularPeriodicNoise(w * 4.0, 4096.0);
    float hx = specularPeriodicNoise((w + vec2(0.0625, 0.0)) * 4.0, 4096.0) - h0;
    float hz = specularPeriodicNoise((w + vec2(0.0, 0.0625)) * 4.0, 4096.0) - h0;
    float strength = 0.042 * dampFilm * (1.0 - puddle) * distFade;
    vec3 p = N + vec3(-hx, 0.0, -hz) * strength;
    float pLen = length(p);
    return (pLen > 1e-5 && !isnan(pLen) && !isinf(pLen)) ? (p / pLen) : N;
}

vec2 evalRainRippleLayerGrad(vec2 wrappedXZ, float scale, float period, float timeSec, vec2 seedOffset) {
    vec2 p = wrappedXZ * scale + seedOffset;
    vec2 f = floor(p);
    vec2 cell = mod(f, period);
    vec2 local = p - f;

    float seed = specularHash21(cell);
    float jitterX = specularHash21(cell + vec2(17.1, 31.7));
    float jitterZ = specularHash21(cell + vec2(59.3, 13.9));
    vec2 center = vec2(0.30 + 0.40 * jitterX, 0.30 + 0.40 * jitterZ);

    float phase = fract(timeSec * 0.78 + seed);
    vec2 d = local - center;
    float dist = length(d);
    float r = phase * 0.25;
    float dr = dist - r;
    float cellWindow = 1.0 - smoothstep(0.19, 0.28, dist);
    float wave = sin(dr * 46.0) * exp(-abs(dr) * 15.0) * (1.0 - phase) * smoothstep(0.0, 0.10, phase) * cellWindow;
    vec2 dir = (dist > 1e-4) ? (d / dist) : vec2(0.0);
    return dir * wave;
}

vec2 evalRainRippleGrad(
    vec2 worldXZ,
    float timeSec,
    float rainWetness,
    float puddle,
    float worldDist
) {
    if (puddle <= 0.02
            || any(isnan(worldXZ)) || any(isinf(worldXZ))
            || isnan(timeSec) || isinf(timeSec)
            || isnan(worldDist) || isinf(worldDist)) {
        return vec2(0.0);
    }

    vec2 wrapped = mod(worldXZ, 1024.0);

    // Part 1: cell-contained concentric raindrop rings (near/mid range)
    vec2 dropGrad = vec2(0.0);
    float dropFade = 1.0 - smoothstep(14.0, 36.0, worldDist);
    if (rainWetness > 0.03 && dropFade > 0.001) {
        vec2 rawDrop = evalRainRippleLayerGrad(wrapped, 1.0, 1024.0, timeSec, vec2(0.0))
                     + evalRainRippleLayerGrad(wrapped, 1.75, 1792.0, timeSec, vec2(37.0, 19.0));
        float dLen = length(rawDrop);
        if (!isnan(dLen) && !isinf(dLen)) {
            if (dLen > 2.0) {
                rawDrop *= (2.0 / dLen);
            }
            dropGrad = rawDrop * (0.15 * rainWetness * smoothstep(0.02, 0.30, puddle) * dropFade);
        }
    }

    // Part 2: continuous anisotropic wind capillary waves (all distances, exact periodic)
    vec2 wind = vec2(0.8, 0.6) * (timeSec * 0.55);
    vec2 wp1 = wrapped * 0.5 + wind * 0.5;
    float w1 = specularPeriodicNoise(wp1, 512.0);
    float w1x = specularPeriodicNoise(wp1 + vec2(0.18, 0.0), 512.0) - w1;
    float w1z = specularPeriodicNoise(wp1 + vec2(0.0, 0.18), 512.0) - w1;
    vec2 wp2 = wrapped * 1.0 + wind * 1.15 + vec2(23.0, 47.0);
    float w2 = specularPeriodicNoise(wp2, 1024.0);
    float w2x = specularPeriodicNoise(wp2 + vec2(0.16, 0.0), 1024.0) - w2;
    float w2z = specularPeriodicNoise(wp2 + vec2(0.0, 0.16), 1024.0) - w2;
    vec2 windGrad = (vec2(w1x, w1z) * 0.6 + vec2(w2x, w2z) * 0.4) * (0.065 * smoothstep(0.04, 0.38, puddle));

    vec2 totalGrad = dropGrad + windGrad;
    float gLen = length(totalGrad);
    if (isnan(gLen) || isinf(gLen)) {
        return vec2(0.0);
    }
    if (gLen > 0.5) {
        totalGrad *= (0.5 / gLen);
    }
    return totalGrad;
}

vec3 evalRainRippleNormal(
    vec2 worldXZ,
    float timeSec,
    float rainWetness,
    float puddle,
    float puddleDepth,
    float worldDist
) {
    vec2 totalGrad = evalRainRippleGrad(worldXZ, timeSec, rainWetness, puddle, worldDist);
    return normalize(vec3(-totalGrad.x, 1.0, -totalGrad.y));
}

vec3 evalRainRippleNormal(vec2 worldXZ, float timeSec, float rainWetness, float puddle, float worldDist) {
    return evalRainRippleNormal(worldXZ, timeSec, rainWetness, puddle, puddle, worldDist);
}

vec3 evalPuddleSurfaceNormal(
    vec3 baseN,
    WetSurfaceState ws,
    vec2 worldXZ,
    float timeSec,
    float rainWetness,
    float worldDist
) {
    vec3 n = evalWetMicroBumpNormal(worldXZ, vec3(0.5), baseN, ws.dampFilm, ws.puddle, worldDist);
    if (ws.meniscus > 0.04) {
        vec3 m = n + vec3(-ws.edgeGrad.x, 0.0, -ws.edgeGrad.y) * (0.075 * ws.meniscus);
        float mLen = length(m);
        n = (mLen > 1e-5 && !isnan(mLen) && !isinf(mLen)) ? (m / mLen) : n;
    }
    if (ws.puddle > 0.02) {
        vec3 rippleN = evalRainRippleNormal(worldXZ, timeSec, rainWetness, ws.puddle, ws.puddleDepth, worldDist);
        vec3 blended = mix(n, rippleN, smoothstep(0.02, 0.25, ws.puddle));
        float bLen = length(blended);
        n = (bLen > 1e-5 && !isnan(bLen) && !isinf(bLen)) ? (blended / bLen) : rippleN;
    }
    return n;
}

bool evalSpecularMaterialWet(
    uint matId,
    vec3 albedoLin,
    WetSurfaceState ws,
    out float outRoughness,
    out vec3 outF0,
    out float outMetallic,
    out float outSpecWeight
) {
    if (matId == SPEC_MAT_METAL) {
        outMetallic = 0.85;
        outRoughness = mix(0.14, 0.08, ws.dampFilm);
        outF0 = mix(vec3(0.05), max(albedoLin, vec3(0.18)), outMetallic);
        outSpecWeight = 1.0;
        return true;
    }
    if (matId == SPEC_MAT_POLISHED) {
        outMetallic = 0.0;
        outRoughness = mix(0.22, 0.028, ws.puddle);
        outF0 = mix(vec3(0.05), vec3(0.022), ws.puddle);
        outSpecWeight = mix(0.92, 0.98, ws.puddle);
        return true;
    }
    if (matId == 1u && ws.puddle > 0.02) {
        outMetallic = 0.0;
        outRoughness = mix(0.075, 0.022, ws.puddle);
        outF0 = vec3(0.020);
        outSpecWeight = smoothstep(0.02, 0.28, ws.puddle) * 0.98;
        return true;
    }
    outRoughness = 0.0;
    outF0 = vec3(0.0);
    outMetallic = 0.0;
    outSpecWeight = 0.0;
    return false;
}

bool evalSpecularMaterial(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    out float outRoughness,
    out vec3 outF0,
    out float outMetallic,
    out float outSpecWeight
) {
    WetSurfaceState ws = evalWetSurfaceState(matId, albedoLin, N, skyLight, rainWetness, worldXZ, dimMode, 0.0, 0.0);
    return evalSpecularMaterialWet(matId, albedoLin, ws, outRoughness, outF0, outMetallic, outSpecWeight);
}

float evalWetGgxSunGlint(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 1e-4);
    if (NdotL <= 0.0) {
        return 0.0;
    }
    vec3 hRaw = V + L;
    float hLen = length(hRaw);
    if (hLen <= 1e-5 || isnan(hLen) || isinf(hLen)) {
        return 0.0;
    }
    vec3 H = hRaw / hLen;
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float r = clamp(roughness, 0.04, 1.0);
    float a = r * r;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-5);

    float k = ((r + 1.0) * (r + 1.0)) * 0.125;
    float denomV = NdotV * (1.0 - k) + k;
    float denomL = NdotL * (1.0 - k) + k;
    float visTimesNdotL = NdotL / max(4.0 * denomV * denomL, 1e-5);

    float c = clamp(1.0 - VdotH, 0.0, 1.0);
    float c2 = c * c;
    float F = 0.02 + 0.98 * (c2 * c2 * c);
    float val = D * visTimesNdotL * F;
    return (isnan(val) || isinf(val)) ? 0.0 : clamp(val, 0.0, 8.0);
}

vec3 evalFresnelSchlick(float cosTheta, vec3 F0) {
    float c = clamp(1.0 - cosTheta, 0.0, 1.0);
    float c2 = c * c;
    return F0 + (vec3(1.0) - F0) * (c2 * c2 * c);
}

vec3 evalFresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    float c = clamp(1.0 - cosTheta, 0.0, 1.0);
    float c2 = c * c;
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * (c2 * c2 * c);
}

void buildSpecularOnb(vec3 n, out vec3 t, out vec3 b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bx = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * bx, -s * n.x);
    b = vec3(bx, s + n.y * n.y * a, -n.y);
}

vec3 sampleGgxReflection(vec3 N, vec3 V, float roughness, vec2 xi) {
    float r = clamp(roughness, 0.02, 1.0);
    float a = max(r * r, 1e-4);
    float a2 = a * a;
    float u1 = clamp(xi.x, 0.0, 0.99999);
    float u2 = xi.y;

    float cosTheta = sqrt(max((1.0 - u1) / max(1.0 + (a2 - 1.0) * u1, 1e-6), 0.0));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float phi = 6.2831853 * u2;

    vec3 t, b;
    buildSpecularOnb(N, t, b);
    vec3 H = t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + N * cosTheta;
    float hLen = length(H);
    H = (hLen > 1e-5) ? (H / hLen) : N;

    vec3 R = reflect(-V, H);
    if (dot(R, N) <= 0.02) {
        R = reflect(-V, N);
    }
    float rLen = length(R);
    return (rLen > 1e-5) ? (R / rLen) : N;
}

#endif
