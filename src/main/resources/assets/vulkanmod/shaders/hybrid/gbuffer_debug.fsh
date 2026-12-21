#version 450

layout (binding = 0) uniform UB0 {
    int HybridDebugView;
    mat4 InvCurrUnjitteredVP;
    vec4 VoxelCamOffset;
    vec4 VoxelOriginMod;
    vec4 LightGridCamOffset;
    vec4 LightGridOriginInfo;
    vec4 SunColorAndElev;
};

layout (binding = 1) uniform sampler2D GAlbedo;
layout (binding = 2) uniform sampler2D GNormalMat;
layout (binding = 3) uniform sampler2D GMotion;
layout (binding = 4) uniform sampler2D GEmissive;
layout (binding = 5) uniform sampler2D GShadow;
layout (binding = 6) uniform usampler3D VoxelOccupancy;
layout (binding = 7) uniform sampler3D VoxelAlbedoEmit;
layout (binding = 8) uniform usampler3D VoxelSupermask;

layout (binding = 9, std430) readonly buffer LightGridBuf {
    uint cells[];
};

layout (binding = 10) uniform sampler2D GDepth;
layout (binding = 11) uniform sampler2D GDenoisedLight;
layout (binding = 13) uniform sampler2D GGiHalf;
layout (binding = 14) uniform sampler2D GSunLight;
layout (binding = 15) uniform sampler2D GHdrColor;
layout (binding = 16) uniform sampler2D GLdrDisplay;

layout (location = 0) in vec2 inUV;
layout (location = 0) out vec4 fragColor;

vec3 acesFilmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 visualizeNormal(vec2 uv) {
    vec4 nm = texture(GNormalMat, uv);
    return length(nm.rgb) > 0.001 ? (nm.rgb * 0.5 + 0.5) : vec3(0.0);
}

vec3 visualizeMotion(vec2 uv) {
    vec2 mv = texture(GMotion, uv).xy;
    return vec3(abs(mv.x) * 40.0, abs(mv.y) * 40.0, clamp(length(mv) * 20.0, 0.0, 1.0));
}

vec3 visualizeShadow(vec2 uv) {
    float d = texture(GShadow, uv).r;
    float v = clamp((1.0 - d) * 2.5 - 0.5, 0.0, 1.0);
    return vec3(v);
}

uint sampleLightGridCount(vec3 posVolumeLocal) {
    vec3 posGridLocal = posVolumeLocal - VoxelCamOffset.xyz + LightGridCamOffset.xyz;
    ivec3 relCell = clamp(ivec3(floor(posGridLocal * 0.5)), ivec3(0), ivec3(63, 31, 63));
    ivec3 originCell = ivec3(round(LightGridOriginInfo.xyz));
    ivec3 toroidalCell = ivec3(
        (originCell.x + relCell.x) & 63,
        (originCell.y + relCell.y) & 31,
        (originCell.z + relCell.z) & 63
    );
    uint cellFlat = (uint(toroidalCell.y) * 64u + uint(toroidalCell.z)) * 64u + uint(toroidalCell.x);
    return cells[cellFlat * 16u];
}

vec3 raymarchVoxelVolume(vec2 uv) {
    // Use z=0.0 and z=0.5 (never z=1.0) because VulkanMod uses an infinite far plane where w=0 at z=1.
    vec4 nearWorld = InvCurrUnjitteredVP * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    vec4 midWorld = InvCurrUnjitteredVP * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    vec3 rayDir = normalize((midWorld.xyz / midWorld.w) - (nearWorld.xyz / nearWorld.w));
    vec3 invDir = 1.0 / vec3(
        abs(rayDir.x) < 1e-6 ? (rayDir.x < 0.0 ? -1e-6 : 1e-6) : rayDir.x,
        abs(rayDir.y) < 1e-6 ? (rayDir.y < 0.0 ? -1e-6 : 1e-6) : rayDir.y,
        abs(rayDir.z) < 1e-6 ? (rayDir.z < 0.0 ? -1e-6 : 1e-6) : rayDir.z
    );
    vec3 dirStep = vec3(greaterThanEqual(rayDir, vec3(0.0)));

    vec3 p = VoxelCamOffset.xyz;
    ivec3 originMod = ivec3(round(VoxelOriginMod.xyz));
    ivec3 brickOriginMod = originMod >> 2;

    vec3 hitColor = vec3(0.18, 0.28, 0.48);
    vec3 hitNormal = vec3(0.0, 1.0, 0.0);

    for (int iter = 0; iter < 192; ++iter) {
        if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
            break;
        }

        ivec3 vCoord = ivec3(floor(p));
        ivec3 bCoord = vCoord >> 2;
        ivec3 brickTex = (bCoord + brickOriginMod) & 31;
        uint brickMask = texelFetch(VoxelSupermask, brickTex, 0).r;

        if ((brickMask & 0xFFu) == 0u) {
            vec3 nextBrick = (vec3(bCoord) + dirStep) * 4.0;
            vec3 tMax = (nextBrick - p) * invDir;
            float dt = min(tMax.x, min(tMax.y, tMax.z));
            if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
                hitNormal = vec3(-sign(rayDir.x), 0.0, 0.0);
            } else if (tMax.y <= tMax.z) {
                hitNormal = vec3(0.0, -sign(rayDir.y), 0.0);
            } else {
                hitNormal = vec3(0.0, 0.0, -sign(rayDir.z));
            }
            dt = max(dt, 0.001) + 1e-3;
            p += rayDir * dt;
            continue;
        }

        ivec3 texCoord = (vCoord + originMod) & 127;
        uint occ = texelFetch(VoxelOccupancy, texCoord, 0).r;
        if (occ != 0u) {
            vec4 ae = texelFetch(VoxelAlbedoEmit, texCoord, 0);
            vec3 srgb = pow(max(ae.rgb, vec3(0.0)), vec3(1.0 / 2.2));
            float ndl = max(dot(hitNormal, normalize(vec3(0.4, 0.85, 0.35))), 0.25);
            hitColor = srgb * ndl + ae.rgb * (ae.a * 2.5);

            if (uv.x > 0.5) {
                uint lc = sampleLightGridCount(p - rayDir * 0.05);
                vec3 heat = mix(vec3(0.0), vec3(1.0, 0.2, 0.8), clamp(float(lc) / 15.0, 0.0, 1.0));
                hitColor = mix(hitColor, heat, 0.55);
            }
            break;
        }

        vec3 nextVoxel = vec3(vCoord) + dirStep;
        vec3 tMax = (nextVoxel - p) * invDir;
        float dt = min(tMax.x, min(tMax.y, tMax.z));
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
            hitNormal = vec3(-sign(rayDir.x), 0.0, 0.0);
        } else if (tMax.y <= tMax.z) {
            hitNormal = vec3(0.0, -sign(rayDir.y), 0.0);
        } else {
            hitNormal = vec3(0.0, 0.0, -sign(rayDir.z));
        }
        dt = max(dt, 0.001) + 1e-3;
        p += rayDir * dt;
    }

    return hitColor;
}

vec3 shadeLitPreview(vec2 uv) {
    return texture(GLdrDisplay, uv).rgb;
}

vec3 visualizeGiSplit(vec2 uv) {
    vec3 rawGi = texture(GGiHalf, uv).rgb;
    vec3 denoised = texture(GDenoisedLight, uv).rgb;
    vec3 hdr = (uv.x < 0.5) ? rawGi : denoised;
    vec3 ldr = acesFilmic(hdr);
    vec3 col = pow(ldr, vec3(1.0 / 2.2));
    if (abs(uv.x - 0.5) < 0.0015) {
        col = vec3(0.95, 0.25, 0.15);
    }
    return col;
}

vec3 shadeSunOnly(vec2 uv) {
    vec4 albedoSample = texture(GAlbedo, uv);
    float depth = texture(GDepth, uv).r;
    if (depth >= 0.999999) {
        return albedoSample.rgb;
    }
    vec4 normalMat = texture(GNormalMat, uv);
    uint matId = uint(floor(normalMat.a + 0.001));
    if (matId == 0u) {
        return albedoSample.rgb;
    }
    vec3 albedoLinear = pow(max(albedoSample.rgb, vec3(0.0)), vec3(2.2));
    vec3 sun = texture(GSunLight, uv).rgb;
    vec3 hdr = albedoLinear * (sun + vec3(0.02)) * 0.85;
    return pow(acesFilmic(hdr), vec3(1.0 / 2.2));
}

void main() {
    vec3 color;

    if (HybridDebugView == 1) {
        // QUAD: TL=Albedo, TR=Normal, BL=Motion, BR=ShadowMap
        bool right = inUV.x >= 0.5;
        bool bottom = inUV.y >= 0.5;
        vec2 quadUV = fract(inUV * 2.0);

        if (!right && !bottom) {
            color = texture(GAlbedo, quadUV).rgb;
        } else if (right && !bottom) {
            color = visualizeNormal(quadUV);
        } else if (!right && bottom) {
            color = visualizeMotion(quadUV);
        } else {
            color = visualizeShadow(quadUV);
        }

        if (abs(inUV.x - 0.5) < 0.0015 || abs(inUV.y - 0.5) < 0.0015) {
            color = vec3(0.15);
        }
    } else if (HybridDebugView == 2) {
        color = texture(GAlbedo, inUV).rgb;
    } else if (HybridDebugView == 3) {
        color = visualizeNormal(inUV);
    } else if (HybridDebugView == 4) {
        color = visualizeMotion(inUV);
    } else if (HybridDebugView == 5) {
        color = texture(GEmissive, inUV).rgb;
    } else if (HybridDebugView == 6) {
        color = visualizeShadow(inUV);
    } else if (HybridDebugView == 7) {
        color = raymarchVoxelVolume(inUV);
    } else if (HybridDebugView == 8) {
        color = visualizeGiSplit(inUV);
    } else if (HybridDebugView == 9) {
        color = shadeSunOnly(inUV);
    } else {
        color = shadeLitPreview(inUV);
    }

    fragColor = vec4(color, 1.0);
}
