#version 450

layout (binding = 3) uniform sampler2D Sampler0;

layout (binding = 1) uniform UB1 {
    vec4 FogColor;
    float FogEnvironmentalStart;
    float FogEnvironmentalEnd;
    float FogRenderDistanceStart;
    float FogRenderDistanceEnd;
    float FogSkyEnd;
    float FogCloudsEnd;
    float AlphaCutout;
    vec2 TextureSize;
    vec2 TexelSize;
    int UseRgss;
};

layout (location = 0) in vec4 vertexColor;
layout (location = 1) in vec2 texCoord0;
layout (location = 2) in vec3 worldNormal;
layout (location = 3) in vec4 currUnjitteredClip;
layout (location = 4) in vec4 prevUnjitteredClip;
layout (location = 5) in flat uint materialAttr;
layout (location = 6) in float skyLightNorm;
layout (location = 7) in flat float fadeFactor;

/*
 * G-Buffer attachment layout (MrtGbuffer):
 *  - gAlbedo    (location 0, R8G8B8A8_UNORM):     rgb = base albedo * vertexColor, a = alpha
 *  - gNormalMat (location 1, R16G16B16A16_SFLOAT): rgb = unit world normal [-1, 1],
 *                                                  a   = float(materialId) + clamp(skyLightNorm, 0.0, 1.0) * (15.0 / 16.0)
 *                                                        (floor(a)=materialId 1..5,
 *                                                         fract(a)*(16/15)=skyLight in [0,1])
 *  - gMotion    (location 2, R16G16_SFLOAT):       xy  = unjittered screen UV delta (currUV - prevUV);
 *                                                        reproject via prevUV = currUV - gMotion.xy
 *  - gEmissive  (location 3, R16G16B16A16_SFLOAT): rgb = emissive radiance, a = normalized emission [0,1]
 */
layout (location = 0) out vec4 gAlbedo;
layout (location = 1) out vec4 gNormalMat;
layout (location = 2) out vec2 gMotion;
layout (location = 3) out vec4 gEmissive;

const uint MAT_SOLID = 1u;
const uint MAT_EMISSIVE = 4u;
const uint MAT_FOLIAGE = 5u;
const uint MAT_EMISSIVE_WARM = 11u;
const uint MAT_EMISSIVE_WARM_FOLIAGE = 12u;
const uint MAT_EMISSIVE_CYAN = 13u;
const uint MAT_EMISSIVE_PURPLE = 14u;
const uint MAT_SPECULAR = 15u;
const uint MAT_GBUF_POLISHED = 11u;
const uint MAT_GBUF_METAL = 15u;

float evalEmissionMask(uint matId, vec3 texRgb) {
    if (matId == MAT_EMISSIVE_WARM || matId == MAT_EMISSIVE_WARM_FOLIAGE) {
        return smoothstep(0.18, 0.40, texRgb.r - texRgb.b)
             * smoothstep(0.50, 0.80, texRgb.r)
             * smoothstep(-0.04, 0.04, texRgb.r - texRgb.g);
    }
    if (matId == MAT_EMISSIVE_CYAN) {
        return smoothstep(0.14, 0.35, min(texRgb.g, texRgb.b) - texRgb.r)
             * smoothstep(0.32, 0.62, max(texRgb.g, texRgb.b));
    }
    if (matId == MAT_EMISSIVE_PURPLE) {
        return smoothstep(0.10, 0.30, min(texRgb.r, texRgb.b) - texRgb.g)
             * smoothstep(0.35, 0.65, max(texRgb.r, texRgb.b));
    }
    return 1.0;
}

vec2 sampleNearestUV(vec2 uv, vec2 pixelSize, vec2 du, vec2 dv, vec2 texelScreenSize) {
    vec2 safePixelSize = max(pixelSize, vec2(1e-6));
    vec2 uvTexelCoords = uv / safePixelSize;
    vec2 texelCenter = round(uvTexelCoords) - 0.5;
    vec2 texelOffset = uvTexelCoords - texelCenter;

    texelOffset = (texelOffset - 0.5) * safePixelSize / max(texelScreenSize, vec2(1e-6)) + 0.5;
    texelOffset = clamp(texelOffset, 0.0, 1.0);
    return (texelCenter + texelOffset) * safePixelSize;
}

vec4 sampleTerrainRaw(vec2 uv) {
    vec2 du = dFdx(uv);
    vec2 dv = dFdy(uv);
    vec2 texelScreenSize = sqrt(du * du + dv * dv);
    vec2 snappedUV = sampleNearestUV(uv, TexelSize, du, dv, texelScreenSize);
    return textureGrad(Sampler0, snappedUV, du, dv);
}

void main() {
    vec4 texSample = sampleTerrainRaw(texCoord0);
    vec4 albedo = texSample * vertexColor;
    if (albedo.a < AlphaCutout) {
        discard;
    }

    vec3 normal = length(worldNormal) > 1e-6 ? normalize(worldNormal) : vec3(0.0, 1.0, 0.0);

    uint materialId = materialAttr & 0xFu;
    if (materialId == 0u) {
        materialId = 1u;
    }
    uint emissionLevel = (materialAttr >> 4) & 0xFu;

    // Screen UV mapping matches VulkanMod's inverted-height viewport:
    // uv.x = ndc.x * 0.5 + 0.5, uv.y = 0.5 - ndc.y * 0.5
    float currW = abs(currUnjitteredClip.w) > 1e-6 ? currUnjitteredClip.w : 1e-6;
    vec2 currNDC = currUnjitteredClip.xy / currW;
    vec2 currUV = vec2(currNDC.x * 0.5 + 0.5, 0.5 - currNDC.y * 0.5);
    vec2 motion;
    if (prevUnjitteredClip.w > 1e-4) {
        vec2 prevNDC = prevUnjitteredClip.xy / prevUnjitteredClip.w;
        vec2 prevUV = vec2(prevNDC.x * 0.5 + 0.5, 0.5 - prevNDC.y * 0.5);
        motion = clamp(currUV - prevUV, vec2(-16.0), vec2(16.0));
    } else {
        motion = vec2(2.0, 2.0); // off-screen sentinel for behind-camera vertices
    }

    float emissionStrength = (materialId == MAT_SPECULAR) ? 0.0 : float(emissionLevel) / 15.0;
    if (materialId == MAT_EMISSIVE && emissionLevel == 0u) {
        emissionStrength = 1.0;
    }
    float effEmission = 0.0;
    vec3 emissiveColor = vec3(0.0);
    if (emissionStrength > 0.0) {
        float mask = evalEmissionMask(materialId, texSample.rgb);
        effEmission = emissionStrength * mask;
        if (effEmission > 0.001) {
            vec3 texLin = pow(max(texSample.rgb, vec3(0.0)), vec3(2.2));
            float texLuma = dot(texLin, vec3(0.2126, 0.7152, 0.0722));
            emissiveColor = texLin * (effEmission * (0.85 + 1.15 * texLuma) * 1.90);
        }
    }

    uint outMatId = materialId;
    if (materialId == MAT_EMISSIVE_WARM_FOLIAGE) {
        outMatId = MAT_FOLIAGE;
    } else if (materialId == MAT_EMISSIVE_WARM || materialId == MAT_EMISSIVE_CYAN || materialId == MAT_EMISSIVE_PURPLE) {
        outMatId = (effEmission > 0.05) ? MAT_EMISSIVE : MAT_SOLID;
    } else if (materialId == MAT_SPECULAR) {
        outMatId = (emissionLevel == 2u) ? MAT_GBUF_METAL : MAT_GBUF_POLISHED;
    }
    float packedMatSky = float(outMatId) + clamp(skyLightNorm, 0.0, 1.0) * (15.0 / 16.0);

    gAlbedo = vec4(albedo.rgb, albedo.a * fadeFactor);
    gNormalMat = vec4(normal, packedMatSky);
    gMotion = motion;
    gEmissive = vec4(emissiveColor, effEmission);
}
