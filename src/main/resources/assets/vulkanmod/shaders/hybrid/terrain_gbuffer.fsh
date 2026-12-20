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
    ivec2 TextureSize;
    vec2 TexelSize;
    int UseRgss;
};

layout (location = 0) in vec4 vertexColor;
layout (location = 1) in vec2 texCoord0;
layout (location = 2) in vec3 worldNormal;
layout (location = 3) in vec4 currUnjitteredClip;
layout (location = 4) in vec4 prevUnjitteredClip;
layout (location = 5) in flat uint materialAttr;
layout (location = 6) in flat uint skyLightRaw;
layout (location = 7) in flat float fadeFactor;

/*
 * G-Buffer attachment layout (MrtGbuffer):
 *  - gAlbedo    (location 0, R8G8B8A8_UNORM):     rgb = base albedo * vertexColor, a = alpha
 *  - gNormalMat (location 1, R16G16B16A16_SFLOAT): rgb = unit world normal [-1, 1],
 *                                                  a   = float(materialId) + float(skyLightRaw) / 16.0
 *                                                        (exact dyadic fp16 encoding: floor(a)=materialId 1..5,
 *                                                         fract(a)*(16/15)=skyLight in [0,1])
 *  - gMotion    (location 2, R16G16_SFLOAT):       xy  = unjittered screen UV delta (currUV - prevUV);
 *                                                        reproject via prevUV = currUV - gMotion.xy
 *  - gEmissive  (location 3, R16G16B16A16_SFLOAT): rgb = emissive radiance, a = normalized emission [0,1]
 */
layout (location = 0) out vec4 gAlbedo;
layout (location = 1) out vec4 gNormalMat;
layout (location = 2) out vec2 gMotion;
layout (location = 3) out vec4 gEmissive;

const uint MAT_EMISSIVE = 4u;

vec2 sampleNearestUV(vec2 uv, vec2 pixelSize, vec2 du, vec2 dv, vec2 texelScreenSize) {
    vec2 uvTexelCoords = uv / pixelSize;
    vec2 texelCenter = round(uvTexelCoords) - 0.5;
    vec2 texelOffset = uvTexelCoords - texelCenter;

    texelOffset = (texelOffset - 0.5) * pixelSize / max(texelScreenSize, vec2(1e-6)) + 0.5;
    texelOffset = clamp(texelOffset, 0.0, 1.0);
    return (texelCenter + texelOffset) * pixelSize;
}

vec4 sampleTerrainAlbedo(vec2 uv) {
    vec2 du = dFdx(uv);
    vec2 dv = dFdy(uv);
    vec2 texelScreenSize = sqrt(du * du + dv * dv);
    vec2 snappedUV = sampleNearestUV(uv, TexelSize, du, dv, texelScreenSize);
    return textureGrad(Sampler0, snappedUV, du, dv) * vertexColor;
}

void main() {
    vec4 albedo = sampleTerrainAlbedo(texCoord0);
    if (albedo.a < AlphaCutout) {
        discard;
    }

    vec3 normal = normalize(worldNormal);

    uint materialId = materialAttr & 0xFu;
    if (materialId == 0u) {
        materialId = 1u;
    }
    uint emissionLevel = (materialAttr >> 4) & 0xFu;

    // Screen UV mapping matches VulkanMod's inverted-height viewport:
    // uv.x = ndc.x * 0.5 + 0.5, uv.y = 0.5 - ndc.y * 0.5
    float currW = abs(currUnjitteredClip.w) > 1e-6 ? currUnjitteredClip.w : 1e-6;
    float prevW = abs(prevUnjitteredClip.w) > 1e-6 ? prevUnjitteredClip.w : 1e-6;
    vec2 currNdc = currUnjitteredClip.xy / currW;
    vec2 prevNdc = prevUnjitteredClip.xy / prevW;
    vec2 currUV = vec2(currNdc.x, -currNdc.y) * 0.5 + 0.5;
    vec2 prevUV = vec2(prevNdc.x, -prevNdc.y) * 0.5 + 0.5;

    float packedMatSky = float(materialId) + float(skyLightRaw & 0xFu) * (1.0 / 16.0);

    float emissionStrength = float(emissionLevel) / 15.0;
    if (materialId == MAT_EMISSIVE && emissionLevel == 0u) {
        emissionStrength = 1.0;
    }
    vec3 emissiveColor = vec3(0.0);
    if (emissionStrength > 0.0) {
        vec3 albedoLin = pow(max(albedo.rgb, vec3(0.0)), vec3(2.2));
        float albedoLuma = dot(albedoLin, vec3(0.2126, 0.7152, 0.0722));
        emissiveColor = albedoLin * (emissionStrength * (0.70 + 1.15 * albedoLuma) * 1.90);
    }

    gAlbedo = vec4(albedo.rgb, albedo.a * fadeFactor);
    gNormalMat = vec4(normal, packedMatSky);
    gMotion = currUV - prevUV;
    gEmissive = vec4(emissiveColor, emissionStrength);
}
