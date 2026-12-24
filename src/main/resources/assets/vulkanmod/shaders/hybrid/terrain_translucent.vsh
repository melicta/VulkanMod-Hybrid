#version 460
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/terrain_vertex.glsl"

layout (binding = 0) uniform TranslucentUB {
    mat4 MVP;
    mat4 ShadowVP;
    mat4 InvCurrMVP;
    vec4 SunColorAndElev;
    vec4 TranslucentSunDir4;    // xyz = sunDir, w = isUnderwater
    vec4 TranslucentCamTime4;   // xyz = mod1024 camPos, w = timeSec
    vec4 TranslucentRenderSize4;// xy = renderSize, z = hasColoredShadow, w = eyeSkyLight
    vec4 VoxelCamOffset;
    vec4 VoxelOriginMod;
    vec4 LightGridCamOffset;
    vec4 LightGridOriginInfo;
    mat4 ModelViewMat;
    vec4 TranslucentEnvFog4;    // rgb = envFogColor (sRGB), w = nightVisionScale
    vec4 TranslucentEnvMeta4;   // x = dimMode (0=OW,1=Nether,2=End), y = fogMode, z = hasSkyLight, w = renderDistBlocks
    vec4 TranslucentBlockFog4;  // xyz = blockFogAnchor, w = calibration (0 when inactive)
    vec4 TranslucentTlasOffset4;// xyz = tlasCamOffset, w = float(rtFlags)
    vec4 TranslucentRainRipple4;// x = rainLevel, y = rippleGridActive
    mat4 CloudShadowVP;
    vec4 CloudShadowBounds;
};

layout (binding = 2) uniform SectionData {
    ivec4 SectionOffsets[128];
    vec4 SectionFadeFactors[128];
};

layout (push_constant) uniform pushConstant {
    vec3 ModelOffset;
};

layout (location = 0) in ivec4 Position;
layout (location = 1) in uvec2 UV0;
layout (location = 2) in uint PackedColor;
layout (location = 3) in uint PackedAttr;

layout (location = 0) out vec4 vertexColor;
layout (location = 1) out vec2 texCoord0;
layout (location = 2) out vec3 worldNormal;
layout (location = 3) out vec3 camRelPos;
layout (location = 4) out flat uint materialAttr;
layout (location = 5) out float skyLightNorm;
layout (location = 6) out flat float fadeFactor;

void main() {
    const vec3 pos = getTerrainVertexPosition(
        Position.xyz,
        SectionOffsets[gl_InstanceIndex >> 2][gl_InstanceIndex & 3],
        ModelOffset
    );
    gl_Position = MVP * vec4(pos, 1.0);
    camRelPos = pos;

    vertexColor = unpackUnorm4x8(PackedColor);
    texCoord0 = vec2(UV0) * HYBRID_UV_INV;

    vec3 decodedNormal = unpackSnorm4x8(PackedAttr).xyz;
    float normalLen = length(decodedNormal);
    worldNormal = normalLen > 0.001 ? (decodedNormal / normalLen) : vec3(0.0, 1.0, 0.0);

    materialAttr = (PackedAttr >> 24) & 0xFFu;
    skyLightNorm = unpackTerrainSkyLight(Position.a);
    fadeFactor = SectionFadeFactors[gl_InstanceIndex >> 2][gl_InstanceIndex & 3];
}
