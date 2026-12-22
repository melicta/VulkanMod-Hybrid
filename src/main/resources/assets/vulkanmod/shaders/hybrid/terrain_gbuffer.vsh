#version 460
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/terrain_vertex.glsl"

layout (binding = 0) uniform UB0 {
    mat4 MVP;
    mat4 CurrUnjitteredVP;
    mat4 PrevUnjitteredVP;
    vec3 CameraDelta;
    int CurrentTime;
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
layout (location = 3) out vec4 currUnjitteredClip;
layout (location = 4) out vec4 prevUnjitteredClip;
layout (location = 5) out flat uint materialAttr;
layout (location = 6) out float skyLightNorm;
layout (location = 7) out flat float fadeFactor;

void main() {
    const vec3 pos = getTerrainVertexPosition(
        Position.xyz,
        SectionOffsets[gl_InstanceIndex >> 2][gl_InstanceIndex & 3],
        ModelOffset
    );

    // Jittered clip position for Halton subpixel G-Buffer rasterization
    gl_Position = MVP * vec4(pos, 1.0);

    // Unjittered current and previous clip positions for motion vector derivation
    currUnjitteredClip = CurrUnjitteredVP * vec4(pos, 1.0);
    prevUnjitteredClip = PrevUnjitteredVP * vec4(pos + CameraDelta, 1.0);

    vertexColor = unpackUnorm4x8(PackedColor);
    texCoord0 = vec2(UV0) * HYBRID_UV_INV;

    vec3 decodedNormal = unpackSnorm4x8(PackedAttr).xyz;
    float normalLen = length(decodedNormal);
    worldNormal = normalLen > 0.001 ? (decodedNormal / normalLen) : vec3(0.0, 1.0, 0.0);

    materialAttr = (PackedAttr >> 24) & 0xFFu;
    skyLightNorm = unpackTerrainSkyLight(Position.a);
    fadeFactor = SectionFadeFactors[gl_InstanceIndex >> 2][gl_InstanceIndex & 3];
}
