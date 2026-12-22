#version 460
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/terrain_vertex.glsl"

layout (binding = 0) uniform UB0 {
    mat4 ShadowVP;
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

layout (location = 0) out vec2 texCoord0;
layout (location = 1) out vec4 vertexColor;
layout (location = 2) out flat uint materialAttr;

void main() {
    const vec3 pos = getTerrainVertexPosition(
        Position.xyz,
        SectionOffsets[gl_InstanceIndex >> 2][gl_InstanceIndex & 3],
        ModelOffset
    );
    gl_Position = ShadowVP * vec4(pos, 1.0);
    texCoord0 = vec2(UV0) * HYBRID_UV_INV;
    vertexColor = unpackUnorm4x8(PackedColor);
    materialAttr = (PackedAttr >> 24) & 0xFFu;
}
