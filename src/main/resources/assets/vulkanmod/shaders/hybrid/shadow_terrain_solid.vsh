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

void main() {
    const vec3 pos = getTerrainVertexPosition(
        Position.xyz,
        SectionOffsets[gl_InstanceIndex >> 2][gl_InstanceIndex & 3],
        ModelOffset
    );
    gl_Position = ShadowVP * vec4(pos, 1.0);
}
