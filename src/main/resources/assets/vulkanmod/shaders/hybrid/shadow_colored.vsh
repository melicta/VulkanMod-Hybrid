#version 460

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

const float UV_INV = 1.0 / 32768.0;
const vec3 POSITION_INV = vec3(1.0 / 2048.0);

vec3 getVertexPosition() {
    const int encOffset = SectionOffsets[gl_InstanceIndex >> 2][gl_InstanceIndex & 3];
    const vec3 baseOffset = bitfieldExtract(ivec3(encOffset) >> ivec3(0, 16, 8), 0, 8);
    return fma(Position.xyz, POSITION_INV, ModelOffset + baseOffset);
}

void main() {
    const vec3 pos = getVertexPosition();
    gl_Position = ShadowVP * vec4(pos, 1.0);
    texCoord0 = vec2(UV0) * UV_INV;
    vertexColor = unpackUnorm4x8(PackedColor);
    materialAttr = (PackedAttr >> 24) & 0xFFu;
}
