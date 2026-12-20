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

const vec3 POSITION_INV = vec3(1.0 / 2048.0);

vec3 getVertexPosition() {
    const int encOffset = SectionOffsets[gl_InstanceIndex >> 2][gl_InstanceIndex & 3];
    const vec3 baseOffset = bitfieldExtract(ivec3(encOffset) >> ivec3(0, 16, 8), 0, 8);
    return fma(Position.xyz, POSITION_INV, ModelOffset + baseOffset);
}

void main() {
    const vec3 pos = getVertexPosition();
    gl_Position = ShadowVP * vec4(pos, 1.0);
}
