#version 460

layout (binding = 3) uniform sampler2D Sampler0;
layout (binding = 4) uniform sampler2D OpaqueShadowMap;

layout (location = 0) in vec2 texCoord0;
layout (location = 1) in vec4 vertexColor;
layout (location = 2) in flat uint materialAttr;

layout (location = 0) out vec4 outColor;

const uint MAT_STAINED_GLASS = 6u;
const uint MAT_SLIME = 9u;
const uint MAT_HONEY = 10u;

void main() {
    uint matId = materialAttr & 0xFu;
    if (matId != MAT_STAINED_GLASS && matId != MAT_SLIME && matId != MAT_HONEY) {
        discard;
    }

    float mapZ = texture(OpaqueShadowMap, gl_FragCoord.xy * (1.0 / 1024.0)).r;
    if (gl_FragCoord.z > mapZ + 0.00065) {
        discard;
    }

    vec4 tex = texture(Sampler0, texCoord0) * vertexColor;
    if (tex.a < 0.02) {
        discard;
    }

    vec3 tintLin = pow(max(tex.rgb, vec3(0.0)), vec3(2.2));
    float strength = (matId == MAT_STAINED_GLASS) ? clamp(tex.a * 1.15, 0.28, 0.90) : clamp(tex.a * 0.95, 0.35, 0.72);
    vec3 transmittance = mix(vec3(1.0), tintLin, strength);
    outColor = vec4(transmittance, 1.0);
}
