#version 450

const vec4 POSITIONS[3] = vec4[](
    vec4(-1.0, -1.0, 0.0, 1.0),
    vec4( 3.0, -1.0, 0.0, 1.0),
    vec4(-1.0,  3.0, 0.0, 1.0)
);

// Matches VulkanMod's negative-height viewport: ndc.y=-1 -> bottom (uv.y=1), ndc.y=+1 -> top (uv.y=0)
const vec2 UVS[3] = vec2[](
    vec2(0.0,  1.0),
    vec2(2.0,  1.0),
    vec2(0.0, -1.0)
);

layout (location = 0) out vec2 outUV;

void main() {
    outUV = UVS[gl_VertexIndex];
    gl_Position = POSITIONS[gl_VertexIndex];
}
