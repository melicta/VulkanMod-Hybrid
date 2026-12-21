#version 450

layout(std140, binding = 0) uniform ShadowVP {
    mat4 uShadowVP;
};

struct ProxyBox {
    vec4 minCamRel;
    vec4 maxCamRel;
};

layout(std430, binding = 1) readonly buffer ShadowProxiesBuf {
    ProxyBox proxies[];
};

// Unit cube [0,1]^3 with 12 triangles (36 vertices), outward CCW winding.
const vec3 CUBE_CORNERS[36] = vec3[36](
    // -Z face (normal 0, 0, -1)
    vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0),
    vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(1.0, 1.0, 0.0),
    // +Z face (normal 0, 0, +1)
    vec3(0.0, 0.0, 1.0), vec3(1.0, 0.0, 1.0), vec3(1.0, 1.0, 1.0),
    vec3(0.0, 0.0, 1.0), vec3(1.0, 1.0, 1.0), vec3(0.0, 1.0, 1.0),
    // -X face (normal -1, 0, 0)
    vec3(0.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 1.0),
    vec3(0.0, 0.0, 0.0), vec3(0.0, 1.0, 1.0), vec3(0.0, 1.0, 0.0),
    // +X face (normal +1, 0, 0)
    vec3(1.0, 0.0, 1.0), vec3(1.0, 0.0, 0.0), vec3(1.0, 1.0, 0.0),
    vec3(1.0, 0.0, 1.0), vec3(1.0, 1.0, 0.0), vec3(1.0, 1.0, 1.0),
    // -Y face (normal 0, -1, 0)
    vec3(0.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0), vec3(1.0, 0.0, 1.0),
    vec3(0.0, 0.0, 0.0), vec3(1.0, 0.0, 1.0), vec3(0.0, 0.0, 1.0),
    // +Y face (normal 0, +1, 0)
    vec3(0.0, 1.0, 1.0), vec3(1.0, 1.0, 1.0), vec3(1.0, 1.0, 0.0),
    vec3(0.0, 1.0, 1.0), vec3(1.0, 1.0, 0.0), vec3(0.0, 1.0, 0.0)
);

void main() {
    ProxyBox box = proxies[gl_InstanceIndex];
    vec3 corner = CUBE_CORNERS[gl_VertexIndex];
    vec3 pos = mix(box.minCamRel.xyz, box.maxCamRel.xyz, corner);
    gl_Position = uShadowVP * vec4(pos, 1.0);
}
