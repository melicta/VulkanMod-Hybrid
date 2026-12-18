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

layout (location = 0) in vec2 texCoord0;

void main() {
    if (AlphaCutout <= 0.001) {
        return;
    }
    // Sample crisp LOD 0 cutout alpha so all 16x16 leaf canopy holes cast dappled sunlight.
    float alpha = textureLod(Sampler0, texCoord0, 0.0).a;
    if (alpha < AlphaCutout) {
        discard;
    }
}
