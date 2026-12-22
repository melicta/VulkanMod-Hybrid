#ifndef HYBRID_TERRAIN_VERTEX_GLSL
#define HYBRID_TERRAIN_VERTEX_GLSL

const float HYBRID_UV_INV = 1.0 / 32768.0;
const vec3 POSITION_INV = vec3(1.0 / 2048.0);

vec3 getTerrainVertexPosition(ivec3 pos, int encOffset, vec3 modelOffset) {
    const vec3 baseOffset = vec3(bitfieldExtract(ivec3(encOffset) >> ivec3(0, 16, 8), 0, 8));
    return fma(vec3(pos), POSITION_INV, modelOffset + baseOffset);
}

float unpackTerrainSkyLight(int positionW) {
    return clamp(float((uint(positionW) >> 8) & 0xFFu) * (1.0 / 240.0), 0.0, 1.0);
}

#endif
