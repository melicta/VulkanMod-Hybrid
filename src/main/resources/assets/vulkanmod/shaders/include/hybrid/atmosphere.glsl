#ifndef HYBRID_ATMOSPHERE_GLSL
#define HYBRID_ATMOSPHERE_GLSL

const mat2 HYBRID_CAUSTIC_ROT = mat2(-0.73736888, 0.67549029, -0.67549029, -0.73736888);

vec3 getDimBackdrop(int dimMode, vec3 envFogLin) {
    if (dimMode == 1) {
        return max(envFogLin * 1.15, vec3(0.085, 0.018, 0.012));
    }
    if (dimMode == 2) {
        return max(envFogLin * 0.85, vec3(0.018, 0.012, 0.032));
    }
    return vec3(0.0);
}

vec3 evalOverworldSkyColor(vec3 rayDir, vec3 sunDir, vec3 sunColor, float rawElev, float sunIntensity) {
    float dayFactor = clamp((rawElev + 0.08) * 2.5, 0.0, 1.0);

    vec3 horizon = mix(vec3(0.03, 0.045, 0.11), vec3(0.55, 0.72, 0.94), dayFactor);
    vec3 zenith = mix(vec3(0.012, 0.02, 0.065), vec3(0.18, 0.42, 0.88), dayFactor);
    float upMask = clamp(rayDir.y, 0.0, 1.0);
    vec3 procSky = mix(horizon, zenith, pow(upMask, 0.58));

    // Blend subtle sunset warm horizon band when sun is near horizon
    float twilight = clamp(1.0 - abs(rawElev) * 4.0, 0.0, 1.0);
    float sunAlign = max(dot(rayDir, sunDir), 0.0);
    procSky += vec3(0.85, 0.38, 0.14) * (twilight * pow(sunAlign, 4.0) * pow(1.0 - upMask, 2.5) * 0.65);

    // Sun Mie glow & solar disc (or subtle procedural moon disc at night)
    if (rawElev > -0.05) {
        float sunGlow = pow(sunAlign, 48.0) * 0.45 + pow(sunAlign, 512.0) * 14.0;
        procSky += sunColor * (sunIntensity * sunGlow * 0.35);
    } else if (rawElev < -0.02) {
        float moonDisc = smoothstep(0.9991, 0.9996, sunAlign) * 1.35 + pow(sunAlign, 96.0) * 0.14;
        procSky += sunColor * (sunIntensity * moonDisc);
    }
    return procSky;
}

vec2 causticHash22(ivec2 p) {
    uvec2 q = uvec2(p) * uvec2(1597334673u, 3812015801u);
    q = (q.x ^ q.y) * uvec2(1597334673u, 3812015801u);
    return vec2(q & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float voronoiCaustic(vec2 p, float t) {
    ivec2 n = ivec2(floor(p));
    vec2 f = p - vec2(n);
    float md = 1.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 g = ivec2(i, j);
            vec2 h = causticHash22(n + g);
            vec2 o = 0.5 + 0.42 * sin(t * 1.15 + 6.2831853 * h);
            vec2 r = vec2(g) + o - f;
            md = min(md, dot(r, r));
        }
    }
    return sqrt(md);
}

float evalSurfaceCaustics(vec2 p, float t) {
    float d1 = voronoiCaustic(p * 0.42 + vec2(t * 0.12, -t * 0.08), t);
    float d2 = voronoiCaustic(HYBRID_CAUSTIC_ROT * p * 0.58 + vec2(-t * 0.09, t * 0.14), t * 1.15 + 3.1);
    float w1 = pow(clamp(d1 * 1.35, 0.0, 1.0), 3.6);
    float w2 = pow(clamp(d2 * 1.35, 0.0, 1.0), 3.6);
    return clamp((w1 + w2) * 0.72, 0.0, 1.8);
}

#endif
