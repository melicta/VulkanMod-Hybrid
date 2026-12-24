#ifndef HYBRID_COMMON_GLSL
#define HYBRID_COMMON_GLSL

uint hashUint(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float nextRand(inout uint state) {
    state = hashUint(state);
    return float(state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float ignHash(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float phaseHG(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g2) / (4.0 * 3.14159265 * denom * sqrt(denom));
}

float sanitizeFloat(float v) {
    return (isnan(v) || isinf(v)) ? 0.0 : v;
}

float sanitizeFloatMax(float v, float maxVal) {
    return (isnan(v) || isinf(v)) ? 0.0 : clamp(v, 0.0, maxVal);
}

vec3 sanitizeRgb(vec3 v, float maxVal) {
    return vec3(
        sanitizeFloatMax(v.r, maxVal),
        sanitizeFloatMax(v.g, maxVal),
        sanitizeFloatMax(v.b, maxVal)
    );
}

vec3 reconstructCamRelPos(mat4 invCurrMVP, vec2 uv, float depth) {
    vec4 clip = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    vec4 worldH = invCurrMVP * clip;
    return (abs(worldH.w) > 1e-6) ? (worldH.xyz / worldH.w) : vec3(0.0);
}

// Extracts the exact view-bobbed camera eye position in camRel space from invCurrMVP.
// Since P * (0,0,0,1)^T = (0,0,P[3][2],0)^T for any perspective matrix P,
// invCurrMVP * (0,0,1,0)^T = invCurrMVP[2] is proportional to (eyeCamRel, 1).
vec3 extractEyeCamRel(mat4 invCurrMVP) {
    vec4 eyeH = invCurrMVP[2];
    return (abs(eyeH.w) > 1e-6) ? (eyeH.xyz / eyeH.w) : vec3(0.0);
}

// Reconstructs a normalized world-space sky ray safely under an infinite far plane.
// Uses z=0.0 and z=0.5 (never z=1.0, where w == 0 produces NaN).
vec3 reconstructSkyRay(mat4 invCurrMVP, vec2 uv) {
    vec2 ndcXY = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 nearH = invCurrMVP * vec4(ndcXY, 0.0, 1.0);
    vec4 midH = invCurrMVP * vec4(ndcXY, 0.5, 1.0);
    vec3 nearP = nearH.xyz / (abs(nearH.w) > 1e-6 ? nearH.w : 1.0);
    vec3 midP = midH.xyz / (abs(midH.w) > 1e-6 ? midH.w : 1.0);
    vec3 rawRay = midP - nearP;
    float rawRayLen = length(rawRay);
    return (rawRayLen > 1e-6) ? (rawRay / rawRayLen) : vec3(0.0, 1.0, 0.0);
}

uint unpackMatId(float nmAlpha) {
    return uint(floor(nmAlpha + 0.001));
}

float unpackSkyLight(float nmAlpha) {
    return fract(nmAlpha) * (16.0 / 15.0);
}

vec3 agxDefaultContrastApprox(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

vec3 agxTonemap(vec3 val) {
    const mat3 agx_mat = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116
    );
    const float min_ev = -12.4739311883324;
    const float max_ev = 4.02606881166759;

    val = agx_mat * max(val, vec3(1e-6));
    val = clamp(log2(val), min_ev, max_ev);
    val = (val - min_ev) / (max_ev - min_ev);
    val = agxDefaultContrastApprox(val);
    val = agx_mat_inv * val;
    return clamp(val, 0.0, 1.0);
}

vec3 agxTonemapScenic(vec3 hdr, bool isOverworld, bool hasSky) {
    vec3 safeHdr = max(hdr, vec3(0.0));
    // Subtle Photon-inspired Purkinje rod-vision shift in very dark moonlit Overworld exteriors.
    // Preserves warm blocklight colors (torches/lava/lanterns where R >> B).
    if (isOverworld && hasSky) {
        float lum = dot(safeHdr, vec3(0.2126, 0.7152, 0.0722));
        float warmProtect = clamp((safeHdr.r - safeHdr.b) / max(safeHdr.r + 1e-4, 0.02), 0.0, 1.0);
        float rodWeight = exp(-lum * 45.0) * (1.0 - smoothstep(0.02, 0.08, lum)) * (1.0 - warmProtect * 0.85) * 0.28;
        vec3 rodColor = vec3(lum) * (vec3(0.72, 0.84, 1.0) * 1.15);
        safeHdr = mix(safeHdr, rodColor, rodWeight);
    }

    vec3 col = agxTonemap(safeHdr);

    // Gentle Punchy-Lite look: smooth S-curve with mid-grey slope ~1.04 (zero shadow/highlight clipping)
    vec3 sCurve = col * col * (3.0 - 2.0 * col);
    col = mix(col, sCurve, 0.08);

    // Selective saturation crispness for cerulean skies (+8%) and warm sunsets (+6%)
    float outLum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float skyMask = clamp((col.b - col.r) * 2.5, 0.0, 1.0);
    float warmMask = clamp((col.r - col.b) * 2.0 * smoothstep(0.05, 0.5, col.g), 0.0, 1.0);
    float satBoost = 1.0 + 0.08 * skyMask + 0.06 * warmMask;
    col = mix(vec3(outLum), col, satBoost);

    return clamp(col, 0.0, 1.0);
}

#endif
