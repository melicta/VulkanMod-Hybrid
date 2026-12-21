#version 450

layout (binding = 0, std430) readonly buffer TonemapParams {
    ivec4 displayAndRenderSize; // xy = displaySize, zw = renderSize
    vec4 exposureParams;        // x = sunElevation, y = instantReset, z = fallbackExposure, w = emaAlpha
    ivec4 swapchainFlags;       // x = isSrgbSwapchain
} params;

layout (binding = 1) uniform sampler2D InUpscaledHdr;
layout (binding = 2) uniform sampler2D InBloom;
layout (binding = 3, std430) readonly buffer ExposureState {
    vec4 state;
} exposureIn;

layout (location = 0) in vec2 inUV;
layout (location = 0) out vec4 fragColor;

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

void main() {
    vec3 hdr = texture(InUpscaledHdr, inUV).rgb;
    hdr = vec3(
        isnan(hdr.r) || isinf(hdr.r) ? 0.0 : clamp(hdr.r, 0.0, 60000.0),
        isnan(hdr.g) || isinf(hdr.g) ? 0.0 : clamp(hdr.g, 0.0, 60000.0),
        isnan(hdr.b) || isinf(hdr.b) ? 0.0 : clamp(hdr.b, 0.0, 60000.0)
    );

    vec3 bloom = texture(InBloom, inUV).rgb;
    bloom = vec3(
        isnan(bloom.r) || isinf(bloom.r) ? 0.0 : max(bloom.r, 0.0),
        isnan(bloom.g) || isinf(bloom.g) ? 0.0 : max(bloom.g, 0.0),
        isnan(bloom.b) || isinf(bloom.b) ? 0.0 : max(bloom.b, 0.0)
    );
    hdr += bloom * 0.11;

    float rawExposure = exposureIn.state.x;
    float exposure = (exposureIn.state.z > 0.5 && !isnan(rawExposure) && !isinf(rawExposure))
            ? clamp(rawExposure, 0.75, 2.35)
            : params.exposureParams.z;
    hdr *= exposure * 1.15;
    vec3 srgb = agxTonemap(hdr);
    if (params.swapchainFlags.x != 0) {
        srgb = pow(max(srgb, vec3(0.0)), vec3(2.2));
    }
    fragColor = vec4(srgb, 1.0);
}
