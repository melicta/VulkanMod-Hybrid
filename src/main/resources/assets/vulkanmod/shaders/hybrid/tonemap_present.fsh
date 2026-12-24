#version 450
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/common.glsl"
#include "hybrid/params.glsl"

layout (binding = 0, std430) readonly buffer TonemapParams {
    HYBRID_UPSCALER_PARAMS_FIELDS
} params;

layout (binding = 1) uniform sampler2D InUpscaledHdr;
layout (binding = 2) uniform sampler2D InBloom;
layout (binding = 3, std430) readonly buffer ExposureState {
    vec4 state;
} exposureIn;

layout (location = 0) in vec2 inUV;
layout (location = 0) out vec4 fragColor;

void main() {
    vec3 hdr = sanitizeRgb(texture(InUpscaledHdr, inUV).rgb, 60000.0);

    vec3 bloom = texture(InBloom, inUV).rgb;
    bloom = vec3(
        max(sanitizeFloat(bloom.r), 0.0),
        max(sanitizeFloat(bloom.g), 0.0),
        max(sanitizeFloat(bloom.b), 0.0)
    );
    hdr += bloom * 0.13;

    float rawExposure = exposureIn.state.x;
    float exposure = (exposureIn.state.z > 0.5 && !isnan(rawExposure) && !isinf(rawExposure))
            ? clamp(rawExposure, 0.75, 2.35)
            : params.exposureParams.z;
    hdr *= exposure * 1.15;
    vec3 srgb = agxTonemapScenic(hdr, params.swapchainFlags.z == 0, params.swapchainFlags.y != 0);
    if (params.swapchainFlags.x != 0) {
        srgb = clamp(srgb, 0.0, 1.0);
        vec3 lo = srgb / 12.92;
        vec3 hi = pow((srgb + 0.055) / 1.055, vec3(2.4));
        srgb = mix(lo, hi, step(vec3(0.04045), srgb));
    }
    fragColor = vec4(srgb, 1.0);
}
