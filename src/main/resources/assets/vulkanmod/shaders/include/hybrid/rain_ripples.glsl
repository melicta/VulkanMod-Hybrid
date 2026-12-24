#ifndef HYBRID_RAIN_RIPPLES_GLSL
#define HYBRID_RAIN_RIPPLES_GLSL

// Shared world-space toroidal rain impact ripple ring buffer & analytical gradient evaluator.

const uint RAIN_RIPPLE_GRID_DIM = 64u;
const uint RAIN_RIPPLE_GRID_MASK = 63u;
const float RAIN_RIPPLE_CELL_SIZE = 0.5;
const float RAIN_RIPPLE_INV_CELL = 2.0;
const uint RAIN_RIPPLE_SLOTS_PER_CELL = 2u;
const uint RAIN_RIPPLE_CELL_COUNT = 4096u;
const uint RAIN_RIPPLE_SLOT_COUNT = 8192u;
const uint RAIN_RIPPLE_FLAG_WATER = 1u << 16u;
const uint RAIN_RIPPLE_FLAG_VALID = 1u << 17u;
const uint RAIN_RIPPLE_TAG_MASK = 0x3FFu;
const float RAIN_RIPPLE_MAX_LIFE_WATER = 0.58;
const float RAIN_RIPPLE_MAX_LIFE_PUDDLE = 0.45;
const float RAIN_RIPPLE_HEIGHT_TOL = 0.75;

struct RainRippleSlot {
    uint localXZPacked; // packUnorm2x16(fract(hitMod1024XZ * 2.0))
    uint birthTimeBits; // floatBitsToUint(birthTimeSec)
    uint hitWorldYBits; // floatBitsToUint(hitWorldY)
    uint meta;          // bits 0..9: cellTag, 10..15: energy6 (0..63), 16: isWater, 17: valid, 18..21: biasX s4, 22..25: biasZ s4
};

uint rainRippleCellIndex(ivec2 cell) {
    return (uint(cell.y) & RAIN_RIPPLE_GRID_MASK) * RAIN_RIPPLE_GRID_DIM
         + (uint(cell.x) & RAIN_RIPPLE_GRID_MASK);
}

uint rainRippleCellTag(ivec2 cell) {
    return (uint(cell.x >> 6) & 31u) | ((uint(cell.y >> 6) & 31u) << 5u);
}

uint rainRipplePackMeta(ivec2 cell, float energyNorm, bool isWater, vec2 dirBias) {
    uint e = uint(clamp(round(energyNorm * 63.0), 0.0, 63.0));
    uint bx = uint(int(clamp(round(dirBias.x * 7.0), -7.0, 7.0))) & 0xFu;
    uint bz = uint(int(clamp(round(dirBias.y * 7.0), -7.0, 7.0))) & 0xFu;
    return rainRippleCellTag(cell)
         | (e << 10u)
         | (isWater ? RAIN_RIPPLE_FLAG_WATER : 0u)
         | RAIN_RIPPLE_FLAG_VALID
         | (bx << 18u)
         | (bz << 22u);
}

uint rainRipplePackMeta(ivec2 cell, float energyNorm, bool isWater) {
    return rainRipplePackMeta(cell, energyNorm, isWater, vec2(0.0));
}

float rainRippleUnpackEnergy(uint meta) {
    return float((meta >> 10u) & 63u) * (1.0 / 63.0);
}

#ifdef RAIN_RIPPLE_READ_BINDING
layout(std430, binding = RAIN_RIPPLE_READ_BINDING) readonly buffer RainRippleGridBuf {
    uint rainRippleCursor[RAIN_RIPPLE_CELL_COUNT];
    RainRippleSlot rainRippleSlots[RAIN_RIPPLE_SLOT_COUNT];
};

vec2 evalRainImpactRippleGrad(vec2 surfMod1024XZ, float surfWorldY, float timeSec, bool forWater) {
    vec2 p = surfMod1024XZ * RAIN_RIPPLE_INV_CELL;
    ivec2 baseCell = ivec2(floor(p));
    vec2 surfLocal = p - vec2(baseCell);
    float maxLife = forWater ? RAIN_RIPPLE_MAX_LIFE_WATER : RAIN_RIPPLE_MAX_LIFE_PUDDLE;
    vec2 grad = vec2(0.0);

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            ivec2 nCell = baseCell + ivec2(dx, dy);
            uint wrapIdx = rainRippleCellIndex(nCell);
            uint expectedTag = rainRippleCellTag(nCell);
            uint baseSlot = wrapIdx * RAIN_RIPPLE_SLOTS_PER_CELL;

            for (uint s = 0u; s < RAIN_RIPPLE_SLOTS_PER_CELL; s++) {
                RainRippleSlot slot = rainRippleSlots[baseSlot + s];
                if ((slot.meta & RAIN_RIPPLE_FLAG_VALID) == 0u) continue;
                if ((slot.meta & RAIN_RIPPLE_TAG_MASK) != expectedTag) continue;

                float age = timeSec - uintBitsToFloat(slot.birthTimeBits);
                if (age <= 0.0 || age >= maxLife) continue;

                float hitY = uintBitsToFloat(slot.hitWorldYBits);
                if (abs(surfWorldY - hitY) > RAIN_RIPPLE_HEIGHT_TOL) continue;

                vec2 hitLocal = vec2(float(dx), float(dy)) + unpackUnorm2x16(slot.localXZPacked);
                vec2 diffM = (surfLocal - hitLocal) * RAIN_RIPPLE_CELL_SIZE;
                float dist2 = dot(diffM, diffM);
                float maxR = forWater ? 0.46 : 0.34;
                if (dist2 >= maxR * maxR || dist2 < 1e-6) continue;

                float r = sqrt(dist2);
                float energy = 0.55 + 0.75 * rainRippleUnpackEnergy(slot.meta);
                float waveSpeed = (forWater ? 0.68 : 0.58) + 0.14 * energy;
                float lifeNorm = clamp(age / maxLife, 0.0, 1.0);
                float fade = smoothstep(0.0, 0.032, age) * (1.0 - lifeNorm) * (1.0 - lifeNorm);

                // Crisp 2-crest damped capillary ring wave (analytical dH/dr).
                float front = waveSpeed * age;
                float k = forWater ? 88.0 : 102.0; // wavelength ~6.2-7.1 cm
                float dr = r - front;
                float envW = forWater ? 0.058 : 0.046;
                float env = exp(-(dr * dr) / max(envW * envW, 1e-5));
                // Leading crest + subtle trailing harmonic ring
                float phase = dr * k;
                float dHdr = cos(phase) * env + 0.42 * cos(phase * 1.45 + 1.1) * exp(-((dr + 0.055) * (dr + 0.055)) / max(envW * envW * 1.35, 1e-5));
                // Fade very center to avoid singularity at r -> 0
                float rFade = smoothstep(0.008, 0.035, r) * (1.0 - smoothstep(maxR * 0.75, maxR, r));
                float amp = (forWater ? 0.34 : 0.28) * energy * fade * rFade;
                vec2 biasVec = vec2(
                    float(bitfieldExtract(int(slot.meta), 18, 4)),
                    float(bitfieldExtract(int(slot.meta), 22, 4))
                ) * (1.0 / 7.0);
                amp *= clamp(1.0 + 0.28 * dot(diffM / r, biasVec), 0.72, 1.28);
                grad += (diffM / r) * (dHdr * amp);
            }
        }
    }
    return clamp(grad, vec2(-1.6), vec2(1.6));
}
#endif

#endif
