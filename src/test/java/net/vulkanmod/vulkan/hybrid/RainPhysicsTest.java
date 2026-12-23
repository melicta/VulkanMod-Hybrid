package net.vulkanmod.vulkan.hybrid;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RainPhysicsTest {

    @Test
    void terminalVelocityFollowsAtlasGunnKinzerBoundsAndMonotonicity() {
        float prev = 0.0f;
        for (float d = RainPhysicsModel.DIAM_MIN_MM; d <= RainPhysicsModel.DIAM_MAX_MM + 1e-4f; d += 0.25f) {
            float vt = RainPhysicsModel.terminalVelocity(d);
            assertTrue(vt >= 1.8f && vt <= 9.4f, "vt out of physical bounds for d=" + d + ": " + vt);
            assertTrue(vt >= prev, "vt must be non-decreasing with drop diameter");
            prev = vt;
        }
        // ~1 mm drop falls ~4.0 m/s; ~3 mm drop falls ~7.95 m/s; ~4.6 mm approaches ~9 m/s.
        assertEquals(4.0f, RainPhysicsModel.terminalVelocity(1.0f), 0.35f);
        assertEquals(7.95f, RainPhysicsModel.terminalVelocity(3.0f), 0.25f);
        assertTrue(RainPhysicsModel.terminalVelocity(10.0f) <= 9.4f);
    }

    @Test
    void marshallPalmerDistributionShiftsToLargerDropsInStorm() {
        float normalRate = RainPhysicsModel.rainRateMmHr(0.65f, 0.0f);
        float heavyRate = RainPhysicsModel.rainRateMmHr(1.0f, 0.0f);
        float stormRate = RainPhysicsModel.rainRateMmHr(1.0f, 1.0f);

        assertTrue(normalRate < heavyRate && heavyRate < stormRate);

        float lamNormal = RainPhysicsModel.marshallPalmerLambda(normalRate);
        float lamHeavy = RainPhysicsModel.marshallPalmerLambda(heavyRate);
        float lamStorm = RainPhysicsModel.marshallPalmerLambda(stormRate);

        assertTrue(lamNormal > lamHeavy && lamHeavy > lamStorm,
                "Higher rain rate must reduce Marshall-Palmer slope lambda");
        assertTrue(RainPhysicsModel.medianDiameterMm(lamStorm) > RainPhysicsModel.medianDiameterMm(lamNormal),
                "Storm median drop diameter must exceed normal rain median drop diameter");
    }

    @Test
    void largerDropsHaveGreaterInertiaRelaxationTime() {
        float tauSmall = RainPhysicsModel.relaxationTime(0.6f);
        float tauMed = RainPhysicsModel.relaxationTime(1.8f);
        float tauLarge = RainPhysicsModel.relaxationTime(4.0f);
        assertTrue(tauSmall < tauMed && tauMed < tauLarge);
    }

    @Test
    void stormIncreasesHorizontalWindSlantAndCoherenceWithoutBoostingVerticalSpeed() {
        float normalWind = RainPhysicsModel.baseWindSpeed(0.65f, 0.0f);
        float stormWind = RainPhysicsModel.baseWindSpeed(1.0f, 1.0f);
        assertTrue(stormWind > normalWind * 3.5f,
                "Storm horizontal wind must dramatically exceed normal rain breeze");

        float vtRef = RainPhysicsModel.terminalVelocity(2.0f);
        double normalSlantDeg = Math.toDegrees(Math.atan2(normalWind, vtRef));
        double stormSlantDeg = Math.toDegrees(Math.atan2(stormWind, vtRef));
        assertTrue(normalSlantDeg < 22.0, "Normal rain should fall mostly vertically: " + normalSlantDeg);
        assertTrue(stormSlantDeg > 42.0 && stormSlantDeg < 68.0, "Storm rain should show strong wind slant: " + stormSlantDeg);

        assertTrue(RainPhysicsModel.windCoherence(1.0f, 1.0f) > RainPhysicsModel.windCoherence(0.65f, 0.0f));
        assertTrue(RainPhysicsModel.gustStrength(1.0f, 1.0f) > RainPhysicsModel.gustStrength(0.65f, 0.0f));
    }

    @Test
    void activeParticleCountScalesCleanlyWithWeatherAndDensity() {
        int maxPool = RainPhysicsModel.MAX_RAIN_PARTICLES;
        assertEquals(0, RainPhysicsModel.activeParticleCount(0.0f, 0.0f, 1.0f, maxPool));

        int normal = RainPhysicsModel.activeParticleCount(0.65f, 0.0f, 1.0f, maxPool);
        int heavy = RainPhysicsModel.activeParticleCount(1.0f, 0.0f, 1.0f, maxPool);
        int storm = RainPhysicsModel.activeParticleCount(1.0f, 1.0f, 1.0f, maxPool);

        assertTrue(normal > 0 && normal < heavy && heavy < storm);
        assertTrue(storm <= maxPool);

        int halfDensity = RainPhysicsModel.activeParticleCount(0.65f, 0.0f, 0.5f, maxPool);
        assertTrue(halfDensity < normal);
    }
}
