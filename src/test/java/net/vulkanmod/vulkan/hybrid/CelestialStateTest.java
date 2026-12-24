package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.hybrid.atmosphere.CelestialState;
import org.joml.Vector3f;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CelestialStateTest {

    private static void assertFinite(Vector3f v, String label) {
        assertTrue(Float.isFinite(v.x) && Float.isFinite(v.y) && Float.isFinite(v.z),
                label + " must be finite, got " + v);
    }

    private static void assertUnit(Vector3f v, String label) {
        assertFinite(v, label);
        assertEquals(1.0f, v.length(), 1e-4f, label + " must be unit length, got " + v.length());
    }

    @Test
    void sunElevationCrossesZeroSmoothlyAtSunriseAndSunset() {
        CelestialState state = new CelestialState();

        // Sunrise: dayTime = 0 -> rawY = 0, rawX = +1
        state.updateMath(0.0, 0, 0.0f, 0.0f, 1.8f);
        assertEquals(0.0f, state.getSunElevation(), 1e-4f);
        assertEquals(0.0f, state.getVisualSunDir().y, 1e-4f);
        assertTrue(state.getVisualSunDir().x > 0.9f);
        assertUnit(state.getVisualSunDir(), "visualSunDir@0");

        // Just before and after sunrise cross zero smoothly
        state.updateMath(23900.0, 0, 0.0f, 0.0f, 1.8f);
        float beforeSunrise = state.getSunElevation();
        state.updateMath(100.0, 0, 0.0f, 0.0f, 1.8f);
        float afterSunrise = state.getSunElevation();
        assertTrue(beforeSunrise < 0.0f && afterSunrise > 0.0f,
                "Sun must cross 0 upward at sunrise: before=" + beforeSunrise + " after=" + afterSunrise);

        // Noon: dayTime = 6000 -> highest positive elevation
        state.updateMath(6000.0, 0, 0.0f, 0.0f, 1.8f);
        assertTrue(state.getSunElevation() > 0.95f);
        assertFalse(state.isMoonActive());

        // Sunset: dayTime = 12000 -> rawY = 0, rawX = -1
        state.updateMath(12000.0, 0, 0.0f, 0.0f, 1.8f);
        assertEquals(0.0f, state.getSunElevation(), 1e-4f);
        assertTrue(state.getVisualSunDir().x < -0.9f);

        state.updateMath(11900.0, 0, 0.0f, 0.0f, 1.8f);
        float beforeSunset = state.getSunElevation();
        state.updateMath(12100.0, 0, 0.0f, 0.0f, 1.8f);
        float afterSunset = state.getSunElevation();
        assertTrue(beforeSunset > 0.0f && afterSunset < 0.0f,
                "Sun must cross 0 downward at sunset: before=" + beforeSunset + " after=" + afterSunset);

        // Midnight: dayTime = 18000 -> lowest negative elevation
        state.updateMath(18000.0, 0, 0.0f, 0.0f, 1.8f);
        assertTrue(state.getSunElevation() < -0.95f);
        assertTrue(state.isMoonActive());
    }

    @Test
    void shadowLightDirectionAlwaysStaysAboveMinElevation() {
        CelestialState state = new CelestialState();
        for (int t = 0; t < 24000; t += 250) {
            state.updateMath(t, (t / 3000) & 7, 0.0f, 0.0f, 1.8f);
            assertUnit(state.getShadowLightDir(), "shadowLightDir@" + t);
            assertTrue(state.getShadowLightDir().y >= 0.14f - 1e-5f,
                    "shadowLightDir.y fell below 0.14 at dayTime=" + t + ": " + state.getShadowLightDir().y);
        }
    }

    @Test
    void moonPhasesMatchExpectedIlluminationAndTerminatorDirections() {
        CelestialState state = new CelestialState();
        Vector3f toCam = new Vector3f();
        Vector3f q2Dir = new Vector3f();
        Vector3f q6Dir = new Vector3f();
        Vector3f q2Right = new Vector3f();
        Vector3f q6Right = new Vector3f();

        for (int phase = 0; phase < 8; phase++) {
            state.updateMath(0.0, phase, 0.0f, 0.0f, 1.8f);
            toCam.set(state.getVisualMoonDir()).negate();
            float sunDotToCam = state.getMoonSunLightDir().dot(toCam);

            assertUnit(state.getVisualMoonDir(), "visualMoonDir phase=" + phase);
            assertUnit(state.getMoonSunLightDir(), "moonSunLightDir phase=" + phase);
            assertTrue(state.getMoonPhaseFactor() >= 0.0f && state.getMoonPhaseFactor() <= 1.0f);

            if (phase == 0) {
                assertEquals(1.0f, state.getMoonPhaseFactor(), 1e-4f, "Full moon phaseFactor");
                assertEquals(1.0f, sunDotToCam, 1e-4f, "Full moon lit from camera side");
            } else if (phase == 4) {
                assertEquals(0.0f, state.getMoonPhaseFactor(), 1e-4f, "New moon phaseFactor");
                assertEquals(-1.0f, sunDotToCam, 1e-4f, "New moon lit from behind");
            } else if (phase == 2) {
                assertEquals(0.0f, sunDotToCam, 1e-4f, "Third quarter perpendicular to view");
                q2Dir.set(state.getMoonSunLightDir());
                q2Right.set(state.getMoonRight());
                assertEquals(-1.0f, q2Dir.dot(q2Right), 1e-4f, "Third quarter lit from -moonRight");
            } else if (phase == 6) {
                assertEquals(0.0f, sunDotToCam, 1e-4f, "First quarter perpendicular to view");
                q6Dir.set(state.getMoonSunLightDir());
                q6Right.set(state.getMoonRight());
                assertEquals(1.0f, q6Dir.dot(q6Right), 1e-4f, "First quarter lit from +moonRight");
            }
        }
    }

    @Test
    void moonBasisIsOrthonormalAcrossAllTimesAndPhases() {
        CelestialState state = new CelestialState();
        Vector3f toCam = new Vector3f();

        for (int phase = 0; phase < 8; phase++) {
            for (int t = 0; t < 24000; t += 500) {
                state.updateMath(t, phase, 0.0f, 0.0f, 1.8f);
                Vector3f r = state.getMoonRight();
                Vector3f u = state.getMoonUp();
                toCam.set(state.getVisualMoonDir()).negate();

                assertUnit(r, "moonRight");
                assertUnit(u, "moonUp");
                assertUnit(toCam, "-visualMoonDir");

                assertEquals(0.0f, r.dot(u), 1e-4f, "moonRight . moonUp");
                assertEquals(0.0f, r.dot(toCam), 1e-4f, "moonRight . (-visualMoonDir)");
                assertEquals(0.0f, u.dot(toCam), 1e-4f, "moonUp . (-visualMoonDir)");
            }
        }
    }

    @Test
    void analyticTransmittanceIsFiniteAndReddensAtHorizon() {
        Vector3f noon = new Vector3f();
        Vector3f horizon = new Vector3f();
        Vector3f stormyNoon = new Vector3f();

        CelestialState.evalApproxTransmittance(0.95f, 1.0f, noon);
        CelestialState.evalApproxTransmittance(0.02f, 1.0f, horizon);
        CelestialState.evalApproxTransmittance(0.95f, 3.2f, stormyNoon);

        assertFinite(noon, "noon");
        assertFinite(horizon, "horizon");
        assertFinite(stormyNoon, "stormyNoon");

        assertTrue(noon.x > 0.0f && noon.x <= 1.0f);
        assertTrue(noon.y > 0.0f && noon.y <= 1.0f);
        assertTrue(noon.z > 0.0f && noon.z <= 1.0f);
        assertTrue(noon.z > 0.6f, "Noon blue transmission should remain high, got " + noon.z);

        assertTrue(horizon.x > 0.0f && horizon.x <= 1.0f);
        assertTrue(horizon.y > 0.0f && horizon.y <= 1.0f);
        assertTrue(horizon.z > 0.0f && horizon.z <= 1.0f);
        assertTrue(horizon.x > horizon.y && horizon.y > horizon.z,
                "Horizon transmittance must redden (r > g > b), got " + horizon);

        assertTrue(stormyNoon.x < noon.x && stormyNoon.y < noon.y && stormyNoon.z < noon.z,
                "Higher turbidity must reduce transmittance");
    }

    @Test
    void noNaNOrInfAcrossAllTimesPhasesAndWeather() {
        CelestialState state = new CelestialState();
        float[] weather = {0.0f, 0.5f, 1.0f};
        float[] scales = {1.0f, 1.8f, 3.0f, Float.NaN};

        for (float rain : weather) {
            for (float thunder : weather) {
                for (float scale : scales) {
                    for (int phase = 0; phase < 8; phase++) {
                        for (int t = 0; t < 24000; t += 1000) {
                            state.updateMath(t, phase, rain, thunder, scale);

                            assertUnit(state.getVisualSunDir(), "visualSunDir");
                            assertUnit(state.getVisualMoonDir(), "visualMoonDir");
                            assertUnit(state.getMoonRight(), "moonRight");
                            assertUnit(state.getMoonUp(), "moonUp");
                            assertUnit(state.getMoonSunLightDir(), "moonSunLightDir");
                            assertUnit(state.getShadowLightDir(), "shadowLightDir");

                            assertFinite(state.getDirectSunColor(), "directSunColor");
                            assertFinite(state.getDirectMoonColor(), "directMoonColor");
                            assertFinite(state.getShadowLightColor(), "shadowLightColor");

                            assertTrue(Float.isFinite(state.getSunElevation()));
                            assertTrue(Float.isFinite(state.getMoonElevation()));
                            assertTrue(Float.isFinite(state.getMoonPhaseAngleRad()));
                            assertTrue(Float.isFinite(state.getMoonPhaseFactor()));
                            assertTrue(Float.isFinite(state.getDirectSunIntensity()));
                            assertTrue(Float.isFinite(state.getDirectMoonIntensity()));
                            assertTrue(Float.isFinite(state.getShadowLightIntensity()));
                            assertTrue(Float.isFinite(state.getSunAngularRadiusRad()));
                            assertTrue(Float.isFinite(state.getMoonAngularRadiusRad()));
                            assertTrue(Float.isFinite(state.getMieTurbidity()));
                            assertTrue(Float.isFinite(state.getEarthshineIntensity()));
                        }
                    }
                }
            }
        }
    }

    @Test
    void setNoSkyZerosLightingAndKeepsValidDirections() {
        CelestialState state = new CelestialState();
        state.updateMath(6000.0, 0, 0.0f, 0.0f, 1.8f);
        state.setNoSky();

        assertEquals(-1.0f, state.getSunElevation());
        assertEquals(-1.0f, state.getMoonElevation());
        assertFalse(state.isMoonActive());
        assertEquals(0.0f, state.getDirectSunIntensity());
        assertEquals(0.0f, state.getDirectMoonIntensity());
        assertEquals(0.0f, state.getShadowLightIntensity());
        assertEquals(0.0f, state.getEarthshineIntensity());
        assertEquals(0.0f, state.getDirectSunColor().length());
        assertEquals(0.0f, state.getDirectMoonColor().length());
        assertEquals(0.0f, state.getShadowLightColor().length());
        assertUnit(state.getShadowLightDir(), "shadowLightDir@noSky");
    }
}
