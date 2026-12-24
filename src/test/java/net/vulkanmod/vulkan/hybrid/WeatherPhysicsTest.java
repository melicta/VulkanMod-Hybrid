package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import org.joml.Vector2f;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WeatherPhysicsTest {

    private static final float EPS = 1.0e-4f;

    @Test
    void computeTargetWindUsesRainPhysicsModelAndRespectsOverride() {
        Vector2f clear = new Vector2f();
        Vector2f storm = new Vector2f();
        Vector2f overridden = new Vector2f();

        WeatherSimulationManager.computeTargetWind(12.5f, 0.0f, 0.0f, -1.0f, clear);
        WeatherSimulationManager.computeTargetWind(12.5f, 1.0f, 1.0f, -1.0f, storm);
        WeatherSimulationManager.computeTargetWind(12.5f, 1.0f, 1.0f, 15.0f, overridden);

        assertTrue(Float.isFinite(clear.x) && Float.isFinite(clear.y));
        assertTrue(Float.isFinite(storm.x) && Float.isFinite(storm.y));
        assertEquals(RainPhysicsModel.baseWindSpeed(0.0f, 0.0f), clear.length(), EPS);
        assertEquals(RainPhysicsModel.baseWindSpeed(1.0f, 1.0f), storm.length(), EPS);
        assertTrue(storm.length() > clear.length());
        assertEquals(15.0f, overridden.length(), EPS);

        Vector2f nanSafe = new Vector2f();
        WeatherSimulationManager.computeTargetWind(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, nanSafe);
        assertTrue(Float.isFinite(nanSafe.x) && Float.isFinite(nanSafe.y));
    }

    @Test
    void computeVerticalShearScalesWithWindAndCape() {
        Vector2f zero = new Vector2f();
        Vector2f lowCape = new Vector2f();
        Vector2f highCape = new Vector2f();

        WeatherSimulationManager.computeVerticalShear(0.0f, 0.0f, 0.8f, zero);
        WeatherSimulationManager.computeVerticalShear(6.0f, 2.0f, 0.0f, lowCape);
        WeatherSimulationManager.computeVerticalShear(6.0f, 2.0f, 1.0f, highCape);

        assertEquals(0.0f, zero.length(), EPS);
        assertTrue(lowCape.length() > 0.0f);
        assertTrue(highCape.length() > lowCape.length());
        assertTrue(Float.isFinite(highCape.x) && Float.isFinite(highCape.y));

        Vector2f nanSafe = new Vector2f();
        WeatherSimulationManager.computeVerticalShear(Float.NaN, Float.POSITIVE_INFINITY, Float.NaN, nanSafe);
        assertTrue(Float.isFinite(nanSafe.x) && Float.isFinite(nanSafe.y));
        assertEquals(0.0f, nanSafe.length(), EPS);
    }

    @Test
    void decayLightningIntensityDecaysExponentiallyAndSnapsToZero() {
        assertEquals(0.0f, WeatherSimulationManager.decayLightningIntensity(0.0f, 0.1f), EPS);
        assertEquals(0.0f, WeatherSimulationManager.decayLightningIntensity(-0.5f, 0.1f), EPS);
        assertEquals(0.0f, WeatherSimulationManager.decayLightningIntensity(Float.NaN, 0.1f), EPS);
        assertEquals(1.0f, WeatherSimulationManager.decayLightningIntensity(2.5f, 0.0f), EPS);

        float afterOneTau = WeatherSimulationManager.decayLightningIntensity(1.0f, 0.28f);
        assertEquals((float) Math.exp(-1.0), afterOneTau, 1.0e-3f);

        float snapped = WeatherSimulationManager.decayLightningIntensity(0.008f, 0.28f);
        assertEquals(0.0f, snapped, 0.0f);
    }

    @Test
    void wrapToroidalShiftWrapsAcrossDomainAndGuardsInvalidInputs() {
        float texel = WeatherSimulationManager.WEATHER_DOMAIN_M / WeatherSimulationManager.WEATHER_DIM;

        assertEquals(0.0f, WeatherSimulationManager.wrapToroidalShift(0.0, texel), EPS);
        assertEquals(1.0f, WeatherSimulationManager.wrapToroidalShift(texel, texel), EPS);
        assertEquals(-1.0f, WeatherSimulationManager.wrapToroidalShift(-texel, texel), EPS);
        assertEquals(0.0f, WeatherSimulationManager.wrapToroidalShift(WeatherSimulationManager.WEATHER_DOMAIN_M, texel), EPS);
        assertEquals(1.0f, WeatherSimulationManager.wrapToroidalShift(WeatherSimulationManager.WEATHER_DOMAIN_M + texel, texel), EPS);
        assertEquals(-127.0f, WeatherSimulationManager.wrapToroidalShift(WeatherSimulationManager.WEATHER_DOMAIN_M * 0.5 + texel, texel), EPS);

        assertEquals(0.0f, WeatherSimulationManager.wrapToroidalShift(Double.NaN, texel), 0.0f);
        assertEquals(0.0f, WeatherSimulationManager.wrapToroidalShift(Double.POSITIVE_INFINITY, texel), 0.0f);
        assertEquals(0.0f, WeatherSimulationManager.wrapToroidalShift(32.0, 0.0f), 0.0f);
        assertEquals(0.0f, WeatherSimulationManager.wrapToroidalShift(32.0, -32.0f), 0.0f);
    }

    @Test
    void estimateMeanCoverageMonotonicWithWeatherBiasAndOverride() {
        float clear = WeatherSimulationManager.estimateMeanCoverage(0.0f, 0.0f, 0.0f, -1.0f);
        float rain = WeatherSimulationManager.estimateMeanCoverage(1.0f, 0.0f, 0.0f, -1.0f);
        float thunder = WeatherSimulationManager.estimateMeanCoverage(1.0f, 1.0f, 0.0f, -1.0f);

        assertTrue(clear > 0.0f && clear < rain);
        assertTrue(rain < thunder && thunder <= 1.0f);

        assertEquals(1.0f, WeatherSimulationManager.estimateMeanCoverage(1.0f, 1.0f, 0.5f, -1.0f), EPS);
        assertEquals(0.0f, WeatherSimulationManager.estimateMeanCoverage(0.0f, 0.0f, -1.0f, -1.0f), EPS);
        assertEquals(0.72f, WeatherSimulationManager.estimateMeanCoverage(0.0f, 0.0f, -0.5f, 0.72f), EPS);
        assertEquals(1.0f, WeatherSimulationManager.estimateMeanCoverage(0.0f, 0.0f, 0.0f, 1.5f), EPS);

        float nanCov = WeatherSimulationManager.estimateMeanCoverage(Float.NaN, Float.NaN, Float.NaN, Float.NaN);
        assertTrue(Float.isFinite(nanCov) && nanCov >= 0.0f && nanCov <= 1.0f);
    }

    @Test
    void evaluatePhotonWeatherClearSkyHasPureScatteringAndBrokenCumulus() {
        WeatherSimulationManager.CloudsParams out = new WeatherSimulationManager.CloudsParams();
        WeatherSimulationManager.evaluatePhotonWeather(
                100.0, 0L, 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, false, -1.0f, -1.0f, out
        );

        assertEquals(out.l0Extinction, out.l0Scattering, EPS);
        assertTrue(out.l0CovMax >= 0.15f && out.l0CovMax <= 0.70f,
                () -> "Expected clear l0CovMax in [0.15, 0.70], got " + out.l0CovMax);
        assertTrue(out.l0Detail0 > 0.1f,
                () -> "Expected clear l0Detail0 > 0.1, got " + out.l0Detail0);
    }

    @Test
    void evaluatePhotonWeatherRainDarkensAndFormsStratusOvercast() {
        WeatherSimulationManager.CloudsParams out = new WeatherSimulationManager.CloudsParams();
        WeatherSimulationManager.evaluatePhotonWeather(
                100.0, 0L, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f, 0.0f, false, -1.0f, -1.0f, out
        );

        assertTrue(out.l0CovMin >= 0.70f, () -> "Expected rain l0CovMin >= 0.70, got " + out.l0CovMin);
        assertTrue(out.l0StratusBlend >= 0.45f,
                () -> "Expected rain l0StratusBlend >= 0.45, got " + out.l0StratusBlend);
        assertTrue(out.l1CovMax >= 0.70f,
                () -> "Expected rain l1CovMax >= 0.70, got " + out.l1CovMax);
        float rainAlbedo = out.l0Scattering / out.l0Extinction;
        assertTrue(rainAlbedo < 0.70f, () -> "Expected rain albedo < 0.70, got " + rainAlbedo);
    }

    @Test
    void evaluatePhotonWeatherThunderDarkensFurtherAndSpawnsCongestus() {
        WeatherSimulationManager.CloudsParams rain = new WeatherSimulationManager.CloudsParams();
        WeatherSimulationManager.CloudsParams thunder = new WeatherSimulationManager.CloudsParams();
        WeatherSimulationManager.evaluatePhotonWeather(
                100.0, 0L, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f, 0.0f, false, -1.0f, -1.0f, rain
        );
        WeatherSimulationManager.evaluatePhotonWeather(
                100.0, 0L, 0.5f, 0.5f, 0.5f, 1.0f, 1.0f, 0.0f, false, -1.0f, -1.0f, thunder
        );

        float rainAlbedo = rain.l0Scattering / rain.l0Extinction;
        float thunderAlbedo = thunder.l0Scattering / thunder.l0Extinction;
        assertTrue(thunder.l0CovMin >= 0.80f,
                () -> "Expected thunder l0CovMin >= 0.80, got " + thunder.l0CovMin);
        assertTrue(thunderAlbedo < rainAlbedo,
                () -> "Expected thunder albedo " + thunderAlbedo + " < rain albedo " + rainAlbedo);
        assertTrue(thunder.l0Shadow >= 0.80f,
                () -> "Expected thunder l0Shadow >= 0.80, got " + thunder.l0Shadow);
        assertTrue(thunder.congestusBlend > 0.3f,
                () -> "Expected thunder congestusBlend > 0.3, got " + thunder.congestusBlend);
    }

    @Test
    void evaluatePhotonWeatherZeroTestCoverageClearsAllCloudLayers() {
        WeatherSimulationManager.CloudsParams out = new WeatherSimulationManager.CloudsParams();
        WeatherSimulationManager.evaluatePhotonWeather(
                100.0, 5L, 0.4f, 0.6f, 0.8f, 0.5f, 0.8f, 0.2f, true, 0.0f, 0.9f, out
        );

        assertEquals(0.0f, out.l0CovMin, 0.0f);
        assertEquals(0.0f, out.l0CovMax, 0.0f);
        assertEquals(0.0f, out.l1CovMin, 0.0f);
        assertEquals(0.0f, out.l1CovMax, 0.0f);
        assertEquals(0.0f, out.cirrusAmount, 0.0f);
        assertEquals(0.0f, out.cirrocumulusAmount, 0.0f);
        assertEquals(0.0f, out.noctilucentAmount, 0.0f);
        assertEquals(0.0f, out.congestusBlend, 0.0f);
    }

    @Test
    void wrapCenteredIsContinuousAcrossZeroAndBounded() {
        double period = 400_000.0;
        double half = period * 0.5;
        double eps = 1.0e-3;

        assertEquals(0.0, WeatherSimulationManager.wrapCentered(0.0, period), 1.0e-9);
        assertEquals(eps, WeatherSimulationManager.wrapCentered(eps, period), 1.0e-9);
        assertEquals(-eps, WeatherSimulationManager.wrapCentered(-eps, period), 1.0e-9);
        assertEquals(2.0 * eps,
                WeatherSimulationManager.wrapCentered(eps, period) - WeatherSimulationManager.wrapCentered(-eps, period),
                1.0e-9);

        assertEquals(-half, WeatherSimulationManager.wrapCentered(half, period), 1.0e-9);
        assertEquals(-half, WeatherSimulationManager.wrapCentered(-half, period), 1.0e-9);
        assertEquals(half - eps, WeatherSimulationManager.wrapCentered(half - eps, period), 1.0e-9);
        assertEquals(-half + eps, WeatherSimulationManager.wrapCentered(-half + eps, period), 1.0e-9);

        assertEquals(0.0, WeatherSimulationManager.wrapCentered(period, period), 1.0e-9);
        assertEquals(0.0, WeatherSimulationManager.wrapCentered(-period, period), 1.0e-9);
        assertEquals(12.5, WeatherSimulationManager.wrapCentered(period + 12.5, period), 1.0e-9);
        assertEquals(-12.5, WeatherSimulationManager.wrapCentered(-period - 12.5, period), 1.0e-9);

        for (int i = -12; i <= 12; i++) {
            double sample = i * (period * 0.25) + 0.125;
            double wrapped = WeatherSimulationManager.wrapCentered(sample, period);
            assertTrue(wrapped >= -half && wrapped < half,
                    () -> "Expected wrapped value in [-" + half + ", " + half + "), got " + wrapped);
        }

        assertEquals(0.0, WeatherSimulationManager.wrapCentered(Double.NaN, period), 0.0);
        assertEquals(0.0, WeatherSimulationManager.wrapCentered(Double.POSITIVE_INFINITY, period), 0.0);
        assertEquals(0.0, WeatherSimulationManager.wrapCentered(Double.NEGATIVE_INFINITY, period), 0.0);
        assertEquals(0.0, WeatherSimulationManager.wrapCentered(123.0, 0.0), 0.0);
        assertEquals(0.0, WeatherSimulationManager.wrapCentered(123.0, -10.0), 0.0);
        assertEquals(0.0, WeatherSimulationManager.wrapCentered(123.0, Double.NaN), 0.0);
        assertEquals(0.0, WeatherSimulationManager.wrapCentered(123.0, Double.POSITIVE_INFINITY), 0.0);
    }
}
