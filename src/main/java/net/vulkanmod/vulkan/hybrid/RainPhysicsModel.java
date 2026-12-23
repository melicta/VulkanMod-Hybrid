package net.vulkanmod.vulkan.hybrid;

/**
 * Pure, allocation-free physical weather and raindrop model shared between
 * {@link RainParticleManager} (GPU parameter packing) and unit tests.
 *
 * <p>Physical basis:
 * <ul>
 *   <li>Marshall-Palmer (1948) drop size distribution: {@code N(D) = N0 * exp(-lambda * D)},
 *       {@code lambda = 4.1 * R^-0.21} (mm^-1) for rainfall rate {@code R} (mm/hr).</li>
 *   <li>Atlas &amp; Ulbrich (1973) fit to Gunn &amp; Kinzer (1949) terminal velocity:
 *       {@code v_t(D) = 9.65 - 10.3 * exp(-0.6 * D)} (m/s), strictly capped below 9.4 m/s.</li>
 *   <li>Drag relaxation time: {@code tau(D) = v_t(D) / g}, giving larger drops higher inertia.</li>
 *   <li>Storm intensity drives rainfall rate, drop size spectrum, horizontal wind speed,
 *       gust strength, and directional coherence — never an arbitrary vertical speed multiplier.</li>
 * </ul>
 */
public final class RainPhysicsModel {

    public static final int MAX_RAIN_PARTICLES = 32768;
    public static final int MAX_SPLASH_PARTICLES = 4096;

    public static final float DIAM_MIN_MM = 0.45f;
    public static final float DIAM_MAX_MM = 4.60f;
    public static final float GRAVITY = 9.81f;

    private RainPhysicsModel() {
    }

    private static float clamp01(float v) {
        if (!Float.isFinite(v)) return 0.0f;
        return Math.max(0.0f, Math.min(1.0f, v));
    }

    /**
     * Storm factor in [0, 1] combining thunder level and sustained heavy rain.
     * Light/moderate rain stays near 0; full thunderstorm reaches 1.
     */
    public static float computeStormStrength(float rainLevel, float thunderLevel) {
        float r = clamp01(rainLevel);
        float t = clamp01(thunderLevel);
        float heavyRainTail = Math.max(0.0f, (r - 0.72f) / 0.28f) * 0.18f;
        return clamp01(Math.max(t * r, heavyRainTail * r));
    }

    /** Rainfall rate R (mm/hr) from Minecraft rain & thunder levels. */
    public static float rainRateMmHr(float rainLevel, float thunderLevel) {
        float r = clamp01(rainLevel);
        if (r <= 0.001f) return 0.0f;
        float storm = computeStormStrength(r, thunderLevel);
        // Normal drizzle->steady rain: ~2..14 mm/hr; thunderstorm cloudburst: ~28..62 mm/hr.
        float base = 2.0f + 12.0f * r * r;
        float stormBoost = 48.0f * storm;
        return base + stormBoost;
    }

    /** Marshall-Palmer slope parameter lambda (mm^-1): decreases as rainfall rate rises. */
    public static float marshallPalmerLambda(float rainRateMmHr) {
        float safeR = Math.max(rainRateMmHr, 0.5f);
        float raw = (float) (4.1 * Math.pow(safeR, -0.21));
        return Math.max(0.75f, Math.min(4.8f, raw));
    }

    /** Atlas/Gunn-Kinzer terminal fall speed (m/s) for equivalent drop diameter (mm). */
    public static float terminalVelocity(float diamMm) {
        float d = Math.max(DIAM_MIN_MM, Math.min(DIAM_MAX_MM, diamMm));
        float v = (float) (9.65 - 10.3 * Math.exp(-0.6 * d));
        return Math.max(1.8f, Math.min(9.4f, v));
    }

    /** Drag relaxation time tau(D) = v_t(D) / g (s). Larger drops respond more slowly to gusts. */
    public static float relaxationTime(float diamMm) {
        return terminalVelocity(diamMm) / GRAVITY;
    }

    /** Mean horizontal wind speed (m/s) at 10m reference height. */
    public static float baseWindSpeed(float rainLevel, float thunderLevel) {
        float r = clamp01(rainLevel);
        float storm = computeStormStrength(r, thunderLevel);
        // Normal rain: gentle breeze (~1.1..2.3 m/s -> slight slant).
        // Storm: strong gale (~7.9 m/s -> pronounced slant ~50 deg).
        return 0.85f + 1.45f * r + 5.6f * storm;
    }

    /** Gust front amplitude (m/s). */
    public static float gustStrength(float rainLevel, float thunderLevel) {
        float r = clamp01(rainLevel);
        float storm = computeStormStrength(r, thunderLevel);
        return 0.55f + 0.50f * r + 3.4f * storm;
    }

    /** Local isotropic micro-turbulence amplitude (m/s). */
    public static float turbulenceAmp(float rainLevel, float thunderLevel) {
        float r = clamp01(rainLevel);
        float storm = computeStormStrength(r, thunderLevel);
        return 0.45f + 0.25f * r + 0.70f * storm;
    }

    /** Directional coherence in [0, 1] (normal rain varied; storm streaks strongly aligned). */
    public static float windCoherence(float rainLevel, float thunderLevel) {
        float r = clamp01(rainLevel);
        float storm = computeStormStrength(r, thunderLevel);
        return clamp01(0.28f + 0.16f * r + 0.52f * storm);
    }

    /**
     * Smoothly drifting horizontal wind direction angle (radians).
     * Deterministic from {@code animTimeSec} so benchmark comparisons stay repeatable.
     */
    public static float windAngleRad(float animTimeSec, float stormStrength) {
        float baseAngle = 0.42f; // ~24 deg so wind crosses diagonally across standard +Z/-Z views
        float slowDrift = (float) (0.28 * Math.sin(animTimeSec * 0.045)
                + 0.14 * Math.sin(animTimeSec * 0.019 + 1.3));
        float gustSwing = (float) (0.12 * Math.sin(animTimeSec * 0.23 + 0.7)) * stormStrength;
        return baseAngle + slowDrift + gustSwing;
    }

    /**
     * Active simulated rain particle count scaled by intensity and user density multiplier.
     * Normal rain stays airy and delicate; heavy rain & storms ramp density dramatically.
     */
    public static int activeParticleCount(float rainLevel, float thunderLevel, float densityScale, int maxPool) {
        float r = clamp01(rainLevel);
        if (r <= 0.001f || maxPool <= 0) {
            return 0;
        }
        float storm = computeStormStrength(r, thunderLevel);
        float safeDensity = Float.isFinite(densityScale) ? Math.max(0.25f, Math.min(1.5f, densityScale)) : 1.0f;
        // Normal rain (0.65, 0) ~ 11k drops; heavy (1.0, 0) ~ 20k; storm (1.0, 1.0) ~ 32k.
        float intensityFrac = 0.24f + 0.44f * (float) Math.pow(r, 1.15) + 0.32f * storm;
        int count = Math.round(maxPool * Math.min(1.0f, intensityFrac * safeDensity));
        return Math.max(0, Math.min(maxPool, count));
    }

    /** Median diameter (mm) of truncated Marshall-Palmer distribution for testing/diagnostics. */
    public static float medianDiameterMm(float lambda) {
        float l = Math.max(lambda, 0.5f);
        double eMin = Math.exp(-l * DIAM_MIN_MM);
        double eMax = Math.exp(-l * DIAM_MAX_MM);
        double mid = 0.5 * (eMin + eMax);
        double d = -Math.log(Math.max(mid, 1e-6)) / l;
        return (float) Math.max(DIAM_MIN_MM, Math.min(DIAM_MAX_MM, d));
    }
}
