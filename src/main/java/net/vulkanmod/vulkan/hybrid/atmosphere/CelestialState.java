package net.vulkanmod.vulkan.hybrid.atmosphere;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import org.joml.Vector3f;

/**
 * Single source of truth for Sun/Moon ephemeris, lunar phase illumination,
 * Hillaire EGSR 2020 analytic sea-level transmittance, and clamped shadow-light direction.
 *
 * <p>Preserves {@code ShadowMap}'s nominal-20-TPS smooth {@code smoothDayTime} PLL so
 * shadow texel snapping and sky motion remain free of 20 Hz partial-tick jitter.
 * All vectors are pre-allocated and mutated in-place (zero per-frame heap allocations).
 */
public final class CelestialState {

    private static final long TICK_IDLE_THRESHOLD_NS = 250_000_000L;
    private static final double TICKS_PER_DAY = 24000.0;
    private static final long TICKS_PER_DAY_LONG = 24000L;
    private static final double TWO_PI = Math.PI * 2.0;

    // Hillaire EGSR 2020 atmosphere constants (km, km^-1)
    private static final double PLANET_BOTTOM_RADIUS_KM = 6360.0;
    private static final double PLANET_TOP_RADIUS_KM = 6460.0;
    private static final double OBSERVER_RADIUS_KM = 6360.2;
    private static final double RAYLEIGH_SCALE_HEIGHT_KM = 8.0;
    private static final double MIE_SCALE_HEIGHT_KM = 1.2;
    private static final double OZONE_PEAK_KM = 25.0;
    private static final double OZONE_HALF_WIDTH_KM = 15.0;
    private static final double RAYLEIGH_EXT_R = 5.802e-3;
    private static final double RAYLEIGH_EXT_G = 13.558e-3;
    private static final double RAYLEIGH_EXT_B = 33.1e-3;
    private static final double MIE_EXT_BASE = 3.996e-3 + 0.404e-3;
    private static final double OZONE_EXT_R = 0.650e-3;
    private static final double OZONE_EXT_G = 1.881e-3;
    private static final double OZONE_EXT_B = 0.085e-3;
    private static final int TRANSMITTANCE_STEPS = 12;

    private static final float MIN_SHADOW_ELEVATION = 0.14f;
    private static final float SUN_BASE_ANGULAR_RADIUS_DEG = 0.2665f;
    private static final float MOON_BASE_ANGULAR_RADIUS_DEG = 0.26f;

    // PLL state
    private long lastDayTime = Long.MIN_VALUE;
    private long lastDayTimeAdvanceNs = 0L;
    private boolean daylightAdvancing = false;
    private double smoothDayTime = 0.0;

    // Reusable celestial vectors (zero allocations per frame)
    private final Vector3f visualSunDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f visualMoonDir = new Vector3f(0.0f, -1.0f, 0.0f);
    private final Vector3f moonRight = new Vector3f(1.0f, 0.0f, 0.0f);
    private final Vector3f moonUp = new Vector3f(0.0f, 0.0f, 1.0f);
    private final Vector3f moonSunLightDir = new Vector3f(0.0f, 1.0f, 0.0f);

    private final Vector3f directSunColor = new Vector3f(1.0f, 1.0f, 1.0f);
    private final Vector3f directMoonColor = new Vector3f(0.92f, 0.94f, 0.98f);

    private final Vector3f shadowLightDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f shadowLightColor = new Vector3f(1.0f, 1.0f, 1.0f);

    // Scratch vectors for tangent-basis math
    private final Vector3f scratchRight = new Vector3f();
    private final Vector3f scratchUp = new Vector3f();

    // Scalar state
    private float sunElevation = 1.0f;
    private float moonElevation = -1.0f;
    private int moonPhaseIndex = 0;
    private float moonPhaseAngleRad = 0.0f;
    private float moonPhaseFactor = 1.0f;
    private float directSunIntensity = 0.0f;
    private float directMoonIntensity = 0.0f;
    private float shadowLightIntensity = 0.0f;
    private boolean isMoonActive = false;
    private float sunAngularRadiusRad = (float) (Math.toRadians(SUN_BASE_ANGULAR_RADIUS_DEG) * 1.8 * 1.95);
    private float moonAngularRadiusRad = (float) (Math.toRadians(MOON_BASE_ANGULAR_RADIUS_DEG) * 4.5);
    private float mieTurbidity = 1.0f;
    private float earthshineIntensity = 1.0f;
    private float rainLevel = 0.0f;
    private float thunderLevel = 0.0f;

    public void reset() {
        this.lastDayTime = Long.MIN_VALUE;
        this.lastDayTimeAdvanceNs = 0L;
        this.daylightAdvancing = false;
        this.smoothDayTime = 0.0;

        this.visualSunDir.set(0.0f, 1.0f, 0.0f);
        this.visualMoonDir.set(0.0f, -1.0f, 0.0f);
        this.moonRight.set(1.0f, 0.0f, 0.0f);
        this.moonUp.set(0.0f, 0.0f, 1.0f);
        this.moonSunLightDir.set(0.0f, 1.0f, 0.0f);

        this.directSunColor.set(1.0f, 1.0f, 1.0f);
        this.directMoonColor.set(0.92f, 0.94f, 0.98f);
        this.shadowLightDir.set(0.0f, 1.0f, 0.0f);
        this.shadowLightColor.set(1.0f, 1.0f, 1.0f);

        this.sunElevation = 1.0f;
        this.moonElevation = -1.0f;
        this.moonPhaseIndex = 0;
        this.moonPhaseAngleRad = 0.0f;
        this.moonPhaseFactor = 1.0f;
        this.directSunIntensity = 0.0f;
        this.directMoonIntensity = 0.0f;
        this.shadowLightIntensity = 0.0f;
        this.isMoonActive = false;
        this.sunAngularRadiusRad = (float) (Math.toRadians(SUN_BASE_ANGULAR_RADIUS_DEG) * 1.8 * 1.95);
        this.moonAngularRadiusRad = (float) (Math.toRadians(MOON_BASE_ANGULAR_RADIUS_DEG) * 4.5);
        this.mieTurbidity = 1.0f;
        this.earthshineIntensity = 1.0f;
        this.rainLevel = 0.0f;
        this.thunderLevel = 0.0f;
    }

    /**
     * Disables celestial direct lighting for sky-less dimensions (Nether, End)
     * while keeping all directions finite and unit length.
     */
    public void setNoSky() {
        this.directSunColor.zero();
        this.directMoonColor.zero();
        this.shadowLightColor.zero();
        this.directSunIntensity = 0.0f;
        this.directMoonIntensity = 0.0f;
        this.shadowLightIntensity = 0.0f;
        this.earthshineIntensity = 0.0f;
        this.sunElevation = -1.0f;
        this.moonElevation = -1.0f;
        this.isMoonActive = false;
        this.visualSunDir.set(0.0f, -1.0f, 0.0f);
        this.visualMoonDir.set(0.0f, -1.0f, 0.0f);
        this.shadowLightDir.set(0.0f, 1.0f, 0.0f);
        this.daylightAdvancing = false;
    }

    public void update(
            ClientLevel level,
            double dtSec,
            boolean paused,
            float rainLevel,
            float thunderLevel,
            float sunAngularScale,
            int moonPhaseOverride
    ) {
        if (level == null) {
            return;
        }
        long dayTime = (HybridConfig.TEST_DAY_TIME >= 0L)
                ? HybridConfig.TEST_DAY_TIME
                : level.getDayTime();
        long nowNs = System.nanoTime();
        double safeDt = Double.isFinite(dtSec) ? Math.clamp(dtSec, 0.0, 0.5) : 0.0;

        if (this.lastDayTime == Long.MIN_VALUE) {
            this.lastDayTime = dayTime;
            this.lastDayTimeAdvanceNs = nowNs;
            this.daylightAdvancing = false;
            this.smoothDayTime = (double) dayTime;
        } else if (paused) {
            this.lastDayTimeAdvanceNs = nowNs;
            if (dayTime != this.lastDayTime) {
                this.lastDayTime = dayTime;
                this.smoothDayTime = (double) dayTime;
            }
        } else {
            long delta = dayTime - this.lastDayTime;
            if (delta > 0L && delta <= 2L) {
                this.lastDayTime = dayTime;
                this.lastDayTimeAdvanceNs = nowNs;
                this.daylightAdvancing = true;
            } else if (delta != 0L) {
                this.lastDayTime = dayTime;
                this.lastDayTimeAdvanceNs = nowNs;
                this.daylightAdvancing = false;
                this.smoothDayTime = (double) dayTime;
            } else if ((nowNs - this.lastDayTimeAdvanceNs) > TICK_IDLE_THRESHOLD_NS) {
                this.daylightAdvancing = false;
            }

            if (this.daylightAdvancing && safeDt > 0.0) {
                this.smoothDayTime += safeDt * 20.0;
                double drift = ((double) dayTime + 0.5) - this.smoothDayTime;
                if (Math.abs(drift) > 20.0) {
                    this.smoothDayTime = (double) dayTime;
                } else {
                    double nudgeAlpha = 1.0 - Math.exp(-1.5 * safeDt);
                    this.smoothDayTime += drift * nudgeAlpha;
                }
            }
        }

        // MC 1.21.11 removed Level.getMoonPhase(); MoonPhase.PHASE_LENGTH == 24000 (0=Full .. 4=New .. 7=Waxing Gibbous).
        int rawPhase = (moonPhaseOverride >= 0)
                ? (moonPhaseOverride & 7)
                : (int) (Math.floorDiv(dayTime, TICKS_PER_DAY_LONG) & 7L);

        updateMath(this.smoothDayTime, rawPhase, rainLevel, thunderLevel, sunAngularScale);
    }

    /**
     * Pure celestial math update (no {@link ClientLevel} required, suitable for unit tests).
     */
    public void updateMath(
            double smoothDayTime,
            int moonPhaseIndex,
            float rainLevel,
            float thunderLevel,
            float sunAngularScale
    ) {
        double safeDayTime = Double.isFinite(smoothDayTime) ? smoothDayTime : 0.0;
        this.smoothDayTime = safeDayTime;
        this.rainLevel = clamp01(rainLevel);
        this.thunderLevel = clamp01(thunderLevel);

        // Unclamped Sun direction (0=sunrise/+X, 6000=noon/+Y, 12000=sunset/-X, 18000=midnight/-Y).
        double dayFraction = Mth.frac(safeDayTime / TICKS_PER_DAY - 0.25);
        double sunAngle = dayFraction * TWO_PI;
        this.visualSunDir.set((float) (-Math.sin(sunAngle)), (float) Math.cos(sunAngle), 0.22f).normalize();
        this.sunElevation = this.visualSunDir.y;

        // Continuous lunar phase cycle: 0=Full, 2=Third Quarter, 4=New, 6=First Quarter.
        int phaseIdx = moonPhaseIndex & 7;
        this.moonPhaseIndex = phaseIdx;
        double cycleFrac = ((double) phaseIdx + Mth.frac(safeDayTime / TICKS_PER_DAY)) / 8.0;
        double phi = cycleFrac * TWO_PI;
        double alpha = (phi <= Math.PI) ? phi : (TWO_PI - phi);
        this.moonPhaseAngleRad = (float) alpha;

        float cosAlpha = (float) Math.cos(alpha);
        float sinAlpha = (float) Math.sin(alpha);
        float phaseCurve = 0.5f * (1.0f + cosAlpha)
                * (0.62f + 0.38f * (float) Math.exp(-3.2 * alpha / Math.PI));
        this.moonPhaseFactor = clamp01(phaseCurve);

        // Smooth Moon direction: antipodal -visualSunDir with continuous tangent-space orbital offset.
        // ref = (0, 0, 1) is never parallel to -visualSunDir (|antiSun.z| <= 0.22), avoiding pole flips.
        float ax = -this.visualSunDir.x;
        float ay = -this.visualSunDir.y;
        float az = -this.visualSunDir.z;
        this.scratchRight.set(-ay, ax, 0.0f);
        if (this.scratchRight.lengthSquared() < 1e-8f) {
            this.scratchRight.set(1.0f, 0.0f, 0.0f);
        } else {
            this.scratchRight.normalize();
        }
        this.scratchUp.set(
                ay * this.scratchRight.z - az * this.scratchRight.y,
                az * this.scratchRight.x - ax * this.scratchRight.z,
                ax * this.scratchRight.y - ay * this.scratchRight.x
        ).normalize();
        float azimOff = 0.26f * (float) Math.sin(phi);
        float inclOff = 0.10f * (float) Math.cos(phi);
        this.visualMoonDir.set(
                ax + this.scratchRight.x * azimOff + this.scratchUp.x * inclOff,
                ay + this.scratchRight.y * azimOff + this.scratchUp.y * inclOff,
                az + this.scratchRight.z * azimOff + this.scratchUp.z * inclOff
        ).normalize();
        this.moonElevation = this.visualMoonDir.y;

        // Orthonormal basis around visualMoonDir for sphere shading and billboard orientation.
        float mx = this.visualMoonDir.x;
        float my = this.visualMoonDir.y;
        float mz = this.visualMoonDir.z;
        float refX = 0.0f;
        float refY = Math.abs(my) < 0.92f ? 1.0f : 0.0f;
        float refZ = Math.abs(my) < 0.92f ? 0.0f : 1.0f;
        this.moonRight.set(refY * mz - refZ * my, refZ * mx - refX * mz, refX * my - refY * mx).normalize();
        this.moonUp.set(
                my * this.moonRight.z - mz * this.moonRight.y,
                mz * this.moonRight.x - mx * this.moonRight.z,
                mx * this.moonRight.y - my * this.moonRight.x
        ).normalize();

        // World-space direction from Moon center toward Sun matching the lunar phase terminator.
        float sinSign = (phi <= Math.PI) ? -1.0f : 1.0f;
        float sinTerm = sinAlpha * sinSign;
        this.moonSunLightDir.set(
                this.moonRight.x * sinTerm - mx * cosAlpha,
                this.moonRight.y * sinTerm - my * cosAlpha,
                this.moonRight.z * sinTerm - mz * cosAlpha
        ).normalize();

        // Weather turbidity and attenuation
        float weatherTurb = clamp01(this.rainLevel * 0.6f + this.thunderLevel * 0.4f);
        float weatherAttenT = clamp01(this.rainLevel * 0.5f + this.thunderLevel * 0.5f);
        this.mieTurbidity = Mth.lerp(weatherTurb, 0.60f, 2.8f);
        float weatherSunAtten = Mth.lerp(weatherAttenT, 1.0f, 0.45f);

        // Spectral colors & intensities via Hillaire analytic transmittance
        evalApproxTransmittance(Math.max(this.sunElevation, 0.005f), this.mieTurbidity, this.directSunColor);
        this.directSunColor.mul(1.0f, 0.985f, 0.955f);
        this.directSunIntensity = 3.25f * smoothstep(-0.015f, 0.14f, this.sunElevation) * weatherSunAtten;

        evalApproxTransmittance(Math.max(this.moonElevation, 0.005f), this.mieTurbidity, this.directMoonColor);
        this.directMoonColor.mul(0.92f, 0.94f, 0.98f);
        this.directMoonIntensity = 0.42f * (0.18f + 0.82f * this.moonPhaseFactor)
                * smoothstep(-0.015f, 0.14f, this.moonElevation) * weatherSunAtten;

        // Active shadow-casting light (clamped strictly for CSM stability)
        this.isMoonActive = this.sunElevation < 0.0f;
        if (!this.isMoonActive) {
            this.shadowLightDir.set(this.visualSunDir);
            this.shadowLightColor.set(this.directSunColor);
            this.shadowLightIntensity = this.directSunIntensity;
        } else {
            this.shadowLightDir.set(this.visualMoonDir);
            this.shadowLightColor.set(this.directMoonColor);
            this.shadowLightIntensity = this.directMoonIntensity;
        }
        if (this.shadowLightDir.y < MIN_SHADOW_ELEVATION) {
            float horizLen = (float) Math.hypot(this.shadowLightDir.x, this.shadowLightDir.z);
            float targetHoriz = (float) Math.sqrt(1.0f - MIN_SHADOW_ELEVATION * MIN_SHADOW_ELEVATION);
            if (horizLen > 1e-6f) {
                float scale = targetHoriz / horizLen;
                this.shadowLightDir.x *= scale;
                this.shadowLightDir.z *= scale;
                this.shadowLightDir.y = MIN_SHADOW_ELEVATION;
            } else {
                this.shadowLightDir.set(targetHoriz, MIN_SHADOW_ELEVATION, 0.0f);
            }
        }

        // Angular radii
        float safeScale = Float.isFinite(sunAngularScale) ? Math.clamp(sunAngularScale, 1.0f, 3.0f) : 1.8f;
        this.sunAngularRadiusRad = (float) (Math.toRadians(SUN_BASE_ANGULAR_RADIUS_DEG) * safeScale * 1.95f);
        this.moonAngularRadiusRad = (float) (Math.toRadians(MOON_BASE_ANGULAR_RADIUS_DEG)
                * Math.max(2.6f, safeScale * 2.5f));
        this.earthshineIntensity = 1.0f;
    }

    /**
     * Analytic Hillaire EGSR 2020 sea-level transmittance integral (12-step quadratic-spaced
     * midpoint rule, concentrating samples in the low Rayleigh/Mie scale-height layers).
     * Mutates {@code out} in-place with values in {@code (0, 1]}.
     */
    public static void evalApproxTransmittance(float elev, float turbidity, Vector3f out) {
        double mu = Float.isFinite(elev) ? Math.clamp((double) elev, 0.002, 1.0) : 0.002;
        double safeTurb = Float.isFinite(turbidity) ? Math.max((double) turbidity, 0.1) : 1.0;

        double r = OBSERVER_RADIUS_KM;
        double b = r * mu;
        double c = r * r - PLANET_TOP_RADIUS_KM * PLANET_TOP_RADIUS_KM;
        double disc = Math.max(0.0, b * b - c);
        double tMax = -b + Math.sqrt(disc);
        double invSteps = 1.0 / (double) TRANSMITTANCE_STEPS;

        double tauR = 0.0;
        double tauM = 0.0;
        double tauO = 0.0;

        for (int i = 0; i < TRANSMITTANCE_STEPS; i++) {
            double u = ((double) i + 0.5) * invSteps;
            double t = tMax * u * u;
            double dt = 2.0 * tMax * u * invSteps;
            double sampleR = Math.sqrt(r * r + t * t + 2.0 * r * t * mu);
            double alt = Math.max(0.0, sampleR - PLANET_BOTTOM_RADIUS_KM);
            tauR += Math.exp(-alt / RAYLEIGH_SCALE_HEIGHT_KM) * dt;
            tauM += Math.exp(-alt / MIE_SCALE_HEIGHT_KM) * dt;
            tauO += Math.max(0.0, 1.0 - Math.abs(alt - OZONE_PEAK_KM) / OZONE_HALF_WIDTH_KM) * dt;
        }

        double mieExt = MIE_EXT_BASE * safeTurb;
        float tr = (float) Math.exp(-(RAYLEIGH_EXT_R * tauR + mieExt * tauM + OZONE_EXT_R * tauO));
        float tg = (float) Math.exp(-(RAYLEIGH_EXT_G * tauR + mieExt * tauM + OZONE_EXT_G * tauO));
        float tb = (float) Math.exp(-(RAYLEIGH_EXT_B * tauR + mieExt * tauM + OZONE_EXT_B * tauO));

        out.set(
                Float.isFinite(tr) ? Math.clamp(tr, 0.0f, 1.0f) : 0.0f,
                Float.isFinite(tg) ? Math.clamp(tg, 0.0f, 1.0f) : 0.0f,
                Float.isFinite(tb) ? Math.clamp(tb, 0.0f, 1.0f) : 0.0f
        );
    }

    private static float clamp01(float v) {
        return Float.isFinite(v) ? Mth.clamp(v, 0.0f, 1.0f) : 0.0f;
    }

    private static float smoothstep(float edge0, float edge1, float x) {
        float t = Mth.clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    public Vector3f getVisualSunDir() {
        return this.visualSunDir;
    }

    public float getSunElevation() {
        return this.sunElevation;
    }

    public Vector3f getVisualMoonDir() {
        return this.visualMoonDir;
    }

    public float getMoonElevation() {
        return this.moonElevation;
    }

    public Vector3f getMoonRight() {
        return this.moonRight;
    }

    public Vector3f getMoonUp() {
        return this.moonUp;
    }

    public Vector3f getMoonSunLightDir() {
        return this.moonSunLightDir;
    }

    public int getMoonPhaseIndex() {
        return this.moonPhaseIndex;
    }

    public float getMoonPhaseAngleRad() {
        return this.moonPhaseAngleRad;
    }

    public float getMoonPhaseFactor() {
        return this.moonPhaseFactor;
    }

    public Vector3f getShadowLightDir() {
        return this.shadowLightDir;
    }

    public Vector3f getShadowLightColor() {
        return this.shadowLightColor;
    }

    public float getShadowLightIntensity() {
        return this.shadowLightIntensity;
    }

    public Vector3f getDirectSunColor() {
        return this.directSunColor;
    }

    public float getDirectSunIntensity() {
        return this.directSunIntensity;
    }

    public Vector3f getDirectMoonColor() {
        return this.directMoonColor;
    }

    public float getDirectMoonIntensity() {
        return this.directMoonIntensity;
    }

    public boolean isMoonActive() {
        return this.isMoonActive;
    }

    public float getSunAngularRadiusRad() {
        return this.sunAngularRadiusRad;
    }

    public float getMoonAngularRadiusRad() {
        return this.moonAngularRadiusRad;
    }

    public float getMieTurbidity() {
        return this.mieTurbidity;
    }

    public float getEarthshineIntensity() {
        return this.earthshineIntensity;
    }

    public double getSmoothDayTime() {
        return this.smoothDayTime;
    }

    public boolean isDaylightAdvancing() {
        return this.daylightAdvancing;
    }

    public float getRainLevel() {
        return this.rainLevel;
    }

    public float getThunderLevel() {
        return this.thunderLevel;
    }
}
