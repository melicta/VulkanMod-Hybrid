package net.vulkanmod.mixin.render;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.WeatherEffectRenderer;
import net.minecraft.client.renderer.state.WeatherRenderState;
import net.minecraft.core.particles.ParticleOptions;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.world.phys.Vec3;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Suppresses vanilla rain sheets and blocky rain-splash sprites when the hybrid GPU-driven
 * rain system is active, while keeping snow columns and ambient rain audio intact.
 */
@Mixin(WeatherEffectRenderer.class)
public abstract class WeatherEffectRendererMixin {

    @Inject(method = "render", at = @At("HEAD"), cancellable = true)
    private void skipVanillaRainWhenGpuRainActive(MultiBufferSource bufferSource, Vec3 camPos,
                                                  WeatherRenderState weatherRenderState, CallbackInfo ci) {
        if (!HybridConfig.ENABLED || !HybridConfig.GPU_RAIN_ENABLED) {
            return;
        }
        if (weatherRenderState != null) {
            weatherRenderState.rainColumns.clear();
            if (weatherRenderState.snowColumns.isEmpty()) {
                ci.cancel();
            }
        }
    }

    @Redirect(
            method = "tickRainParticles",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/multiplayer/ClientLevel;addParticle(Lnet/minecraft/core/particles/ParticleOptions;DDDDDD)V"
            )
    )
    private void skipVanillaRainSplashParticles(ClientLevel level, ParticleOptions particleOptions,
                                                double x, double y, double z,
                                                double vx, double vy, double vz) {
        if (HybridConfig.ENABLED && HybridConfig.GPU_RAIN_ENABLED && particleOptions == ParticleTypes.RAIN) {
            return;
        }
        level.addParticle(particleOptions, x, y, z, vx, vy, vz);
    }
}
