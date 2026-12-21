package net.vulkanmod.mixin.debug;

import com.mojang.blaze3d.platform.GLX;
import com.mojang.blaze3d.systems.GpuDevice;
import com.mojang.blaze3d.systems.RenderSystem;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.debug.DebugEntrySystemSpecs;
import net.minecraft.client.gui.components.debug.DebugScreenDisplayer;
import net.minecraft.resources.Identifier;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.chunk.LevelChunk;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.hybrid.UpscalerManager;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

@Mixin(DebugEntrySystemSpecs.class)
public class DebugEntrySystemSpecsM {

    @Shadow @Final private static Identifier GROUP;

    @Inject(method = "display", at = @At("HEAD"), cancellable = true)
    private void display(DebugScreenDisplayer debugScreenDisplayer, Level level, LevelChunk levelChunk,
                        LevelChunk levelChunk2, CallbackInfo ci) {
        GpuDevice gpuDevice = RenderSystem.getDevice();
        List<String> lines = new ArrayList<>(List.of(
                String.format(Locale.ROOT, "Java: %s", System.getProperty("java.version")),
                String.format(Locale.ROOT, "CPU: %s", GLX._getCpuInfo()),
                String.format(
                        Locale.ROOT, "Display: %dx%d (%s)", Minecraft.getInstance().getWindow().getWidth(), Minecraft.getInstance().getWindow().getHeight(), gpuDevice.getVendor()
                ),
                gpuDevice.getRenderer(),
                String.format(Locale.ROOT, "%s %s", gpuDevice.getBackendName(), gpuDevice.getVersion()),
                String.format(Locale.ROOT, "VulkanMod %s", Initializer.getVersion())
        ));
        if (HybridConfig.ENABLED) {
            Renderer renderer = Renderer.getInstance();
            HybridWorldRenderer hybrid = renderer != null ? renderer.getHybridWorldRenderer() : null;
            UpscalerManager upscaler = hybrid != null ? hybrid.getUpscalerManager() : null;
            String upscalerLabel = upscaler != null ? upscaler.getActiveInfo() : HybridConfig.UPSCALER_MODE.name();
            if (hybrid != null && hybrid.getRenderWidth() > 0 && hybrid.getRenderHeight() > 0) {
                lines.add(String.format(
                        Locale.ROOT,
                        "Hybrid: ON | Scale: %.2f (%dx%d) | Upscaler: %s",
                        HybridConfig.RENDER_SCALE,
                        hybrid.getRenderWidth(),
                        hybrid.getRenderHeight(),
                        upscalerLabel
                ));
            } else {
                lines.add(String.format(
                        Locale.ROOT,
                        "Hybrid: ON | Scale: %.2f | Upscaler: %s",
                        HybridConfig.RENDER_SCALE,
                        upscalerLabel
                ));
            }
        }
        String gpuPassSummary = GpuPassProfiler.getF3Summary();
        if (gpuPassSummary != null) {
            lines.add(gpuPassSummary);
        }
        debugScreenDisplayer.addToGroup(GROUP, lines);

        ci.cancel();
    }

}
