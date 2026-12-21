package net.vulkanmod.mixin.render;

import com.mojang.blaze3d.buffers.GpuBufferSlice;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.PerspectiveProjectionMatrixBuffer;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.hybrid.HybridBenchmarkHelper;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import org.joml.Matrix4f;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(GameRenderer.class)
public abstract class GameRendererMixin {

    @Redirect(
            method = "getProjectionMatrix",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/GameRenderer;getDepthFar()F"
            )
    )
    private float getInfiniteDepthFarForProjection(GameRenderer instance) {
        return Float.POSITIVE_INFINITY;
    }

    @Inject(method = "renderLevel", at = @At("HEAD"))
    private void applyTestCameraOrientation(DeltaTracker deltaTracker, CallbackInfo ci) {
        if (!HybridConfig.ENABLED) {
            return;
        }
        HybridBenchmarkHelper.onRenderLevelHead(Renderer.getInstance().getHybridWorldRenderer());
        var mc = Minecraft.getInstance();
        if (!HybridConfig.AUTO_SCREENSHOT.isBlank() || HybridConfig.AUTO_SCREENSHOT_BURST_COUNT > 0) {
            mc.options.pauseOnLostFocus = false;
            if (mc.screen != null) {
                mc.setScreen(null);
            }
        }
        var player = mc.player;
        if (player == null) {
            return;
        }
        if (!Float.isNaN(HybridConfig.TEST_PITCH)) {
            player.setXRot(HybridConfig.TEST_PITCH);
            player.xRotO = HybridConfig.TEST_PITCH;
        }
        if (!Float.isNaN(HybridConfig.TEST_YAW)) {
            player.setYRot(HybridConfig.TEST_YAW);
            player.yRotO = HybridConfig.TEST_YAW;
        }
    }

    @Redirect(
            method = "renderLevel",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/PerspectiveProjectionMatrixBuffer;getBuffer(Lorg/joml/Matrix4f;)Lcom/mojang/blaze3d/buffers/GpuBufferSlice;"
            )
    )
    private GpuBufferSlice hybridApplyProjectionJitter(PerspectiveProjectionMatrixBuffer instance, Matrix4f projectionMatrix) {
        if (HybridConfig.ENABLED) {
            HybridWorldRenderer hybrid = Renderer.getInstance().getHybridWorldRenderer();
            if (hybrid != null) {
                hybrid.saveUnjitteredAndApplyJitter(projectionMatrix);
            }
        }
        return instance.getBuffer(projectionMatrix);
    }

    @Inject(method = "renderLevel", at = @At("RETURN"))
    private void hybridEnsureCompositeClosed(DeltaTracker deltaTracker, CallbackInfo ci) {
        if (HybridConfig.ENABLED) {
            HybridWorldRenderer hybrid = Renderer.getInstance().getHybridWorldRenderer();
            if (hybrid != null) {
                hybrid.endGbufferAndComposite();
            }
        }
    }

}
