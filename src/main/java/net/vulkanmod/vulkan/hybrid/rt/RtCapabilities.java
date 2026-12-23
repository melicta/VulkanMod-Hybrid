package net.vulkanmod.vulkan.hybrid.rt;

import java.util.Locale;

/**
 * Immutable summary of Vulkan ray-query and acceleration-structure hardware capabilities.
 */
public record RtCapabilities(
        boolean rayQuerySupported,
        boolean positionFetchSupported,
        boolean maintenance1Supported,
        boolean ommSupported,
        boolean ommHardwarePreferred,
        boolean snormVertexSupported,
        boolean timelineSemaphoreSupported,
        int minScratchOffsetAlignment,
        long maxInstanceCount,
        long maxPrimitiveCount,
        boolean hasDedicatedComputeQueue,
        int graphicsFamily,
        int computeFamily
) {
    public static final RtCapabilities UNSUPPORTED = new RtCapabilities(
            false, false, false, false, false, false, false,
            256, 0L, 0L, false, -1, -1
    );

    public static boolean detectHardwareOmmPreferred(int vendorId, String deviceName, boolean ommSupported) {
        if (!ommSupported) {
            return false;
        }
        String upper = (deviceName != null) ? deviceName.toUpperCase(Locale.ROOT) : "";

        // NVIDIA
        if (vendorId == 0x10DE) {
            // Turing / Ampere: OMM is emulated in software or lacks dedicated hardware acceleration
            if (upper.contains("RTX 20")
                    || upper.contains("RTX 30")
                    || upper.contains("GTX 16")
                    || upper.contains("TITAN RTX")
                    || upper.contains("QUADRO RTX")
                    || upper.contains("RTX A")
                    || upper.contains("A100")
                    || upper.contains("A10")
                    || upper.contains("A40")
                    || upper.contains("A30")
                    || upper.contains("A2")
                    || upper.contains("T1000")
                    || upper.contains("T600")
                    || upper.contains("T400")
                    || upper.contains("T4")) {
                return false;
            }
            // Ada Lovelace / Blackwell: hardware Opacity Micromap engines
            if (upper.contains("RTX 40")
                    || upper.contains("RTX 50")
                    || upper.contains("RTX 6000 ADA")
                    || upper.contains("RTX 5000 ADA")
                    || upper.contains("RTX 4500 ADA")
                    || upper.contains("RTX 4000 ADA")
                    || upper.contains("L40")
                    || upper.contains("L4")
                    || upper.contains("B100")
                    || upper.contains("B200")
                    || upper.contains("GB20")) {
                return true;
            }
            return false;
        }

        // AMD: conservative default unless explicitly overridden via rtOmm=on
        if (vendorId == 0x1002 || vendorId == 0x1022) {
            return false;
        }

        // Intel / other vendors
        return false;
    }

    public String summary() {
        if (!rayQuerySupported) {
            return "UNSUPPORTED";
        }
        return String.format(
                Locale.ROOT,
                "rayQuery=true posFetch=%s maint1=%s omm=%s(hwPref=%s) snormVtx=%s timelineSem=%s scratchAlign=%d maxInst=%d maxPrim=%d dedCompute=%s(gfx=%d,cmp=%d)",
                positionFetchSupported,
                maintenance1Supported,
                ommSupported,
                ommHardwarePreferred,
                snormVertexSupported,
                timelineSemaphoreSupported,
                minScratchOffsetAlignment,
                maxInstanceCount,
                maxPrimitiveCount,
                hasDedicatedComputeQueue,
                graphicsFamily,
                computeFamily
        );
    }
}
