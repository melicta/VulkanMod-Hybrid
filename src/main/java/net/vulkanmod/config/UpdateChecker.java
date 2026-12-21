package net.vulkanmod.config;

public abstract class UpdateChecker {
    private static boolean updateAvailable = false;

    public static void checkForUpdates() {
        // Disabled in the Hybrid Path Tracer fork: querying upstream VulkanMod's
        // Modrinth project would compare against upstream releases and alert users
        // to downgrade to stock VulkanMod once "-dev" is removed from mod_version.
    }

    public static boolean isUpdateAvailable() {
        return updateAvailable;
    }
}
