package net.vulkanmod.vulkan.device;

import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.rt.RtCapabilities;
import net.vulkanmod.vulkan.queue.*;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.*;

import java.nio.IntBuffer;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static java.util.stream.Collectors.toSet;
import static net.vulkanmod.vulkan.queue.Queue.findQueueFamilies;
import static net.vulkanmod.vulkan.util.VUtil.asPointerBuffer;
import static org.lwjgl.glfw.GLFWVulkan.glfwGetRequiredInstanceExtensions;
import static org.lwjgl.system.MemoryStack.stackGet;
import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.EXTDebugUtils.VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
import static org.lwjgl.vulkan.KHRSurface.*;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.VK12.VK_API_VERSION_1_2;

public abstract class DeviceManager {
    public static List<Device> availableDevices;
    public static List<Device> suitableDevices;

    public static VkPhysicalDevice physicalDevice;
    public static VkDevice vkDevice;

    public static Device device;

    private static VkPhysicalDeviceProperties deviceProperties;
    private static VkPhysicalDeviceMemoryProperties memoryProperties;

    private static Set<String> enabledExtensions;
    private static SurfaceProperties surfaceProperties;
    public static boolean fullScreenExclusiveControl = false;
    public static boolean dualSrcBlendSupported = false;
    public static boolean bufferDeviceAddressEnabled = false;
    public static boolean hybridSupported = false;
    public static RtCapabilities rtCapabilities = RtCapabilities.UNSUPPORTED;
    public static boolean rayQuerySupported = false;
    public static boolean timelineSemaphoreEnabled = false;

    public static boolean supportsHybrid(Device d) {
        return d != null
                && d.availableFeatures.features().shaderStorageImageExtendedFormats()
                && d.availableFeatures12.shaderFloat16();
    }

    static GraphicsQueue graphicsQueue;
    static PresentQueue presentQueue;
    static TransferQueue transferQueue;
    static ComputeQueue computeQueue;

    public static void init(VkInstance instance) {
        try {
            DeviceManager.getSuitableDevices(instance);
            DeviceManager.pickPhysicalDevice();
            DeviceManager.createLogicalDevice();
        } catch (Exception e) {
            Initializer.LOGGER.info(getAvailableDevicesInfo());
            throw new RuntimeException(e);
        }
    }

    static List<Device> getAvailableDevices(VkInstance instance) {
        try (MemoryStack stack = stackPush()) {
            List<Device> devices = new ObjectArrayList<>();

            IntBuffer deviceCount = stack.ints(0);

            vkEnumeratePhysicalDevices(instance, deviceCount, null);

            if (deviceCount.get(0) == 0) {
                return List.of();
            }

            PointerBuffer ppPhysicalDevices = stack.mallocPointer(deviceCount.get(0));
            vkEnumeratePhysicalDevices(instance, deviceCount, ppPhysicalDevices);

            VkPhysicalDevice currentDevice;

            for (int i = 0; i < ppPhysicalDevices.capacity(); i++) {
                currentDevice = new VkPhysicalDevice(ppPhysicalDevices.get(i), instance);

                Device device = new Device(currentDevice);
                devices.add(device);
            }

            return devices;
        }
    }

    static void getSuitableDevices(VkInstance instance) {
        availableDevices = getAvailableDevices(instance);

        List<Device> devices = new ObjectArrayList<>();
        for (Device device : availableDevices) {
            if (isDeviceSuitable(device)) {
                devices.add(device);
            }
        }

        suitableDevices = devices;
    }

    public static void pickPhysicalDevice() {
        try (MemoryStack stack = stackPush()) {

            int deviceIdx = Initializer.CONFIG.device;
            if (deviceIdx >= 0 && deviceIdx < suitableDevices.size())
                DeviceManager.device = suitableDevices.get(deviceIdx);
            else {
                DeviceManager.device = autoPickDevice();
                Initializer.CONFIG.device = -1;
            }

            physicalDevice = DeviceManager.device.physicalDevice;
            hybridSupported = supportsHybrid(DeviceManager.device);
            if (HybridConfig.ENABLED && !hybridSupported) {
                Initializer.LOGGER.warn(
                        "GPU '{}' lacks required hybrid features (shaderStorageImageExtendedFormats={}, shaderFloat16={}); disabling Hybrid Path Tracing.",
                        DeviceManager.device.deviceName,
                        DeviceManager.device.availableFeatures.features().shaderStorageImageExtendedFormats(),
                        DeviceManager.device.availableFeatures12.shaderFloat16()
                );
                HybridConfig.ENABLED = false;
            }

            // Get device properties
            deviceProperties = device.properties();

            memoryProperties = VkPhysicalDeviceMemoryProperties.malloc();
            vkGetPhysicalDeviceMemoryProperties(physicalDevice, memoryProperties);

            surfaceProperties = querySurfaceProperties(physicalDevice, stack);
        }
    }

    static Device autoPickDevice() {
        Device discreteHybrid = null;
        Device discrete = null;
        Device integratedHybrid = null;
        Device integrated = null;
        Device otherHybrid = null;
        Device other = null;

        for (Device device : suitableDevices) {
            int deviceType = device.properties().deviceType();
            boolean hybrid = supportsHybrid(device);

            if (deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                if (hybrid) {
                    if (discreteHybrid == null) {
                        discreteHybrid = device;
                    }
                    break;
                }
                if (discrete == null) {
                    discrete = device;
                }
            } else if (deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                if (hybrid) {
                    if (integratedHybrid == null) {
                        integratedHybrid = device;
                    }
                } else if (integrated == null) {
                    integrated = device;
                }
            } else {
                if (hybrid) {
                    if (otherHybrid == null) {
                        otherHybrid = device;
                    }
                } else if (other == null) {
                    other = device;
                }
            }
        }

        if (discreteHybrid != null) return discreteHybrid;
        if (discrete != null) return discrete;
        if (integratedHybrid != null) return integratedHybrid;
        if (integrated != null) return integrated;
        if (otherHybrid != null) return otherHybrid;
        if (other != null) return other;

        throw new IllegalStateException("Failed to find a suitable GPU");
    }

    public static void createLogicalDevice() {
        try (MemoryStack stack = stackPush()) {

            net.vulkanmod.vulkan.queue.Queue.QueueFamilyIndices indices = findQueueFamilies(physicalDevice);

            int[] uniqueQueueFamilies = indices.unique();

            VkDeviceQueueCreateInfo.Buffer queueCreateInfos = VkDeviceQueueCreateInfo.calloc(uniqueQueueFamilies.length, stack);

            for (int i = 0; i < uniqueQueueFamilies.length; i++) {
                VkDeviceQueueCreateInfo queueCreateInfo = queueCreateInfos.get(i);
                queueCreateInfo.sType(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
                queueCreateInfo.queueFamilyIndex(uniqueQueueFamilies[i]);
                queueCreateInfo.pQueuePriorities(stack.floats(1.0f));
            }

            VkPhysicalDeviceVulkan11Features deviceVulkan11Features = VkPhysicalDeviceVulkan11Features.calloc(stack);
            deviceVulkan11Features.sType$Default();
            deviceVulkan11Features.shaderDrawParameters(device.isDrawIndirectSupported());

            VkPhysicalDeviceVulkan12Features deviceVulkan12Features = VkPhysicalDeviceVulkan12Features.calloc(stack);
            deviceVulkan12Features.sType$Default();
            deviceVulkan12Features.hostQueryReset(device.availableFeatures12.hostQueryReset());

            VkPhysicalDeviceSynchronization2FeaturesKHR synchronization2Features = VkPhysicalDeviceSynchronization2FeaturesKHR.calloc(stack);
            synchronization2Features.sType$Default();
            synchronization2Features.synchronization2(device.availableSync2Features.synchronization2());

            VkPhysicalDeviceFeatures2 deviceFeatures = VkPhysicalDeviceFeatures2.calloc(stack);
            deviceFeatures.sType$Default();
            deviceFeatures.features().samplerAnisotropy(device.availableFeatures.features().samplerAnisotropy());
            deviceFeatures.features().logicOp(device.availableFeatures.features().logicOp());
            deviceFeatures.features().independentBlend(device.availableFeatures.features().independentBlend());
            dualSrcBlendSupported = false;
            if (device.availableFeatures.features().dualSrcBlend()) {
                deviceFeatures.features().dualSrcBlend(true);
                dualSrcBlendSupported = true;
            }
            // TODO: Disable indirect draw option if unsupported.
            deviceFeatures.features().multiDrawIndirect(device.isDrawIndirectSupported());

            // Must not set line width to anything other than 1.0 if this is not supported
            if (device.availableFeatures.features().wideLines()) {
                deviceFeatures.features().wideLines(true);
                VRenderSystem.canSetLineWidth = true;
            }

            if (device.availableFeatures12.samplerFilterMinmax()) {
                deviceVulkan12Features.samplerFilterMinmax(true);
            }
            if (hybridSupported) {
                if (device.availableFeatures.features().shaderStorageImageWriteWithoutFormat()) {
                    deviceFeatures.features().shaderStorageImageWriteWithoutFormat(true);
                }
                if (device.availableFeatures.features().shaderStorageImageExtendedFormats()) {
                    deviceFeatures.features().shaderStorageImageExtendedFormats(true);
                }
                if (device.availableFeatures.features().shaderInt16()) {
                    deviceFeatures.features().shaderInt16(true);
                }
                if (device.availableFeatures12.shaderFloat16()) {
                    deviceVulkan12Features.shaderFloat16(true);
                }
            }
            boolean wantDlss = net.vulkanmod.vulkan.hybrid.HybridConfig.UPSCALER_MODE == net.vulkanmod.vulkan.hybrid.HybridConfig.UpscalerMode.DLSS
                    || net.vulkanmod.vulkan.hybrid.NativeUpscaler.isDlssPluginDetected();
            bufferDeviceAddressEnabled = false;
            rayQuerySupported = false;
            timelineSemaphoreEnabled = false;
            rtCapabilities = RtCapabilities.UNSUPPORTED;
            if (hybridSupported) {
                rtCapabilities = device.queryRtCapabilities(indices);
            }

            boolean enableRt = hybridSupported && rtCapabilities.rayQuerySupported();
            if (enableRt) {
                rayQuerySupported = true;
                deviceVulkan12Features.bufferDeviceAddress(true);
                bufferDeviceAddressEnabled = true;
                if (rtCapabilities.timelineSemaphoreSupported()) {
                    deviceVulkan12Features.timelineSemaphore(true);
                    timelineSemaphoreEnabled = true;
                }
            } else if (hybridSupported
                    && wantDlss
                    && device.availableFeatures12.bufferDeviceAddress()) {
                deviceVulkan12Features.bufferDeviceAddress(true);
                bufferDeviceAddressEnabled = true;
            }

            VkDeviceCreateInfo createInfo = VkDeviceCreateInfo.calloc(stack);
            createInfo.sType$Default();
            createInfo.sType(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
            createInfo.pQueueCreateInfos(queueCreateInfos);
            createInfo.pEnabledFeatures(deviceFeatures.features());
            createInfo.pNext(deviceVulkan11Features);
            createInfo.pNext(deviceVulkan12Features);
            if (device.hasExtension(KHRSynchronization2.VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME)
                    && device.availableSync2Features.synchronization2()) {
                createInfo.pNext(synchronization2Features);
            }

            if (Vulkan.DYNAMIC_RENDERING
                    && device.hasExtension(KHRDynamicRendering.VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)
                    && device.availableDynamicRenderingFeatures.dynamicRendering()) {
                VkPhysicalDeviceDynamicRenderingFeaturesKHR dynamicRenderingFeaturesKHR = VkPhysicalDeviceDynamicRenderingFeaturesKHR.calloc(stack);
                dynamicRenderingFeaturesKHR.sType$Default();
                dynamicRenderingFeaturesKHR.dynamicRendering(true);

                createInfo.pNext(dynamicRenderingFeaturesKHR);
            }

            if (enableRt) {
                VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures =
                        VkPhysicalDeviceAccelerationStructureFeaturesKHR.calloc(stack).sType$Default().accelerationStructure(true);
                createInfo.pNext(asFeatures);

                VkPhysicalDeviceRayQueryFeaturesKHR rqFeatures =
                        VkPhysicalDeviceRayQueryFeaturesKHR.calloc(stack).sType$Default().rayQuery(true);
                createInfo.pNext(rqFeatures);

                if (rtCapabilities.positionFetchSupported()) {
                    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR pfFeatures =
                            VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR.calloc(stack).sType$Default().rayTracingPositionFetch(true);
                    createInfo.pNext(pfFeatures);
                }
                if (rtCapabilities.maintenance1Supported()) {
                    VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR maintFeatures =
                            VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR.calloc(stack).sType$Default().rayTracingMaintenance1(true);
                    createInfo.pNext(maintFeatures);
                }
                if (rtCapabilities.ommSupported()) {
                    VkPhysicalDeviceOpacityMicromapFeaturesEXT ommFeatures =
                            VkPhysicalDeviceOpacityMicromapFeaturesEXT.calloc(stack).sType$Default().micromap(true);
                    createInfo.pNext(ommFeatures);
                }
            }

            HashSet<String> enabledExtensions = new HashSet<>(Vulkan.REQUIRED_DEVICE_EXTENSIONS);

            if (device.hasExtension("VK_KHR_portability_subset")) {
                enabledExtensions.add("VK_KHR_portability_subset");
            }

            // TODO: checkpoint extension
            if (device.hasExtension("VK_AMD_buffer_marker")) {
                enabledExtensions.add("VK_AMD_buffer_marker");
            } else if (device.hasExtension("VK_NV_device_diagnostic_checkpoints")) {
                enabledExtensions.add("VK_NV_device_diagnostic_checkpoints");
            }

            fullScreenExclusiveControl = false;
            if (Vulkan.surfaceCapabilities2Supported) {
                if (device.hasExtension(EXTFullScreenExclusive.VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME)) {
                    enabledExtensions.add(EXTFullScreenExclusive.VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME);
                    fullScreenExclusiveControl = true;
                    Initializer.LOGGER.info("VK_EXT_full_screen_exclusive enabled: opting out of full screen exclusive control");
                }
            }

            if (device.hasExtension("VK_EXT_multi_draw")) {
                enabledExtensions.add("VK_EXT_multi_draw");
            }

            if (hybridSupported) {
                if (enableRt) {
                    enabledExtensions.add(KHRAccelerationStructure.VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
                    enabledExtensions.add(KHRRayQuery.VK_KHR_RAY_QUERY_EXTENSION_NAME);
                    enabledExtensions.add(KHRDeferredHostOperations.VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
                    if (rtCapabilities.positionFetchSupported()) {
                        enabledExtensions.add(KHRRayTracingPositionFetch.VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
                    }
                    if (rtCapabilities.maintenance1Supported()) {
                        enabledExtensions.add(KHRRayTracingMaintenance1.VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
                    }
                    if (rtCapabilities.ommSupported()) {
                        enabledExtensions.add(EXTOpacityMicromap.VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
                    }
                }
                Initializer.LOGGER.info("[DeviceManager] RT capabilities: {}", rtCapabilities.summary());

                if (device.hasExtension(KHRPushDescriptor.VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
                    enabledExtensions.add(KHRPushDescriptor.VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
                }
                for (String ext : net.vulkanmod.vulkan.hybrid.NativeUpscaler.getRequiredDeviceExtensions(
                        Vulkan.getVkInstance(), physicalDevice, wantDlss)) {
                    if (device.hasExtension(ext)) {
                        enabledExtensions.add(ext);
                    } else {
                        Initializer.LOGGER.warn("[DeviceManager] Upscaler requested unsupported device extension: {}", ext);
                    }
                }
            }

            createInfo.ppEnabledExtensionNames(asPointerBuffer(enabledExtensions));

            PointerBuffer pDevice = stack.pointers(VK_NULL_HANDLE);

            int res = vkCreateDevice(physicalDevice, createInfo, null, pDevice);
            Vulkan.checkResult(res, "Failed to create logical device");

            vkDevice = new VkDevice(pDevice.get(0), physicalDevice, createInfo, VK_API_VERSION_1_2);

            graphicsQueue = new GraphicsQueue(stack, indices.graphicsFamily);
            transferQueue = new TransferQueue(stack, indices.transferFamily);
            presentQueue = new PresentQueue(stack, indices.presentFamily);
            computeQueue = new ComputeQueue(stack, indices.computeFamily);

            DeviceManager.enabledExtensions = enabledExtensions;
        }
    }

    private static PointerBuffer getRequiredExtensions() {
        PointerBuffer glfwExtensions = glfwGetRequiredInstanceExtensions();

        if (Vulkan.ENABLE_VALIDATION_LAYERS) {
            MemoryStack stack = stackGet();

            PointerBuffer extensions = stack.mallocPointer(glfwExtensions.capacity() + 1);

            extensions.put(glfwExtensions);
            extensions.put(stack.UTF8(VK_EXT_DEBUG_UTILS_EXTENSION_NAME));

            // Rewind the buffer before returning it to reset its position back to 0
            return extensions.rewind();
        }

        return glfwExtensions;
    }

    private static boolean isDeviceSuitable(Device device) {
        try (MemoryStack stack = stackPush()) {
            Queue.QueueFamilyIndices indices = findQueueFamilies(device.physicalDevice);

            VkExtensionProperties.Buffer availableExtensions = device.extensionProperties;
            boolean extensionsSupported = availableExtensions.stream()
                                                             .map(VkExtensionProperties::extensionNameString)
                                                             .collect(toSet())
                                                             .containsAll(Vulkan.REQUIRED_DEVICE_EXTENSIONS);

            boolean swapChainAdequate = false;

            if (extensionsSupported) {
                SurfaceProperties surfaceProperties = querySurfaceProperties(device.physicalDevice, stack);
                swapChainAdequate = surfaceProperties.formats.hasRemaining() && surfaceProperties.presentModes.hasRemaining();
            }

            VkPhysicalDeviceFeatures supportedFeatures = device.availableFeatures.features();
            boolean anisotropicFilterSupported = supportedFeatures.samplerAnisotropy();

            if (!device.availableSync2Features.synchronization2()
                    || (Vulkan.DYNAMIC_RENDERING && !device.availableDynamicRenderingFeatures.dynamicRendering())) {
                Initializer.LOGGER.warn(
                        "Skipping GPU '{}': missing required feature flags (synchronization2={}, dynamicRendering={})",
                        device.deviceName,
                        device.availableSync2Features.synchronization2(),
                        device.availableDynamicRenderingFeatures.dynamicRendering()
                );
                return false;
            }

            if (supportsHybrid(device) && !supportedFeatures.dualSrcBlend()) {
                Initializer.LOGGER.warn(
                        "GPU '{}' does not support dualSrcBlend; hybrid dual-source translucent pass will be skipped",
                        device.deviceName
                );
            }

            return indices.isSuitable() && extensionsSupported && swapChainAdequate;
        }
    }

    public static VkExtensionProperties.Buffer getAvailableExtension(MemoryStack stack, VkPhysicalDevice device) {
        IntBuffer extensionCount = stack.ints(0);
        vkEnumerateDeviceExtensionProperties(device, (String) null, extensionCount, null);

        VkExtensionProperties.Buffer availableExtensions = VkExtensionProperties.malloc(extensionCount.get(0), stack);
        vkEnumerateDeviceExtensionProperties(device, (String) null, extensionCount, availableExtensions);

        return availableExtensions;
    }

    // Use the optimal most performant depth format for the specific GPU
    // Nvidia performs best with 24 bit depth, while AMD is most performant with 32-bit float
    public static int findDepthFormat(boolean use24BitsDepthFormat) {
        int[] formats = use24BitsDepthFormat ? new int[]
                                               {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT}
                : new int[]{VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT};

        return findSupportedFormat(
                VK_IMAGE_TILING_OPTIMAL,
                VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT,
                formats);
    }

    private static int findSupportedFormat(int tiling, int features, int... formatCandidates) {
        try (MemoryStack stack = stackPush()) {

            VkFormatProperties props = VkFormatProperties.calloc(stack);

            for (int format : formatCandidates) {

                vkGetPhysicalDeviceFormatProperties(physicalDevice, format, props);

                if (tiling == VK_IMAGE_TILING_LINEAR && (props.linearTilingFeatures() & features) == features) {
                    return format;
                } else if (tiling == VK_IMAGE_TILING_OPTIMAL && (props.optimalTilingFeatures() & features) == features) {
                    return format;
                }

            }
        }

        throw new RuntimeException("Failed to find supported format");
    }

    public static String getAvailableDevicesInfo() {
        StringBuilder stringBuilder = new StringBuilder();
        stringBuilder.append("\n");

        if (availableDevices == null) {
            stringBuilder.append("\tDevice Manager not initialized");
            return stringBuilder.toString();
        }

        if (availableDevices.isEmpty()) {
            stringBuilder.append("\tNo available device found");
        }

        for (Device device : availableDevices) {
            stringBuilder.append("\tDevice: %s\n".formatted(device.deviceName));

            stringBuilder.append("\t\tVulkan Version: %s\n".formatted(device.vkVersion));

            stringBuilder.append("\t\t");
            var unsupportedExtensions = device.getUnsupportedExtensions(Vulkan.REQUIRED_DEVICE_EXTENSIONS);
            if (unsupportedExtensions.isEmpty()) {
                stringBuilder.append("All required extensions are supported\n");
            } else {
                stringBuilder.append("Unsupported extension: %s\n".formatted(unsupportedExtensions));
            }
        }

        return stringBuilder.toString();
    }

    public static void destroy() {
        graphicsQueue.cleanUp();
        transferQueue.cleanUp();
        computeQueue.cleanUp();

        vkDestroyDevice(vkDevice, null);
    }

    public static GraphicsQueue getGraphicsQueue() {
        return graphicsQueue;
    }

    public static PresentQueue getPresentQueue() {
        return presentQueue;
    }

    public static TransferQueue getTransferQueue() {
        return transferQueue;
    }

    public static ComputeQueue getComputeQueue() {
        return computeQueue;
    }

    public static VkPhysicalDeviceProperties deviceProperties() {
        return deviceProperties;
    }

    public static VkPhysicalDeviceMemoryProperties memoryProperties() {
        return memoryProperties;
    }

    public static Set<String> enabledExtensions() {
        return enabledExtensions;
    }

    public static SurfaceProperties surfaceProperties() {
        return surfaceProperties;
    }

    public static SurfaceProperties querySurfaceProperties(VkPhysicalDevice device, MemoryStack stack) {
        long surface = Vulkan.getSurface();
        SurfaceProperties details = new SurfaceProperties();

        details.capabilities = VkSurfaceCapabilitiesKHR.malloc(stack);
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, details.capabilities);

        IntBuffer count = stack.ints(0);

        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, count, null);

        if (count.get(0) != 0) {
            details.formats = VkSurfaceFormatKHR.malloc(count.get(0), stack);
            vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, count, details.formats);
        }

        vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, count, null);

        if (count.get(0) != 0) {
            details.presentModes = stack.mallocInt(count.get(0));
            vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, count, details.presentModes);
        }

        return details;
    }

    public static class SurfaceProperties {
        public VkSurfaceCapabilitiesKHR capabilities;
        public VkSurfaceFormatKHR.Buffer formats;
        public IntBuffer presentModes;
    }

}
