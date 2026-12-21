#include "ffx_provider.h"
#include "ffx_provider_fsr3upscale.h"

const ffxProvider* GetffxProvider(ffxStructType_t descType, uint64_t overrideId, void* /*device*/) {
    if (!ffxProvider_FSR3Upscale::Instance.CanProvide(descType)) {
        return nullptr;
    }
    if (overrideId != 0 && overrideId != ffxProvider_FSR3Upscale::Instance.GetId()) {
        return nullptr;
    }
    return &ffxProvider_FSR3Upscale::Instance;
}

const ffxProvider* GetAssociatedProvider(ffxContext* context) {
    if (context == nullptr || *context == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<const InternalContextHeader*>(*context)->provider;
}

uint64_t GetProviderCount(ffxStructType_t descType, void* /*device*/) {
    return ffxProvider_FSR3Upscale::Instance.CanProvide(descType) ? 1 : 0;
}

uint64_t GetProviderVersions(
        ffxStructType_t descType, void* /*device*/, uint64_t capacity, uint64_t* versionIds, const char** versionNames) {
    if (!ffxProvider_FSR3Upscale::Instance.CanProvide(descType) || capacity == 0) {
        return 0;
    }
    if (versionIds != nullptr) {
        versionIds[0] = ffxProvider_FSR3Upscale::Instance.GetId();
    }
    if (versionNames != nullptr) {
        versionNames[0] = ffxProvider_FSR3Upscale::Instance.GetVersionName();
    }
    return 1;
}
