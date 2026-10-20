#pragma once
namespace luce::common {
struct AdaptivePrefillProfile {
    bool staggered = false, dense = false, monolithic = false, gpu_hc = false,
         device_residual = false;
    bool hybrid = false, cluster = false, images = false;
};
// Call BEFORE acquiring a stager permit, allocating state or publishing any
// cache/buffer pointer. The CPU HC fallback does not maintain this resumable
// canonical device handoff; silently selecting it would feed zero/stale HC.
inline const char *ds41_stager_profile_error(const AdaptivePrefillProfile &p) noexcept {
    if (!p.staggered)
        return "adaptive staged prefill requires DS4.1 staggered HC";
    if (!p.dense || !p.monolithic)
        return "adaptive staged prefill requires the qualified dense monolithic profile";
    if (!p.gpu_hc || !p.device_residual)
        return "resumable device handoff requires GPU HC AND device residual; CPU fallback is "
               "unsupported";
    if (p.hybrid || p.cluster || p.images)
        return "adaptive staged prefill initially supports local text-only monolithic execution";
    return nullptr;
}
} // namespace luce::common
