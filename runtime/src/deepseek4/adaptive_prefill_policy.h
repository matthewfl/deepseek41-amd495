#pragma once
#include <algorithm>
#include <stdexcept>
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
inline bool ds41_stager_selection_slice_valid(int columns, int ceiling, int first, int count) {
    return columns > 0 && columns <= ceiling && first >= 0 && count >= 0 &&
        first <= columns && count <= columns-first;
}
// Stop exactly at an optional checkpoint, without leaving a 1..5 row
// fragment that the grouped bulk operator cannot execute.
inline int ds41_stager_chunk_rows(int position, int prefix, int checkpoint,
                                  bool decoders, int internal_maximum = 8192) {
    if (internal_maximum < 6 || internal_maximum > 8192)
        throw std::invalid_argument("invalid admitted prefill chunk ceiling");
    if (position < 0 || position >= prefix ||
        (checkpoint && (checkpoint < 6 || checkpoint > prefix - 6)))
        throw std::invalid_argument("invalid staged prefix checkpoint geometry");
    const int stop = checkpoint > position ? checkpoint : prefix;
    const int maximum = decoders ? std::min(internal_maximum, 512) : internal_maximum;
    int rows = std::min(stop - position, maximum);
    const int tail = stop - position - rows;
    if (tail > 0 && tail < 6)
        rows -= 6 - tail;
    if (rows < 6)
        throw std::invalid_argument("staged chunk requires at least six rows");
    return rows;
}
} // namespace luce::common
