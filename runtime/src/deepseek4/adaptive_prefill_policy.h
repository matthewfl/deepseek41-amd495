#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace luce::common {
// A proved shape can exceed a fixed execution resource without invalidating
// other shapes. Only this expected limit may be skipped during prewarming.
struct WorkspaceProfileResourceLimit : std::runtime_error {
    using std::runtime_error::runtime_error;
};
inline void ds41_require_workspace_kernel_pool(uint64_t required, uint64_t admitted) {
    if (required > admitted)
        throw WorkspaceProfileResourceLimit("operating workspace exceeds the admitted kernel pool");
}
template<class Proof> bool ds41_prewarm_workspace_profile(Proof &&prove) {
    try { prove(); return true; }
    catch (const WorkspaceProfileResourceLimit &) { return false; }
}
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
    if (p.hybrid || p.cluster)
        return "adaptive staged prefill initially supports local monolithic execution";
    return nullptr;
}
inline bool ds41_stager_selection_slice_valid(int columns, int ceiling, int first, int count) {
    return columns > 0 && columns <= ceiling && first >= 0 && count >= 0 &&
        first <= columns && count <= columns-first;
}
// A completed staged prefix still needs its final prompt row to produce
// logits. It must not wait behind another request's entire bulk prefill.
inline bool ds41_stager_yield_to_gathered(bool bulk_pending, bool decode_due,
        bool has_decoders, bool ready_prompt_tail, bool packed_cohort_active) {
    return bulk_pending && !packed_cohort_active &&
        (ready_prompt_tail || (decode_due && has_decoders));
}
// Canonical prefix boundary for sharing ONE physical stager. Preserve at
// least six rows in each bulk segment, including the final short remainder.
inline int ds41_prefill_quantum_endpoint(int restored, int prefix, int quantum) {
    if (restored < 0 || prefix <= restored || quantum < 12 || prefix-restored < 6)
        throw std::invalid_argument("invalid prefill service quantum");
    const int remaining = prefix - restored;
    if (remaining <= quantum) return prefix;
    int rows = quantum;
    if (remaining - rows < 6) rows -= 6 - (remaining - rows);
    return restored + rows;
}
enum class WorkspaceReadiness { ready, proof_pending, owner_draining, memory_pressure, profile_exhausted };

// Include an existing physical deficit: saturated headroom alone loses it.
inline bool ds41_workspace_profile_fits(uint64_t capacity, uint64_t current,
        uint64_t headroom, uint64_t deficit, uint64_t optional) {
    if (deficit > optional) { deficit -= optional; optional = 0; }
    else { optional -= deficit; deficit = 0; }
    if (capacity <= current) {
        const auto saving = current-capacity;
        return deficit <= saving || deficit-saving <= headroom;
    }
    if (deficit) return false;
    const auto growth = capacity-current;
    return growth <= headroom || growth-headroom <= optional;
}

struct Ds41WorkspaceDemand {
    uint32_t history = 128;
    bool images = false;
    void include(uint32_t required, bool image) {
        history = std::max(history, required);
        images = images || image;
    }
};
// Preferred growth amortizes allocation work; it must not make a request
// depend on spare memory for tokens that were never requested.
inline std::vector<uint32_t> ds41_workspace_history_candidates(
        uint32_t required, uint32_t admitted, uint32_t maximum) {
    if (!maximum || required > maximum || admitted > maximum)
        throw std::out_of_range("invalid workspace history requirement");
    uint32_t history = std::max(admitted, uint32_t(128));
    history = std::min(history, maximum);
    while (history < required)
        history = uint32_t(std::min(uint64_t(maximum), uint64_t(history) * 2));
    std::vector<uint32_t> candidates{history};
    if (required > admitted) {
        const uint32_t tight = uint32_t(std::min(uint64_t(maximum),
            (uint64_t(required) + 8191) / 8192 * 8192));
        if (tight < history) candidates.push_back(tight);
    }
    return candidates;
}
// Exhausting row retries must also shed speculative history capacity.
inline uint32_t ds41_workspace_retry_history(uint32_t required, uint32_t history,
        int rows, uint64_t elapsed_ms) {
    if (elapsed_ms < 2000 || rows > 128 || required >= history) return 0;
    const uint32_t tight = uint32_t(std::min(uint64_t(history),
        (uint64_t(required) + 8191) / 8192 * 8192));
    return tight < history ? tight : 0;
}
// Proof discovery and funding retries use the same producer-supported row
// classes. A wide preference must not hide affordable matrix batches by
// jumping directly to the small memory-pressure fallback.
inline std::vector<int> ds41_workspace_row_candidates(int maximum) {
    if(maximum<128)throw std::invalid_argument("invalid workspace row ceiling");
    std::vector<int> rows{maximum};
    for(int row : {4096,3072,2048,512,256,128})
        if(row<maximum)rows.push_back(row);
    return rows;
}
// Optional bytes can remain held by a retired graph or asynchronous owner.
// A preferred profile must not wait indefinitely on that optimistic credit.
inline int ds41_workspace_retry_rows(int rows, uint64_t elapsed_ms) {
    if (elapsed_ms < 2000 || rows <= 128) return 0;
    const auto candidates=ds41_workspace_row_candidates(rows);
    return candidates.size()>1 ? candidates[1] : 0;
}
// Yielded workspace rows are a temporary memory policy, not a permanent
// throughput ceiling. Only new bulk-prefill admission may reclaim them;
// ordinary decode/history growth must preserve the existing row class.
inline int ds41_workspace_preferred_rows(int warm, int admitted, int chunk,
                                        bool bulk_prefill, bool images) {
    if (warm < 6 || admitted < 6) throw std::invalid_argument("invalid workspace rows");
    if (images) return warm;
    // Startup admission reflects the original expert footprint, not the
    // capacity available after compact replacements have released memory.
    // This is only a sizing preference: callers still require a complete
    // allocation proof and current physical-memory admission before growth.
    const int preferred = chunk > 0 ? chunk : warm;
    if (bulk_prefill) return preferred;
    return std::min(preferred, admitted);
}
// Retain the affordable part of an existing bank when a smaller cached
// graph is selected. A transient deficit must not surrender the entire bulk
// reservation. Real pressure or deliberate history reduction yields all excess.
inline uint64_t ds41_workspace_fallback_capacity(uint64_t current, uint64_t minimum,
        uint32_t current_history, uint32_t next_history, bool pressure,
        uint64_t deficit) {
    if (minimum>current) throw std::invalid_argument("fallback cannot grow workspace");
    if (pressure || next_history<current_history) return minimum;
    return std::max(minimum,current-std::min(current,deficit));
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
