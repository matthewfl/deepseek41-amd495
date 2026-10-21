#pragma once
#include <initializer_list>
#include <utility>

namespace luce::common {
// These grouped expert kernels are qualified only for the legacy dense
// verifier. Never introduce an environment setting which paged admission
// correctly rejects. Explicit settings remain untouched and are validated.
// Returns the default whose installation failed, or nullptr on success.
template <class Get, class Set>
const char * apply_dspark_grouped_mmid_defaults(bool speculative, bool paged,
                                              bool qualified_wave32, Get get, Set set) {
    if (!speculative || paged || !qualified_wave32) return nullptr;
    for (const auto & entry : {std::pair{"LUCE_MMID_GROUPED", "1"},
                               std::pair{"LUCE_MMID_GROUPED_TYPES", "16"}}) {
        if (!get(entry.first) && set(entry.first, entry.second) != 0) return entry.first;
    }
    return nullptr;
}

// Shared by real V4.1 admission and the model-free configuration regression.
// The caller applies this guard only to paged V4.1 configurations.
template <class Enabled>
const char * ds41_paged_unqualified_kernel_switch(Enabled enabled) {
    constexpr const char * unqualified[] = {
        "LUCE_DS4_TP_GROUPED_MMVQ", "LUCE_MOE_TP_GROUPED_MMVQ", "LUCE_MMID_GROUPED",
        "LUCE_DS4_TP_NATIVE_ROUTE_WIDTH", "LUCE_DS4_TP_MASKED_ROUTES",
        "LUCE_DS4_TP_BATCH_SPLIT_COPIES", "GGML_CUDA_BATCH_PEER_COPIES", "GGML_BATCH_PEER_COPIES",
        "LUCE_DS4_TP_DEVICE_JOIN", "LUCE_MOE_TP_DEVICE_JOIN", "LUCE_DS4_TP_DEVICE_JOIN_SPLIT",
        "LUCE_DS4_TP_FUSED_HC_JOIN", "LUCE_DS4_TP_ROUTE_PREFORK", "LUCE_MOE_TP_ROUTE_PREFORK",
        "LUCE_DS4_TP_COARSE_OWNER", "LUCE_MOE_TP_COARSE_OWNER", "LUCE_DS4_TP_MAIN_ROUTE_WEIGHTS",
        "LUCE_CUDA_MMVQ_MOE_ROWS_PER_BLOCK",
    };
    for (const char * name : unqualified)
        if (enabled(name)) return name;
    return nullptr;
}
} // namespace luce::common
