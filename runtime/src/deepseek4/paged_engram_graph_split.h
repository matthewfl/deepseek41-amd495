#pragma once
#include "ggml-impl.h"
#include <algorithm>
#include <array>
namespace luce::common {
// Cached once by the ORIGINAL graph owner. No fixed index or hot walk.
inline int paged_engram_prefix_cut(ggml_cgraph *graph, const ggml_tensor *keys) {
    if (!graph || !keys || graph->n_nodes < 1 || graph->n_nodes > 8192) return 0;
    // Bounded 64 KiB stack scratch; no unpriced heap owner or retained cache.
    std::array<const ggml_tensor *, 8193> dependent{};
    size_t count = 1;
    dependent[0] = keys;
    const auto contains = [&](const ggml_tensor *tensor) {
        return std::find(dependent.begin(), dependent.begin() + count, tensor) != dependent.begin() + count;
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto *node = graph->nodes[i];
        bool reads = contains(node);
        for (const auto *source : node->src) if (source && contains(source)) reads = true;
        if (node->view_src && contains(node->view_src)) reads = true;
        if (!reads) continue;
        const bool metadata = node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
        if (!metadata) return i;
        dependent[count++] = node;
    }
    return 0;
}
inline constexpr bool paged_engram_split_owned_round(bool transaction, bool deferred, bool snapshots,
        bool snapshot_owner, bool monolithic, bool early_cohort, int rows) {
    return transaction && deferred && snapshots && snapshot_owner && monolithic && early_cohort && rows >= 2 && rows <= 5;
}
}
