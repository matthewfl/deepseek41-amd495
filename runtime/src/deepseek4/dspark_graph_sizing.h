#pragma once
#include "ggml-backend.h"
#include "common/graph_kernel_scratch.h"
#include <cstddef>
namespace luce::common {
struct DSparkDrafter;
inline constexpr size_t DSparkContextProjectionGraphSlots = 8;
// Per-shape retained graph owner. Slots1..7 retain their matching column count;
// slot0 retains the latest larger shape. Sum simultaneous cached arenas and
// metadata, then add ONE shared transport owner at its largest visited size.
// Serialized execution does not release those graph owners. Persistent projected
// windows, draft/head graphs and kernel-pool allocations remain separate.
struct DSparkContextProjectionArenaEstimate {
    size_t arena_bytes = 0;
    size_t metadata_bytes = 0;
    size_t metadata_used_bytes = 0;
    size_t transport_bytes = 0;
    size_t graph_nodes = 0;
    GraphKernelScratchEstimate kernel_scratch;
    size_t cache_slot = 0;
};
DSparkContextProjectionArenaEstimate deepseek4_size_dspark_context_projection(
    const DSparkDrafter &, int columns, ggml_backend_buffer_type_t);
struct DSparkGraphArenaEstimate {
    size_t arena_bytes = 0;
    size_t metadata_bytes = 0;
    size_t metadata_used_bytes = 0;
    size_t transport_bytes = 0; // PinnedStage request, including its 1 MiB floor; page rounding is separate.
    size_t graph_nodes = 0;
    GraphKernelScratchEstimate kernel_scratch;
};
// Non-executing estimate of the same draft graph used by serving. The supplied
// drafter owns only immutable tensor descriptors in core.ctx; no payload is read.
// context_rows is the graph's allocated width (after fixed-window policy).
// Cluster splitting and retained diagnostic taps are not qualified.
// Projected context windows and draft weights are separate persistent owners.
// This result excludes context projection and Markov/head graphs. Kernel pool
// bounds are separate in kernel_scratch; incomplete results are diagnostic only.
DSparkGraphArenaEstimate deepseek4_size_dspark_draft_graph(
    const DSparkDrafter &, int context_rows, bool projected_context,
    ggml_backend_buffer_type_t);
} // namespace luce::common
