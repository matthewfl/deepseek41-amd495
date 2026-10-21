#pragma once
#include "ggml-backend.h"
#include <cstddef>
namespace luce::common {
struct DSparkDrafter;
struct DSparkGraphArenaEstimate {
    size_t arena_bytes = 0;
    size_t metadata_bytes = 0;
    size_t metadata_used_bytes = 0;
    size_t transport_bytes = 0; // PinnedStage request, including its 1 MiB floor; page rounding is separate.
    size_t graph_nodes = 0;
};
// Non-executing estimate of the same draft graph used by serving. The supplied
// drafter owns only immutable tensor descriptors in core.ctx; no payload is read.
// context_rows is the graph's allocated width (after fixed-window policy).
// Cluster splitting and retained diagnostic taps are not qualified.
// Projected context windows and draft weights are separate persistent owners.
// This result excludes context projection, Markov/head graphs and kernel pools.
DSparkGraphArenaEstimate deepseek4_size_dspark_draft_graph(
    const DSparkDrafter &, int context_rows, bool projected_context,
    ggml_backend_buffer_type_t);
} // namespace luce::common
