#pragma once
#include "ggml-backend.h"
#include "graph_kernel_scratch.h"
#include <cstddef>
namespace luce::common {
struct DraftWeights;
enum class DSparkHeadGraphMode { greedy_chain, sampling_chain, fallback_step };
struct DSparkHeadGraphEstimate {
    size_t arena_bytes = 0;
    size_t metadata_bytes = 0;
    size_t metadata_used_bytes = 0;
    size_t pinned_stage_bytes = 0;
    size_t host_logits_bytes = 0;
    size_t graph_nodes = 0;
    GraphKernelScratchEstimate kernel_scratch;
};
// Normal unsplit profile, candidates1..4. Each mode has a DISTINCT retained
// allocator/metadata owner; output-mode changes do not retire the other modes.
// Estimates are fresh per-shape capacities: retain the maximum visited arena
// and metadata size for EACH owner, rather than the latest shape or one global max.
// Only greedy_chain owns pinned staging. Sampling's host_logits_bytes is its
// local full-logits readback, excluding caller-owned top-K outputs/hidden state.
// Fallback-step executes one correction at a time, independent of chain length.
// External immutable weights are separate owners. kernel_scratch reports the
// separate pool bound; an incomplete estimate cannot be used for admission.
DSparkHeadGraphEstimate dspark_size_head_graph(const DraftWeights &, ggml_tensor *lm_head,
    int candidates, DSparkHeadGraphMode, bool confidence, bool logit_margin,
    ggml_backend_buffer_type_t, ggml_tensor *packed_vocab = nullptr, int vocab_candidates = 0);
inline constexpr size_t DSparkHiddenLogitsMetadataBytes = size_t(32) << 20;
struct DSparkHiddenLogitsGraph {
    ggml_cgraph *graph = nullptr;
    ggml_tensor *hidden = nullptr;
    ggml_tensor *logits = nullptr;
};
// Caller owns ctx; this defines the production hidden->logits graph only.
DSparkHiddenLogitsGraph dspark_define_hidden_logits_graph(
    ggml_context *ctx, ggml_tensor *lm_head, int hidden_size, int rows);
// Separate ephemeral graph owner; its host logits can outlive the graph.
DSparkHeadGraphEstimate dspark_size_hidden_logits_graph(
    ggml_tensor *lm_head, int rows, ggml_backend_buffer_type_t);
}
