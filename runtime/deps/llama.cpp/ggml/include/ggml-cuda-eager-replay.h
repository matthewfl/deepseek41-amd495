#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
#include <memory>
#include <cstdint>
// Experimental synchronous-call scope. The caller proves all indirect weights
// remain resident and owns this lease through graph_compute's completion drain.
// This does not validate the type behind an opaque caller-supplied lease.
GGML_BACKEND_API bool ggml_backend_cuda_eager_replay_begin(ggml_backend_t backend,
    ggml_cgraph *graph, std::shared_ptr<const void> resident_lease);
GGML_BACKEND_API void ggml_backend_cuda_eager_replay_end(ggml_backend_t backend);
struct ggml_cuda_eager_replay_stats {
    uint64_t captures=0, replays=0, warmups=0, evictions=0, key_misses=0, fallbacks=0;
    uint64_t scope_eligible=0, graph_nodes=0;
    const char *last_fallback="none", *last_eviction="none";
};
GGML_BACKEND_API bool ggml_backend_cuda_eager_replay_get_stats(ggml_backend_t backend,
    ggml_cuda_eager_replay_stats *stats);
#endif
