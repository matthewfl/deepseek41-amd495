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
    uint64_t hip_nodes_last=0;
    uint64_t hip_nodes_max=0;
    uint64_t hip_nodes_current=0;
    uint64_t hip_nodes_peak=0;
    uint64_t live_execs_current=0;
    uint64_t live_execs_peak=0;
    uint64_t signature_bytes_current=0;
    uint64_t signature_bytes_peak=0;
    uint64_t signature_capacity_current=0;
    uint64_t signature_capacity_peak=0;
    uint64_t evicted_signatures_lru=0;
    uint64_t evicted_execs_lru=0;
    uint64_t evicted_signatures_range=0;
    uint64_t evicted_execs_range=0;
    uint64_t evicted_signatures_arena=0;
    uint64_t evicted_execs_arena=0;
    uint64_t evicted_signatures_provider=0;
    uint64_t evicted_execs_provider=0;
    uint64_t evicted_signatures_other=0;
    uint64_t evicted_execs_other=0;
    const char *last_fallback="none", *last_eviction="none";
};
GGML_BACKEND_API bool ggml_backend_cuda_eager_replay_get_stats(ggml_backend_t backend,
    ggml_cuda_eager_replay_stats *stats);
#endif
