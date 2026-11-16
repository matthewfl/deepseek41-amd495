#include "verifier_sizing_pages.h"
#include "adaptive_prefill_stager.h"
#include "selected_id_capture.h"
#include "raw_ring_tail_graph.h"
#include "adaptive_prefill_boundary_layout.h"
#include "mxfp8_hilo_projection.h"
#include "column_projection.h"
#include "startup_execution_profile.h"
#include "paged_attention_mask.h"
#include "paged_indexer_mask.h"
#include "ffn_route_capture.h"
#include "serial_bulk_histogram.h"
#include "fast_expert_demand.h"
#include "deepseek4_indexer_policy.h"
#include "deepseek4_vocab.h"
#include "paged_mtp_target_memory.h"
#include "paged_verifier_working_set.h"
#include "prepared_model_descriptors.h"
#include "mtp_kernel_scratch_accumulator.h"
#include "dspark_graph_sizing.h"
#include "deepseek4_verification_sizing.h"
#include "deepseek4_prefill_sizing.h"
#include "adaptive_prefill_layout.h"
#include "packed_prefill_ffn_graph.h"
#include "adaptive_prefill_layer_boundary.h"
#include "adaptive_prefill_policy.h"
#include "adaptive_paged_policy.h"
#include "deepseek4_prefill_owners.h"
#include "prefill_arena_guard.h"
#include "adaptive_ffn_graph_bindings.h"
#include "deepseek4_paged_prefix.h"
#include "paged_gather_upload.h"
#include "paged_shared_maps.h"
#include "paged_step_alias.h"
#include "paged_engram_worker.h"
#include "paged_engram_graph_split.h"
#include "dspark_context_geometry.h"
#include "deepseek4_paged_observation.h"
#include "common/admitted_host_payload.h"
#include "prefill_residual_policy.h"
#include "engram_read_ahead.h"
#include "../common/numeric_upload_layout.h"
#include "sequence_quality_ggml_allocation.h"
#include "adaptive_prefill_policy.h"
#include "common/mandatory_workspace_bank.h"
#include "sequence_quality_step_graph.h"
#include "diagnostic_workspace_plan.h"
#include "shared_immutable_array.h"
#include "common/pinned_graph_metadata.h"
#include "common/reusable_graph_metadata.h"
#include "common/graph_workspace_store.h"
#include "common/pinned_ggml_context.h"
#include <map>
#include <openssl/evp.h>
#include <unordered_map>
#include <filesystem>
#include <fstream>
#include <mutex>
// DeepSeek V4 Flash ggml compute graph builder.
//
// Implements the full forward pass using ggml ops:
//   1. HC pre (Sinkhorn-normalized residual stream mixing)
//   2. MLA attention (low-rank Q, single KV head, grouped output)
//   3. KV compression (learned gate+kv pooling, RoPE on compressed rows)
//   4. Indexer (top-k selective attention over compressed KV)
//   5. HC post (update residual streams)
//   6. MoE FFN (hash routing + top-k + shared expert + clamped SwiGLU)

#include "common/borrowed_graph_input.h"
#include "deepseek4_internal.h"
#include "deepseek4_prefill_plan.h"
#include "deepseek4_cluster.h"
#include "cluster/cluster_config.h"
#include "deepseek4_norm.h"
#include "hc_function_weights.h"
#include "deepseek4_image_policy.h"
#include "deepseek4_vision.h"
#include "common/blocking_row_pool.h"
#include "deepseek4_hc_cuda.h"
#include "deepseek4_roctx.h"
#include "deepseek4_page_layout.h"
#include "internal.h"
#include "../common/step_graph.h"
#include "../common/borrowed_graph_input.h"
#include "../common/reserve_graph_arena.h"
#include "../common/immutable_graph_input_pool.h"
#include "../common/cuda_graph_overrides.h"
#include "../common/dynamic_backend.h"
#include "../common/moe_expert_compute.h"
#include "../common/moe_hybrid_expert_cache.h"
#include "../common/moe_hybrid_ffn_eval.h"
#include "../common/moe_hybrid_routing_stats.h"
#if defined(LUCE_BACKEND_HIP)
#include "adaptive_mixed_registry.h"
#endif
#include "../common/moe_hybrid_stream.h"
#include "../common/moe_hybrid_types.h"
#include "../common/pinned_stage.h"
#include "../common/host_stream_flag.h"

#include "prefill_initial_hc.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#if defined(LUCE_BACKEND_HIP)
#include "ggml-cuda-eager-replay.h"
#endif

#include <set>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <mutex>
#include <functional>
#include <limits>
#include <string>
#include <memory>
#include <utility>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace luce::common {
// Refund only after the corresponding host allocation has actually retired.
// Object addresses remain valid until their enclosing roster is destroyed.
template<class T> static void quality_retire_host_vector(std::vector<T> &values){
    std::vector<T>().swap(values);
    if(sequence_quality_allocation)sequence_quality_allocation->release(&values);
}


ggml_tensor * deepseek4_preserve_raw_rows(
        ggml_context * ctx, ggml_tensor * raw_kv, ggml_tensor * rows) {
    GGML_ASSERT(raw_kv && ggml_is_matrix(raw_kv));
    GGML_ASSERT(raw_kv->type == GGML_TYPE_F16 || raw_kv->type == GGML_TYPE_F32);
    GGML_ASSERT(rows && rows->type == GGML_TYPE_I32 && ggml_is_vector(rows));
    GGML_ASSERT(rows->ne[0] > 0 && rows->ne[0] <= raw_kv->ne[1]);
    // Cached graphs advance around the ring without changing their topology.
    // Read the same runtime indices used by the upcoming set_rows, rather
    // than baking the first step's physical offsets into view nodes.
    auto * saved = ggml_get_rows(ctx, raw_kv, rows);
    // GET_ROWS returns F32. Round-trip only this q-row suffix to retain native
    // F16 verification; do not convert the full raw/compressed cache.
    return raw_kv->type == GGML_TYPE_F16
        ? ggml_cast(ctx, saved, GGML_TYPE_F16) : saved;
}

ggml_tensor * deepseek4_indexed_attention_rows(
        ggml_context * ctx, ggml_tensor * compressed_topk,
        int compressed_rows, int preserved_rows) {
    GGML_ASSERT(compressed_topk && compressed_topk->type == GGML_TYPE_I32);
    GGML_ASSERT(compressed_rows >= 0 && preserved_rows >= 0);
    if (preserved_rows == 0) return compressed_topk;
    // ARANGE uses F32, so its integer endpoints must be exactly representable.
    GGML_ASSERT((int64_t) compressed_rows + preserved_rows <= (1 << 24));
    auto * saved = ggml_cast(ctx, ggml_arange(
        ctx, (float) compressed_rows, (float) (compressed_rows + preserved_rows),
        1.0f), GGML_TYPE_I32);
    auto * shape = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, preserved_rows, compressed_topk->ne[1]);
    saved = ggml_repeat(ctx, saved, shape);
    // The suffix is not part of the learned top-k competition. Append all of
    // it to each lane's row list; the existing causal mask hides overwritten,
    // not-yet-written and future rows. No host binding is needed on replay.
    return ggml_concat(ctx, compressed_topk, saved, 0);
}

namespace {
static int ds41_binary_indexer_candidates() {
    static const int value=[] {
        const char *raw=std::getenv("LUCE_DS41_INDEXER_BINARY_CANDIDATES");
        if(!raw || !*raw) return 0;
        char *end=nullptr; const long parsed=std::strtol(raw,&end,10);
        if(!end || *end || parsed<0 || parsed>65536) {
            std::fprintf(stderr,"[ds41-indexer] invalid candidates=%s; preserving exact scorer\n",raw);
            return 0;
        }
        // Packing is constructed only in the eligible binary-candidate path
        // below. Exact scoring reads canonical F16 keys directly; this is a
        // policy diagnostic, never a claim that a pack kernel actually ran.
        std::fprintf(stderr,"[ds41-indexer] mode=%s candidates=%ld max_query_columns=5 "
            "candidate_producer_exact=1 binary_candidate_pack_enabled=%d\n",
            parsed?"binary":"exact",parsed,parsed > 0);
        return int(parsed);
    }();
    return value;
}
// Called only after an actual successful graph execution, including replay.
// Statistics count scorer work, not attention KV reads or model token count.
static void ds41_record_indexer_graph(ggml_cgraph *graph) {
    const char *audit=std::getenv("LUCE_DS41_INDEXER_AUDIT");
    if(!ds41_binary_indexer_candidates() && !(audit && std::strcmp(audit,"1")==0))return;
    static std::atomic<uint64_t> binary_calls{0},binary_queries{0},binary_pairs{0},rerank_pairs{0},packed_rows{0};
    static std::atomic<uint64_t> exact_calls{0},exact_queries{0},exact_pairs{0},forward_calls{0};
    bool seen=false, first_binary=false;
    for(int i=0;i<ggml_graph_n_nodes(graph);++i) {
        const auto *node=ggml_graph_node(graph,i);
        if(node->op==GGML_OP_DS41_INDEXER_PACK) {packed_rows+=uint64_t(node->src[0]->ne[1]);seen=true;}
        if(node->op==GGML_OP_DS41_INDEXER_TOPK) {
            const auto queries=uint64_t(node->src[0]->ne[2]);
            const auto rows=uint64_t(node->src[5]?node->src[5]->ne[0]:node->src[2]->ne[1]);
            if(++binary_calls==1)first_binary=true;
            binary_queries+=queries;binary_pairs+=rows*queries;
            int32_t shortlist=0;
            std::memcpy(&shortlist,node->op_params+2,sizeof(shortlist));
            rerank_pairs+=uint64_t(shortlist)*queries;seen=true;
        } else if(node->op==GGML_OP_DS4_INDEXER_SCORE) {
            const auto queries=uint64_t(node->src[0]->ne[2]);
            const auto rows=uint64_t(node->src[4]?node->src[4]->ne[0]:node->src[2]->ne[1]);
            ++exact_calls;exact_queries+=queries;exact_pairs+=rows*queries;seen=true;
        }
    }
    if(!seen)return;
    ++forward_calls;
    if(first_binary || forward_calls==1 || (audit && std::strcmp(audit,"1")==0) || forward_calls%64==0)
        std::fprintf(stderr,"[ds41-indexer] executed_binary_calls=%llu binary_query_columns=%llu "
            "binary_key_query_pairs=%llu exact_rerank_pairs=%llu packed_key_rows=%llu "
            "fallback_exact_calls=%llu exact_query_columns=%llu exact_key_query_pairs=%llu\n",
            (unsigned long long)binary_calls,(unsigned long long)binary_queries,
            (unsigned long long)binary_pairs,(unsigned long long)rerank_pairs,
            (unsigned long long)packed_rows,(unsigned long long)exact_calls,
            (unsigned long long)exact_queries,(unsigned long long)exact_pairs);
}

static bool ds4_severe_pressure_cancel(const DeepSeek4Weights &weights) {
#if defined(LUCE_BACKEND_HIP)
    return weights.adaptive_runtime && weights.adaptive_runtime->inference_poisoned();
#else
    (void)weights;return false;
#endif
}
using Ds4TimingClock = std::chrono::steady_clock;

static uint64_t ds4_elapsed_us(Ds4TimingClock::time_point start,
                               Ds4TimingClock::time_point end) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

static bool ds4_env_flag(const char * name) {
    const char * value = std::getenv(name);
    return value && value[0] && std::strcmp(value, "0") != 0;
}

// LUCE_DS4_ENGRAM_DEVICE=1: layer-major prefill applies Engram on the device
// residual and reads each band's Engram rows once for both Engram layers.
static bool ds4_engram_on_device() {
    static const bool enabled = ds4_env_flag("LUCE_DS4_ENGRAM_DEVICE");
    return enabled;
}

// F32 key/value-side accumulation protects the short-context quality baseline
// while still avoiding a full-cache F16 -> F32 conversion once attention is
// large enough for that conversion to dominate verifier time.
static constexpr int DS4_FUSED_VERIFY_F16_F32_KV_MAX_ATTN = 512;

static int ds4_effective_expert_count(const DeepSeek4Weights & w) {
    int requested = w.routed_expert_top_k;
    if (const char * value = std::getenv("LUCE_DS4_TOPK")) {
        const int env_requested = std::atoi(value);
        if (env_requested > 0) requested = env_requested;
    }
    const int effective = requested > 0 && requested < w.n_expert_used
        ? requested
        : w.n_expert_used;
    static std::atomic<bool> logged{false};
    if (effective != w.n_expert_used && !logged.exchange(true)) {
        std::fprintf(stderr,
                     "[deepseek4] effective routed experts=%d "
                     "(checkpoint=%d; hash and learned layers)\n",
                     effective, w.n_expert_used);
    }
    return effective;
}

static size_t ds4_attn_step_meta_size(int n_tokens) {
    size_t arena_size = 48 * 1024 * 1024;
    if (n_tokens >= 512) {
        arena_size += (size_t)n_tokens * 32 * 1024;
    }
    return arena_size;
}

static size_t ds4_attn_step_graph_size(int n_tokens) {
    if (n_tokens <= 1) {
        return 2048;
    }
    if (n_tokens <= 512) {
        return 32768;
    }
    if (n_tokens <= 1024) {
        return 131072;
    }
    if (n_tokens <= 2048) {
        return 262144;
    }
    if (n_tokens <= 4096) {
        return 524288;
    }
    return 1048576;
}

template <typename Fn>
static void ds4_parallel_for_tokens(int n_tokens, int min_parallel_tokens, Fn && fn) {
    if (n_tokens <= min_parallel_tokens) {
        fn(0, n_tokens);
        return;
    }

    unsigned nth = std::thread::hardware_concurrency();
    if (nth == 0) nth = 4;
    if (nth > 8) nth = 8;
    if ((int)nth <= 1) {
        fn(0, n_tokens);
        return;
    }

    const int chunk = std::max(1, (n_tokens + (int)nth - 1) / (int)nth);
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve(nth);
    for (unsigned i = 0; i < nth; ++i) {
        pool.emplace_back([&]() {
            for (;;) {
                const int begin = next.fetch_add(chunk);
                if (begin >= n_tokens) {
                    break;
                }
                const int end = std::min(begin + chunk, n_tokens);
                fn(begin, end);
            }
        });
    }
    for (auto & th : pool) {
        th.join();
    }
}

static void add_ffn_telemetry(DeepSeek4StepTelemetry * dst,
                              const MoeHybridFfnTelemetry & src) {
    if (!dst) return;
    dst->ffn_hot_us += src.hot_us;
    dst->ffn_cold_us += src.cold_us;
    dst->ffn_combine_us += src.combine_us;
    dst->ffn_partition_us += src.partition_us;
    dst->ffn_hot_graph_builds += src.hot_graph_builds;
    dst->ffn_hot_graph_hits += src.hot_graph_hits;
    dst->ffn_cold_graph_builds += src.cold_graph_builds;
    dst->ffn_cold_graph_hits += src.cold_graph_hits;
    dst->hot_selected += src.hot_selected;
    dst->cold_selected += src.cold_selected;
}

static void observe_active_routing(MoeHybridRoutingStats * stats,
                                   int layer,
                                   const int32_t * ids,
                                   const float * weights,
                                   int n_ids) {
    if (!stats || !ids || !weights || n_ids <= 0) return;
    int32_t active[16];
    int n_active = 0;
    for (int i = 0; i < n_ids && n_active < 16; ++i) {
        if (weights[i] != 0.0f) active[n_active++] = ids[i];
    }
    if (n_active > 0) stats->observe(layer, active, n_active);
}

} // namespace

bool build_deepseek4_head4_tail2_routes(
        ggml_context * ctx,
        ggml_tensor * selected,
        ggml_tensor * router_weights,
        int n_tokens,
        DeepSeek4Head4Tail2Routes & out) {
    out = {};
    if (!ctx || !selected || !router_weights || n_tokens <= 0 ||
        selected->type != GGML_TYPE_I32 ||
        router_weights->type != GGML_TYPE_F32 ||
        selected->ne[0] != 6 || router_weights->ne[0] != 6 ||
        selected->ne[1] != n_tokens ||
        router_weights->ne[1] != n_tokens ||
        selected->ne[2] != 1 || selected->ne[3] != 1 ||
        router_weights->ne[2] != 1 || router_weights->ne[3] != 1) {
        return false;
    }

    const auto materialize = [ctx, n_tokens](
            ggml_tensor * source,
            int first_route,
            int width) {
        ggml_tensor * view = ggml_view_2d(
            ctx, source, width, n_tokens, source->nb[1],
            (size_t) first_route * source->nb[0]);
        return ggml_cont(ctx, view);
    };

    out.head_ids = materialize(selected, 0, 4);
    out.head_weights = materialize(router_weights, 0, 4);
    out.tail_ids = materialize(selected, 4, 2);
    out.tail_weights = materialize(router_weights, 4, 2);
    return out.head_ids && out.head_weights &&
           out.tail_ids && out.tail_weights;
}

int deepseek4_verify_raw_mask_spans(
        int kv_start, int n_swa, int q, int lane,
        DeepSeek4RawRingSpan spans[2]) {
    GGML_ASSERT(spans && kv_start >= 0 && n_swa > 0 && q > 0);
    GGML_ASSERT(lane >= 0 && lane < q);
    const int64_t end = (int64_t) kv_start + q;
    const int64_t pos = (int64_t) kv_start + lane;
    if (end <= n_swa) {
        const int begin = (int) pos + 1;
        spans[0] = {begin, n_swa - begin};
        return begin < n_swa ? 1 : 0;
    }
    const int future = q - 1 - lane;
    if (future >= n_swa) {
        spans[0] = {0, n_swa};
        return 1;
    }
    if (future == 0) return 0;
    const int begin = (int) ((pos + 1) % n_swa);
    const int first = std::min(future, n_swa - begin);
    spans[0] = {begin, first};
    if (first == future) return 1;
    spans[1] = {0, future - first};
    return 2;
}

int deepseek4_previous_raw_ring_spans(
        int kv_start,
        int n_swa,
        DeepSeek4RawRingSpan spans[2]) {
    if (!spans || kv_start <= 0 || n_swa <= 0) {
        return 0;
    }
    if (kv_start < n_swa) {
        spans[0] = {0, kv_start};
        return 1;
    }

    const int current_row = kv_start % n_swa;
    int count = 0;
    const int tail_count = n_swa - current_row - 1;
    if (tail_count > 0) {
        spans[count++] = {current_row + 1, tail_count};
    }
    if (current_row > 0) {
        spans[count++] = {0, current_row};
    }
    return count;
}

struct DeepSeek4I32InputBinding {
    ggml_tensor * tensor = nullptr;
    int32_t       value  = 0;
};

struct DeepSeek4I64ArrayBinding {
    ggml_tensor *          tensor = nullptr;
    std::vector<int64_t>   values;
};

struct DeepSeek4F32ArrayBinding {
    ggml_tensor *          tensor = nullptr;
    std::vector<float>     values;
};

// Attention implementation selected by the DS4 prefill scheduler. Decode
// retains the established explicit reduction path.
enum class DeepSeek4AttentionImpl {
    Explicit,
    DenseFlash,
    SparseFlash,
};
static ggml_tensor * build_rms_norm(ggml_context * ctx, ggml_tensor * x,
                                     ggml_tensor * weight, float eps);
static ggml_tensor * build_clamped_swiglu(ggml_context * ctx,
                                           ggml_tensor * gate,
                                           ggml_tensor * up,
                                           float clamp);
static ggml_tensor * build_shared_ffn(ggml_context * ctx,
                                       ggml_tensor * cur,
                                       const DeepSeek4Weights & w,
                                       const DeepSeek4Layer & L, int projection_columns = 0, bool cohort_hilo = false);
static ggml_tensor * ds4_build_hash_routed_ffn(
        ggml_context *ctx, const DeepSeek4Weights &w, const DeepSeek4Layer &L,
        ggml_tensor *input, ggml_tensor *ids, int tokens,
        ggml_tensor *adaptive_rows = nullptr, ggml_tensor **routing_out = nullptr,
        const luce::deepseek4::AdaptiveFfnGraphBindings *cohort_binding = nullptr);
static ggml_tensor * build_moe_ffn(ggml_context * ctx,
                                    ggml_tensor * cur,
                                    const DeepSeek4Weights & w,
                                    const DeepSeek4Layer & L,
                                    int layer_idx,
                                    int n_tokens,
                                    ggml_tensor * selection_bias = nullptr,
                                    ggml_tensor * adaptive_rows = nullptr,
                                    ggml_tensor * capture_journal = nullptr,
                                    ggml_tensor ** capture_node = nullptr,
                                    const luce::deepseek4::AdaptiveFfnGraphBindings *cohort_binding = nullptr);

static ggml_tensor *ds4_build_fast_prefill_ffn(ggml_context *,const DeepSeek4Weights &,
    const DeepSeek4Layer &,ggml_tensor *,ggml_tensor *,ggml_tensor *,int,ServingProfile,
    ggml_tensor *,ggml_tensor **);

// Every cached per-layer decode/prefill graph below owns a StepGraph whose
// metadata arena holds the ggml nodes the CUDA/HIP backend keys its captured
// graph executables on (ggml_cuda_graph_get_key = cgraph->nodes[0]). Freeing
// the arena without retiring those executables leaks one instance per evicted
// shape on the target GPU and lets a later graph that lands on the same
// address inherit a stale executable. The fused decode graph already retires
// its executables in destroy(); the heterogeneous path runs on these per-layer
// caches instead, so give them the same treatment.
static void ds4_retire_native_graphs(ggml_backend_t backend, const StepGraph & sg) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return;
    }
    // The per-layer caches build their context with ggml's own metadata
    // buffer (mem_buffer = nullptr), so the nodes live in the context, not in
    // sg.meta_arena; cover both.
    if (!sg.meta_arena.empty()) {
        ggml_backend_cuda_graph_invalidate_range(
            backend, sg.meta_arena.data(), sg.meta_arena.size());
    }
    if(sg.meta_pinned_owner&&sg.meta_pinned_data)
        ggml_backend_cuda_graph_invalidate_range(backend,sg.meta_pinned_data,sg.meta_pinned_size);
    if (sg.ctx) {
        ggml_backend_cuda_graph_invalidate_range(
            backend, ggml_get_mem_buffer(sg.ctx), ggml_get_mem_size(sg.ctx));
    }
}

struct DeepSeek4CachedDecodeFfnGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int layer_idx = -1;
    int n_tokens = 0;
    int n_expert_used = 0;
    bool hash_routed = false;
    ServingProfile serving_profile=ServingProfile::full;
    StepGraph sg;
    ggml_gallocr_t borrowed_alloc = nullptr;
    uint64_t borrowed_epoch = 0;
    ggml_tensor * hash_ids = nullptr;
    ggml_tensor * image_bias = nullptr;
    ggml_tensor * capture_journal = nullptr;
    ggml_tensor * capture_completion = nullptr;

    bool valid() const {
        return owner_ctx && backend && layer_idx >= 0 && n_tokens > 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.inp_embed && sg.hidden_states &&
               (!hash_routed || hash_ids || image_bias);
    }

    void free() {
        hash_ids = nullptr;image_bias=nullptr;capture_journal=nullptr;capture_completion=nullptr;
        ds4_retire_native_graphs(backend, sg);
        if (borrowed_alloc) sg.alloc = nullptr;
        borrowed_alloc = nullptr;
        borrowed_epoch = 0;
        quality_step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        layer_idx = -1;
        n_tokens = 0;
        n_expert_used = 0;
        hash_routed = false;
        serving_profile=ServingProfile::full;
    }
};

struct DeepSeek4CachedDecodeOutputGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    StepGraph sg;

    bool valid() const {
        return owner_ctx && backend && n_tokens > 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.hidden_input && sg.logits;
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        quality_step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        n_tokens = 0;
    }
};

struct DeepSeek4AttentionGraphInputs {
    ggml_tensor * rope_pos = nullptr;
    ggml_tensor * neg_pos = nullptr;
    ggml_tensor * raw_kv_rows = nullptr;
    ggml_tensor * preserved_raw_rows = nullptr; // I32 runtime ring read indices
    ggml_tensor * attn_ape_row = nullptr;
    ggml_tensor * attn_state_rows = nullptr;
    ggml_tensor * attn_comp_rows = nullptr;
    ggml_tensor * attn_comp_pos = nullptr;
    ggml_tensor * index_ape_row = nullptr;
    ggml_tensor * index_state_rows = nullptr;
    ggml_tensor * index_comp_rows = nullptr;
    ggml_tensor * index_comp_pos = nullptr;
    // Fused-decode stable-KV path only: additive score mask over
    // [n_swa raw rows ++ padded comp rows]; 0 for valid, -1e30 for padding.
    ggml_tensor * attn_row_mask = nullptr;
    int           padded_comp = 0;   // padded compressed-row count (>= n_comp)
    bool stable_f16_decode = false; // opt-in per-layer transport, not whole-model fused decode
    // I32 [top_k] holding 0..top_k-1 (LUCE_DS4_EXPLICIT_SPLIT): the row list
    // of a lane that attends to all of its compressed rows.
    ggml_tensor * identity_rows = nullptr;
    // F16 copy of attn_row_mask taken once per step (LUCE_DS4_MASK_F16_ONCE).
    ggml_tensor * attn_row_mask_f16 = nullptr;
    // Optional stable-topology compressor rows. DSpark's fused verifier leaves
    // this null and uses its batched state-row inputs instead.
    ggml_tensor * flush_rows = nullptr;
};

struct DeepSeek4CachedDecodeAttnGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int layer_idx = -1;
    int n_tokens = 0;
    int n_raw = 0;
    int n_comp_attn = 0;
    int n_index_comp = 0;
    bool attn_flush = false;
    bool index_flush = false;
    bool compressed = false;
    bool indexed = false;
    bool uses_shared_inputs = false;
    bool stable_f16_decode = false;
    std::vector<float> mask_values;
    // Device bytes held by sg.alloc and the LRU tick of the last lookup, for
    // the byte-budgeted cache in DeepSeek4LayerRangeCache.
    size_t device_bytes = 0;
    uint64_t last_use = 0;
    StepGraph sg;
    DeepSeek4AttentionGraphInputs inputs;

    bool valid() const {
        return owner_ctx && backend && layer_idx >= 0 && n_tokens == 1 &&
               n_raw > 0 && n_comp_attn >= 0 && n_index_comp >= 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.inp_embed && sg.hidden_states &&
               inputs.rope_pos && inputs.neg_pos && inputs.raw_kv_rows &&
               (!compressed || (inputs.attn_ape_row &&
                                inputs.attn_state_rows && inputs.attn_comp_rows && inputs.attn_comp_pos)) &&
               (!indexed || (inputs.index_ape_row &&
                             inputs.index_state_rows && inputs.index_comp_rows && inputs.index_comp_pos));
    }

    void free(bool keep_alloc = false) {
        ds4_retire_native_graphs(backend, sg);
        if (keep_alloc) quality_step_graph_free(sg);
        else quality_step_graph_destroy(sg);
        inputs = {};
        owner_ctx = nullptr;
        backend = nullptr;
        layer_idx = -1;
        n_tokens = 0;
        n_raw = 0;
        n_comp_attn = 0;
        n_index_comp = 0;
        attn_flush = false;
        index_flush = false;
        compressed = false;
        indexed = false;
        uses_shared_inputs = false;
        stable_f16_decode = false;
        mask_values.clear();
        device_bytes = 0;
        last_use = 0;
    }
};

static bool ds4_moe_fused_combine_enabled() {
    static const bool enabled = []() {
        const char * val = getenv("LUCE_MOE_FUSED_COMBINE");
        if (!val) return true; // Default ON in production
        return atoi(val) != 0;
    }();
    return enabled;
}

struct DeepSeek4CachedLayerAlloc {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;

    bool valid() const {
        return owner_ctx && backend && alloc;
    }

    void free() {
        if (alloc) {
            quality_gallocr_free(alloc);
            alloc = nullptr;
        }
        owner_ctx = nullptr;
        backend = nullptr;
    }
};

struct DeepSeek4LayerRangeScratch {
    const ggml_context * owner_ctx = nullptr;
    int n_tokens = 0;
    int n_embd = 0;
    int n_hc = 0;
    int n_expert_used = 0;
    std::vector<float> cur;
    std::vector<float> ffn_working;
    std::vector<float> hc_post;
    std::vector<float> hc_comb;
    std::vector<float> next_hc;
    std::vector<float> attn_out_host;
    std::vector<float> ffn_out_host;
    std::vector<float> final_embd;
    std::vector<int32_t> hash_expert_ids;

    void clear() {
        *this = {};
        if(sequence_quality_allocation)sequence_quality_allocation->release(this);
    }

    void ensure(const ggml_context * ctx,
                int tokens,
                int embd,
                int hc,
                int expert_used, bool device_only = false, bool hash_required = true) {
        owner_ctx = ctx;
        n_tokens = tokens;
        n_embd = embd;
        n_hc = hc;
        n_expert_used = expert_used;
        if (device_only) {
            // Only the hash IDs are host inputs on this admitted GPU path.
            // final_embd is resized at its eventual output use, if any.
            for (auto * v : {&cur, &ffn_working, &hc_post, &hc_comb,
                             &next_hc, &attn_out_host, &ffn_out_host, &final_embd})
                std::vector<float>().swap(*v);
            const size_t hash_count=hash_required?size_t(tokens)*size_t(expert_used):0;
            if(!sequence_quality_host_capacity(this,hash_count*sizeof(int32_t)))throw std::bad_alloc();
            if(hash_count)hash_expert_ids.resize(hash_count);
            else std::vector<int32_t>().swap(hash_expert_ids);
            return;
        }
        const size_t embd_count = (size_t) tokens * (size_t) embd;
        const size_t hc_count = embd_count * (size_t) hc;
        const size_t bytes=(5*embd_count+hc_count+size_t(tokens)*hc+size_t(tokens)*hc*hc)*sizeof(float)+size_t(tokens)*expert_used*sizeof(int32_t);
        if(!sequence_quality_host_capacity(this,bytes))throw std::bad_alloc();
        cur.resize(embd_count);
        ffn_working.resize(embd_count);
        hc_post.resize((size_t) tokens * (size_t) hc);
        hc_comb.resize((size_t) tokens * (size_t) hc * (size_t) hc);
        next_hc.resize(hc_count);
        attn_out_host.resize(embd_count);
        ffn_out_host.resize(embd_count);
        final_embd.resize(embd_count);
        hash_expert_ids.resize((size_t) tokens * (size_t) expert_used);
    }
};

static ggml_context *ds4_serial_metadata_context(ReusableGraphMetadata &metadata,
        ggml_backend_t backend, size_t bytes) {
    auto *environment = pinned_ggml_environment;
    if (!environment || environment->backend != backend || sequence_quality_allocation)
        throw std::logic_error("serial metadata requires the admitted foreground environment");
    return metadata.context(backend, environment->pool, bytes, [&](size_t requested) {
        return ggml_backend_cuda_reserve_workspace(backend, requested,
            ggml_cuda_workspace_kind::HostGraphBuffer);
    });
}

// Metadata only; payload storage is allocated independently by gallocr.
static size_t ds4_cached_small_graph_meta_size() {
    return ggml_graph_overhead_custom(2048, false) +
           4096 * ggml_tensor_overhead() + 64 * 1024;
}

static bool ds4_define_prefill_ffn(DeepSeek4CachedDecodeFfnGraph &out,
        const DeepSeek4Weights &w, const DeepSeek4Layer &L, int layer_idx,
        int n_tokens, bool hash_routed, ggml_tensor *capture_journal,
        ReusableGraphMetadata *metadata = nullptr, ggml_backend_t backend = nullptr, bool images = false,
        ServingProfile profile=ServingProfile::full) {
    (void)serving_profile_desired_expert_bits(profile);
    out.free();
    out.serving_profile=profile;

    const size_t ctx_size = ds4_cached_small_graph_meta_size();
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = metadata ? ds4_serial_metadata_context(*metadata, backend, ctx_size)
                          : quality_ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    bool defined = false;
    struct FailedDefinition {
        DeepSeek4CachedDecodeFfnGraph &graph;
        bool active;
        bool &defined;
        ~FailedDefinition() { if (active && !defined) graph.free(); }
    } failed_definition{out, metadata != nullptr, defined};

    out.sg.inp_embed = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    ggml_set_input(out.sg.inp_embed);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 2048, false);

    ggml_tensor * ffn_normed = build_rms_norm(out.sg.ctx, out.sg.inp_embed, L.ffn_norm, w.rms_eps);
    ggml_tensor * ffn_out = nullptr;
    if(profile!=ServingProfile::full) {
        if(images) {
            out.image_bias=ggml_new_tensor_2d(out.sg.ctx,GGML_TYPE_F32,w.n_expert,n_tokens);
            ggml_set_input(out.image_bias);
        } else if(hash_routed) {
            out.hash_ids=ggml_new_tensor_2d(out.sg.ctx,GGML_TYPE_I32,ds4_effective_expert_count(w),n_tokens);
            ggml_set_input(out.hash_ids);
        }
        ffn_out=ds4_build_fast_prefill_ffn(out.sg.ctx,w,L,ffn_normed,out.hash_ids,
            out.image_bias,n_tokens,profile,capture_journal,&out.capture_completion);
    } else if (images) {
        out.image_bias=ggml_new_tensor_2d(out.sg.ctx,GGML_TYPE_F32,w.n_expert,n_tokens);
        ggml_set_input(out.image_bias);
        ffn_out=build_moe_ffn(out.sg.ctx,ffn_normed,w,L,layer_idx,n_tokens,
            out.image_bias,nullptr,capture_journal,&out.capture_completion);
    } else if (hash_routed) {
        const int n_used = ds4_effective_expert_count(w);
        out.hash_ids = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_set_input(out.hash_ids);

        ggml_tensor *weights = nullptr;
        ffn_out = ds4_build_hash_routed_ffn(out.sg.ctx, w, L,
            ffn_normed, out.hash_ids, n_tokens, nullptr, &weights);
        if(capture_journal)out.capture_completion=ggml_ds41_prefill_capture(
            out.sg.ctx,ffn_out,ffn_normed,out.hash_ids,ggml_is_contiguous(weights)?weights:ggml_cont(out.sg.ctx,weights),capture_journal,L.adaptive_expert_formats,w.n_expert);
    } else {
        ffn_out = build_moe_ffn(out.sg.ctx, ffn_normed, w, L, layer_idx, n_tokens,
            nullptr,nullptr,capture_journal,&out.capture_completion);
    }

    if (!ffn_out || (capture_journal && !out.capture_completion)) {
        out.free();
        return false;
    }

    out.sg.hidden_states = ffn_out;
    ggml_set_output(out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);
    if(out.capture_completion){ggml_set_output(out.capture_completion);ggml_build_forward_expand(out.sg.gf,out.capture_completion);}
    out.capture_journal=capture_journal;

    defined = true;
    return true;
}

using Ds4PrefillAllocationCheck=std::function<bool(ggml_gallocr_t,ggml_cgraph*)>;
static thread_local const Ds4PrefillAllocationCheck *ds4_interval_allocation_check=nullptr;
static thread_local size_t ds4_interval_allocator_chunk=0;
static bool ds4_prefill_alloc_graph(ggml_gallocr_t alloc,ggml_cgraph *graph){
    return ds4_interval_allocation_check?(*ds4_interval_allocation_check)(alloc,graph):quality_alloc_graph(alloc,graph);
}
static ggml_gallocr_t ds4_prefill_new_allocator(ggml_backend_buffer_type_t buft){
    return ds4_interval_allocator_chunk?ggml_gallocr_new_with_max_chunk_size(buft,ds4_interval_allocator_chunk):ggml_gallocr_new(buft);
}

static bool build_cached_decode_ffn_graph(
        DeepSeek4CachedDecodeFfnGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int layer_idx,
        int n_tokens,
        bool hash_routed, ggml_gallocr_t borrowed_alloc = nullptr,
        ggml_tensor * capture_journal = nullptr, uint64_t borrowed_epoch = 0,
        ReusableGraphMetadata *metadata = nullptr, bool images = false,
        ServingProfile profile=ServingProfile::full) {
    if (!ds4_define_prefill_ffn(out, w, L, layer_idx, n_tokens, hash_routed, capture_journal,
                              metadata, backend, images,profile))
        return false;

    out.borrowed_alloc = borrowed_alloc;
    out.borrowed_epoch = borrowed_epoch;
    out.sg.alloc = borrowed_alloc ? borrowed_alloc
        : ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
    if (!ds4_prefill_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.layer_idx = layer_idx;
    out.n_tokens = n_tokens;
    out.n_expert_used = ds4_effective_expert_count(w);
    out.hash_routed = hash_routed;
    return true;
}

static bool build_cached_decode_output_graph(
        DeepSeek4CachedDecodeOutputGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        int n_tokens) {
    out.free();

    const size_t ctx_size = 16 * 1024 * 1024;
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = quality_ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    out.sg.hidden_input = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    ggml_set_input(out.sg.hidden_input);
    ggml_tensor * normed = build_rms_norm(out.sg.ctx, out.sg.hidden_input, w.out_norm, w.rms_eps);
    out.sg.logits = ggml_mul_mat(out.sg.ctx, w.output, normed);
    ggml_set_output(out.sg.logits);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 1024, false);
    ggml_build_forward_expand(out.sg.gf, out.sg.logits);

    out.sg.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
    if (!ds4_prefill_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.n_tokens = n_tokens;
    return true;
}

// ─── Helper: RMSNorm ────────────────────────────────────────────────────

static ggml_tensor * build_rms_norm(ggml_context * ctx, ggml_tensor * x,
                                     ggml_tensor * weight, float eps) {
    return detail::build_rms_norm(ctx, x, weight, eps);
}

// ─── Helper: Clamped SwiGLU ─────────────────────────────────────────────

static ggml_tensor * build_clamped_swiglu(ggml_context * ctx,
                                           ggml_tensor * gate,
                                           ggml_tensor * up,
                                           float clamp) {
    return ggml_swiglu_ds4_split(ctx, gate, up, clamp);
}

static ggml_tensor * ds4_cast_if_needed(
        ggml_context * ctx,
        ggml_tensor * x,
        ggml_type type) {
    return x->type == type ? x : ggml_cast(ctx, x, type);
}

// ─── Helper: Partial RoPE (tail rotation) ───────────────────────────────
// DS4 applies RoPE only to the last n_rot dimensions of each head.
// DS4 rotates the tail n_rot dims of each head with sequential pairs
// (GGML_ROPE_TYPE_NORMAL). GGML_ROPE_TYPE_TAIL rotates the last n_dims in
// place and passes the head through, so this is one launch instead of two
// contiguity copies, a rotation, and a concat; every rotated element sees the
// same angle it saw in the extracted tail tensor (theta and the YaRN
// correction still derive from n_rot), so the result is bit-identical.
static ggml_tensor * build_tail_rope_3d(ggml_context * ctx,
                                         ggml_tensor * x,
                                         ggml_tensor * pos,
                                         int n_rot,
                                         int head_dim,
                                         int n_heads,
                                         int n_tokens,
                                         float freq_base,
                                         float freq_scale,
                                         float ext_factor,
                                         float attn_factor,
                                         float beta_fast,
                                         float beta_slow,
                                         int n_ctx_orig) {
    GGML_ASSERT(x->ne[0] == head_dim && x->ne[1] == n_heads && x->ne[2] == n_tokens);
    return ggml_rope_ext(ctx, x, pos, nullptr,
                         n_rot, GGML_ROPE_TYPE_NORMAL | GGML_ROPE_TYPE_TAIL, n_ctx_orig,
                         freq_base, freq_scale,
                         ext_factor, attn_factor, beta_fast, beta_slow);
}

// For KV (single head): x is [head_dim, n_tokens]
static ggml_tensor * build_tail_rope_2d(ggml_context * ctx,
                                         ggml_tensor * x,
                                         ggml_tensor * pos,
                                         int n_rot,
                                         int head_dim,
                                         int n_tokens,
                                         float freq_base,
                                         float freq_scale,
                                         float ext_factor,
                                         float attn_factor,
                                         float beta_fast,
                                         float beta_slow,
                                         int n_ctx_orig) {
    // Reshape to 3D with n_heads=1 for the shared rope function
    ggml_tensor * x3d = ggml_reshape_3d(ctx, x, head_dim, 1, n_tokens);
    ggml_tensor * result = build_tail_rope_3d(ctx, x3d, pos, n_rot, head_dim, 1, n_tokens,
                                              freq_base, freq_scale, ext_factor, attn_factor,
                                              beta_fast, beta_slow, n_ctx_orig);
    return ggml_reshape_2d(ctx, result, head_dim, n_tokens);
}

// ─── KV Compressor Step ────────────────────────────────────────────────

int deepseek4_safe_compressor_batch_tokens(const DeepSeek4Weights & w,
                                           int kv_start,
                                           int n_tokens) {
    if (n_tokens <= 0) return 0;
    int safe = n_tokens;
    for (uint32_t raw_ratio : w.compress_ratios) {
        const int ratio = (int) raw_ratio;
        // Ratio 1 emits one latent per token and keeps no pooling state, so
        // it has no boundary; treating it as one would force one-token batches.
        if (ratio <= 1) continue;
        int pos_mod = kv_start % ratio;
        if (pos_mod < 0) pos_mod += ratio;
        safe = std::min(safe, ratio - pos_mod);
    }
    return std::max(1, safe);
}

// Row of a compressor state a token at `pos` writes: ratio 4 keeps the
// previous window in rows 0..3 and the current one in rows 4..7, other
// ratios hold only the current window.
static int64_t ds4_compressor_state_row(int ratio, int pos) {
    return (ratio == 4 ? ratio : 0) + pos % ratio;
}

// Advance the compressed-row counters of layer `il` to cover `next_pos`
// tokens. Only the owner of the rows counts them (readers of a shared cache
// own none and reach the source through ds4_comp_cache()); index rows
// advance with the compressed rows wherever the layer has them.
static void ds4_advance_comp_counters(const DeepSeek4Weights & w,
                                      int il,
                                      DeepSeek4LayerCache & lc,
                                      int next_pos) {
    const int ratio = (int) w.compress_ratios[(size_t) il];
    if (ratio <= 0 || !deepseek4_is_kv_source(w, il)) return;
    lc.n_comp = std::max(lc.n_comp, next_pos / ratio);
    if (lc.index_comp_kv) {
        lc.n_index_comp = std::max(lc.n_index_comp, next_pos / ratio);
    }
}

static void ds4_advance_comp_counters(const DeepSeek4Weights & w,
                                      DeepSeek4Cache & cache,
                                      int il,
                                      int next_pos) {
    ds4_advance_comp_counters(w, il, cache.layers[(size_t) il], next_pos);
}

// Compressed rows a lane may treat as already published. With shared caches a
// kv source publishes rows for later tokens of the same step before its
// readers run, so every layer derives visibility from its own query position
// (model.py: compress_len = (pos + 1) // ratio) instead.
static int ds4_committed_comp_rows(const DeepSeek4Weights & w, int n_committed) {
    return w.shared_comp_cache ? 0 : n_committed;
}

// Build an exact multi-token compressor update for prefill. Complete windows
// are pooled as one batched tensor, so a 2K ubatch does not create hundreds of
// serial softmax subgraphs. The state is assembled functionally from an
// initial snapshot and written back once, avoiding persistent-buffer races.
// Ratio 4 pools overlapping windows; other ratios (128, and V4.1's ratio 2,
// which has no APE) pool disjoint ones. `latent_index` also writes the index
// key of every pooled row from its pre-RoPE latent (V4.1 index sources).
static bool build_compressor_prefill(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur_all,
        ggml_tensor * ape,
        ggml_tensor * kv_proj,
        ggml_tensor * gate_proj,
        ggml_tensor * norm_weight,
        DeepSeek4CompressorState & state,
        ggml_tensor * comp_cache,
        int ratio,
        int head_dim,
        int kv_start,
        int n_tokens,
        int n_rot,
        float rms_eps,
        float compress_rope_freq_base,
        float rope_scale_factor,
        float rope_yarn_beta_fast,
        float rope_yarn_beta_slow,
        int rope_orig_ctx,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        ggml_tensor ** comp_cache_source_out,
        bool indexer_qat,
        const DeepSeek4Layer * latent_index = nullptr,
        ggml_tensor * index_cache = nullptr,
        ggml_tensor ** index_cache_source_out = nullptr) {
    if (!cur_all || n_tokens <= 1 ||
        n_tokens > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS ||
        ratio < 2 || (ratio == 4 && !ape)) {
        return false;
    }

    const int coff = ratio == 4 ? 2 : 1;
    const int comp_width = coff * head_dim;
    const int n_state_rows = ratio == 4 ? 2 * ratio : ratio;

    struct Pair {
        ggml_tensor * kv = nullptr;
        ggml_tensor * score = nullptr;
    };

    auto view_cols = [&](ggml_tensor * src, int width, int first, int count) {
        GGML_ASSERT(src && count > 0);
        return ggml_cont(ctx, ggml_view_2d(ctx, src, width, count, src->nb[1],
                                           (size_t) first * src->nb[1]));
    };
    auto view_pair_cols = [&](const Pair & src, int first, int count) {
        return Pair { view_cols(src.kv, comp_width, first, count),
                      view_cols(src.score, comp_width, first, count) };
    };
    auto concat_tensors = [&](const std::vector<ggml_tensor *> & parts) {
        GGML_ASSERT(!parts.empty());
        ggml_tensor * out = parts[0];
        for (size_t i = 1; i < parts.size(); ++i) {
            out = ggml_concat(ctx, out, parts[i], 1);
        }
        return ggml_cont(ctx, out);
    };
    auto concat_pairs = [&](const std::vector<Pair> & parts) {
        std::vector<ggml_tensor *> kv_parts;
        std::vector<ggml_tensor *> score_parts;
        kv_parts.reserve(parts.size());
        score_parts.reserve(parts.size());
        for (const Pair & part : parts) {
            kv_parts.push_back(part.kv);
            score_parts.push_back(part.score);
        }
        return Pair { concat_tensors(kv_parts), concat_tensors(score_parts) };
    };
    auto replace_span = [&](const Pair & base,
                            int first,
                            const Pair & replacement,
                            int count,
                            int width) {
        std::vector<Pair> parts;
        if (first > 0) parts.push_back(view_pair_cols(base, 0, first));
        parts.push_back(replacement);
        if (first + count < width) {
            parts.push_back(view_pair_cols(base, first + count, width - first - count));
        }
        return concat_pairs(parts);
    };

    // Project the entire chunk once and add the position-addressed APE score.
    Pair projected;
    projected.kv = ggml_mul_mat(ctx, kv_proj, cur_all);
    projected.score = ggml_mul_mat(ctx, gate_proj, cur_all);
    if (ape) {
        ggml_tensor * ape_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(ape_rows);
        std::vector<int32_t> ape_values((size_t) n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            ape_values[(size_t) i] = (kv_start + i) % ratio;
        }
        i32_array_inputs.push_back({ape_rows, std::move(ape_values)});
        ggml_tensor * ape_cols = ggml_get_rows(ctx, ape, ape_rows);
        projected.score = ggml_add(ctx, projected.score,
                                   ds4_cast_if_needed(ctx, ape_cols, GGML_TYPE_F32));
    }

    // Snapshot before the single writeback.  Both compressor output and final
    // state depend on these copies, forcing reads to complete before mutation.
    Pair initial { ggml_cont(ctx, state.state_kv),
                   ggml_cont(ctx, state.state_score) };
    ggml_build_forward_expand(gf, initial.kv);
    ggml_build_forward_expand(gf, initial.score);

    ggml_tensor * pooled_batch = nullptr;
    std::vector<int64_t> comp_rows;
    std::vector<int32_t> comp_positions;

    auto pool_groups = [&](ggml_tensor * values_kv,
                           ggml_tensor * values_score,
                           int rows,
                           int groups) {
        GGML_ASSERT(values_kv && values_score && rows > 0 && groups > 0);
        ggml_tensor * kv3 = ggml_reshape_3d(ctx, values_kv,
                                            head_dim, rows, groups);
        ggml_tensor * score3 = ggml_reshape_3d(ctx, values_score,
                                               head_dim, rows, groups);
        ggml_tensor * score_t = ggml_cont(
            ctx, ggml_permute(ctx, score3, 1, 0, 2, 3));
        ggml_tensor * kv_t = ggml_cont(
            ctx, ggml_permute(ctx, kv3, 1, 0, 2, 3));
        ggml_tensor * probs_t = ggml_soft_max(ctx, score_t);
        ggml_tensor * weighted_t = ggml_mul(ctx, probs_t, kv_t);
        ggml_tensor * pooled_sum = ggml_sum_rows(ctx, weighted_t);
        ggml_tensor * pooled = ggml_reshape_2d(
            ctx, ggml_cont(ctx, pooled_sum), head_dim, groups);
        pooled = ggml_cont(ctx, pooled);
        pooled = build_rms_norm(ctx, pooled, norm_weight, rms_eps);
        return ggml_reshape_2d(ctx, pooled, head_dim, groups);
    };

    Pair final_state;
    if (ratio == 4) {
        const int pos_mod = kv_start % ratio;
        const int first_count = std::min(ratio - pos_mod, n_tokens);
        int consumed = 0;
        std::vector<Pair> complete_parts;

        if (n_tokens >= ratio - pos_mod) {
            Pair current = view_pair_cols(initial, ratio, ratio);
            Pair first_span = view_pair_cols(projected, 0, first_count);
            complete_parts.push_back(replace_span(
                current, pos_mod, first_span, first_count, ratio));
            consumed = first_count;

            const int complete_tail = ((n_tokens - consumed) / ratio) * ratio;
            if (complete_tail > 0) {
                complete_parts.push_back(view_pair_cols(
                    projected, consumed, complete_tail));
                consumed += complete_tail;
            }
        }

        if (complete_parts.empty()) {
            Pair prev = view_pair_cols(initial, 0, ratio);
            Pair current = view_pair_cols(initial, ratio, ratio);
            current = replace_span(current, pos_mod, projected,
                                   n_tokens, ratio);
            final_state = concat_pairs({prev, current});
        } else {
            Pair complete = concat_pairs(complete_parts);
            const int groups = (int) complete.kv->ne[1] / ratio;
            GGML_ASSERT(groups > 0);

            Pair previous = view_pair_cols(initial, 0, ratio);
            if (groups > 1) {
                previous = concat_pairs({
                    previous,
                    view_pair_cols(complete, 0, (groups - 1) * ratio),
                });
            }

            auto select_half = [&](ggml_tensor * src, int half) {
                ggml_tensor * src3 = ggml_reshape_3d(
                    ctx, src, comp_width, ratio, groups);
                return ggml_cont(ctx, ggml_view_3d(
                    ctx, src3, head_dim, ratio, groups,
                    src3->nb[1], src3->nb[2],
                    (size_t) half * head_dim * src3->nb[0]));
            };
            ggml_tensor * selected_kv = ggml_concat(
                ctx, select_half(previous.kv, 0),
                select_half(complete.kv, 1), 1);
            ggml_tensor * selected_score = ggml_concat(
                ctx, select_half(previous.score, 0),
                select_half(complete.score, 1), 1);
            pooled_batch = pool_groups(
                ggml_cont(ctx, selected_kv),
                ggml_cont(ctx, selected_score), 2 * ratio, groups);

            const int first_boundary = kv_start + first_count - 1;
            for (int g = 0; g < groups; ++g) {
                const int boundary = first_boundary + g * ratio;
                const int64_t comp_row = boundary / ratio;
                GGML_ASSERT(comp_row >= 0 && comp_row < comp_cache->ne[1]);
                comp_rows.push_back(comp_row);
                comp_positions.push_back(boundary + 1 - ratio);
            }

            Pair last_complete = view_pair_cols(
                complete, (groups - 1) * ratio, ratio);
            Pair current = last_complete;
            const int tail = n_tokens - consumed;
            if (tail > 0) {
                current = replace_span(
                    current, 0, view_pair_cols(projected, consumed, tail),
                    tail, ratio);
            }
            final_state = concat_pairs({last_complete, current});
        }
    } else {
        const int pos_mod = kv_start % ratio;
        const int to_boundary = ratio - pos_mod;
        if (n_tokens < to_boundary) {
            final_state = replace_span(initial, pos_mod, projected, n_tokens, ratio);
        } else {
            std::vector<Pair> first_parts;
            if (pos_mod > 0) {
                first_parts.push_back(view_pair_cols(initial, 0, pos_mod));
            }
            first_parts.push_back(view_pair_cols(projected, 0, to_boundary));
            Pair first_complete = concat_pairs(first_parts);

            int consumed = to_boundary;
            const int complete_tail = ((n_tokens - consumed) / ratio) * ratio;
            Pair complete = first_complete;
            if (complete_tail > 0) {
                complete = concat_pairs({
                    first_complete,
                    view_pair_cols(projected, consumed, complete_tail),
                });
                consumed += complete_tail;
            }
            const int groups = (int) complete.kv->ne[1] / ratio;
            pooled_batch = pool_groups(complete.kv, complete.score,
                                       ratio, groups);
            const int first_boundary = kv_start + to_boundary - 1;
            for (int g = 0; g < groups; ++g) {
                const int boundary = first_boundary + g * ratio;
                const int64_t comp_row = boundary / ratio;
                GGML_ASSERT(comp_row >= 0 && comp_row < comp_cache->ne[1]);
                comp_rows.push_back(comp_row);
                comp_positions.push_back(boundary + 1 - ratio);
            }

            Pair last_complete = view_pair_cols(
                complete, (groups - 1) * ratio, ratio);
            const int tail = n_tokens - consumed;
            if (tail > 0) {
                final_state = replace_span(
                    last_complete, 0,
                    view_pair_cols(projected, consumed, tail), tail, ratio);
            } else {
                final_state = last_complete;
            }
        }
    }

    // Persist the exact sequential state using unique row indices.
    ggml_tensor * state_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_state_rows);
    ggml_set_input(state_rows);
    std::vector<int64_t> state_row_values((size_t) n_state_rows);
    for (int i = 0; i < n_state_rows; ++i) state_row_values[(size_t) i] = i;
    i64_array_inputs.push_back({state_rows, std::move(state_row_values)});
    final_state.kv = ggml_cont(ctx, final_state.kv);
    final_state.score = ggml_cont(ctx, final_state.score);
    ggml_tensor * state_kv_source = ggml_set_rows(ctx, state.state_kv,
                                                   final_state.kv, state_rows);
    ggml_tensor * state_score_source = ggml_set_rows(ctx, state.state_score,
                                                      final_state.score, state_rows);
    ggml_build_forward_expand(gf, state_kv_source);
    ggml_build_forward_expand(gf, state_score_source);

    ggml_tensor * comp_cache_source = comp_cache;
    if (pooled_batch) {
        ggml_tensor * pooled = pooled_batch;
        const int n_pooled = (int) comp_positions.size();
        ggml_tensor * comp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                                                    n_pooled);
        ggml_set_input(comp_pos);
        i32_array_inputs.push_back({comp_pos, std::move(comp_positions)});

        const float rope_scale = rope_scale_factor > 0.0f
            ? (1.0f / rope_scale_factor) : 1.0f;
        float rope_attn = 1.0f;
        if (rope_scale > 0.0f) {
            rope_attn /= (1.0f + 0.1f * logf(1.0f / rope_scale));
        }
        ggml_tensor * index_key = nullptr;
        if (latent_index && latent_index->indexer_k &&
            latent_index->indexer_k_norm && index_cache) {
            const int index_dim = (int) index_cache->ne[0];
            index_key = ggml_mul_mat(ctx, latent_index->indexer_k, pooled);
            index_key = build_rms_norm(ctx, index_key,
                                       latent_index->indexer_k_norm, rms_eps);
            index_key = build_tail_rope_2d(ctx, index_key, comp_pos, n_rot,
                                           index_dim, n_pooled,
                                           compress_rope_freq_base, rope_scale,
                                           1.0f, rope_attn,
                                           rope_yarn_beta_fast,
                                           rope_yarn_beta_slow, rope_orig_ctx);
            index_key = ggml_ds4_indexer_qat_plain(ctx, ggml_cont(ctx, index_key));
        }
        pooled = build_tail_rope_2d(ctx, pooled, comp_pos, n_rot, head_dim,
                                    n_pooled,
                                    compress_rope_freq_base, rope_scale,
                                    1.0f, rope_attn,
                                    rope_yarn_beta_fast, rope_yarn_beta_slow,
                                    rope_orig_ctx);
        pooled = ggml_cont(ctx, pooled);
        if (indexer_qat) {
            pooled = ggml_ds4_indexer_qat(ctx, pooled);
        }

        ggml_tensor * comp_row_tensor = ggml_new_tensor_1d(
            ctx, GGML_TYPE_I64, (int64_t) comp_rows.size());
        ggml_set_input(comp_row_tensor);
        i64_array_inputs.push_back({comp_row_tensor, std::move(comp_rows)});
        comp_cache_source = ggml_set_rows(ctx, comp_cache, pooled, comp_row_tensor);
        ggml_build_forward_expand(gf, comp_cache_source);
        if (index_key) {
            ggml_tensor * index_source = ggml_set_rows(
                ctx, index_cache, ggml_cont(ctx, index_key), comp_row_tensor);
            ggml_build_forward_expand(gf, index_source);
            if (index_cache_source_out) *index_cache_source_out = index_source;
        }
    }
    if (comp_cache_source_out) *comp_cache_source_out = comp_cache_source;
    return true;
}

static void build_compressor_step(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur_last,      // [n_embd, 1]
        ggml_tensor * ape,
        ggml_tensor * kv_proj,
        ggml_tensor * gate_proj,
        ggml_tensor * norm_weight,
        DeepSeek4CompressorState & state,
        ggml_tensor * comp_cache,
        int ratio,
        int head_dim,
        int token_pos,
        int n_rot,
        float rms_eps,
        float compress_rope_freq_base,
        float rope_scale_factor,
        float rope_yarn_beta_fast,
        float rope_yarn_beta_slow,
        int rope_orig_ctx,
        ggml_tensor * ape_row_inp,
        ggml_tensor * state_rows_inp,
        ggml_tensor * comp_rows_inp,
        ggml_tensor * comp_pos_inp,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        ggml_tensor ** comp_cache_source_out = nullptr,
        ggml_tensor * flush_rows_inp = nullptr,
        ggml_tensor * cur_all = nullptr,
        int n_tokens_all = 1,
        int kv_start_all = -1,
        bool indexer_qat = false,
        ggml_tensor ** current_comp_out = nullptr,
        bool paged_physical_row = false,
        ggml_tensor * prepared_kv = nullptr,
        ggml_tensor * prepared_score = nullptr,
        ggml_tensor ** first_prev_kv_src_out = nullptr,
        ggml_tensor ** first_prev_kv_dst_out = nullptr,
        ggml_tensor ** first_prev_score_src_out = nullptr,
        ggml_tensor ** first_prev_score_dst_out = nullptr,
        const DeepSeek4Layer * latent_index = nullptr,   // index keys from the pre-RoPE latent (V4.1)
        ggml_tensor * index_cache = nullptr,             // ... written here, one row per compressed row
        ggml_tensor ** index_cache_source_out = nullptr) {
    if (!gf || !cur_last || !kv_proj || !norm_weight || !comp_cache || ratio <= 0) {
        return;
    }
    // V4 (ratio 4/128) pools with a gate and an APE; V4.1 ratio 2 pools with a
    // gate and no APE; V4.1 ratio 1 is a plain per-token projection.
    if (ratio > 1 && (!gate_proj || !state.state_kv || !state.state_score)) return;
    if (ratio == 4 && !ape) return;

    if (ratio == 1) {
        // V4.1 ratio-1 kv source (model.py Compressor.forward, ratio == 1):
        // latent = rms_norm(wkv · x) per token, no gate, no state. A token is
        // its own group, so RoPE at its own position and row = position. The
        // index key is taken from the latent before RoPE (Indexer.forward).
        const bool multi = cur_all != nullptr && n_tokens_all > 1 && kv_start_all >= 0;
        const int n_emit = multi ? n_tokens_all : 1;
        ggml_tensor * latent = ggml_mul_mat(ctx, kv_proj, multi ? cur_all : cur_last);   // [head_dim, n_emit]
        latent = build_rms_norm(ctx, latent, norm_weight, rms_eps);
        ggml_tensor * pos = comp_pos_inp;
        if (pos && ggml_nelements(pos) > n_emit) pos = ggml_view_1d(ctx, pos, n_emit, 0);
        if (!pos || ggml_nelements(pos) != n_emit) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_emit);
            ggml_set_input(pos);
            std::vector<int32_t> vals((size_t) n_emit);
            for (int i = 0; i < n_emit; ++i) vals[(size_t) i] = multi ? kv_start_all + i : token_pos;
            i32_array_inputs.push_back({pos, std::move(vals)});
        }
        const float r1_rope_scale = rope_scale_factor > 0.0f ? (1.0f / rope_scale_factor) : 1.0f;
        float r1_rope_attn = 1.0f;
        if (r1_rope_scale > 0.0f) r1_rope_attn /= (1.0f + 0.1f * logf(1.0f / r1_rope_scale));
        ggml_tensor * index_key = nullptr;
        if (latent_index && latent_index->indexer_k && latent_index->indexer_k_norm && index_cache) {
            const int index_dim = (int) index_cache->ne[0];
            index_key = ggml_mul_mat(ctx, latent_index->indexer_k, latent);
            index_key = build_rms_norm(ctx, index_key, latent_index->indexer_k_norm, rms_eps);
            index_key = build_tail_rope_2d(ctx, index_key, pos, n_rot, index_dim, n_emit,
                                           compress_rope_freq_base, r1_rope_scale, 1.0f, r1_rope_attn,
                                           rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
            index_key = ggml_ds4_indexer_qat_plain(ctx, ggml_cont(ctx, index_key));
        }
        latent = build_tail_rope_2d(ctx, latent, pos, n_rot, head_dim, n_emit,
                                    compress_rope_freq_base, r1_rope_scale, 1.0f, r1_rope_attn,
                                    rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
        if (current_comp_out) {
            *current_comp_out = multi
                ? ggml_view_2d(ctx, latent, head_dim, 1, latent->nb[1], (size_t) (n_emit - 1) * latent->nb[1])
                : latent;
        }
        const int first_row = multi ? kv_start_all : token_pos;
        if (!(comp_rows_inp && paged_physical_row) && first_row + n_emit > (int) comp_cache->ne[1]) return;
        auto write_rows = [&](ggml_tensor * cache, ggml_tensor * values, ggml_tensor ** source_out) {
            if (!cache || !values) return;
            ggml_tensor * source = cache;
            if (comp_rows_inp) {
                ggml_tensor * rows = comp_rows_inp;
                if (ggml_nelements(rows) > n_emit) rows = ggml_view_1d(ctx, rows, n_emit, 0);
                source = ggml_set_rows(ctx, cache, values, rows);
                ggml_build_forward_expand(gf, source);
            } else {
                ggml_tensor * slot = ggml_view_2d(ctx, cache, cache->ne[0], n_emit, cache->nb[1],
                                                  (size_t) first_row * cache->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cast(ctx, values, cache->type), slot));
            }
            if (source_out) *source_out = source;
        };
        write_rows(comp_cache, latent, comp_cache_source_out);
        write_rows(index_cache, index_key, index_cache_source_out);
        return;
    }

    // Multi-token speculative verification uses the boundary-split path below.
    // The layer-major prefill scheduler only enters here for wider batches.
    if (cur_all && n_tokens_all > 4 && !state_rows_inp && kv_start_all >= 0 &&
        build_compressor_prefill(ctx, gf, cur_all, ape, kv_proj, gate_proj,
                                 norm_weight, state, comp_cache, ratio, head_dim,
                                 kv_start_all, n_tokens_all, n_rot, rms_eps,
                                 compress_rope_freq_base, rope_scale_factor,
                                 rope_yarn_beta_fast, rope_yarn_beta_slow,
                                 rope_orig_ctx, i64_array_inputs,
                                 i32_array_inputs, comp_cache_source_out,
                                 indexer_qat, latent_index, index_cache,
                                 index_cache_source_out)) {
        return;
    }

    // DS4 compression: internal width = coff * head_dim (2x for ratio-4, 1x for ratio-128)
    const int coff = (ratio == 4) ? 2 : 1;
    const int comp_width = coff * head_dim;
    const int pos_mod = token_pos % ratio;
    // For ratio-4: write into second half of state (rows ratio..2*ratio-1)
    const int row = (ratio == 4) ? (ratio + pos_mod) : pos_mod;

    // Gathered lanes may share the token-independent projections. State
    // writes, pooling and rotation below still execute in lane order.
    ggml_tensor * kv_cur = prepared_kv ? prepared_kv : ggml_mul_mat(ctx, kv_proj, cur_last);
    ggml_tensor * sc_cur = prepared_score ? prepared_score : ggml_mul_mat(ctx, gate_proj, cur_last);
    ggml_tensor * state_kv_source = state.state_kv;
    ggml_tensor * state_score_source = state.state_score;
    ggml_tensor * comp_cache_source = comp_cache;

    // Causal-batch verify: every token's contribution lands in its
    // position-addressed state row. deepseek4_step_layer_range splits dynamic
    // batches at compressor boundaries, so the boundary can only be the last
    // token and no post-boundary write can precede pooling/rotation.
    const bool batched_state = (cur_all != nullptr && n_tokens_all > 1 &&
                                !state_rows_inp && kv_start_all >= 0);
    if (batched_state) {
        ggml_tensor * kv_all = ggml_mul_mat(ctx, kv_proj, cur_all);
        ggml_tensor * sc_all = ggml_mul_mat(ctx, gate_proj, cur_all);
        for (int ti = 0; ti < n_tokens_all; ti++) {
            const int pm_ti  = (kv_start_all + ti) % ratio;
            const int row_ti = (ratio == 4) ? (ratio + pm_ti) : pm_ti;
            ggml_tensor * kv_ti = ggml_view_2d(ctx, kv_all, comp_width, 1, kv_all->nb[1],
                                               (size_t) ti * kv_all->nb[1]);
            ggml_tensor * sc_ti = ggml_view_2d(ctx, sc_all, comp_width, 1, sc_all->nb[1],
                                               (size_t) ti * sc_all->nb[1]);
            if (ape) {
                ggml_tensor * ape_ti = ggml_view_2d(ctx, ape, comp_width, 1, ape->nb[1],
                                                    (size_t) pm_ti * ape->nb[1]);
                sc_ti = ggml_add(ctx, sc_ti, ggml_cast(ctx, ape_ti, GGML_TYPE_F32));
            }
            ggml_tensor * kv_slot_ti = ggml_view_2d(ctx, state.state_kv, comp_width, 1,
                                                    state.state_kv->nb[1],
                                                    (size_t) row_ti * state.state_kv->nb[1]);
            ggml_tensor * sc_slot_ti = ggml_view_2d(ctx, state.state_score, comp_width, 1,
                                                    state.state_score->nb[1],
                                                    (size_t) row_ti * state.state_score->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cast(ctx, kv_ti, state.state_kv->type), kv_slot_ti));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, sc_ti, sc_slot_ti));
        }
    }

    const bool batched_rows = (state_rows_inp && cur_all != nullptr && n_tokens_all > 1);
    int batched_b = -1;          // boundary index within the batch (batched_rows)
    int batched_nB = 0;          // tokens after the boundary
    int batched_span_off = 0;
    ggml_tensor * batched_kv_all = nullptr;
    ggml_tensor * batched_sc_all = nullptr;
    ggml_tensor * ape_col = nullptr;
    if (!batched_rows && ape) {
        if (ape_row_inp) {
            ape_col = ggml_get_rows(ctx, ape, ape_row_inp);
            ape_col = ggml_reshape_2d(ctx, ape_col, comp_width, 1);
        } else {
            ape_col = ggml_view_2d(
                ctx, ape, comp_width, 1, ape->nb[1], (size_t)pos_mod * ape->nb[1]);
            ape_col = ggml_cast(ctx, ape_col, GGML_TYPE_F32);
        }
        sc_cur = ggml_add(ctx, sc_cur, ape_col);
    }

    if (batched_state) {
        // state rows already written above (batched)
    } else if (batched_rows) {
        // Fused verify: batched state writes with ONE boundary allowed at ANY
        // batch index b (q <= ratio keeps every pos_mod distinct). Graph order:
        // writes[0..b] -> pool(boundary, reads through span A) -> rotate
        // cur->prev (ratio-4) -> writes[b+1..]. The pooling and rotation code
        // below read state_*_source, which span A set.
        ggml_tensor * kv_all = ggml_mul_mat(ctx, kv_proj, cur_all);
        ggml_tensor * sc_all = ggml_mul_mat(ctx, gate_proj, cur_all);
        if (ape) {
            ggml_tensor * ape_cols = ggml_get_rows(ctx, ape, ape_row_inp);   // [comp_width, q]
            sc_all = ggml_add(ctx, sc_all, ape_cols);
        }
        for (int ti = 0; ti < n_tokens_all; ++ti) {
            if (((kv_start_all + ti + 1) % ratio) == 0) { batched_b = ti; break; }
        }
        const int nA = (batched_b >= 0) ? (batched_b + 1) : n_tokens_all;
        batched_nB = n_tokens_all - nA;
        auto write_span = [&](int off, int count, ggml_tensor ** kv_src, ggml_tensor ** sc_src) {
            if (count <= 0) return;
            ggml_tensor * kv_v = ggml_cont(ctx, ggml_view_2d(ctx, kv_all, comp_width, count,
                                           kv_all->nb[1], (size_t) off * kv_all->nb[1]));
            ggml_tensor * sc_v = ggml_cont(ctx, ggml_view_2d(ctx, sc_all, comp_width, count,
                                           sc_all->nb[1], (size_t) off * sc_all->nb[1]));
            ggml_tensor * rows_v = ggml_view_1d(ctx, state_rows_inp, count,
                                                (size_t) off * state_rows_inp->nb[0]);
            *kv_src = ggml_set_rows(ctx, state.state_kv, kv_v, rows_v);
            *sc_src = ggml_set_rows(ctx, state.state_score, sc_v, rows_v);
            ggml_build_forward_expand(gf, *kv_src);
            ggml_build_forward_expand(gf, *sc_src);
        };
        write_span(0, nA, &state_kv_source, &state_score_source);
        batched_kv_all = kv_all;
        batched_sc_all = sc_all;
        batched_span_off = nA;
    } else if (state_rows_inp) {
        state_kv_source = ggml_set_rows(ctx, state.state_kv, kv_cur, state_rows_inp);
        state_score_source = ggml_set_rows(ctx, state.state_score, sc_cur, state_rows_inp);
        ggml_build_forward_expand(gf, state_kv_source);
        ggml_build_forward_expand(gf, state_score_source);
    } else {
        ggml_tensor * kv_slot = ggml_view_2d(
            ctx, state.state_kv, comp_width, 1, state.state_kv->nb[1],
            (size_t)row * state.state_kv->nb[1]);
        ggml_tensor * sc_slot = ggml_view_2d(
            ctx, state.state_score, comp_width, 1, state.state_score->nb[1],
            (size_t)row * state.state_score->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, kv_cur, kv_slot));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, sc_cur, sc_slot));
    }

    if (batched_rows && batched_b < 0) {
        // State rows were written, but this batch did not complete a window.
        return;
    }
    if (!batched_rows && ((token_pos + 1) % ratio) != 0) {
        // Per-layer graphs only pool at flush boundaries.
        return;
    }

    // ── Pooling: per-dim softmax-weighted average across state rows ──
    // For ratio-128: straight per-dim softmax over all 128 rows
    // For ratio-4: interleaved across prev/current windows (complex, simplified here)
    //
    // state_kv: [comp_width, n_state_rows]
    // state_score: [comp_width, n_state_rows]
    // For ratio-128: n_state_rows = ratio = 128, all rows used directly
    // For ratio-4: n_state_rows = 2*ratio = 8 (prev 4 + current 4)
    //   Correct interleaving would select prev[j] and current[head_dim+j] alternately.
    //   Simplified: use all rows, take first head_dim of result.

    ggml_tensor * sv_kv = nullptr;
    ggml_tensor * sv_sc = nullptr;
    int n_state_rows = ratio;
    if (ratio == 4) {
        const size_t hi_off_kv = (size_t)ratio * state_kv_source->nb[1] +
                                 (size_t)head_dim * state_kv_source->nb[0];
        const size_t hi_off_sc = (size_t)ratio * state_score_source->nb[1] +
                                 (size_t)head_dim * state_score_source->nb[0];
        ggml_tensor * prev_kv = ggml_view_2d(ctx, state_kv_source, head_dim, ratio,
                                             state_kv_source->nb[1], 0);
        ggml_tensor * cur_kv_hi = ggml_view_2d(ctx, state_kv_source, head_dim, ratio,
                                               state_kv_source->nb[1], hi_off_kv);
        ggml_tensor * prev_sc = ggml_view_2d(ctx, state_score_source, head_dim, ratio,
                                             state_score_source->nb[1], 0);
        ggml_tensor * cur_sc_hi = ggml_view_2d(ctx, state_score_source, head_dim, ratio,
                                               state_score_source->nb[1], hi_off_sc);
        sv_kv = ggml_concat(ctx, prev_kv, cur_kv_hi, 1);
        sv_sc = ggml_concat(ctx, prev_sc, cur_sc_hi, 1);
        n_state_rows = 2 * ratio;
    } else {
        sv_kv = ggml_view_2d(ctx, state_kv_source, comp_width, n_state_rows,
                             state_kv_source->nb[1], 0);
        sv_sc = ggml_view_2d(ctx, state_score_source, comp_width, n_state_rows,
                             state_score_source->nb[1], 0);
    }
    // Transpose to [n_state_rows, comp_width] so softmax operates per-dimension
    ggml_tensor * sc_T = ggml_cont(ctx, ggml_transpose(ctx, sv_sc));
    ggml_tensor * kv_T = ggml_cont(ctx, ggml_transpose(ctx, sv_kv));
    // Softmax over ne[0] = n_state_rows for each of comp_width dims
    ggml_tensor * probs_T = ggml_soft_max(ctx, sc_T);
    // Element-wise: probs * kv
    ggml_tensor * weighted_T = ggml_mul(ctx, probs_T, kv_T);
    // Sum over ne[0] = n_state_rows → [1, comp_width]
    ggml_tensor * pooled_sum = ggml_sum_rows(ctx, weighted_T);
    ggml_tensor * pooled = ggml_reshape_1d(ctx, pooled_sum, head_dim);
    pooled = ggml_cont(ctx, pooled);
    pooled = build_rms_norm(ctx, pooled, norm_weight, rms_eps);
    pooled = ggml_reshape_2d(ctx, pooled, head_dim, 1);

    ggml_tensor * comp_pos = comp_pos_inp;
    if (comp_pos && ggml_nelements(comp_pos) > 1) {
        comp_pos = ggml_view_1d(ctx, comp_pos, 1, 0);
    }
    if (!comp_pos) {
        comp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(comp_pos);
        i32_array_inputs.push_back({comp_pos, {token_pos + 1 - ratio}});
    }
    const float rope_scale = rope_scale_factor > 0.0f ? (1.0f / rope_scale_factor) : 1.0f;
    float rope_attn = 1.0f;
    if (rope_scale > 0.0f) {
        rope_attn /= (1.0f + 0.1f * logf(1.0f / rope_scale));
    }
    // V4.1 index keys: from this pre-RoPE latent at kv sources that are index
    // sources, RoPE'd at the same group position (model.py Indexer.forward).
    ggml_tensor * index_key = nullptr;
    ggml_tensor * index_cache_source = index_cache;
    if (latent_index && latent_index->indexer_k && latent_index->indexer_k_norm && index_cache) {
        const int index_dim = (int) index_cache->ne[0];
        index_key = ggml_mul_mat(ctx, latent_index->indexer_k, pooled);
        index_key = build_rms_norm(ctx, index_key, latent_index->indexer_k_norm, rms_eps);
        index_key = build_tail_rope_2d(ctx, index_key, comp_pos, n_rot, index_dim, 1,
                                       compress_rope_freq_base, rope_scale, 1.0f, rope_attn,
                                       rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
        index_key = ggml_ds4_indexer_qat_plain(ctx, ggml_cont(ctx, index_key));
    }
    pooled = build_tail_rope_2d(ctx, pooled, comp_pos, n_rot, head_dim, 1,
                                compress_rope_freq_base, rope_scale, 1.0f, rope_attn,
                                rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
    if (indexer_qat) {
        pooled = ggml_ds4_indexer_qat(ctx, ggml_cont(ctx, pooled));
    }
    if (current_comp_out) {
        *current_comp_out = pooled;
    }

    ggml_tensor * pooled_f16 = ggml_cast(ctx, pooled, GGML_TYPE_F16);
    const int comp_row = token_pos / ratio;
    if ((!comp_rows_inp || !paged_physical_row) &&
        comp_row >= (int) comp_cache->ne[1]) {
        return;
    }

    if (comp_rows_inp) {
        ggml_tensor * first_comp_row = comp_rows_inp;
        if (ggml_nelements(first_comp_row) > 1) {
            first_comp_row = ggml_view_1d(ctx, first_comp_row, 1, 0);
        }
        comp_cache_source = ggml_set_rows(ctx, comp_cache, pooled, first_comp_row);
        ggml_build_forward_expand(gf, comp_cache_source);
    } else {
        ggml_tensor * comp_slot = ggml_view_2d(
            ctx, comp_cache, head_dim, 1, comp_cache->nb[1],
            (size_t)comp_row * comp_cache->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, pooled_f16, comp_slot));
    }

    if (comp_cache_source_out) {
        *comp_cache_source_out = comp_cache_source;
    }
    if (index_key) {
        if (comp_rows_inp) {
            ggml_tensor * first_comp_row = comp_rows_inp;
            if (ggml_nelements(first_comp_row) > 1) {
                first_comp_row = ggml_view_1d(ctx, first_comp_row, 1, 0);
            }
            index_cache_source = ggml_set_rows(ctx, index_cache, index_key, first_comp_row);
            ggml_build_forward_expand(gf, index_cache_source);
        } else {
            ggml_tensor * index_slot = ggml_view_2d(
                ctx, index_cache, index_cache->ne[0], 1, index_cache->nb[1],
                (size_t) comp_row * index_cache->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cast(ctx, index_key, index_cache->type), index_slot));
        }
        if (index_cache_source_out) *index_cache_source_out = index_cache_source;
    }

    if (batched_rows) {
        const bool second_boundary =
            ratio == 4 && batched_nB == ratio && batched_kv_all &&
            batched_sc_all && comp_pos_inp && comp_rows_inp &&
            ggml_nelements(comp_pos_inp) >= 2 &&
            ggml_nelements(comp_rows_inp) >= 2;
        ggml_tensor * first_prev_kv_checkpoint = nullptr;
        ggml_tensor * first_prev_score_checkpoint = nullptr;
        if (second_boundary && first_prev_kv_src_out &&
            first_prev_kv_dst_out && first_prev_score_src_out &&
            first_prev_score_dst_out) {
            // Preserve the completed first window before the tail overwrites
            // and rotates the ratio-4 state a second time. These are ordinary
            // graph outputs, so the cached verifier owns their device storage
            // and rollback can copy them directly into the persistent state.
            ggml_tensor * first_kv = ggml_cont(ctx, ggml_view_2d(
                ctx, state_kv_source, comp_width, ratio,
                state_kv_source->nb[1],
                (size_t) ratio * state_kv_source->nb[1]));
            ggml_tensor * first_score = ggml_cont(ctx, ggml_view_2d(
                ctx, state_score_source, comp_width, ratio,
                state_score_source->nb[1],
                (size_t) ratio * state_score_source->nb[1]));
            ggml_set_output(first_kv);
            ggml_set_output(first_score);
            ggml_build_forward_expand(gf, first_kv);
            ggml_build_forward_expand(gf, first_score);
            first_prev_kv_checkpoint = first_kv;
            first_prev_score_checkpoint = first_score;
            *first_prev_kv_src_out = first_kv;
            *first_prev_score_src_out = first_score;
            *first_prev_kv_dst_out = ggml_view_2d(
                ctx, state.state_kv, comp_width, ratio,
                state.state_kv->nb[1], 0);
            *first_prev_score_dst_out = ggml_view_2d(
                ctx, state.state_score, comp_width, ratio,
                state.state_score->nb[1], 0);
            GGML_ASSERT(
                ggml_backend_view_init(*first_prev_kv_dst_out) ==
                GGML_STATUS_SUCCESS);
            GGML_ASSERT(
                ggml_backend_view_init(*first_prev_score_dst_out) ==
                GGML_STATUS_SUCCESS);
        }
        if (ratio == 4) {
            // Rotate the completed current window into the previous half.
            // When the first window is checkpointed, rotate from that owned
            // copy rather than rereading the aliased persistent state. This
            // gives the graph an explicit read-before-write dependency: the
            // checkpoint must complete before rotation can overwrite the
            // current half.
            for (int r = 0; r < ratio; ++r) {
                ggml_tensor * rotation_kv_source =
                    first_prev_kv_checkpoint
                        ? first_prev_kv_checkpoint : state_kv_source;
                ggml_tensor * rotation_score_source =
                    first_prev_score_checkpoint
                        ? first_prev_score_checkpoint : state_score_source;
                const int source_row = first_prev_kv_checkpoint
                    ? r : ratio + r;
                ggml_tensor * src_kv = ggml_view_2d(
                    ctx, rotation_kv_source, comp_width, 1,
                    rotation_kv_source->nb[1],
                    (size_t) source_row * rotation_kv_source->nb[1]);
                ggml_tensor * dst_kv = ggml_view_2d(
                    ctx, state.state_kv, comp_width, 1,
                    state.state_kv->nb[1],
                    (size_t) r * state.state_kv->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, src_kv, dst_kv));

                ggml_tensor * src_sc = ggml_view_2d(
                    ctx, rotation_score_source, comp_width, 1,
                    rotation_score_source->nb[1],
                    (size_t) source_row * rotation_score_source->nb[1]);
                ggml_tensor * dst_sc = ggml_view_2d(
                    ctx, state.state_score, comp_width, 1,
                    state.state_score->nb[1],
                    (size_t) r * state.state_score->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, src_sc, dst_sc));
            }
        }
        ggml_tensor * tail_kv_source = nullptr;
        ggml_tensor * tail_score_source = nullptr;
        if (batched_nB > 0) {
            ggml_tensor * kv_v = ggml_view_2d(
                ctx, batched_kv_all, comp_width, batched_nB,
                batched_kv_all->nb[1],
                (size_t) batched_span_off * batched_kv_all->nb[1]);
            ggml_tensor * sc_v = ggml_view_2d(
                ctx, batched_sc_all, comp_width, batched_nB,
                batched_sc_all->nb[1],
                (size_t) batched_span_off * batched_sc_all->nb[1]);
            kv_v = ggml_cont(ctx, kv_v);
            sc_v = ggml_cont(ctx, sc_v);
            ggml_tensor * rows_v = ggml_view_1d(
                ctx, state_rows_inp, batched_nB,
                (size_t) batched_span_off * state_rows_inp->nb[0]);
            tail_kv_source = ggml_set_rows(ctx, state.state_kv, kv_v, rows_v);
            tail_score_source = ggml_set_rows(ctx, state.state_score, sc_v, rows_v);
            ggml_build_forward_expand(gf, tail_kv_source);
            ggml_build_forward_expand(gf, tail_score_source);
        }

        // q=5 can start on the last position of a ratio-4 window. In that
        // shape the first token flushes one row and the four-token tail fills
        // and flushes the next window. Pool the second window in the same
        // graph, then rotate it into the persistent previous half.
        if (second_boundary && tail_kv_source && tail_score_source) {
            const size_t hi_off_kv =
                (size_t) ratio * tail_kv_source->nb[1] +
                (size_t) head_dim * tail_kv_source->nb[0];
            const size_t hi_off_sc =
                (size_t) ratio * tail_score_source->nb[1] +
                (size_t) head_dim * tail_score_source->nb[0];
            ggml_tensor * prev_kv = ggml_view_2d(
                ctx, tail_kv_source, head_dim, ratio,
                tail_kv_source->nb[1], 0);
            ggml_tensor * cur_kv_hi = ggml_view_2d(
                ctx, tail_kv_source, head_dim, ratio,
                tail_kv_source->nb[1], hi_off_kv);
            ggml_tensor * prev_sc = ggml_view_2d(
                ctx, tail_score_source, head_dim, ratio,
                tail_score_source->nb[1], 0);
            ggml_tensor * cur_sc_hi = ggml_view_2d(
                ctx, tail_score_source, head_dim, ratio,
                tail_score_source->nb[1], hi_off_sc);
            ggml_tensor * second_kv = ggml_concat(
                ctx, prev_kv, cur_kv_hi, 1);
            ggml_tensor * second_sc = ggml_concat(
                ctx, prev_sc, cur_sc_hi, 1);
            ggml_tensor * second_sc_t = ggml_cont(
                ctx, ggml_transpose(ctx, second_sc));
            ggml_tensor * second_kv_t = ggml_cont(
                ctx, ggml_transpose(ctx, second_kv));
            ggml_tensor * second_probs = ggml_soft_max(ctx, second_sc_t);
            ggml_tensor * second_weighted = ggml_mul(
                ctx, second_probs, second_kv_t);
            ggml_tensor * second_pooled = ggml_reshape_1d(
                ctx, ggml_sum_rows(ctx, second_weighted), head_dim);
            second_pooled = ggml_cont(ctx, second_pooled);
            second_pooled = build_rms_norm(
                ctx, second_pooled, norm_weight, rms_eps);
            second_pooled = ggml_reshape_2d(
                ctx, second_pooled, head_dim, 1);
            ggml_tensor * second_comp_pos = ggml_view_1d(
                ctx, comp_pos_inp, 1, comp_pos_inp->nb[0]);
            second_pooled = build_tail_rope_2d(
                ctx, second_pooled, second_comp_pos, n_rot, head_dim, 1,
                compress_rope_freq_base, rope_scale, 1.0f, rope_attn,
                rope_yarn_beta_fast, rope_yarn_beta_slow, rope_orig_ctx);
            if (indexer_qat) {
                second_pooled = ggml_ds4_indexer_qat(
                    ctx, ggml_cont(ctx, second_pooled));
            }
            ggml_tensor * second_comp_row = ggml_view_1d(
                ctx, comp_rows_inp, 1, comp_rows_inp->nb[0]);
            comp_cache_source = ggml_set_rows(
                ctx, comp_cache_source, second_pooled, second_comp_row);
            ggml_build_forward_expand(gf, comp_cache_source);

            for (int r = 0; r < ratio; ++r) {
                ggml_tensor * src_kv = ggml_view_2d(
                    ctx, tail_kv_source, comp_width, 1,
                    tail_kv_source->nb[1],
                    (size_t) (ratio + r) * tail_kv_source->nb[1]);
                ggml_tensor * dst_kv = ggml_view_2d(
                    ctx, state.state_kv, comp_width, 1,
                    state.state_kv->nb[1],
                    (size_t) r * state.state_kv->nb[1]);
                ggml_build_forward_expand(
                    gf, ggml_cpy(ctx, src_kv, dst_kv));
                ggml_tensor * src_sc = ggml_view_2d(
                    ctx, tail_score_source, comp_width, 1,
                    tail_score_source->nb[1],
                    (size_t) (ratio + r) * tail_score_source->nb[1]);
                ggml_tensor * dst_sc = ggml_view_2d(
                    ctx, state.state_score, comp_width, 1,
                    state.state_score->nb[1],
                    (size_t) r * state.state_score->nb[1]);
                ggml_build_forward_expand(
                    gf, ggml_cpy(ctx, src_sc, dst_sc));
            }
            if (comp_cache_source_out) {
                *comp_cache_source_out = comp_cache_source;
            }
        }
        return;
    }
    if (ratio == 4 && flush_rows_inp) {
        // Stable-topology flush: copy the cur half onto rows given by the
        // input (prev half [0..3] at flush, cur half itself [4..7] = no-op
        // otherwise). Values are read through the set_rows source so this
        // step's state write is ordered first.
        ggml_tensor * cur_kv_vals = ggml_cont(ctx, ggml_view_2d(
            ctx, state_kv_source, comp_width, ratio, state_kv_source->nb[1],
            (size_t) ratio * state_kv_source->nb[1]));
        ggml_tensor * cur_sc_vals = ggml_cont(ctx, ggml_view_2d(
            ctx, state_score_source, comp_width, ratio, state_score_source->nb[1],
            (size_t) ratio * state_score_source->nb[1]));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, state.state_kv, cur_kv_vals, flush_rows_inp));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, state.state_score, cur_sc_vals, flush_rows_inp));
    } else if (ratio == 4) {
        for (int r = 0; r < ratio; ++r) {
            ggml_tensor * src_kv = ggml_view_2d(ctx, state.state_kv, comp_width, 1,
                                                state.state_kv->nb[1],
                                                (size_t)(ratio + r) * state.state_kv->nb[1]);
            ggml_tensor * dst_kv = ggml_view_2d(ctx, state.state_kv, comp_width, 1,
                                                state.state_kv->nb[1],
                                                (size_t)r * state.state_kv->nb[1]);
            ggml_tensor * src_sc = ggml_view_2d(ctx, state.state_score, comp_width, 1,
                                                state.state_score->nb[1],
                                                (size_t)(ratio + r) * state.state_score->nb[1]);
            ggml_tensor * dst_sc = ggml_view_2d(ctx, state.state_score, comp_width, 1,
                                                state.state_score->nb[1],
                                                (size_t)r * state.state_score->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src_kv, dst_kv));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src_sc, dst_sc));
            ggml_tensor * dup_kv = ggml_view_2d(ctx, state.state_kv, comp_width, 1,
                                                state.state_kv->nb[1],
                                                (size_t)(ratio + r) * state.state_kv->nb[1]);
            ggml_tensor * dup_sc = ggml_view_2d(ctx, state.state_score, comp_width, 1,
                                                state.state_score->nb[1],
                                                (size_t)(ratio + r) * state.state_score->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, dst_kv, dup_kv));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, dst_sc, dup_sc));
        }
    }
}

static void build_indexer_compressor_step(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur_last,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4CompressorState & indexer_compressor,
        ggml_tensor * index_comp_kv,
        int token_pos,
        ggml_tensor * ape_row_inp,
        ggml_tensor * state_rows_inp,
        ggml_tensor * comp_rows_inp,
        ggml_tensor * comp_pos_inp,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        ggml_tensor ** index_comp_cache_source_out = nullptr,
        ggml_tensor * flush_rows_inp = nullptr,
        ggml_tensor * cur_all = nullptr,
        int n_tokens_all = 1,
        int kv_start_all = -1,
        bool indexer_qat = false,
        ggml_tensor ** current_comp_out = nullptr,
        bool paged_physical_row = false,
        DeepSeek4SpecBoundaryCheckpointLayer * checkpoint = nullptr) {
    build_compressor_step(ctx, gf, cur_last,
                          L.indexer_compressor_ape,
                          L.indexer_compressor_kv,
                          L.indexer_compressor_gate,
                          L.indexer_compressor_norm,
                          indexer_compressor,
                          index_comp_kv,
                          4,
                          w.n_indexer_head_dim,  // indexer head_dim = 128
                          token_pos,
                          w.n_rot,
                          w.rms_eps,
                          w.compress_rope_freq_base,
                          w.rope_scale_factor,
                          w.rope_yarn_beta_fast,
                          w.rope_yarn_beta_slow,
                          (int)w.rope_orig_ctx,
                          ape_row_inp,
                          state_rows_inp,
                          comp_rows_inp,
                          comp_pos_inp,
                          i64_array_inputs,
                          i32_array_inputs,
                          index_comp_cache_source_out,
                          flush_rows_inp,
                          cur_all,
                          n_tokens_all,
                          kv_start_all,
                          indexer_qat,
                          current_comp_out,
                          paged_physical_row,
                          /*prepared_kv=*/nullptr,
                          /*prepared_score=*/nullptr,
                          checkpoint ? &checkpoint->index_kv_src : nullptr,
                          checkpoint ? &checkpoint->index_kv_dst : nullptr,
                          checkpoint ? &checkpoint->index_score_src : nullptr,
                          checkpoint ? &checkpoint->index_score_dst : nullptr);
}

static int ds4_comp_rows_used(const ggml_tensor * comp_cache, int n_cached, int ratio, int token_pos) {
    if (!comp_cache || ratio <= 0) {
        return 0;
    }
    // n_cached is the committed count before this graph.  A multi-token
    // prefill graph may cross several compressor boundaries, so derive the
    // live count from the query position rather than adding at most one row.
    const int through_position = (token_pos + 1) / ratio;
    return std::min(std::max(n_cached, through_position),
                    (int) comp_cache->ne[1]);
}

// Round the live compressed-row count up to a fixed stride so the fused decode
// graph topology repeats across steps (enabling CUDA/HIP graph replay).
//
// The rows in [n_comp, padded) are masked to -1e30 in the score matrix and
// underflow to exactly 0 in softmax, so they contribute no value. They do
// change the arithmetic: the reduction they join is longer, and a longer
// parallel reduction sums in a different order, so the surviving terms round
// differently. Two strides therefore do not agree token-for-token on a
// generation long enough to cross a boundary where their padding differs.
//
// Measured on a Radeon 8060S (gfx1151) with DeepSeek V4 Flash, DSpark q=4,
// temperature 0, a free-form prompt and 200 generated tokens, each stride
// deterministic across its own runs:
//
//   stride 16   326182af...  (repeated, identical)
//   stride 128  973cc7a4...
//
// A 128-token benchmark prompt stays identical between the two, which is how
// this went unnoticed: it never crosses a differing boundary. Quality is not
// affected either way (60/60 on the exact-copy fidelity check in DS4.md), and
// the coarser stride is much faster because the padded row count is part of
// the fused verify graph's shape key -- see the pull request. But it is a
// speed/exactness trade, not a free one, so treat a change of stride the way
// you would treat --ds4-prefill sparse.
static int ds4_comp_pad_stride() {
    static const int stride = [] {
        constexpr int default_stride = 16;
        const char * raw = std::getenv("LUCE_DS4_COMP_PAD_STRIDE");
        if (!raw || !*raw) return default_stride;
        const int requested = std::atoi(raw);
        switch (requested) {
            case 16:
            case 32:
            case 64:
            case 128:
                return requested;
            default:
                std::fprintf(stderr,
                    "[deepseek4] invalid LUCE_DS4_COMP_PAD_STRIDE=%s; "
                    "using %d\n",
                    raw, default_stride);
                return default_stride;
        }
    }();
    return stride;
}

static int ds4_padded_comp_rows(int n_comp, int cap) {
    if (n_comp <= 0) return 0;
    const int stride = ds4_comp_pad_stride();
    const int padded = ((n_comp + stride - 1) / stride) * stride;
    return padded < cap ? padded : cap;
}

static int ds4_padded_gathered_raw_rows(int n_raw) {
    if (n_raw <= 0) return 0;
    constexpr int stride = 16;
    const int padded = ((n_raw + stride - 1) / stride) * stride;
    return std::min(padded, (int) DS4_PAGE_TOKENS - 1);
}

ggml_tensor * deepseek4_indexer_visibility_suffix(
        ggml_context * ctx, ggml_tensor * mask, int first_scored, int n_scored) {
    if (!mask) return nullptr;
    GGML_ASSERT(mask->type == GGML_TYPE_F32 && ggml_is_matrix(mask));
    GGML_ASSERT(first_scored >= 0 && n_scored > 0);
    GGML_ASSERT(mask->ne[1] == (int64_t) first_scored + n_scored);
    if (first_scored == 0) return mask;
    // Query, head weights, positions and per-token visibility must all start
    // at the same lane after skipping the identity-selected prefix.
    return ggml_cont(ctx, ggml_view_2d(
        ctx, mask, mask->ne[0], n_scored, mask->nb[1],
        (size_t) first_scored * mask->nb[1]));
}

ggml_tensor * deepseek4_build_indexer_topk(
        ggml_context * ctx,
        ggml_tensor * qr_norm,        // [n_lora_q, n_tokens]
        ggml_tensor * cur,            // [n_embd, n_tokens]
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        ggml_tensor * index_comp_source,
        int n_comp,
        int kv_start,
        int n_tokens,
        int ratio,
        ggml_tensor * rope_pos,
        ggml_tensor * visibility_mask,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        DeepSeek4IndexCandidates * candidates,
        ggml_tensor * compressed_row_map, int canonical_page_rows) {
    if (!qr_norm || !cur || !L.indexer_attn_q_b || !L.indexer_proj ||
        !index_comp_source || !rope_pos || n_tokens <= 0 ||
        n_comp <= w.n_indexer_top_k) {
        return nullptr;
    }

    const int n_indexer_head = w.n_indexer_head;
    const int head_dim = w.n_indexer_head_dim;
    const int top_k = std::min(n_comp, w.n_indexer_top_k);
    // A token with <= top_k visible compressed rows needs no ranking: selecting
    // [0,top_k) and retaining the ordinary causal mask is exactly equivalent.
    // Score only the suffix beginning with the first token that can see row
    // top_k (position ratio * (top_k + 1) - 1). For a zero-prefix ratio-4 2K
    // request this shrinks 2164 score rows to just 113.
    const int first_scored = std::max(
        0, std::min(n_tokens, ratio * (top_k + 1) - 1 - kv_start));
    const int n_scored = n_tokens - first_scored;
    if (n_scored <= 0) return nullptr;

    auto token_slice = [&](ggml_tensor * input, int width) {
        if (first_scored == 0) return input;
        return ggml_view_2d(
            ctx, input, width, n_scored, input->nb[1],
            (size_t) first_scored * input->nb[1]);
    };
    qr_norm = token_slice(qr_norm, (int) qr_norm->ne[0]);
    cur = token_slice(cur, (int) cur->ne[0]);
    visibility_mask = deepseek4_indexer_visibility_suffix(
        ctx, visibility_mask, first_scored, n_scored);
    if (first_scored > 0) {
        rope_pos = ggml_view_1d(
            ctx, rope_pos, n_scored,
            (size_t) first_scored * rope_pos->nb[0]);
    }

    // Official indexer graph: q_a-normalized query projection, tail RoPE,
    // FP4 QAT (after a Hadamard rotation where w.indexer_rotate), per-head
    // scalar projection, ReLU dot products, weighted head reduction and top-k
    // selection for every query token.
    ggml_tensor * index_q = ggml_mul_mat(ctx, L.indexer_attn_q_b, qr_norm);
    // The FP16 BLAS accumulator can change with query batch shape. This
    // projection feeds a discontinuous FP4-QAT/top-k decision, so allow the
    // caller to request the existing high-precision GEMM path locally.
    if (ds4_env_flag("LUCE_DS41_INDEXER_F32_PREC")) {
        ggml_mul_mat_set_prec(index_q, GGML_PREC_F32);
    }
    index_q = ggml_reshape_3d(
        ctx, index_q, head_dim, n_indexer_head, n_scored);

    const float rope_scale = w.rope_scale_factor > 0.0f
        ? (1.0f / w.rope_scale_factor) : 1.0f;
    float rope_attn = 1.0f;
    if (rope_scale > 0.0f) {
        rope_attn /= 1.0f + 0.1f * logf(1.0f / rope_scale);
    }
    index_q = build_tail_rope_3d(
        ctx, index_q, rope_pos, w.n_rot, head_dim, n_indexer_head,
        n_scored, w.compress_rope_freq_base, rope_scale, 1.0f,
        rope_attn, w.rope_yarn_beta_fast, w.rope_yarn_beta_slow,
        (int) w.rope_orig_ctx);
    const bool capture_indexer = std::getenv("LUCE_DS41_INDEXER_STATE_PREFIX") &&
        w.layers.size() > 24 && &L == &w.layers[24] && n_tokens > 1;
    auto retain_indexer = [&](ggml_tensor * tensor, const char * name) {
        if (capture_indexer) { ggml_set_name(tensor, name); ggml_set_output(tensor); }
    };
    retain_indexer(index_q, "ds41-index-query-before-qat");
    index_q = w.indexer_rotate ? ggml_ds4_indexer_qat(ctx, ggml_cont(ctx, index_q))
                               : ggml_ds4_indexer_qat_plain(ctx, ggml_cont(ctx, index_q));
    retain_indexer(index_q, "ds41-index-query-after-qat");
    // QAT emits power-of-two-scaled E2M1 values, all exactly representable in
    // FP16. For prefill-sized query batches, materializing that representation
    // once avoids converting the same query again in every compressed-row
    // tile; decode and verify batches keep the F32 query, where the cast would
    // be pure overhead. Part of the gfx1151 sparse-prefill profile;
    // LUCE_DS4_INDEXER_F16_Q=0 is the kill switch.
    constexpr int indexer_f16_query_min_scored = 256;
    if (n_scored >= indexer_f16_query_min_scored &&
        ds4_env_flag("LUCE_DS4_INDEXER_F16_Q")) {
        index_q = ggml_cast(ctx, index_q, GGML_TYPE_F16);
    }

    ggml_tensor * head_weights = ggml_mul_mat(ctx, L.indexer_proj, cur);
    head_weights = ggml_scale(ctx, head_weights,
                              1.0f / std::sqrt((float) head_dim * (float) n_indexer_head));

    retain_indexer(head_weights, "ds41-index-head-weights");
    ggml_tensor * comp = compressed_row_map ? index_comp_source : ggml_view_2d(
        ctx, index_comp_source, head_dim, n_comp,
        index_comp_source->nb[1], 0);
    GGML_ASSERT(comp->type == GGML_TYPE_F16);
    GGML_ASSERT(ggml_is_contiguous(comp));

    // The fused scorer avoids retaining [n_comp,64,n_tokens] per-head dots.
    // Its decode specialization treats the 64 heads as the WMMA row batch,
    // eliminating the old 16-token tile's 15/16 wasted work at n_scored=1.
    // A live visibility mask also makes padded decode graphs safe to replay as
    // compressed rows are appended within the padding stride.
    retain_indexer(comp, "ds41-index-keys");
    const bool restricted_blocks = candidates &&
        n_comp > w.candidate_topk_blocks * w.candidate_block_size;
    const int binary_candidates=ds41_binary_indexer_candidates();
#if defined(GGML_USE_HIP) || defined(LUCE_BACKEND_HIP)
    // Null backend denotes metadata-only capacity sizing; a physical CPU
    // backend must retain the exact scorer instead of requesting HIP kernels.
    const bool binary_backend = !w.backend || ggml_backend_is_cuda(w.backend);
#else
    const bool binary_backend = false;
#endif
    const bool binary_eligible=binary_backend && deepseek4_binary_indexer_eligible(
        n_comp,n_scored,binary_candidates,top_k,restricted_blocks && candidates->source);
    ggml_tensor * selected = nullptr;
    if(binary_eligible) {
        // Repacking once per executed graph is deliberately stateless: appended,
        // overwritten, rolled-back and restored keys cannot leave stale signs.
        // Query columns share the packed copy; its lifetime/scratch is gallocr-owned.
        auto *packed=ggml_ds41_indexer_pack(ctx,comp);
        auto *blocks=restricted_blocks && candidates->blocks
            ? ggml_cont(ctx,candidates->blocks) : nullptr;
        selected=ggml_ds41_indexer_topk(ctx,index_q,head_weights,comp,packed,
            visibility_mask,compressed_row_map,blocks,kv_start+first_scored,ratio,
            binary_candidates,top_k,compressed_row_map!=nullptr,w.candidate_block_size);
        retain_indexer(selected,"ds41-index-binary-selected");
    } else {
        ggml_tensor * scores = compressed_row_map
            ? ggml_ds4_indexer_score_tokenwise_mapped(ctx, index_q, head_weights, comp,
                compressed_row_map, visibility_mask, kv_start + first_scored, ratio)
            : ggml_ds4_indexer_score_masked(ctx, index_q, head_weights, comp,
                visibility_mask, kv_start + first_scored, ratio);
        if (compressed_row_map && canonical_page_rows >= 32 &&
            ds4_env_flag("LUCE_DS41_INDEXER_DIRECT_PAGED_B"))
            ggml_ds4_indexer_score_set_paged_tiles(scores, canonical_page_rows);
        retain_indexer(scores, "ds41-index-scores");
        // Candidate blocks (model.py Indexer.forward): only once a query can see
        // more rows than the candidate blocks hold does the restriction change
        // anything, and the source and its readers see the same rows.
        ggml_tensor * ranked = nullptr;
        if (candidates && n_comp > w.candidate_topk_blocks * w.candidate_block_size) {
            // A query that sees that many rows is far past the identity prefix.
            GGML_ASSERT(first_scored == 0);
            if (candidates->source) {
                candidates->blocks = deepseek4_candidate_blocks(
                    ctx, scores, rope_pos, ratio, w.candidate_topk_blocks, w.candidate_block_size);
            } else if (candidates->blocks) {
                GGML_ASSERT(candidates->blocks->ne[0] == w.candidate_topk_blocks &&
                            candidates->blocks->ne[1] == n_tokens);
                // The mask op writes a new tensor: it stands in for the copy below.
                ranked = deepseek4_restrict_to_candidate_blocks(
                    ctx, scores, ggml_cont(ctx, candidates->blocks), w.candidate_block_size);
            }
        }
        if (!ranked) {
            // Both scorer constructors allocate fresh contiguous F32 scores.
            // Top-k reads keys and writes a separate I32 tensor; retaining the
            // producer edge avoids an otherwise redundant full score copy.
            GGML_ASSERT(scores->op == GGML_OP_DS4_INDEXER_SCORE &&
                        scores->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(scores) && !scores->view_src);
        }
        selected = ggml_top_k(ctx, ranked ? ranked : scores, top_k);
    }
    if (first_scored == 0) return selected;

    ggml_tensor * identity = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, top_k, first_scored);
    ggml_set_input(identity);
    std::vector<int32_t> identity_values((size_t) top_k * first_scored);
    for (int t = 0; t < first_scored; ++t) {
        for (int k = 0; k < top_k; ++k) {
            identity_values[(size_t) t * top_k + k] = k;
        }
    }
    i32_array_inputs.push_back({identity, std::move(identity_values)});
    return ggml_concat(ctx, identity, selected, 1);
}

// ─── MLA Attention Block ────────────────────────────────────────────────

// All persistent and live-state bindings consumed by one MLA lane.  Keeping
// this internal seam tensor-based is intentional: a paged adapter can later
// supply gathered history and slot-specific compressor state without the
// graph builder consulting DeepSeek4LayerCache or host cache counters.
struct DeepSeek4MlaLaneBindings {
    enum class HistoryMode {
        ContiguousRing,
        ChronologicalGathered,
    };

    HistoryMode history_mode = HistoryMode::ContiguousRing;
    // Expert-parallel cluster head split:
    // build query heads [head_begin, head_begin + head_count) only; 0 = all.
    // The output projection then yields a partial sum over this rank's
    // output groups, which the caller all-reduces.
    int head_begin = 0;
    int head_count = 0;
    // Raw rows before this position are outside the current window
    // (DeepSeek4LayerCache::swa_floor).
    int swa_floor = 0;
    // In gathered mode these are immutable, chronological attention inputs.
    // Counts are explicit so adapters may bind capacity-padded tensors.
    ggml_tensor * prepared_raw_attention = nullptr;
    // Return the ordinary mapped flash operands without executing attention.
    // Cache mutations and selection publication retain their normal order.
    ggml_tensor ** deferred_paged_flash = nullptr;
    ggml_tensor * raw_history = nullptr;
    int n_raw_history = 0;
    ggml_tensor * comp_history = nullptr;
    ggml_tensor * paged_comp_rows = nullptr; // logical chronological rows -> canonical F16 cache
    int n_comp_history = 0;
    bool compressed_map_includes_current = false;
    int indexer_page_rows = 0; // certified chronological canonical page map only
    ggml_tensor * index_comp_history = nullptr;
    int n_index_comp_history = 0;

    // Persistent mutation targets are deliberately independent of history.
    ggml_tensor * raw_kv = nullptr;
    ggml_tensor * comp_kv = nullptr;
    ggml_tensor * index_comp_kv = nullptr;
    ggml_tensor * raw_write_rows = nullptr;
    ggml_tensor * comp_write_rows = nullptr;
    ggml_tensor * index_comp_write_rows = nullptr;
    ggml_tensor * comp_read_rows = nullptr;       // GET_ROWS requires I32
    ggml_tensor * index_comp_read_rows = nullptr;

    // Optional passive outputs let a future adapter scatter current products.
    ggml_tensor ** current_raw_out = nullptr;
    ggml_tensor ** current_comp_out = nullptr;
    ggml_tensor ** current_index_comp_out = nullptr;
    // False is the padding/inactive-lane contract: build attention against the
    // supplied padded history, but emit no persistent current-row mutations.
    // write_comp is additionally false on a layer that reads another layer's
    // compressed rows (V4.1 readers): it never runs a compressor.
    bool write_raw = true;
    bool write_comp = true;
    DeepSeek4CompressorState * attn_compressor = nullptr;
    DeepSeek4CompressorState * indexer_compressor = nullptr;
    // Top-k sharing (w.shared_index_topk): the selection of the latest index
    // source ([top_k, n_tokens] I32, compressed-span indices, or null while
    // every query sees at most top_k rows). An index source stores its own
    // here; a layer after it attends over the one it finds.
    ggml_tensor ** index_selection = nullptr;
    int n_comp_live = 0;
    int n_index_comp_live = 0;
    int n_comp_committed = 0;
};

// Projection/RoPE products handed to the history/update portion of a lane.
// This is deliberately a passive bundle: introducing graph operations in a
// separate builder would risk changing decode graph ordering.
struct DeepSeek4PreparedProjectedLane {
    ggml_tensor * normalized_q_lora = nullptr;
    ggml_tensor * q = nullptr;
    ggml_tensor * kv = nullptr;
    ggml_tensor * rope_pos = nullptr;
    ggml_tensor * compressor_kv = nullptr;
    ggml_tensor * compressor_score = nullptr;
};

// Lane batch (LUCE_DS4_LANE_BATCH): a tokenwise verify lane runs its cache
// mutations and its row selection, then hands the attention to the caller,
// which attends for every lane in one op (build_mla_lane_batch_attention)
// and writes the raw ring rows after it.
struct DeepSeek4LaneDeferral {
    // In: the caller selects the compressed rows of every lane at once (the
    // shared top-k of a V4.1 index source and the layers after it).
    bool          external_selection = false;
    // Out.
    bool          deferred = false;
    ggml_tensor * selection = nullptr;     // I32 [rows, 1]: identity or shared top-k
    ggml_tensor * comp_source = nullptr;   // compressed rows after this lane's update
    ggml_tensor * index_comp_source = nullptr;  // index keys after this lane's update
    int           n_comp_attn = 0;
};

// Per-layer RoPE parameters. Compressed layers use YaRN scaling, and
// attn_factor cancels the magnitude scaling rope_yarn applies.
struct Ds4RopeParams {
    float freq = 0.0f;
    float scale = 1.0f;
    float ext = 0.0f;
    float attn = 1.0f;
    int n_ctx_orig = 0;
};

static Ds4RopeParams ds4_rope_params(const DeepSeek4Weights & w, int ratio) {
    const bool compressed = ratio > 0;
    Ds4RopeParams p;
    p.freq = compressed ? w.compress_rope_freq_base : w.rope_freq_base;
    p.scale = compressed ? (1.0f / w.rope_scale_factor) : 1.0f;
    p.ext = compressed ? 1.0f : 0.0f;
    if (p.ext != 0.0f && p.scale > 0.0f) {
        p.attn /= (1.0f + 0.1f * logf(1.0f / p.scale));
    }
    p.n_ctx_orig = (int) w.rope_orig_ctx;
    return p;
}

// Keep a packed prompt step on per-column-exact matmul dispatch. The
// requested width is the generic per-column-exact MMVQ/MMVF width; ROCmFP4
// dense weights have a gfx1151 weight-reuse kernel that is bit-identical per
// column up to sixteen columns and reads the weights once, and narrow F16
// weights stay exact on MMVF through eight columns. Higher tensor axes
// (output-projection groups) stay intact.
static ggml_tensor * ds4_mul_mat_columns(
        ggml_context * ctx, ggml_tensor * weights, ggml_tensor * input,
        int columns) {
    return build_column_projection(ctx,weights,input,columns);
}

static ggml_tensor *ds4_try_cohort_hilo(ggml_context *ctx, const DeepSeek4Weights &w,
        ggml_tensor *weight, ggml_tensor *input, int role, bool typed_cohort) {
    return luce::deepseek4::build_admitted_mxfp8_hilo_projection(ctx, weight, input, role,
        w.mxfp8_hilo_weight_owner, w.mxfp8_hilo_receipts, typed_cohort,
        w.admitted_cohort_mxfp8_hilo && w.admitted_cohort_mxfp8_hilo_allocation);
}

// Q/KV projections and their tail RoPE are independent per token. A paged
// caller can evaluate them once at width q and hand each lane a column view,
// avoiding one reread of all three projection weights per active lane.
static DeepSeek4PreparedProjectedLane build_mla_qkv_projection(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int n_tokens, int projection_columns = 0,
        int head_begin = 0, int head_count = 0, bool cohort_hilo = false) {
    DeepSeek4PreparedProjectedLane out;
    ggml_tensor * qr = ds4_mul_mat_columns(ctx, L.attn_q_a, cur, projection_columns);
    qr = build_rms_norm(ctx, qr, L.attn_q_a_norm, w.rms_eps);
    // Head split: a contiguous range of q_b output rows, so the view stays
    // contiguous and a codebook registry keyed by pointer still resolves it.
    const int n_head = head_count > 0 ? head_count : w.n_head;
    if (head_count == 0 && w.cluster_heads_local > 0) {
        GGML_ABORT("deepseek4: this cluster rank holds only its attention heads "
                   "but a graph attends with all of them");
    }
    ggml_tensor * q_b_w = head_count > 0
        ? ggml_view_2d(ctx, L.attn_q_b, L.attn_q_b->ne[0], (int64_t) n_head * w.head_dim,
                       L.attn_q_b->nb[1], (size_t) head_begin * w.head_dim * L.attn_q_b->nb[1])
        : L.attn_q_b;
    ggml_tensor * q = ds4_try_cohort_hilo(ctx, w, q_b_w, qr, GGML_DS41_MXFP8_HILO_Q_B, cohort_hilo);
    if (!q) q = ds4_mul_mat_columns(ctx, q_b_w, qr, projection_columns);
    q = ggml_reshape_3d(ctx, q, w.head_dim, n_head, n_tokens);
    // V4 normalizes every query head to unit RMS after wq_b (model.py:
    // q *= rsqrt(mean(q^2) + eps)); V4.1 dropped that step.
    if (w.attn_q_head_norm) {
        q = ggml_rms_norm(ctx, q, w.rms_eps);
    }

    ggml_tensor * kv = ds4_mul_mat_columns(ctx, L.attn_kv, cur, projection_columns);
    kv = build_rms_norm(ctx, kv, L.attn_kv_a_norm, w.rms_eps);

    out.normalized_q_lora = qr;
    out.q = q;
    out.kv = kv;
    return out;
}

static void build_mla_qkv_rope(
        ggml_context * ctx,
        DeepSeek4PreparedProjectedLane & p,
        const DeepSeek4Weights & w,
        const Ds4RopeParams & rope,
        int n_tokens,
        ggml_tensor * rope_pos,
        bool fuse_q_rope) {
    if (!fuse_q_rope) {
        p.q = build_tail_rope_3d(ctx, p.q, rope_pos, w.n_rot, w.head_dim,
                                 (int) p.q->ne[1], n_tokens, rope.freq, rope.scale,
                                 rope.ext, rope.attn, w.rope_yarn_beta_fast,
                                 w.rope_yarn_beta_slow, rope.n_ctx_orig);
    }
    p.kv = build_tail_rope_2d(ctx, p.kv, rope_pos, w.n_rot, w.head_dim,
                              n_tokens, rope.freq, rope.scale, rope.ext,
                              rope.attn, w.rope_yarn_beta_fast,
                              w.rope_yarn_beta_slow, rope.n_ctx_orig);
    p.rope_pos = rope_pos;
}

// Grouped low-rank output projection. Several independent gathered lanes can
// concatenate their pre-projection contexts and share one q-wide evaluation.
static ggml_tensor * build_mla_output_projection(
        ggml_context * ctx,
        ggml_tensor * attn_out,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int n_tokens,
        bool allow_grouped, int projection_columns = 0,
        int head_begin = 0, int head_count = 0, bool cohort_hilo = false) {
#if defined(DS41_COHORT_GRAPH_FIXTURE)
    if(std::getenv("DS41_COHORT_CAPTURE_BOUNDARIES")){ggml_set_name(attn_out,"cohort_debug_rotated");for(auto *base=attn_out;base;base=base->view_src)ggml_set_output(base);}
#endif
    const int heads_per_group = w.n_head / w.n_out_group;
    const int group_dim = w.head_dim * heads_per_group;
    // Head split: this rank's heads are whole output groups, so the first
    // stage takes its groups and the second its columns; the product is a
    // partial sum over the groups, summed across ranks by the caller.
    const bool head_split = head_count > 0 && head_count != w.n_head;
    const int n_groups = head_split ? head_count / heads_per_group : w.n_out_group;
    const int group_first = head_split ? head_begin / heads_per_group : 0;
    attn_out = ggml_reshape_3d(
        ctx, attn_out, group_dim, n_groups, n_tokens);
    attn_out = ggml_permute(ctx, attn_out, 0, 2, 1, 3);
    if (n_tokens == 1) {
        attn_out = ggml_cont(ctx, attn_out);
    }
    // A cluster rank may hold only its own groups (TargetLoadPlan slices).
    const int stored_groups = (int) (L.attn_output_a->ne[1] / w.n_lora_o);
    GGML_ASSERT(stored_groups == w.n_out_group || (head_split && stored_groups == n_groups));
    ggml_tensor * out_a_3d = ggml_reshape_3d(
        ctx, L.attn_output_a, group_dim, w.n_lora_o, stored_groups);
    if (head_split && stored_groups != n_groups) {
        out_a_3d = ggml_view_3d(ctx, out_a_3d, group_dim, w.n_lora_o, n_groups,
                                out_a_3d->nb[1], out_a_3d->nb[2],
                                (size_t) group_first * out_a_3d->nb[2]);
    }
    ggml_tensor * attn_low = ds4_mul_mat_columns(ctx, out_a_3d, attn_out, projection_columns);
#if defined(DS41_COHORT_GRAPH_FIXTURE)
    if(std::getenv("DS41_COHORT_CAPTURE_BOUNDARIES")){ggml_set_name(attn_low,"cohort_debug_attnlow");ggml_set_output(attn_low);}
#endif
    // attn_low is group-major over ne[0] (n_lora_o is the fast axis), so a
    // contiguous group range is a contiguous column range of wo_b; a sliced
    // load already holds just these columns.
    ggml_tensor * out_b_w = head_split && stored_groups != n_groups
        ? ggml_view_2d(ctx, L.attn_output_b, (int64_t) w.n_lora_o * n_groups,
                       L.attn_output_b->ne[1], L.attn_output_b->nb[1],
                       ggml_row_size(L.attn_output_b->type, (int64_t) group_first * w.n_lora_o))
        : L.attn_output_b;

    // The grouped source layout is read by MMQ's activation quantizer and by
    // nothing else, so a projection stored unquantized (BF16 attention from a
    // converter that leaves dense tensors alone) takes the plain path.
    // MXFP8 (native FP8 dense) has no MMQ, so it also takes the plain path.
    const bool grouped_output_projection =
        allow_grouped && !head_split && n_tokens > 1 && ggml_is_quantized(L.attn_output_b->type) &&
        L.attn_output_b->type != GGML_TYPE_MXFP8 &&
        !ds4_env_flag("LUCE_DS4_DISABLE_GROUPED_OUTPUT_PROJECTION");
    if (grouped_output_projection) {
        return ggml_mul_mat_grouped_src(ctx, L.attn_output_b, attn_low);
    }
    attn_low = ggml_cont(ctx, ggml_permute(ctx, attn_low, 0, 2, 1, 3));
    attn_low = ggml_reshape_2d(
        ctx, attn_low, (int64_t) w.n_lora_o * n_groups, n_tokens);
    if (auto *wide = ds4_try_cohort_hilo(ctx, w, out_b_w, attn_low, GGML_DS41_MXFP8_HILO_OUTPUT_B, cohort_hilo)) return wide;
    return ds4_mul_mat_columns(ctx, out_b_w, attn_low, projection_columns);
}

// One lane's column of a batched prologue. These are views only.
static DeepSeek4PreparedProjectedLane ds4_slice_projected_lane(
        ggml_context * ctx,
        const DeepSeek4PreparedProjectedLane & batched,
        const DeepSeek4Weights & w,
        int lane,
        ggml_tensor * lane_rope_pos) {
    DeepSeek4PreparedProjectedLane out;
    out.normalized_q_lora = ggml_view_2d(
        ctx, batched.normalized_q_lora, batched.normalized_q_lora->ne[0], 1,
        batched.normalized_q_lora->nb[1],
        (size_t) lane * batched.normalized_q_lora->nb[1]);
    out.q = ggml_view_3d(
        ctx, batched.q, w.head_dim, batched.q->ne[1], 1,
        batched.q->nb[1], batched.q->nb[2],
        (size_t) lane * batched.q->nb[2]);
    out.kv = ggml_view_2d(
        ctx, batched.kv, batched.kv->ne[0], 1, batched.kv->nb[1],
        (size_t) lane * batched.kv->nb[1]);
    out.rope_pos = lane_rope_pos;
    if (batched.compressor_kv) {
        out.compressor_kv = ggml_view_2d(ctx, batched.compressor_kv,
            batched.compressor_kv->ne[0], 1, batched.compressor_kv->nb[1],
            (size_t) lane * batched.compressor_kv->nb[1]);
        out.compressor_score = ggml_view_2d(ctx, batched.compressor_score,
            batched.compressor_score->ne[0], 1, batched.compressor_score->nb[1],
            (size_t) lane * batched.compressor_score->nb[1]);
    }
    return out;
}

// Segmented K/V is a device-class default (HIP backends), with
// GGML_CUDA_MLA_SEGMENTED_KV=0 as the graph-side kill switch.
static bool ds4_segmented_kv_enabled(const DeepSeek4Weights & w,
        const luce::deepseek4::GraphBackendCapabilities *capabilities = nullptr) {
    const char * segmented_kv_env =
        std::getenv("GGML_CUDA_MLA_SEGMENTED_KV");
    const char * backend_name = w.backend ? ggml_backend_name(w.backend) : nullptr;
    const auto resolved = capabilities ? *capabilities :
        luce::deepseek4::graph_backend_capabilities(backend_name ? backend_name : "");
    const bool segmented_kv_default = resolved.segmented_kv_default;
    return segmented_kv_env
        ? segmented_kv_env[0] != '\0' &&
            std::strcmp(segmented_kv_env, "0") != 0
        : segmented_kv_default;
}

// LUCE_DS4_LANE_BATCH=1: the single-token lanes of a tokenwise verify layer
// attend in one split-KV flash op (build_mla_lane_batch_attention) instead of
// one op chain per lane plus the concatenation of their contexts.
static bool ds4_lane_batch_enabled() {
    static const bool enabled = ds4_env_flag("LUCE_DS4_LANE_BATCH");
    return enabled;
}

// Whether every single-token lane of a tokenwise verify layer takes the
// split-KV selection flash on the F16 segmented cache (the path
// build_mla_attention_lane_core hands to a DeepSeek4LaneDeferral). The lanes
// must share one padded compressed span so their mask rows line up.
static bool ds4_lane_batch_layer_ok(const DeepSeek4Weights & w, int il,
                                    const DeepSeek4LayerCache & lc,
                                    const DeepSeek4LayerCache & comp_lc,
                                    int padded, const ggml_tensor * identity_rows,
                                    const luce::deepseek4::GraphBackendCapabilities *capabilities = nullptr) {
    static const bool f16_kv_lanes = ds4_env_flag("LUCE_DS4_F16_KV_LANES");
    static const bool explicit_split = ds4_env_flag("LUCE_DS4_EXPLICIT_SPLIT");
    static const bool i32_repeat = ds4_env_flag("LUCE_CUDA_I32_REPEAT");
    static const bool no_split_kv = ds4_env_flag("GGML_CUDA_MLA_NO_SPLIT_KV") ||
                                    ds4_env_flag("GGML_DS4_FA_NO_SPLIT_KV");
    // Lanes past the sparse threshold leave the Explicit implementation.
    static const bool sparse_decode = ds4_env_flag("LUCE_DS4_SPARSE_DECODE_FLASH");
    const int ratio = (int) w.compress_ratios[(size_t) il];
    if (!ds4_lane_batch_enabled() || ratio <= 0 || padded <= 1 || sparse_decode ||
        !w.shared_index_topk || w.head_dim != 512 || w.n_rot != 64 ||
        !w.fused_verify_f16_kv || !f16_kv_lanes || !explicit_split ||
        no_split_kv || !ds4_segmented_kv_enabled(w,capabilities) ||
        !lc.raw_kv || lc.raw_kv->type != GGML_TYPE_F16 ||
        !comp_lc.comp_kv || comp_lc.comp_kv->type != GGML_TYPE_F16) {
        return false;
    }
    // Lanes without a shared selection attend through the identity row list;
    // batching it repeats that list on the device (an I32 REPEAT).
    if (padded <= w.n_indexer_top_k &&
        (!identity_rows || padded > identity_rows->ne[0] || !i32_repeat)) {
        return false;
    }
    return true;
}

// `lc` owns the layer's raw ring; `comp_lc` holds the compressed rows it
// attends over (ds4_comp_cache: itself on V4 and at every kv source).
static DeepSeek4MlaLaneBindings deepseek4_contiguous_lane_bindings(
        const DeepSeek4Weights & w,
        int layer_idx,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int token_pos) {
    const int ratio = (int) w.compress_ratios[(size_t) layer_idx];
    DeepSeek4MlaLaneBindings lane;
    lane.history_mode = DeepSeek4MlaLaneBindings::HistoryMode::ContiguousRing;
    lane.raw_kv = lc.raw_kv;
    lane.comp_kv = comp_lc.comp_kv;
    lane.index_comp_kv = comp_lc.index_comp_kv;
    lane.attn_compressor = &comp_lc.attn_compressor;
    lane.indexer_compressor = &comp_lc.indexer_compressor;
    lane.write_comp = deepseek4_is_kv_source(w, layer_idx);
    lane.swa_floor = lc.swa_floor;
    const int committed = ds4_committed_comp_rows(w, comp_lc.n_comp);
    const int committed_index = ds4_committed_comp_rows(w, comp_lc.n_index_comp);
    lane.n_comp_live = ratio > 0
        ? ds4_comp_rows_used(comp_lc.comp_kv, committed, ratio, token_pos) : 0;
    lane.n_index_comp_live = comp_lc.index_comp_kv
        ? ds4_comp_rows_used(comp_lc.index_comp_kv, committed_index, ratio, token_pos) : 0;
    lane.n_comp_committed = committed;
    return lane;
}

static ggml_tensor * build_mla_attention_lane_core(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur,           // [n_embd, n_tokens]
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        const DeepSeek4MlaLaneBindings & lane,
        int layer_idx,
        int kv_start,
        int n_tokens,
        const DeepSeek4AttentionGraphInputs * cached_inputs,
        std::vector<DeepSeek4I32InputBinding> & i32_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4F32ArrayBinding> * f32_array_inputs = nullptr,
        DeepSeek4AttentionImpl attention_impl = DeepSeek4AttentionImpl::Explicit,
        const DeepSeek4PreparedProjectedLane * prepared = nullptr,
        ggml_tensor ** out_attn_context = nullptr,
        DeepSeek4SpecBoundaryCheckpointLayer * boundary_checkpoint = nullptr,
        vision::ImageSpanView image_spans = {},
        DeepSeek4LaneDeferral * deferral = nullptr,
        const luce::deepseek4::GraphBackendCapabilities *capabilities = nullptr,
        size_t *sizing_mask_bytes = nullptr) {

    // Sizing defines precisely the same input tensors. Only their host values
    // are omitted; account the production staging owner using the same count.
    const auto mask_values = [&](size_t count) {
        if (sizing_mask_bytes) {
            if (count > (SIZE_MAX - *sizing_mask_bytes) / sizeof(float))
                throw std::overflow_error("prefill mask staging overflow");
            *sizing_mask_bytes += count * sizeof(float);
            return std::vector<float>{};
        }
        return std::vector<float>(count, 0.0f);
    };
    const int n_embd    = w.n_embd;
    const int head_dim  = w.head_dim;
    const int n_head    = lane.head_count > 0 ? lane.head_count : w.n_head;
    ggml_tensor * attn_sinks_w = (L.attn_sinks && lane.head_count > 0)
        ? ggml_view_1d(ctx, L.attn_sinks, n_head,
                       (size_t) lane.head_begin * ggml_type_size(L.attn_sinks->type))
        : L.attn_sinks;
    const int n_rot     = w.n_rot;
    const int ratio     = w.compress_ratios[layer_idx];
    const bool gathered_history = lane.history_mode ==
        DeepSeek4MlaLaneBindings::HistoryMode::ChronologicalGathered;

    // Existing callers leave prepared null and emit the original prologue in
    // place. Only gathered paged concurrency supplies a q-wide projection.
    DeepSeek4PreparedProjectedLane projected;
    if (!prepared) {
        projected = build_mla_qkv_projection(ctx, cur, w, L, n_tokens, 0,
                                             lane.head_begin, lane.head_count);
    }

    // ── RoPE on Q and KV (tail rotation on last n_rot dims) ────────
    const Ds4RopeParams rope = ds4_rope_params(w, ratio);
    const float rope_freq = rope.freq;
    const float rope_scale = rope.scale;
    const float rope_ext = rope.ext;
    const float rope_attn = rope.attn;
    const int rope_n_ctx_orig = rope.n_ctx_orig;

    // Position tensor for this token batch
    ggml_tensor * rope_pos = prepared ? prepared->rope_pos
                                      : (cached_inputs ? cached_inputs->rope_pos : nullptr);
    if (!rope_pos) {
        rope_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(rope_pos);
        std::vector<int32_t> pos_vals(n_tokens);
        for (int i = 0; i < n_tokens; i++) pos_vals[i] = kv_start + i;
        i32_array_inputs.push_back({rope_pos, std::move(pos_vals)});
    }

    // D=512 flash prefill can rotate Q's 64-d tail inside the exact attention
    // kernel. This avoids materializing cont(nope), cont(tail), rope(tail),
    // and concat(nope, tail) while retaining the same F32 rounding boundary.
    // Cached decode/verification uses the standalone Q rotation. Fusing it
    // changes the adaptive sparse verifier's output even with identical
    // selected rows; keep the validated rounding/materialization boundary.
    // This does not disable sparse flash attention, native F16 KV, inverse
    // RoPE fusion, or the uncached prefill optimization.
    const bool fuse_q_rope = !cached_inputs &&
                             attention_impl != DeepSeek4AttentionImpl::Explicit &&
                             n_tokens > 1 && head_dim == 512 && n_rot == 64;
    if (prepared) {
        projected = *prepared;
    } else {
        build_mla_qkv_rope(
            ctx, projected, w, rope, n_tokens, rope_pos, fuse_q_rope);
    }
    ggml_tensor * qr = projected.normalized_q_lora;
    ggml_tensor * q = projected.q;
    ggml_tensor * kv = projected.kv;

    // ── Causal batched step (exact multi-token target semantics) ───
    // The target model is causal: token i must not attend to batch tokens
    // j > i, must see the compressed-row count as of its own position, and —
    // once the ring has wrapped — must still see the OLD contents of ring
    // slots that later batch tokens overwrite. Default ON for multi-token
    // steps on this path; LUCE_DS4_NO_CAUSAL_VERIFY=1 restores the legacy
    // (bidirectional) behavior for A/B comparison.
    const bool causal_batch = (n_tokens > 1) && !cached_inputs && f32_array_inputs &&
                              (image_spans.size || !ds4_env_flag("LUCE_DS4_NO_CAUSAL_VERIFY"));
    const bool layer_major_batch =
        causal_batch && attention_impl != DeepSeek4AttentionImpl::Explicit;
    ggml_tensor * old_rows_scratch = nullptr;
    ggml_tensor * old_rows_scratch_f16 = nullptr;
    int n_old_rows = 0;
    ggml_tensor * prior_rows_scratch = nullptr;
    ggml_tensor * prior_rows_scratch_f16 = nullptr;
    int n_prior_rows = gathered_history ? lane.n_raw_history : 0;
    const bool fused_causal = cached_inputs && cached_inputs->attn_row_mask && n_tokens > 1;
    // A floored raw window is only modelled by the batched chronological
    // snapshot below; every other path reads ring rows the floor excludes.
    if (lane.swa_floor > 0 && kv_start - lane.swa_floor < w.n_swa &&
        (gathered_history || fused_causal || !layer_major_batch)) {
        std::fprintf(stderr,
                     "[deepseek4] layer %d: a raw-window floor needs the batched prefill path\n",
                     layer_idx);
        return nullptr;
    }
    if (!gathered_history && fused_causal) {
        // Fused verify: ALWAYS q preserved rows so the topology is stable;
        // unwrapped/garbage rows are masked by the host-filled mask values.
        // One runtime-indexed gather of the q overwritten rows before
        // set_rows mutates the ring; the indices are refreshed on every
        // replay so a graph reused at a different raw-ring position stays
        // correct.
        GGML_ASSERT(cached_inputs->preserved_raw_rows &&
                    cached_inputs->preserved_raw_rows->ne[0] == n_tokens);
        old_rows_scratch = deepseek4_preserve_raw_rows(
            ctx, lane.raw_kv, cached_inputs->preserved_raw_rows);
        ggml_build_forward_expand(gf, old_rows_scratch);
        n_old_rows = n_tokens;
        old_rows_scratch_f16 = old_rows_scratch;
        old_rows_scratch = ds4_cast_if_needed(ctx, old_rows_scratch, GGML_TYPE_F32);
    } else if (!gathered_history && causal_batch && !layer_major_batch) {
        // Copy the to-be-overwritten rows FIRST; same-stream build order runs
        // these before the ring writes below.
        for (int ti = 0; ti < n_tokens; ti++) {
            if (kv_start + ti < w.n_swa) continue;   // slot never held an older pos
            ggml_tensor * slot = ggml_view_2d(
                ctx, lane.raw_kv, head_dim, 1, lane.raw_kv->nb[1],
                (size_t)((kv_start + ti) % w.n_swa) * lane.raw_kv->nb[1]);
            ggml_tensor * saved = ggml_cont(ctx, slot);
            ggml_build_forward_expand(gf, saved);
            old_rows_scratch = old_rows_scratch
                ? ggml_concat(ctx, old_rows_scratch, saved, 1) : saved;
            n_old_rows++;
        }
        if (old_rows_scratch) {
            old_rows_scratch = ds4_cast_if_needed(ctx, old_rows_scratch, GGML_TYPE_F32);
        }
    } else if (!gathered_history && layer_major_batch) {
        // Snapshot the chronological pre-chunk window before any ring writes.
        // Attention then consumes [prior F16 rows | current F32 rows], matching
        // the single-token path and avoiding an F16 round-trip for this chunk.
        n_prior_rows = std::min(std::max(0, kv_start - lane.swa_floor), w.n_swa);
        if (n_prior_rows > 0) {
            const int first = (kv_start - n_prior_rows) % w.n_swa;
            const int tail = std::min(n_prior_rows, w.n_swa - first);
            auto snapshot_span = [&](int row, int count) {
                ggml_tensor * span = ggml_view_2d(
                    ctx, lane.raw_kv, head_dim, count, lane.raw_kv->nb[1],
                    (size_t) row * lane.raw_kv->nb[1]);
                return ggml_cont(ctx, span);
            };
            prior_rows_scratch = snapshot_span(first, tail);
            if (tail < n_prior_rows) {
                prior_rows_scratch = ggml_concat(
                    ctx, prior_rows_scratch,
                    snapshot_span(0, n_prior_rows - tail), 1);
                prior_rows_scratch = ggml_cont(ctx, prior_rows_scratch);
            }
            ggml_build_forward_expand(gf, prior_rows_scratch);
            prior_rows_scratch_f16 = prior_rows_scratch;
            prior_rows_scratch = ds4_cast_if_needed(
                ctx, prior_rows_scratch, GGML_TYPE_F32);
        }
    }

    // ── Store ALL KV rows in the raw SWA ring ─────────────────────
    // For decode (n_tokens=1): write single row. For prefill: write all rows.
    ggml_tensor * raw_kv_source = lane.raw_kv;
    ggml_tensor * raw_kv_rows = lane.raw_write_rows
        ? lane.raw_write_rows
        : (cached_inputs ? cached_inputs->raw_kv_rows : nullptr);
    if (lane.current_raw_out) {
        *lane.current_raw_out = kv;
    }
    if (!lane.write_raw) {
        // Inactive/padding lanes intentionally have no cache mutation.
    } else if (deferral) {
        // Lane batch: the caller writes every lane's row after the one
        // attention op over all lanes has read the ring.
    } else if (raw_kv_rows) {
        ggml_tensor * kv_f32 = ggml_is_contiguous(kv) ? kv : ggml_cont(ctx, kv);
        raw_kv_source = ggml_set_rows(ctx, lane.raw_kv, kv_f32, raw_kv_rows);
        ggml_build_forward_expand(gf, raw_kv_source);
    } else {
        // The attention graph consumes the whole current ubatch directly.
        // Persist only its final SWA tail so every physical ring row is written
        // once, even when the ubatch is much larger than the 128-row ring.
        const bool span_commit = ds4_env_flag("LUCE_DS41_RAW_RING_TAIL_SPANS") &&
            ds41_build_raw_ring_tail_spans(ctx,gf,kv,lane.raw_kv,kv_start,n_tokens,w.n_swa);
        const int first_write = std::max(0, n_tokens - w.n_swa);
        for (int ti = first_write; !span_commit && ti < n_tokens; ti++) {
            const int pos_ti = kv_start + ti;
            ggml_tensor * kv_row = ggml_view_2d(
                ctx, kv, head_dim, 1, kv->nb[1], (size_t)ti * kv->nb[1]);
            ggml_tensor * kv_slot = ggml_view_2d(
                ctx, lane.raw_kv, head_dim, 1, lane.raw_kv->nb[1],
                (size_t)(pos_ti % w.n_swa) * lane.raw_kv->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cast(ctx, kv_row, GGML_TYPE_F16), kv_slot));
        }
    }
    const int token_pos = kv_start + n_tokens - 1;

    // ── Learned compression update ──────────────────────────────────
    ggml_tensor * cur_last = ggml_view_2d(
        ctx, cur, n_embd, 1, cur->nb[1], (size_t)(n_tokens - 1) * cur->nb[1]);
    ggml_tensor * comp_kv_source = lane.comp_kv;
    ggml_tensor * index_comp_kv_source = lane.index_comp_kv;
    // V4.1: ratio 2 pools without APE, ratio 1 emits rms_norm(wkv · x) per
    // token with no state; kv sources that are index sources also write the
    // index key of each compressed row (from the pre-RoPE latent).
    const DeepSeek4Layer * latent_index =
        (L.indexer_k && lane.index_comp_kv) ? &L : nullptr;
    if (lane.write_comp && ratio > 0 && L.attn_compressor_kv) {
        build_compressor_step(ctx, gf, cur_last,
                              L.attn_compressor_ape,
                              L.attn_compressor_kv,
                              L.attn_compressor_gate,
                              L.attn_compressor_norm,
                              *lane.attn_compressor,
                              lane.comp_kv,
                              ratio,
                              head_dim,
                              token_pos,
                              w.n_rot,
                              w.rms_eps,
                              w.compress_rope_freq_base,
                              w.rope_scale_factor,
                              w.rope_yarn_beta_fast,
                              w.rope_yarn_beta_slow,
                              (int)w.rope_orig_ctx,
                              cached_inputs ? cached_inputs->attn_ape_row : nullptr,
                              cached_inputs ? cached_inputs->attn_state_rows : nullptr,
                              lane.comp_write_rows ? lane.comp_write_rows :
                                  (cached_inputs ? cached_inputs->attn_comp_rows : nullptr),
                              cached_inputs ? cached_inputs->attn_comp_pos : nullptr,
                              i64_array_inputs,
                              i32_array_inputs,
                              &comp_kv_source,
                              cached_inputs ? cached_inputs->flush_rows : nullptr,
                              (causal_batch || fused_causal) ? cur : nullptr,
                              n_tokens,
                              kv_start,
                              false,
                              lane.current_comp_out,
                              gathered_history,
                              prepared ? prepared->compressor_kv : nullptr,
                              prepared ? prepared->compressor_score : nullptr,
                              boundary_checkpoint
                                  ? &boundary_checkpoint->attn_kv_src : nullptr,
                              boundary_checkpoint
                                  ? &boundary_checkpoint->attn_kv_dst : nullptr,
                              boundary_checkpoint
                                  ? &boundary_checkpoint->attn_score_src : nullptr,
                              boundary_checkpoint
                                  ? &boundary_checkpoint->attn_score_dst : nullptr,
                              latent_index, lane.index_comp_kv, &index_comp_kv_source);
    }

    // The legacy ratio-4 indexer compressor is unused by gathered Explicit
    // attention. This does not disable V4.1 shared top-k: its ratio-1/2
    // index keys are produced with the latent compressor above, and Explicit
    // lanes run their trained selection below just like the dense path.
    const bool indexer_compressor_is_dead =
        gathered_history && attention_impl != DeepSeek4AttentionImpl::SparseFlash;
    if (lane.write_comp && ratio == 4 && L.indexer_compressor_kv &&
        !indexer_compressor_is_dead) {
        build_indexer_compressor_step(ctx, gf, cur_last, w, L,
                                      *lane.indexer_compressor, lane.index_comp_kv, token_pos,
                                      cached_inputs ? cached_inputs->index_ape_row : nullptr,
                                      cached_inputs ? cached_inputs->index_state_rows : nullptr,
                                      lane.index_comp_write_rows ? lane.index_comp_write_rows :
                                          (cached_inputs ? cached_inputs->index_comp_rows : nullptr),
                                      cached_inputs ? cached_inputs->index_comp_pos : nullptr,
                                      i64_array_inputs,
                                      i32_array_inputs,
                                      &index_comp_kv_source,
                                      cached_inputs ? cached_inputs->flush_rows : nullptr,
                                      (causal_batch || fused_causal) ? cur : nullptr,
                                      n_tokens,
                                      kv_start,
                                      attention_impl ==
                                          DeepSeek4AttentionImpl::SparseFlash,
                                      lane.current_index_comp_out,
                                      gathered_history,
                                      boundary_checkpoint);
    }

    // ── MLA Dot-Product Attention (SWA + compressed KV) ────────────
    // q: [head_dim, n_head, n_tokens] (after RoPE)
    // raw_kv: [head_dim, n_swa] F16 persistent ring buffer (single KV head, shared)
    // comp_kv: [head_dim, comp_cap] F16 compressed rows.
    // n_raw = min(kv_start + n_tokens, n_swa)
    const bool masked_kv = cached_inputs && cached_inputs->attn_row_mask;
    // A reader of a shared cache sees the row its kv source emitted for this
    // token earlier in the graph, so the emit depends on the lane, not on
    // whether this layer runs the compressor.
    const bool gathered_emits_comp = !lane.compressed_map_includes_current &&
        gathered_history && lane.write_raw &&
        ratio > 0 && ((token_pos + 1) % ratio) == 0;
    const int n_comp_live = gathered_history
        ? lane.n_comp_history + (gathered_emits_comp ? 1 : 0) : lane.n_comp_live;
    ggml_tensor * comp_history_source = gathered_history
        ? lane.comp_history : comp_kv_source;
    ggml_tensor * index_comp_history_source = gathered_history
        ? lane.index_comp_history : index_comp_kv_source;
    ggml_tensor * paged_comp_rows = lane.paged_comp_rows;
    if (lane.compressed_map_includes_current) {
        GGML_ASSERT(paged_comp_rows);
        // Include this lane's compressor writes before either score or value
        // reads, including shared-cache readers and rollback-prefix captures.
        comp_history_source = comp_kv_source;
        index_comp_history_source = index_comp_kv_source;
    }
    if (gathered_emits_comp && paged_comp_rows) {
        // Keep the post-write tensors as dependencies without copying history.
        comp_history_source = comp_kv_source;
        index_comp_history_source = index_comp_kv_source;
        paged_comp_rows = ggml_concat(ctx, paged_comp_rows, lane.comp_read_rows, 0);
    }
    if (gathered_emits_comp && !paged_comp_rows) {
        // Gather through the post-update source to make the compressor write a
        // graph dependency.  Reading the F16 cache row preserves ordinary q=1
        // rounding at a boundary instead of feeding the transient F32 pool.
        ggml_tensor * emitted = ggml_get_rows(
            ctx, comp_kv_source, lane.comp_read_rows);
        comp_history_source = lane.comp_history
            ? ggml_concat(ctx, lane.comp_history, emitted, 1) : emitted;
        if (ratio == 4 || (w.shared_index_topk && lane.index_comp_history)) {
            ggml_tensor * index_emitted = ggml_get_rows(
                ctx, index_comp_kv_source, lane.index_comp_read_rows);
            index_comp_history_source = lane.index_comp_history
                ? ggml_concat(ctx, lane.index_comp_history, index_emitted, 1)
                : index_emitted;
        }
    }
    ggml_tensor * indexer_topk = nullptr;
    // V4 runs its ratio-4 indexer on the sparse attention paths. With
    // shared_index_topk (V4.1) an index source selects on every path and
    // hands its selection to the layers after it (idx_src), which attend
    // over exactly those rows (model.py Attention._compress_topk_idxs).
    const bool shared_selection = w.shared_index_topk && ratio > 0;
    const bool selects_topk = shared_selection
        ? deepseek4_is_index_source(w, layer_idx)
        : attention_impl == DeepSeek4AttentionImpl::SparseFlash &&
          ratio == 4 && f32_array_inputs;
    // After the candidate source the carrier holds its candidate blocks
    // below the selection: [top_k + candidate_topk_blocks, n_tokens], in the
    // graph (fused, paged) or in Ds4IndexSelectionStore (host paths).
    const int n_candidate_rows = w.candidate_source_layer >= 0 ? w.candidate_topk_blocks : 0;
    ggml_tensor * const carrier_in = lane.index_selection ? *lane.index_selection : nullptr;
    // A lane-batch caller that selects for all lanes stands in for this
    // lane's selection (and for the index source's scoring).
    const bool external_selection = deferral && deferral->external_selection;
    if (shared_selection && !selects_topk && carrier_in && !external_selection) {
        // A selection exists only while a query sees more than top_k rows,
        // the same condition under which the index source built it.
        if (n_comp_live > w.n_indexer_top_k && carrier_in->ne[1] == n_tokens) {
            GGML_ASSERT(carrier_in->ne[0] == w.n_indexer_top_k ||
                        carrier_in->ne[0] == w.n_indexer_top_k + n_candidate_rows);
            indexer_topk = carrier_in->ne[0] == w.n_indexer_top_k ? carrier_in
                : ggml_cont(ctx, ggml_view_2d(ctx, carrier_in, w.n_indexer_top_k, n_tokens,
                                              carrier_in->nb[1], 0));
        }
    }
    if (selects_topk && !external_selection) {
        int n_index_comp = 0;
        ggml_tensor * index_visibility_mask = nullptr;
        if (gathered_history) {
            n_index_comp = lane.n_index_comp_history +
                (gathered_emits_comp ? 1 : 0);
            if (lane.compressed_map_includes_current) {
                index_visibility_mask = deepseek4_paged_indexer_mask(
                    ctx, rope_pos, n_index_comp, ratio);
            } else if (masked_kv && n_index_comp > 0) {
                // Bucketed histories pad the compressed rows; the lane's mask
                // [raw history | current rows | compressed rows] hides them.
                index_visibility_mask = ggml_cont(ctx, ggml_view_2d(
                    ctx, cached_inputs->attn_row_mask, n_index_comp, n_tokens,
                    cached_inputs->attn_row_mask->nb[1],
                    (size_t) (lane.n_raw_history + n_tokens) * sizeof(float)));
            }
        } else {
            const int n_index_comp_live = lane.n_index_comp_live;
            // Attention and index compression advance together at ratio 4.
            GGML_ASSERT(lane.index_comp_kv && index_comp_kv_source);
            GGML_ASSERT(n_index_comp_live == n_comp_live);
            GGML_ASSERT(!masked_kv ||
                        cached_inputs->padded_comp <= lane.index_comp_kv->ne[1]);
            n_index_comp = masked_kv
                ? cached_inputs->padded_comp
                : n_index_comp_live;
            if (masked_kv && n_index_comp > 0) {
                // Each verifier lane owns a full causal-mask column. Preserve
                // the per-lane compressed visibility when compacting it.
                index_visibility_mask = ggml_cont(ctx, ggml_view_2d(
                    ctx, cached_inputs->attn_row_mask,
                    n_index_comp, n_tokens,
                    cached_inputs->attn_row_mask->nb[1],
                    (size_t) w.n_swa * sizeof(float)));
            }
        }
        // Gathered histories arrive as F32 rows (GET_ROWS); the scorer reads
        // the F16 cache format, which holds them exactly.
        if (index_comp_history_source && index_comp_history_source->type != GGML_TYPE_F16) {
            index_comp_history_source = ggml_cast(ctx, index_comp_history_source, GGML_TYPE_F16);
        }
        const bool uses_candidates = shared_selection && n_candidate_rows > 0 &&
            layer_idx >= w.candidate_source_layer;
        DeepSeek4IndexCandidates candidates;
        candidates.source = uses_candidates && layer_idx == w.candidate_source_layer;
        if (uses_candidates && !candidates.source && carrier_in &&
            carrier_in->ne[0] == w.n_indexer_top_k + n_candidate_rows) {
            candidates.blocks = ggml_view_2d(
                ctx, carrier_in, n_candidate_rows, carrier_in->ne[1], carrier_in->nb[1],
                (size_t) w.n_indexer_top_k * sizeof(int32_t));
        }
        indexer_topk = deepseek4_build_indexer_topk(
            ctx, qr, cur, w, L, index_comp_history_source,
            n_index_comp, kv_start, n_tokens, ratio, rope_pos,
            index_visibility_mask,
            i32_array_inputs, uses_candidates ? &candidates : nullptr, paged_comp_rows,
            lane.indexer_page_rows);
        if (shared_selection && lane.index_selection) {
            *lane.index_selection = indexer_topk && candidates.blocks
                ? ggml_concat(ctx, indexer_topk, ggml_cont(ctx, candidates.blocks), 0)
                : indexer_topk;
        }
    }
    // A short-context verify lane without a selection attends to every
    // compressed row: give it the identity row list so it runs the split-KV
    // flash schedule on the F16 cache (LUCE_DS4_EXPLICIT_SPLIT).
    if (!indexer_topk && !external_selection && cached_inputs && cached_inputs->identity_rows &&
        masked_kv && n_tokens == 1 && attention_impl == DeepSeek4AttentionImpl::Explicit &&
        w.shared_index_topk && head_dim == 512 && n_rot == 64 && !image_spans.size &&
        !gathered_history && cached_inputs->padded_comp > 1 &&
        cached_inputs->padded_comp <= (int) cached_inputs->identity_rows->ne[0]) {
        indexer_topk = ggml_view_2d(ctx, cached_inputs->identity_rows,
                                    cached_inputs->padded_comp, 1,
                                    (size_t) cached_inputs->padded_comp * sizeof(int32_t), 0);
    }
    const bool has_selection = indexer_topk != nullptr || external_selection;
    const bool direct_paged_kv = paged_comp_rows && indexer_topk &&
        n_tokens == 1 && head_dim == 512 && n_rot == 64;
    GGML_ASSERT(!paged_comp_rows || direct_paged_kv);
    // Maskless indexed prefill admission. This repeats the kernel's
    // ratio4_causal support check in fattn.cu exactly (indexed-row capacity,
    // chronological prior window, completed compressed-row frontier): the
    // maskless op is only built when the kernel would accept it, otherwise
    // the explicit-mask path is built. Layer-major graphs execute directly,
    // so an op the kernel rejects would abort instead of falling back.
    // V4 takes it on its ratio-4 sparse prefill; V4.1, which selects on
    // every compressed layer, on any layer-major batch at the layer's ratio
    // (ggml_flash_attn_ext_set_ds4_causal_ratio): no [rows, tokens] mask.
    constexpr int maskless_indexed_rows_cap = 512;  // fattn.cu top-k scan width
    const bool maskless_indexed_layer = ratio > 0 &&
        (w.shared_index_topk ? attention_impl != DeepSeek4AttentionImpl::Explicit
                             : attention_impl == DeepSeek4AttentionImpl::SparseFlash && ratio == 4);
    // A cropped layer-major interval starts at its canonical retained floor.
    // Raw rows before that floor do not exist, so derive bounds from the actual
    // chronological prefix rather than requiring a complete previous window.
    const bool chronological_prefill_prior = !gathered_history &&
        lane.swa_floor >= 0 && lane.swa_floor <= kv_start &&
        n_prior_rows == std::min(kv_start - lane.swa_floor, w.n_swa) &&
        (ratio <= 0 || lane.n_comp_committed <= kv_start / ratio);
    const bool maskless_sparse_prefill =
        maskless_indexed_layer &&
        layer_major_batch && !gathered_history && !image_spans.size &&
        indexer_topk && n_tokens > w.n_swa &&
        indexer_topk->ne[0] <= maskless_indexed_rows_cap &&
        chronological_prefill_prior &&
        n_comp_live == (kv_start + n_tokens) / ratio;
    // F16 K/V transport for long flash prefill (sparse, or V4.1's dense
    // prefill over its shared selection). F16 rounding of the prefill rows
    // changes the DSpark target features, so it is only used where it was
    // qualified: the gfx1151 sparse-prefill profile defaults it on and
    // LUCE_DS4_PREFILL_F16_KV_ALL=0 is the kill switch; everywhere else
    // prefill keeps the F32 rows.
    const bool f16_sparse_prefill =
        attention_impl != DeepSeek4AttentionImpl::Explicit &&
        layer_major_batch && !gathered_history &&
        n_tokens > w.n_swa &&
        ds4_env_flag("LUCE_DS4_PREFILL_F16_KV_ALL");
    // Stable path reads the full physical ring (masking not-yet-written slots)
    // and a padded compressed-row span; the plain path reads only valid rows.
    const int n_raw = gathered_history ? lane.n_raw_history + n_tokens
                    : masked_kv ? w.n_swa
                    : layer_major_batch ? n_prior_rows + n_tokens
                    : std::min(kv_start + n_tokens, w.n_swa);
    const int n_comp_attn = masked_kv ? cached_inputs->padded_comp : n_comp_live;
    const int n_attn = n_raw + n_comp_attn + n_old_rows;
    const float kq_scale = 1.0f / sqrtf((float)head_dim);

    // Get valid KV rows. For single-token decode, include the current in-graph
    // KV row directly; otherwise attention can race the side-effecting cache
    // write and see the previous contents of the raw KV slot.
    auto raw_kv_view = [&](int row, int count) -> ggml_tensor * {
        ggml_tensor * view = ggml_view_2d(
            ctx, lane.raw_kv, head_dim, count, lane.raw_kv->nb[1],
            (size_t)row * lane.raw_kv->nb[1]);
        return ds4_cast_if_needed(ctx, view, GGML_TYPE_F32);
    };

    ggml_tensor * kv_attn = nullptr;
    if (lane.prepared_raw_attention) {
        kv_attn = lane.prepared_raw_attention;
    } else if (gathered_history) {
        ggml_tensor * current = ds4_cast_if_needed(ctx, kv, GGML_TYPE_F32);
        if (lane.n_raw_history > 0 && lane.raw_history) {
            ggml_tensor * history = ggml_view_2d(
                ctx, lane.raw_history, head_dim, lane.n_raw_history,
                lane.raw_history->nb[1], 0);
            history = ds4_cast_if_needed(ctx, history, GGML_TYPE_F32);
            kv_attn = ggml_concat(ctx, history, current, 1);
        } else {
            kv_attn = current;
        }
    } else if (masked_kv) {
        // Fused stable-KV path: read the full physical ring; rows not yet
        // written are masked to -1e30 in the score matrix (exact 0 after
        // softmax). Only the fused decode graph sets attn_row_mask. Read
        // through the set_rows result so the current row's in-graph write is
        // ordered before this read.
        ggml_tensor * ring = ggml_view_2d(
            ctx, raw_kv_source, head_dim, w.n_swa, raw_kv_source->nb[1], 0);
        kv_attn = ds4_cast_if_needed(ctx, ring, GGML_TYPE_F32);
    } else if (layer_major_batch) {
        // Current rows stay F32 unless the qualified F16 transport is on
        // (f16_sparse_prefill): rounding the whole prefill KV to F16 changes
        // the target features consumed by the DSpark draft.
        ggml_tensor * current = ds4_cast_if_needed(
            ctx, kv,
            f16_sparse_prefill ? GGML_TYPE_F16 : GGML_TYPE_F32);
        ggml_tensor * prior = f16_sparse_prefill
            ? prior_rows_scratch_f16 : prior_rows_scratch;
        kv_attn = prior
            ? ggml_concat(ctx, prior, current, 1)
            : current;
    } else if (n_tokens == 1) {
        ggml_tensor * cur_kv = ds4_cast_if_needed(ctx, kv, GGML_TYPE_F32);
        if (n_raw == w.n_swa && raw_kv_rows) {
            // Once the ring is full, use a stable physical row order. The
            // cached q=1 graph is first built at position n_swa-1 and then
            // reused across every wrap position, so chronological views baked
            // into that first topology become stale. Insert the current F32
            // KV at its runtime row in an F32 snapshot instead. The tokenwise
            // prefill helper takes the same branch and row ordering.
            ggml_tensor * ring = ggml_view_2d(
                ctx, lane.raw_kv, head_dim, w.n_swa, lane.raw_kv->nb[1], 0);
            ring = ds4_cast_if_needed(ctx, ring, GGML_TYPE_F32);
            kv_attn = ggml_set_rows(ctx, ring, cur_kv, raw_kv_rows);
            ggml_build_forward_expand(gf, kv_attn);
        } else if (n_raw > 1) {
            ggml_tensor * prev = nullptr;
            DeepSeek4RawRingSpan spans[2];
            const int n_spans =
                deepseek4_previous_raw_ring_spans(kv_start, w.n_swa, spans);
            for (int i = 0; i < n_spans; ++i) {
                ggml_tensor * span = raw_kv_view(spans[i].row, spans[i].count);
                prev = prev ? ggml_concat(ctx, prev, span, 1) : span;
            }
            kv_attn = prev ? ggml_concat(ctx, prev, cur_kv, 1) : cur_kv;
        } else {
            kv_attn = cur_kv;
        }
    } else {
        kv_attn = raw_kv_view(0, n_raw);
    }
    // LUCE_DS4_F16_KV_LANES=1: single-token lanes keep F16 K/V too.
    static const bool f16_kv_lanes = ds4_env_flag("LUCE_DS4_F16_KV_LANES");
    const bool stable_f16_decode = cached_inputs && cached_inputs->stable_f16_decode;
    const bool fused_verify_f16_kv = (w.fused_verify_f16_kv || stable_f16_decode) &&
        masked_kv && (n_tokens > 1 || f16_kv_lanes || stable_f16_decode) &&
        kv_attn->type == GGML_TYPE_F32 &&
        raw_kv_source->type == GGML_TYPE_F16 &&
        (!comp_history_source ||
         comp_history_source->type == GGML_TYPE_F16) &&
        (!old_rows_scratch_f16 ||
         old_rows_scratch_f16->type == GGML_TYPE_F16);
    const bool fused_explicit_f16_kv = fused_verify_f16_kv &&
        attention_impl == DeepSeek4AttentionImpl::Explicit;
    const bool fused_sparse_f16_kv = fused_verify_f16_kv &&
        attention_impl == DeepSeek4AttentionImpl::SparseFlash;
    // Explicit lanes with a V4.1 shared selection run on the D=512 flash
    // kernel too (selection_flash below); LUCE_DS4_EXPLICIT_SPLIT keeps their
    // K/V in F16 there.
    static const bool explicit_split = ds4_env_flag("LUCE_DS4_EXPLICIT_SPLIT");
    const bool explicit_selection_f16_kv = (explicit_split || stable_f16_decode) && fused_explicit_f16_kv &&
        w.shared_index_topk && has_selection && head_dim == 512 &&
        n_rot == 64 && !image_spans.size;
    // Segmented K/V is a device-class default (HIP backends), with
    // GGML_CUDA_MLA_SEGMENTED_KV=0 as the graph-side kill switch. The two
    // NO_SPLIT_KV flags below are the kernel's own split-KV kill switches
    // (ds4-env.cuh); repeating them here keeps the graph from handing
    // segments to a kernel that will not consume them.
    const bool segmented_kv_enabled = ds4_segmented_kv_enabled(w,capabilities);
    // Ratio-4 verification already has an exact mask-derived selected-row
    // list. Keep raw, compressed, and preserved overwritten rows as separate
    // dependencies and let the native split-KV kernel address them directly.
    // This removes two O(context) concatenations per indexed layer/step.
    const bool segmented_sparse_f16_kv =
        (fused_sparse_f16_kv || explicit_selection_f16_kv) &&
        segmented_kv_enabled && has_selection && n_tokens <= 8 &&
        n_comp_attn > 0 && comp_history_source &&
        (old_rows_scratch_f16 || n_comp_attn > 1) &&
        !ds4_env_flag("GGML_CUDA_MLA_NO_SPLIT_KV") &&
        !ds4_env_flag("GGML_DS4_FA_NO_SPLIT_KV");
    ggml_tensor * segmented_kv_comp = nullptr;
    ggml_tensor * segmented_kv_tail = nullptr;
    if (fused_explicit_f16_kv || fused_sparse_f16_kv) {
        // DS4's persistent MLA caches are already F16. Feed those tensors
        // directly to the attention implementation instead of casting the
        // entire long-context cache to F32 on every verifier step.
        // Current writes are consumed through their set_rows results, while
        // preserved overwritten rows retain the same cached F16 values.
        kv_attn = ggml_view_2d(
            ctx, raw_kv_source, head_dim, n_raw, raw_kv_source->nb[1], 0);
        if (n_comp_attn > 0 && comp_history_source) {
            ggml_tensor * comp = ggml_view_2d(
                ctx, comp_history_source, head_dim, n_comp_attn,
                comp_history_source->nb[1], 0);
            if (segmented_sparse_f16_kv && !old_rows_scratch_f16) {
                // No preserved rows (single-token lane): the last
                // compressed row is the tail segment, so the logical
                // [raw | compressed] sequence is unchanged.
                segmented_kv_comp = ggml_view_2d(
                    ctx, comp_history_source, head_dim, n_comp_attn - 1,
                    comp_history_source->nb[1], 0);
                segmented_kv_tail = ggml_view_2d(
                    ctx, comp_history_source, head_dim, 1,
                    comp_history_source->nb[1],
                    (size_t) (n_comp_attn - 1) * comp_history_source->nb[1]);
            } else if (segmented_sparse_f16_kv) {
                segmented_kv_comp = comp;
            } else {
                kv_attn = ggml_concat(ctx, kv_attn, comp, 1);
            }
        }
        if (old_rows_scratch_f16) {
            if (segmented_sparse_f16_kv) {
                segmented_kv_tail = old_rows_scratch_f16;
            } else {
                kv_attn = ggml_concat(
                    ctx, kv_attn, old_rows_scratch_f16, 1);
            }
        }
        static std::atomic<bool> explicit_f16_kv_logged{false};
        static std::atomic<bool> sparse_f16_kv_logged{false};
        std::atomic<bool> & logged = fused_sparse_f16_kv
            ? sparse_f16_kv_logged : explicit_f16_kv_logged;
        static std::atomic<bool> selection_f16_kv_logged{false};
        if (explicit_selection_f16_kv &&
            !selection_f16_kv_logged.exchange(true)) {
            std::fprintf(stderr,
                "[deepseek4] explicit selection F16 K/V active: tokens=%d "
                "compressed=%d segmented=%s\n", n_tokens, n_comp_attn,
                segmented_sparse_f16_kv ? "yes" : "no");
        }
        if (!logged.exchange(true)) {
            std::fprintf(stderr,
                "[deepseek4] fused %s F16 K/V active: tokens=%d "
                "compressed=%d segmented=%s\n",
                fused_sparse_f16_kv ? "sparse" : "explicit",
                n_tokens, n_comp_attn,
                segmented_sparse_f16_kv ? "yes" : "no");
        }
    } else {
        if (!direct_paged_kv && n_comp_attn > 0 && comp_history_source) {
            ggml_tensor * comp = ggml_view_2d(
                ctx, comp_history_source, head_dim, n_comp_attn,
                comp_history_source->nb[1], 0);
            comp = ds4_cast_if_needed(
                ctx, comp,
                f16_sparse_prefill ? GGML_TYPE_F16 : GGML_TYPE_F32);
            kv_attn = ggml_concat(ctx, kv_attn, comp, 1);
        }
        if (old_rows_scratch) {
            kv_attn = ggml_concat(ctx, kv_attn, old_rows_scratch, 1);
        }
    }
    // kv_attn: [head_dim, n_attn]

    // Build one additive mask tensor and share it between the explicit and
    // flash-attention implementations. ggml flash attention expects
    // [n_kv,n_query] F16; the explicit path broadcasts the same values over
    // heads in F32.
    ggml_tensor * score_mask = nullptr;
    int raw_score_capacity = w.n_swa;
    // Ratio-4 sparse prefill already carries the authoritative compressed
    // row IDs. The CUDA/HIP kernel can derive the raw causal window and the
    // completed compressed-row frontier from kv_start and the query index.
    // Keep every other attention shape on the explicit mask contract.
    // The F16 K/V transport already rounds what the 2K bands keep exact,
    // so it takes the whole batch in one F16 pass instead.
    const bool exact_numerical_bands =
        attention_impl == DeepSeek4AttentionImpl::DenseFlash &&
        causal_batch && !f16_sparse_prefill &&
        n_tokens > DS4_NUMERICAL_PREFILL_BAND &&
        n_tokens <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
    // A shared selection (V4.1) always runs on the D=512 flash kernel, which
    // reads only the selected compressed rows: the lane's mask keeps the
    // causal visibility and the selection names the rows (the 2K numerical
    // bands attach each band's slice below).
    const bool selection_flash = w.shared_index_topk && has_selection &&
        head_dim == 512 && n_rot == 64 && !image_spans.size;
    // Explicit multi-token batches append preserved raw-ring rows to the
    // learned selection. The compact HIP kernel supports at most 1024
    // indices, including that suffix. Larger lists retain every row through
    // the ordinary additive mask instead of emitting an unsupported op.
    const bool compact_selection_fits = !indexer_topk ||
        indexer_topk->ne[0] + n_old_rows <= 1024;
    const bool direct_indexer_topk = compact_selection_fits && (ratio == 4
        ? indexer_topk && !image_spans.size &&
          (maskless_sparse_prefill || ds4_env_flag("LUCE_DS4_DIRECT_INDEXER_TOPK"))
        : selection_flash && !exact_numerical_bands);
    // Only the maskless indexed prefill derives visibility without a mask.
    const bool maskless_direct = direct_indexer_topk &&
        (!selection_flash || maskless_sparse_prefill);
    // Layer-major, non-indexed layers can skip the quadratic causal mask:
    // their KV layout is [prior chronological window | current batch], so
    // the kernel derives the exact causal window from kv_start and the query
    // index (ggml_flash_attn_ext_set_ds4_causal_ratio). Part of the gfx1151
    // sparse-prefill profile (LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL=0 is the
    // kill switch); measured +10% prefill at 8K with identical output.
    //
    // Admission repeats the kernel's own checks so the graph never emits an
    // analytic-causal op fattn.cu would reject: the compact four-head kernel
    // must fit two blocks in LDS (compact_group4_shmem: four heads, 256
    // threads, per-head visibility bounds, forward-RoPE scratch, 24 KiB
    // limit), and ratio >= 64 layers instead take the dense high-ratio
    // streaming kernel (F16 shared K/V, D=512, 64-wide RoPE tail, gated by
    // GGML_CUDA_MLA_DENSE_HIGH_RATIO and GGML_CUDA_MLA_DENSE_WMMA).
    constexpr int analytic_causal_heads = 4;
    constexpr int analytic_causal_threads = 256;
    constexpr int analytic_causal_bounds_per_head = 4;
    constexpr int analytic_causal_rope_scratch_per_head = 64;
    constexpr size_t analytic_causal_lds_limit = 24u * 1024u;
    const int analytic_causal_score_rows = w.n_swa + n_comp_attn;
    const size_t analytic_causal_shmem =
        ((size_t) analytic_causal_heads * analytic_causal_score_rows +
         (size_t) analytic_causal_heads * analytic_causal_threads) *
            sizeof(float) +
        (size_t) analytic_causal_heads * analytic_causal_bounds_per_head *
            sizeof(int) +
        (size_t) analytic_causal_heads * analytic_causal_rope_scratch_per_head *
            sizeof(float);
    const bool streaming_dense_high_ratio =
        f16_sparse_prefill && ratio >= 64 && head_dim == 512 && n_rot == 64 &&
        ds4_env_flag("GGML_CUDA_MLA_DENSE_HIGH_RATIO") &&
        ds4_env_flag("GGML_CUDA_MLA_DENSE_WMMA");
    const bool direct_contiguous_causal = layer_major_batch &&
        !gathered_history && !indexer_topk && !image_spans.size && n_tokens > w.n_swa &&
        chronological_prefill_prior &&
        (ratio == 0 || (ratio > 1 && n_comp_attn == (kv_start + n_tokens) / ratio)) &&
        (analytic_causal_shmem <= analytic_causal_lds_limit ||
         streaming_dense_high_ratio) &&
        ds4_env_flag("LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL");
    if (!exact_numerical_bands) {
        if (masked_kv && n_tokens > 1) {
            score_mask = ggml_reshape_2d(ctx, cached_inputs->attn_row_mask,
                                         n_attn, n_tokens);
        } else if (masked_kv) {
            score_mask = ggml_reshape_2d(ctx, cached_inputs->attn_row_mask,
                                         n_attn, 1);
        } else if (layer_major_batch && !maskless_sparse_prefill &&
                   !direct_contiguous_causal) {
            // Per-token causal mask over [prior rows | current rows | comp rows].
            ggml_tensor * cmask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_attn, 1, n_tokens);
            ggml_set_input(cmask);
            auto mvals = mask_values((size_t) n_attn * n_tokens);
            for (int i = 0; !sizing_mask_bytes && i < n_tokens; i++) {
                const int pos_i = kv_start + i;
                float * col = mvals.data() + (size_t) i * n_attn;
                const int min_pos = pos_i - w.n_swa + 1;
                const auto * image = vision::image_block_at(image_spans, uint64_t(pos_i));
                const int64_t image_begin = image ? int64_t(image->visible_begin) : -1;
                const int64_t image_end = image ? int64_t(image->visible_end) : -1;
                for (int r = 0; r < n_prior_rows; ++r) {
                    const int prior_pos = kv_start - n_prior_rows + r;
                    bool visible = prior_pos >= min_pos;
                    if (image_spans.size && !vision::raw_key_visible(
                            pos_i, prior_pos, w.n_swa, image_begin, image_end, visible,
                            w.image_bidirectional_attention)) return nullptr;
                    if (!visible) col[r] = -1e30f;
                }
                for (int t = 0; t < n_tokens; ++t) {
                    const int current_pos = kv_start + t;
                    bool visible = t <= i && current_pos >= min_pos;
                    if (image_spans.size && !vision::raw_key_visible(
                            pos_i, current_pos, w.n_swa, image_begin, image_end, visible,
                            w.image_bidirectional_attention)) return nullptr;
                    if (!visible) col[n_prior_rows + t] = -1e30f;
                }
                if (image_spans.size) {
                    int first = n_raw, last = -1;
                    for (int r = 0; r < n_raw; ++r) {
                        if (col[r] == 0.0f) { first = std::min(first, r); last = r; }
                    }
                    raw_score_capacity = std::max(raw_score_capacity, last - first + 1);
                }
                if (n_comp_attn > 0) {
                    const int vis = gathered_history ? n_comp_attn
                        : ds4_comp_rows_used(
                            lane.comp_kv, lane.n_comp_committed, ratio, pos_i);
                    for (int c = vis; c < n_comp_attn; c++) col[n_raw + c] = -1e30f;
                }
            }
            f32_array_inputs->push_back({cmask, std::move(mvals)});
            score_mask = ggml_reshape_2d(ctx, cmask, n_attn, n_tokens);
        } else if (causal_batch && !layer_major_batch) {
            // Speculative verification keeps the physical ring order and
            // appends snapshots of rows overwritten by later batch tokens.
            ggml_tensor * cmask = ggml_new_tensor_3d(
                ctx, GGML_TYPE_F32, n_attn, 1, n_tokens);
            ggml_set_input(cmask);
            auto mvals = mask_values((size_t) n_attn * n_tokens);
            const int end = kv_start + n_tokens;
            for (int i = 0; i < n_tokens; ++i) {
                const int pos_i = kv_start + i;
                float * col = mvals.data() + (size_t) i * n_attn;
                for (int r = 0; r < n_raw; ++r) {
                    const int pos_r = end <= w.n_swa
                        ? r
                        : (end - 1) - ((end - 1 - r) % w.n_swa);
                    if (pos_r > pos_i) col[r] = -1e30f;
                }
                if (n_comp_attn > 0) {
                    const int visible = gathered_history ? n_comp_attn
                        : ds4_comp_rows_used(
                            lane.comp_kv, lane.n_comp_committed, ratio, pos_i);
                    for (int c = visible; c < n_comp_attn; ++c) {
                        col[n_raw + c] = -1e30f;
                    }
                }
                int old_row = 0;
                for (int t = 0; t < n_tokens; ++t) {
                    if (kv_start + t < w.n_swa) continue;
                    if (t <= i) {
                        col[n_raw + n_comp_attn + old_row] = -1e30f;
                    }
                    ++old_row;
                }
            }
            f32_array_inputs->push_back({cmask, std::move(mvals)});
            score_mask = ggml_reshape_2d(ctx, cmask, n_attn, n_tokens);
        }
    }
    if (indexer_topk) {
        indexer_topk = deepseek4_indexed_attention_rows(
            ctx, indexer_topk, n_comp_attn, n_old_rows);
    }
    // Preserve appended raw verifier rows as well as the learned top-k set.
    // Numerical bands apply the selection to each band's own mask below.
    if (indexer_topk && !exact_numerical_bands) {
        if (!score_mask && !maskless_direct && f32_array_inputs) {
            score_mask = ggml_new_tensor_2d(
                ctx, GGML_TYPE_F32, n_attn, n_tokens);
            ggml_set_input(score_mask);
            f32_array_inputs->push_back({
                score_mask,
                mask_values((size_t) n_attn * n_tokens),
            });
        } else if (!score_mask && !maskless_direct) {
            // Graphs without host-filled inputs (cached and verify lanes)
            // see every row: an all-zero base mask built in the graph.
            ggml_tensor * zero = ggml_scale(
                ctx, ggml_arange(ctx, 0.0f, (float) n_attn, 1.0f), 0.0f);
            score_mask = ggml_repeat(
                ctx, ggml_reshape_2d(ctx, zero, n_attn, 1),
                ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_attn, n_tokens));
        }
        if (!direct_indexer_topk) {
            score_mask = ggml_ds4_indexer_mask(
                ctx, ggml_cont(ctx, score_mask), indexer_topk, n_raw);
        }
    }
    if (deferral) {
        // Lane batch: the caller admits only layers whose lanes take the
        // split-KV selection flash below on the F16 segmented cache, so the
        // batched op reproduces each lane's op exactly. Anything else is a
        // contract violation; fail the build rather than change arithmetic.
        const bool selection_ok = external_selection
            ? indexer_topk == nullptr
            : indexer_topk && indexer_topk->ne[1] == 1;
        const bool batchable = n_tokens == 1 && masked_kv && score_mask &&
            selection_flash && direct_indexer_topk && !exact_numerical_bands &&
            !maskless_direct && explicit_selection_f16_kv && segmented_sparse_f16_kv &&
            segmented_kv_comp && segmented_kv_tail && !old_rows_scratch_f16 &&
            attention_impl == DeepSeek4AttentionImpl::Explicit && n_raw == w.n_swa &&
            raw_score_capacity == w.n_swa && comp_history_source && n_comp_attn > 1 &&
            selection_ok;
        if (!batchable) {
            std::fprintf(stderr,
                "[deepseek4] layer %d: lane batch needs the split-KV selection "
                "flash path (selection=%d external=%d segmented=%d f16=%d)\n",
                layer_idx, indexer_topk != nullptr, external_selection ? 1 : 0,
                segmented_sparse_f16_kv ? 1 : 0, explicit_selection_f16_kv ? 1 : 0);
            return nullptr;
        }
        deferral->deferred = true;
        deferral->selection = indexer_topk;
        deferral->comp_source = comp_history_source;
        deferral->index_comp_source = index_comp_history_source;
        deferral->n_comp_attn = n_comp_attn;
        return comp_history_source;
    }
    ggml_tensor * context = nullptr;
    bool inverse_rope_fused = false;
    // Decode normally keeps the cheaper explicit path.  Once the trained
    // indexer has selected a bounded compressed-row set, however, the DS4
    // compact flash kernel avoids scanning every compressed KV row.
    const bool use_flash = selection_flash ||
                           (attention_impl != DeepSeek4AttentionImpl::Explicit &&
                            (n_tokens > 1 || indexer_topk != nullptr));
    if (use_flash) {
        if (exact_numerical_bands) {
            // A larger scheduling batch retains the numerical topology of
            // sequential 2K requests. Each later band sees the previous
            // band's final SWA tail after the same F16 cache round-trip. HC,
            // projections and MoE still run once over the full token batch,
            // avoiding another expert-weight sweep.
            auto view_kv = [&](int first, int count) {
                return ggml_view_2d(
                    ctx, kv, head_dim, count, kv->nb[1],
                    (size_t) first * kv->nb[1]);
            };
            auto append_comp = [&](ggml_tensor * raw, int count) {
                if (count <= 0 || !comp_kv_source) return raw;
                ggml_tensor * comp = ggml_view_2d(
                    ctx, comp_kv_source, head_dim, count,
                    comp_kv_source->nb[1], 0);
                comp = ds4_cast_if_needed(ctx, comp, GGML_TYPE_F32);
                return ggml_concat(ctx, raw, comp, 1);
            };
            auto make_band_mask = [&](int start, int count, int prior,
                                      int comp_count) {
                const int raw_count = prior + count;
                const int attn_count = raw_count + comp_count;
                ggml_tensor * mask3 = ggml_new_tensor_3d(
                    ctx, GGML_TYPE_F32, attn_count, 1, count);
                ggml_set_input(mask3);
                auto values = mask_values((size_t) attn_count * count);
                for (int i = 0; !sizing_mask_bytes && i < count; ++i) {
                    const int pos_i = start + i;
                    const int min_pos = pos_i - w.n_swa + 1;
                    float * col = values.data() + (size_t) i * attn_count;
                    for (int r = 0; r < prior; ++r) {
                        const int prior_pos = start - prior + r;
                        if (prior_pos < min_pos) col[r] = -1e30f;
                    }
                    for (int t = 0; t < count; ++t) {
                        const int current_pos = start + t;
                        if (t > i || current_pos < min_pos) {
                            col[prior + t] = -1e30f;
                        }
                    }
                    if (comp_count > 0) {
                        const int visible = ds4_comp_rows_used(
                            lane.comp_kv, lane.n_comp_committed, ratio, pos_i);
                        for (int c = visible; c < comp_count; ++c) {
                            col[raw_count + c] = -1e30f;
                        }
                    }
                }
                f32_array_inputs->push_back({mask3, std::move(values)});
                return ggml_reshape_2d(ctx, mask3, attn_count, count);
            };
            auto make_flash = [&](ggml_tensor * q_band,
                                  ggml_tensor * kv_band,
                                  ggml_tensor * mask_band,
                                  int raw_count,
                                  int start) {
                const int attn_count = (int) kv_band->ne[1];
                ggml_tensor * k_band = ggml_reshape_3d(
                    ctx, kv_band, head_dim, attn_count, 1);
                ggml_tensor * mask_fa = mask_band
                    ? ds4_cast_if_needed(ctx, mask_band, GGML_TYPE_F16) : nullptr;
                ggml_tensor * result = ggml_flash_attn_ext(
                    ctx, q_band, k_band, k_band, mask_fa,
                    kq_scale, 0.0f, 0.0f);
                if (L.attn_sinks) {
                    ggml_flash_attn_ext_add_sinks(result, attn_sinks_w);
                }
                ggml_flash_attn_ext_set_prec(result, GGML_PREC_F32);
                ggml_flash_attn_ext_set_ds4_sparse(
                    result, raw_count, w.n_swa, 0, 32);
                ggml_flash_attn_ext_set_ds4_inverse_rope(
                    result, start, rope_freq, rope_scale, rope_ext,
                    rope_attn, w.rope_yarn_beta_fast,
                    w.rope_yarn_beta_slow, rope_n_ctx_orig, fuse_q_rope);
                return result;
            };

            ggml_tensor * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);
            auto view_q = [&](int first, int count) {
                return ggml_view_3d(
                    ctx, q_fa, head_dim, count, n_head,
                    q_fa->nb[1], q_fa->nb[2],
                    (size_t) first * q_fa->nb[1]);
            };

            for (int band_start = 0; band_start < n_tokens;
                 band_start += DS4_NUMERICAL_PREFILL_BAND) {
                const int band_count = std::min(
                    DS4_NUMERICAL_PREFILL_BAND, n_tokens - band_start);
                const int band_pos = kv_start + band_start;
                const int band_prior_count = band_start == 0
                    ? n_prior_rows
                    : std::min(band_start, w.n_swa);
                const int band_comp_count = ratio > 0
                    ? ds4_comp_rows_used(
                          lane.comp_kv, lane.n_comp_committed, ratio,
                          band_pos + band_count - 1)
                    : 0;

                ggml_tensor * band_raw = nullptr;
                if (band_start == 0) {
                    band_raw = ds4_cast_if_needed(
                        ctx, view_kv(0, band_count), GGML_TYPE_F32);
                    if (prior_rows_scratch) {
                        band_raw = ggml_concat(
                            ctx, prior_rows_scratch, band_raw, 1);
                    }
                } else {
                    ggml_tensor * rounded_prior = ggml_cast(
                        ctx,
                        view_kv(band_start - band_prior_count,
                                band_prior_count),
                        GGML_TYPE_F16);
                    rounded_prior = ggml_cast(
                        ctx, rounded_prior, GGML_TYPE_F32);
                    band_raw = ggml_concat(
                        ctx, rounded_prior,
                        view_kv(band_start, band_count), 1);
                }

                ggml_tensor * band_kv = append_comp(
                    band_raw, band_comp_count);
                // An indexed band needs no [rows, band] mask: the kernel
                // derives each query's raw window and compressed frontier
                // from the band position and the layer's ratio and reads
                // only the selected rows (fattn.cu ratio4_causal; the
                // admission below repeats its checks). Same rows in the same
                // order as the masked path.
                const bool band_indexed = indexer_topk &&
                    band_comp_count > (int) indexer_topk->ne[0];
                const bool band_maskless = band_indexed && ratio > 0 &&
                    indexer_topk->ne[0] <= 512 && band_count > w.n_swa &&
                    chronological_prefill_prior &&
                    band_prior_count == std::min(band_pos - lane.swa_floor, w.n_swa) &&
                    band_comp_count == (band_pos + band_count) / ratio;
                ggml_tensor * band_mask = band_maskless ? nullptr
                    : make_band_mask(band_pos, band_count, band_prior_count,
                                     band_comp_count);
                ggml_tensor * band_context = make_flash(
                    view_q(band_start, band_count), band_kv, band_mask,
                    band_prior_count + band_count, band_pos);
                if (band_maskless) {
                    ggml_flash_attn_ext_set_ds4_causal_ratio(band_context, ratio);
                }
                if (band_indexed) {
                    // The band's compressed rows are the span the selection
                    // indexes; the kernel reads only the selected ones. A band
                    // whose rows all fit the selection stays dense (exact).
                    ggml_tensor * band_selection = ggml_cont(ctx, ggml_view_2d(
                        ctx, indexer_topk, indexer_topk->ne[0], band_count,
                        indexer_topk->nb[1], (size_t) band_start * indexer_topk->nb[1]));
                    ggml_flash_attn_ext_set_ds4_sparse(
                        band_context, band_prior_count + band_count, w.n_swa,
                        -(int) indexer_topk->ne[0], 32);
                    ggml_flash_attn_ext_set_ds4_indexer_topk(band_context, band_selection);
                }
                context = context
                    ? ggml_concat(ctx, context, band_context, 2)
                    : band_context;
            }
            inverse_rope_fused = true;
        } else {
            // ggml FA convention: Q[D,T,H], K/V[D,K,Hkv]. DS4 MLA has one shared
            // latent KV head and uses the same latent vector as both key and value.
            // The DS4 D=512 kernel consumes Q strides directly, avoiding a full
            // [D,H,T] -> [D,T,H] materialization for every layer.
            ggml_tensor * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);
            // The verifier retains its independently qualified F16 transport;
            // long prefill streams F32 rows unless f16_sparse_prefill is on.
            ggml_tensor * kv_fa =
                (fused_sparse_f16_kv || f16_sparse_prefill ||
                 explicit_selection_f16_kv)
                ? kv_attn
                : ds4_cast_if_needed(ctx, kv_attn, GGML_TYPE_F32);
            const int materialized_kv_rows = (segmented_sparse_f16_kv || direct_paged_kv)
                ? n_raw : n_attn;
            ggml_tensor * k_fa = ggml_reshape_3d(
                ctx, kv_fa, head_dim, materialized_kv_rows, 1);
            ggml_tensor * v_fa = k_fa;
            ggml_tensor * mask_fa = score_mask
                ? (masked_kv && cached_inputs->attn_row_mask_f16 &&
                   ggml_nelements(cached_inputs->attn_row_mask_f16) == ggml_nelements(score_mask)
                       ? ggml_reshape_2d(ctx, cached_inputs->attn_row_mask_f16,
                                         score_mask->ne[0], score_mask->ne[1])
                       : ds4_cast_if_needed(ctx, score_mask, GGML_TYPE_F16))
                : nullptr;
            context = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, mask_fa,
                                          kq_scale, 0.0f, 0.0f);
            if (L.attn_sinks) {
                ggml_flash_attn_ext_add_sinks(context, attn_sinks_w);
            }
            ggml_flash_attn_ext_set_prec(context, GGML_PREC_F32);
            // Always publish the raw/compressed boundary. A zero keep count leaves
            // dense attention unchanged while allowing the D=512 value pass to
            // skip the two masked envelopes without guessing DS4 cache layout.
            ggml_flash_attn_ext_set_ds4_sparse(
                context, n_raw, raw_score_capacity,
                indexer_topk
                    ? (compact_selection_fits ? -(int) indexer_topk->ne[0] : 0)
                    : attention_impl == DeepSeek4AttentionImpl::SparseFlash
                        ? w.n_indexer_top_k : 0,
                32);
            if (segmented_sparse_f16_kv) {
                GGML_ASSERT(segmented_kv_comp && segmented_kv_tail);
                ggml_flash_attn_ext_set_ds4_kv_segments(
                    context, segmented_kv_comp, segmented_kv_tail);
            }
            if (direct_paged_kv) {
                ggml_flash_attn_ext_set_ds4_paged_kv(
                    context, comp_history_source, paged_comp_rows);
            }
            if (direct_indexer_topk) {
                ggml_flash_attn_ext_set_ds4_indexer_topk(
                    context, indexer_topk);
            }
            if (maskless_sparse_prefill && ratio != 4) {
                ggml_flash_attn_ext_set_ds4_causal_ratio(context, ratio);
            }
            if (attention_impl != DeepSeek4AttentionImpl::Explicit &&
                head_dim == 512 && n_rot == 64) {
                ggml_flash_attn_ext_set_ds4_inverse_rope(
                    context, kv_start, rope_freq, rope_scale, rope_ext,
                    rope_attn, w.rope_yarn_beta_fast,
                    w.rope_yarn_beta_slow, rope_n_ctx_orig, fuse_q_rope);
                // Cached AR/verifier graphs reuse a shape at new positions.
                // Bind the already-uploaded position tensor so both fused
                // rotations advance with the graph instead of using kv_start
                // from the first build. Prefill's fixed-position path is unchanged.
                if (cached_inputs) {
                    ggml_flash_attn_ext_set_ds4_rope_positions(context, rope_pos);
                }
                if (direct_contiguous_causal) {
                    ggml_flash_attn_ext_set_ds4_causal_ratio(
                        context, std::max(1, ratio));
                }
                inverse_rope_fused = true;
            }
        }
    } else {
        // Flatten q to [head_dim, n_head*n_tokens] for batched matmul.
        ggml_tensor * q_flat = ggml_reshape_2d(ctx, q, head_dim,
                                               n_head * n_tokens);
        ggml_tensor * scores = ggml_mul_mat(ctx, kv_attn, q_flat);
        // Preserve F32 accumulation when stable transport makes the raw
        // window F16; RDNA otherwise defaults eligible BLAS ops to F16.
        if (stable_f16_decode) ggml_mul_mat_set_prec(scores, GGML_PREC_F32);
        const bool explicit_f16_f32_kv_short = fused_explicit_f16_kv &&
            n_attn <= DS4_FUSED_VERIFY_F16_F32_KV_MAX_ATTN;
        if (explicit_f16_f32_kv_short) {
            // Keep Q and accumulation in F32 while retaining the persistent
            // cache in F16. The value-side matmul below uses the same bounded
            // precision policy without changing cache topology.
            ggml_mul_mat_set_prec(scores, GGML_PREC_F32);
            static std::atomic<bool> f32_kv_short_logged{false};
            if (!f32_kv_short_logged.exchange(true)) {
                std::fprintf(stderr,
                    "[deepseek4] fused explicit short-cache F32 K/V active: "
                    "n_attn=%d threshold=%d\n", n_attn,
                    DS4_FUSED_VERIFY_F16_F32_KV_MAX_ATTN);
                f32_kv_short_logged = true;
            }
        }
        // DS4 adds one learned per-head sink logit to the denominator, but the
        // sink contributes no value vector.
        ggml_tensor * probs = nullptr;
        // Keep long histories on the general softmax path; the fused sink
        // kernel requires shared memory for every attention column.
        const bool one_mask_row = score_mask && score_mask->ne[0] == n_attn &&
            ggml_nrows(score_mask) == 1 && score_mask->nb[0] == ggml_type_size(score_mask->type);
        if (L.attn_sinks && (!score_mask || one_mask_row) && n_tokens == 1 && n_attn <= 2048) {
            // Single-token lanes: scale, the additive mask, sink concat,
            // softmax, and the strided view (which forced a 2D staging copy
            // before the PV matmul) fold into one launch. The sink is a
            // virtual last column, so every reduction matches the concat form
            // bit for bit; with a mask the heads ride on dim 2 so its one row
            // broadcasts over them as the add did.
            ggml_tensor * sinks = ggml_reshape_1d(ctx, attn_sinks_w, n_head);
            probs = score_mask
                ? ggml_reshape_2d(ctx, ggml_soft_max_ext_sink_col_mask(
                      ctx, ggml_reshape_3d(ctx, scores, n_attn, 1, n_head),
                      score_mask, sinks, kq_scale), n_attn, n_head)
                : ggml_soft_max_ext_sink_col(ctx, scores, sinks, kq_scale);
        } else {
        scores = ggml_scale(ctx, scores, kq_scale);
        if (score_mask) {
            if (n_tokens > 1) {
                ggml_tensor * m3 = ggml_reshape_3d(ctx, score_mask,
                                                   n_attn, 1, n_tokens);
                ggml_tensor * s3 = ggml_reshape_3d(ctx, scores,
                                                   n_attn, n_head, n_tokens);
                scores = ggml_reshape_2d(ctx, ggml_add(ctx, s3, m3),
                                         n_attn, n_head * n_tokens);
            } else {
                scores = ggml_add(ctx, scores, score_mask);
            }
        }
        if (L.attn_sinks) {
            ggml_tensor * sink_scores = ggml_reshape_2d(ctx, attn_sinks_w,
                                                        1, n_head);
            if (n_tokens > 1) {
                ggml_tensor * sink_shape = ggml_new_tensor_2d(
                    ctx, GGML_TYPE_F32, 1, n_head * n_tokens);
                sink_scores = ggml_repeat(ctx, sink_scores, sink_shape);
            }
            ggml_tensor * scores_with_sink = ggml_concat(ctx, scores,
                                                          sink_scores, 0);
            ggml_tensor * probs_with_sink = ggml_soft_max(ctx,
                                                           scores_with_sink);
            probs = ggml_view_2d(ctx, probs_with_sink, n_attn,
                                 n_head * n_tokens, probs_with_sink->nb[1], 0);
        } else {
            probs = ggml_soft_max(ctx, scores);
        }
        }
        ggml_tensor * kv_t = ggml_cont(ctx, ggml_transpose(ctx, kv_attn));
        context = ggml_mul_mat(ctx, kv_t, probs);
        if (explicit_f16_f32_kv_short) {
            // Match the pre-existing F32-cache path on the value-side matmul
            // as well. The same short-window bound contains its conversion
            // cost, while probabilities and accumulation stay in F32.
            ggml_mul_mat_set_prec(context, GGML_PREC_F32);
        }
        context = ggml_reshape_3d(ctx, context, head_dim, n_head, n_tokens);
    }

    if (lane.deferred_paged_flash) {
        if (!context || context->op != GGML_OP_FLASH_ATTN_EXT ||
            !context->src[7] || !context->src[9] || inverse_rope_fused) {
            return nullptr;
        }
        *lane.deferred_paged_flash = context;
    }

    // ── Inverse tail RoPE on attention output ───────────────────────
    if (!inverse_rope_fused && !out_attn_context) {
        ggml_tensor * neg_pos = cached_inputs ? cached_inputs->neg_pos : nullptr;
        if (!neg_pos) {
            neg_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_input(neg_pos);
            std::vector<int32_t> neg_vals(n_tokens);
            for (int i = 0; i < n_tokens; i++) neg_vals[i] = -(kv_start + i);
            i32_array_inputs.push_back({neg_pos, std::move(neg_vals)});
        }
        context = build_tail_rope_3d(
            ctx, context, neg_pos, n_rot, head_dim, n_head, n_tokens,
            rope_freq, rope_scale, rope_ext, rope_attn,
            w.rope_yarn_beta_fast, w.rope_yarn_beta_slow,
            rope_n_ctx_orig);
    }

    // Flatten to [head_dim*n_head, n_tokens] for output projection
    ggml_tensor * attn_out = ggml_reshape_2d(ctx, context, head_dim * n_head, n_tokens);

    if (out_attn_context) {
        *out_attn_context = attn_out;
        return attn_out;
    }

    return build_mla_output_projection(ctx, attn_out, w, L, n_tokens,
                                       /*allow_grouped=*/true, 0,
                                       lane.head_begin, lane.head_count);
}

// The lane batch's I32 [rows, lanes] selection, cached across the layers of
// one graph: lanes on the identity row list share one device repeat of it per
// span, and lanes on shared top-k selections concatenate them once per index
// source (the layers after it carry the same tensors).
struct Ds4LaneBatchSelections {
    std::vector<std::pair<int64_t, ggml_tensor *>> identity;
    std::vector<std::pair<std::vector<ggml_tensor *>, ggml_tensor *>> shared;
};

static ggml_tensor * ds4_lane_batch_selection(
        ggml_context * ctx,
        const std::vector<DeepSeek4LaneDeferral> & lanes,
        ggml_tensor * identity_rows,
        Ds4LaneBatchSelections & cache) {
    GGML_ASSERT(!lanes.empty() && lanes[0].selection);
    const int64_t rows = lanes[0].selection->ne[0];
    bool identity = identity_rows != nullptr;
    std::vector<ggml_tensor *> key;
    key.reserve(lanes.size());
    for (const DeepSeek4LaneDeferral & lane : lanes) {
        GGML_ASSERT(lane.selection && lane.selection->type == GGML_TYPE_I32 &&
                    lane.selection->ne[0] == rows && lane.selection->ne[1] == 1);
        identity = identity && lane.selection->view_src == identity_rows &&
                   lane.selection->view_offs == 0;
        key.push_back(lane.selection);
    }
    if (identity) {
        for (const auto & entry : cache.identity) {
            if (entry.first == rows) return entry.second;
        }
        ggml_tensor * list = ggml_view_2d(
            ctx, identity_rows, rows, 1, (size_t) rows * sizeof(int32_t), 0);
        ggml_tensor * all = ggml_repeat(
            ctx, list, ggml_new_tensor_2d(ctx, GGML_TYPE_I32, rows, (int64_t) lanes.size()));
        cache.identity.emplace_back(rows, all);
        return all;
    }
    for (const auto & entry : cache.shared) {
        if (entry.first == key) return entry.second;
    }
    ggml_tensor * all = nullptr;
    for (ggml_tensor * selection : key) {
        all = all ? ggml_concat(ctx, all, selection, 1) : selection;
    }
    cache.shared.emplace_back(std::move(key), all);
    return all;
}

// Lane batch over V4.1's shared top-k (external_selection lanes): an index
// source scores and selects the compressed rows of every lane in one indexer
// chain, whose per-token rows (projections, RoPE, QAT, scores, top-k) equal
// each lane's own single-token chain; the layers after it attend over that
// selection. `carrier` holds the latest source's [top_k (+ candidate
// blocks), lanes] selection, as lane_selection does per lane.
static ggml_tensor * ds4_lane_batch_shared_selection(
        ggml_context * ctx,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int il,
        ggml_tensor * qr,                 // [n_lora_q, lanes]
        ggml_tensor * cur,                // [n_embd, lanes]
        ggml_tensor * index_comp_source,  // F16 index keys after the lanes' updates
        int n_comp,                       // the lanes' padded compressed span
        int kv_start,
        ggml_tensor * rope_pos,           // I32 [lanes]
        ggml_tensor * visibility_mask,    // F32 [n_comp, lanes]
        ggml_tensor ** carrier) {
    const int top_k = w.n_indexer_top_k;
    const int64_t lanes = qr->ne[1];
    const int ratio = (int) w.compress_ratios[(size_t) il];
    const int n_candidate_rows = w.candidate_source_layer >= 0 ? w.candidate_topk_blocks : 0;
    if (deepseek4_is_index_source(w, il)) {
        if (!index_comp_source || index_comp_source->type != GGML_TYPE_F16) return nullptr;
        const bool uses_candidates = n_candidate_rows > 0 && il >= w.candidate_source_layer;
        DeepSeek4IndexCandidates candidates;
        candidates.source = uses_candidates && il == w.candidate_source_layer;
        if (uses_candidates && !candidates.source && *carrier &&
            (*carrier)->ne[0] == top_k + n_candidate_rows) {
            candidates.blocks = ggml_view_2d(
                ctx, *carrier, n_candidate_rows, (*carrier)->ne[1], (*carrier)->nb[1],
                (size_t) top_k * sizeof(int32_t));
        }
        std::vector<DeepSeek4I32ArrayBinding> bindings;
        ggml_tensor * selected = deepseek4_build_indexer_topk(
            ctx, qr, cur, w, L, index_comp_source, n_comp, kv_start, (int) lanes,
            ratio, rope_pos, visibility_mask, bindings,
            uses_candidates ? &candidates : nullptr);
        if (!selected || !bindings.empty() || selected->ne[0] != top_k ||
            selected->ne[1] != lanes) {
            return nullptr;
        }
        *carrier = candidates.blocks
            ? ggml_concat(ctx, selected, ggml_cont(ctx, candidates.blocks), 0)
            : selected;
        return selected;
    }
    if (!*carrier || (*carrier)->ne[1] != lanes) return nullptr;
    return (*carrier)->ne[0] == top_k ? *carrier
        : ggml_cont(ctx, ggml_view_2d(ctx, *carrier, top_k, lanes, (*carrier)->nb[1], 0));
}

// Combine already-qualified mapped q1 operands after chronological cache
// writes. Each lane retains its own selection and mask. The raw union was
// snapshotted before any ring write; canonical compressed rows are append-only.
static ggml_tensor * build_mla_paged_consecutive_attention(
        ggml_context *ctx, const DeepSeek4Weights &w,
        ggml_tensor *raw_union, const std::vector<ggml_tensor *> &lanes) {
    const int count = int(lanes.size());
    GGML_ASSERT(count >= 2 && count <= 5);
    for (auto *op : lanes) {
        if (!op || op->op != GGML_OP_FLASH_ATTN_EXT || !op->src[0] ||
            !op->src[3] || !op->src[5] || !op->src[7] || !op->src[9])
            return nullptr;
    }
    auto *last = lanes.back();
    const int64_t compressed_rows = last->src[9]->ne[0];
    ggml_tensor *queries = nullptr, *selection = nullptr;
    std::vector<ggml_tensor *> lane_masks;
    // A finite query element supplies a graph-owned negative-infinity scalar;
    // no extra host upload or pageable mask owner is introduced.
    auto *scalar = ggml_cont(ctx, ggml_view_1d(ctx, lanes[0]->src[0], 1, 0));
    scalar = ggml_scale_bias(ctx, scalar, 0.0f, -INFINITY);
    for (int t = 0; t < count; ++t) {
        auto *op = lanes[size_t(t)];
        GGML_ASSERT(op && op->src[3] && op->src[5] && op->src[9]);
        // The mapped extent, not a possibly padded mask allocation, defines
        // the original lane's compressed prefix.
        lane_masks.push_back(ggml_view_2d(ctx,op->src[3],w.n_swa+op->src[9]->ne[0],
            1,op->src[3]->nb[1],0));
        queries = queries ? ggml_concat(ctx, queries, op->src[0], 1) : op->src[0];
        selection = selection ? ggml_concat(ctx, selection, op->src[5], 1) : op->src[5];
    }
    auto *masks = paged_attention_consecutive_mask(ctx,lane_masks,w.n_swa,compressed_rows,scalar);
    auto *kv = ggml_reshape_3d(ctx, raw_union, w.head_dim, raw_union->ne[1], 1);
    auto *out = ggml_flash_attn_ext(ctx, queries, kv, kv,
        masks, 1.0f / std::sqrt(float(w.head_dim)), 0, 0);
    ggml_set_name(out, "ds41_consecutive_mapped_attention");
    std::memcpy(out->op_params, lanes[0]->op_params, sizeof(out->op_params));
    if (lanes[0]->src[4]) ggml_flash_attn_ext_add_sinks(out, lanes[0]->src[4]);
    ggml_flash_attn_ext_set_ds4_sparse(out, int(raw_union->ne[1]), w.n_swa,
        -int(selection->ne[0]), 32);
    ggml_flash_attn_ext_set_ds4_indexer_topk(out, selection);
    ggml_flash_attn_ext_set_ds4_paged_kv(out, last->src[7], last->src[9]);
    return ggml_reshape_2d(ctx, out, w.head_dim * w.n_head, count);
}

// Private A/B kill switch only; the validated independent form is the default
// whenever the existing qualified paged WMMA schedule and geometry apply.
static bool ds4_independent_paged_attention_enabled() {
    const char *diagnostic=std::getenv("LUCE_DS41_INDEPENDENT_PAGED_ATTENTION");
    const char *groups=std::getenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS");
    const char *splits=std::getenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS");
    const char *waves=std::getenv("GGML_CUDA_MLA_STREAM_WMMA_WAVES");
    return (!diagnostic||std::strcmp(diagnostic,"0")) && groups&&!std::strcmp(groups,"1") &&
        splits&&!std::strcmp(splits,"5") && (!waves||!std::strcmp(waves,"16")) &&
        ds4_env_flag("GGML_CUDA_MLA_STREAM_TOPK")&&ds4_env_flag("GGML_CUDA_MLA_STREAM_WMMA");
}

static ggml_tensor *build_mla_paged_independent_attention(ggml_context *ctx,
        const DeepSeek4Weights &w,ggml_tensor *raw_stage,const std::vector<ggml_tensor*> &lanes) {
    if(lanes.size()!=4||!raw_stage||raw_stage->ne[0]!=512||raw_stage->ne[1]!=4*128||
       !ggml_is_contiguous(raw_stage))return nullptr;
    auto *first=lanes.front(),*last=lanes.back();
    if(!first||!last||!first->src[9]||!last->src[7])return nullptr;
    auto *first_map=first->src[9],*map_owner=first_map->view_src;
    const int64_t compressed=first_map->ne[0];
    if(!map_owner||compressed<=512)return nullptr;
    auto *cache_owner=last->src[7]->view_src?last->src[7]->view_src:last->src[7];
    ggml_tensor *queries=nullptr,*selected=nullptr,*masks=nullptr;
    for(size_t t=0;t<4;++t){
        auto *op=lanes[t];
        if(!op||op->op!=GGML_OP_FLASH_ATTN_EXT||!op->src[0]||!op->src[3]||
           !op->src[5]||!op->src[7]||!op->src[9]||op->src[5]->ne[0]!=512||
           op->src[3]->type!=GGML_TYPE_F16||op->src[3]->ne[0]!=128+compressed||
           op->src[9]->ne[0]!=compressed||op->src[9]->view_src!=map_owner||
           op->src[9]->view_offs!=first_map->view_offs+t*size_t(compressed)*sizeof(int32_t)||
           (op->src[7]->view_src?op->src[7]->view_src:op->src[7])!=cache_owner||
           op->src[7]->view_offs!=last->src[7]->view_offs||
           !ggml_are_same_shape(op->src[7],last->src[7]))return nullptr;
        queries=queries?ggml_concat(ctx,queries,op->src[0],1):op->src[0];
        selected=selected?ggml_concat(ctx,selected,op->src[5],1):op->src[5];
        masks=masks?ggml_concat(ctx,masks,op->src[3],1):op->src[3];
    }
    auto *raw=ggml_reshape_3d(ctx,raw_stage,512,128,4);
    auto *maps=ggml_view_2d(ctx,map_owner,compressed,4,size_t(compressed)*sizeof(int32_t),first_map->view_offs);
    auto *out=ggml_flash_attn_ext(ctx,queries,raw,raw,masks,1.f/std::sqrt(float(w.head_dim)),0,0);
    std::memcpy(out->op_params,first->op_params,sizeof(out->op_params));
    if(first->src[4])ggml_flash_attn_ext_add_sinks(out,first->src[4]);
    ggml_flash_attn_ext_set_ds4_sparse(out,128,128,-512,32);
    ggml_flash_attn_ext_set_ds4_indexer_topk(out,selected);
    // The final source aliases the same canonical cache and retains the
    // ordered compressor writes. Physical maps and raw spans stay per query.
    ggml_flash_attn_ext_set_ds4_paged_kv(out,last->src[7],maps);
    ggml_set_name(out,"ds41_independent_mapped_attention");
    return ggml_reshape_2d(ctx,out,w.head_dim*w.n_head,4);
}

// Attention of every single-token lane of a tokenwise verify layer in one
// split-KV flash op, after each lane ran build_mla_attention_lane_core with a
// DeepSeek4LaneDeferral (its cache updates and row selection, no raw write).
// Lane t must see the raw ring as its own decode step does: the rows lanes
// 0..t wrote and the old contents of the rows later lanes overwrite. The op
// reads the old ring and takes lanes 0..t's rows from `kv` in place
// (ggml_flash_attn_ext_set_ds4_lane_rows); the ring is written after it.
// Mask rows, selections and compressed rows stay per lane, so every lane's
// context is bit-identical to its own op, without the per-lane launches and
// the concatenation of the lane contexts. Returns [head_dim * n_head, lanes]
// before the inverse RoPE, like the lanes' out_attn_context.
static ggml_tensor * build_mla_lane_batch_attention(
        ggml_context * ctx,
        ggml_cgraph * gf,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        ggml_tensor * raw_kv,         // F16 [head_dim, n_swa] ring of this layer
        ggml_tensor * q,              // [head_dim, n_head, lanes] after RoPE
        ggml_tensor * kv,             // F32 [head_dim, lanes] after RoPE
        ggml_tensor * ring_rows_i32,  // [lanes] ring row of each lane
        ggml_tensor * ring_rows_i64,  // [lanes] the same rows for SET_ROWS
        ggml_tensor * mask_f16,       // F16 [n_swa + compressed, lanes]
        ggml_tensor * selection,      // I32 [rows, lanes]
        ggml_tensor * comp_source,    // compressed rows after the lanes' updates
        int n_comp_attn,
        int head_begin = 0,           // cluster head split: this rank's heads
        int head_count = 0) {
    const int head_dim = w.head_dim;
    const int n_head = head_count > 0 ? head_count : w.n_head;
    const int64_t lanes = q->ne[2];
    GGML_ASSERT(q->ne[1] == n_head);
    GGML_ASSERT(raw_kv->type == GGML_TYPE_F16 && raw_kv->ne[1] == w.n_swa);
    GGML_ASSERT(kv->ne[1] == lanes && selection->ne[1] == lanes);
    GGML_ASSERT(mask_f16->type == GGML_TYPE_F16 && mask_f16->ne[1] == lanes &&
                mask_f16->ne[0] == (int64_t) w.n_swa + n_comp_attn);
    GGML_ASSERT(n_comp_attn > 1);

    ggml_tensor * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * ring = ggml_view_2d(ctx, raw_kv, head_dim, w.n_swa, raw_kv->nb[1], 0);
    ggml_tensor * k_fa = ggml_reshape_3d(ctx, ring, head_dim, w.n_swa, 1);
    // The lanes' segment split: every compressed row but the last, then the
    // last one (as each single-token lane presents them).
    ggml_tensor * comp_head = ggml_view_2d(
        ctx, comp_source, head_dim, n_comp_attn - 1, comp_source->nb[1], 0);
    ggml_tensor * comp_tail = ggml_view_2d(
        ctx, comp_source, head_dim, 1, comp_source->nb[1],
        (size_t) (n_comp_attn - 1) * comp_source->nb[1]);

    ggml_tensor * context = ggml_flash_attn_ext(
        ctx, q_fa, k_fa, k_fa, mask_f16,
        1.0f / sqrtf((float) head_dim), 0.0f, 0.0f);
    if (L.attn_sinks) {
        ggml_flash_attn_ext_add_sinks(context, head_count > 0
            ? ggml_view_1d(ctx, L.attn_sinks, n_head,
                           (size_t) head_begin * ggml_type_size(L.attn_sinks->type))
            : L.attn_sinks);
    }
    ggml_flash_attn_ext_set_prec(context, GGML_PREC_F32);
    ggml_flash_attn_ext_set_ds4_sparse(
        context, w.n_swa, w.n_swa, -(int) selection->ne[0], 32);
    ggml_flash_attn_ext_set_ds4_kv_segments(context, comp_head, comp_tail);
    ggml_flash_attn_ext_set_ds4_indexer_topk(context, selection);
    // The rows the lanes write, in the cache format the ring holds.
    ggml_tensor * lane_kv = ggml_cast(ctx, kv, GGML_TYPE_F16);
    ggml_flash_attn_ext_set_ds4_lane_rows(context, ring_rows_i32, lane_kv);
    ggml_build_forward_expand(gf, context);

    // Write the ring after the op read its old rows (same stream, graph order).
    ggml_tensor * kv_rows = ggml_is_contiguous(kv) ? kv : ggml_cont(ctx, kv);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, raw_kv, kv_rows, ring_rows_i64));

    return ggml_reshape_2d(ctx, context, (int64_t) head_dim * n_head, lanes);
}

// Legacy contiguous-cache adapter.  Both decode and the consecutive q>1
// verifier/prefill path enter through here, so their graph construction order
// remains exactly the order in build_mla_attention_lane_core.
static ggml_tensor * build_mla_attention(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int layer_idx,
        int kv_start,
        int n_tokens,
        const DeepSeek4AttentionGraphInputs * cached_inputs,
        std::vector<DeepSeek4I32InputBinding> & i32_inputs,
        std::vector<DeepSeek4I32ArrayBinding> & i32_array_inputs,
        std::vector<DeepSeek4I64ArrayBinding> & i64_array_inputs,
        std::vector<DeepSeek4F32ArrayBinding> * f32_array_inputs = nullptr,
        DeepSeek4AttentionImpl attention_impl = DeepSeek4AttentionImpl::Explicit,
        DeepSeek4SpecBoundaryCheckpointLayer * boundary_checkpoint = nullptr,
        vision::ImageSpanView image_spans = {},
        ggml_tensor ** index_selection = nullptr,
        int head_begin = 0, int head_count = 0,
        const luce::deepseek4::GraphBackendCapabilities *capabilities = nullptr,
        size_t *sizing_mask_bytes = nullptr) {
    DeepSeek4MlaLaneBindings lane = deepseek4_contiguous_lane_bindings(
        w, layer_idx, lc, comp_lc, kv_start + n_tokens - 1);
    lane.index_selection = index_selection;
    lane.head_begin = head_begin;
    lane.head_count = head_count;
    return build_mla_attention_lane_core(
        ctx, gf, cur, w, L, lane, layer_idx, kv_start, n_tokens,
        cached_inputs, i32_inputs, i32_array_inputs, i64_array_inputs,
        f32_array_inputs, attention_impl, /*prepared=*/nullptr,
        /*out_attn_context=*/nullptr, boundary_checkpoint, image_spans, nullptr, capabilities, sizing_mask_bytes);
}

// Carries an index source's top-k to the layers after it across the
// per-layer attention graphs of the host paths (w.shared_index_topk): the
// source's graph copies its selection into this device tensor, one column per
// token of the step, and the next layers' graphs read it back. Sized once for
// the widest step, so cached graphs never see it move. When the store can
// hold more tokens than the candidate blocks cover, each column also carries
// the candidate source's blocks below the selection (rows top_k..).
struct Ds4IndexSelectionStore {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * rows = nullptr;   // I32 [top_k, tokens]
    uint64_t generation = 0;        // bumped whenever `rows` is reallocated

    static int required_columns(int step_columns) {
        return std::max(step_columns, DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
    }
    // Grows to `columns` tokens; a grown store invalidates the graphs that
    // viewed the old one (see generation).
    bool ensure(ggml_backend_t backend, const DeepSeek4Weights & w, int columns) {
        if (!w.shared_index_topk) return true;
        columns = required_columns(columns);
        if (rows && rows->ne[1] >= columns) return true;
        free();
        ++generation;
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead();
        params.no_alloc = true;
        ctx = quality_ggml_init(params);
        if (!ctx) return false;
        // The candidate source publishes [top_k + candidate_topk_blocks, n] once a query
        // sees more than candidate_topk_blocks * candidate_block_size rows, a condition on
        // the CONTEXT at that layer's ratio (V4.1-Flash: ratio 1 at layer 20, so from
        // position 16,384 inside an 18,432 context). The store's width is the step's, not
        // the context's, so it cannot stand in for that condition: a store sized for a
        // 10,240-token step held no candidate rows, and the first hybrid-path graph past
        // position 16,384 aborted in ds4_publish_index_selection (B300, 2026-10-05).
        // Reserve the rows whenever the model has a candidate source (8 KiB per column).
        const bool candidates = w.candidate_source_layer >= 0;
        rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,
                                  w.n_indexer_top_k + (candidates ? w.candidate_topk_blocks : 0), columns);
        buf = quality_alloc_ctx(ctx, backend);
        if (!buf) { free(); return false; }
        return true;
    }
    void free() {
        if (buf) quality_buffer_free(buf);
        if (ctx) quality_ggml_free(ctx);
        buf = nullptr; ctx = nullptr; rows = nullptr;
    }
    // The carrier of tokens [first, first + count) in a graph under construction.
    ggml_tensor * view(ggml_context * gctx, int first, int count) const {
        if (!rows || first < 0 || first + count > rows->ne[1]) return nullptr;
        return ggml_view_2d(gctx, rows, rows->ne[0], count, rows->nb[1], (size_t) first * rows->nb[1]);
    }
};

// After an index source's attention graph is built: store the selection it
// made (the carrier no longer points at the store view) for the next layers.
static void ds4_publish_index_selection(ggml_context * ctx, ggml_cgraph * gf,
                                        const DeepSeek4Weights & w, int il,
                                        ggml_tensor * store_view, ggml_tensor * selection) {
    if (!w.shared_index_topk || !deepseek4_is_index_source(w, il) || !store_view ||
        !selection || selection == store_view) {
        return;
    }
    GGML_ASSERT(selection->ne[0] <= store_view->ne[0] && selection->ne[1] == store_view->ne[1]);
    ggml_tensor * dst = selection->ne[0] == store_view->ne[0] ? store_view
        : ggml_view_2d(ctx, store_view, selection->ne[0], selection->ne[1], store_view->nb[1], 0);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, selection, dst));
}

struct DeepSeek4CachedDecodeHcPreGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int layer_idx = -1;
    bool ffn = false;
    StepGraph sg;
    ggml_tensor * post = nullptr;
    ggml_tensor * comb = nullptr;

    bool valid() const {
        return owner_ctx && backend && layer_idx >= 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.inp_embed && sg.hidden_states &&
               post && comb;
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        quality_step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        layer_idx = -1;
        ffn = false;
        post = nullptr;
        comb = nullptr;
    }
};

struct DeepSeek4CachedDecodeHcPostGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    StepGraph sg;
    ggml_tensor * residual_hc = nullptr;
    ggml_tensor * block_out = nullptr;
    ggml_tensor * post = nullptr;
    ggml_tensor * comb = nullptr;

    bool valid() const {
        return owner_ctx && backend &&
               sg.ctx && sg.gf && sg.alloc && sg.hidden_states &&
               residual_hc && block_out && post && comb;
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        quality_step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        residual_hc = nullptr;
        block_out = nullptr;
        post = nullptr;
        comb = nullptr;
    }
};

// Heterogeneous sparse prefill keeps the HC residual on the R9700.  The HC
// pre graph is rebuilt for each layer (the projection weights change) while
// retaining one gallocr arena; the HC post topology is layer-independent and
// remains cached for the current batch width.  This avoids retaining 86 large
// per-layer batch graphs and, more importantly, removes two full HC
// device-to-host round trips per layer.
struct DeepSeek4PrefillHcPreGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    int layer_idx = -1;
    bool ffn = false;
    StepGraph sg;
    bool borrowed_input = false;
    // reset_graph retains gallocr storage, so retain its physical identities
    // even after the tensor headers needed to discover them are retired.
    std::vector<luce::common::BorrowedInputForbiddenSpan> arena_spans;
    ggml_tensor * split = nullptr;
    // Staggered pre-mix (V4.1): the previous sub-block's pre coefficients
    // [n_hc, n_tokens] that collapse this sub-block's input.
    ggml_tensor * prev_pre = nullptr;

    bool valid() const {
        return owner_ctx && backend && n_tokens > 0 && layer_idx >= 0 &&
               sg.ctx && sg.gf && sg.alloc && sg.inp_embed &&
               sg.hidden_states && split;
    }

    void snapshot_arena_spans() {
        if (!sg.ctx || !sg.gf) return;
        arena_spans.clear();
        const auto begin = reinterpret_cast<std::uintptr_t>(ggml_get_mem_buffer(sg.ctx));
        const auto end = begin + ggml_get_mem_size(sg.ctx);
        const auto external = borrowed_input && sg.inp_embed ? sg.inp_embed->buffer : nullptr;
        auto remember = [&](const ggml_tensor * tensor) {
            const auto header = reinterpret_cast<std::uintptr_t>(tensor);
            if (!tensor || header < begin || header >= end || !tensor->buffer || tensor->buffer == external) return;
            const luce::common::BorrowedInputForbiddenSpan span{
                reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer)),
                ggml_backend_buffer_get_size(tensor->buffer)};
            if (std::none_of(arena_spans.begin(),arena_spans.end(),[&](const auto & old){return old.address==span.address&&old.bytes==span.bytes;}))
                arena_spans.push_back(span);
        };
        for (int i=0;i<ggml_graph_n_nodes(sg.gf);++i) {
            const auto * node = ggml_graph_node(sg.gf,i);
            remember(node);
            for (const auto * source : node->src) remember(source);
        }
    }

    void reset_graph() {
        snapshot_arena_spans();
        ds4_retire_native_graphs(backend, sg);
        quality_step_graph_free(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        n_tokens = 0;
        layer_idx = -1;
        ffn = false;
        borrowed_input = false;
        split = nullptr;
        prev_pre = nullptr;
    }

    void free() {
        ds4_retire_native_graphs(backend, sg);
        quality_step_graph_destroy(sg);
        arena_spans.clear();
        owner_ctx = nullptr;
        backend = nullptr;
        n_tokens = 0;
        layer_idx = -1;
        ffn = false;
        borrowed_input = false;
        split = nullptr;
        prev_pre = nullptr;
    }
};

struct DeepSeek4PrefillHcPostGraph {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    StepGraph sg;
    ggml_tensor * residual_hc = nullptr;
    ggml_tensor * block_out = nullptr;
    ggml_tensor * block_out_cold = nullptr;
    ggml_tensor * split = nullptr;
    bool owner_join = false;
    bool inplace = false;
    ggml_backend_buffer_t borrowed_buffer = nullptr;
    void * borrowed_data = nullptr;
    ggml_backend_dev_t borrowed_device = nullptr;
    std::array<int64_t,4> borrowed_ne{};
    std::array<size_t,4> borrowed_nb{};
    ggml_type borrowed_type = GGML_TYPE_F32;
    // Cluster prefill: the joined hot+cold routed partial is all-reduced in
    // the graph before HC-post (the device-join path of a cluster rank).
    bool cluster_reduce = false;

    bool valid() const {
        return owner_ctx && backend && n_tokens > 0 && sg.ctx && sg.gf &&
               sg.alloc && sg.hidden_states && residual_hc && block_out &&
               split && (!owner_join || block_out_cold);
    }

    void free(bool keep_alloc = false) {
        ds4_retire_native_graphs(backend, sg);
        if (keep_alloc) quality_step_graph_free(sg);
        else quality_step_graph_destroy(sg);
        owner_ctx = nullptr;
        backend = nullptr;
        n_tokens = 0;
        residual_hc = nullptr;
        block_out = nullptr;
        block_out_cold = nullptr;
        split = nullptr;
        owner_join = false;
        inplace = false;
        borrowed_buffer = nullptr; borrowed_data = nullptr; borrowed_device = nullptr;
        borrowed_ne = {}; borrowed_nb = {}; borrowed_type = GGML_TYPE_F32;
        cluster_reduce = false;
    }
};

// Per-step decode scalar inputs shared by all cached per-layer decode graphs.
// Values depend only on (kv_start, ratio), so one tensor per slot serves every
// layer with that ratio. i32 layout per ratio-slot: {rope_pos, neg_pos,
// ape_row, comp_pos, index_ape_row, index_comp_pos}; i64 layout: {raw_kv_row,
// state_row, comp_row, index_state_row, index_comp_row}.
struct Ds4DecodeSharedInputs {
    static constexpr int MAX_RATIOS = 4;
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    int ratios[MAX_RATIOS] = {0};
    int n_ratios = 0;
    ggml_tensor * i32_bundle = nullptr;   // [6 * n_ratios]
    ggml_tensor * i64_bundle = nullptr;   // [5 * n_ratios]
    // Per-slot views handed to the graph builders.
    ggml_tensor * v_rope_pos[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_neg_pos[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_ape_row[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_comp_pos[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_index_ape[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_index_cpos[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_raw_row[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_state_row[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_comp_row[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_index_state[MAX_RATIOS] = {nullptr};
    ggml_tensor * v_index_comp[MAX_RATIOS] = {nullptr};

    void free() {
        if (buf) { quality_buffer_free(buf); buf = nullptr; }
        if (ctx) { quality_ggml_free(ctx); ctx = nullptr; }
        owner_ctx = nullptr; backend = nullptr; n_ratios = 0;
        i32_bundle = nullptr; i64_bundle = nullptr;
    }

    int slot(int ratio) const {
        for (int i = 0; i < n_ratios; ++i) if (ratios[i] == ratio) return i;
        return -1;
    }

    bool ensure(const DeepSeek4Weights & w, ggml_backend_t bk) {
        if (ctx && owner_ctx == w.ctx && backend == bk) return true;
        free();
        n_ratios = 0;
        for (int il = 0; il < w.n_layer; ++il) {
            const int r = (int) w.compress_ratios[il];
            if (slot(r) >= 0) continue;
            if (n_ratios >= MAX_RATIOS) return false;
            ratios[n_ratios++] = r;
        }
        ggml_init_params p{};
        p.mem_size = ggml_tensor_overhead() * (size_t) (2 + 11 * MAX_RATIOS) + 4096;
        p.no_alloc = true;
        ctx = quality_ggml_init(p);
        if (!ctx) return false;
        i32_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6 * (int64_t) n_ratios);
        i64_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 5 * (int64_t) n_ratios);
        for (int s = 0; s < n_ratios; ++s) {
            v_rope_pos[s]   = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 0) * sizeof(int32_t));
            v_neg_pos[s]    = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 1) * sizeof(int32_t));
            v_ape_row[s]    = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 2) * sizeof(int32_t));
            v_comp_pos[s]   = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 3) * sizeof(int32_t));
            v_index_ape[s]  = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 4) * sizeof(int32_t));
            v_index_cpos[s] = ggml_view_1d(ctx, i32_bundle, 1, ((size_t) s * 6 + 5) * sizeof(int32_t));
            v_raw_row[s]     = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 0) * sizeof(int64_t));
            v_state_row[s]   = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 1) * sizeof(int64_t));
            v_comp_row[s]    = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 2) * sizeof(int64_t));
            v_index_state[s] = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 3) * sizeof(int64_t));
            v_index_comp[s]  = ggml_view_2d(ctx, i64_bundle, 1, 1, sizeof(int64_t), ((size_t) s * 5 + 4) * sizeof(int64_t));
        }
        buf = quality_alloc_ctx(ctx, bk);
        if (!buf) { free(); return false; }
        owner_ctx = w.ctx;
        backend = bk;
        return true;
    }

    // Upload all per-step values in two writes.
    void set_step(const DeepSeek4Weights & w, int kv_start) {
        const int token_pos = kv_start;
        int32_t i32v[6 * MAX_RATIOS] = {0};
        int64_t i64v[5 * MAX_RATIOS] = {0};
        for (int s = 0; s < n_ratios; ++s) {
            const int ratio = ratios[s];
            i32v[s * 6 + 0] = kv_start;
            i32v[s * 6 + 1] = -kv_start;
            i64v[s * 5 + 0] = kv_start % w.n_swa;
            if (ratio > 0) {
                const int pos_mod = token_pos % ratio;
                i32v[s * 6 + 2] = pos_mod;
                i32v[s * 6 + 3] = token_pos + 1 - ratio;
                i64v[s * 5 + 1] = (ratio == 4) ? (int64_t) (ratio + pos_mod) : (int64_t) pos_mod;
                i64v[s * 5 + 2] = token_pos / ratio;
            }
            if (ratio == 4) {
                const int pos_mod = token_pos % ratio;
                i32v[s * 6 + 4] = pos_mod;
                i32v[s * 6 + 5] = token_pos + 1 - ratio;
                i64v[s * 5 + 3] = ratio + pos_mod;
                i64v[s * 5 + 4] = token_pos / ratio;
            }
        }
        ggml_backend_tensor_set(i32_bundle, i32v, 0, sizeof(int32_t) * 6 * (size_t) n_ratios);
        ggml_backend_tensor_set(i64_bundle, i64v, 0, sizeof(int64_t) * 5 * (size_t) n_ratios);
    }
};

// Metadata only: the graph retains tensor headers and graph tables; backend
// tensor payloads remain separately allocated and accounted. Keep twice the
// graph node capacity for headers (including leaf/intermediate tensors).
static size_t ds4_cached_q1_attn_meta_size() {
    return ds4_cached_small_graph_meta_size();
}

static bool build_cached_decode_attn_graph(
        DeepSeek4CachedDecodeAttnGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int layer_idx,
        int kv_start,
        int raw_attn_count,
        int comp_attn_count,
        int index_comp_count,
        const Ds4DecodeSharedInputs * shared = nullptr,
        const Ds4IndexSelectionStore * selection = nullptr,
        bool keep_alloc = false, bool stable_f16_decode = false) {
    out.free(keep_alloc);

    const size_t ctx_size = ds4_cached_q1_attn_meta_size();
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = quality_ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    const int ratio = w.compress_ratios[layer_idx];
    out.n_tokens = 1;
    out.n_raw = raw_attn_count;
    out.n_comp_attn = comp_attn_count;
    out.n_index_comp = index_comp_count;
    out.attn_flush = ratio > 0 && (((kv_start + 1) % ratio) == 0);
    out.index_flush = ratio == 4 && (((kv_start + 1) % ratio) == 0);
    out.compressed = ratio > 0;
    out.indexed = ratio == 4;
    out.stable_f16_decode = stable_f16_decode;

    out.sg.inp_embed = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_embd, 1);
    ggml_set_input(out.sg.inp_embed);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 2048, false);

    const int shared_slot = shared ? shared->slot(ratio) : -1;
    if (shared_slot >= 0) {
        out.inputs.rope_pos = shared->v_rope_pos[shared_slot];
        out.inputs.neg_pos = shared->v_neg_pos[shared_slot];
        out.inputs.raw_kv_rows = shared->v_raw_row[shared_slot];
        if (ratio > 0) {
            out.inputs.attn_ape_row = shared->v_ape_row[shared_slot];
            out.inputs.attn_comp_pos = shared->v_comp_pos[shared_slot];
            out.inputs.attn_state_rows = shared->v_state_row[shared_slot];
            out.inputs.attn_comp_rows = shared->v_comp_row[shared_slot];
        }
        if (ratio == 4) {
            out.inputs.index_ape_row = shared->v_index_ape[shared_slot];
            out.inputs.index_comp_pos = shared->v_index_cpos[shared_slot];
            out.inputs.index_state_rows = shared->v_index_state[shared_slot];
            out.inputs.index_comp_rows = shared->v_index_comp[shared_slot];
        }
        out.uses_shared_inputs = true;
    } else {
        out.inputs.rope_pos = ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
        out.inputs.neg_pos = ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
        ggml_set_input(out.inputs.rope_pos);
        ggml_set_input(out.inputs.neg_pos);

        out.inputs.raw_kv_rows =
            ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
        ggml_set_input(out.inputs.raw_kv_rows);
        if (ratio > 0) {
            out.inputs.attn_ape_row =
                ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
            out.inputs.attn_comp_pos =
                ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
            out.inputs.attn_state_rows =
                ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
            out.inputs.attn_comp_rows =
                ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
            ggml_set_input(out.inputs.attn_ape_row);
            ggml_set_input(out.inputs.attn_comp_pos);
            ggml_set_input(out.inputs.attn_state_rows);
            ggml_set_input(out.inputs.attn_comp_rows);
        }
        if (ratio == 4) {
            out.inputs.index_ape_row =
                ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
            out.inputs.index_comp_pos =
                ggml_new_tensor_1d(out.sg.ctx, GGML_TYPE_I32, 1);
            out.inputs.index_state_rows =
                ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
            out.inputs.index_comp_rows =
                ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_I64, 1, 1);
            ggml_set_input(out.inputs.index_ape_row);
            ggml_set_input(out.inputs.index_comp_pos);
            ggml_set_input(out.inputs.index_state_rows);
            ggml_set_input(out.inputs.index_comp_rows);
        }
    }

    if (stable_f16_decode) {
        out.inputs.stable_f16_decode = true;
        out.inputs.padded_comp = comp_attn_count;
        out.inputs.attn_row_mask = ggml_new_tensor_2d(out.sg.ctx,
            GGML_TYPE_F32, w.n_swa + comp_attn_count, 1);
        ggml_set_input(out.inputs.attn_row_mask);
        out.inputs.attn_row_mask_f16 = ggml_cast(out.sg.ctx,
            out.inputs.attn_row_mask, GGML_TYPE_F16);
    }

    std::vector<DeepSeek4I32InputBinding> i32_inputs;
    std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
    std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
    ggml_tensor * normed = build_rms_norm(out.sg.ctx, out.sg.inp_embed, L.attn_norm, w.rms_eps);
    ggml_tensor * store_view = selection ? selection->view(out.sg.ctx, 0, 1) : nullptr;
    ggml_tensor * index_selection = store_view;
    out.sg.hidden_states = build_mla_attention(out.sg.ctx, out.sg.gf, normed, w, L, lc, comp_lc, layer_idx,
                                               kv_start, 1, &out.inputs,
                                               i32_inputs, i32_array_inputs, i64_array_inputs,
                                               nullptr, DeepSeek4AttentionImpl::Explicit, nullptr, {},
                                               &index_selection);
    if (!out.sg.hidden_states) {
        out.free();
        return false;
    }
    ds4_publish_index_selection(out.sg.ctx, out.sg.gf, w, layer_idx, store_view, index_selection);
    ggml_set_output(out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);

    if (!out.sg.alloc) out.sg.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
    if (keep_alloc && !quality_reserve_graph_arena(out.sg.alloc,
            ggml_backend_get_default_buffer_type(backend), out.sg.gf, (size_t)16 << 20)) {
        out.free();
        return false;
    }
    if (!ds4_prefill_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.layer_idx = layer_idx;
    return true;
}

static ggml_tensor * ds4_hc_row_normalize(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * sums = ggml_sum_rows(ctx, x);
    return ggml_div(ctx, x, ggml_repeat(ctx, sums, x));
}

static ggml_tensor * ds4_hc_col_normalize(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x));
    xt = ds4_hc_row_normalize(ctx, xt);
    return ggml_cont(ctx, ggml_transpose(ctx, xt));
}

static bool ds4_backend_is_hip(ggml_backend_t backend) {
    const char * name = ggml_backend_name(backend);
    return name &&
        (std::strstr(name, "HIP") != nullptr ||
         std::strstr(name, "ROCm") != nullptr);
}

static bool ds4_backend_is_cuda(ggml_backend_t backend) {
    const char * name = ggml_backend_name(backend);
    return name && std::strstr(name, "CUDA") != nullptr;
}

static bool ds4_backend_is_gpu(ggml_backend_t backend) {
    return ds4_backend_is_hip(backend) || ds4_backend_is_cuda(backend);
}

static bool ds4_try_gpu_hc_pre(float * working,
                               float * post,
                               float * comb,
                               const float * hc_state,
                               const float * scale_data,
                               const float * base_data,
                               ggml_tensor * fn_tensor,
                               int n_embd,
                               int n_hc,
                               int sinkhorn_iters,
                               float hc_eps) {
#if defined(LUCE_BACKEND_CUDA) || defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!fn_tensor || !fn_tensor->data) {
        return false;
    }
    return deepseek4_cuda_hc_pre(hc_state,
                                 fn_tensor->data,
                                 scale_data,
                                 base_data,
                                 n_embd,
                                 n_hc,
                                 sinkhorn_iters,
                                 hc_eps,
                                 working,
                                 post,
                                 comb);
#else
    (void) working;
    (void) post;
    (void) comb;
    (void) hc_state;
    (void) scale_data;
    (void) base_data;
    (void) fn_tensor;
    (void) n_embd;
    (void) n_hc;
    (void) sinkhorn_iters;
    (void) hc_eps;
    return false;
#endif
}

static bool ds4_try_gpu_hc_pre_device(ggml_tensor * working,
                                      ggml_tensor * post,
                                      ggml_tensor * comb,
                                      ggml_backend_t backend,
                                      int layer_idx,
                                      bool ffn,
                                      ggml_tensor * hc_state,
                                      ggml_tensor * fn_tensor,
                                      const void * fn_device_override,
                                      ggml_tensor * scale_tensor,
                                      ggml_tensor * base_tensor,
                                      const float * scale_data,
                                      const float * base_data,
                                      int n_embd,
                                      int n_hc,
                                      int sinkhorn_iters,
                                      float hc_eps) {
#if defined(LUCE_BACKEND_CUDA) || defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    const void * fn_device = fn_device_override ? fn_device_override : (fn_tensor ? fn_tensor->data : nullptr);
    if (!working || !post || !comb || !hc_state || !fn_device || !scale_data || !base_data ||
        !working->data || !post->data || !comb->data || !hc_state->data) {
        return false;
    }
    const bool can_use_device_params =
        ds4_backend_is_gpu(backend) &&
        scale_tensor && base_tensor &&
        scale_tensor->data && base_tensor->data &&
        scale_tensor->buffer && base_tensor->buffer &&
        !ggml_backend_buffer_is_host(scale_tensor->buffer) &&
        !ggml_backend_buffer_is_host(base_tensor->buffer);
    if (can_use_device_params) {
        return deepseek4_cuda_hc_pre_device(hc_state->data,
                                            fn_device,
                                            scale_tensor->data,
                                            base_tensor->data,
                                            n_embd,
                                            n_hc,
                                            sinkhorn_iters,
                                            hc_eps,
                                            working->data,
                                            post->data,
                                            comb->data);
    }
    return deepseek4_cuda_hc_pre_device_params(hc_state->data,
                                               fn_device,
                                               scale_data,
                                               base_data,
                                               n_embd,
                                               n_hc,
                                               sinkhorn_iters,
                                               hc_eps,
                                               working->data,
                                               post->data,
                                               comb->data);
#else
    (void) working;
    (void) post;
    (void) comb;
    (void) backend;
    (void) layer_idx;
    (void) ffn;
    (void) hc_state;
    (void) fn_tensor;
    (void) fn_device_override;
    (void) scale_tensor;
    (void) base_tensor;
    (void) scale_data;
    (void) base_data;
    (void) n_embd;
    (void) n_hc;
    (void) sinkhorn_iters;
    (void) hc_eps;
    return false;
#endif
}

static bool build_cached_decode_hc_pre_graph(
        DeepSeek4CachedDecodeHcPreGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        const float * scale_data,
        int layer_idx,
        bool ffn) {
    out.free();

    const size_t ctx_size = 4 * 1024 * 1024;
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = quality_ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    const int hc_dim = w.n_hc * w.n_embd;
    ggml_tensor * hc_fn = ffn ? L.hc_ffn_fn : L.hc_attn_fn;
    ggml_tensor * hc_base = ffn ? L.hc_ffn_base : L.hc_attn_base;

    out.sg.inp_embed = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, hc_dim, 1);
    ggml_set_input(out.sg.inp_embed);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 2048, false);

    ggml_tensor * flat = ggml_rms_norm(out.sg.ctx, out.sg.inp_embed, w.hc_eps);
    ggml_tensor * mix = ggml_mul_mat(out.sg.ctx, hc_fn, flat);

    ggml_tensor * pre_mix = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, mix, w.n_hc, 0), w.n_hc, 1);
    ggml_tensor * post_mix = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, mix, w.n_hc, (size_t) w.n_hc * mix->nb[0]), w.n_hc, 1);
    ggml_tensor * comb_mix = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, mix, w.n_hc * w.n_hc, (size_t) (2 * w.n_hc) * mix->nb[0]),
        w.n_hc, w.n_hc);

    ggml_tensor * pre_base = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, hc_base, w.n_hc, 0), w.n_hc, 1);
    ggml_tensor * post_base = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, hc_base, w.n_hc, (size_t) w.n_hc * hc_base->nb[0]), w.n_hc, 1);
    ggml_tensor * comb_base = ggml_reshape_2d(out.sg.ctx,
        ggml_view_1d(out.sg.ctx, hc_base, w.n_hc * w.n_hc, (size_t) (2 * w.n_hc) * hc_base->nb[0]),
        w.n_hc, w.n_hc);

    ggml_tensor * pre = ggml_sigmoid(out.sg.ctx,
        ggml_add(out.sg.ctx,
                 ggml_scale(out.sg.ctx, pre_mix, scale_data[0]),
                 pre_base));
    ggml_tensor * post = ggml_scale(out.sg.ctx,
        ggml_sigmoid(out.sg.ctx,
                     ggml_add(out.sg.ctx,
                              ggml_scale(out.sg.ctx, post_mix, scale_data[1]),
                              post_base)),
        2.0f);

    ggml_tensor * comb = ggml_add(out.sg.ctx,
        ggml_scale(out.sg.ctx, comb_mix, scale_data[2]),
        comb_base);
    comb = ggml_soft_max(out.sg.ctx, comb);
    comb = ds4_hc_col_normalize(out.sg.ctx, comb);
    for (int iter = 1; iter < w.n_hc_sinkhorn_iter; ++iter) {
        comb = ds4_hc_row_normalize(out.sg.ctx, comb);
        comb = ds4_hc_col_normalize(out.sg.ctx, comb);
    }

    ggml_tensor * hc_state_2d = ggml_reshape_2d(out.sg.ctx, out.sg.inp_embed, w.n_embd, w.n_hc);
    ggml_tensor * hc_state_t = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, hc_state_2d));
    ggml_tensor * working = ggml_mul_mat(out.sg.ctx, hc_state_t, pre);

    out.sg.hidden_states = working;
    out.post = post;
    out.comb = comb;
    ggml_set_output(out.sg.hidden_states);
    ggml_set_output(out.post);
    ggml_set_output(out.comb);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.post);
    ggml_build_forward_expand(out.sg.gf, out.comb);

    out.sg.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
    if (!ds4_prefill_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.layer_idx = layer_idx;
    out.ffn = ffn;
    return true;
}

static bool build_cached_decode_hc_post_graph(
        DeepSeek4CachedDecodeHcPostGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w) {
    out.free();

    const size_t ctx_size = 2 * 1024 * 1024;
    ggml_init_params params{};
    params.mem_size = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = quality_ggml_init(params);
    if (!out.sg.ctx) {
        return false;
    }

    const int hc_dim = w.n_embd * w.n_hc;
    out.residual_hc = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, hc_dim, 1);
    out.block_out = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_embd, 1);
    out.post = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_hc, 1);
    out.comb = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_hc, w.n_hc);
    ggml_set_input(out.residual_hc);
    ggml_set_input(out.block_out);
    ggml_set_input(out.post);
    ggml_set_input(out.comb);

    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 256, false);

    ggml_tensor * residual_2d = ggml_reshape_2d(out.sg.ctx, out.residual_hc, w.n_embd, w.n_hc);
    ggml_tensor * residual_t = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, residual_2d));
    ggml_tensor * comb_t = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, out.comb));
    ggml_tensor * mixed_t = ggml_mul_mat(out.sg.ctx, comb_t, residual_t);
    ggml_tensor * mixed = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, mixed_t));
    ggml_tensor * post_t = ggml_cont(out.sg.ctx, ggml_transpose(out.sg.ctx, out.post));
    ggml_tensor * block_rep = ggml_repeat(out.sg.ctx, out.block_out, mixed);
    ggml_tensor * post_rep = ggml_repeat(out.sg.ctx, post_t, mixed);
    out.sg.hidden_states = ggml_reshape_2d(
        out.sg.ctx,
        ggml_add(out.sg.ctx, mixed, ggml_mul(out.sg.ctx, block_rep, post_rep)),
        hc_dim, 1);

    ggml_set_output(out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);

    out.sg.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
    if (!ds4_prefill_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    return true;
}

// ─── MoE FFN Block ──────────────────────────────────────────────────────

struct Ds4MoeRouting {
    ggml_tensor * selected = nullptr;
    ggml_tensor * weights = nullptr;
    std::vector<ggml_tensor *> nodes;
};

static MoeHybridConfig make_ds4_moe_hybrid_config(const DeepSeek4Weights & w) {
    MoeHybridConfig cfg;
    cfg.mixed_mmq_policy = w.mixed_mmq_policy;
    cfg.n_embd = w.n_embd;
    cfg.n_expert = w.n_expert;
    cfg.n_expert_used = ds4_effective_expert_count(w);
    cfg.n_ff_exp = w.n_ff_exp;
    cfg.n_ff_shexp = w.n_ff_exp;
    cfg.n_layer = w.n_layer;
    cfg.first_moe_layer = 0;
    cfg.swiglu_clamp = w.swiglu_clamp_exp;
    return cfg;
}

static MoeLayerDesc make_ds4_moe_layer_desc(const DeepSeek4Layer & L) {
    MoeLayerDesc desc;
    desc.ffn_gate_exps = L.ffn_gate_exps;
    desc.ffn_up_exps = L.ffn_up_exps;
    desc.ffn_down_exps = L.ffn_down_exps;
    desc.ffn_gate_up_exps = nullptr;
    desc.ffn_gate_shexp = L.ffn_gate_shexp;
    desc.ffn_up_shexp = L.ffn_up_shexp;
    desc.ffn_down_shexp = L.ffn_down_shexp;
    desc.ffn_gate_inp_shexp = nullptr;
    return desc;
}

static ggml_tensor * build_shared_ffn(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L, int projection_columns, bool cohort_hilo) {
    ggml_tensor * gate_sh = ds4_mul_mat_columns(ctx, L.ffn_gate_shexp, cur, projection_columns);
    ggml_tensor * up_sh = ds4_mul_mat_columns(ctx, L.ffn_up_shexp, cur, projection_columns);
    ggml_tensor * mid_sh = build_clamped_swiglu(ctx, gate_sh, up_sh, w.swiglu_clamp_exp);
    if (auto *wide = ds4_try_cohort_hilo(ctx, w, L.ffn_down_shexp, mid_sh, GGML_DS41_MXFP8_HILO_SHARED_DOWN, cohort_hilo)) return wide;
    return ds4_mul_mat_columns(ctx, L.ffn_down_shexp, mid_sh, projection_columns);
}

// Cluster shared-expert sharding: build only the intermediate range
// [ff_begin, ff_begin + ff_count) of the shared expert. The result is a
// partial sum of the shared expert over that range, because the down
// projection contracts over the intermediate axis, so the caller adds it to
// the routed partial before the all-reduce and the reduction sums both in one
// message.
//
// gate and up are sliced by output row, a contiguous view. When the range
// falls on whole quant blocks of `down`, `down` is taken as a column view (row
// stride unchanged) so only the slice's weights are read. Otherwise (the
// drafter's shared expert) the intermediate is zero-padded back to full width
// and the whole `down` is applied; the zeros contribute nothing.
static ggml_tensor * build_shared_ffn_slice(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int ff_begin,
        int ff_count) {
    if (ff_count <= 0 || !L.ffn_gate_shexp || !L.ffn_up_shexp || !L.ffn_down_shexp) {
        return build_shared_ffn(ctx, cur, w, L);
    }
    const int64_t n_ff = L.ffn_gate_shexp->ne[1];
    if (ff_begin < 0 || (int64_t) ff_begin + ff_count > n_ff) {
        return build_shared_ffn(ctx, cur, w, L);
    }
    auto row_slice = [&](ggml_tensor * t) {
        return ggml_view_2d(ctx, t, t->ne[0], (int64_t) ff_count, t->nb[1],
                            (size_t) ff_begin * t->nb[1]);
    };
    ggml_tensor * gate_sh = ggml_mul_mat(ctx, row_slice(L.ffn_gate_shexp), cur);
    ggml_tensor * up_sh   = ggml_mul_mat(ctx, row_slice(L.ffn_up_shexp), cur);
    ggml_tensor * mid_sh  = build_clamped_swiglu(ctx, gate_sh, up_sh, w.swiglu_clamp_exp);
    if ((int64_t) ff_count == n_ff) {
        // The layer holds only this slice (a sliced load).
        return ggml_mul_mat(ctx, L.ffn_down_shexp, mid_sh);
    }
    const int64_t blck = ggml_blck_size(L.ffn_down_shexp->type);
    if (ff_begin % blck == 0 && ff_count % blck == 0) {
        // On the RDNA4 Q8_0 matvec the slice's blocks keep the lanes they take
        // in the whole rows, so the product equals the whole rows times the
        // intermediate zero-padded outside the slice; other kernels sum the
        // slice in their own order.
        ggml_tensor * down = ggml_view_2d(ctx, L.ffn_down_shexp, ff_count, L.ffn_down_shexp->ne[1],
                                          L.ffn_down_shexp->nb[1],
                                          ggml_row_size(L.ffn_down_shexp->type, ff_begin));
        ggml_tensor * out = ggml_mul_mat(ctx, down, mid_sh);
        ggml_backend_cuda_mul_mat_whole_row_lanes(out);
        return out;
    }
    ggml_tensor * zeros = ggml_scale(ctx, mid_sh, 0.0f);
    ggml_tensor * padded = nullptr;
    for (int64_t off = 0; off < n_ff; off += ff_count) {
        ggml_tensor * piece = (off == (int64_t) ff_begin) ? mid_sh : zeros;
        padded = padded ? ggml_concat(ctx, padded, piece, 0) : piece;
    }
    return ggml_mul_mat(ctx, L.ffn_down_shexp, padded);
}

bool init_deepseek4_streamed_expert_cache(
        const DeepSeek4Weights & w,
        const MoeHybridStorage & hybrid,
        const MoeExpertCacheOptions & opts,
        MoeStreamedExpertCache & cache,
        std::string * err) {
    std::vector<MoeLayerDesc> descs;
    descs.reserve((size_t) w.n_layer);
    for (int il = 0; il < w.n_layer; ++il) descs.push_back(make_ds4_moe_layer_desc(w.layers[(size_t) il]));
    return cache.init(make_ds4_moe_hybrid_config(w), descs, hybrid, opts, err);
}

// Layer-ahead prefetch of streamed experts. While layer L routes, the same
// FFN input is also routed with layer L+1's norm and router (selection bias
// and protected experts included); the streamed experts that prediction picks
// start loading while L computes (for a prefill batch, the union over its
// tokens). It only moves bytes early: L+1 still routes on its own hidden
// state.
// A layer's selection bias (exp_probs_b, router bias included) for host
// routing: the host copy taken at load, or a device read into scratch.
// nullptr when the layer has none.
static const float * ds4_selection_bias(const DeepSeek4Weights & w, int layer,
                                        std::vector<float> & scratch) {
    if (!w.selection_bias_host.empty()) {
        return w.selection_bias_host.data() + (size_t) layer * (size_t) w.n_expert;
    }
    const ggml_tensor * b = w.layers[(size_t) layer].ffn_exp_probs_b;
    if (!b) return nullptr;
    scratch.resize((size_t) w.n_expert);
    ggml_backend_tensor_get(b, scratch.data(), 0, sizeof(float) * scratch.size());
    return scratch.data();
}

struct Ds4NextLayerRoutes {
    int layer = -1;
    std::vector<int32_t> experts;
};

// Appends the next layer's router probabilities to a routing graph and
// returns them concatenated after the current layer's `probs`
// ([2 * n_expert, n_tokens]) so one readback serves both, or nullptr when
// there is nothing to prefetch for the next layer.
static ggml_tensor * build_ds4_next_layer_router(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * ffn_inp,
        ggml_tensor * probs,
        const DeepSeek4Weights & w,
        const MoeHybridStorage & hybrid,
        int layer) {
    const int next = layer + 1;
    if (next >= w.n_layer || next < w.n_hash_layer ||
        !hybrid.expert_cache || !hybrid.expert_cache->ready() ||
        (size_t) next >= hybrid.layers.size() || hybrid.layers[(size_t) next].n_streamed == 0) {
        return nullptr;
    }
    // The caller reads its own results back after these nodes run: keep the
    // allocator from reusing their buffers for the prediction.
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) ggml_set_output(ggml_graph_node(gf, i));
    const DeepSeek4Layer & N = w.layers[(size_t) next];
    ggml_tensor * normed = build_rms_norm(ctx, ffn_inp, N.ffn_norm, w.rms_eps);
    ggml_tensor * next_probs = ggml_sqrt(ctx, ggml_softplus(ctx, ggml_mul_mat(ctx, N.ffn_gate_inp, normed)));
    ggml_tensor * pair = ggml_concat(ctx, probs, next_probs, 0);
    ggml_set_output(pair);
    ggml_build_forward_expand(gf, pair);
    return pair;
}

static void ds4_select_routed_experts(const DeepSeek4Weights & w, int layer, const float * probs,
                                      const float * bias, int k, int32_t * out);

// Reads the pair built above: the current layer's probabilities into
// probs_host ([n_expert, n_tokens]), the next layer's selection into out (the
// union over the tokens, in first-route order). False without a pair.
static bool read_ds4_probs_and_next_routes(
        ggml_tensor * pair,
        const DeepSeek4Weights & w,
        int layer,
        int n_tokens,
        float * probs_host,
        Ds4NextLayerRoutes & out) {
    out = {};
    if (!pair) return false;
    const size_t n = (size_t) w.n_expert;
    std::vector<float> both(2 * n * (size_t) n_tokens);
    ggml_backend_tensor_get(pair, both.data(), 0, sizeof(float) * both.size());
    std::vector<float> scratch;
    out.layer = layer + 1;
    const float * bias = ds4_selection_bias(w, out.layer, scratch);
    const int k = ds4_effective_expert_count(w);
    std::vector<int32_t> token_routes((size_t) k);
    std::vector<uint8_t> seen(n, 0);
    for (int t = 0; t < n_tokens; ++t) {
        const float * column = both.data() + 2 * n * (size_t) t;
        std::memcpy(probs_host + n * (size_t) t, column, sizeof(float) * n);
        ds4_select_routed_experts(w, out.layer, column + n, bias, k, token_routes.data());
        for (int32_t e : token_routes) {
            if (e < 0 || (size_t) e >= n || seen[(size_t) e]) continue;
            seen[(size_t) e] = 1;
            out.experts.push_back(e);
        }
    }
    return true;
}

// Adds the routed experts that neither stack owns (an explicit ownership
// leaves them to the model file) to the owners' output. They are streamed
// through the same engine as a non-materialized cold stack.
static bool eval_ds4_streamed_experts(
        ggml_backend_t backend,
        const MoeHybridConfig & hybrid_cfg,
        const MoeLayerDesc & desc,
        const MoeHybridStorage * hybrid_owner,
        const MoeHybridLayerStorage & storage,
        MoeHybridStreamEngine * stream_engine,
        bool streaming_ready,
        int layer,
        int n_embd,
        int n_expert_used,
        const float * ffn_normed_host,
        const int32_t * selected_host,
        const float * weights_host,
        int n_tokens,
        const MoeHybridDeviceOutputs * device_outputs,
        std::vector<float> & ffn_out_host) {
    const size_t n_routes = (size_t) n_tokens * (size_t) n_expert_used;
    bool any = false;
    for (size_t i = 0; i < n_routes && !any; ++i) any = storage.is_streamed(selected_host[i]);
    if (!any) return true;
    if (!streaming_ready || !ffn_normed_host || device_outputs ||
        ffn_out_host.size() != (size_t) n_embd * (size_t) n_tokens) {
        std::fprintf(stderr,
                     "[deepseek4] layer %d routes to streamed experts, which need the host "
                     "activations and the stream engine\n", layer);
        return false;
    }
    std::string err;
    MoeStreamedExpertCache * cache = hybrid_owner->expert_cache;
    if (cache && cache->ready()) {
        if (!cache->eval(layer, desc, ffn_normed_host, selected_host, weights_host,
                         n_expert_used, n_tokens, ffn_out_host.data(), &err)) {
            std::fprintf(stderr, "[deepseek4] layer %d streamed expert eval failed: %s\n",
                         layer, err.c_str());
            return false;
        }
        return true;
    }
    std::vector<float> streamed_out;
    if (!eval_moe_cold_experts_streaming(
            *stream_engine, backend, hybrid_owner->mmap_data, hybrid_owner->mmap_size,
            hybrid_cfg, desc, hybrid_owner->layer_regions[(size_t) layer], storage,
            ffn_normed_host, selected_host, weights_host, n_tokens, streamed_out, &err)) {
        std::fprintf(stderr, "[deepseek4] layer %d streamed expert eval failed: %s\n",
                     layer, err.c_str());
        return false;
    }
    for (size_t i = 0; i < ffn_out_host.size(); ++i) ffn_out_host[i] += streamed_out[i];
    return true;
}

static bool eval_ds4_hybrid(
        ggml_backend_t backend,
        ggml_backend_t cpu_backend,
        const MoeHybridConfig & hybrid_cfg,
        const MoeLayerDesc & desc,
        MoeHybridStorage * hybrid_owner,
        MoeHybridLayerStorage & storage,
        MoeHybridStreamEngine * stream_engine,
        int layer,
        int n_embd,
        int n_expert_used,
        const float * ffn_normed_host,
        const int32_t * selected_host,
        const float * weights_host,
        int n_tokens,
        std::vector<float> & ffn_out_host,
        ggml_gallocr_t * hot_alloc,
        ggml_gallocr_t * cold_alloc,
        MoeExpertCompute * expert_compute,
        const MoeExpertLayer * expert_layer,
        DeepSeek4StepTelemetry * step_tel,
        ggml_tensor * ffn_normed_backend = nullptr,
        const MoeHybridDeviceOutputs * device_outputs = nullptr,
        const Ds4NextLayerRoutes * next_routes = nullptr) {
    const auto ffn_t0 = Ds4TimingClock::now();
    if (hybrid_owner) {
        hybrid_owner->count_routes(layer, selected_host, (size_t) n_tokens * (size_t) n_expert_used);
    }
    if (hybrid_owner && hybrid_owner->expert_cache && storage.n_streamed > 0) {
        // Start this layer's misses, then the next layer's predicted experts,
        // before the owners run so both loads overlap their compute.
        hybrid_owner->expert_cache->stage(layer, selected_host, n_tokens * n_expert_used);
    }
    if (hybrid_owner && hybrid_owner->expert_cache && next_routes && !next_routes->experts.empty()) {
        hybrid_owner->expert_cache->prefetch(next_routes->layer, next_routes->experts.data(),
                                             (int) next_routes->experts.size());
    }
    if (!stream_engine && hybrid_owner) stream_engine = hybrid_owner->stream_engine;
    const bool streaming_ready =
        hybrid_owner && stream_engine && stream_engine->is_ready() && hybrid_owner->has_mmap() &&
        layer >= 0 && layer < (int) hybrid_owner->layer_regions.size();
    if (!storage.cold_expert_ids.empty() &&
        !storage.down_cold && !storage.gate_up_cold &&
        !(expert_compute && expert_layer)) {
        if (!streaming_ready) {
            std::fprintf(stderr,
                         "[deepseek4] layer %d requires cold-expert streaming but it is unavailable\n",
                         layer);
            return false;
        }

        const LayerExpertRegions & regions = hybrid_owner->layer_regions[(size_t) layer];
        ffn_out_host.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
        std::vector<int32_t> hot_selected;
        std::vector<float> hot_weights;
        std::vector<float> hot_out;
        std::vector<float> cold_out;
        for (int ti = 0; ti < n_tokens; ++ti) {
            const float * token_inp = ffn_normed_host + (size_t)ti * (size_t)n_embd;
            const int32_t * token_selected = selected_host + (size_t)ti * (size_t)n_expert_used;
            const float * token_weights = weights_host + (size_t)ti * (size_t)n_expert_used;
            hot_selected.clear();
            hot_weights.clear();
            bool has_cold = false;
            for (int ei = 0; ei < n_expert_used; ++ei) {
                const int32_t gid = token_selected[ei];
                if (gid < 0 || gid >= (int32_t) storage.hot_local_by_global.size()) {
                    std::fprintf(stderr,
                                 "[deepseek4] layer %d selected expert id out of range: %d\n",
                                 layer, (int) gid);
                    return false;
                }
                if (storage.hot_local_by_global[(size_t)gid] >= 0) {
                    hot_selected.push_back(gid);
                    hot_weights.push_back(token_weights[ei]);
                } else {
                    has_cold = true;
                }
            }

            std::string err;
            MoeHybridFfnTelemetry single_tel;
            if (!eval_moe_hybrid_ffn_single(
                    backend, hybrid_cfg, desc, storage, cpu_backend,
                    token_inp,
                    hot_selected.empty() ? nullptr : hot_selected.data(),
                    hot_weights.empty() ? nullptr : hot_weights.data(),
                    (int) hot_selected.size(),
                    hot_out,
                    step_tel ? &single_tel : nullptr,
                    &err)) {
                std::fprintf(stderr,
                             "[deepseek4] layer %d hot/shared eval failed: %s\n",
                             layer, err.c_str());
                return false;
            }
            add_ffn_telemetry(step_tel, single_tel);

            cold_out.assign((size_t)n_embd, 0.0f);
            if (has_cold && hybrid_owner->expert_cache && hybrid_owner->expert_cache->ready()) {
                if (!hybrid_owner->expert_cache->eval(layer, desc, token_inp, token_selected,
                                                      token_weights, n_expert_used, 1,
                                                      cold_out.data(), &err)) {
                    std::fprintf(stderr,
                                 "[deepseek4] layer %d cold streaming eval failed: %s\n",
                                 layer, err.c_str());
                    return false;
                }
            } else if (has_cold) {
                if (!eval_moe_cold_experts_streaming(
                        *stream_engine, backend,
                        hybrid_owner->mmap_data, hybrid_owner->mmap_size,
                        hybrid_cfg, desc, regions, storage,
                        token_inp, token_selected, token_weights, 1,
                        cold_out, &err)) {
                    std::fprintf(stderr,
                                 "[deepseek4] layer %d cold streaming eval failed: %s\n",
                                 layer, err.c_str());
                    return false;
                }
            }

            float * dst = ffn_out_host.data() + (size_t)ti * (size_t)n_embd;
            for (int i = 0; i < n_embd; ++i) {
                dst[i] = hot_out[(size_t)i] + cold_out[(size_t)i];
            }
        }
        if (step_tel) step_tel->ffn_eval_us += ds4_elapsed_us(ffn_t0, Ds4TimingClock::now());
        return true;
    }

    MoeHybridFfnTelemetry ffn_tel;
    std::string batched_err;
    bool ffn_ok = eval_moe_hybrid_ffn_batched(
        backend, cpu_backend, hybrid_cfg, desc, storage,
        ffn_normed_host, selected_host, weights_host,
        n_tokens, ffn_out_host, &batched_err, hot_alloc, cold_alloc,
        expert_compute, expert_layer,
        step_tel ? &ffn_tel : nullptr,
        ffn_normed_backend, device_outputs);
    if (ffn_ok && storage.n_streamed > 0 &&
        !eval_ds4_streamed_experts(backend, hybrid_cfg, desc, hybrid_owner, storage, stream_engine,
                                   streaming_ready, layer, n_embd, n_expert_used, ffn_normed_host,
                                   selected_host, weights_host, n_tokens, device_outputs,
                                   ffn_out_host)) {
        return false;
    }
    if (ffn_ok) {
        if (step_tel) {
            step_tel->ffn_eval_us += ds4_elapsed_us(ffn_t0, Ds4TimingClock::now());
            add_ffn_telemetry(step_tel, ffn_tel);
        }
        return true;
    }

    if (expert_compute && expert_layer) {
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] remote expert evaluation failed at layer %d\n",
                     layer);
        return false;
    }
    if (ffn_normed_backend) {
        std::fprintf(stderr,
                     "[deepseek4] device-resident batched FFN failed at layer %d: "
                     "%s; refusing an unsafe host fallback\n",
                     layer, batched_err.empty() ? "unknown error" : batched_err.c_str());
        return false;
    }

    ffn_out_host.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    std::vector<float> single_out;
    for (int ti = 0; ti < n_tokens; ++ti) {
        MoeHybridFfnTelemetry single_tel;
        if (!eval_moe_hybrid_ffn_single(
                backend, hybrid_cfg, desc, storage, cpu_backend,
                ffn_normed_host + (size_t)ti * (size_t)n_embd,
                selected_host + (size_t)ti * (size_t)n_expert_used,
                weights_host + (size_t)ti * (size_t)n_expert_used,
                n_expert_used, single_out,
                step_tel ? &single_tel : nullptr)) {
            return false;
        }
        add_ffn_telemetry(step_tel, single_tel);
        std::memcpy(ffn_out_host.data() + (size_t)ti * (size_t)n_embd,
                    single_out.data(), sizeof(float) * (size_t)n_embd);
    }
    if (step_tel) step_tel->ffn_eval_us += ds4_elapsed_us(ffn_t0, Ds4TimingClock::now());
    return true;
}

// Host top-k routing of one token over `probs + bias` (the layer's selection
// bias, which includes any router delta loaded with the model). A token whose
// native top-k, the same selection without the delta, holds a protected
// expert keeps its native selection.
static void ds4_top_k_experts(const float * probs, const float * bias, const float * minus,
                              int n_expert, int k, int32_t * out) {
    auto score = [&](int e) {
        return probs[e] + (bias ? bias[e] : 0.0f) - (minus ? minus[e] : 0.0f);
    };
    std::fill(out, out + k, -1);
    for (int expert = 0; expert < n_expert; ++expert) {
        const float s = score(expert);
        for (int slot = 0; slot < k; ++slot) {
            if (out[slot] < 0 || s > score(out[slot])) {
                for (int move = k - 1; move > slot; --move) out[move] = out[move - 1];
                out[slot] = expert;
                break;
            }
        }
    }
}

static void ds4_select_routed_experts(const DeepSeek4Weights & w, int layer, const float * probs,
                                      const float * bias, int k, int32_t * out) {
    const size_t row = (size_t) layer * (size_t) w.n_expert;
    if (!w.protected_experts.empty() && !w.router_bias_delta.empty() && bias) {
        ds4_top_k_experts(probs, bias, w.router_bias_delta.data() + row, w.n_expert, k, out);
        for (int slot = 0; slot < k; ++slot) {
            if (out[slot] >= 0 && w.protected_experts[row + (size_t) out[slot]]) return;
        }
    }
    ds4_top_k_experts(probs, bias, nullptr, w.n_expert, k, out);
}

// `selection_bias`, when given, is a per-token [n_expert, n_tokens] input that
// replaces the layer's single selection bias. Image batches use it: image rows
// select with the image router bias, text rows keep their usual selection.
static Ds4MoeRouting build_moe_routing(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int n_tokens,
        ggml_tensor * selection_bias = nullptr, int projection_columns = 0) {
    Ds4MoeRouting out;
    auto track = [&](ggml_tensor * tensor) {
        if (tensor) out.nodes.push_back(tensor);
        return tensor;
    };
    ggml_tensor * logits = track(ds4_mul_mat_columns(ctx, L.ffn_gate_inp, cur, projection_columns));

    static const bool fuse_router = ds4_env_flag("LUCE_DS4_FUSE_ROUTER");
    const int k_fused = ds4_effective_expert_count(w);
    if (fuse_router && !selection_bias && n_tokens <= 64 && L.ffn_exp_probs_b &&
        L.ffn_exp_probs_b->type == GGML_TYPE_F32 && w.n_expert <= 1024 && k_fused <= 32 &&
        logits->type == GGML_TYPE_F32 && ggml_is_contiguous(logits)) {
        const bool protect = L.native_selection_bias && L.protected_mask;
        out.selected = track(ggml_ds4_router_select(
            ctx, logits, L.ffn_exp_probs_b,
            protect ? L.native_selection_bias : nullptr,
            protect ? L.protected_mask : nullptr, k_fused));
        out.weights = track(ggml_ds4_router_weights(
            ctx, logits, out.selected, 6.103515625e-5f, w.expert_weight_scale));
        return out;
    }

    // DS4 routes with sqrt(softplus(logit)). Optional bias affects only the
    // top-k expert selection, while expert weights come from the unbiased
    // router probabilities and are normalized after selection.
    ggml_tensor * softplus = track(ggml_softplus(ctx, logits));
    ggml_tensor * probs = track(ggml_sqrt(ctx, softplus));
    ggml_tensor * selection = probs;
    if (selection_bias) {
        selection = track(ggml_add(ctx, selection, selection_bias));
    } else if (L.ffn_exp_probs_b) {
        selection = track(ggml_add(ctx, selection, L.ffn_exp_probs_b));
    }

    const int k_used = ds4_effective_expert_count(w);
    out.selected = track(ggml_top_k(ctx, selection, k_used));
    if (!selection_bias && L.native_selection_bias && L.protected_mask) {
        // As host routing: the native top-k wins when it holds a protected expert.
        ggml_tensor * native = track(ggml_top_k(
            ctx, track(ggml_add(ctx, probs, L.native_selection_bias)), k_used));
        out.selected = track(ggml_ds4_moe_protected_routes(
            ctx, out.selected, native, L.protected_mask));
    }
    ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, w.n_expert, n_tokens);
    out.weights = track(ggml_get_rows(ctx, probs_3d, out.selected));
    out.weights = ggml_reshape_2d(ctx, out.weights, k_used, n_tokens);

    ggml_tensor * w_sum = track(ggml_sum_rows(ctx, out.weights));
    w_sum = track(ggml_clamp(ctx, w_sum, 6.103515625e-5f, INFINITY));
    out.weights = track(ggml_div(ctx, out.weights, w_sum));
    if (w.expert_weight_scale != 1.0f) {
        out.weights = track(ggml_scale(ctx, out.weights, w.expert_weight_scale));
    }
    return out;
}

static ggml_tensor * build_moe_ffn(
        ggml_context * ctx,
        ggml_tensor * cur,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int layer_idx,
        int n_tokens,
        ggml_tensor * selection_bias,
        ggml_tensor * adaptive_rows, ggml_tensor * capture_journal,
        ggml_tensor ** capture_node,
        const luce::deepseek4::AdaptiveFfnGraphBindings *cohort_binding) {
    if (w.adaptive_runtime && (!L.adaptive_expert_pointers || !L.adaptive_expert_formats))
        throw std::logic_error("adaptive routed FFN requires resident expert bindings");
    auto captured=[&](ggml_tensor* result,ggml_tensor* ids,ggml_tensor* weights){
        if(capture_journal){
            if(!capture_node)throw std::logic_error("prefill capture requires graph completion root");
            *capture_node=ggml_ds41_prefill_capture(ctx,result,ggml_is_contiguous(cur)?cur:ggml_cont(ctx,cur),
                ggml_is_contiguous(ids)?ids:ggml_cont(ctx,ids),ggml_is_contiguous(weights)?weights:ggml_cont(ctx,weights),capture_journal,L.adaptive_expert_formats,w.n_expert);
        }
        return result;
    };

    if(capture_journal&&n_tokens<=5)throw std::logic_error("bulk prefill capture requires more than five rows");
    const int n_embd = w.n_embd;
    int n_used = w.n_expert_used;
    const int n_ff_exp = w.n_ff_exp;
    ggml_tensor * shared_out = build_shared_ffn(ctx, cur, w, L,cohort_binding?4:0,cohort_binding != nullptr);
    ggml_tensor * routed_out = nullptr;

    if (!selection_bias && layer_idx < w.n_hash_layer && L.ffn_gate_tid2eid) {
        routed_out = ggml_scale(ctx, cur, 0.0f);
    } else {
        Ds4MoeRouting routing = build_moe_routing(ctx, cur, w, L, n_tokens, selection_bias,cohort_binding?4:0);
        n_used = (int) routing.selected->ne[0];
        if (cohort_binding) return cohort_binding->build(ctx,cur,routing.selected,
            routing.weights,shared_out,n_ff_exp,w.swiglu_clamp_exp);
        if (n_tokens<=5 && L.adaptive_expert_pointers && L.adaptive_expert_formats) {
            return luce::deepseek4::AdaptiveFfnGraphBindings{
                L.adaptive_expert_pointers, L.adaptive_expert_formats,
                L.adaptive_expert_usage, adaptive_rows}.build(
                    ctx, cur, routing.selected, routing.weights, shared_out,
                    n_ff_exp, w.swiglu_clamp_exp);
        }
        if (n_tokens > 5 && L.adaptive_expert_pointers && L.adaptive_expert_formats) {
            return captured(ggml_ds41_bulk_ffn(ctx, cur, routing.selected, routing.weights,
                L.adaptive_expert_pointers, L.adaptive_expert_formats, shared_out,
                n_ff_exp, w.swiglu_clamp_exp), routing.selected, routing.weights);
        }
        ggml_tensor * cur_3d = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
        ggml_tensor * gate_e = ggml_mul_mat_id(ctx, L.ffn_gate_exps, cur_3d, routing.selected);
        ggml_tensor * up_e = ggml_mul_mat_id(ctx, L.ffn_up_exps, cur_3d, routing.selected);
        ggml_mul_mat_set_mixed_mmq(gate_e, w.mixed_mmq_policy);
        ggml_mul_mat_set_mixed_mmq(up_e, w.mixed_mmq_policy);

        gate_e = ggml_reshape_3d(ctx, gate_e, n_ff_exp, n_used, n_tokens);
        up_e = ggml_reshape_3d(ctx, up_e, n_ff_exp, n_used, n_tokens);
        ggml_tensor * mid_e = build_clamped_swiglu(ctx, gate_e, up_e, w.swiglu_clamp_exp);

        ggml_tensor * down_e = ggml_mul_mat_id(ctx, L.ffn_down_exps, mid_e, routing.selected);
        ggml_mul_mat_set_mixed_mmq(down_e, w.mixed_mmq_policy);
        down_e = ggml_reshape_3d(ctx, down_e, n_embd, n_used, n_tokens);

        if (ds4_moe_fused_combine_enabled()) {
            return captured(ggml_ds4_moe_fused_combine_shared(ctx, down_e, routing.weights, shared_out),routing.selected,routing.weights);
        } else {
            ggml_tensor * weights_3d = ggml_reshape_3d(ctx, routing.weights, 1, n_used, n_tokens);
            routed_out = ggml_mul(ctx, down_e, weights_3d);
            routed_out = ggml_cont(ctx, ggml_permute(ctx, routed_out, 1, 0, 2, 3));
            routed_out = ggml_sum_rows(ctx, routed_out);
            routed_out = ggml_reshape_2d(ctx, routed_out, n_embd, n_tokens);
            return captured(ggml_add(ctx, shared_out, routed_out),routing.selected,routing.weights);
        }
    }

    return ggml_add(ctx, shared_out, routed_out);
}

// ─── HC (Hierarchical Controller) Pre ───────────────────────────────────
// Mixes n_hc residual streams into a single working vector via Sinkhorn.

static ggml_tensor * build_hc_pre(
        ggml_context * ctx,
        ggml_tensor * hc_state,      // [n_hc * n_embd] persistent residual
        const DeepSeek4Weights & w,
        ggml_tensor * hc_fn,         // [n_hc * n_embd, hc_mix_dim]
        ggml_tensor * hc_scale,      // [3]
        ggml_tensor * hc_base,       // [n_hc]
        int n_tokens) {

    const int n_embd = w.n_embd;
    const int n_hc   = w.n_hc;
    (void)n_tokens;

    // RMSNorm over each HC stream independently
    ggml_tensor * flat = ggml_rms_norm(ctx, hc_state, w.hc_eps);

    // Mix projection: flat → [hc_mix_dim]
    // hc_mix_dim = 2*n_hc + n_hc*n_hc (pre weights + post gates + combine matrix)
    ggml_tensor * mix = ggml_mul_mat(ctx, hc_fn, flat);

    // Placeholder: return first HC stream as the working vector
    ggml_tensor * out = ggml_view_1d(ctx, hc_state, n_embd, 0);

    (void)mix; (void)hc_scale; (void)hc_base; (void)n_hc;
    return out;
}

// ─── CPU-side HC for hybrid path ────────────────────────────────────────
// HC involves Sinkhorn normalization (iterative, 4×4 matrix) which doesn't
// map well to ggml ops. For the hybrid path (per-layer graph execution),
// we implement HC entirely on CPU between layer graphs.

struct HcPreResult {
    std::vector<float> working;   // [n_embd] — input to sublayer
    float post[4];                // post gates
    float comb[16];               // combine matrix [4×4]
    float pre[4];                 // pre gates (V4.1 hands them to the next sub-block)
};

// Per-layer CPU-side HC weight cache (read from GPU once for CPU fallback and
// CUDA HC scalar parameters).
struct HcWeightsCpu {
    luce::deepseek4::HcFunctionWeights fn_data; // native [hc_dim * mix_dim] F16 or F32
    luce::deepseek4::SharedImmutableArray<float> scale_data; // [3]
    luce::deepseek4::SharedImmutableArray<float> base_data; // [2*n_hc + n_hc*n_hc]
    bool loaded = false;
};

struct HcLayerWeightsCpu {
    HcWeightsCpu attn;
    HcWeightsCpu ffn;
};
struct DeepSeek4SharedHcDeviceMirrors {
    ggml_backend_t backend=nullptr;
    uint64_t generation=0;
    ggml_context *ctx=nullptr;
    ggml_backend_buffer_t buf=nullptr;
    std::vector<ggml_tensor*> attn,ffn;
    ggml_tensor *output=nullptr;
    ~DeepSeek4SharedHcDeviceMirrors() {
        if(backend)ggml_backend_synchronize(backend);
        if(buf)quality_buffer_free(buf);
        if(ctx)quality_ggml_free(ctx);
    }
};
static std::vector<uint64_t> ds4_hc_source_key(ggml_tensor*fn,ggml_tensor*scale,ggml_tensor*base) {
    std::vector<uint64_t> key;
    for(auto*t:{fn,scale,base}) {
        if(!t)throw std::invalid_argument("immutable HC mirror source missing");
        key.push_back(reinterpret_cast<uintptr_t>(t));key.push_back(reinterpret_cast<uintptr_t>(t->data));
        key.push_back(reinterpret_cast<uintptr_t>(t->buffer));key.push_back(uint64_t(t->type));
        for(int i=0;i<GGML_MAX_DIMS;++i){key.push_back(uint64_t(t->ne[i]));key.push_back(uint64_t(t->nb[i]));}
    }
    return key;
}
static std::vector<uint64_t> ds4_hc_model_key(const DeepSeek4Weights&w) {
    std::vector<uint64_t> key{uint64_t(w.n_layer),uint64_t(w.n_embd),uint64_t(w.n_hc),uint64_t(w.hc_staggered_pre)};
    for(const auto&layer:w.layers)for(auto triple:{std::array<ggml_tensor*,3>{layer.hc_attn_fn,layer.hc_attn_scale,layer.hc_attn_base},
                  std::array<ggml_tensor*,3>{layer.hc_ffn_fn,layer.hc_ffn_scale,layer.hc_ffn_base}}) {
        if(!triple[0]||!triple[1]||!triple[2]){key.push_back(0);continue;}
        const auto part=ds4_hc_source_key(triple[0],triple[1],triple[2]);key.insert(key.end(),part.begin(),part.end());
    }
    if(w.output_hc_fn && w.output_hc_scale && w.output_hc_base){const auto part=ds4_hc_source_key(w.output_hc_fn,w.output_hc_scale,w.output_hc_base);key.insert(key.end(),part.begin(),part.end());}
    return key;
}
struct DeepSeek4SharedHcMirrors {
    const DeepSeek4Weights *owner;
    const ggml_context *context;
    uint64_t generation=luce::deepseek4::next_cache_allocation_generation();
    std::vector<uint64_t> source_key;
    std::mutex mutex;
    std::map<std::vector<uint64_t>,HcWeightsCpu> cpu;
    std::map<ggml_backend_t,std::shared_ptr<DeepSeek4SharedHcDeviceMirrors>> device;
    DeepSeek4SharedHcMirrors(const DeepSeek4Weights *w):owner(w),context(w->ctx),source_key(ds4_hc_model_key(*w)){}
};
static std::shared_ptr<DeepSeek4SharedHcMirrors> ds4_shared_hc(const DeepSeek4Weights&w) {
    auto shared=std::atomic_load(&w.shared_hc_mirrors);
    if(!shared) {
        auto created=std::make_shared<DeepSeek4SharedHcMirrors>(&w);
        std::atomic_compare_exchange_strong(&w.shared_hc_mirrors,&shared,created);
        if(!shared)shared=std::move(created);
    }
    if(shared->owner!=&w || shared->context!=w.ctx || !w.ctx || shared->source_key!=ds4_hc_model_key(w))
        throw std::runtime_error("immutable HC mirror source lifetime mismatch");
    return shared;
}



struct HashRoutingTableCpu {
    std::vector<int32_t> ids;  // legacy, [n_vocab, n_expert_used]
    luce::deepseek4::SharedImmutableArray<int32_t> pinned_ids;
    bool loaded=false;
    const int32_t*data()const{return pinned_ids.empty()?ids.data():pinned_ids.data();}
    size_t size()const{return pinned_ids.empty()?ids.size():pinned_ids.size();}
};
static void reset_hash_routing_tables_cpu(std::vector<HashRoutingTableCpu> &tables){
    for(auto &table:tables){quality_retire_host_vector(table.ids);table.pinned_ids.clear();table.loaded=false;}
    tables.clear();tables.shrink_to_fit();
}


static const int32_t * hash_routing_row(
        const HashRoutingTableCpu & table,
        int32_t token_id,
        int table_width) {
    if (!table.loaded || token_id < 0 || table_width <= 0) {
        return nullptr;
    }
    const size_t offset = (size_t) token_id * (size_t) table_width;
    if (offset > table.size() ||
        table.size() - offset < (size_t) table_width) {
        return nullptr;
    }
    return table.data() + offset;
}

static void cpu_rms_norm(float * out, const float * x, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale;
}

static float cpu_dot_f16_row_scalar(const uint16_t * row, const float * x, int cols) {
    float acc = 0.0f;
    for (int c = 0; c < cols; c++) {
        acc += ggml_fp16_to_fp32(row[c]) * x[c];
    }
    return acc;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool ds4_cpu_has_f16c() {
    static int supported = -1;
    if (supported < 0) {
        __builtin_cpu_init();
#if defined(__clang__) && __clang_major__ < 15
        // Clang 14 does not accept "f16c" in __builtin_cpu_supports().
        // AVX2-capable x86 CPUs also provide F16C.
        supported = __builtin_cpu_supports("avx2") ? 1 : 0;
#else
        supported = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) ? 1 : 0;
#endif
    }
    return supported == 1;
}

__attribute__((target("avx2,f16c")))
static float cpu_dot_f16_row_f16c(const uint16_t * row, const float * x, int cols) {
    float acc = 0.0f;
    int c = 0;
    alignas(32) float prod[8];
    for (; c + 7 < cols; c += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row + c));
        const __m256 wf = _mm256_cvtph_ps(h);
        const __m256 xf = _mm256_loadu_ps(x + c);
        _mm256_store_ps(prod, _mm256_mul_ps(wf, xf));
        acc += prod[0];
        acc += prod[1];
        acc += prod[2];
        acc += prod[3];
        acc += prod[4];
        acc += prod[5];
        acc += prod[6];
        acc += prod[7];
    }
    for (; c < cols; ++c) {
        acc += ggml_fp16_to_fp32(row[c]) * x[c];
    }
    return acc;
}
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,f16c")))
static void cpu_dot_f16_rows3_f16c(const uint16_t * r0, const uint16_t * r1, const uint16_t * r2,
                                   const float * x, int cols,
                                   float * o0, float * o1, float * o2) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    int c = 0;
    alignas(32) float p0[8], p1[8], p2[8];
    for (; c + 7 < cols; c += 8) {
        const __m256 xf = _mm256_loadu_ps(x + c);
        _mm256_store_ps(p0, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r0 + c))), xf));
        _mm256_store_ps(p1, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r1 + c))), xf));
        _mm256_store_ps(p2, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r2 + c))), xf));
        a0 += p0[0]; a1 += p1[0]; a2 += p2[0];
        a0 += p0[1]; a1 += p1[1]; a2 += p2[1];
        a0 += p0[2]; a1 += p1[2]; a2 += p2[2];
        a0 += p0[3]; a1 += p1[3]; a2 += p2[3];
        a0 += p0[4]; a1 += p1[4]; a2 += p2[4];
        a0 += p0[5]; a1 += p1[5]; a2 += p2[5];
        a0 += p0[6]; a1 += p1[6]; a2 += p2[6];
        a0 += p0[7]; a1 += p1[7]; a2 += p2[7];
    }
    for (; c < cols; ++c) {
        a0 += ggml_fp16_to_fp32(r0[c]) * x[c];
        a1 += ggml_fp16_to_fp32(r1[c]) * x[c];
        a2 += ggml_fp16_to_fp32(r2[c]) * x[c];
    }
    *o0 = a0; *o1 = a1; *o2 = a2;
}
#endif

static float cpu_dot_f16_row(const uint16_t * row, const float * x, int cols) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (ds4_cpu_has_f16c()) {
        return cpu_dot_f16_row_f16c(row, x, cols);
    }
#endif
    return cpu_dot_f16_row_scalar(row, x, cols);
}

static void cpu_matvec_f16_serial(float * out, const uint16_t * mat, const float * x, int rows, int cols) {
    // mat: [cols, rows] in row-major F16 (ggml layout: ne[0]=cols, ne[1]=rows)
    // out[r] = dot(mat_row_r, x) for r in [0, rows)
    for (int r = 0; r < rows; r++) {
        const uint16_t * row = mat + (size_t)r * cols;
        out[r] = cpu_dot_f16_row(row, x, cols);
    }
}

// Persistent worker pool for the decode-path HC fn matvec. Splitting rows
// across threads leaves each row's accumulation order untouched, so results
// are bit-identical to the serial path; only wall time changes. Decode issues
// ~86 of these 24x16384 matvecs per token, so workers spin briefly to catch
// adjacent jobs, then park on a condition variable while the server is idle.
using Ds4HcMatvecPool = BlockingRowPool;

static Ds4HcMatvecPool & ds4_hc_matvec_pool() {
    static Ds4HcMatvecPool pool;
    return pool;
}

static void cpu_matvec_f16_pooled(float * out, const uint16_t * mat, const float * x, int rows, int cols) {
    ds4_hc_matvec_pool().run_chunks(rows, [=](int begin, int end) {
        int row = begin;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (ds4_cpu_has_f16c()) {
            for (; row + 2 < end; row += 3) {
                cpu_dot_f16_rows3_f16c(
                    mat + (size_t) (row + 0) * cols,
                    mat + (size_t) (row + 1) * cols,
                    mat + (size_t) (row + 2) * cols,
                    x, cols, &out[row + 0], &out[row + 1], &out[row + 2]);
            }
        }
#endif
        for (; row < end; ++row) {
            out[row] = cpu_dot_f16_row(mat + (size_t) row * cols, x, cols);
        }
    });
}

static void cpu_hc_matvec(float *out, const luce::deepseek4::HcFunctionWeights &weights,
                          const float *input, int rows, int cols, bool serial) {
    if (weights.type() == GGML_TYPE_F16) {
        if (serial) cpu_matvec_f16_serial(out, weights.half_data(), input, rows, cols);
        else cpu_matvec_f16_pooled(out, weights.half_data(), input, rows, cols);
        return;
    }
    const auto compute = [&](int begin, int end) {
        for (int row = begin; row < end; ++row)
            out[row] = weights.dot_row(size_t(row), input, size_t(cols), cpu_dot_f16_row);
    };
    if (serial) compute(0, rows);
    else ds4_hc_matvec_pool().run_chunks(rows, compute);
}

// Token-level persistent-pool parallel-for: same splitting semantics as
// ds4_parallel_for_tokens but without per-call thread spawns (a multi-token
// step issues ~86 batched-HC calls, so spawn cost dominates at small n).
// Inner work must stay serial (serial_fn=true paths) - the pool is not
// reentrant.
static void ds4_pool_for_tokens(int n_tokens, const std::function<void(int,int)> & fn) {
    if (n_tokens <= 1) { fn(0, n_tokens); return; }
    static Ds4HcMatvecPool token_pool;
    token_pool.run_custom(n_tokens, [&fn](int t) { fn(t, t + 1); });
}

static void cpu_hc_sinkhorn(float * out, const float * mix, const float * scale,
                             const float * base, int n_hc, int iters, float eps) {
    const float pre_scale  = scale[0];
    const float post_scale = scale[1];
    const float comb_scale = scale[2];

    // Pre weights: sigmoid(mix[i] * pre_scale + base[i]) + eps
    for (int i = 0; i < n_hc; i++) {
        const float z = mix[i] * pre_scale + base[i];
        out[i] = 1.0f / (1.0f + expf(-z)) + eps;
    }
    // Post gates: 2 * sigmoid(mix[n_hc+i] * post_scale + base[n_hc+i])
    for (int i = 0; i < n_hc; i++) {
        const float z = mix[n_hc + i] * post_scale + base[n_hc + i];
        out[n_hc + i] = 2.0f / (1.0f + expf(-z));
    }

    // Combine matrix: Sinkhorn normalization on [n_hc × n_hc]
    float c[16];
    for (int dst = 0; dst < n_hc; dst++) {
        float row_max = -1e30f;
        for (int src = 0; src < n_hc; src++) {
            const int idx = src + dst * n_hc;
            const float v = mix[2 * n_hc + idx] * comb_scale + base[2 * n_hc + idx];
            c[idx] = v;
            if (v > row_max) row_max = v;
        }
        float row_sum = 0.0f;
        for (int src = 0; src < n_hc; src++) {
            const int idx = src + dst * n_hc;
            c[idx] = expf(c[idx] - row_max);
            row_sum += c[idx];
        }
        const float inv = 1.0f / row_sum;
        for (int src = 0; src < n_hc; src++) {
            c[src + dst * n_hc] = c[src + dst * n_hc] * inv + eps;
        }
    }
    // Column normalization
    for (int src = 0; src < n_hc; src++) {
        float sum = 0.0f;
        for (int dst = 0; dst < n_hc; dst++) sum += c[src + dst * n_hc];
        const float inv = 1.0f / (sum + eps);
        for (int dst = 0; dst < n_hc; dst++) c[src + dst * n_hc] *= inv;
    }
    // Additional Sinkhorn iterations
    for (int iter = 1; iter < iters; iter++) {
        for (int dst = 0; dst < n_hc; dst++) {
            float sum = 0.0f;
            for (int src = 0; src < n_hc; src++) sum += c[src + dst * n_hc];
            const float inv = 1.0f / (sum + eps);
            for (int src = 0; src < n_hc; src++) c[src + dst * n_hc] *= inv;
        }
        for (int src = 0; src < n_hc; src++) {
            float sum = 0.0f;
            for (int dst = 0; dst < n_hc; dst++) sum += c[src + dst * n_hc];
            const float inv = 1.0f / (sum + eps);
            for (int dst = 0; dst < n_hc; dst++) c[src + dst * n_hc] *= inv;
        }
    }
    for (int i = 0; i < n_hc * n_hc; i++) out[2 * n_hc + i] = c[i];
}

static void finish_hc_pre_from_mix_into(float * working,
                                        float * post,
                                        float * comb,
                                        const float * hc_state,
                                        const float * mix,
                                        const float * scale_data,
                                        const float * base_data,
                                        int n_embd,
                                        int n_hc,
                                        int sinkhorn_iters,
                                        float * pre_out = nullptr) {
    // Sinkhorn split
    float split[24];  // 2*4 + 4*4 = 24
    cpu_hc_sinkhorn(split, mix, scale_data, base_data, n_hc, sinkhorn_iters, 1.0e-6f);
    if (pre_out) memcpy(pre_out, split, (size_t) n_hc * sizeof(float));

    // Weighted sum: out[d] = Σ_h split[h] * hc_state[h*n_embd + d]
    for (int d = 0; d < n_embd; d++) {
        float acc = 0.0f;
        for (int h = 0; h < n_hc; h++) {
            acc += split[h] * hc_state[(size_t)h * n_embd + d];
        }
        working[d] = acc;
    }

    memcpy(post, split + n_hc, (size_t)n_hc * sizeof(float));
    memcpy(comb, split + 2 * n_hc, (size_t)n_hc * n_hc * sizeof(float));
}

static HcPreResult finish_hc_pre_from_mix(const float * hc_state,
                                          const float * mix,
                                          const float * scale_data,
                                          const float * base_data,
                                          int n_embd,
                                          int n_hc,
                                          int sinkhorn_iters) {
    HcPreResult result;
    result.working.resize(n_embd);
    finish_hc_pre_from_mix_into(result.working.data(), result.post, result.comb,
                                hc_state, mix, scale_data, base_data,
                                n_embd, n_hc, sinkhorn_iters, result.pre);
    return result;
}

static void cpu_hc_pre_into(float * working,
                            float * post,
                            float * comb,
                            const float * hc_state,
                            const luce::deepseek4::HcFunctionWeights &fn_data,
                            const float * scale_data,
                            const float * base_data,
                            int n_embd,
                            int n_hc,
                            int sinkhorn_iters,
                            float hc_eps,
                            float * flat,
                            float * mix,
                            bool serial_fn,
                            float * pre_out = nullptr) {
    const int hc_dim = n_hc * n_embd;
    const int mix_dim = 2 * n_hc + n_hc * n_hc;

    // RMSNorm over full HC state
    cpu_rms_norm(flat, hc_state, hc_dim, hc_eps);

    // Matmul: fn^T @ flat → mix[mix_dim]
    // fn retains its native F16/F32 encoding (ne[0]=hc_dim, ne[1]=mix_dim).
    cpu_hc_matvec(mix, fn_data, flat, mix_dim, hc_dim, serial_fn);
    finish_hc_pre_from_mix_into(working, post, comb, hc_state, mix,
                                scale_data, base_data,
                                n_embd, n_hc, sinkhorn_iters, pre_out);
}

static HcPreResult cpu_hc_pre(const float * hc_state, const luce::deepseek4::HcFunctionWeights &fn_data,
                               const float * scale_data, const float * base_data,
                               int n_embd, int n_hc, int sinkhorn_iters, float hc_eps) {
    HcPreResult result;
    result.working.resize(n_embd);
    std::vector<float> flat((size_t)n_hc * (size_t)n_embd);
    float mix[24];
    cpu_hc_pre_into(result.working.data(), result.post, result.comb,
                    hc_state, fn_data, scale_data, base_data,
                    n_embd, n_hc, sinkhorn_iters, hc_eps, flat.data(), mix, false,
                    result.pre);
    return result;
}

static bool ds4_hc_cuda_enabled() {
#if defined(LUCE_BACKEND_CUDA)
    return true;
#else
    return false;
#endif
}

static HcPreResult hc_pre_auto(const float * hc_state,
                               const HcWeightsCpu & weights,
                               ggml_tensor * fn_tensor,
                               int n_embd,
                               int n_hc,
                               int sinkhorn_iters,
                               float hc_eps) {
#if defined(LUCE_BACKEND_CUDA)
    if (ds4_hc_cuda_enabled() && fn_tensor && fn_tensor->type == GGML_TYPE_F16 && fn_tensor->data) {
        float mix[24];
        if (deepseek4_cuda_hc_pre_mix(hc_state, fn_tensor->data,
                                      n_embd, n_hc, hc_eps, mix)) {
            return finish_hc_pre_from_mix(hc_state, mix,
                                          weights.scale_data.data(),
                                          weights.base_data.data(),
                                          n_embd, n_hc, sinkhorn_iters);
        }
    }
#else
    (void)fn_tensor;
#endif
    return cpu_hc_pre(hc_state, weights.fn_data,
                      weights.scale_data.data(), weights.base_data.data(),
                      n_embd, n_hc, sinkhorn_iters, hc_eps);
}

static void hc_pre_auto_into(float * working,
                             float * post,
                             float * comb,
                             const float * hc_state,
                             const HcWeightsCpu & weights,
                             ggml_tensor * fn_tensor,
                             int n_embd,
                             int n_hc,
                             int sinkhorn_iters,
                             float hc_eps,
                             float * flat,
                             float * mix_scratch,
                             bool serial_fn,
                             float * pre_out = nullptr) {
#if defined(LUCE_BACKEND_CUDA)
    if (ds4_hc_cuda_enabled() && fn_tensor && fn_tensor->type == GGML_TYPE_F16 && fn_tensor->data) {
        float mix[24];
        if (deepseek4_cuda_hc_pre_mix(hc_state, fn_tensor->data,
                                      n_embd, n_hc, hc_eps, mix)) {
            finish_hc_pre_from_mix_into(working, post, comb, hc_state, mix,
                                        weights.scale_data.data(),
                                        weights.base_data.data(),
                                        n_embd, n_hc, sinkhorn_iters, pre_out);
            return;
        }
    }
#else
    (void)fn_tensor;
#endif
    cpu_hc_pre_into(working, post, comb,
                    hc_state, weights.fn_data,
                    weights.scale_data.data(), weights.base_data.data(),
                    n_embd, n_hc, sinkhorn_iters, hc_eps, flat, mix_scratch, serial_fn,
                    pre_out);
}

// Batches up to this size compute the HC pre-mix token by token.
constexpr int kHcPreSequentialTokens = 8;

static void hc_pre_batch(std::vector<float> & working,
                         std::vector<float> & post,
                         std::vector<float> & comb,
                         const float * hc_state,
                         const HcWeightsCpu & weights,
                         ggml_tensor * fn_tensor,
                         int n_tokens,
                         int n_embd,
                         int n_hc,
                         int sinkhorn_iters,
                         float hc_eps,
                         std::vector<float> * pre = nullptr) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    working.resize((size_t)n_tokens * (size_t)n_embd);
    post.resize((size_t)n_tokens * (size_t)n_hc);
    comb.resize((size_t)n_tokens * (size_t)n_hc * (size_t)n_hc);
    if (pre) pre->resize((size_t)n_tokens * (size_t)n_hc);

    // A few tokens (a speculative verify batch) compute their mixes in one
    // pass, on the device when single-token decode uses it (one round trip
    // for the batch) or as one row-parallel host job; larger batches spread
    // tokens over the pool instead. Every token's mix is computed exactly as
    // single-token decode computes it.
    const bool token_parallel = n_tokens > kHcPreSequentialTokens;
    if (!token_parallel && n_tokens > 1) {
        const int mix_dim = 2 * n_hc + n_hc * n_hc;
        std::vector<float> mix((size_t) mix_dim * (size_t) n_tokens);
        bool device_mix = false;
#if defined(LUCE_BACKEND_CUDA)
        device_mix = ds4_hc_cuda_enabled() && fn_tensor && fn_tensor->type == GGML_TYPE_F16 && fn_tensor->data &&
            deepseek4_cuda_hc_pre_mix_batch(hc_state, n_tokens, fn_tensor->data,
                                            n_embd, n_hc, hc_eps, mix.data());
#endif
        if (!device_mix) {
            std::vector<float> flat(hc_dim * (size_t) n_tokens);
            for (int t = 0; t < n_tokens; ++t) {
                cpu_rms_norm(flat.data() + (size_t) t * hc_dim, hc_state + (size_t) t * hc_dim,
                             (int) hc_dim, hc_eps);
            }
            ds4_hc_matvec_pool().run_chunks(n_tokens * mix_dim, [&](int begin, int end) {
                for (int r = begin; r < end; ++r) {
                    const int t = r / mix_dim;
                    const int row = r % mix_dim;
                    mix[(size_t) r] = weights.fn_data.dot_row(size_t(row),
                        flat.data() + (size_t)t * hc_dim, hc_dim, cpu_dot_f16_row);
                }
            });
        }
        for (int t = 0; t < n_tokens; ++t) {
            finish_hc_pre_from_mix_into(working.data() + (size_t) t * n_embd,
                                        post.data() + (size_t) t * n_hc,
                                        comb.data() + (size_t) t * n_hc * (size_t) n_hc,
                                        hc_state + (size_t) t * hc_dim,
                                        mix.data() + (size_t) t * mix_dim,
                                        weights.scale_data.data(), weights.base_data.data(),
                                        n_embd, n_hc, sinkhorn_iters,
                                        pre ? pre->data() + (size_t) t * n_hc : nullptr);
        }
        return;
    }
    auto run_tokens = [&](int t0, int t1) {
        std::vector<float> flat(hc_dim);
        float mix[24];
        for (int t = t0; t < t1; ++t) {
            hc_pre_auto_into(working.data() + (size_t)t * n_embd,
                             post.data() + (size_t)t * n_hc,
                             comb.data() + (size_t)t * n_hc * (size_t)n_hc,
                             hc_state + (size_t)t * hc_dim,
                             weights,
                             fn_tensor,
                             n_embd,
                             n_hc,
                             sinkhorn_iters,
                             hc_eps,
                             flat.data(),
                             mix,
                             /*serial_fn=*/token_parallel,
                             pre ? pre->data() + (size_t)t * n_hc : nullptr);
        }
    };
    if (token_parallel) {
        ds4_pool_for_tokens(n_tokens, run_tokens);
    } else {
        run_tokens(0, n_tokens);
    }
}

static void cpu_hc_post(float * out_hc, const float * block_out,
                         const float * residual_hc, const float * post,
                         const float * comb, int n_embd, int n_hc) {
    for (int dst = 0; dst < n_hc; dst++) {
        for (int d = 0; d < n_embd; d++) {
            float acc = block_out[d] * post[dst];
            for (int src = 0; src < n_hc; src++) {
                acc += comb[dst + src * n_hc] * residual_hc[(size_t)src * n_embd + d];
            }
            out_hc[(size_t)dst * n_embd + d] = acc;
        }
    }
}

// V4.1 staggers the hyper-connection pre-mix (model.py Block.forward): a
// sub-block's input is collapsed with the previous sub-block's `pre`
// coefficients (one-hot copy 0 before the first layer), its own `pre` feeds
// the next sub-block, and the head collapses with the last FFN's `pre`. V4
// collapses every sub-block with its own coefficients (and has output_hc_*).
static void ds4_hc_collapse(float * out, const float * hc_state, const float * pre,
                             int n_embd, int n_hc) {
    for (int d = 0; d < n_embd; ++d) {
        float acc = 0.0f;
        for (int h = 0; h < n_hc; ++h) acc += pre[h] * hc_state[(size_t) h * n_embd + d];
        out[d] = acc;
    }
}

static void hc_post_batch(std::vector<float> & out_hc,
                          const float * block_out,
                          const float * residual_hc,
                          const float * post,
                          const float * comb,
                          int n_tokens,
                          int n_embd,
                          int n_hc) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    out_hc.resize((size_t)n_tokens * hc_dim);
    if (n_tokens == 1) {
        // Decode: split the n_hc independent destination streams across the
        // persistent pool. Per-element accumulation order is unchanged, so
        // the result is bit-identical to the serial loop.
        struct Ctx { const float * block; const float * res; const float * post; const float * comb; float * out; int n_embd; int n_hc; };
        Ctx c{block_out, residual_hc, post, comb, out_hc.data(), n_embd, n_hc};
        ds4_hc_matvec_pool().run_custom(n_hc, [&c](int h) {
            for (int d = 0; d < c.n_embd; ++d) {
                float acc = c.block[d] * c.post[h];
                for (int src = 0; src < c.n_hc; ++src) {
                    acc += c.comb[h + src * c.n_hc] * c.res[(size_t)src * c.n_embd + d];
                }
                c.out[(size_t)h * c.n_embd + d] = acc;
            }
        });
        return;
    }
    ds4_pool_for_tokens(n_tokens, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            cpu_hc_post(out_hc.data() + (size_t)t * hc_dim,
                        block_out + (size_t)t * n_embd,
                        residual_hc + (size_t)t * hc_dim,
                        post + (size_t)t * n_hc,
                        comb + (size_t)t * n_hc * (size_t)n_hc,
                        n_embd,
                        n_hc);
        }
    });
}

static void hc_output_batch(std::vector<float> & final_embd,
                            const float * hc_state,
                            const HcWeightsCpu & weights,
                            int n_tokens,
                            int n_embd,
                            int n_hc,
                            float hc_eps) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    final_embd.resize((size_t)n_tokens * (size_t)n_embd);
    ds4_pool_for_tokens(n_tokens, [&](int t0, int t1) {
        std::vector<float> flat(hc_dim);
        std::vector<float> pre((size_t)n_hc);
        std::vector<float> hc_weights((size_t)n_hc);
        for (int t = t0; t < t1; ++t) {
            const float * token_hc = hc_state + (size_t)t * hc_dim;
            float * out = final_embd.data() + (size_t)t * n_embd;
            cpu_rms_norm(flat.data(), token_hc, (int)hc_dim, hc_eps);
            cpu_hc_matvec(pre.data(), weights.fn_data, flat.data(), n_hc, (int)hc_dim, true);
            for (int i = 0; i < n_hc; ++i) {
                const float z = pre[(size_t)i] * weights.scale_data[0] +
                                weights.base_data[(size_t)i];
                hc_weights[(size_t)i] = 1.0f / (1.0f + expf(-z)) + 1.0e-6f;
            }
            for (int d = 0; d < n_embd; ++d) {
                float acc = 0.0f;
                for (int h = 0; h < n_hc; ++h) {
                    acc += hc_weights[(size_t)h] * token_hc[(size_t)h * n_embd + d];
                }
                out[(size_t)d] = acc;
            }
        }
    });
}

static bool load_tensor_to_f32_cpu(std::vector<float> & dst, ggml_tensor * t) {
    if (!t) return false;

    const size_t elems = ggml_nelements(t);
    dst.resize(elems);
    if (elems == 0) return true;

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
        return true;
    }

    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float || t->ne[0] <= 0) return false;

    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());

    const int64_t cols = t->ne[0];
    const int64_t rows = (int64_t)elems / cols;
    const size_t row_bytes = ggml_row_size(t->type, cols);
    for (int64_t r = 0; r < rows; ++r) {
        tr->to_float(raw.data() + (size_t)r * row_bytes,
                     dst.data() + (size_t)r * (size_t)cols,
                     cols);
    }
    return true;
}

static bool load_tensor_to_f16_cpu(std::vector<uint16_t> & dst, ggml_tensor * t) {
    if (!t) return false;

    const size_t elems = ggml_nelements(t);
    dst.resize(elems);
    if (elems == 0) return true;

    if (t->type == GGML_TYPE_F16) {
        ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
        return true;
    }

    std::vector<float> f32;
    if (!load_tensor_to_f32_cpu(f32, t)) return false;
    ggml_fp32_to_fp16_row(f32.data(), reinterpret_cast<ggml_fp16_t *>(dst.data()), (int64_t)elems);
    return true;
}

static bool load_hc_weights_cpu(HcWeightsCpu & dst, ggml_tensor * fn,
                                ggml_tensor * scale, ggml_tensor * base,
                                const DeepSeek4Weights &w,ggml_backend_t backend=nullptr) {
    const auto shared=ds4_shared_hc(w);
    const auto key=ds4_hc_source_key(fn,scale,base);
    std::lock_guard<std::mutex> lock(shared->mutex);
    auto found=shared->cpu.find(key);
    if(found!=shared->cpu.end()){
        if(w.adaptive_runtime&&(!found->second.fn_data.admitted()||!found->second.scale_data.admitted()||!found->second.base_data.admitted()))
            throw std::runtime_error("adaptive HC mirror cannot reuse unadmitted startup allocation");
        dst=found->second;return true;
    }
    if(w.adaptive_runtime) {
        // Qualified source codecs already match their immutable CPU mirrors.
        // Read directly into admitted locked pages, without pageable copies.
        if(!fn||!scale||!base||(fn->type!=GGML_TYPE_F16 && fn->type!=GGML_TYPE_F32)||scale->type!=GGML_TYPE_F32||base->type!=GGML_TYPE_F32)
            throw std::runtime_error("adaptive HC source codec requires a separately bounded conversion path");
        auto pool=w.adaptive_runtime->owner_metadata_pool();HcWeightsCpu value;
        auto reserve=[&](ggml_tensor*t){const size_t page=size_t(::sysconf(_SC_PAGESIZE));const size_t bytes=(ggml_nbytes(t)+page-1)/page*page;auto r=ggml_backend_cuda_reserve_workspace(backend,bytes,ggml_cuda_workspace_kind::HostPhysical);if(!r)throw std::runtime_error("adaptive HC direct read lacks physical admission");return r;};
        auto fill=[&](ggml_tensor*t){return [t](auto*dst,size_t count){ggml_backend_tensor_get(t,dst,0,count*sizeof(*dst));};};
        value.fn_data=decltype(value.fn_data)::allocate_and_fill(fn->type,ggml_nelements(fn),reserve(fn),pool,
            [fn](void *destination,size_t bytes){ggml_backend_tensor_get(fn,destination,0,bytes);});
        value.scale_data=decltype(value.scale_data)::allocate_and_fill(ggml_nelements(scale),reserve(scale),pool,fill(scale));
        value.base_data=decltype(value.base_data)::allocate_and_fill(ggml_nelements(base),reserve(base),pool,fill(base));value.loaded=true;
        auto inserted=shared->cpu.emplace(key,std::move(value));dst=inserted.first->second;return true;
    }
    std::vector<uint16_t> half;std::vector<float>full,s,b;
    if(fn->type==GGML_TYPE_F32){if(!load_tensor_to_f32_cpu(full,fn))return false;}
    else if(!load_tensor_to_f16_cpu(half,fn))return false;
    if(!load_tensor_to_f32_cpu(s,scale)||!load_tensor_to_f32_cpu(b,base))return false;
    HcWeightsCpu value;
    auto admit=[&](size_t bytes){
        const size_t page=size_t(::sysconf(_SC_PAGESIZE));
        bytes=(bytes+page-1)/page*page;
        auto ticket=ggml_backend_cuda_reserve_workspace(backend,bytes,ggml_cuda_workspace_kind::HostPhysical);
        if(w.adaptive_runtime&&!ticket)throw std::runtime_error("adaptive immutable HC mirror requires physical admission");
        return ticket;
    };
    const auto metadata=w.adaptive_runtime?w.adaptive_runtime->owner_metadata_pool():nullptr;
    if(fn->type==GGML_TYPE_F32)
        value.fn_data=luce::deepseek4::HcFunctionWeights(luce::deepseek4::SharedImmutableArray<float>(
            full.data(),full.size(),admit(full.size()*sizeof(float)),metadata));
    else
        value.fn_data=luce::deepseek4::HcFunctionWeights(luce::deepseek4::SharedImmutableArray<uint16_t>(
            half.data(),half.size(),admit(half.size()*sizeof(uint16_t)),metadata));
    value.scale_data={s.data(),s.size(),admit(s.size()*sizeof(float)),metadata};
    value.base_data={b.data(),b.size(),admit(b.size()*sizeof(float)),metadata};value.loaded=true;
    auto inserted=shared->cpu.emplace(key,std::move(value));dst=inserted.first->second;
    return true;
}

static void reset_hc_weights_cpu(HcWeightsCpu & w) {
    w.fn_data.clear();
    w.scale_data.clear();
    w.base_data.clear();
    w.loaded = false;
}

static void reset_hc_layer_weights_cpu(std::vector<HcLayerWeightsCpu> & weights) {
    for (HcLayerWeightsCpu & layer : weights) {
        reset_hc_weights_cpu(layer.attn);
        reset_hc_weights_cpu(layer.ffn);
    }
    weights.clear();
}

struct DeepSeek4HybridRuntime {
    const ggml_context * owner_ctx = nullptr;
    std::vector<HcLayerWeightsCpu> hc_layer_weights;
    HcWeightsCpu hc_output_weights;
    std::vector<HashRoutingTableCpu> hash_routing_tables;
    DeepSeek4EngramApplyRunner engram_apply;
    Ds4IndexSelectionStore index_selection;

    void destroy() {
        reset_hc_layer_weights_cpu(hc_layer_weights);
        reset_hc_weights_cpu(hc_output_weights);
        reset_hash_routing_tables_cpu(hash_routing_tables);
        engram_apply.release();
        index_selection.free();
        owner_ctx = nullptr;
    }
};

static thread_local DeepSeek4HybridRuntime ds4_hybrid_runtime;

static const void * hc_fn_device_ptr(const HcWeightsCpu &, ggml_tensor * fn) {
    if (!fn) return nullptr;
    if (fn->type == GGML_TYPE_F16) return fn->data;
    return nullptr;
}

static bool load_hash_routing_cpu(HashRoutingTableCpu & dst,ggml_tensor *table,
                                  const DeepSeek4Weights&w,ggml_backend_t backend) {
    if(dst.loaded) {
        if(w.adaptive_runtime&&!dst.pinned_ids.admitted())
            throw std::runtime_error("adaptive hash lookup cannot reuse pageable source cache");
        return true;
    }
    if(!table)return false;
    if(w.adaptive_runtime) {
        if(table->type!=GGML_TYPE_I32)throw std::runtime_error("hash routing source must be nativeI32");
        auto ticket=ggml_backend_cuda_reserve_workspace(backend,AdmittedHostPayload::page_charge(ggml_nbytes(table)),ggml_cuda_workspace_kind::HostPhysical);
        if(!ticket)throw std::runtime_error("hash routing source cache lacks physical admission");
        dst.pinned_ids=luce::deepseek4::SharedImmutableArray<int32_t>::allocate_and_fill(ggml_nelements(table),
            std::move(ticket),w.adaptive_runtime->owner_metadata_pool(),
            [table](int32_t*destination,size_t count){ggml_backend_tensor_get(table,destination,0,count*sizeof(int32_t));});
        dst.loaded=true;return true;
    }
    if (!sequence_quality_host_capacity(&dst.ids, size_t(ggml_nelements(table)) * sizeof(int32_t))) return false;
    dst.ids.resize(ggml_nelements(table));
    ggml_backend_tensor_get(table, dst.ids.data(), 0, ggml_nbytes(table));
    dst.loaded = true;
    return true;
}

static bool deepseek4_step_hybrid(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        MoeHybridStorage & moe_hybrid,
        const float * embed,
        int n_tokens,
        int kv_start,
        std::vector<float> & out_logits,
        const int32_t * token_ids,
        MoeHybridStreamEngine * stream_engine,
        DeepSeek4StepTelemetry * telemetry,
        MoeHybridRoutingStats * routing_stats,
        MoeExpertComputeRuntime * expert_runtime,
        bool need_logits = true) {
    const auto step_t0 = Ds4TimingClock::now();
    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int hc_dim = n_hc * n_embd;
    ggml_backend_t cpu_backend = moe_hybrid.cpu_backend;
    ggml_gallocr_t hot_alloc = nullptr;
    ggml_gallocr_t cold_alloc = nullptr;

    // HC state: 4 streams, each n_embd. Initialize to copies of embedding.
    // For n_tokens=1 (decode), embed is [n_embd].
    std::vector<float> hc_state((size_t)hc_dim * (size_t)n_tokens);
    for (int t = 0; t < n_tokens; t++) {
        for (int h = 0; h < n_hc; h++) {
            memcpy(hc_state.data() + (size_t)t * hc_dim + (size_t)h * n_embd,
                   embed + (size_t)t * n_embd, (size_t)n_embd * sizeof(float));
        }
    }

    // Cache host mirrors by model ownership so unload/reload cannot reuse
    // tensor data from a previous model context.
    DeepSeek4HybridRuntime & runtime = ds4_hybrid_runtime;
    if (runtime.owner_ctx != w.ctx ||
        runtime.hc_layer_weights.size() != (size_t) w.n_layer) {
        runtime.destroy();
        runtime.owner_ctx = w.ctx;
    }
    auto & hc_layer_weights = runtime.hc_layer_weights;
    auto & hc_output_weights = runtime.hc_output_weights;
    auto & hash_routing_tables = runtime.hash_routing_tables;
    if (hc_layer_weights.empty()) {
        hc_layer_weights.resize((size_t)w.n_layer);
        hash_routing_tables.resize((size_t)w.n_layer);
        for (int il = 0; il < w.n_layer; il++) {
            const DeepSeek4Layer & L = w.layers[(size_t)il];
            load_hc_weights_cpu(hc_layer_weights[il].attn, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, w,backend);
            load_hc_weights_cpu(hc_layer_weights[il].ffn, L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, w,backend);
            if (il < w.n_hash_layer && L.ffn_gate_tid2eid) {
                load_hash_routing_cpu(hash_routing_tables[(size_t)il],L.ffn_gate_tid2eid,w,backend);
            }
        }
        load_hc_weights_cpu(hc_output_weights, w.output_hc_fn, w.output_hc_scale, w.output_hc_base, w,backend);
    }
    // Staggered pre-mix (see ds4_hc_collapse): the previous sub-block's
    // coefficients, one-hot copy 0 before the first layer.
    const bool staggered_pre = w.hc_staggered_pre;
    float prev_pre[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (staggered_pre && (n_hc > 4 || n_tokens != 1)) {
        std::fprintf(stderr, "[deepseek4] staggered hyper-connection step needs n_hc <= 4 and one token (got %d, %d)\n",
                     n_hc, n_tokens);
        return false;
    }
    std::vector<float> engram_keys;
    if (!ds4_engram_read_keys(w, cache.engram_tokens, token_ids, kv_start, n_tokens,
                              engram_keys, telemetry) ||
        !runtime.index_selection.ensure(backend, w, n_tokens)) {
        return false;
    }

    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        DeepSeek4LayerCache & lc = cache.layers[(size_t) il];
        DeepSeek4LayerCache & comp_lc = ds4_comp_cache(cache, w, il);
        const HcLayerWeightsCpu & hc_lw = hc_layer_weights[(size_t)il];
        if (!ds4_engram_apply_host(backend, w, il, engram_keys, hc_state.data(), n_tokens,
                                   runtime.engram_apply, telemetry)) {
            return false;
        }

        // ── HC pre (attention) ──────────────────────────────────────
        // For decode (n_tokens=1): compute working vector from HC state
        const auto hc_pre_attn_t0 = Ds4TimingClock::now();
        std::vector<float> cur((size_t)n_embd * (size_t)n_tokens);
        HcPreResult hc_attn_result;
        if (hc_lw.attn.loaded && n_tokens == 1) {
            hc_attn_result = hc_pre_auto(hc_state.data(), hc_lw.attn, L.hc_attn_fn,
                                         n_embd, n_hc, w.n_hc_sinkhorn_iter, w.hc_eps);
            if (staggered_pre) {
                ds4_hc_collapse(cur.data(), hc_state.data(), prev_pre, n_embd, n_hc);
                memcpy(prev_pre, hc_attn_result.pre, (size_t) n_hc * sizeof(float));
            } else {
                memcpy(cur.data(), hc_attn_result.working.data(), (size_t)n_embd * sizeof(float));
            }
        } else {
            // Fallback: use first HC stream
            memcpy(cur.data(), hc_state.data(), (size_t)n_embd * (size_t)n_tokens * sizeof(float));
        }
        if (telemetry) telemetry->hc_pre_attn_us += ds4_elapsed_us(hc_pre_attn_t0, Ds4TimingClock::now());

        // ── Build attention graph ───────────────────────────────────
        const auto attn_build_t0 = Ds4TimingClock::now();
        const size_t ctx_size = 48 * 1024 * 1024;
        ggml_init_params params{};
        params.mem_size = ctx_size;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ggml_context * ctx = quality_ggml_init(params);
        if (!ctx) {
            if (hot_alloc) quality_gallocr_free(hot_alloc);
            if (cold_alloc) quality_gallocr_free(cold_alloc);
            return false;
        }

        ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp);
        std::vector<DeepSeek4I32InputBinding> i32_inputs;
        std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
        std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
        ggml_cgraph * gf = ggml_new_graph(ctx);

        ggml_tensor * normed = build_rms_norm(ctx, inp, L.attn_norm, w.rms_eps);
        ggml_tensor * store_view = runtime.index_selection.view(ctx, 0, n_tokens);
        ggml_tensor * index_selection = store_view;
        ggml_tensor * attn_out = build_mla_attention(ctx, gf, normed, w, L, lc, comp_lc, il,
                                                     kv_start, n_tokens, nullptr,
                                                     i32_inputs, i32_array_inputs,
                                                     i64_array_inputs, nullptr,
                                                     DeepSeek4AttentionImpl::Explicit, nullptr, {},
                                                     &index_selection);
        ds4_publish_index_selection(ctx, gf, w, il, store_view, index_selection);
        // Output just attn_out (HC post handles the residual mixing)
        ggml_build_forward_expand(gf, attn_out);
        ggml_gallocr_t attn_alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
        if (!ds4_prefill_alloc_graph(attn_alloc, gf)) {
            quality_gallocr_free(attn_alloc);
            quality_ggml_free(ctx);
            if (hot_alloc) quality_gallocr_free(hot_alloc);
            if (cold_alloc) quality_gallocr_free(cold_alloc);
            return false;
        }
        if (telemetry) telemetry->attn_build_us += ds4_elapsed_us(attn_build_t0, Ds4TimingClock::now());
        ggml_backend_tensor_set(inp, cur.data(), 0, sizeof(float) * cur.size());
        for (const DeepSeek4I32InputBinding & binding : i32_inputs) {
            ggml_backend_tensor_set(binding.tensor, &binding.value, 0, sizeof(binding.value));
        }
        for (const DeepSeek4I32ArrayBinding & binding : i32_array_inputs) {
            ggml_backend_tensor_set(binding.tensor, binding.values.data(), 0,
                                    sizeof(int32_t) * binding.values.size());
        }
        for (const DeepSeek4I64ArrayBinding & binding : i64_array_inputs) {
            ggml_backend_tensor_set(binding.tensor, binding.values.data(), 0,
                                    sizeof(int64_t) * binding.values.size());
        }
        const auto attn_compute_t0 = Ds4TimingClock::now();
        bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        if (telemetry) telemetry->attn_compute_us += ds4_elapsed_us(attn_compute_t0, Ds4TimingClock::now());
        std::vector<float> attn_out_host((size_t)n_embd * (size_t)n_tokens);
        if (ok) {
            const auto attn_read_t0 = Ds4TimingClock::now();
            ggml_backend_tensor_get(attn_out, attn_out_host.data(), 0, sizeof(float) * attn_out_host.size());
            if (telemetry) telemetry->attn_read_us += ds4_elapsed_us(attn_read_t0, Ds4TimingClock::now());
        }
        quality_gallocr_free(attn_alloc);
        quality_ggml_free(ctx);
        if (!ok) {
            if (hot_alloc) quality_gallocr_free(hot_alloc);
            if (cold_alloc) quality_gallocr_free(cold_alloc);
            return false;
        }

        // ── HC post (attention) ─────────────────────────────────────
        const auto hc_post_attn_t0 = Ds4TimingClock::now();
        if (hc_lw.attn.loaded && n_tokens == 1) {
            std::vector<float> new_hc((size_t)hc_dim);
            cpu_hc_post(new_hc.data(), attn_out_host.data(), hc_state.data(),
                        hc_attn_result.post, hc_attn_result.comb, n_embd, n_hc);
            memcpy(hc_state.data(), new_hc.data(), (size_t)hc_dim * sizeof(float));
        } else {
            for (int i = 0; i < n_embd * n_tokens; i++) {
                hc_state[(size_t)i] += attn_out_host[(size_t)i];
            }
        }
        if (telemetry) telemetry->hc_post_attn_us += ds4_elapsed_us(hc_post_attn_t0, Ds4TimingClock::now());

        // ── HC pre (FFN) ────────────────────────────────────────────
        const auto hc_pre_ffn_t0 = Ds4TimingClock::now();
        std::vector<float> ffn_working((size_t)n_embd * (size_t)n_tokens);
        HcPreResult hc_ffn_result;
        if (hc_lw.ffn.loaded && n_tokens == 1) {
            hc_ffn_result = hc_pre_auto(hc_state.data(), hc_lw.ffn, L.hc_ffn_fn,
                                        n_embd, n_hc, w.n_hc_sinkhorn_iter, w.hc_eps);
            if (staggered_pre) {
                ds4_hc_collapse(ffn_working.data(), hc_state.data(), prev_pre, n_embd, n_hc);
                memcpy(prev_pre, hc_ffn_result.pre, (size_t) n_hc * sizeof(float));
            } else {
                memcpy(ffn_working.data(), hc_ffn_result.working.data(), (size_t)n_embd * sizeof(float));
            }
        } else {
            memcpy(ffn_working.data(), hc_state.data(), (size_t)n_embd * (size_t)n_tokens * sizeof(float));
        }
        if (telemetry) telemetry->hc_pre_ffn_us += ds4_elapsed_us(hc_pre_ffn_t0, Ds4TimingClock::now());

        // ── FFN ─────────────────────────────────────────────────────
        std::vector<float> ffn_out_host((size_t)n_embd * (size_t)n_tokens, 0.0f);

        if (il < w.n_hash_layer && L.ffn_gate_tid2eid) {
            // Hash-routed layers: selected experts come from token_id -> expert_ids,
            // while weights still come from router probabilities for those experts.
            if (!token_ids || !hash_routing_tables[(size_t)il].loaded) {
                std::fprintf(stderr, "[deepseek4] missing token ids/hash table for layer %d\n", il);
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }
            ggml_init_params ffn_params{};
            const auto route_build_t0 = Ds4TimingClock::now();
            ffn_params.mem_size = 16 * 1024 * 1024;
            ffn_params.mem_buffer = nullptr;
            ffn_params.no_alloc = true;
            ggml_context * ffn_ctx = quality_ggml_init(ffn_params);
            if (!ffn_ctx) {
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }
            ggml_tensor * ffn_inp = ggml_new_tensor_2d(ffn_ctx, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_input(ffn_inp);
            ggml_tensor * ffn_normed = build_rms_norm(ffn_ctx, ffn_inp, L.ffn_norm, w.rms_eps);
            ggml_tensor * router_logits = ggml_mul_mat(ffn_ctx, L.ffn_gate_inp, ffn_normed);
            ggml_tensor * router_probs = ggml_sqrt(ffn_ctx, ggml_softplus(ffn_ctx, router_logits));
            ggml_cgraph * ffn_gf = ggml_new_graph(ffn_ctx);
            ggml_build_forward_expand(ffn_gf, ffn_normed);
            ggml_build_forward_expand(ffn_gf, router_probs);
            ggml_gallocr_t ffn_alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
            if (!ds4_prefill_alloc_graph(ffn_alloc, ffn_gf)) {
                quality_gallocr_free(ffn_alloc); quality_ggml_free(ffn_ctx);
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }
            if (telemetry) telemetry->route_build_us += ds4_elapsed_us(route_build_t0, Ds4TimingClock::now());
            ggml_backend_tensor_set(ffn_inp, ffn_working.data(), 0, sizeof(float) * ffn_working.size());
            const auto route_compute_t0 = Ds4TimingClock::now();
            ok = ggml_backend_graph_compute(backend, ffn_gf) == GGML_STATUS_SUCCESS;
            if (telemetry) telemetry->route_compute_us += ds4_elapsed_us(route_compute_t0, Ds4TimingClock::now());
            std::vector<float> ffn_normed_host((size_t)n_embd * (size_t)n_tokens);
            std::vector<float> probs_host((size_t)w.n_expert * (size_t)n_tokens);
            if (ok) {
                const auto route_read_t0 = Ds4TimingClock::now();
                ggml_backend_tensor_get(ffn_normed, ffn_normed_host.data(), 0, sizeof(float) * ffn_normed_host.size());
                ggml_backend_tensor_get(router_probs, probs_host.data(), 0, sizeof(float) * probs_host.size());
                if (telemetry) telemetry->route_read_us += ds4_elapsed_us(route_read_t0, Ds4TimingClock::now());
            }
            quality_gallocr_free(ffn_alloc);
            quality_ggml_free(ffn_ctx);
            if (!ok) {
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }

            const int route_width = ds4_effective_expert_count(w);
            std::vector<int32_t> selected_host((size_t)route_width * (size_t)n_tokens);
            std::vector<float> weights_host((size_t)route_width * (size_t)n_tokens);
            const auto route_select_t0 = Ds4TimingClock::now();
            for (int ti = 0; ti < n_tokens; ++ti) {
                const int32_t tok = token_ids[ti];
                const int32_t * row = hash_routing_row(
                    hash_routing_tables[(size_t)il], tok, w.n_expert_used);
                if (!row) {
                    std::fprintf(stderr, "[deepseek4] token id %d outside hash table for layer %d\n", tok, il);
                    if (hot_alloc) quality_gallocr_free(hot_alloc);
                    if (cold_alloc) quality_gallocr_free(cold_alloc);
                    return false;
                }
                float sum = 0.0f;
                for (int ei = 0; ei < route_width; ++ei) {
                    const int32_t expert = row[ei];
                    selected_host[(size_t)ti * (size_t)route_width + (size_t)ei] = expert;
                    float prob = 0.0f;
                    if (expert >= 0 && expert < w.n_expert) {
                        prob = probs_host[(size_t)ti * (size_t)w.n_expert + (size_t)expert];
                    }
                    weights_host[(size_t)ti * (size_t)route_width + (size_t)ei] = prob;
                    sum += prob;
                }
                sum = std::max(sum, 6.103515625e-5f);
                for (int ei = 0; ei < route_width; ++ei) {
                    float & weight = weights_host[(size_t)ti * (size_t)route_width + (size_t)ei];
                    weight = weight / sum * w.expert_weight_scale;
                }
            }
            if (telemetry) telemetry->route_select_us += ds4_elapsed_us(route_select_t0, Ds4TimingClock::now());
            if (routing_stats) {
                for (int ti = 0; ti < n_tokens; ++ti) {
                    observe_active_routing(routing_stats, il,
                        selected_host.data() + (size_t)ti * (size_t)route_width,
                        weights_host.data() + (size_t)ti * (size_t)route_width,
                        route_width);
                }
            }

            MoeHybridConfig hybrid_cfg = make_ds4_moe_hybrid_config(w);
            MoeLayerDesc desc = make_ds4_moe_layer_desc(L);
            auto & storage = moe_hybrid.layers[(size_t) il];
            MoeExpertCompute * expert_compute =
                expert_runtime ? expert_runtime->compute_ptr() : nullptr;
            const MoeExpertLayer * expert_layer =
                expert_runtime ? expert_runtime->layer_ptr((size_t)il) : nullptr;
            if (!eval_ds4_hybrid(
                    backend, cpu_backend, hybrid_cfg, desc, &moe_hybrid, storage, stream_engine,
                    il, n_embd, route_width,
                    ffn_normed_host.data(), selected_host.data(), weights_host.data(),
                    n_tokens, ffn_out_host, &hot_alloc, &cold_alloc,
                    expert_compute, expert_layer, telemetry)) {
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }
        } else {
            // MoE layers: compute routing on GPU, experts via hybrid
            const auto route_build_t0 = Ds4TimingClock::now();
            ggml_init_params ffn_params{};
            ffn_params.mem_size = 16 * 1024 * 1024;
            ffn_params.mem_buffer = nullptr;
            ffn_params.no_alloc = true;
            ggml_context * ffn_ctx = quality_ggml_init(ffn_params);
            if (!ffn_ctx) {
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }
            ggml_tensor * ffn_inp = ggml_new_tensor_2d(ffn_ctx, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_input(ffn_inp);
            ggml_tensor * ffn_normed = build_rms_norm(ffn_ctx, ffn_inp, L.ffn_norm, w.rms_eps);
            ggml_tensor * router_logits = ggml_mul_mat(ffn_ctx, L.ffn_gate_inp, ffn_normed);
            ggml_tensor * router_probs = ggml_sqrt(ffn_ctx, ggml_softplus(ffn_ctx, router_logits));
            ggml_cgraph * ffn_gf = ggml_new_graph(ffn_ctx);
            ggml_build_forward_expand(ffn_gf, ffn_normed);
            ggml_build_forward_expand(ffn_gf, router_probs);
            ggml_tensor * probs_pair = build_ds4_next_layer_router(
                ffn_ctx, ffn_gf, ffn_inp, router_probs, w, moe_hybrid, il);
            ggml_gallocr_t ffn_alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
            if (!ds4_prefill_alloc_graph(ffn_alloc, ffn_gf)) {
                quality_gallocr_free(ffn_alloc); quality_ggml_free(ffn_ctx);
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }
            if (telemetry) telemetry->route_build_us += ds4_elapsed_us(route_build_t0, Ds4TimingClock::now());
            ggml_backend_tensor_set(ffn_inp, ffn_working.data(), 0, sizeof(float) * ffn_working.size());
            const auto route_compute_t0 = Ds4TimingClock::now();
            ok = ggml_backend_graph_compute(backend, ffn_gf) == GGML_STATUS_SUCCESS;
            if (telemetry) telemetry->route_compute_us += ds4_elapsed_us(route_compute_t0, Ds4TimingClock::now());
            if (!ok) {
                quality_gallocr_free(ffn_alloc); quality_ggml_free(ffn_ctx);
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }

            std::vector<float> ffn_normed_host((size_t)n_embd * (size_t)n_tokens);
            std::vector<float> probs_host((size_t)w.n_expert * (size_t)n_tokens);
            const int route_width = ds4_effective_expert_count(w);
            std::vector<int32_t> selected_host((size_t)route_width * (size_t)n_tokens);
            std::vector<float> weights_host((size_t)route_width * (size_t)n_tokens);
            const auto route_read_t0 = Ds4TimingClock::now();
            ggml_backend_tensor_get(ffn_normed, ffn_normed_host.data(), 0, sizeof(float) * ffn_normed_host.size());
            Ds4NextLayerRoutes next_routes;
            if (!read_ds4_probs_and_next_routes(probs_pair, w, il, n_tokens, probs_host.data(), next_routes)) {
                ggml_backend_tensor_get(router_probs, probs_host.data(), 0, sizeof(float) * probs_host.size());
            }
            if (telemetry) telemetry->route_read_us += ds4_elapsed_us(route_read_t0, Ds4TimingClock::now());
            quality_gallocr_free(ffn_alloc);
            quality_ggml_free(ffn_ctx);

            std::vector<float> bias_scratch;
            const auto route_select_t0 = Ds4TimingClock::now();
            const float * bias_host = ds4_selection_bias(w, il, bias_scratch);
            for (int ti = 0; ti < n_tokens; ++ti) {
                const float * probs = probs_host.data() + (size_t)ti * (size_t)w.n_expert;
                std::vector<int32_t> top((size_t)route_width, -1);
                ds4_select_routed_experts(w, il, probs, bias_host, route_width, top.data());
                float sum = 0.0f;
                for (int slot = 0; slot < route_width; ++slot) {
                    const int32_t expert = top[(size_t)slot];
                    selected_host[(size_t)ti * (size_t)route_width + (size_t)slot] = expert;
                    const float weight = expert >= 0 ? probs[expert] : 0.0f;
                    weights_host[(size_t)ti * (size_t)route_width + (size_t)slot] = weight;
                    sum += weight;
                }
                sum = std::max(sum, 6.103515625e-5f);
                for (int slot = 0; slot < route_width; ++slot) {
                    float & weight = weights_host[(size_t)ti * (size_t)route_width + (size_t)slot];
                    weight = weight / sum * w.expert_weight_scale;
                }
            }
            if (telemetry) telemetry->route_select_us += ds4_elapsed_us(route_select_t0, Ds4TimingClock::now());
            if (routing_stats) {
                for (int ti = 0; ti < n_tokens; ++ti) {
                    observe_active_routing(routing_stats, il,
                        selected_host.data() + (size_t)ti * (size_t)route_width,
                        weights_host.data() + (size_t)ti * (size_t)route_width,
                        route_width);
                }
            }

            MoeHybridConfig hybrid_cfg = make_ds4_moe_hybrid_config(w);
            hybrid_cfg.n_expert_used = route_width;
            MoeLayerDesc desc = make_ds4_moe_layer_desc(L);
            auto & storage = moe_hybrid.layers[(size_t) il];
            MoeExpertCompute * expert_compute =
                expert_runtime ? expert_runtime->compute_ptr() : nullptr;
            const MoeExpertLayer * expert_layer =
                expert_runtime ? expert_runtime->layer_ptr((size_t)il) : nullptr;
            if (!eval_ds4_hybrid(
                    backend, cpu_backend, hybrid_cfg, desc, &moe_hybrid, storage, stream_engine,
                    il, n_embd, route_width,
                    ffn_normed_host.data(), selected_host.data(), weights_host.data(),
                    n_tokens, ffn_out_host, &hot_alloc, &cold_alloc,
                    expert_compute, expert_layer, telemetry,
                    nullptr, nullptr, &next_routes)) {
                if (hot_alloc) quality_gallocr_free(hot_alloc);
                if (cold_alloc) quality_gallocr_free(cold_alloc);
                return false;
            }
        }

        // ── HC post (FFN) ───────────────────────────────────────────
        const auto hc_post_ffn_t0 = Ds4TimingClock::now();
        if (hc_lw.ffn.loaded && n_tokens == 1) {
            std::vector<float> new_hc((size_t)hc_dim);
            cpu_hc_post(new_hc.data(), ffn_out_host.data(), hc_state.data(),
                        hc_ffn_result.post, hc_ffn_result.comb, n_embd, n_hc);
            memcpy(hc_state.data(), new_hc.data(), (size_t)hc_dim * sizeof(float));
        } else {
            for (int i = 0; i < n_embd * n_tokens; i++) {
                hc_state[(size_t)i] += ffn_out_host[(size_t)i];
            }
        }
        if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(hc_post_ffn_t0, Ds4TimingClock::now());
    }

    if (hot_alloc) quality_gallocr_free(hot_alloc);
    if (cold_alloc) quality_gallocr_free(cold_alloc);

    if (!need_logits) {
        out_logits.clear();
        cache.cur_pos = kv_start + n_tokens;
        if (telemetry) {
            telemetry->total_us += ds4_elapsed_us(
                step_t0, Ds4TimingClock::now());
        }
        return true;
    }

    // ── Output HC pre → norm → logits ───────────────────────────────────
    const auto output_t0 = Ds4TimingClock::now();
    std::vector<float> final_embd((size_t)n_embd * (size_t)n_tokens);
    if (hc_output_weights.loaded && n_tokens == 1) {
        std::vector<float> flat((size_t)hc_dim);
        cpu_rms_norm(flat.data(), hc_state.data(), hc_dim, w.hc_eps);
        std::vector<float> pre(n_hc);
        cpu_hc_matvec(pre.data(), hc_output_weights.fn_data, flat.data(), n_hc, hc_dim, false);
        float hc_weights[4];
        for (int i = 0; i < n_hc; i++) {
            const float z = pre[i] * hc_output_weights.scale_data[0] + hc_output_weights.base_data[i];
            hc_weights[i] = 1.0f / (1.0f + expf(-z)) + 1.0e-6f;
        }
        for (int d = 0; d < n_embd; d++) {
            float acc = 0.0f;
            for (int h = 0; h < n_hc; h++) {
                acc += hc_weights[h] * hc_state[(size_t)h * n_embd + d];
            }
            final_embd[d] = acc;
        }
    } else if (staggered_pre) {
        // No output_hc_* in V4.1: collapse with the last FFN's pre coefficients
        // (model.py Transformer.forward: layer.hc_pre(h, pre_mix)).
        ds4_hc_collapse(final_embd.data(), hc_state.data(), prev_pre, n_embd, n_hc);
    } else {
        memcpy(final_embd.data(), hc_state.data(), (size_t)n_embd * (size_t)n_tokens * sizeof(float));
    }

    const size_t final_ctx_size = 16 * 1024 * 1024;
    ggml_init_params params2{};
    params2.mem_size = final_ctx_size;
    params2.mem_buffer = nullptr;
    params2.no_alloc = true;
    ggml_context * ctx2 = quality_ggml_init(params2);
    if (!ctx2) return false;

    ggml_tensor * final_inp = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(final_inp);
    ggml_tensor * normed_out = build_rms_norm(ctx2, final_inp, w.out_norm, w.rms_eps);
    ggml_tensor * logits = ggml_mul_mat(ctx2, w.output, normed_out);
    ggml_cgraph * final_gf = ggml_new_graph(ctx2);
    ggml_build_forward_expand(final_gf, logits);
    ggml_gallocr_t final_alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
    if (!ds4_prefill_alloc_graph(final_alloc, final_gf)) {
        quality_gallocr_free(final_alloc);
        quality_ggml_free(ctx2);
        return false;
    }
    ggml_backend_tensor_set(final_inp, final_embd.data(), 0, sizeof(float) * final_embd.size());
    bool final_ok = ggml_backend_graph_compute(backend, final_gf) == GGML_STATUS_SUCCESS;
    if (final_ok) {
        out_logits.resize((size_t)w.n_vocab);
        const size_t logits_offset = (size_t)(n_tokens - 1) * (size_t)w.n_vocab * sizeof(float);
        ggml_backend_tensor_get(logits, out_logits.data(), logits_offset,
                                sizeof(float) * (size_t)w.n_vocab);
    }
    quality_gallocr_free(final_alloc);
    quality_ggml_free(ctx2);
    if (!final_ok) return false;
    if (telemetry) {
        telemetry->output_us += ds4_elapsed_us(output_t0, Ds4TimingClock::now());
        telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
    }

    cache.cur_pos = kv_start + n_tokens;
    return true;
}

// ─── Full forward step ──────────────────────────────────────────────────

bool deepseek4_step(
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        const float * embed,
        int n_tokens,
        int kv_start,
        std::vector<float> & out_logits,
        MoeHybridStorage * moe_hybrid,
        const int32_t * token_ids,
        MoeHybridStreamEngine * stream_engine,
        DeepSeek4StepTelemetry * telemetry,
        MoeHybridRoutingStats * routing_stats,
        Ds4VerifyHooks * verify_hooks,
        MoeExpertComputeRuntime * expert_runtime,
        bool need_logits) {
    if (cache.cluster_rt && moe_hybrid != nullptr) {
        // Cluster rank: the legacy CPU-HC hybrid step has no all-reduce
        // insertion point. Route through the per-layer forward, which reduces
        // the routed partial inside eval_ds4_layer_range_hybrid_ffn.
        std::vector<float> hc_state;
        (void) stream_engine; (void) need_logits;
        return deepseek4_step_layer_range(
            backend, device, w, cache, hc_state, embed, n_tokens, kv_start,
            0, w.n_layer, &out_logits, token_ids, telemetry,
            /*allow_decode_graph_reuse=*/verify_hooks == nullptr, verify_hooks,
            moe_hybrid, expert_runtime, routing_stats);
    }
    if (w.moe_hybrid && moe_hybrid != nullptr) {
        if (!deepseek4_cuda_hc_set_device(device)) {
            std::fprintf(stderr,
                         "[deepseek4] failed to select HC device %d for hybrid step\n",
                         device);
            return false;
        }
        return deepseek4_step_hybrid(backend, w, cache, *moe_hybrid,
                                     embed, n_tokens, kv_start, out_logits,
                                     token_ids, stream_engine, telemetry, routing_stats,
                                     expert_runtime, need_logits);
    }

    if (!need_logits) out_logits.clear();
    std::vector<float> hc_state;
    return deepseek4_step_layer_range(
        backend, device, w, cache, hc_state, embed, n_tokens, kv_start,
        0, w.n_layer, need_logits ? &out_logits : nullptr,
        token_ids, telemetry,
        /*allow_decode_graph_reuse=*/verify_hooks == nullptr, verify_hooks,
        /*moe_hybrid=*/nullptr, expert_runtime, routing_stats);
}

// ─── Fused single-graph decode (n_tokens == 1) ──────────────────────────
// Chains all layers (HC pre → attention → HC post → HC pre → FFN → HC post)
// plus the output HC merge and lm_head into ONE cached ggml graph, so a
// decode step is a single ggml_backend_graph_compute with one logits
// readback instead of ~90 per-layer graph launches with host round-trips.
// HC Sinkhorn mixing runs in the fused GGML_OP_DS4_HC op (one kernel per
// sublayer instead of ~170 tiny ops for 20 Sinkhorn iterations).
//
// Compressed-KV reads are padded to a fixed stride with an additive
// score mask, and each structural variant (flush pattern) lives in its own
// slot with a private metadata arena. Tensor addresses therefore stay stable
// while a variant recurs, which is what the ggml-cuda/HIP graph cache keys
// on, enabling graph replay for the bulk of decode steps.

static bool ds4_fused_decode_enabled(const DeepSeek4Weights & w) {
    // The supported control is --ds4-fused-decode, propagated through the
    // loaded weights. Keep the old environment spelling as a compatibility
    // fallback for existing launch scripts.
    static const bool legacy_env_enabled =
        ds4_env_flag("LUCE_DS4_FUSED_DECODE");
    return w.fused_decode || legacy_env_enabled;
}

struct DeepSeek4FusedDecodeGraph {
    struct AuthoritativeRouteOutput {
        int layer = -1;
        int lane_start = 0;
        int n_tokens = 0;
        int width = 0;
        ggml_tensor * selected = nullptr;
        ggml_tensor * weights = nullptr;
        ggml_tensor * typed_ffn = nullptr; // Explicit builder identity; tensor storage may alias across layers.
    };
    std::vector<int64_t> shape_key;
    uint64_t last_use = 0;
    StepGraph sg;
    ggml_tensor * inp_embed = nullptr;
    // Set only by the validated typed cohort builder; no transaction lease is retained.
    uint32_t typed_paged_cohort_rows = 0;
    ggml_tensor * i32_bundle = nullptr;
    ggml_tensor * i64_bundle = nullptr;
    ggml_tensor * mask_bundle = nullptr;   // additive score mask (0 / -1e30), may be null
    ggml_tensor * identity_rows = nullptr; // I32 0..top_k-1 (LUCE_DS4_EXPLICIT_SPLIT)
    ggml_tensor * mask_bundle_f16 = nullptr; // LUCE_DS4_MASK_F16_ONCE
    std::vector<ggml_tensor *> hash_ids;
    std::vector<MoeHybridGraphInputs> hybrid_inputs;
    // Posts of each layer's predicted next-layer routes (streamed mailbox).
    std::vector<ggml_tensor *> stream_predict_posts;
    std::vector<AuthoritativeRouteOutput> authoritative_routes;
    ggml_tensor * logits = nullptr;
    ggml_tensor * greedy_ids = nullptr; // Separate type, never masquerades as logits.
    ggml_backend_sched_t sched = nullptr;
    // The scheduler owns large pinned cross-backend staging buffers. Retain it
    // across gathered-paged shape rebuilds when its backend set and capacity
    // still match.
    size_t sched_capacity = 0;
    std::array<ggml_backend_t, 3> sched_backends{};

    bool sched_reusable(const std::array<ggml_backend_t, 3> & backends,
                        size_t capacity) const {
        return sched && sched_capacity >= capacity && sched_backends == backends;
    }

    void reset_nodes() {
        inp_embed = nullptr;
        typed_paged_cohort_rows = 0;
        i32_bundle = nullptr;
        i64_bundle = nullptr;
        mask_bundle = nullptr;
        identity_rows = nullptr;
        mask_bundle_f16 = nullptr;
        logits = nullptr;
        greedy_ids = nullptr;
        hash_ids.clear();
        hybrid_inputs.clear();
        authoritative_routes.clear();
        stream_predict_posts.clear();
        shape_key.clear();
        last_use = 0;
    }

    bool built() const {
        return sg.ctx && sg.gf && (logits || greedy_ids);
    }

    void invalidate_native_graphs(ggml_backend_t main_backend,
                                  ggml_backend_t peer_backend = nullptr) const {
        const void*metadata=sg.meta_pinned_owner?sg.meta_pinned_data:sg.meta_arena.data();
        const size_t metadata_size=sg.meta_pinned_owner?sg.meta_pinned_size:sg.meta_arena.size();
        if (!metadata||!metadata_size)return;
        auto invalidate = [&](ggml_backend_t candidate) {
            if (candidate && ggml_backend_is_cuda(candidate)) {
                ggml_backend_cuda_graph_invalidate_range(
                    candidate, metadata, metadata_size);
            }
        };
        invalidate(main_backend);
        if (peer_backend != main_backend) {
            invalidate(peer_backend);
        }
    }

    // Retain shape-independent resources, but first retire native graph
    // executables whose keys point into this metadata arena. The allocator and
    // scheduler remain alive; the builder resets their per-graph state.
    void release_for_rebuild(ggml_backend_t main_backend,
                             ggml_backend_t peer_backend = nullptr) {
        invalidate_native_graphs(main_backend, peer_backend);
        // Clear scheduler registrations while their tensor metadata is still
        // valid. The builder may reset again after deciding to reuse it; that
        // second reset is a no-op but keeps the builder self-contained.
        if (sched) {
            ggml_backend_sched_reset(sched);
        }
        quality_step_graph_free(sg);
        reset_nodes();
    }

    void destroy(ggml_backend_t main_backend,
                 ggml_backend_t peer_backend = nullptr) {
        // Native graph executables outlive ggml graph metadata in the backend
        // cache. Retire them before either the scheduler or metadata arena is
        // released, otherwise a rebuilt slot can inherit the same pointer key.
        invalidate_native_graphs(main_backend, peer_backend);
        if (sched) {
            ggml_backend_sched_free(sched);
            sched = nullptr;
        }
        sched_capacity = 0;
        sched_backends = {};
        quality_step_graph_destroy(sg);
        reset_nodes();
    }
};

struct DeepSeek4FusedDecodeCache {
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    bool disabled = false;
    uint64_t counter = 0;
    std::array<DeepSeek4FusedDecodeGraph, 4> slots;

    // Persistent F16 mirrors of the (quantized) HC fn projection weights so
    // the fused graph matches the numerics of the reference HC paths, which
    // always dequantize fn to F16 before the mix matvec.
    std::shared_ptr<DeepSeek4SharedHcDeviceMirrors> fn_owner;
    ggml_context * fn_ctx = nullptr;
    ggml_backend_buffer_t fn_buf = nullptr;
    std::vector<ggml_tensor *> fn_attn;
    std::vector<ggml_tensor *> fn_ffn;
    ggml_tensor * fn_out = nullptr;

    void evict_graphs() {
        for (auto & slot : slots) {
            slot.destroy(backend);
        }
        counter = 0;
    }

    void destroy() {
        evict_graphs();
        if (!fn_owner) {
            if (fn_buf) quality_buffer_free(fn_buf);
            if (fn_ctx) quality_ggml_free(fn_ctx);
        }
        fn_buf=nullptr;fn_ctx=nullptr;fn_owner.reset();
        fn_attn.clear();
        fn_ffn.clear();
        fn_out = nullptr;
        owner_ctx = nullptr;
        backend = nullptr;
        disabled = false;
        counter = 0;
    }
};

// Fused verification graphs retain allocators, schedulers, peer events, and
// model tensor pointers.  Keep them under DeepSeek4Cache ownership so park,
// reload, and shutdown destroy them before either GPU backend is released.
// Reads a verify step's Engram rows on a worker thread while the GPU already
// runs the graph. The keys reach the device through a pinned buffer whose
// upload waits on the stream for a word the worker raises once the rows are
// decoded, so the host never blocks on the table reads (preads that mostly
// miss the page cache, on the rank that holds the tables, while every other
// rank waits for its broadcast). The first consumer is the
// Engram broadcast after layer 0's attention, which hides the read.
class Ds4EngramAsync {
public:
    Ds4EngramAsync() = default;
    Ds4EngramAsync(const Ds4EngramAsync &) = delete;
    Ds4EngramAsync & operator=(const Ds4EngramAsync &) = delete;
    ~Ds4EngramAsync() { stop(); }

    // Starts the read of `count` tokens at `first_pos` into the pinned keys
    // (`floats` floats). False: the async path is unavailable, read in line.
    bool start(ggml_backend_t backend, const DeepSeek4Weights & w, DeepSeek4EngramTokens & ctx,
               const int32_t * tokens, int first_pos, int count, size_t floats) {
        if (!ggml_backend_is_cuda(backend) || !ggml_backend_cuda_get_stream(backend)) return false;
        if (!flag_.ready() && !flag_.init()) return false;
        if (!keys_.reserve(backend, floats * sizeof(float))) return false;
        keys_.reset();
        float * dst = static_cast<float *>(keys_.take(floats * sizeof(float)));
        if (!dst) return false;
        if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_w_ = &w;
            job_ctx_ = &ctx;
            job_tokens_.assign(tokens, tokens + count);
            job_first_ = first_pos;
            job_count_ = count;
            job_dst_ = dst;
            job_floats_ = floats;
            ++seq_;
            pending_ = true;
            done_ = false;
        }
        cv_.notify_all();
        return true;
    }

    // Queues the keys upload on `backend`'s stream behind the worker's word.
    bool enqueue(ggml_backend_t backend, ggml_tensor * keys) {
        if (!keys || !keys->buffer || ggml_nbytes(keys) < job_floats_ * sizeof(float)) return false;
        if (!flag_.enqueue_wait(ggml_backend_cuda_get_stream(backend), seq_)) return false;
        ggml_backend_tensor_set_async(backend, keys, job_dst_, 0, job_floats_ * sizeof(float));
        return true;
    }

    // The same upload into a raw device pointer on `stream` (the Engram
    // broadcast's buffer, queued from its graph callback).
    bool enqueue_raw(void * stream, void * dst, size_t bytes) {
        if (!stream || !dst || bytes > job_floats_ * sizeof(float)) return false;
        return flag_.enqueue_wait(stream, seq_) &&
               HostStreamFlag::copy_to_device(stream, dst, job_dst_, bytes);
    }

    // Waits for the worker. False when the table read failed (the word was
    // raised anyway so the stream never hangs, but the step is invalid).
    bool finish(uint64_t * read_us) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return done_; });
        if (read_us) *read_us += read_us_;
        if (!ok_) std::fprintf(stderr, "[ds4-fused-verify] async engram read: %s\n", err_.c_str());
        return ok_;
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            cv_.wait(lock, [this] { return pending_ || stopping_; });
            if (stopping_) return;
            pending_ = false;
            const uint32_t seq = seq_;
            lock.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            const DeepSeek4EngramRuntime * engram = job_w_->engram_runtime.get();
            const bool ok = engram && engram->prepare(*job_ctx_, job_tokens_.data(), job_first_,
                                                      (size_t) job_count_, job_dst_, &err);
            const uint64_t us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            flag_.signal(seq);
            lock.lock();
            ok_ = ok;
            err_ = engram ? err : std::string("no Engram runtime");
            read_us_ = us;
            done_ = true;
            cv_.notify_all();
        }
    }

    void stop() {
        if (!thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    HostStreamFlag flag_;
    PinnedStage keys_;
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool pending_ = false;
    bool done_ = true;
    bool stopping_ = false;
    bool ok_ = true;
    std::string err_;
    uint64_t read_us_ = 0;
    uint32_t seq_ = 0;
    const DeepSeek4Weights * job_w_ = nullptr;
    DeepSeek4EngramTokens * job_ctx_ = nullptr;
    std::vector<int32_t> job_tokens_;
    int job_first_ = 0;
    int job_count_ = 0;
    float * job_dst_ = nullptr;
    size_t job_floats_ = 0;
};

struct Ds4FusedVerifyCache {
    // Resident verifier shapes for the adaptive-width profile: four widths
    // (q2..q5) across the four ratio-4 phases plus the q5 two-boundary and
    // ratio-128 boundary variants, so the default gfx1151 path never rebuilds
    // a warm graph. ds4_fused_verify_hybrid_slot_limit() derives its q5
    // default from this constant.
    static constexpr size_t kSlotCount = 24;

    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_t peer_backend = nullptr;
    bool disabled = false;
    uint64_t counter = 0;
    std::array<DeepSeek4FusedDecodeGraph, kSlotCount> slots;

    struct Extra {
        struct PagedLane {
            ggml_tensor * pos = nullptr;
            ggml_tensor * neg_pos = nullptr;
            ggml_tensor * raw_gather = nullptr;
            ggml_tensor * comp_gather = nullptr;
            ggml_tensor * index_gather = nullptr;
            ggml_tensor * raw_write = nullptr;
            ggml_tensor * comp_write = nullptr;
            ggml_tensor * comp_read = nullptr;
            ggml_tensor * ape = nullptr;
            ggml_tensor * state_row = nullptr;
            ggml_tensor * comp_pos = nullptr;
            // Element offsets into the shared per-dtype upload bundles.
            int64_t i32_base = -1;      // pos, neg_pos, comp_read, ape, comp_pos
            int64_t i64_base = -1;      // raw_write, comp_write, state_row
            int64_t raw_off = -1;
            int64_t raw_n = 0;
            int64_t comp_off = -1;
            int64_t comp_n = 0;
            int64_t index_off = -1;
            int64_t index_n = 0;
            int64_t mask_off = -1;
            int64_t mask_n = 0;
        };
        ggml_tensor * adaptive_rows = nullptr; // i64 [GGML_DS41_SAMPLE_ROW_WORDS,q], per-request identity/profile
        ggml_tensor * pos_q = nullptr;    // i32 [q]
        ggml_tensor * neg_q = nullptr;    // i32 [q]
        ggml_tensor * engram_keys = nullptr; // f32 [cols*key_len, q, n_engram_layers]
        ggml_tensor * rawrows = nullptr;  // i64 [1,q]
        ggml_tensor * saved_rawrows = nullptr; // i32 [q], gather before ring writes
        ggml_tensor * pos_rows = nullptr;      // i64 [q], kv_start + i: a ratio-1 lane batch's rows
        // Per distinct compress ratio: each token's APE row (i32 [q]) and
        // compressor state row (i64 [1,q]).
        struct RatioRows {
            int ratio = 0;
            ggml_tensor * ape = nullptr;
            ggml_tensor * state = nullptr;
        };
        std::vector<RatioRows> ratio_rows;
        const RatioRows * rows_for(int ratio) const {
            for (const RatioRows & rows : ratio_rows) {
                if (rows.ratio == ratio) return &rows;
            }
            return nullptr;
        }
        std::shared_ptr<void> prefix_snapshot_owner;
        std::shared_ptr<ggml_backend_buffer> prefix_snapshot_buffer;
        std::shared_ptr<ggml_backend_buffer> prefix_journal_buffer;
        std::vector<std::shared_ptr<ggml_backend_buffer>> cohort_snapshot_buffers;
        ggml_tensor * capture = nullptr;  // f32 [n_embd*ncap,q], token-major
        std::vector<ggml_tensor *> exact_lane_logits; // Present only for explicitly requested lanes.
        ggml_tensor * argmax = nullptr;   // i32 [q], optional greedy output
        bool vocab_split = false;         // built with the cluster vocabulary split head
        DeepSeek4SpecBoundaryCheckpoint boundary_checkpoint;
        // Tokenwise verify: the compressor window row each token wrote, per
        // window-state layer (window_layers), [row, layer-major token] for
        // kv and score, read back as Ds4VerifyWindowRows.
        std::vector<int> window_layers;
        std::vector<ggml_tensor *> window_kv_rows;      // layer-major, one per token
        std::vector<ggml_tensor *> window_score_rows;
        // Reused host staging for the context-sized additive attention mask.
        // Keeping it per slot removes allocation churn in both full and
        // sparse-range mask update modes.
        std::shared_ptr<PinnedGraphMetadata> pinned_upload_owner;
        std::shared_ptr<DeepSeek4EngramReadScratch> pinned_upload_reader;
        NumericUploadLayout pinned_upload_layout;
        NumericUploadLayout::Views pinned_upload;
        std::vector<float> mask_values;
        std::vector<int32_t> bundle_i32;
        std::vector<int64_t> bundle_i64;
        std::vector<int32_t> bundle_gather;
        std::vector<PagedLane> paged;     // [layer*q], paged mode only
        ggml_tensor * paged_i32 = nullptr;
        ggml_tensor * paged_i64 = nullptr;
        ggml_tensor * paged_gather = nullptr;
        int64_t paged_i32_n = 0;
        int64_t paged_i64_n = 0;
        int64_t paged_gather_n = 0;
        int q = 0;
        int engram_prefix_nodes = -1; // dependency cut, cached per original graph

        void reset(bool keep_upload=false) {
            if(!keep_upload){*this=Extra{};return;}
            auto owner=std::move(pinned_upload_owner);auto reader=std::move(pinned_upload_reader);
            const auto layout=pinned_upload_layout;
            *this=Extra{};pinned_upload_owner=std::move(owner);pinned_upload_reader=std::move(reader);pinned_upload_layout=layout;
        }
    };
    std::array<Extra, kSlotCount> extra;
    // Pinned staging for a step's uploads and readbacks, and the Engram
    // reader (both shared by the slots: one step runs at a time).
    PinnedStage stage;
    std::unique_ptr<Ds4EngramAsync> engram_async;

    void destroy() {
        // Host upload owners also outlive tensor_set calls; fence even on
        // builds where native CUDA/HIP graph invalidation is compiled out.
        if(backend)ggml_backend_synchronize(backend);
        if(peer_backend&&peer_backend!=backend)ggml_backend_synchronize(peer_backend);
        for (auto & slot : slots) slot.destroy(backend, peer_backend);
        for (auto & value : extra) value.reset();
        owner_ctx = nullptr;
        backend = nullptr;
        peer_backend = nullptr;
        disabled = false;
        counter = 0;
    }
};

struct DeepSeek4LayerRangeCache {
    ~DeepSeek4LayerRangeCache() { reset(); if(sequence_quality_allocation)sequence_quality_allocation->release(this); }

    const DeepSeek4Weights * owner_weights = nullptr;
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    int device = -1;
    int layer_begin = -1;
    int layer_end = -1;
    bool owns_output = false;
    std::vector<HcLayerWeightsCpu> hc_layer_weights;
    HcWeightsCpu hc_output_weights;
    std::vector<HashRoutingTableCpu> hash_routing_tables;
    std::vector<DeepSeek4CachedLayerAlloc> cached_attn_allocs;
    // Heterogeneous sparse prefill executes layers serially.  Its large
    // attention graphs therefore share one scratch arena instead of retaining
    // n_layer copies (a 2K-token graph is roughly 550 MiB on the R9700).
    DeepSeek4CachedLayerAlloc shared_prefill_attn_alloc;
    ReusableGraphMetadata serial_prefill_metadata;
    uint64_t serial_prefill_allocation_epoch = 0;
    void invalidate_serial_prefill_borrowers() {
        for (auto &graph : cached_decode_ffn_graphs)
            if (graph.borrowed_alloc) graph.free();
        if (serial_prefill_allocation_epoch == UINT64_MAX)
            throw std::overflow_error("serial prefill allocation epoch exhausted");
        ++serial_prefill_allocation_epoch;
    }
    std::vector<DeepSeek4CachedDecodeHcPreGraph> cached_decode_attn_hc_pre_graphs;
    std::vector<DeepSeek4CachedDecodeHcPreGraph> cached_decode_ffn_hc_pre_graphs;
    DeepSeek4CachedDecodeHcPostGraph cached_decode_hc_post_graph;
    DeepSeek4PrefillHcPreGraph prefill_hc_pre_graph;
    DeepSeek4PrefillHcPostGraph prefill_hc_post_graph;
    DeepSeek4PrefillHcPostGraph prefill_moe_hc_post_graph;
    // Second set for odd bands of a pipelined layer-major pass.
    DeepSeek4PrefillHcPreGraph prefill_hc_pre_graph_alt;
    DeepSeek4PrefillHcPostGraph prefill_hc_post_graph_alt;
    DeepSeek4PrefillHcPostGraph prefill_moe_hc_post_graph_alt;
    std::vector<std::vector<DeepSeek4CachedDecodeAttnGraph>> cached_decode_attn_graphs;
    // Byte accounting for cached_decode_attn_graphs (ds4_decode_attn_cache_trim):
    // resident device bytes, the budget fixed when the first graph was cached,
    // and the LRU tick.
    size_t decode_attn_cache_bytes = 0;
    size_t decode_attn_cache_budget = 0;
    size_t decode_attn_cache_max_entry = 0;
    uint64_t decode_attn_cache_tick = 0;
    uint64_t decode_attn_graph_builds = 0;
    uint64_t decode_attn_cache_evictions = 0;
    std::vector<DeepSeek4CachedDecodeFfnGraph> cached_decode_ffn_graphs;
    DeepSeek4CachedDecodeOutputGraph cached_decode_output_graph;
    DeepSeek4CachedLayerAlloc cached_dynamic_output_alloc;
    DeepSeek4FusedDecodeCache fused_decode_graph_cache;
    Ds4FusedVerifyCache fused_verify_graph_cache;
    Ds4FusedVerifyCache fused_capture_graph_cache;
    Ds4DecodeSharedInputs decode_shared_inputs;
    DeepSeek4LayerRangeScratch scratch;
    DeepSeek4EngramApplyRunner engram_apply;
    Ds4IndexSelectionStore index_selection;
    uint64_t index_selection_generation = 0;

    bool matches(const DeepSeek4Weights & w,
                 ggml_backend_t candidate_backend,
                 int candidate_device,
                 int candidate_begin,
                 int candidate_end,
                 bool candidate_owns_output) const {
        return owner_weights == &w &&
               owner_ctx == w.ctx &&
               backend == candidate_backend &&
               device == candidate_device &&
               layer_begin == candidate_begin &&
               layer_end == candidate_end &&
               owns_output == candidate_owns_output;
    }

    // A decoded response leaves q=1 graphs and tail-chunk prefill arenas in
    // VRAM. Before the first large chunk of the next request, release those
    // reproducible shape-specific allocations so the new HC/attention graphs
    // do not have to coexist with them at peak memory.
    void release_serial_prefill_arena() {
        for (auto & graph : cached_decode_ffn_graphs) {
            if (graph.borrowed_alloc) graph.free();
        }
        shared_prefill_attn_alloc.free();
        serial_prefill_metadata.reset();
    }

    void prepare_for_new_prefill() {
        release_serial_prefill_arena();
        prefill_hc_pre_graph.free();
        prefill_hc_post_graph.free();
        prefill_moe_hc_post_graph.free();
        prefill_hc_pre_graph_alt.free();
        prefill_hc_post_graph_alt.free();
        prefill_moe_hc_post_graph_alt.free();
        for (auto & graph : cached_decode_attn_hc_pre_graphs) {
            graph.free();
        }
        for (auto & graph : cached_decode_ffn_hc_pre_graphs) {
            graph.free();
        }
        cached_decode_hc_post_graph.free();
        for (auto & per_layer : cached_decode_attn_graphs) {
            for (auto & graph : per_layer) graph.free();
        }
        decode_attn_cache_bytes = 0;
        for (auto & graph : cached_decode_ffn_graphs) graph.free();
        cached_decode_output_graph.free();
        cached_dynamic_output_alloc.free();
        fused_decode_graph_cache.evict_graphs();
        fused_verify_graph_cache.destroy();
        fused_capture_graph_cache.destroy();
        decode_shared_inputs.free();
    }

    // A completed layer-major prefill (heterogeneous or standard) no longer
    // needs any batch-width graph arenas. Retire them before decode or
    // speculative verification builds its graphs; weights, HC mirrors, KV,
    // and captured features are owned by other objects and remain resident.
    void release_prefill_scratch() {
        for (auto & alloc : cached_attn_allocs) {
            alloc.free();
        }
        release_serial_prefill_arena();
        prefill_hc_pre_graph.free();
        prefill_hc_post_graph.free();
        prefill_moe_hc_post_graph.free();
        prefill_hc_pre_graph_alt.free();
        prefill_hc_post_graph_alt.free();
        prefill_moe_hc_post_graph_alt.free();
        scratch.clear();
    }

    // The index selection store is sized with the cache (create_deepseek4_cache)
    // and survives a re-initialization for another layer range.
    void reset(bool keep_index_selection = false) {
        for (auto & alloc : cached_attn_allocs) {
            alloc.free();
        }
        cached_attn_allocs.clear();
        release_serial_prefill_arena();
        for (auto & graph : cached_decode_attn_hc_pre_graphs) {
            graph.free();
        }
        cached_decode_attn_hc_pre_graphs.clear();
        for (auto & graph : cached_decode_ffn_hc_pre_graphs) {
            graph.free();
        }
        cached_decode_ffn_hc_pre_graphs.clear();
        cached_decode_hc_post_graph.free();
        prefill_hc_pre_graph.free();
        prefill_hc_post_graph.free();
        prefill_moe_hc_post_graph.free();
        prefill_hc_pre_graph_alt.free();
        prefill_hc_post_graph_alt.free();
        prefill_moe_hc_post_graph_alt.free();
        for (auto & per_layer : cached_decode_attn_graphs) {
            for (auto & graph : per_layer) {
                graph.free();
            }
        }
        cached_decode_attn_graphs.clear();
        decode_attn_cache_bytes = 0;
        decode_attn_cache_budget = 0;
        decode_attn_cache_max_entry = 0;
        for (auto & graph : cached_decode_ffn_graphs) {
            graph.free();
        }
        cached_decode_ffn_graphs.clear();
        cached_decode_output_graph.free();
        cached_dynamic_output_alloc.free();
        fused_decode_graph_cache.destroy();
        fused_verify_graph_cache.destroy();
        fused_capture_graph_cache.destroy();
        decode_shared_inputs.free();
        reset_hc_layer_weights_cpu(hc_layer_weights);
        reset_hc_weights_cpu(hc_output_weights);
        reset_hash_routing_tables_cpu(hash_routing_tables);
        scratch.clear();
        engram_apply.release();
        if (!keep_index_selection) index_selection.free();
        owner_weights = nullptr;
        owner_ctx = nullptr;
        backend = nullptr;
        device = -1;
        layer_begin = -1;
        layer_end = -1;
        owns_output = false;
    }
};

// The cached decode attention graphs are keyed by (layer, shape) and the shape
// advances with every compressor stride, so a token-wise exact prefill or a
// long decode walks through shapes that do not recur until the next request.
// Twenty of them per layer (43 layers, 4-16 MiB each) exceed what the target
// GPU has left next to the hot experts and the drafter in the heterogeneous
// layout, and the out-of-memory retry in the attention path then discards
// every warm graph on the device. Bound the cache by bytes instead: a quarter
// of the target GPU's free memory when the first graph is cached
// (LUCE_DS4_DECODE_ATTN_CACHE_MB overrides), evicting the least recently
// used shape across all layers. A quarter, not half: the captured graph
// executables, the verify slots and the prefill scratch share that headroom,
// and half of it still left a 9.5k-token exact prefill at 370 MiB free.
static size_t ds4_decode_attn_cache_budget(DeepSeek4LayerRangeCache & rc) {
    if (rc.decode_attn_cache_budget != 0) {
        return rc.decode_attn_cache_budget;
    }
    static const long override_mb = [] {
        const char * raw = std::getenv("LUCE_DS4_DECODE_ATTN_CACHE_MB");
        return raw && *raw ? std::strtol(raw, nullptr, 10) : 0L;
    }();
    if (override_mb > 0) {
        // An explicit override is taken as given; the floor below only
        // protects the automatic budget.
        rc.decode_attn_cache_budget = (size_t) override_mb * 1024 * 1024;
    } else {
        size_t budget = 0;
        if (rc.device >= 0 && rc.backend && ggml_backend_is_cuda(rc.backend)) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            ggml_backend_cuda_get_device_memory(rc.device, &free_bytes, &total_bytes);
            (void) total_bytes;
            budget = free_bytes / 4;
        }
        constexpr size_t kMinBudget = (size_t) 256 * 1024 * 1024;
        rc.decode_attn_cache_budget = std::max(budget, kMinBudget);
    }
    std::fprintf(stderr,
                 "[deepseek4] decode attention graph cache budget %.1f MiB\n",
                 rc.decode_attn_cache_budget / (1024.0 * 1024.0));
    return rc.decode_attn_cache_budget;
}

// Evict the least recently used cached decode attention graphs until
// `incoming_bytes` more fit the budget. The newest graph of `keep_layer`
// (the one just built, always the back of its layer) is never chosen; every
// other graph, including older ones of the same layer, is a candidate.
// Erasing an older entry of that layer shifts the kept graph left, so it is
// identified as the back on every pass rather than by a fixed index.
static void ds4_decode_attn_cache_trim(
        DeepSeek4LayerRangeCache & rc,
        size_t incoming_bytes,
        const std::vector<DeepSeek4CachedDecodeAttnGraph> * keep_layer) {
    const size_t budget = ds4_decode_attn_cache_budget(rc);
    const auto quality_needs_room = [&] {
        const auto *tracked = sequence_quality_allocation;
        if (!tracked) return false;
        // Include all currently retained context metadata as well as actual
        // backend payload. Reserve half the private quota for fixed state,
        // FFN/output graphs and the next graph's construction peak.
        size_t cache_bytes = 0;
        for (const auto &layer : rc.cached_decode_attn_graphs)
            for (const auto &entry : layer)
                cache_bytes += entry.device_bytes +
                    (entry.sg.ctx ? ggml_get_mem_size(entry.sg.ctx) : 0);
        const size_t used = tracked->host + tracked->device;
        const size_t noncache = used - std::min(used, cache_bytes);
        const size_t remaining = noncache < tracked->limit ? tracked->limit - noncache : 0;
        const size_t cache_limit = std::min(tracked->limit / 2, remaining);
        const size_t incoming = std::max(incoming_bytes, size_t(16) << 20) +
            ds4_cached_q1_attn_meta_size();
        return cache_bytes > cache_limit || incoming > cache_limit - std::min(cache_bytes, cache_limit);
    };
    while (rc.decode_attn_cache_bytes + incoming_bytes > budget || quality_needs_room()) {
        std::vector<DeepSeek4CachedDecodeAttnGraph> * victim_layer = nullptr;
        size_t victim_index = 0;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (auto & per_layer : rc.cached_decode_attn_graphs) {
            for (size_t i = 0; i < per_layer.size(); ++i) {
                if (&per_layer == keep_layer && i + 1 == per_layer.size()) {
                    continue;
                }
                if (per_layer[i].last_use < oldest) {
                    oldest = per_layer[i].last_use;
                    victim_layer = &per_layer;
                    victim_index = i;
                }
            }
        }
        if (!victim_layer) {
            break;
        }
        auto & victim = (*victim_layer)[victim_index];
        if (victim.backend) {
            ggml_backend_synchronize(victim.backend);
        }
        rc.decode_attn_cache_bytes -=
            std::min(rc.decode_attn_cache_bytes, victim.device_bytes);
        ++rc.decode_attn_cache_evictions;
        victim.free();
        victim_layer->erase(victim_layer->begin() + (std::ptrdiff_t) victim_index);
    }
}

static ggml_tensor * ds4_fused_hc_base_f32(ggml_context * ctx, ggml_tensor * base) {
    if (!base) return nullptr;
    ggml_tensor * b = base;
    if (b->type != GGML_TYPE_F32) {
        b = ggml_cast(ctx, b, GGML_TYPE_F32);
    }
    return ggml_reshape_1d(ctx, b, ggml_nelements(b));
}

static ggml_tensor * ds4_build_fused_hc_pre(
        ggml_context * ctx,
        const DeepSeek4Weights & w,
        ggml_tensor * hc_flat,          // [n_embd*n_hc,n_tokens] contiguous f32
        ggml_tensor * fn,
        ggml_tensor * base,
        const HcWeightsCpu & cw,
        ggml_tensor ** out_split, int projection_columns = 0,
        const float *sizing_scales = nullptr) {
    if (!fn || !base || (!sizing_scales && (!cw.loaded || cw.scale_data.size() < 3))) return nullptr;
    const float *scales = sizing_scales ? sizing_scales : cw.scale_data.data();
    const int mix_dim = 2 * w.n_hc + w.n_hc * w.n_hc;
    const int64_t n_tokens = hc_flat->ne[1];
    ggml_tensor * normed = ggml_rms_norm(ctx, hc_flat, w.hc_eps);
    ggml_tensor * mix = ds4_mul_mat_columns(ctx, fn, normed, projection_columns);
    mix = n_tokens == 1
        ? ggml_reshape_1d(ctx, mix, mix_dim)
        : ggml_reshape_2d(ctx, mix, mix_dim, n_tokens);
    ggml_tensor * base_f32 = ds4_fused_hc_base_f32(ctx, base);
    ggml_tensor * pre = ggml_ds4_hc_pre(ctx, mix, base_f32, hc_flat,
                                        w.n_hc, w.n_hc_sinkhorn_iter,
                                        scales[0], scales[1], scales[2]);
    if (n_tokens == 1) {
        *out_split = ggml_view_1d(
            ctx, pre, mix_dim, (size_t) w.n_embd * sizeof(float));
        return ggml_view_1d(ctx, pre, w.n_embd, 0);
    }
    *out_split = ggml_view_2d(
        ctx, pre, mix_dim, n_tokens, pre->nb[1],
        (size_t) w.n_embd * sizeof(float));
    return ggml_view_2d(ctx, pre, w.n_embd, n_tokens, pre->nb[1], 0);
}

// Staggered pre-mix in a graph (see ds4_hc_collapse): per token, the sum of
// the HC copies of hc [n_embd*n_hc, T] weighted by pre [n_hc, T], the
// previous sub-block's pre coefficients. A null pre is the identity mix that
// precedes the first layer (copy 0).
static ggml_tensor * ds4_build_hc_collapse(ggml_context * ctx, ggml_tensor * hc,
                                           ggml_tensor * pre, int n_embd, int n_hc) {
    const int64_t n_tokens = hc->ne[1];
    if (!pre) {
        return ggml_cont(ctx, ggml_view_2d(ctx, hc, n_embd, n_tokens, hc->nb[1], 0));
    }
    // LUCE_DS4_FUSE_COLLAPSE=1: one kernel with the same rounding instead of a
    // mul, a transpose and a 4-wide sum_rows (test_ds4_fused_ops_cuda).
    static const bool fused_collapse = ds4_env_flag("LUCE_DS4_FUSE_COLLAPSE");
    if (fused_collapse && hc->nb[0] == sizeof(float) && pre->nb[0] == sizeof(float) &&
        pre->ne[0] == n_hc && hc->ne[0] == (int64_t) n_embd * n_hc && ggml_n_dims(pre) <= 2) {
        return ggml_ds4_hc_collapse(ctx, hc, ggml_n_dims(pre) == 1
            ? ggml_reshape_2d(ctx, pre, n_hc, 1) : pre, n_hc);
    }
    ggml_tensor * hc3 = ggml_reshape_3d(ctx, hc, n_embd, n_hc, n_tokens);
    ggml_tensor * weighted = ggml_mul(
        ctx, hc3, ggml_reshape_3d(ctx, ggml_cont(ctx, pre), 1, n_hc, n_tokens));
    ggml_tensor * summed = ggml_sum_rows(
        ctx, ggml_cont(ctx, ggml_permute(ctx, weighted, 1, 0, 2, 3)));
    return ggml_reshape_2d(ctx, summed, n_embd, n_tokens);
}

// The pre coefficients of an HC split ([mix_dim] or [mix_dim, T]).
static ggml_tensor * ds4_hc_split_pre(ggml_context * ctx, ggml_tensor * split, int n_hc) {
    return ggml_view_2d(ctx, split, n_hc, split->ne[1], split->nb[1], 0);
}

static ggml_tensor * ds4_build_hash_routing_weights(
        ggml_context *ctx, const DeepSeek4Weights &w, const DeepSeek4Layer &L,
        ggml_tensor *ffn_normed, ggml_tensor *hash_ids, int n_tokens,
        int projection_columns = 0) {
    ggml_tensor * logits = ds4_mul_mat_columns(ctx,L.ffn_gate_inp,ffn_normed,projection_columns);
    ggml_tensor * probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits));

    const int n_used = (int) hash_ids->ne[0];
    GGML_ASSERT(n_used > 0 && n_used <= w.n_expert_used);
    ggml_tensor * probs_3d = ggml_reshape_3d(
        ctx, probs, 1, w.n_expert, n_tokens);
    ggml_tensor * weights = ggml_get_rows(ctx, probs_3d, hash_ids);
    weights = ggml_reshape_2d(ctx, weights, n_used, n_tokens);
    ggml_tensor * w_sum = ggml_sum_rows(ctx, weights);
    w_sum = ggml_clamp(ctx, w_sum, 6.103515625e-5f, INFINITY);
    weights = ggml_div(ctx, weights, w_sum);
    if (w.expert_weight_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, w.expert_weight_scale);
    }

    return weights;
}

static ggml_tensor * ds4_build_hash_routed_ffn(
        ggml_context * ctx,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        ggml_tensor * ffn_normed,
        ggml_tensor * hash_ids,
        int n_tokens, ggml_tensor *adaptive_rows, ggml_tensor **routing_out,
        const luce::deepseek4::AdaptiveFfnGraphBindings *cohort_binding) {
    if (w.adaptive_runtime && (!L.adaptive_expert_pointers || !L.adaptive_expert_formats))
        throw std::logic_error("adaptive hash FFN requires resident expert bindings");
    ggml_tensor * shared_out = build_shared_ffn(ctx, ffn_normed, w, L,cohort_binding?4:0,cohort_binding != nullptr);
    const int n_used = int(hash_ids->ne[0]);
    const int n_ff_exp = w.n_ff_exp;
    ggml_tensor *cur_3d = ggml_reshape_3d(ctx, ffn_normed, w.n_embd, 1, n_tokens);
    ggml_tensor *weights = ds4_build_hash_routing_weights(
        ctx, w, L, ffn_normed, hash_ids, n_tokens, cohort_binding?4:0);

    if (routing_out) *routing_out = weights;

    if (cohort_binding) return cohort_binding->build(ctx,ffn_normed,hash_ids,
        weights,shared_out,n_ff_exp,w.swiglu_clamp_exp);
    if (n_tokens<=5 && L.adaptive_expert_pointers && L.adaptive_expert_formats) {
        return luce::deepseek4::AdaptiveFfnGraphBindings{
            L.adaptive_expert_pointers, L.adaptive_expert_formats,
            L.adaptive_expert_usage, adaptive_rows}.build(
                ctx, ffn_normed, hash_ids, weights, shared_out,
                n_ff_exp, w.swiglu_clamp_exp);
    }

    if (n_tokens > 5 && L.adaptive_expert_pointers && L.adaptive_expert_formats) {
        return ggml_ds41_bulk_ffn(ctx, ffn_normed, hash_ids, weights,
            L.adaptive_expert_pointers, L.adaptive_expert_formats, shared_out,
            n_ff_exp, w.swiglu_clamp_exp);
    }

    ggml_tensor * gate_e = ggml_mul_mat_id(ctx, L.ffn_gate_exps, cur_3d, hash_ids);
    ggml_tensor * up_e = ggml_mul_mat_id(ctx, L.ffn_up_exps, cur_3d, hash_ids);
    ggml_mul_mat_set_mixed_mmq(gate_e, w.mixed_mmq_policy);
    ggml_mul_mat_set_mixed_mmq(up_e, w.mixed_mmq_policy);
    gate_e = ggml_reshape_3d(ctx, gate_e, n_ff_exp, n_used, n_tokens);
    up_e = ggml_reshape_3d(ctx, up_e, n_ff_exp, n_used, n_tokens);
    ggml_tensor * mid_e = build_clamped_swiglu(ctx, gate_e, up_e, w.swiglu_clamp_exp);
    ggml_tensor * down_e = ggml_mul_mat_id(ctx, L.ffn_down_exps, mid_e, hash_ids);
    ggml_mul_mat_set_mixed_mmq(down_e, w.mixed_mmq_policy);
    down_e = ggml_reshape_3d(ctx, down_e, w.n_embd, n_used, n_tokens);

    if (ds4_moe_fused_combine_enabled()) {
        return ggml_ds4_moe_fused_combine_shared(ctx, down_e, weights, shared_out);
    }

    ggml_tensor * weights_3d = ggml_reshape_3d(
        ctx, weights, 1, n_used, n_tokens);
    ggml_tensor * routed_out = ggml_mul(ctx, down_e, weights_3d);
    if (n_tokens == 1) {
        // Preserve the established q=1 graph and reduction order.
        routed_out = ggml_cont(ctx, ggml_permute(ctx, routed_out, 1, 0, 2, 3));
        routed_out = ggml_sum_rows(ctx, routed_out);
        routed_out = ggml_reshape_2d(ctx, routed_out, w.n_embd, 1);
    } else {
        ggml_tensor * sum_shape = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, w.n_embd, 1, n_tokens);
        routed_out = ggml_repeat_back(ctx, routed_out, sum_shape);
        routed_out = ggml_reshape_2d(
            ctx, routed_out, w.n_embd, n_tokens);
    }
    return ggml_add(ctx, shared_out, routed_out);
}

static ggml_tensor *ds4_build_fast_prefill_ffn(ggml_context *ctx,const DeepSeek4Weights &w,
        const DeepSeek4Layer &L,ggml_tensor *input,ggml_tensor *hash_ids,ggml_tensor *bias,
        int rows,ServingProfile profile,ggml_tensor *journal,ggml_tensor **completion) {
    if(profile==ServingProfile::full || rows<6 || !journal || !completion ||
       !L.adaptive_profile_pointers || !L.adaptive_profile_formats)
        throw std::invalid_argument("fast prefill requires bulk rows, profile banks and a private journal");
    ggml_tensor *ids=nullptr,*routing=nullptr;
    if(hash_ids) {
        ids=hash_ids;routing=ds4_build_hash_routing_weights(ctx,w,L,input,ids,rows);
    } else {
        const auto selected=build_moe_routing(ctx,input,w,L,rows,bias);
        ids=selected.selected;routing=selected.weights;
    }
    input=ggml_is_contiguous(input)?input:ggml_cont(ctx,input);
    ids=ggml_is_contiguous(ids)?ids:ggml_cont(ctx,ids);
    routing=ggml_is_contiguous(routing)?routing:ggml_cont(ctx,routing);
    if(profile==ServingProfile::fast_1bit)ggml_set_output(ids);
    auto *shared=build_shared_ffn(ctx,input,w,L);
    auto *out=ggml_ds41_bulk_profiled_ffn(ctx,input,ids,routing,L.adaptive_profile_pointers,
        L.adaptive_profile_formats,shared,w.n_ff_exp,w.swiglu_clamp_exp,w.n_expert,int(profile));
    *completion=ggml_ds41_prefill_profile_capture(ctx,out,input,ids,routing,journal,
        L.adaptive_profile_formats,w.n_expert);
    return out;
}

PackedPrefillFfnGraph deepseek4_define_packed_prefill_ffn(
        ggml_context *ctx, ggml_cgraph *graph, const DeepSeek4Weights &w, int layer,
        const PackedPrefillFfnSegment *segments, size_t count,
        std::shared_ptr<const void> version_lease) {
    validate_packed_prefill_segments(segments, count);
    if (!ctx || !graph || !version_lease || layer < 0 || layer >= w.n_layer ||
        size_t(layer) >= w.layers.size() || w.n_embd != 5120 ||
        w.n_expert_used != 6 || ds4_effective_expert_count(w) != 6 || w.moe_hybrid)
        throw std::invalid_argument("unsupported packed prefill layer/snapshot");
    const auto &L = w.layers[size_t(layer)];
    if (!L.adaptive_expert_pointers || !L.adaptive_expert_formats || !L.ffn_norm ||
        w.n_expert < 6 || w.n_expert > 4096 || L.adaptive_expert_pointers->ne[0] != w.n_expert ||
        !L.ffn_gate_inp || !L.ffn_gate_shexp || !L.ffn_up_shexp || !L.ffn_down_shexp)
        throw std::invalid_argument("packed prefill requires canonical adaptive/shared weights");
    const bool hash = layer < w.n_hash_layer && L.ffn_gate_tid2eid;
    std::array<PackedPrefillFfnPrepared, 4> prepared{};
    for (size_t i = 0; i < count; ++i) {
        if (bool(segments[i].hash_ids) != hash)
            throw std::invalid_argument("packed prefill hash IDs do not match layer routing");
        auto &p = prepared[i]; p.segment = segments[i];
        const int rows = int(segments[i].input->ne[1]);
        p.normalized = build_rms_norm(ctx, segments[i].input, L.ffn_norm, w.rms_eps);
        p.normalized = ggml_is_contiguous(p.normalized) ? p.normalized : ggml_cont(ctx, p.normalized);
        // Routing/capture remain per member; dense shared projections are packed below.
        if (hash) {
            p.ids = segments[i].hash_ids;
            p.routing = ds4_build_hash_routing_weights(ctx, w, L, p.normalized, p.ids, rows);
        } else {
            auto routing = build_moe_routing(ctx, p.normalized, w, L, rows);
            p.ids = routing.selected; p.routing = routing.weights;
        }
        if (!ggml_is_contiguous(p.ids)) p.ids = ggml_cont(ctx, p.ids);
        if (!ggml_is_contiguous(p.routing)) p.routing = ggml_cont(ctx, p.routing);

    }
    ggml_tensor *packed_input=nullptr;
    for(size_t i=0;i<count;++i)packed_input=packed_input
        ? ggml_concat(ctx,packed_input,prepared[i].normalized,1) : prepared[i].normalized;
    // One gate/up/down graph, same weight/activation/result precision policy;
    // GEMM column geometry changes. Reuse this concat directly in the bulk op.
    ggml_tensor *packed_shared=build_shared_ffn(ctx,packed_input,w,L);
    if(!ggml_is_contiguous(packed_shared))packed_shared=ggml_cont(ctx,packed_shared);
    size_t first=0;
    for(size_t i=0;i<count;++i){
        const int64_t rows=segments[i].input->ne[1];
        prepared[i].shared=count==1?packed_shared:ggml_view_2d(ctx,packed_shared,
            w.n_embd,rows,packed_shared->nb[1],first*packed_shared->nb[1]);
        first+=size_t(rows);
    }
    bool profiles=false;
    for(size_t i=0;i<count;++i)profiles |= segments[i].serving_profile!=ServingProfile::full;
    return define_packed_prefill_ffn_graph(ctx, graph, prepared.data(), count,
        profiles?L.adaptive_profile_pointers:L.adaptive_expert_pointers,
        profiles?L.adaptive_profile_formats:L.adaptive_expert_formats,w.n_ff_exp,
        w.swiglu_clamp_exp,std::move(version_lease),packed_input,packed_shared,
        profiles?w.n_expert:0);
}

static bool ds4_fused_ensure_fn_mirrors(
        DeepSeek4FusedDecodeCache & fc,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const std::vector<HcLayerWeightsCpu> & hc_weights,
        const HcWeightsCpu & hc_out_weights) {
    // The staggered pre-mix has no output HC projection (the head collapses
    // with the last FFN's coefficients).
    const bool has_output_hc = !w.hc_staggered_pre;
    const auto shared=ds4_shared_hc(w);
    std::lock_guard<std::mutex> lock(shared->mutex);
    auto use=[&](const std::shared_ptr<DeepSeek4SharedHcDeviceMirrors>&mirror) {
        fc.fn_owner=mirror;fc.fn_ctx=mirror->ctx;fc.fn_buf=mirror->buf;
        fc.fn_attn=mirror->attn;fc.fn_ffn=mirror->ffn;fc.fn_out=mirror->output;
    };
    auto existing=shared->device.find(backend);
    if(existing!=shared->device.end()){if(fc.fn_owner!=existing->second)use(existing->second);return true;}
    if (fc.fn_owner && fc.fn_owner->generation==shared->generation && fc.fn_ctx && fc.fn_buf && fc.fn_attn.size() == (size_t) w.n_layer &&
        (fc.fn_out || !has_output_hc)) {
        return true;
    }
    const int64_t hc_dim = (int64_t) w.n_embd * w.n_hc;
    const int64_t mix_dim = 2 * (int64_t) w.n_hc + (int64_t) w.n_hc * w.n_hc;
    if (hc_weights.size() != (size_t) w.n_layer) {
        return false;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const auto & attn = hc_weights[(size_t) il].attn.fn_data;
        const auto & ffn = hc_weights[(size_t) il].ffn.fn_data;
        if ((int64_t) attn.size() != hc_dim * mix_dim ||
            (int64_t) ffn.size() != hc_dim * mix_dim) {
            return false;
        }
    }
    if (has_output_hc && (int64_t) hc_out_weights.fn_data.size() != hc_dim * w.n_hc) {
        return false;
    }

    if(!fc.fn_owner) {
        if(fc.fn_buf)quality_buffer_free(fc.fn_buf);
        if(fc.fn_ctx)quality_ggml_free(fc.fn_ctx);
    }
    fc.fn_owner.reset();fc.fn_buf=nullptr;fc.fn_ctx=nullptr;
    auto mirror=std::make_shared<DeepSeek4SharedHcDeviceMirrors>();
    mirror->backend=backend;mirror->generation=shared->generation;
    ggml_init_params params{};
    params.mem_size = ggml_tensor_overhead() * (size_t) (2 * w.n_layer + 4) + 4096;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    mirror->ctx = quality_ggml_init(params);
    if (!mirror->ctx) return false;
    mirror->attn.assign((size_t) w.n_layer, nullptr);
    mirror->ffn.assign((size_t) w.n_layer, nullptr);
    for (int il = 0; il < w.n_layer; ++il) {
        mirror->attn[(size_t) il] = ggml_new_tensor_2d(mirror->ctx, hc_weights[size_t(il)].attn.fn_data.type(), hc_dim, mix_dim);
        mirror->ffn[(size_t) il] = ggml_new_tensor_2d(mirror->ctx, hc_weights[size_t(il)].ffn.fn_data.type(), hc_dim, mix_dim);
        // Preserve HC source identity for narrowly scoped backend dispatch.
        ggml_set_name(mirror->attn[(size_t) il], w.layers[size_t(il)].hc_attn_fn->name);
        ggml_set_name(mirror->ffn[(size_t) il], w.layers[size_t(il)].hc_ffn_fn->name);
    }
    mirror->output = has_output_hc
        ? ggml_new_tensor_2d(mirror->ctx, hc_out_weights.fn_data.type(), hc_dim, w.n_hc) : nullptr;
    mirror->buf = quality_alloc_ctx(mirror->ctx, backend);
    if (!mirror->buf) {
        quality_ggml_free(mirror->ctx);
        mirror->ctx = nullptr;
        return false;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const auto & a = hc_weights[(size_t) il].attn.fn_data;
        const auto & f = hc_weights[(size_t) il].ffn.fn_data;
        ggml_backend_tensor_set(mirror->attn[(size_t) il], a.data(), 0, a.nbytes());
        ggml_backend_tensor_set(mirror->ffn[(size_t) il], f.data(), 0, f.nbytes());
    }
    if (has_output_hc) {
        const auto & o = hc_out_weights.fn_data;
        ggml_backend_tensor_set(mirror->output, o.data(), 0, o.nbytes());
    }
    ggml_backend_synchronize(backend); // Publish only a fully uploaded immutable owner.
    shared->device.emplace(backend,mirror);
    use(mirror);
    return true;
}

bool deepseek4_prepare_shared_hc_mirrors(ggml_backend_t backend,const DeepSeek4Weights &w) {
    std::vector<HcLayerWeightsCpu> weights(size_t(w.n_layer));HcWeightsCpu output;
    for(int i=0;i<w.n_layer;++i){const auto&layer=w.layers[size_t(i)];
        if(!load_hc_weights_cpu(weights[size_t(i)].attn,layer.hc_attn_fn,layer.hc_attn_scale,layer.hc_attn_base,w,backend) ||
           !load_hc_weights_cpu(weights[size_t(i)].ffn,layer.hc_ffn_fn,layer.hc_ffn_scale,layer.hc_ffn_base,w,backend))return false;
    }
    if(!w.hc_staggered_pre && !load_hc_weights_cpu(output,w.output_hc_fn,w.output_hc_scale,w.output_hc_base,w,backend))return false;
    DeepSeek4FusedDecodeCache temporary;
    const bool ok=ds4_fused_ensure_fn_mirrors(temporary,backend,w,weights,output);
    temporary.destroy();return ok;
}

static bool ds4_prefill_hc_pre_borrow_supported(const DeepSeek4Weights &w,
        bool hip_backend) {
    return hip_backend && w.n_embd == 5120 && w.n_hc == 4;
}

static bool ds4_prefill_hc_post_inplace(const DeepSeek4Weights &w, int tokens,
        bool hip_backend) {
    return w.n_hc == 4 && tokens >= 64 && hip_backend &&
        ds4_env_flag("LUCE_DS41_HC_POST_INPLACE");
}

static constexpr size_t ds4_prefill_hc_pre_metadata = 8 * 1024 * 1024;
static constexpr size_t ds4_prefill_hc_post_metadata = 4 * 1024 * 1024;

static void ds4_define_prefill_hc_pre_input(DeepSeek4PrefillHcPreGraph &out,
        const DeepSeek4Weights &w, int tokens) {
    out.sg.inp_embed = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32,
        int64_t(w.n_embd) * w.n_hc, tokens);
    ggml_set_input(out.sg.inp_embed);
}

static void ds4_define_prefill_hc_pre(DeepSeek4PrefillHcPreGraph &out,
        const DeepSeek4Weights &w, ggml_tensor *fn_weights, ggml_tensor *base,
        const float *scale_data, int n_tokens, bool staggered_pre) {
    const int64_t mix_dim = 2 * (int64_t)w.n_hc + (int64_t)w.n_hc * w.n_hc;
    ggml_tensor * normed = ggml_rms_norm(
        out.sg.ctx, out.sg.inp_embed, w.hc_eps);
    ggml_tensor * mix = ggml_mul_mat(out.sg.ctx, fn_weights, normed);
    mix = ggml_reshape_2d(out.sg.ctx, mix, mix_dim, n_tokens);
    ggml_tensor * base_f32 = ds4_fused_hc_base_f32(out.sg.ctx, base);
    ggml_tensor * pre = ggml_ds4_hc_pre(
        out.sg.ctx, mix, base_f32, out.sg.inp_embed, w.n_hc,
        w.n_hc_sinkhorn_iter, scale_data[0], scale_data[1], scale_data[2]);
    // The HC op packs working+split in one row.  Materialize both views on
    // device so subsequent graph-to-graph copies have identical contiguous
    // layouts; ggml_backend_tensor_copy deliberately rejects strided copies.
    // With the staggered pre-mix the input collapses with the previous
    // sub-block's coefficients instead (see ds4_hc_collapse).
    if (staggered_pre) {
        out.prev_pre = ggml_new_tensor_2d(out.sg.ctx, GGML_TYPE_F32, w.n_hc, n_tokens);
        ggml_set_input(out.prev_pre);
        ggml_tensor *collapsed = ds4_build_hc_collapse(
            out.sg.ctx, out.sg.inp_embed, out.prev_pre, w.n_embd, w.n_hc);
        // Only the fused mode owns this exact contiguous F32 result. Other
        // collapse implementations retain their existing materialization.
        const bool owned_collapse = collapsed->op == GGML_OP_DS4_HC &&
            ggml_get_op_params_i32(collapsed, 0) == 6 &&
            collapsed->type == GGML_TYPE_F32 && ggml_is_contiguous(collapsed) &&
            !collapsed->view_src && collapsed->ne[0] == w.n_embd &&
            collapsed->ne[1] == n_tokens && collapsed->ne[2] == 1 && collapsed->ne[3] == 1;
        out.sg.hidden_states = owned_collapse ? collapsed : ggml_cont(out.sg.ctx, collapsed);
    } else {
        out.sg.hidden_states = ggml_cont(out.sg.ctx, ggml_view_2d(
            out.sg.ctx, pre, w.n_embd, n_tokens, pre->nb[1], 0));
    }
    out.split = ggml_cont(out.sg.ctx, ggml_view_2d(
        out.sg.ctx, pre, mix_dim, n_tokens, pre->nb[1],
        (size_t)w.n_embd * sizeof(float)));

    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 4096, false);
    ggml_set_output(out.sg.hidden_states);
    ggml_set_output(out.split);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.split);
}

static bool build_prefill_hc_pre_graph(
        DeepSeek4PrefillHcPreGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        ggml_tensor * fn_weights,
        ggml_tensor * base,
        const float * scale_data,
        int layer_idx,
        bool ffn,
        int n_tokens,
        bool staggered_pre = false,
        const ggml_tensor * borrowed_source = nullptr) {
    if (!backend || !fn_weights || !base || !scale_data || n_tokens <= 0) {
        return false;
    }
    // Snapshot while the old graph's tensor headers and buffers are alive.
    // If reset_graph already retired those headers, retained gallocr spans
    // still prevent borrowing storage that this very allocator may overwrite.
    out.snapshot_arena_spans();
    const auto old_graph_buffers = out.arena_spans;
    // A tensor header can itself live in the graph metadata being reset.
    // Snapshot it first, and reject a source in this allocator's storage before
    // any reset/free can invalidate either its metadata or its backend buffer.
    ggml_tensor borrowed_snapshot{};
    if (borrowed_source) {
        borrowed_snapshot = *borrowed_source;
        const auto address = reinterpret_cast<std::uintptr_t>(borrowed_snapshot.data);
        const auto bytes = ggml_nbytes(&borrowed_snapshot);
        if (bytes > std::numeric_limits<std::uintptr_t>::max() - address) return false;
        for (const auto & span : old_graph_buffers) {
            if (span.bytes > std::numeric_limits<std::uintptr_t>::max() - span.address ||
                (address < span.address + span.bytes && span.address < address + bytes)) {
                std::fprintf(stderr,"[deepseek4] HC-pre borrow source overlaps its old graph arena\n");
                return false;
            }
        }
        borrowed_source = &borrowed_snapshot;
    }
    if ((out.owner_ctx && out.owner_ctx != w.ctx) ||
        (out.backend && out.backend != backend)) {
        out.free();
    } else {
        // Keep the largest scratch buffer while replacing layer-specific graph
        // metadata and tensor handles.
        out.reset_graph();
    }

    ggml_init_params params{};
    params.mem_size = ds4_prefill_hc_pre_metadata;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = quality_ggml_init(params);
    if (!out.sg.ctx) return false;

    ds4_define_prefill_hc_pre_input(out, w, n_tokens);
    try {
        out.borrowed_input = borrowed_source &&
            ds4_prefill_hc_pre_borrow_supported(w, ds4_backend_is_hip(backend)) &&
            luce::common::bind_hc_borrowed_input(
                backend, out.sg.inp_embed, borrowed_source, old_graph_buffers);
    } catch (const luce::common::HcInputBindingError & error) {
        std::fprintf(stderr,"[deepseek4] %s\n",error.what());
        out.free();
        return false;
    }
    if (out.borrowed_input) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
            std::fprintf(stderr,"[deepseek4] read-only HC-pre borrowed input active\n");
    }

    ds4_define_prefill_hc_pre(out, w, fn_weights, base, scale_data, n_tokens, staggered_pre);
    if (!out.sg.alloc) {
        out.sg.alloc = ds4_prefill_new_allocator(
            ggml_backend_get_default_buffer_type(backend));
    }
    if (!out.sg.alloc || !ds4_prefill_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.n_tokens = n_tokens;
    out.layer_idx = layer_idx;
    out.ffn = ffn;
    return true;
}

static void ds4_retire_hc_pre_borrowers(DeepSeek4LayerRangeCache &runtime) {
    for (auto *pre : {&runtime.prefill_hc_pre_graph,&runtime.prefill_hc_pre_graph_alt}) {
        if (pre->borrowed_input) pre->reset_graph();
    }
}

static void ds4_define_prefill_hc_post_inputs(DeepSeek4PrefillHcPostGraph &out,
        const DeepSeek4Weights &w, int n_tokens, bool owner_join) {
    const int64_t hc_dim = (int64_t)w.n_embd * w.n_hc;
    const int64_t mix_dim = 2 * (int64_t)w.n_hc +
                            (int64_t)w.n_hc * w.n_hc;
    out.residual_hc = ggml_new_tensor_2d(
        out.sg.ctx, GGML_TYPE_F32, hc_dim, n_tokens);
    out.block_out = ggml_new_tensor_2d(
        out.sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    if (owner_join) {
        out.block_out_cold = ggml_new_tensor_2d(
            out.sg.ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    }
    out.split = ggml_new_tensor_2d(
        out.sg.ctx, GGML_TYPE_F32, mix_dim, n_tokens);
    ggml_set_input(out.residual_hc);
    ggml_set_input(out.block_out);
    if (out.block_out_cold) ggml_set_input(out.block_out_cold);
    ggml_set_input(out.split);
}

static void ds4_define_prefill_hc_post_output(DeepSeek4PrefillHcPostGraph &out,
        const DeepSeek4Weights &w, ggml_tensor *hc_block_out, bool inplace) {
    out.sg.hidden_states = inplace
        ? ggml_ds4_hc_post_inplace(out.sg.ctx,out.residual_hc,hc_block_out,out.split,w.n_hc)
        : ggml_ds4_hc_post(out.sg.ctx,out.residual_hc,hc_block_out,out.split,w.n_hc);
    out.sg.gf = ggml_new_graph_custom(out.sg.ctx, 1024, false);
    ggml_set_output(out.sg.hidden_states);
    ggml_build_forward_expand(out.sg.gf, out.sg.hidden_states);
}

static bool build_prefill_hc_post_graph(
        DeepSeek4PrefillHcPostGraph & out,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        int n_tokens,
        bool owner_join = false,
        Ds4ClusterRuntime * cluster_rt = nullptr,
        const ggml_tensor * borrowed_residual = nullptr,
        luce::common::HcInputBinder binder = &ggml_backend_tensor_alloc) {
    const bool cluster_reduce = owner_join && cluster_rt && cluster_rt->size() > 1;
    const bool inplace = !owner_join && !cluster_reduce &&
        ds4_prefill_hc_post_inplace(w, n_tokens, ds4_backend_is_hip(backend));
    // The source header may itself belong to the graph being replaced. Copy
    // its metadata before retiring that graph, and reject its private storage
    // while all old buffer handles are still valid.
    ggml_tensor source_snapshot{};
    if (borrowed_residual) { source_snapshot=*borrowed_residual;borrowed_residual=&source_snapshot; }
    bool request_borrow = borrowed_residual && inplace && !owner_join && !cluster_rt;
    const auto source_matches = [&] {
        if (!request_borrow) return !out.borrowed_buffer;
        return out.borrowed_buffer == borrowed_residual->buffer &&
            out.borrowed_data == borrowed_residual->data &&
            out.borrowed_device == ggml_backend_get_device(backend) &&
            out.borrowed_type == borrowed_residual->type &&
            std::equal(out.borrowed_ne.begin(),out.borrowed_ne.end(),borrowed_residual->ne) &&
            std::equal(out.borrowed_nb.begin(),out.borrowed_nb.end(),borrowed_residual->nb);
    };
    if (out.valid() && out.owner_ctx == w.ctx && out.backend == backend &&
        out.n_tokens == n_tokens && out.owner_join == owner_join &&
        out.cluster_reduce == cluster_reduce && out.inplace == inplace && source_matches()) {
        return true;
    }
    // Snapshot only private arena spans before resetting metadata. Borrowed
    // canonical storage is never an arena alias and remains caller-owned.
    std::vector<luce::common::BorrowedInputForbiddenSpan> forbidden;
    std::vector<ggml_backend_buffer_t> private_buffers;
    const auto remember_private = [&](const ggml_tensor *t) {
        if(t && t->buffer && t->buffer!=out.borrowed_buffer) {
            private_buffers.push_back(t->buffer);forbidden.push_back({
                reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(t->buffer)),
                ggml_backend_buffer_get_size(t->buffer)});
        }
    };
    for (const ggml_tensor *t : {out.block_out,out.block_out_cold,out.split,
                               out.residual_hc,out.sg.hidden_states}) remember_private(t);
    if (out.sg.gf) for (int i=0;i<ggml_graph_n_nodes(out.sg.gf);++i) {
        const auto *node=ggml_graph_node(out.sg.gf,i);remember_private(node);
        if(node) for(const auto *src:node->src) remember_private(src);
    }
    if (borrowed_residual) {
        const auto address=reinterpret_cast<uintptr_t>(borrowed_residual->data);
        if (std::find(private_buffers.begin(),private_buffers.end(),borrowed_residual->buffer)!=private_buffers.end()) return false;
        const size_t extent=size_t(w.n_embd)*size_t(w.n_hc)*size_t(n_tokens)*sizeof(float);
        if (extent>std::numeric_limits<uintptr_t>::max()-address) return false;
        for (const auto &span:forbidden) {
            if (span.bytes>std::numeric_limits<uintptr_t>::max()-span.address ||
                (address<span.address+span.bytes && span.address<address+extent)) return false;
        }
    }
    const bool reuse_arena = out.backend == backend && out.owner_ctx == w.ctx;
    out.free(reuse_arena);
    if (!backend || n_tokens <= 0) return false;

    ggml_init_params params{};
    params.mem_size = ds4_prefill_hc_post_metadata;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out.sg.ctx = quality_ggml_init(params);
    if (!out.sg.ctx) return false;

    ds4_define_prefill_hc_post_inputs(out, w, n_tokens, owner_join);
    bool bound_borrow = false;
    try {
        bound_borrow = request_borrow && luce::common::bind_hc_borrowed_input(
            backend,out.residual_hc,borrowed_residual,forbidden,binder);
    } catch (const luce::common::HcInputBindingError &error) {
        std::fprintf(stderr,"[deepseek4-hc-post] %s\n",error.what());
        out.free();return false;
    }
    if (bound_borrow) {
        // This caller intentionally authorizes HCpost writes to the retained
        // canonical band window; construction-time binding precedes gallocr.
        out.borrowed_buffer=borrowed_residual->buffer;
        out.borrowed_data=borrowed_residual->data;
        out.borrowed_device=ggml_backend_get_device(backend);
        out.borrowed_type=borrowed_residual->type;
        std::copy_n(borrowed_residual->ne,4,out.borrowed_ne.begin());
        std::copy_n(borrowed_residual->nb,4,out.borrowed_nb.begin());
    }

    ggml_tensor * hc_block_out = out.block_out_cold
        ? ggml_add(out.sg.ctx, out.block_out, out.block_out_cold)
        : out.block_out;
    if (cluster_reduce) {
        // The bf16 prefill wire needs a device scratch of n elements.
        std::string scratch_err;
        if (!cluster_rt->ensure_scratch(backend, (size_t) w.n_embd * (size_t) n_tokens, &scratch_err)) {
            std::fprintf(stderr, "[deepseek4-cluster] prefill scratch failed: %s\n", scratch_err.c_str());
            out.free();
            return false;
        }
        // Every rank holds the routed partial of the experts it owns (rank 0's
        // also carries the shared expert): one in-graph all-reduce makes the
        // FFN output whole before HC-post, on the backend stream.
        hc_block_out = ds4_cluster_allreduce_node(out.sg.ctx, ggml_cont(out.sg.ctx, hc_block_out), *cluster_rt, /*inplace=*/true);
        if (!hc_block_out) {
            out.free();
            return false;
        }
    }
    ds4_define_prefill_hc_post_output(out, w, hc_block_out, inplace);
    if (!out.sg.alloc) out.sg.alloc = ds4_prefill_new_allocator(
        ggml_backend_get_default_buffer_type(backend));
    if (!out.sg.alloc || !ds4_prefill_alloc_graph(out.sg.alloc, out.sg.gf)) {
        out.free();
        return false;
    }

    out.owner_ctx = w.ctx;
    out.backend = backend;
    out.n_tokens = n_tokens;
    out.owner_join = owner_join;
    out.inplace = inplace;
    GGML_ASSERT(!inplace || out.sg.hidden_states->data == out.residual_hc->data);
    out.cluster_reduce = cluster_reduce;
    return true;
}

static bool ds4_build_fused_decode_graph(
        DeepSeek4FusedDecodeCache & fc,
        DeepSeek4FusedDecodeGraph & fg,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        const std::vector<HcLayerWeightsCpu> & hc_weights,
        const HcWeightsCpu & hc_out_weights,
        const std::vector<HashRoutingTableCpu> & hash_tables,
        int kv_start,
        bool have_token_ids,
        std::vector<int64_t> && shape_key) {
    quality_step_graph_free(fg.sg);
    fg.reset_nodes();
    fg.hash_ids.assign((size_t) w.n_layer, nullptr);

    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int token_pos = kv_start;
    // The q=1 graph is smaller than the q<=5 fused verifier (which peaks near
    // 6.5 MiB on the 43-layer model).  Avoid zero-filling and retaining a
    // 192 MiB metadata vector for every compressor-boundary cache shape.
    const size_t arena_size = 32u * 1024 * 1024;
    if(w.adaptive_runtime) {
        if(fg.sg.meta_pinned_size<arena_size) {
            if(!sequence_quality_host_capacity(&fg.sg.meta_arena,arena_size))return false;
            auto ticket=ggml_backend_cuda_reserve_workspace(backend,arena_size,ggml_cuda_workspace_kind::HostGraphBuffer);
            auto owner=PinnedGraphMetadata::create(w.adaptive_runtime->owner_metadata_pool(),arena_size,std::move(ticket));
            fg.sg.meta_pinned_data=owner->data();fg.sg.meta_pinned_size=owner->size();fg.sg.meta_pinned_owner=std::move(owner);
        }
    } else if (fg.sg.meta_arena.size() < arena_size) {
        if (!sequence_quality_host_capacity(&fg.sg.meta_arena, arena_size)) return false;
        fg.sg.meta_arena.resize(arena_size);
    }
    ggml_init_params params{};
    params.mem_size = fg.sg.meta_pinned_owner?fg.sg.meta_pinned_size:fg.sg.meta_arena.size();
    params.mem_buffer = fg.sg.meta_pinned_owner?fg.sg.meta_pinned_data:fg.sg.meta_arena.data();
    params.no_alloc = true;
    fg.sg.ctx = w.adaptive_runtime?pinned_ggml_init(params,w.adaptive_runtime->owner_metadata_pool(),fg.sg.meta_pinned_owner):quality_ggml_init(params);
    if (!fg.sg.ctx) return false;
    ggml_context * ctx = fg.sg.ctx;
    fg.sg.gf = ggml_new_graph_custom(ctx, 32768, false);
    ggml_cgraph * gf = fg.sg.gf;

    fg.inp_embed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_set_input(fg.inp_embed);
    fg.i32_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6 * (int64_t) w.n_layer);
    ggml_set_input(fg.i32_bundle);
    fg.i64_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 5 * (int64_t) w.n_layer);
    ggml_set_input(fg.i64_bundle);

    // One additive score-mask bundle covering EVERY layer: [n_swa raw rows ++
    // padded comp rows]. All layers take the masked full-ring attention branch
    // so the graph topology never depends on the live raw-row count.
    int64_t mask_total = 0;
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) w.compress_ratios[il];
        int padded = 0;
        const DeepSeek4LayerCache & clc = ds4_comp_cache(cache, w, il);
        if (ratio > 0 && clc.comp_kv) {
            const int n_comp = ds4_comp_rows_used(clc.comp_kv, clc.n_comp, ratio, token_pos);
            padded = ds4_padded_comp_rows(n_comp, (int) clc.comp_kv->ne[1]);
        }
        mask_total += w.n_swa + padded;
    }
    fg.mask_bundle = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, mask_total);
    ggml_set_input(fg.mask_bundle);
    int64_t mask_off = 0;

    // hc state starts as the token embedding replicated into every stream
    ggml_tensor * hc_cur = ggml_repeat_4d(ctx, fg.inp_embed, n_embd, n_hc, 1, 1);

    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        DeepSeek4LayerCache & lc = cache.layers[(size_t) il];
        DeepSeek4LayerCache & comp_lc = ds4_comp_cache(cache, w, il);
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];
        const int ratio = (int) w.compress_ratios[il];

        // ── HC pre (attention) ─────────────────────────────────────
        ggml_tensor * hc_flat = ggml_reshape_1d(ctx, hc_cur, (int64_t) n_embd * n_hc);
        ggml_tensor * split_attn = nullptr;
        ggml_tensor * working = ds4_build_fused_hc_pre(ctx, w, hc_flat,
                                                       fc.fn_attn[(size_t) il], L.hc_attn_base,
                                                       hlw.attn, &split_attn);
        if (!working) return false;
        ggml_tensor * attn_in = ggml_reshape_2d(ctx, working, n_embd, 1);

        // ── Attention (inputs are views into the shared bundles) ──
        DeepSeek4AttentionGraphInputs ain{};
        ain.rope_pos = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 0) * sizeof(int32_t));
        ain.neg_pos  = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 1) * sizeof(int32_t));
        ain.raw_kv_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                       ((size_t) il * 5 + 0) * sizeof(int64_t));
        if (ratio > 0) {
            ain.attn_ape_row = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 2) * sizeof(int32_t));
            ain.attn_comp_pos = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 3) * sizeof(int32_t));
            ain.attn_state_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                               ((size_t) il * 5 + 1) * sizeof(int64_t));
            ain.attn_comp_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                              ((size_t) il * 5 + 2) * sizeof(int64_t));
        }
        if (ratio == 4) {
            ain.index_ape_row = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 4) * sizeof(int32_t));
            ain.index_comp_pos = ggml_view_1d(ctx, fg.i32_bundle, 1, ((size_t) il * 6 + 5) * sizeof(int32_t));
            ain.index_state_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                                ((size_t) il * 5 + 3) * sizeof(int64_t));
            ain.index_comp_rows = ggml_view_2d(ctx, fg.i64_bundle, 1, 1, sizeof(int64_t),
                                               ((size_t) il * 5 + 4) * sizeof(int64_t));
        }
        {
            int padded = 0;
            if (ratio > 0 && lc.comp_kv) {
                const int n_comp = ds4_comp_rows_used(lc.comp_kv, lc.n_comp, ratio, token_pos);
                padded = ds4_padded_comp_rows(n_comp, (int) lc.comp_kv->ne[1]);
            }
            const int64_t n_attn = (int64_t) w.n_swa + padded;
            ain.attn_row_mask = ggml_view_2d(ctx, fg.mask_bundle, n_attn, 1,
                                             n_attn * sizeof(float),
                                             (size_t) mask_off * sizeof(float));
            ain.padded_comp = padded;
            mask_off += n_attn;
        }

        std::vector<DeepSeek4I32InputBinding> i32b;
        std::vector<DeepSeek4I32ArrayBinding> i32ab;
        std::vector<DeepSeek4I64ArrayBinding> i64ab;
        std::vector<DeepSeek4F32ArrayBinding> f32ab;
        const bool sparse_decode_flash =
            ds4_env_flag("LUCE_DS4_SPARSE_DECODE_FLASH");
        const DeepSeek4AttentionImpl attention_impl = sparse_decode_flash
            ? DeepSeek4AttentionImpl::SparseFlash
            : DeepSeek4AttentionImpl::Explicit;
        ggml_tensor * normed = build_rms_norm(ctx, attn_in, L.attn_norm, w.rms_eps);
        ggml_tensor * attn_out = build_mla_attention(ctx, gf, normed, w, L, lc, comp_lc, il,
                                                     kv_start, 1, &ain,
                                                     i32b, i32ab, i64ab,
                                                     &f32ab, attention_impl);
        if (!attn_out) return false;
        if (!i32b.empty() || !i32ab.empty() || !i64ab.empty() ||
            !f32ab.empty()) {
            std::fprintf(stderr,
                         "[deepseek4] fused decode: layer %d created %zu/%zu/%zu/%zu dynamic bindings; cannot fuse\n",
                         il, i32b.size(), i32ab.size(), i64ab.size(),
                         f32ab.size());
            return false;
        }

        // ── HC post (attention) ────────────────────────────────────
        ggml_tensor * attn_out_flat = ggml_reshape_1d(ctx, attn_out, n_embd);
        ggml_tensor * hc_next = ggml_ds4_hc_post(ctx, hc_flat, attn_out_flat, split_attn, n_hc);
        hc_cur = ggml_reshape_2d(ctx, hc_next, n_embd, n_hc);

        // ── HC pre (FFN) ───────────────────────────────────────────
        hc_flat = ggml_reshape_1d(ctx, hc_cur, (int64_t) n_embd * n_hc);
        ggml_tensor * split_ffn = nullptr;
        ggml_tensor * fworking = ds4_build_fused_hc_pre(ctx, w, hc_flat,
                                                        fc.fn_ffn[(size_t) il], L.hc_ffn_base,
                                                        hlw.ffn, &split_ffn);
        if (!fworking) return false;
        ggml_tensor * ffn_in = ggml_reshape_2d(ctx, fworking, n_embd, 1);

        // ── FFN ────────────────────────────────────────────────────
        ggml_tensor * ffn_normed = build_rms_norm(ctx, ffn_in, L.ffn_norm, w.rms_eps);
        ggml_tensor * ffn_out = nullptr;
        const bool hash_routed = il < w.n_hash_layer && L.ffn_gate_tid2eid &&
                                 have_token_ids && hash_tables[(size_t) il].loaded;
        if (hash_routed) {
            ggml_tensor * hids = ggml_new_tensor_2d(
                ctx, GGML_TYPE_I32, ds4_effective_expert_count(w), 1);
            ggml_set_input(hids);
            fg.hash_ids[(size_t) il] = hids;
            ffn_out = ds4_build_hash_routed_ffn(
                ctx, w, L, ffn_normed, hids, 1);
        } else {
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, 1);
        }
        if (!ffn_out) return false;

        // ── HC post (FFN) ──────────────────────────────────────────
        ggml_tensor * ffn_out_flat = ggml_reshape_1d(ctx, ffn_out, n_embd);
        hc_next = ggml_ds4_hc_post(ctx, hc_flat, ffn_out_flat, split_ffn, n_hc);
        hc_cur = ggml_reshape_2d(ctx, hc_next, n_embd, n_hc);
    }

    // ── Output: HC merge → norm → lm_head ──────────────────────────
    ggml_tensor * hc_flat = ggml_reshape_1d(ctx, hc_cur, (int64_t) n_embd * n_hc);
    ggml_tensor * onorm = ggml_rms_norm(ctx, hc_flat, w.hc_eps);
    ggml_tensor * omix = ggml_mul_mat(ctx, fc.fn_out, onorm);
    omix = ggml_reshape_1d(ctx, omix, ggml_nelements(omix));
    ggml_tensor * obase = ds4_fused_hc_base_f32(ctx, w.output_hc_base);
    if (!obase || hc_out_weights.scale_data.empty()) return false;
    ggml_tensor * final_embd = ggml_ds4_hc_out(ctx, omix, obase, hc_flat, n_hc,
                                               hc_out_weights.scale_data[0]);
    ggml_tensor * final_2d = ggml_reshape_2d(ctx, final_embd, n_embd, 1);
    ggml_tensor * out_normed = build_rms_norm(ctx, final_2d, w.out_norm, w.rms_eps);
    fg.logits = ggml_mul_mat(ctx, w.output, out_normed);
    ggml_set_output(fg.logits);
    ggml_build_forward_expand(gf, fg.logits);

    if (!fg.sg.alloc) {
        fg.sg.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
    }
    if (!fg.sg.alloc || !ds4_prefill_alloc_graph(fg.sg.alloc, fg.sg.gf)) {
        std::fprintf(stderr, "[deepseek4] fused decode graph alloc failed\n");
        return false;
    }

    fg.shape_key = std::move(shape_key);
    return true;
}

#include "deepseek4_fused_verify.inc"

struct Ds4MetadataVerificationGraph {
    Ds4VerificationSizingContext sizing;
    DeepSeek4FusedDecodeGraph graph;
    Ds4FusedVerifyCache::Extra extra;
    Ds4MetadataVerificationGraph(const DeepSeek4VerificationSizingInputs &inputs,
                                 ggml_backend_buffer_type_t buft)
        : sizing{inputs, buft, {}, {}} {}
    ~Ds4MetadataVerificationGraph() { graph.destroy(nullptr); }
};

static std::unique_ptr<Ds4MetadataVerificationGraph>
ds4_build_metadata_verification(const DeepSeek4Weights &w, DeepSeek4PagedCache &cache,
                                const std::vector<std::vector<DeepSeek4GatheredLaneRows>> &rows,
                                ggml_backend_buffer_type_t buft,
                                const DeepSeek4VerificationSizingInputs &inputs) {
    if (!inputs.backend_capabilities || !buft || !w.ctx || !cache.ctx || w.n_layer < 1 || rows.size() != size_t(w.n_layer) ||
        inputs.hash_routing_loaded.size() != size_t(w.n_layer) || rows.front().empty() ||
        rows.front().size() > (inputs.cohort ? 12u : 5u) || w.layers.size() != size_t(w.n_layer) ||
        cache.layers.size() != size_t(w.n_layer))
        throw std::invalid_argument("invalid verification sizing descriptors");
    if (w.fused_verify_f16_kv)
        throw std::invalid_argument("verification sizing qualifies F32 raw/F16 compressed paged attention only");
    if ((inputs.engram_key_floats == 0) != inputs.engram_layer_ids.empty())
        throw std::invalid_argument("incomplete Engram sizing geometry");
    for (int il = 0; il < w.n_layer; ++il) {
        const bool described =
            std::find(inputs.engram_layer_ids.begin(), inputs.engram_layer_ids.end(), il) !=
            inputs.engram_layer_ids.end();
        if (bool(w.layers[size_t(il)].engram_wkv) != described)
            throw std::invalid_argument("Engram sizing descriptor omitted model layer");
        const bool hash_required = inputs.have_token_ids && il < w.n_hash_layer &&
                                   w.layers[size_t(il)].ffn_gate_tid2eid;
        if (inputs.hash_routing_loaded[size_t(il)] != hash_required)
            throw std::invalid_argument("hash routing sizing facts disagree with model descriptors");
        if (inputs.adaptive != bool(w.layers[size_t(il)].adaptive_expert_pointers &&
                                    w.layers[size_t(il)].adaptive_expert_formats))
            throw std::invalid_argument("adaptive sizing requires actual binding descriptors");
    }
    for (size_t e = 0; e < inputs.engram_layer_ids.size(); ++e) {
        const int layer = inputs.engram_layer_ids[e];
        if (layer < 0 || layer >= w.n_layer ||
            std::find(inputs.engram_layer_ids.begin(), inputs.engram_layer_ids.begin() + e,
                      layer) != inputs.engram_layer_ids.begin() + e)
            throw std::invalid_argument("invalid Engram sizing layer roster");
    }
    auto topology = std::make_unique<Ds4MetadataVerificationGraph>(inputs, buft);
    auto &sizing = topology->sizing;
    auto external_context = [&](ggml_context *ctx) {
        for (auto *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t))
            sizing.external.push_back(t);
    };
    external_context(w.ctx);
    external_context(cache.ctx);
    // Registry-owned tables/journals can live outside the checkpoint context.
    for (const auto &layer : w.layers)
        for (auto *tensor : {layer.adaptive_expert_pointers, layer.adaptive_expert_formats,
                             layer.adaptive_expert_usage})
            if (tensor)
                sizing.external.push_back(tensor);
    DeepSeek4FusedDecodeCache mirrors;
    for (const auto &layer : w.layers) {
        if (!layer.hc_attn_fn || !layer.hc_ffn_fn ||
            (layer.hc_attn_fn->type != GGML_TYPE_F16 && layer.hc_attn_fn->type != GGML_TYPE_F32) ||
            (layer.hc_ffn_fn->type != GGML_TYPE_F16 && layer.hc_ffn_fn->type != GGML_TYPE_F32))
            throw std::invalid_argument("sizing requires native HC mirror codec descriptors");
        mirrors.fn_attn.push_back(layer.hc_attn_fn);
        mirrors.fn_ffn.push_back(layer.hc_ffn_fn);
    }
    mirrors.fn_out = w.output_hc_fn;
    std::vector<HcLayerWeightsCpu> hc(size_t(w.n_layer));
    HcWeightsCpu output;
    std::vector<HashRoutingTableCpu> hash(size_t(w.n_layer));
    for (int il = 0; il < w.n_layer; ++il)
        hash[size_t(il)].loaded = inputs.hash_routing_loaded[size_t(il)];
    std::vector<std::vector<DeepSeek4GatheredLaneRows>> mapped_rows;
    const auto *sizing_rows = &rows;
    if (!inputs.bucket_history && w.shared_index_topk &&
        inputs.mapped_buckets.value_or(ds4_env_flag("LUCE_DS41_PAGED_MAP_BUCKETS"))) {
        mapped_rows = rows;
        sizing_rows = &mapped_rows;
        for (int il = 0; il < w.n_layer; ++il) {
            if (!w.compress_ratios[size_t(il)]) continue;
            for (auto &row : mapped_rows[size_t(il)]) {
                if (w.head_dim != 512 || w.n_rot != 64 ||
                    w.n_indexer_top_k <= 0 || w.n_indexer_top_k > 1024 ||
                    row.slot < 0 || row.compressed_map_includes_current ||
                    row.compressed_history.size() <= size_t(w.n_indexer_top_k)) continue;
                const size_t visible = size_t(row.compressed_history_valid) + row.compressed_emitted;
                const size_t capacity = size_t(ds4_comp_cache(cache, w, il).physical_rows);
                row.compressed_history.resize(std::min(capacity, ((visible + 255) / 256) * 256), 0);
                row.compressed_history_valid = uint32_t(visible);
                row.compressed_map_includes_current = true;
            }
        }
    }
    const bool ok = ds4_build_fused_verify_graph(
        mirrors, topology->graph, topology->extra, nullptr, w, nullptr, hc, output, hash, 0,
        int(rows.front().size()), inputs.have_token_ids, inputs.capture_layers, nullptr, false, {},
        &cache, sizing_rows, inputs.bucket_history, {}, inputs.prefix_snapshots, &sizing, nullptr, false, false, nullptr, inputs.cohort);
    if (!ok)
        throw std::runtime_error("unsupported verification sizing topology");
    return topology;
}

DeepSeek4VerificationArenaEstimate
deepseek4_size_paged_verification(const DeepSeek4Weights &w, DeepSeek4PagedCache &cache,
                                  const std::vector<std::vector<DeepSeek4GatheredLaneRows>> &rows,
                                  ggml_backend_buffer_type_t buft,
                                  const DeepSeek4VerificationSizingInputs &inputs) {
    auto ordinary=inputs;ordinary.profiled_experts=false;
    auto result=ds4_build_metadata_verification(w,cache,rows,buft,ordinary)->sizing.result;
    if(inputs.profiled_experts) {
        if(!inputs.adaptive)throw std::invalid_argument("profiled verification sizing requires adaptive FFN");
        const auto profiled=ds4_build_metadata_verification(w,cache,rows,buft,inputs)->sizing.result;
        merge_mtp_evaluation_scratch(result.kernel_scratch,profiled.kernel_scratch,"profiled verifier");
        result.arena_bytes=std::max(result.arena_bytes,profiled.arena_bytes);
        result.all_temporaries_bytes=std::max(result.all_temporaries_bytes,profiled.all_temporaries_bytes);
        result.upload_keys=std::max(result.upload_keys,profiled.upload_keys);
        result.upload_i32=std::max(result.upload_i32,profiled.upload_i32);
        result.upload_i64=std::max(result.upload_i64,profiled.upload_i64);
        result.upload_gather=std::max(result.upload_gather,profiled.upload_gather);
        result.metadata_bytes=std::max(result.metadata_bytes,profiled.metadata_bytes);
        result.metadata_used_bytes=std::max(result.metadata_used_bytes,profiled.metadata_used_bytes);
        result.graph_nodes=std::max(result.graph_nodes,profiled.graph_nodes);
        result.adaptive_ffn_nodes=std::max(result.adaptive_ffn_nodes,profiled.adaptive_ffn_nodes);
    }
    return result;
}

PagedVerifierWorkingSet size_paged_verifier_working_set(
        PreparedModelDescriptors &descriptors, ggml_backend_buffer_type_t buft) {
    return size_paged_verifier_working_set(descriptors,buft,false);
}
PagedVerifierWorkingSet size_paged_verifier_working_set(
        PreparedModelDescriptors &descriptors, ggml_backend_buffer_type_t buft,
        bool preserve_concurrent_captures, uint32_t history_ceiling) {
    PagedVerifierWorkingSet result;
    try {
#if !defined(__GLIBCXX__) || !defined(__GLIBC__) || _GLIBCXX_RELEASE != 16 || __GLIBC__ != 2 || __GLIBC_MINOR__ != 44
        throw std::invalid_argument("verifier host capacity sizing requires qualified libstdc++16/glibc2.44");
#endif
        const auto &w = descriptors.weights();
        auto &cache = descriptors.cache();
        const auto &base = descriptors.verification_inputs();
        const size_t configured = cache.plan.max_ctx;
        const size_t context = history_ceiling ? history_ceiling : configured;
        const size_t layers = size_t(w.n_layer);
        if (!buft || !luce::deepseek4::typed_startup_execution_profile(cache.plan.slots, uint32_t(configured)) ||
            context < 128 || context > configured ||
            !cache.plan.physical_blocks ||
            uint64_t(cache.plan.physical_blocks) > uint64_t(cache.plan.slots) * ((uint64_t(configured) + 127) / 128) ||
            !base.adaptive || !base.backend_capabilities || w.fused_verify_f16_kv ||
            !w.n_indexer_top_k || w.n_indexer_top_k > 1024 ||
            (base.engram_key_floats && (base.engram_layer_ids.size() != 2 ||
                w.engram.n_heads != 8 || w.engram.key_len != 256 || w.engram.max_ngram != 4)))
            throw std::invalid_argument("unsupported normal paged verifier geometry");
        for (auto ratio : w.compress_ratios)
            if (ratio > 2) throw std::invalid_argument("verifier envelope supports ratios 0/1/2");
        const auto add = [](size_t a, size_t b) { return paged_mtp_add(a, b); };
        const auto mul = [](size_t a, size_t b) { return paged_mtp_multiply(a, b); };
        const auto page = [&](size_t n) { return add(n, 4095) / 4096 * 4096; };
        NumericUploadLayout uploads;
        std::vector<uint32_t> ratios = w.compress_ratios;
        std::sort(ratios.begin(), ratios.end());
        ratios.erase(std::unique(ratios.begin(), ratios.end()), ratios.end());
        const bool map_buckets = w.shared_index_topk && ds4_env_flag("LUCE_DS41_PAGED_MAP_BUCKETS");
        size_t layer_history = 0, ratio_history = 0, max_nodes = 0;
        for (auto ratio : w.compress_ratios) {
            const size_t exact_capacity = ratio ? size_t(ds4_padded_comp_rows(
                int((context - 1) / ratio), int(cache.plan.physical_blocks * (128 / ratio)))) : 0;
            const size_t bucket_capacity = ratio ? std::min(size_t(cache.plan.physical_blocks) * (128 / ratio),
                ((context / ratio + 255) / 256) * 256) : 0;
            const size_t compressed = map_buckets ? std::max(exact_capacity, bucket_capacity) : exact_capacity;
            layer_history = add(layer_history, add(127, compressed));
        }
        for (auto ratio : ratios)
            ratio_history = add(ratio_history, add(127, ratio ? (context - 1) / ratio : 0));
        result.local_history_capacity = mul(8 * 5, add(mul(2, layer_history), ratio_history));
        // prepare() reserves exact histories; copied per-layer vectors can
        // double once on padded resize. The 5-row maximum also covers decode.
        for (int concurrent = 0; concurrent != 2; ++concurrent)
            for (int q = 1; q <= (concurrent ? int(cache.plan.slots) : 5); ++q) {
                if (context < size_t(q)) continue;
                std::vector<size_t> starts;
                const auto include = [&](int64_t p) {
                    if (p >= 0 && uint64_t(p) + q <= context) starts.push_back(size_t(p));
                };
                for (int p : {0, 1, 2, 126, 127, 128, 129}) include(p);
                for (auto ratio : ratios) if (ratio)
                    for (size_t threshold : {size_t(w.n_indexer_top_k), size_t(2 * w.n_indexer_top_k),
                        size_t(std::max(w.candidate_topk_blocks, 0)) * size_t(std::max(w.candidate_block_size, 0))})
                        for (int edge : {0, q - 1})
                            for (int delta : {-1, 0, 1})
                                include(int64_t(threshold * ratio) - edge + delta);
                include(int64_t(context) - q);
                include(int64_t(context) - q - 1);
                std::sort(starts.begin(), starts.end());
                starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
                for (size_t start : starts)
                    for (int max_history = 0; max_history != 2; ++max_history) {
                        auto inputs = base;
                        inputs.bucket_history = false;
                        if (concurrent && !preserve_concurrent_captures) inputs.capture_layers.clear();
                        std::vector<int32_t> slots(size_t(q), 0);
                        std::vector<int64_t> positions(static_cast<size_t>(q), static_cast<int64_t>(start));
                        std::vector<int32_t> tables(size_t(q) * cache.plan.max_blocks_per_sequence);
                        for (int t = 0; t < q; ++t) {
                            if (concurrent) slots[size_t(t)] = t;
                            else positions[size_t(t)] += t;
                            for (uint32_t p = 0; p < cache.plan.max_blocks_per_sequence; ++p)
                                tables[size_t(t) * cache.plan.max_blocks_per_sequence + p] =
                                    verifier_sizing_page_id(p, slots[size_t(t)],
                                        cache.plan.max_blocks_per_sequence,cache.plan.physical_blocks);
                        }
                        std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(layers);
                        for (size_t il = 0; il < layers; ++il) {
                            const uint32_t ratio = w.compress_ratios[il];
                            if (!prepare_deepseek4_gathered_lane_rows(slots.data(), positions.data(), q,
                                    tables.data(), cache.plan.max_blocks_per_sequence,
                                    cache.plan.physical_blocks, ratio, rows[il]))
                                throw std::runtime_error("verifier sizing rows rejected");
                            for (size_t t = 0; t < rows[il].size(); ++t) {
                                auto &row = rows[il][t];
                                if (max_history) {
                                    // Independent maximal geometry has synthetic
                                    // IDs, not a certified executable page map.
                                    row.indexer_page_rows = 0;
                                    size_t late = context - (concurrent ? 1 : size_t(q));
                                    if ((late & 1) != (start & 1) && late) --late;
                                    row.position = int64_t(late + (concurrent ? 0 : t));
                                }
                                if (!ratio) continue;
                                const int history = max_history ? int((context - 1) / ratio)
                                                               : int(row.compressed_history_valid);
                                // Geometry-only independent history/query envelope;
                                // logical map values are never dereferenced or uploaded.
                                row.compressed_history_valid = uint32_t(history);
                                row.compressed_history.resize(size_t(ds4_padded_comp_rows(history,
                                    ds4_comp_cache(cache, w, int(il)).physical_rows)), 0);
                            }
                        }
                        DeepSeek4PagedPrefixSnapshots snapshots;
                        if (!concurrent && q > 1) {
                            snapshots.state_bytes = deepseek4_paged_prefix_state_bytes(cache);
                            snapshots.stride = paged_mtp_snapshot_align(snapshots.state_bytes);
                            snapshots.prefixes = uint32_t(q - 1);
                            snapshots.bytes = mul(q - 1, snapshots.stride);
                            // Prefix journals exist only when the authenticated
                            // graph tables include the sample-tail wire layout.
                            const size_t journal_bytes = add(mul(16, w.n_expert), sizeof(ds41_sample_tail));
                            if (w.layers.front().adaptive_expert_usage &&
                                ggml_nbytes(w.layers.front().adaptive_expert_usage) == journal_bytes) {
                                snapshots.journal_layers = layers;
                                snapshots.journal_prefixes = 4;
                                snapshots.journal_layer_bytes = journal_bytes;
                            }
                            inputs.prefix_snapshots = &snapshots;
                        }
                        // Startup may admit a quiescent exact/bucket comparison.
                        // Prove the union explicitly rather than assuming the
                        // new mask topology dominates the old emitted-ID concat.
                        for (int policy = 0; policy <= int(map_buckets); ++policy) {
                        inputs.mapped_buckets = policy != 0;
                        auto e = deepseek4_size_paged_verification(w, cache, rows, buft, inputs);
                        ++result.topology_families;
                        if (!e.kernel_scratch.complete)
                            throw std::runtime_error("verifier kernel scratch: " + e.kernel_scratch.reason);
                        merge_mtp_evaluation_scratch(result.kernel_scratch, e.kernel_scratch, "verifier");
                        result.graph_temporaries = std::max(result.graph_temporaries, e.all_temporaries_bytes);
                        result.metadata = std::max(result.metadata, e.metadata_bytes);
                        max_nodes = std::max(max_nodes, e.graph_nodes);
                        uploads.keys = std::max(uploads.keys, e.upload_keys);
                        uploads.i32 = std::max(uploads.i32, e.upload_i32);
                        uploads.i64 = std::max(uploads.i64, e.upload_i64);
                        uploads.gather = std::max(uploads.gather, e.upload_gather);
                        }
                    }
            }
        // Identity/selected-index concatenation coexistence is not maximized
        // by a single full-score graph. Bound both I32[topk,q] operands/layer.
        result.graph_temporaries = add(result.graph_temporaries,
            mul(2 * sizeof(int32_t) * 5, mul(layers, w.n_indexer_top_k)));
        uploads.gather = add(uploads.gather, 262143) / 262144 * 262144;
        uploads.reader_bytes = uploads.keys ? DeepSeek4EngramReadScratch::required_bytes(5, 2, 24) : 0;
        result.upload = page(uploads.bytes());
        // One optional seed+early-cohort payload/reader per serialized runtime,
        // not per graph. Disjoint key spans retain one seed plus five rows;
        // the same max-five reader/worker serves both jobs.
        if(uploads.keys && ds4_env_flag("LUCE_DS41_ENGRAM_SEED_READ_AHEAD")) {
            NumericUploadLayout seed;seed.keys=2*6*24*256;
            seed.reader_bytes=DeepSeek4EngramReadScratch::required_bytes(5,2,24);
            result.mandatory_bytes=add(result.mandatory_bytes,page(seed.bytes()));
        }
        result.upload_replacement_overlap = result.upload;
        result.optional_upload_cache = mul(23, result.upload);
        // The normal profile has at most two physical-owner arrays, two lane
        // position arrays, one key and per-layer/per-lane binding vectors.
        // Reserve 2*nodes pointer/control entries and 16 entries per layer/lane;
        // a page per potential allocation separately covers glibc rounding.
        const size_t controls = add(mul(2, max_nodes), add(mul(16 * 5, layers), 128));
        result.control_capacity = add(mul(controls, 64), mul(12, cache.plan.physical_blocks));
        result.malloc_allocation_count = controls;
        result.malloc_rounding = mul(4096, result.malloc_allocation_count);
        for (size_t bytes : {result.graph_temporaries, result.metadata, result.upload,
                            result.upload_replacement_overlap, result.local_history_capacity,
                            result.control_capacity, result.malloc_rounding,
                            result.kernel_scratch.total_charge})
            result.mandatory_bytes = add(result.mandatory_bytes, page(bytes));
        result.supported = true;
    } catch (const std::exception &e) {
        result.supported = false;
        result.reason = e.what();
        result.mandatory_bytes = 0;
    }
    return result;
}

// Returns 1 on success (out_logits filled), 0 to fall back to the per-layer
// path, -1 on a hard failure after cache state may have been touched.
static int ds4_try_fused_decode_step(
        DeepSeek4FusedDecodeCache & fc,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        const std::vector<HcLayerWeightsCpu> & hc_weights,
        const HcWeightsCpu & hc_out_weights,
        const std::vector<HashRoutingTableCpu> & hash_tables,
        std::vector<int32_t> & hash_scratch,
        const float * embed,
        int kv_start,
        std::vector<float> & out_logits,
        const int32_t * token_ids,
        DeepSeek4StepTelemetry * telemetry) {
    if (fc.disabled) return 0;
    if (!hc_out_weights.loaded || hc_out_weights.scale_data.empty() ||
        !w.output_hc_fn || !w.output_hc_base) {
        fc.disabled = true;
        return 0;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        if (!hlw.attn.loaded || hlw.attn.scale_data.size() < 3 ||
            !hlw.ffn.loaded || hlw.ffn.scale_data.size() < 3 ||
            !L.hc_attn_fn || !L.hc_ffn_fn || !L.hc_attn_base || !L.hc_ffn_base) {
            fc.disabled = true;
            return 0;
        }
    }

    if (fc.owner_ctx != w.ctx || fc.backend != backend) {
        fc.destroy();
        fc.owner_ctx = w.ctx;
        fc.backend = backend;
    }
    if (!ds4_fused_ensure_fn_mirrors(fc, backend, w, hc_weights, hc_out_weights)) {
        std::fprintf(stderr, "[deepseek4] fused decode: HC fn mirror upload failed; using per-layer path\n");
        fc.disabled = true;
        return 0;
    }

    const int token_pos = kv_start;
    std::vector<int64_t> key;
    key.reserve((size_t) w.n_layer + 2);
    key.push_back(w.n_swa);
    key.push_back(token_ids ? 1 : 0);
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) w.compress_ratios[il];
        DeepSeek4LayerCache & lc = ds4_comp_cache(cache, w, il);
        int padded = 0;
        if (ratio > 0 && lc.comp_kv) {
            const int n_comp = ds4_comp_rows_used(lc.comp_kv, lc.n_comp, ratio, token_pos);
            padded = ds4_padded_comp_rows(n_comp, (int) lc.comp_kv->ne[1]);
        }
        const bool flush = ratio > 0 && (((token_pos + 1) % ratio) == 0);
        key.push_back(((int64_t) padded << 1) | (flush ? 1 : 0));
    }

    // Pick the slot whose shape key matches; otherwise rebuild the LRU slot.
    fc.counter++;
    DeepSeek4FusedDecodeGraph * fg = nullptr;
    for (auto & s : fc.slots) {
        if (s.built() && s.shape_key == key) {
            fg = &s;
            break;
        }
    }
    if (!fg) {
        for (auto & s : fc.slots) {
            if (!s.built()) { fg = &s; break; }
        }
        if (!fg) {
            fg = &fc.slots[0];
            for (auto & s : fc.slots) {
                if (s.last_use < fg->last_use) fg = &s;
            }
        }
        // The backend's native graph cache is keyed by tensor metadata
        // addresses. Retire the previous generation before rebuilding this
        // slot over the same persistent arena; keep the gallocr itself so its
        // device scratch can still be reused.
        fg->invalidate_native_graphs(backend);
        const auto build_t0 = Ds4TimingClock::now();
        if (!ds4_build_fused_decode_graph(fc, *fg, backend, w, cache,
                                          hc_weights, hc_out_weights, hash_tables,
                                          kv_start, token_ids != nullptr, std::move(key))) {
            std::fprintf(stderr,
                         "[deepseek4] fused decode graph build failed; using per-layer path\n");
            quality_step_graph_free(fg->sg);
            fg->reset_nodes();
            fc.disabled = true;
            return 0;
        }
        if (telemetry) telemetry->full_graph_build_us += ds4_elapsed_us(build_t0, Ds4TimingClock::now());
    }
    fg->last_use = fc.counter;

    // ── Fill inputs ─────────────────────────────────────────────────
    const auto set_t0 = Ds4TimingClock::now();
    ggml_backend_tensor_set(fg->inp_embed, embed, 0, sizeof(float) * (size_t) w.n_embd);

    std::vector<int32_t> i32v((size_t) w.n_layer * 6, 0);
    std::vector<int64_t> i64v((size_t) w.n_layer * 5, 0);
    const int64_t raw_row = kv_start % w.n_swa;
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) w.compress_ratios[il];
        i32v[(size_t) il * 6 + 0] = kv_start;
        i32v[(size_t) il * 6 + 1] = -kv_start;
        i64v[(size_t) il * 5 + 0] = raw_row;
        if (ratio > 0) {
            const int pos_mod = token_pos % ratio;
            i32v[(size_t) il * 6 + 2] = pos_mod;
            i32v[(size_t) il * 6 + 3] = token_pos + 1 - ratio;
            i64v[(size_t) il * 5 + 1] = (ratio == 4) ? (int64_t) (ratio + pos_mod) : (int64_t) pos_mod;
            i64v[(size_t) il * 5 + 2] = token_pos / ratio;
        }
        if (ratio == 4) {
            const int pos_mod = token_pos % ratio;
            i32v[(size_t) il * 6 + 4] = pos_mod;
            i32v[(size_t) il * 6 + 5] = token_pos + 1 - ratio;
            i64v[(size_t) il * 5 + 3] = ratio + pos_mod;
            i64v[(size_t) il * 5 + 4] = token_pos / ratio;
        }
    }
    ggml_backend_tensor_set(fg->i32_bundle, i32v.data(), 0, sizeof(int32_t) * i32v.size());
    ggml_backend_tensor_set(fg->i64_bundle, i64v.data(), 0, sizeof(int64_t) * i64v.size());

    if (fg->mask_bundle) {
        std::vector<float> maskv((size_t) ggml_nelements(fg->mask_bundle), 0.0f);
        size_t off = 0;
        const int n_valid_raw = std::min(kv_start + 1, w.n_swa);
        for (int il = 0; il < w.n_layer; ++il) {
            const int ratio = (int) w.compress_ratios[il];
            DeepSeek4LayerCache & lc = ds4_comp_cache(cache, w, il);
            int n_comp = 0, padded = 0;
            if (ratio > 0 && lc.comp_kv) {
                n_comp = ds4_comp_rows_used(lc.comp_kv, lc.n_comp, ratio, token_pos);
                padded = ds4_padded_comp_rows(n_comp, (int) lc.comp_kv->ne[1]);
            }
            for (int j = n_valid_raw; j < w.n_swa; ++j) {
                maskv[off + (size_t) j] = -1.0e30f;
            }
            for (int j = n_comp; j < padded; ++j) {
                maskv[off + (size_t) w.n_swa + (size_t) j] = -1.0e30f;
            }
            off += (size_t) w.n_swa + (size_t) padded;
        }
        if (off != maskv.size()) {
            std::fprintf(stderr, "[deepseek4] fused decode: mask layout mismatch (%zu vs %zu)\n",
                         off, maskv.size());
            return -1;
        }
        ggml_backend_tensor_set(fg->mask_bundle, maskv.data(), 0, sizeof(float) * maskv.size());
    }

    if (token_ids) {
        for (int il = 0; il < w.n_layer; ++il) {
            ggml_tensor * hids = fg->hash_ids[(size_t) il];
            if (!hids) continue;
            const int n_used = ds4_effective_expert_count(w);
            hash_scratch.resize((size_t) n_used);
            const int32_t tok = token_ids[0];
            const int32_t * row = hash_routing_row(
                hash_tables[(size_t) il], tok, w.n_expert_used);
            if (!row) {
                std::fprintf(stderr,
                             "[deepseek4] token id %d outside hash table for layer %d\n",
                             tok, il);
                return -1;
            }
            std::memcpy(hash_scratch.data(), row,
                        (size_t) n_used * sizeof(int32_t));
            ggml_backend_tensor_set(hids, hash_scratch.data(), 0,
                                    sizeof(int32_t) * (size_t) n_used);
        }
    }
    if (telemetry) telemetry->full_graph_set_us += ds4_elapsed_us(set_t0, Ds4TimingClock::now());

    // ── Compute ─────────────────────────────────────────────────────
    const auto compute_t0 = Ds4TimingClock::now();
    if (ggml_backend_graph_compute(backend, fg->sg.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[deepseek4] fused decode graph compute failed\n");
        return -1;
    }
    if (telemetry) telemetry->full_graph_compute_us += ds4_elapsed_us(compute_t0, Ds4TimingClock::now());

    // ── Read logits ─────────────────────────────────────────────────
    const auto read_t0 = Ds4TimingClock::now();
    out_logits.resize((size_t) w.n_vocab);
    ggml_backend_tensor_get(fg->logits, out_logits.data(), 0,
                            sizeof(float) * (size_t) w.n_vocab);
    if (telemetry) telemetry->full_graph_read_us += ds4_elapsed_us(read_t0, Ds4TimingClock::now());
    return 1;
}

static bool eval_ds4_layer_range_hybrid_ffn(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        int layer,
        int n_tokens,
        const float * ffn_working_host,
        const ggml_tensor * ffn_in_backend,
        const int32_t * token_ids,
        const HashRoutingTableCpu & hash_table,
        MoeHybridStorage & hybrid,
        MoeExpertComputeRuntime * expert_runtime,
        MoeHybridRoutingStats * routing_stats,
        std::vector<float> & out,
        DeepSeek4StepTelemetry * telemetry,
        const MoeHybridDeviceOutputs * device_outputs = nullptr,
        int kv_start = 0, vision::ImageSpanView image_spans = {},
        // Cluster expert-parallel (per-layer path): mask routes to experts this rank
        // does not evaluate, all-reduce the routed partial across ranks, then
        // add the locally computed shared expert. nullptr = single box.
        Ds4ClusterRuntime * cluster_rt = nullptr) {
    const bool trace_prefill = ds4_env_flag("LUCE_DS4_PREFILL_TRACE");
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] layer=%d ffn route begin tokens=%d\n",
                     layer, n_tokens);
    }
    const int n_embd = w.n_embd;
    const bool hash_routed =
        layer < w.n_hash_layer && L.ffn_gate_tid2eid &&
        token_ids && hash_table.loaded;
    const int route_width = ds4_effective_expert_count(w);
    MoeExpertCompute * expert_compute =
        expert_runtime ? expert_runtime->compute_ptr() : nullptr;
    const MoeExpertLayer * expert_layer =
        expert_runtime ? expert_runtime->layer_ptr((size_t)layer) : nullptr;
    const MoeHybridLayerStorage & layer_storage =
        hybrid.layers[(size_t)layer];
    ggml_tensor * hot_stack_ref = layer_storage.gate_up_hot
        ? layer_storage.gate_up_hot : layer_storage.gate_hot;
    ggml_tensor * cold_stack_ref = layer_storage.gate_up_cold
        ? layer_storage.gate_up_cold : layer_storage.gate_cold;
    const char * device_input_env =
        std::getenv("LUCE_MOE_PREFILL_DEVICE_INPUT");
    const bool device_input_enabled =
        !device_input_env || !*device_input_env ||
        std::strcmp(device_input_env, "0") != 0;
    // A cluster rank on the host path adds the shared expert on the host after
    // the reduction, which needs the normalized activation back on the host.
    // With the device join the reduction is a graph node in HC-post instead.
    const bool cluster_device_join =
        cluster_rt && cluster_rt->size() > 1 && device_outputs && device_outputs->valid();
    const bool device_ffn_input =
        (!cluster_rt || cluster_device_join) && device_input_enabled && layer_storage.n_streamed == 0 &&
        !expert_compute && moe_expert_major_prefill_enabled(n_tokens) &&
        layer_storage.cold_backend_kind == MoeHybridColdBackend::Gpu &&
        layer_storage.cold_backend && layer_storage.cold_backend != backend &&
        hot_stack_ref && hot_stack_ref->ne[2] > 0 &&
        cold_stack_ref && cold_stack_ref->ne[2] > 0;
    const char * persistent_owner_env =
        std::getenv("LUCE_MOE_PREFILL_PERSISTENT_OWNER_ALLOC");
    const bool persistent_owner_requested =
        !persistent_owner_env || !*persistent_owner_env ||
        std::strcmp(persistent_owner_env, "0") != 0;
    const bool persistent_owner_alloc =
        n_tokens >= 512 && device_ffn_input && persistent_owner_requested;
    if (persistent_owner_alloc) {
        static bool logged_persistent_owner_alloc = false;
        if (!logged_persistent_owner_alloc) {
            std::fprintf(stderr,
                         "[deepseek4] persistent heterogeneous prefill "
                         "routing and owner arenas active\n");
            logged_persistent_owner_alloc = true;
        }
    }

    const auto route_build_t0 = Ds4TimingClock::now();
    ggml_init_params params{};
    params.mem_size = 16 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    ggml_context * ctx = quality_ggml_init(params);
    if (!ctx) return false;
    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp);
    ggml_tensor * normed = build_rms_norm(ctx, inp, L.ffn_norm, w.rms_eps);
    ggml_tensor * logits = ggml_mul_mat(ctx, L.ffn_gate_inp, normed);
    ggml_tensor * probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, normed);
    ggml_build_forward_expand(gf, probs);
    ggml_tensor * probs_pair = build_ds4_next_layer_router(ctx, gf, inp, probs, w, hybrid, layer);
    // LUCE_DS4_DEVICE_TOPK=1: each token's top route_width + 2 candidates
    // (and the native set when protected experts are in play) come from the
    // device; the host orders them exactly as ds4_select_routed_experts would.
    static const bool device_topk_requested = ds4_env_flag("LUCE_DS4_DEVICE_TOPK");
    // Two candidates past route_width: the host re-orders the device set by
    // (score desc, expert asc), so a tie at the boundary still finds its
    // host winner among them.
    constexpr int kMaxDeviceTopkCandidates = 18;
    const int topk_cand = std::min(route_width + 2, w.n_expert);
    const bool topk_protected = !w.protected_experts.empty() && !w.router_bias_delta.empty();
    const bool device_topk = device_topk_requested && !hash_routed && !image_spans.size &&
        !probs_pair && !w.selection_bias_host.empty() && L.ffn_exp_probs_b &&
        topk_cand <= kMaxDeviceTopkCandidates &&
        (!topk_protected || L.router_bias_delta_dev);
    ggml_tensor * topk_biased = nullptr, * topk_biased_p = nullptr;
    ggml_tensor * topk_native = nullptr, * topk_native_p = nullptr;
    if (device_topk) {
        // The caller reads normed/probs after the graph: keep their buffers.
        ggml_set_output(normed);
        ggml_set_output(probs);
        ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, w.n_expert, n_tokens);
        ggml_tensor * biased_score = ggml_add(ctx, probs, L.ffn_exp_probs_b);
        topk_biased = ggml_top_k(ctx, biased_score, topk_cand);
        topk_biased_p = ggml_get_rows(ctx, probs_3d, topk_biased);
        ggml_set_output(topk_biased);
        ggml_set_output(topk_biased_p);
        ggml_build_forward_expand(gf, topk_biased_p);
        if (topk_protected) {
            // Same float order as the host score: (p + bias) - delta.
            ggml_tensor * native_score = ggml_sub(ctx, biased_score, L.router_bias_delta_dev);
            topk_native = ggml_top_k(ctx, native_score, topk_cand);
            topk_native_p = ggml_get_rows(ctx, probs_3d, topk_native);
            ggml_set_output(topk_native);
            ggml_set_output(topk_native_p);
            ggml_build_forward_expand(gf, topk_native_p);
        }
    }
    ggml_gallocr_t alloc = nullptr;
    if (persistent_owner_alloc) {
        if (!hybrid.prefill_route_alloc) {
            hybrid.prefill_route_alloc = ds4_prefill_new_allocator(
                ggml_backend_get_default_buffer_type(backend));
        }
        alloc = hybrid.prefill_route_alloc;
    } else {
        alloc = ds4_prefill_new_allocator(
            ggml_backend_get_default_buffer_type(backend));
    }
    if (!alloc || !ds4_prefill_alloc_graph(alloc, gf)) {
        if (persistent_owner_alloc) {
            if (hybrid.prefill_route_alloc) {
                quality_gallocr_free(hybrid.prefill_route_alloc);
                hybrid.prefill_route_alloc = nullptr;
            }
        } else if (alloc) {
            quality_gallocr_free(alloc);
        }
        quality_ggml_free(ctx);
        return false;
    }
    struct RouteGraphLifetime {
        ggml_gallocr_t alloc = nullptr;
        ggml_context * ctx = nullptr;
        bool owns_alloc = true;
        void reset() {
            if (owns_alloc && alloc) {
                quality_gallocr_free(alloc);
            }
            alloc = nullptr;
            if (ctx) {
                quality_ggml_free(ctx);
                ctx = nullptr;
            }
        }
        ~RouteGraphLifetime() { reset(); }
    } route_graph{alloc, ctx, !persistent_owner_alloc};
    if (telemetry) {
        telemetry->route_build_us +=
            ds4_elapsed_us(route_build_t0, Ds4TimingClock::now());
    }

    if (ffn_in_backend) {
        ggml_backend_tensor_copy(
            const_cast<ggml_tensor *>(ffn_in_backend), inp);
    } else {
        ggml_backend_tensor_set(inp, ffn_working_host, 0,
                                sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
    }
    const auto route_compute_t0 = Ds4TimingClock::now();
    const bool route_ok =
        ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] layer=%d ffn route compute=%s\n",
                     layer, route_ok ? "ok" : "failed");
    }
    if (telemetry) {
        telemetry->route_compute_us +=
            ds4_elapsed_us(route_compute_t0, Ds4TimingClock::now());
    }

    std::vector<float> normed_host;
    if (!device_ffn_input) {
        normed_host.resize((size_t)n_embd * (size_t)n_tokens);
    }
    std::vector<float> probs_host(device_topk ? 0 : (size_t)w.n_expert * (size_t)n_tokens);
    std::vector<int32_t> topk_ids_host;
    std::vector<float> topk_p_host;
    Ds4NextLayerRoutes next_routes;
    if (route_ok) {
        const auto route_read_t0 = Ds4TimingClock::now();
        if (!device_ffn_input) {
            ggml_backend_tensor_get(normed, normed_host.data(), 0,
                                    sizeof(float) * normed_host.size());
        }
        if (device_topk) {
            const size_t nk = (size_t) topk_cand * (size_t) n_tokens;
            topk_ids_host.resize(nk * (topk_native ? 2 : 1));
            topk_p_host.resize(nk * (topk_native ? 2 : 1));
            ggml_backend_tensor_get(topk_biased, topk_ids_host.data(), 0, sizeof(int32_t) * nk);
            ggml_backend_tensor_get(topk_biased_p, topk_p_host.data(), 0, sizeof(float) * nk);
            if (topk_native) {
                ggml_backend_tensor_get(topk_native, topk_ids_host.data() + nk, 0, sizeof(int32_t) * nk);
                ggml_backend_tensor_get(topk_native_p, topk_p_host.data() + nk, 0, sizeof(float) * nk);
            }
        } else if (!read_ds4_probs_and_next_routes(probs_pair, w, layer, n_tokens, probs_host.data(), next_routes)) {
            ggml_backend_tensor_get(probs, probs_host.data(), 0,
                                    sizeof(float) * probs_host.size());
        }
        if (telemetry) {
            telemetry->route_read_us +=
                ds4_elapsed_us(route_read_t0, Ds4TimingClock::now());
        }
    }
    if (!device_ffn_input) {
        route_graph.reset();
    } else {
        static bool logged_device_input = false;
        if (!logged_device_input) {
            std::fprintf(stderr,
                         "[deepseek4] device-resident heterogeneous prefill "
                         "input active; skipping normalized activation readback\n");
            logged_device_input = true;
        }
    }
    if (!route_ok) return false;

    std::vector<int32_t> selected((size_t)route_width * (size_t)n_tokens);
    std::vector<float> weights((size_t)route_width * (size_t)n_tokens);
    std::vector<float> bias_scratch;
    const float * bias = hash_routed ? nullptr : ds4_selection_bias(w, layer, bias_scratch);
    std::vector<float> image_bias;
    if (image_spans.size) {
        if (!L.ffn_gate_bias_vl) return false;
        image_bias.resize(size_t(w.n_expert));
        ggml_backend_tensor_get(L.ffn_gate_bias_vl, image_bias.data(), 0,
                                sizeof(float) * image_bias.size());
    }

    const auto route_select_t0 = Ds4TimingClock::now();
    for (int t = 0; t < n_tokens; ++t) {
        const float * token_probs =
            probs_host.data() + (size_t)t * (size_t)w.n_expert;
        int32_t * token_ids_out =
            selected.data() + (size_t)t * (size_t)route_width;
        float * token_weights =
            weights.data() + (size_t)t * (size_t)route_width;

        if (vision::image_block_at(image_spans, uint64_t(kv_start + t))) {
            vision::ImageExpertSelection selection;
            std::string error;
            if (!vision::select_image_experts(token_probs, image_bias.data(),
                    size_t(w.n_expert), size_t(route_width), selection, error,
                    w.expert_weight_scale)) {
                std::fprintf(stderr, "[deepseek4] image routing failed: %s\n", error.c_str());
                return false;
            }
            std::copy_n(selection.indices.data(), route_width, token_ids_out);
            std::copy_n(selection.weights.data(), route_width, token_weights);
            observe_active_routing(routing_stats, layer, token_ids_out, token_weights, route_width);
            continue;
        }

        if (device_topk) {
            // Host semantics (ds4_select_routed_experts): the native set wins
            // when it holds a protected expert.
            const size_t nk = (size_t) topk_cand * (size_t) n_tokens;
            const size_t off = (size_t) t * (size_t) topk_cand;
            const size_t lrow = (size_t) layer * (size_t) w.n_expert;
            // Host order over the device candidates: score desc, expert asc.
            const auto host_order = [&](size_t base, const float * minus, int * order) {
                const int32_t * ids = topk_ids_host.data() + base + off;
                const float * ps = topk_p_host.data() + base + off;
                float score[kMaxDeviceTopkCandidates];
                for (int c = 0; c < topk_cand; ++c) {
                    order[c] = c;
                    score[c] = ps[c] + bias[ids[c]] - (minus ? minus[ids[c]] : 0.0f);
                }
                std::sort(order, order + topk_cand, [&](int a, int b2) {
                    return score[a] != score[b2] ? score[a] > score[b2] : ids[a] < ids[b2];
                });
            };
            int order[kMaxDeviceTopkCandidates];
            bool use_native = false;
            if (topk_native) {
                host_order(nk, w.router_bias_delta.data() + lrow, order);
                for (int slot = 0; slot < route_width; ++slot) {
                    const int32_t e = topk_ids_host[nk + off + (size_t) order[slot]];
                    if (e >= 0 && e < w.n_expert && w.protected_experts[lrow + (size_t) e]) { use_native = true; break; }
                }
            }
            if (!use_native) host_order(0, nullptr, order);
            const int32_t * ids = topk_ids_host.data() + (use_native ? nk : 0) + off;
            const float * ps = topk_p_host.data() + (use_native ? nk : 0) + off;
            float sum = 0.0f;
            for (int slot = 0; slot < route_width; ++slot) {
                token_ids_out[slot] = ids[order[slot]];
                token_weights[slot] = ps[order[slot]];
                sum += token_weights[slot];
            }
            sum = std::max(sum, 6.103515625e-5f);
            for (int slot = 0; slot < route_width; ++slot) {
                token_weights[slot] = token_weights[slot] / sum * w.expert_weight_scale;
            }
            observe_active_routing(routing_stats, layer, token_ids_out, token_weights, route_width);
            continue;
        }

        if (hash_routed) {
            const int32_t tok = token_ids[t];
            if (tok < 0 || tok >= w.n_vocab) return false;
            const int32_t * row =
                hash_table.data() +
                (size_t)tok * (size_t)w.n_expert_used;
            std::memcpy(token_ids_out, row,
                        sizeof(int32_t) * (size_t)route_width);
        } else {
            ds4_select_routed_experts(w, layer, token_probs, bias, route_width, token_ids_out);
        }

        float sum = 0.0f;
        for (int slot = 0; slot < route_width; ++slot) {
            const int32_t expert = token_ids_out[slot];
            token_weights[slot] =
                expert >= 0 && expert < w.n_expert ? token_probs[expert] : 0.0f;
            sum += token_weights[slot];
        }
        sum = std::max(sum, 6.103515625e-5f);
        for (int slot = 0; slot < route_width; ++slot) {
            token_weights[slot] =
                token_weights[slot] / sum * w.expert_weight_scale;
        }
        observe_active_routing(routing_stats, layer,
                               token_ids_out, token_weights, route_width);
    }
    if (telemetry) {
        telemetry->route_select_us +=
            ds4_elapsed_us(route_select_t0, Ds4TimingClock::now());
    }

    MoeHybridConfig cfg = make_ds4_moe_hybrid_config(w);
    cfg.n_expert_used = route_width;
    MoeLayerDesc desc = make_ds4_moe_layer_desc(L);
    // Cluster: the shared expert is replicated on every rank and must not be
    // part of the reduced partial. Evaluate the routed experts with the shexp
    // tensors cleared (per-layer equivalent of include_shared=false) and add
    // the full-desc shared term after the all-reduce below. Routes to
    // experts another rank evaluates become id -1 / weight 0, which the
    // hybrid evaluators skip (MoeHybridLayerStorage::foreign_routes).
    // Slot = token index inside this batch (identical on all ranks).
    const MoeLayerDesc shared_desc = desc;
    if (cluster_rt) {
        ds4_cluster_mask_routes(*cluster_rt, layer, selected.data(), weights.data(),
                                route_width, n_tokens);
        // Device join: rank 0's hot owner carries the shared expert, so the
        // in-graph reduction counts it exactly once.
        // A sliced shared expert is a partial on every rank instead.
        if (!(cluster_device_join &&
              (cluster_rt->rank() == 0 || w.cluster_shexp_ff_local > 0))) {
            if (w.cluster_shexp_ff_local > 0) {
                std::fprintf(stderr, "[deepseek4-cluster] layer %d: a sliced shared expert "
                             "needs the device join\n", layer);
                return false;
            }
            desc.ffn_gate_shexp = nullptr;
            desc.ffn_up_shexp = nullptr;
            desc.ffn_down_shexp = nullptr;
            desc.ffn_gate_inp_shexp = nullptr;
        }
    }
    ggml_gallocr_t * hot_alloc = persistent_owner_alloc
        ? &hybrid.prefill_hot_alloc : nullptr;
    ggml_gallocr_t * cold_alloc = persistent_owner_alloc
        ? &hybrid.prefill_cold_alloc : nullptr;
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] layer=%d expert owners begin\n",
                     layer);
    }
    const auto owners_t0 = Ds4TimingClock::now();
    // Cluster: a rank can end up with no active route in a layer (every one
    // of the 6 routes owned elsewhere). No evaluator is entered then; the
    // partial is zero and only the all-reduce and the shared expert below
    // contribute.
    int cluster_active_routes = -1;
    if (cluster_rt) {
        cluster_active_routes = 0;
        for (int32_t id : selected) {
            if (id >= 0) ++cluster_active_routes;
        }
    }
    const bool skip_local_experts = cluster_rt && !cluster_device_join && cluster_active_routes == 0;
    if (skip_local_experts) {
        out.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    }
    const bool ok = skip_local_experts || eval_ds4_hybrid(
        backend, hybrid.cpu_backend, cfg, desc, &hybrid,
        hybrid.layers[(size_t)layer], nullptr,
        layer, n_embd, route_width,
        device_ffn_input ? nullptr : normed_host.data(),
        selected.data(), weights.data(),
        n_tokens, out, hot_alloc, cold_alloc,
        expert_compute, expert_layer, telemetry,
        device_ffn_input ? normed : nullptr,
        device_ffn_input ? device_outputs : nullptr,
        &next_routes);
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] layer=%d expert owners=%s "
                     "wall_ms=%.3f\n",
                     layer, ok ? "ok" : "failed",
                     ds4_elapsed_us(owners_t0, Ds4TimingClock::now()) / 1000.0);
    }
    if (!ok || !cluster_rt || cluster_device_join) return ok;

    // ── Cluster (per-layer path): reduce the routed partial, then add the shared expert ──
    // `out` is the host copy of this rank's routed partial [n_embd, n_tokens]
    // (a cluster rank never takes the device_ffn_input / device-join
    // branches). The all-reduce stages it through the runtime's device
    // scratch on the backend stream and waits, so the sum is identical on
    // every rank before HC-post consumes it.
    if (out.size() != (size_t) n_embd * (size_t) n_tokens) {
        std::fprintf(stderr,
                     "[deepseek4-cluster] layer %d: routed partial has %zu floats, expected %zu\n",
                     layer, out.size(), (size_t) n_embd * (size_t) n_tokens);
        return false;
    }
    std::string cluster_err;
    if (!ds4_cluster_allreduce_layer_host(
            *cluster_rt, backend, out.data(),
            n_embd, n_tokens, layer, telemetry, &cluster_err)) {
        std::fprintf(stderr, "[deepseek4-cluster] layer %d all-reduce failed: %s\n",
                     layer, cluster_err.c_str());
        return false;
    }
    if (shared_desc.has_shared_expert()) {
        if (normed_host.empty()) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] layer %d: shared expert needs the host "
                         "normalized activation\n", layer);
            return false;
        }
        const auto shared_t0 = Ds4TimingClock::now();
        std::vector<float> shared_out;
        if (!eval_moe_shared_expert_batched(
                backend, cfg, shared_desc, hybrid.layers[(size_t)layer],
                normed_host.data(), n_tokens, shared_out, &cluster_err)) {
            std::fprintf(stderr, "[deepseek4-cluster] layer %d shared expert failed: %s\n",
                         layer, cluster_err.c_str());
            return false;
        }
        for (size_t i = 0; i < out.size(); ++i) out[i] += shared_out[i];
        if (telemetry) {
            telemetry->ffn_eval_us += ds4_elapsed_us(shared_t0, Ds4TimingClock::now());
        }
    }
    return true;
}

// Exact-order prefill control: retain the layer-major HC/FFN schedule, but run
// the attention subgraph one token at a time. This preserves the q=1 QKV,
// compressor, causal-attention, and output-projection reduction order while
// still allowing the token-independent FFN to use a multi-row ROCMFP graph.
static bool ds4_run_exact_tokenwise_prefill_attention(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int il,
        const float * cur,
        int n_tokens,
        int kv_start,
        DeepSeek4AttentionImpl attention_impl,
        std::vector<float> & attn_out_host,
        DeepSeek4CachedLayerAlloc & attn_alloc,
        const Ds4IndexSelectionStore & selection,
        DeepSeek4StepTelemetry * telemetry) {
    if (!backend || !cur || n_tokens <= 1 || kv_start < 0) return false;

    const int n_embd = w.n_embd;
    for (int ti = 0; ti < n_tokens; ++ti) {
        const auto build_t0 = Ds4TimingClock::now();
        ggml_init_params params{};
        params.mem_size = ds4_attn_step_meta_size(1);
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ggml_context * ctx = quality_ggml_init(params);
        if (!ctx) return false;

        ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
        ggml_set_input(inp);
        std::vector<DeepSeek4I32InputBinding> i32_inputs;
        std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
        std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
        std::vector<DeepSeek4F32ArrayBinding> f32_array_inputs;
        ggml_cgraph * gf = ggml_new_graph_custom(
            ctx, ds4_attn_step_graph_size(1), false);
        ggml_tensor * normed = build_rms_norm(ctx, inp, L.attn_norm, w.rms_eps);
        ggml_tensor * store_view = selection.view(ctx, ti, 1);
        ggml_tensor * index_selection = store_view;
        ggml_tensor * attn_out = build_mla_attention(
            ctx, gf, normed, w, L, lc, comp_lc, il, kv_start + ti, 1, nullptr,
            i32_inputs, i32_array_inputs, i64_array_inputs, &f32_array_inputs,
            attention_impl, nullptr, {}, &index_selection);
        ds4_publish_index_selection(ctx, gf, w, il, store_view, index_selection);
        ggml_set_output(attn_out);
        ggml_build_forward_expand(gf, attn_out);

        if (!attn_alloc.valid() || attn_alloc.owner_ctx != w.ctx ||
            attn_alloc.backend != backend) {
            attn_alloc.free();
            attn_alloc.alloc = ds4_prefill_new_allocator(
                ggml_backend_get_default_buffer_type(backend));
            attn_alloc.owner_ctx = w.ctx;
            attn_alloc.backend = backend;
        }
        if (!attn_alloc.alloc || !ds4_prefill_alloc_graph(attn_alloc.alloc, gf)) {
            std::fprintf(stderr,
                         "[deepseek4] exact prefill attn alloc failed layer %d token %d\n",
                         il, ti);
            quality_ggml_free(ctx);
            return false;
        }
        if (telemetry) {
            telemetry->attn_build_us += ds4_elapsed_us(build_t0, Ds4TimingClock::now());
        }

        ggml_backend_tensor_set(inp, cur + (size_t) ti * n_embd, 0,
                                sizeof(float) * (size_t) n_embd);
        for (const auto & b : i32_inputs) {
            ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
        }
        for (const auto & b : i32_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(int32_t) * b.values.size());
        }
        for (const auto & b : i64_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(int64_t) * b.values.size());
        }
        for (const auto & b : f32_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(float) * b.values.size());
        }

        const auto compute_t0 = Ds4TimingClock::now();
        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (telemetry) {
            telemetry->attn_compute_us += ds4_elapsed_us(
                compute_t0, Ds4TimingClock::now());
        }
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr,
                         "[deepseek4] exact prefill attn compute failed layer %d token %d\n",
                         il, ti);
            quality_ggml_free(ctx);
            return false;
        }

        const auto read_t0 = Ds4TimingClock::now();
        ggml_backend_tensor_get(attn_out,
                                attn_out_host.data() + (size_t) ti * n_embd,
                                0, sizeof(float) * (size_t) n_embd);
        if (telemetry) {
            telemetry->attn_read_us += ds4_elapsed_us(read_t0, Ds4TimingClock::now());
        }

        // Publish compressor rows immediately. The next token in this layer
        // must observe a row flushed by the current token, matching the q=1
        // reference when a prefill band crosses a compressor boundary.
        ds4_advance_comp_counters(w, il, lc, kv_start + ti + 1);
        quality_ggml_free(ctx);
    }
    return true;
}

// One layer's attention for a V4.1 verify batch, as one graph. The q/kv
// projections with their RoPE, and the inverse RoPE with the output
// projection, run once over the batch (batch-invariant products, see
// ggml_backend_cuda_set_mmvq_batch_invariant); in between each token runs the
// lane core of the single-token decode graph at its own position, in position
// order, so its ring write, compressor step and attention over the rows
// visible at that position are computed exactly as the decode step for that
// token computes them.
static bool ds4_run_verify_attention(
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const DeepSeek4Layer & L,
        DeepSeek4LayerCache & lc,
        DeepSeek4LayerCache & comp_lc,
        int il,
        const float * cur,
        int n_tokens,
        int kv_start,
        std::vector<float> & attn_out_host,
        DeepSeek4CachedLayerAlloc & attn_alloc,
        Ds4VerifyWindowRows * window_rows,
        const Ds4IndexSelectionStore & selection,
        DeepSeek4StepTelemetry * telemetry) {
    const auto build_t0 = Ds4TimingClock::now();
    const int n_embd = w.n_embd;
    const int ratio = (int) w.compress_ratios[(size_t) il];
    ggml_init_params params{};
    params.mem_size = ds4_attn_step_meta_size(1) * (size_t) n_tokens;
    params.no_alloc = true;
    ggml_context * ctx = quality_ggml_init(params);
    if (!ctx) return false;
    ggml_cgraph * gf = ggml_new_graph_custom(
        ctx, ds4_attn_step_graph_size(1) * (size_t) n_tokens, false);

    std::vector<DeepSeek4I32InputBinding> i32_inputs;
    std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
    std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
    auto i32_input = [&](int32_t value) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(t);
        i32_array_inputs.push_back({t, {value}});
        return t;
    };
    auto i64_input = [&](int64_t value) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 1, 1);
        ggml_set_input(t);
        i64_array_inputs.push_back({t, {value}});
        return t;
    };

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp);
    ggml_tensor * normed = build_rms_norm(ctx, inp, L.attn_norm, w.rms_eps);
    ggml_tensor * rope_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(rope_pos);
    {
        std::vector<int32_t> positions((size_t) n_tokens);
        for (int t = 0; t < n_tokens; ++t) positions[(size_t) t] = kv_start + t;
        i32_array_inputs.push_back({rope_pos, std::move(positions)});
    }
    DeepSeek4PreparedProjectedLane batched =
        build_mla_qkv_projection(ctx, normed, w, L, n_tokens);
    build_mla_qkv_rope(ctx, batched, w, ds4_rope_params(w, ratio), n_tokens, rope_pos,
                       /*fuse_q_rope=*/false);

    const bool keep_window_rows =
        window_rows && deepseek4_is_window_state(lc.attn_compressor, ratio);
    ggml_tensor * context = nullptr;
    std::vector<ggml_tensor *> window_kv((size_t) n_tokens, nullptr);
    std::vector<ggml_tensor *> window_score((size_t) n_tokens, nullptr);
    for (int t = 0; t < n_tokens; ++t) {
        const int pos = kv_start + t;
        // Host counters as the decode step at `pos` sees them.
        ds4_advance_comp_counters(w, il, lc, pos);
        DeepSeek4AttentionGraphInputs inputs;
        inputs.rope_pos = ggml_view_1d(ctx, rope_pos, 1, (size_t) t * rope_pos->nb[0]);
        inputs.neg_pos = i32_input(-pos);
        inputs.raw_kv_rows = i64_input(pos % w.n_swa);
        if (ratio > 0) {
            inputs.attn_ape_row = i32_input(pos % ratio);
            inputs.attn_state_rows = i64_input(ratio == 4 ? ratio + pos % ratio : pos % ratio);
            inputs.attn_comp_rows = i64_input(pos / ratio);
            inputs.attn_comp_pos = i32_input(pos + 1 - ratio);
        }
        if (ratio == 4) {
            inputs.index_ape_row = i32_input(pos % ratio);
            inputs.index_state_rows = i64_input(ratio + pos % ratio);
            inputs.index_comp_rows = i64_input(pos / ratio);
            inputs.index_comp_pos = i32_input(pos + 1 - ratio);
        }
        const DeepSeek4PreparedProjectedLane lane_proj =
            ds4_slice_projected_lane(ctx, batched, w, t, inputs.rope_pos);
        ggml_tensor * lane_cur = ggml_view_2d(ctx, normed, n_embd, 1, normed->nb[1],
                                              (size_t) t * normed->nb[1]);
        DeepSeek4MlaLaneBindings lane =
            deepseek4_contiguous_lane_bindings(w, il, lc, comp_lc, pos);
        ggml_tensor * store_view = selection.view(ctx, t, 1);
        ggml_tensor * index_selection = store_view;
        lane.index_selection = &index_selection;
        ggml_tensor * lane_context = nullptr;
        if (!build_mla_attention_lane_core(
                ctx, gf, lane_cur, w, L, lane, il, pos, 1, &inputs,
                i32_inputs, i32_array_inputs, i64_array_inputs,
                /*f32_array_inputs=*/nullptr, DeepSeek4AttentionImpl::Explicit, &lane_proj,
                &lane_context)) {
            quality_ggml_free(ctx);
            return false;
        }
        ds4_publish_index_selection(ctx, gf, w, il, store_view, index_selection);
        ggml_build_forward_expand(gf, lane_context);
        context = context ? ggml_concat(ctx, context, lane_context, 1) : lane_context;
        if (keep_window_rows) {
            // Nodes run in build order, so this copy sees the row this token
            // just wrote and no later token's write.
            auto row = [&](ggml_tensor * state) {
                ggml_tensor * r = ggml_cont(ctx, ggml_view_2d(
                    ctx, state, state->ne[0], 1, state->nb[1],
                    (size_t) (pos % ratio) * state->nb[1]));
                ggml_set_output(r);
                ggml_build_forward_expand(gf, r);
                return r;
            };
            window_kv[(size_t) t] = row(lc.attn_compressor.state_kv);
            window_score[(size_t) t] = row(lc.attn_compressor.state_score);
        }
    }

    ggml_tensor * neg_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(neg_pos);
    {
        std::vector<int32_t> negated((size_t) n_tokens);
        for (int t = 0; t < n_tokens; ++t) negated[(size_t) t] = -(kv_start + t);
        i32_array_inputs.push_back({neg_pos, std::move(negated)});
    }
    const Ds4RopeParams rope = ds4_rope_params(w, ratio);
    context = build_tail_rope_3d(
        ctx, ggml_reshape_3d(ctx, context, w.head_dim, w.n_head, n_tokens), neg_pos,
        w.n_rot, w.head_dim, w.n_head, n_tokens, rope.freq, rope.scale, rope.ext, rope.attn,
        w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope.n_ctx_orig);
    // The single-token decode graph never takes the grouped output kernel.
    ggml_tensor * out = build_mla_output_projection(
        ctx, ggml_reshape_2d(ctx, context, (int64_t) w.head_dim * w.n_head, n_tokens),
        w, L, n_tokens, /*allow_grouped=*/false);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    if (!attn_alloc.valid() || attn_alloc.owner_ctx != w.ctx || attn_alloc.backend != backend) {
        attn_alloc.free();
        attn_alloc.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
        attn_alloc.owner_ctx = w.ctx;
        attn_alloc.backend = backend;
    }
    if (!attn_alloc.alloc || !ds4_prefill_alloc_graph(attn_alloc.alloc, gf)) {
        std::fprintf(stderr, "[deepseek4] verify attn graph alloc failed layer %d\n", il);
        quality_ggml_free(ctx);
        return false;
    }
    if (telemetry) telemetry->attn_build_us += ds4_elapsed_us(build_t0, Ds4TimingClock::now());

    // Inputs a lane does not consume (the APE row of a pool without APE, the
    // flush rows of a non-flushing token) are not in the graph.
    ggml_backend_tensor_set(inp, cur, 0, sizeof(float) * (size_t) n_embd * n_tokens);
    for (const auto & b : i32_inputs) {
        if (b.tensor->buffer) ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
    }
    for (const auto & b : i32_array_inputs) {
        if (b.tensor->buffer) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int32_t) * b.values.size());
        }
    }
    for (const auto & b : i64_array_inputs) {
        if (b.tensor->buffer) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int64_t) * b.values.size());
        }
    }
    const auto compute_t0 = Ds4TimingClock::now();
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (telemetry) telemetry->attn_compute_us += ds4_elapsed_us(compute_t0, Ds4TimingClock::now());
    if (ok) {
        const auto read_t0 = Ds4TimingClock::now();
        ggml_backend_tensor_get(out, attn_out_host.data(), 0,
                                sizeof(float) * (size_t) n_embd * n_tokens);
        if (keep_window_rows) {
            if (window_rows->kv.size() <= (size_t) il) {
                window_rows->kv.resize((size_t) il + 1);
                window_rows->score.resize((size_t) il + 1);
            }
            if (window_rows->kv_dev.size() > (size_t) il) {
                window_rows->kv_dev[(size_t) il].clear();
                window_rows->score_dev[(size_t) il].clear();
            }
            const size_t row_bytes = ggml_nbytes(window_kv[0]);
            window_rows->kv[(size_t) il].resize(row_bytes * (size_t) n_tokens);
            window_rows->score[(size_t) il].resize(row_bytes * (size_t) n_tokens);
            for (int t = 0; t < n_tokens; ++t) {
                ggml_backend_tensor_get(window_kv[(size_t) t],
                                        window_rows->kv[(size_t) il].data() + (size_t) t * row_bytes,
                                        0, row_bytes);
                ggml_backend_tensor_get(window_score[(size_t) t],
                                        window_rows->score[(size_t) il].data() + (size_t) t * row_bytes,
                                        0, row_bytes);
            }
        }
        if (telemetry) telemetry->attn_read_us += ds4_elapsed_us(read_t0, Ds4TimingClock::now());
    }
    quality_ggml_free(ctx);
    ds4_advance_comp_counters(w, il, lc, kv_start + n_tokens);
    return ok;
}

// Layer-major DS4 prefill. Each layer is one GPU graph containing batched HC,
// attention, MoE and HC post-processing. The HC state is kept in two external
// device tensors and ping-ponged between layers, eliminating the two host
// readbacks per layer in the reference implementation. Attention reads a
// snapshot of the previous SWA window plus the current ubatch; only the final
// SWA tail is committed to the persistent ring. The compressor publishes every
// ratio-4/ratio-128 boundary crossed by the ubatch.
//
struct Ds4LayerMajorF32Input {
    ggml_tensor * tensor = nullptr;
    ImmutableGraphInputPool<float>::Values values;
};

struct Ds4LayerMajorCachedLayer {
    void * meta_buffer = nullptr;
    size_t meta_size = 0;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    std::vector<DeepSeek4I32InputBinding> i32_inputs;
    std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
    std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
    std::vector<Ds4LayerMajorF32Input> f32_array_inputs;
    std::vector<ggml_tensor *> allocated_tensors;
    ggml_tensor * hash_ids = nullptr;
    ggml_tensor * logits = nullptr;

    void destroy(ggml_backend_t backend) {
        if (ctx) {
            if (backend && ggml_backend_is_cuda(backend)) {
                ggml_backend_cuda_graph_invalidate_range(
                    backend, ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
            }
            quality_ggml_free(ctx);
            ctx = nullptr;
        }
        if (meta_buffer) {
            std::free(meta_buffer);
            meta_buffer = nullptr;
        }
        if(sequence_quality_allocation)sequence_quality_allocation->release(&meta_buffer);
        meta_size = 0;
        gf = nullptr;
        hash_ids = nullptr;
        logits = nullptr;
        i32_inputs.clear();
        i32_array_inputs.clear();
        i64_array_inputs.clear();
        f32_array_inputs.clear();
        allocated_tensors.clear();
    }
};

struct Ds4LayerMajorGraphCache {
    luce::deepseek4::CacheAllocationIdentity cache_identity;
    const ggml_context * owner_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    PrefillAttentionMode mode = PrefillAttentionMode::Exact;
    int n_tokens = 0;
    int kv_start = -1;
    bool has_logits = false;
    bool ready = false;
    ggml_context * state_ctx = nullptr;
    ggml_backend_buffer_t state_buf = nullptr;
    ggml_tensor * state_a = nullptr;
    ggml_tensor * state_b = nullptr;
    std::vector<Ds4LayerMajorCachedLayer> layers;
    ImmutableGraphInputPool<float> f32_input_values;

    bool matches(const DeepSeek4Weights & w, const DeepSeek4Cache & cache, ggml_backend_t b,
                 PrefillAttentionMode m, int tokens, int start,
                 bool logits_needed) const {
        return ready && cache_identity.matches(&cache, cache.allocation_generation) &&
               owner_ctx == w.ctx && backend == b && mode == m &&
               n_tokens == tokens && kv_start == start &&
               has_logits == logits_needed &&
               layers.size() == (size_t) w.n_layer;
    }

    void destroy() {
        if (backend) ggml_backend_synchronize(backend);
        for (auto & layer : layers) layer.destroy(backend);
        layers.clear();
        f32_input_values.clear();
        if (state_buf) {
            quality_buffer_free(state_buf);
            state_buf = nullptr;
        }
        if (state_ctx) {
            quality_ggml_free(state_ctx);
            state_ctx = nullptr;
        }
        state_a = nullptr;
        state_b = nullptr;
        owner_ctx = nullptr;
        cache_identity.clear();
        backend = nullptr;
        mode = PrefillAttentionMode::Exact;
        n_tokens = 0;
        kv_start = -1;
        has_logits = false;
        ready = false;
    }
};

// The ordinary owner retains this workspace across requests. A quality job
// uses a separate owner so its quota cannot leak into this thread-local cache
// and its cleanup cannot invalidate a foreground graph's borrowed allocator.
struct Ds4LayerMajorWorkspace {
    bool private_owner=false,model_owner=false;
    explicit Ds4LayerMajorWorkspace(bool priv=false,bool model=false):private_owner(priv),model_owner(model){}
    std::array<Ds4LayerMajorGraphCache,1> graphs;
    ggml_gallocr_t alloc=nullptr;
    const ggml_context *alloc_owner=nullptr;
    ggml_backend_t backend=nullptr;
    std::vector<uint8_t> meta;
    const ggml_context *meta_owner=nullptr;
    void retire(){
        if(backend)ggml_backend_synchronize(backend);
        for(auto &g:graphs)g.destroy();
        if(alloc){quality_gallocr_free(alloc);alloc=nullptr;}
        backend=nullptr;alloc_owner=nullptr;
        quality_retire_host_vector(meta);meta_owner=nullptr;
    }
    ~Ds4LayerMajorWorkspace(){if(private_owner||model_owner)retire();}
};
static thread_local GraphWorkspaceStore::Operation*ds4_model_workspace_operation=nullptr;
static std::shared_ptr<void>ds4_make_model_workspace(const std::shared_ptr<PinnedOwnerPool>&pool){return pinned_shared_owner<Ds4LayerMajorWorkspace>(pool,false,true);}
static void ds4_retire_model_workspace(void*p){static_cast<Ds4LayerMajorWorkspace*>(p)->retire();}
static std::shared_ptr<GraphWorkspaceStore>ds4_model_workspace_store(const DeepSeek4Weights&w){
    auto store=std::atomic_load(&w.graph_workspaces);
    if(!store){auto pool=w.adaptive_runtime->owner_metadata_pool();auto candidate=pinned_shared_owner<GraphWorkspaceStore>(pool,pool,&w,w.ctx,luce::deepseek4::next_cache_allocation_generation());
        std::atomic_compare_exchange_strong(&w.graph_workspaces,&store,candidate);if(!store)store=std::move(candidate);}
    if(!store->matches(&w,w.ctx))throw std::runtime_error("model graph workspace source identity changed");
    return store;
}
class Ds4ModelWorkspaceScope{
    GraphWorkspaceStore::Operation operation_;GraphWorkspaceStore::Operation*previous_;
    std::optional<ScopedPinnedGgmlEnvironment>pinned_environment_;
    static GraphWorkspaceStore::Operation acquire(const DeepSeek4Weights&w,DeepSeek4Cache&cache){
        if(!w.adaptive_runtime)return {};
        auto store=ds4_model_workspace_store(w);
        if(auto previous=cache.graph_workspaces.lock();previous&&previous!=store)throw std::runtime_error("cache retains another model graph workspace generation");
        auto operation=sequence_quality_allocation?store->acquire_guard(&w,w.ctx):store->acquire(&w,w.ctx,ds4_make_model_workspace,ds4_retire_model_workspace);
        if(operation.get()){auto&workspace=*static_cast<Ds4LayerMajorWorkspace*>(operation.get());
            if(workspace.backend&&workspace.backend!=w.backend)throw std::runtime_error("model workspace backend changed");
            workspace.backend=w.backend;
        }
        cache.graph_workspaces=store;return operation;
    }
public:
    Ds4ModelWorkspaceScope(const DeepSeek4Weights&w,DeepSeek4Cache&cache):operation_(acquire(w,cache)),previous_(ds4_model_workspace_operation){
        if(w.adaptive_runtime)pinned_environment_.emplace(w.backend,w.adaptive_runtime->owner_metadata_pool());
        ds4_model_workspace_operation=operation_.get()?&operation_:nullptr;
    }
    ~Ds4ModelWorkspaceScope(){ds4_model_workspace_operation=previous_;}
};
static Ds4LayerMajorWorkspace &ds4_layer_major_workspace(){
    if(ds4_model_workspace_operation)return *static_cast<Ds4LayerMajorWorkspace*>(ds4_model_workspace_operation->get());
    static thread_local Ds4LayerMajorWorkspace ordinary;
    if(!sequence_quality_allocation)return ordinary;
    auto &owner=sequence_quality_allocation->graph_workspace;
    if(!owner)owner=std::make_shared<Ds4LayerMajorWorkspace>(true);
    return *std::static_pointer_cast<Ds4LayerMajorWorkspace>(owner);
}
#define ds4_layer_major_graph_caches (ds4_layer_major_workspace().graphs)
#define ds4_layer_major_shared_alloc (ds4_layer_major_workspace().alloc)
#define ds4_layer_major_shared_owner (ds4_layer_major_workspace().alloc_owner)
#define ds4_layer_major_shared_backend (ds4_layer_major_workspace().backend)
#define ds4_layer_major_meta_arena (ds4_layer_major_workspace().meta)
#define ds4_layer_major_meta_owner (ds4_layer_major_workspace().meta_owner)

static ggml_gallocr_t ds4_layer_major_get_shared_alloc(
        const DeepSeek4Weights & w,
        ggml_backend_t backend) {
    if (ds4_layer_major_shared_alloc &&
        (ds4_layer_major_shared_owner != w.ctx ||
         ds4_layer_major_shared_backend != backend)) {
        quality_gallocr_free(ds4_layer_major_shared_alloc);
        ds4_layer_major_shared_alloc = nullptr;
    }
    if (!ds4_layer_major_shared_alloc) {
        ds4_layer_major_shared_alloc = ds4_prefill_new_allocator(
            ggml_backend_get_default_buffer_type(backend));
        ds4_layer_major_shared_owner = w.ctx;
        ds4_layer_major_shared_backend = backend;
    }
    return ds4_layer_major_shared_alloc;
}

void deepseek4_release_runtime_graphs(const DeepSeek4Weights & w) {
    if(auto store=std::atomic_load(&w.graph_workspaces)){
        try{store->retire();}catch(...){if(w.adaptive_runtime)w.adaptive_runtime->poison_inference();throw;}
        std::atomic_store(&w.graph_workspaces,std::shared_ptr<GraphWorkspaceStore>{});
    }
    const ggml_context * owner = w.ctx;
    if (!owner) {
        return;
    }

    for (auto & cache : ds4_layer_major_graph_caches) {
        if (cache.owner_ctx == owner) {
            cache.destroy();
        }
    }

    if (ds4_layer_major_shared_owner == owner) {
        if (ds4_layer_major_shared_alloc) {
            quality_gallocr_free(ds4_layer_major_shared_alloc);
            ds4_layer_major_shared_alloc = nullptr;
        }
        ds4_layer_major_shared_owner = nullptr;
        ds4_layer_major_shared_backend = nullptr;
    }
    if (ds4_layer_major_meta_owner == owner) {
        quality_retire_host_vector(ds4_layer_major_meta_arena);
        ds4_layer_major_meta_owner = nullptr;
    }
    if (ds4_hybrid_runtime.owner_ctx == owner) {
        ds4_hybrid_runtime.destroy();
    }
}

// Returns 1 on success, 0 when the optimized path is not applicable, and -1
// after a hard failure.
static int ds4_try_layer_major_prefill(
        DeepSeek4FusedDecodeCache & fc,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        const std::vector<HcLayerWeightsCpu> & hc_weights,
        const HcWeightsCpu & hc_out_weights,
        const std::vector<HashRoutingTableCpu> & hash_tables,
        std::vector<int32_t> & hash_scratch,
        const float * embed,
        int n_tokens,
        int kv_start,
        std::vector<float> * out_logits,
        const int32_t * token_ids,
        Ds4VerifyHooks * verify_hooks,
        DeepSeek4StepTelemetry * telemetry,
        vision::ImageSpanView image_spans = {}) {
    if (!backend || !embed || n_tokens <= 4 ||
        n_tokens > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS ||
        kv_start < 0 || w.moe_hybrid) {
        return 0;
    }
    // Image batches carry their own attention mask and per-token expert
    // selection, so their graphs are built fresh and never cached.
    const bool image_batch = image_spans.size != 0;
    if (cache.prefill_mode == PrefillAttentionMode::Exact) return 0;
    // Layer-major prefill returns only the final-position logits. DSpark's
    // per-layer feature capture is supported below, but verifier requests for
    // every position's logits/argmax must retain the generic path.
    if (verify_hooks &&
        (verify_hooks->all_logits_out || verify_hooks->argmax_out ||
         verify_hooks->prefer_argmax_only)) {
        return 0;
    }
    if (!ds4_backend_is_gpu(backend) || !hc_out_weights.loaded ||
        hc_out_weights.scale_data.empty() || !w.output_hc_fn ||
        !w.output_hc_base) {
        return 0;
    }
    for (int il = 0; il < w.n_layer; ++il) {
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        if (!hlw.attn.loaded || hlw.attn.scale_data.size() < 3 ||
            !hlw.ffn.loaded || hlw.ffn.scale_data.size() < 3 ||
            !L.hc_attn_base || !L.hc_ffn_base) {
            return 0;
        }
    }

    if (fc.owner_ctx != w.ctx || fc.backend != backend) {
        fc.destroy();
        fc.owner_ctx = w.ctx;
        fc.backend = backend;
    }
    if (!ds4_fused_ensure_fn_mirrors(fc, backend, w, hc_weights,
                                      hc_out_weights)) {
        std::fprintf(stderr,
                     "[deepseek4-prefill] failed to create HC weight mirrors\n");
        return -1;
    }

    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int64_t hc_dim = (int64_t) n_embd * n_hc;
    const int64_t mix_dim = 2 * (int64_t) n_hc + (int64_t) n_hc * n_hc;
    const int next_pos = kv_start + n_tokens;

    const std::vector<int> * capture_layer_ids =
        verify_hooks ? verify_hooks->capture_layer_ids : nullptr;
    std::vector<float> * capture_out =
        verify_hooks ? verify_hooks->capture_out : nullptr;
    const bool capture_enabled = capture_layer_ids && capture_out &&
                                 !capture_layer_ids->empty();
    const int capture_begin = verify_hooks
        ? std::clamp(verify_hooks->capture_token_begin, 0, n_tokens) : 0;
    const int requested_capture_end =
        verify_hooks && verify_hooks->capture_token_end >= 0
            ? verify_hooks->capture_token_end : n_tokens;
    const int capture_end = std::clamp(
        requested_capture_end, capture_begin, n_tokens);
    const int capture_tokens = capture_end - capture_begin;
    std::vector<float> capture_hc_state;
    if (capture_out) {
        capture_out->clear();
    }
    if (capture_enabled) {
        capture_out->assign(
            (size_t) n_tokens * capture_layer_ids->size() * n_embd, 0.0f);
        capture_hc_state.resize((size_t) hc_dim * capture_tokens);
    }
    const auto capture_layer = [&](int layer, ggml_tensor * state) {
        if (!capture_enabled || capture_tokens <= 0 || !state) return;
        const auto first = std::find(capture_layer_ids->begin(),
                                     capture_layer_ids->end(), layer);
        if (first == capture_layer_ids->end()) return;

        const auto read_t0 = Ds4TimingClock::now();
        const size_t capture_offset =
            (size_t) capture_begin * hc_dim * sizeof(float);
        ggml_backend_tensor_get(state, capture_hc_state.data(), capture_offset,
                                sizeof(float) * capture_hc_state.size());
        if (telemetry) {
            telemetry->full_graph_read_us += ds4_elapsed_us(
                read_t0, Ds4TimingClock::now());
        }

        const size_t n_capture = capture_layer_ids->size();
        for (size_t ci = 0; ci < n_capture; ++ci) {
            if ((*capture_layer_ids)[ci] != layer) continue;
            for (int t = capture_begin; t < capture_end; ++t) {
                float * dst = capture_out->data() +
                    ((size_t) t * n_capture + ci) * n_embd;
                const float * src = capture_hc_state.data() +
                    (size_t) (t - capture_begin) * hc_dim;
                for (int d = 0; d < n_embd; ++d) {
                    float sum = 0.0f;
                    for (int h = 0; h < n_hc; ++h) {
                        sum += src[(size_t) h * n_embd + d];
                    }
                    dst[d] = sum / (float) n_hc;
                }
            }
        }
    };

    Ds4LayerMajorGraphCache * graph_cache = nullptr;
    bool cache_hit = false;
    bool cache_build = false;
    const bool logits_needed = out_logits != nullptr;
    // A position-zero topology can accelerate repeated short requests, but it
    // is never reusable by later chunks because every graph binds kv_start.
    // Retaining its per-layer metadata and ping-pong state into long-context
    // growth costs several GiB without producing a cache hit. Keep the short
    // request win, then retire it before the first chunk beyond 32K.
    constexpr int layer_major_cache_context_limit = 32768;
    const bool cache_context_ok =
        cache.allocation_generation != 0 && token_ids && next_pos <= layer_major_cache_context_limit;
    const bool allow_graph_cache = cache_context_ok && !image_batch;
    if (!cache_context_ok) {
        for (auto & candidate : ds4_layer_major_graph_caches) {
            if (candidate.owner_ctx == w.ctx && candidate.backend == backend) {
                candidate.destroy();
                std::fprintf(stderr,
                             "[deepseek4-prefill] released position-zero "
                             "graph cache before long context at pos=%d\n",
                             kv_start);
            }
        }
    }
    if (allow_graph_cache) {
        for (auto & candidate : ds4_layer_major_graph_caches) {
            if (candidate.matches(w, cache, backend, cache.prefill_mode,
                                  n_tokens, kv_start, logits_needed)) {
                graph_cache = &candidate;
                cache_hit = true;
                break;
            }
        }
        if (!graph_cache) {
            auto & candidate = ds4_layer_major_graph_caches.front();
            // Do not evict a full/larger chunk for an equal-size graph at a
            // later position or for a short tail. Both execute with the shared
            // scratch arena below, but only the dominant topology stays cached.
            const bool same_owner = candidate.owner_ctx == w.ctx &&
                                    candidate.cache_identity.matches(&cache, cache.allocation_generation) &&
                                    candidate.backend == backend &&
                                    candidate.mode == cache.prefill_mode;
            // Terminal chunks need logits but should not evict the dominant
            // reusable no-logits topology retained for bulk prefill.
            const bool can_cache_dominant = !logits_needed;
            if (can_cache_dominant && (!candidate.ready || !same_owner ||
                n_tokens > candidate.n_tokens)) {
                graph_cache = &candidate;
                graph_cache->destroy();
                graph_cache->owner_ctx = w.ctx;
                graph_cache->cache_identity = {&cache, cache.allocation_generation};
                graph_cache->backend = backend;
                graph_cache->mode = cache.prefill_mode;
                graph_cache->n_tokens = n_tokens;
                graph_cache->kv_start = kv_start;
                graph_cache->has_logits = false;
                graph_cache->layers.resize((size_t) w.n_layer);
                cache_build = true;
            }
        }
    }

    // Persistent ping-pong state lives outside the per-layer gallocr arena.
    ggml_context * state_ctx = cache_hit ? graph_cache->state_ctx : nullptr;
    ggml_tensor * state_a = cache_hit ? graph_cache->state_a : nullptr;
    ggml_tensor * state_b = cache_hit ? graph_cache->state_b : nullptr;
    ggml_backend_buffer_t state_buf = cache_hit ? graph_cache->state_buf : nullptr;
    if (!cache_hit) {
        ggml_init_params state_params{};
        state_params.mem_size = 4 * ggml_tensor_overhead() + 4096;
        state_params.no_alloc = true;
        state_ctx = quality_ggml_init(state_params);
        if (!state_ctx) {
            if (cache_build) graph_cache->destroy();
            return -1;
        }
        state_a = ggml_new_tensor_2d(state_ctx, GGML_TYPE_F32,
                                     hc_dim, n_tokens);
        state_b = ggml_new_tensor_2d(state_ctx, GGML_TYPE_F32,
                                     hc_dim, n_tokens);
        state_buf = quality_alloc_ctx(state_ctx, backend);
        if (!state_buf) {
            quality_ggml_free(state_ctx);
            if (cache_build) graph_cache->destroy();
            return -1;
        }
        if (cache_build) {
            graph_cache->state_ctx = state_ctx;
            graph_cache->state_a = state_a;
            graph_cache->state_b = state_b;
            graph_cache->state_buf = state_buf;
        }
    }

    std::vector<float> initial;
    if (!sequence_quality_host_capacity(&initial, size_t(hc_dim)*n_tokens*sizeof(float))) {
        if (cache_build) graph_cache->destroy();
        else { quality_buffer_free(state_buf); quality_ggml_free(state_ctx); }
        return -1;
    }
    initial.resize((size_t) hc_dim * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_hc; ++h) {
            std::memcpy(initial.data() + (size_t) t * hc_dim +
                            (size_t) h * n_embd,
                        embed + (size_t) t * n_embd,
                        sizeof(float) * (size_t) n_embd);
        }
    }
    ggml_backend_tensor_set(state_a, initial.data(), 0,
                            sizeof(float) * initial.size());
    quality_retire_host_vector(initial);

    ggml_gallocr_t alloc = ds4_layer_major_get_shared_alloc(w, backend);
    if (!alloc) {
        if (cache_build) {
            graph_cache->destroy();
        } else {
            quality_buffer_free(state_buf);
            quality_ggml_free(state_ctx);
        }
        return -1;
    }
    const size_t meta_bytes = 160u * 1024 * 1024;
    if (ds4_layer_major_meta_owner != w.ctx) {
        quality_retire_host_vector(ds4_layer_major_meta_arena);
        ds4_layer_major_meta_owner = w.ctx;
    }
    if (!graph_cache && ds4_layer_major_meta_arena.size() < meta_bytes) {
        if (!sequence_quality_host_capacity(&ds4_layer_major_meta_arena, meta_bytes)) {
            if (cache_build) graph_cache->destroy();
            else { quality_buffer_free(state_buf); quality_ggml_free(state_ctx); }
            return -1;
        }
        ds4_layer_major_meta_arena.resize(meta_bytes);
    }

    auto fail = [&](const char * what, int il) {
        std::fprintf(stderr, "[deepseek4-prefill] %s at layer %d\n", what, il);
        if (graph_cache) {
            graph_cache->destroy();
        } else {
            quality_buffer_free(state_buf);
            quality_ggml_free(state_ctx);
        }
        return -1;
    };

    if (cache_hit) {
        for (int il = 0; il < w.n_layer; ++il) {
            Ds4LayerMajorCachedLayer & layer =
                graph_cache->layers[(size_t) il];
            for (ggml_tensor * tensor : layer.allocated_tensors) {
                tensor->data = nullptr;
                tensor->buffer = nullptr;
            }
            const auto alloc_t0 = Ds4TimingClock::now();
            if (!layer.ctx || !layer.gf ||
                !ds4_prefill_alloc_graph(alloc, layer.gf)) {
                return fail("cached scratch allocation failed", il);
            }
            if (telemetry) {
                telemetry->full_graph_build_us += ds4_elapsed_us(
                    alloc_t0, Ds4TimingClock::now());
            }
            for (const auto & b : layer.i32_inputs) {
                ggml_backend_tensor_set(b.tensor, &b.value, 0,
                                        sizeof(b.value));
            }
            for (const auto & b : layer.i32_array_inputs) {
                ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                        sizeof(int32_t) * b.values.size());
            }
            for (const auto & b : layer.i64_array_inputs) {
                ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                        sizeof(int64_t) * b.values.size());
            }
            for (const auto & b : layer.f32_array_inputs) {
                ggml_backend_tensor_set(b.tensor, b.values->data(), 0,
                                        sizeof(float) * b.values->size());
            }
            if (layer.hash_ids) {
                const int n_used = w.n_expert_used;
                hash_scratch.resize((size_t) n_used * n_tokens);
                const auto & table = hash_tables[(size_t) il];
                for (int t = 0; t < n_tokens; ++t) {
                    std::memcpy(
                        hash_scratch.data() + (size_t) t * n_used,
                        table.data() + (size_t) token_ids[t] * n_used,
                        sizeof(int32_t) * (size_t) n_used);
                }
                ggml_backend_tensor_set(
                    layer.hash_ids, hash_scratch.data(), 0,
                    sizeof(int32_t) * hash_scratch.size());
            }

            const auto compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(backend, layer.gf) !=
                GGML_STATUS_SUCCESS) {
                return fail("cached compute failed", il);
            }
            ds41_record_indexer_graph(layer.gf);
            if (telemetry) {
                telemetry->full_graph_compute_us += ds4_elapsed_us(
                    compute_t0, Ds4TimingClock::now());
            }
            capture_layer(il, (il & 1) == 0 ? state_b : state_a);
            if (layer.logits && out_logits) {
                out_logits->resize((size_t) w.n_vocab);
                ggml_backend_tensor_get(
                    layer.logits, out_logits->data(), 0,
                    sizeof(float) * (size_t) w.n_vocab);
            }

            ds4_advance_comp_counters(w, cache, il, next_pos);
        }
        cache.cur_pos = next_pos;
        return (out_logits && out_logits->empty()) ? -1 : 1;
    }

    ggml_tensor * state_in = state_a;
    ggml_tensor * state_out = state_b;
    for (int il = 0; il < w.n_layer; ++il) {
        const auto build_t0 = Ds4TimingClock::now();
        Ds4LayerMajorCachedLayer * cached_layer = cache_build
            ? &graph_cache->layers[(size_t) il] : nullptr;
        ggml_init_params params{};
        if (cached_layer) {
            cached_layer->meta_size = meta_bytes;
            if (!sequence_quality_host_capacity(&cached_layer->meta_buffer, meta_bytes)) return fail("quality cached metadata quota", il);
            cached_layer->meta_buffer = std::malloc(meta_bytes);
            if (!cached_layer->meta_buffer) {
                return fail("cached metadata allocation failed", il);
            }
            params.mem_size = cached_layer->meta_size;
            params.mem_buffer = cached_layer->meta_buffer;
        } else {
            params.mem_size = ds4_layer_major_meta_arena.size();
            params.mem_buffer = ds4_layer_major_meta_arena.data();
        }
        params.no_alloc = true;
        ggml_context * ctx = quality_ggml_init(params);
        if (!ctx) return fail("metadata allocation failed", il);
        if (cached_layer) cached_layer->ctx = ctx;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 65536, false);
        if (!gf) {
            if (!cached_layer) quality_ggml_free(ctx);
            return fail("graph allocation failed", il);
        }
        if (cached_layer) cached_layer->gf = gf;

        const DeepSeek4Layer & L = w.layers[(size_t) il];
        DeepSeek4LayerCache & lc = cache.layers[(size_t) il];
        DeepSeek4LayerCache & comp_lc = ds4_comp_cache(cache, w, il);
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];

        // HC pre -> batched attention.
        ggml_tensor * norm_hc = ggml_rms_norm(ctx, state_in, w.hc_eps);
        ggml_tensor * mix_attn = ggml_mul_mat(ctx,
            fc.fn_attn[(size_t) il], norm_hc);
        mix_attn = ggml_reshape_2d(ctx, mix_attn, mix_dim, n_tokens);
        ggml_tensor * attn_base = ds4_fused_hc_base_f32(ctx,
                                                        L.hc_attn_base);
        ggml_tensor * pre_attn = ggml_ds4_hc_pre(
            ctx, mix_attn, attn_base, state_in, n_hc,
            w.n_hc_sinkhorn_iter, hlw.attn.scale_data[0],
            hlw.attn.scale_data[1], hlw.attn.scale_data[2]);
        ggml_tensor * attn_in = ggml_view_2d(ctx, pre_attn, n_embd,
                                             n_tokens, pre_attn->nb[1], 0);
        ggml_tensor * split_attn = ggml_view_2d(
            ctx, pre_attn, mix_dim, n_tokens, pre_attn->nb[1],
            (size_t) n_embd * sizeof(float));

        std::vector<DeepSeek4I32InputBinding> i32_inputs;
        std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
        std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
        std::vector<DeepSeek4F32ArrayBinding> f32_array_inputs;
        ggml_tensor * attn_normed = build_rms_norm(ctx, attn_in,
                                                   L.attn_norm, w.rms_eps);
        const DeepSeek4AttentionImpl attention_impl =
            cache.prefill_mode == PrefillAttentionMode::Sparse
                ? DeepSeek4AttentionImpl::SparseFlash
                : DeepSeek4AttentionImpl::DenseFlash;
        ggml_tensor * attn_out = build_mla_attention(
            ctx, gf, attn_normed, w, L, lc, comp_lc, il, kv_start, n_tokens,
            nullptr, i32_inputs, i32_array_inputs, i64_array_inputs,
            &f32_array_inputs, attention_impl,
            /*boundary_checkpoint=*/nullptr, image_spans);
        if (!attn_out) {
            if (!cached_layer) quality_ggml_free(ctx);
            return fail("attention graph build failed", il);
        }
        ggml_tensor * hc_after_attn = ggml_ds4_hc_post(
            ctx, state_in, attn_out, split_attn, n_hc);

        // HC pre -> batched MoE.
        norm_hc = ggml_rms_norm(ctx, hc_after_attn, w.hc_eps);
        ggml_tensor * mix_ffn = ggml_mul_mat(ctx,
            fc.fn_ffn[(size_t) il], norm_hc);
        mix_ffn = ggml_reshape_2d(ctx, mix_ffn, mix_dim, n_tokens);
        ggml_tensor * ffn_base = ds4_fused_hc_base_f32(ctx, L.hc_ffn_base);
        ggml_tensor * pre_ffn = ggml_ds4_hc_pre(
            ctx, mix_ffn, ffn_base, hc_after_attn, n_hc,
            w.n_hc_sinkhorn_iter, hlw.ffn.scale_data[0],
            hlw.ffn.scale_data[1], hlw.ffn.scale_data[2]);
        ggml_tensor * ffn_in = ggml_view_2d(ctx, pre_ffn, n_embd,
                                            n_tokens, pre_ffn->nb[1], 0);
        ggml_tensor * split_ffn = ggml_view_2d(
            ctx, pre_ffn, mix_dim, n_tokens, pre_ffn->nb[1],
            (size_t) n_embd * sizeof(float));
        ggml_tensor * ffn_normed = build_rms_norm(ctx, ffn_in,
                                                  L.ffn_norm, w.rms_eps);
        ggml_tensor * hash_ids = nullptr;
        ggml_tensor * selection_bias = nullptr;
        ggml_tensor * ffn_out = nullptr;
        const bool hash_routed = il < w.n_hash_layer && L.ffn_gate_tid2eid &&
                                 token_ids && hash_tables[(size_t) il].loaded;
        if (image_batch) {
            // One mechanism for every layer: top-k over probs + a per-token bias.
            if (!L.ffn_gate_bias_vl) {
                if (!cached_layer) quality_ggml_free(ctx);
                return fail("image batch without an image router bias", il);
            }
            selection_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_expert, n_tokens);
            ggml_set_input(selection_bias);
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, n_tokens, selection_bias);
        } else if (hash_routed) {
            hash_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,
                                          w.n_expert_used, n_tokens);
            ggml_set_input(hash_ids);
            ffn_out = ds4_build_hash_routed_ffn(
                ctx, w, L, ffn_normed, hash_ids, n_tokens);
        } else {
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, n_tokens);
        }
        if (!ffn_out) {
            if (!cached_layer) quality_ggml_free(ctx);
            return fail("FFN graph build failed", il);
        }
        ggml_tensor * hc_next = ggml_ds4_hc_post(
            ctx, hc_after_attn, ffn_out, split_ffn, n_hc);

        // Persist HC state for the next layer before this layer's gallocr
        // scratch buffer is reused.
        ggml_tensor * state_copy = ggml_cpy(ctx, hc_next, state_out);
        ggml_set_output(state_copy);
        ggml_build_forward_expand(gf, state_copy);

        ggml_tensor * logits = nullptr;
        if (out_logits && il + 1 == w.n_layer) {
            ggml_tensor * last_hc = ggml_view_2d(
                ctx, hc_next, hc_dim, 1, hc_next->nb[1],
                (size_t) (n_tokens - 1) * hc_next->nb[1]);
            last_hc = ggml_reshape_1d(ctx, last_hc, hc_dim);
            ggml_tensor * out_hc_norm = ggml_rms_norm(ctx, last_hc, w.hc_eps);
            ggml_tensor * out_mix = ggml_mul_mat(ctx, fc.fn_out,
                                                  out_hc_norm);
            out_mix = ggml_reshape_1d(ctx, out_mix, n_hc);
            ggml_tensor * out_base = ds4_fused_hc_base_f32(ctx,
                                                           w.output_hc_base);
            ggml_tensor * final_embd = ggml_ds4_hc_out(
                ctx, out_mix, out_base, last_hc, n_hc,
                hc_out_weights.scale_data[0]);
            ggml_tensor * final_2d = ggml_reshape_2d(ctx, final_embd,
                                                     n_embd, 1);
            ggml_tensor * out_normed = build_rms_norm(ctx, final_2d,
                                                       w.out_norm, w.rms_eps);
            logits = ggml_mul_mat(ctx, w.output, out_normed);
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);
        }

        if (cached_layer) {
            auto remember_unallocated = [&](ggml_tensor * tensor) {
                if (tensor && tensor->data == nullptr &&
                    tensor->buffer == nullptr) {
                    cached_layer->allocated_tensors.push_back(tensor);
                }
            };
            const int n_graph_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_graph_nodes; ++i) {
                ggml_tensor * node = ggml_graph_node(gf, i);
                remember_unallocated(node);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    remember_unallocated(node->src[j]);
                }
            }
            auto & tensors = cached_layer->allocated_tensors;
            std::sort(tensors.begin(), tensors.end());
            tensors.erase(std::unique(tensors.begin(), tensors.end()),
                          tensors.end());
        }
        if (!ds4_prefill_alloc_graph(alloc, gf)) {
            if (!cached_layer) quality_ggml_free(ctx);
            return fail("scratch allocation failed", il);
        }
        for (const auto & b : i32_inputs) {
            ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
        }
        for (const auto & b : i32_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(int32_t) * b.values.size());
        }
        for (const auto & b : i64_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(int64_t) * b.values.size());
        }
        for (const auto & b : f32_array_inputs) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0,
                                    sizeof(float) * b.values.size());
        }
        if (hash_ids) {
            const int n_used = w.n_expert_used;
            hash_scratch.resize((size_t) n_used * n_tokens);
            const auto & table = hash_tables[(size_t) il];
            for (int t = 0; t < n_tokens; ++t) {
                std::memcpy(hash_scratch.data() + (size_t) t * n_used,
                            table.data() + (size_t) token_ids[t] * n_used,
                            sizeof(int32_t) * (size_t) n_used);
            }
            ggml_backend_tensor_set(hash_ids, hash_scratch.data(), 0,
                                    sizeof(int32_t) * hash_scratch.size());
        }
        if (selection_bias) {
            // Image rows: the image router bias. Text rows: the layer's usual
            // bias, or for a hash-routed layer a large bias on exactly the
            // experts its table names, so top-k returns that set.
            constexpr float HASH_PICK = 1.0e4f;
            const size_t n_expert = (size_t) w.n_expert;
            std::vector<float> image_bias(n_expert), text_bias(n_expert, 0.0f);
            ggml_backend_tensor_get(L.ffn_gate_bias_vl, image_bias.data(), 0, sizeof(float) * n_expert);
            if (!hash_routed && L.ffn_exp_probs_b) {
                ggml_backend_tensor_get(L.ffn_exp_probs_b, text_bias.data(), 0, sizeof(float) * n_expert);
            }
            std::vector<float> bias(n_expert * (size_t) n_tokens);
            for (int t = 0; t < n_tokens; ++t) {
                float * row = bias.data() + (size_t) t * n_expert;
                if (vision::image_block_at(image_spans, uint64_t(kv_start) + uint64_t(t))) {
                    std::copy(image_bias.begin(), image_bias.end(), row);
                    continue;
                }
                std::copy(text_bias.begin(), text_bias.end(), row);
                if (hash_routed) {
                    const int32_t * picks = hash_tables[(size_t) il].data() +
                        (size_t) token_ids[t] * (size_t) w.n_expert_used;
                    for (int k = 0; k < w.n_expert_used; ++k) row[picks[k]] = HASH_PICK;
                }
            }
            ggml_backend_tensor_set(selection_bias, bias.data(), 0, sizeof(float) * bias.size());
        }
        if (telemetry) {
            telemetry->full_graph_build_us += ds4_elapsed_us(
                build_t0, Ds4TimingClock::now());
        }

        const auto compute_t0 = Ds4TimingClock::now();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            if (!cached_layer) quality_ggml_free(ctx);
            return fail("compute failed", il);
        }
        ds41_record_indexer_graph(gf);
        if (telemetry) {
            telemetry->full_graph_compute_us += ds4_elapsed_us(
                compute_t0, Ds4TimingClock::now());
        }

        capture_layer(il, state_out);

        if (logits && out_logits) {
            out_logits->resize((size_t) w.n_vocab);
            ggml_backend_tensor_get(logits, out_logits->data(), 0,
                                    sizeof(float) * (size_t) w.n_vocab);
        }

        ds4_advance_comp_counters(w, il, lc, next_pos);
        if (cached_layer) {
            cached_layer->i32_inputs = std::move(i32_inputs);
            cached_layer->i32_array_inputs = std::move(i32_array_inputs);
            cached_layer->i64_array_inputs = std::move(i64_array_inputs);
            // Dense/ratio-128 layers often have byte-identical causal masks.
            // Retaining one quadratic host array per layer costs several GiB
            // at wide chunks, even though GPU scratch is already shared.
            // Share only identical immutable values; tensors remain per-layer.
            for (auto & b : f32_array_inputs) {
                cached_layer->f32_array_inputs.push_back({
                    b.tensor, graph_cache->f32_input_values.intern(std::move(b.values))});
            }
            cached_layer->hash_ids = hash_ids;
            cached_layer->logits = logits;
        } else {
            quality_ggml_free(ctx);
        }
        std::swap(state_in, state_out);
    }

    if (cache_build) {
        graph_cache->ready = true;
    } else {
        quality_buffer_free(state_buf);
        quality_ggml_free(state_ctx);
    }
    cache.cur_pos = next_pos;
    return (out_logits && out_logits->empty()) ? -1 : 1;
}


static bool initialize_layer_range_cache(
        DeepSeek4LayerRangeCache & runtime, ggml_backend_t backend, int device,
        const DeepSeek4Weights & w, int layer_begin, int layer_end, bool owns_output);

DeepSeek4PrefillPass::~DeepSeek4PrefillPass() { release(); }

void DeepSeek4PrefillPass::release() {
    if (state_buf_) { quality_buffer_free(state_buf_); state_buf_ = nullptr; }
    if (state_ctx_) { quality_ggml_free(state_ctx_); state_ctx_ = nullptr; }
    state_in_ = state_out_ = nullptr;
}

bool DeepSeek4PrefillPass::begin(ggml_backend_t backend, int device, const DeepSeek4Weights & w,
                                 const std::vector<DeepSeek4PrefillSeq> & seqs, std::string & error) {
    release();
    w_ = nullptr;
    const auto fail_early = [&](const char * why) { error = why; return false; };
    if (!backend || seqs.empty() || w.moe_hybrid || !ds4_backend_is_gpu(backend))
        return fail_early("shared prefill needs a full model on one GPU");
    int total = 0;
    for (const auto & s : seqs) {
        if (!s.cache || !s.embed || !s.token_ids || s.n_tokens < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS || s.kv_start < 0 ||
            s.cache->prefill_mode == PrefillAttentionMode::Exact ||
            s.kv_start + s.n_tokens > s.cache->max_ctx)
            return fail_early("invalid shared prefill sequence");
        total += s.n_tokens;
    }
    if (total > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS) return fail_early("shared prefill exceeds the pass size");

    // Runtime (HC weights, hash tables, HC mirrors) from the first cache.
    DeepSeek4Cache & owner = *seqs.front().cache;
    if (!owner.layer_range_cache) owner.layer_range_cache = new DeepSeek4LayerRangeCache();
    DeepSeek4LayerRangeCache & runtime = *owner.layer_range_cache;
    if (!runtime.matches(w, backend, device, 0, w.n_layer, true) &&
        !initialize_layer_range_cache(runtime, backend, device, w, 0, w.n_layer, true))
        return fail_early("layer runtime initialization failed");
    auto & fc = runtime.fused_decode_graph_cache;
    if (fc.owner_ctx != w.ctx || fc.backend != backend) {
        fc.destroy(); fc.owner_ctx = w.ctx; fc.backend = backend;
    }
    if (!ds4_fused_ensure_fn_mirrors(fc, backend, w, runtime.hc_layer_weights, runtime.hc_output_weights))
        return fail_early("HC weight mirrors failed");

    const int n_embd = w.n_embd, n_hc = w.n_hc;
    const int64_t hc_dim = (int64_t) n_embd * n_hc;

    // Row offsets, concatenated ids and "is image row" flags for the pass.
    offset_.assign(seqs.size(), 0);
    ids_.assign((size_t) total, 0);
    image_row_.assign((size_t) total, 0);
    any_image_ = false;
    for (size_t k = 0, off = 0; k < seqs.size(); off += (size_t) seqs[k].n_tokens, ++k) {
        offset_[k] = (int) off;
        std::copy_n(seqs[k].token_ids, seqs[k].n_tokens, ids_.begin() + (ptrdiff_t) off);
        for (int t = 0; t < seqs[k].n_tokens; ++t) {
            if (vision::image_block_at(seqs[k].image_spans, uint64_t(seqs[k].kv_start + t))) {
                image_row_[off + (size_t) t] = 1;
                any_image_ = true;
            }
        }
    }

    ggml_init_params state_params{};
    state_params.mem_size = 4 * ggml_tensor_overhead() + 4096;
    state_params.no_alloc = true;
    state_ctx_ = quality_ggml_init(state_params);
    if (!state_ctx_) return fail_early("state context failed");
    state_in_ = ggml_new_tensor_2d(state_ctx_, GGML_TYPE_F32, hc_dim, total);
    state_out_ = ggml_new_tensor_2d(state_ctx_, GGML_TYPE_F32, hc_dim, total);
    state_buf_ = quality_alloc_ctx(state_ctx_, backend);
    if (!state_buf_) { release(); return fail_early("state allocation failed"); }
    {
        std::vector<float> initial((size_t) hc_dim * total);
        for (size_t k = 0; k < seqs.size(); ++k) {
            for (int t = 0; t < seqs[k].n_tokens; ++t) {
                float * dst = initial.data() + (size_t) (offset_[k] + t) * hc_dim;
                for (int h = 0; h < n_hc; ++h) {
                    std::memcpy(dst + (size_t) h * n_embd, seqs[k].embed + (size_t) t * n_embd,
                                sizeof(float) * (size_t) n_embd);
                }
            }
        }
        ggml_backend_tensor_set(state_in_, initial.data(), 0, sizeof(float) * initial.size());
    }
    backend_ = backend;
    seqs_ = seqs;
    for (auto & s : seqs_) s.embed = nullptr;  // read above only
    total_ = total;
    next_layer_ = 0;
    w_ = &w;
    return true;
}

bool DeepSeek4PrefillPass::run_layers(int count, std::string & error) {
    if (!w_ || !state_buf_ || done() || count <= 0) {
        error = "no shared prefill pass to run";
        return false;
    }
    const DeepSeek4Weights & w = *w_;
    Ds4ModelWorkspaceScope model_workspace_scope(w,*seqs_.front().cache);
    if(w.adaptive_runtime){auto store=std::atomic_load(&w.graph_workspaces);for(auto&seq:seqs_){
        if(auto previous=seq.cache->graph_workspaces.lock();previous&&previous!=store)throw std::runtime_error("prefill cache model workspace generation changed");
        seq.cache->graph_workspaces=store;
    }}
    ggml_backend_t backend = backend_;
    const int total = total_;
    DeepSeek4LayerRangeCache & runtime = *seqs_.front().cache->layer_range_cache;
    auto & fc = runtime.fused_decode_graph_cache;
    const auto & hc_weights = runtime.hc_layer_weights;
    const auto & hash_tables = runtime.hash_routing_tables;
    const int n_embd = w.n_embd, n_hc = w.n_hc;
    const int64_t mix_dim = 2 * (int64_t) n_hc + (int64_t) n_hc * n_hc;

    ggml_gallocr_t alloc = ds4_layer_major_get_shared_alloc(w, backend);
    const size_t meta_bytes = 160u * 1024 * 1024;
    if (ds4_layer_major_meta_owner != w.ctx) {
        quality_retire_host_vector(ds4_layer_major_meta_arena);
        ds4_layer_major_meta_owner = w.ctx;
    }
    if (ds4_layer_major_meta_arena.size() < meta_bytes) {
        if (!sequence_quality_host_capacity(&ds4_layer_major_meta_arena, meta_bytes)) return false;
        ds4_layer_major_meta_arena.resize(meta_bytes);
    }
    // A failed layer leaves the caches partly advanced: the pass is over.
    auto fail = [&](const char * what, int il) {
        std::fprintf(stderr, "[deepseek4-prefill-multi] %s at layer %d\n", what, il);
        release();
        next_layer_ = w.n_layer;
        error = what;
        return false;
    };
    if (!alloc) return fail("shared allocator unavailable", -1);

    std::vector<int32_t> hash_scratch;
    const int layer_end = std::min(w.n_layer, next_layer_ + count);
    for (int il = next_layer_; il < layer_end; ++il) {
        ggml_init_params params{};
        params.mem_size = ds4_layer_major_meta_arena.size();
        params.mem_buffer = ds4_layer_major_meta_arena.data();
        params.no_alloc = true;
        ggml_context * ctx = quality_ggml_init(params);
        if (!ctx) return fail("metadata allocation failed", il);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 65536, false);
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        const HcLayerWeightsCpu & hlw = hc_weights[(size_t) il];

        // HC pre over every row of every sequence.
        ggml_tensor * norm_hc = ggml_rms_norm(ctx, state_in_, w.hc_eps);
        ggml_tensor * mix_attn = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, fc.fn_attn[(size_t) il], norm_hc),
                                                 mix_dim, total);
        ggml_tensor * pre_attn = ggml_ds4_hc_pre(
            ctx, mix_attn, ds4_fused_hc_base_f32(ctx, L.hc_attn_base), state_in_, n_hc,
            w.n_hc_sinkhorn_iter, hlw.attn.scale_data[0], hlw.attn.scale_data[1], hlw.attn.scale_data[2]);
        ggml_tensor * attn_in = ggml_view_2d(ctx, pre_attn, n_embd, total, pre_attn->nb[1], 0);
        ggml_tensor * split_attn = ggml_view_2d(ctx, pre_attn, mix_dim, total, pre_attn->nb[1],
                                                (size_t) n_embd * sizeof(float));
        ggml_tensor * attn_normed = ggml_cont(ctx, build_rms_norm(ctx, attn_in, L.attn_norm, w.rms_eps));

        // Attention per sequence, each against its own cache.
        std::vector<DeepSeek4I32InputBinding> i32_inputs;
        std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
        std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
        std::vector<DeepSeek4F32ArrayBinding> f32_array_inputs;
        ggml_tensor * attn_out = nullptr;
        for (size_t k = 0; k < seqs_.size(); ++k) {
            const DeepSeek4PrefillSeq & s = seqs_[k];
            ggml_tensor * rows = ggml_view_2d(ctx, attn_normed, n_embd, s.n_tokens, attn_normed->nb[1],
                                              (size_t) offset_[k] * attn_normed->nb[1]);
            ggml_tensor * out = build_mla_attention(
                ctx, gf, rows, w, L, s.cache->layers[(size_t) il], ds4_comp_cache(*s.cache, w, il), il,
                s.kv_start, s.n_tokens,
                nullptr, i32_inputs, i32_array_inputs, i64_array_inputs, &f32_array_inputs,
                DeepSeek4AttentionImpl::SparseFlash, /*boundary_checkpoint=*/nullptr, s.image_spans);
            if (!out) { quality_ggml_free(ctx); return fail("attention graph build failed", il); }
            attn_out = attn_out ? ggml_concat(ctx, attn_out, out, 1) : out;
        }
        ggml_tensor * hc_after_attn = ggml_ds4_hc_post(ctx, state_in_, attn_out, split_attn, n_hc);

        // HC pre -> one MoE FFN over all rows.
        norm_hc = ggml_rms_norm(ctx, hc_after_attn, w.hc_eps);
        ggml_tensor * mix_ffn = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, fc.fn_ffn[(size_t) il], norm_hc),
                                                mix_dim, total);
        ggml_tensor * pre_ffn = ggml_ds4_hc_pre(
            ctx, mix_ffn, ds4_fused_hc_base_f32(ctx, L.hc_ffn_base), hc_after_attn, n_hc,
            w.n_hc_sinkhorn_iter, hlw.ffn.scale_data[0], hlw.ffn.scale_data[1], hlw.ffn.scale_data[2]);
        ggml_tensor * ffn_in = ggml_view_2d(ctx, pre_ffn, n_embd, total, pre_ffn->nb[1], 0);
        ggml_tensor * split_ffn = ggml_view_2d(ctx, pre_ffn, mix_dim, total, pre_ffn->nb[1],
                                               (size_t) n_embd * sizeof(float));
        ggml_tensor * ffn_normed = build_rms_norm(ctx, ffn_in, L.ffn_norm, w.rms_eps);
        const bool hash_routed = il < w.n_hash_layer && L.ffn_gate_tid2eid && hash_tables[(size_t) il].loaded;
        ggml_tensor * selection_bias = nullptr;
        ggml_tensor * hash_ids = nullptr;
        ggml_tensor * ffn_out = nullptr;
        if (any_image_) {
            if (!L.ffn_gate_bias_vl) { quality_ggml_free(ctx); return fail("image rows without an image router bias", il); }
            selection_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_expert, total);
            ggml_set_input(selection_bias);
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, total, selection_bias);
        } else if (hash_routed) {
            hash_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, w.n_expert_used, total);
            ggml_set_input(hash_ids);
            ffn_out = ds4_build_hash_routed_ffn(ctx, w, L, ffn_normed, hash_ids, total);
        } else {
            ffn_out = build_moe_ffn(ctx, ffn_normed, w, L, il, total);
        }
        if (!ffn_out) { quality_ggml_free(ctx); return fail("FFN graph build failed", il); }
        ggml_tensor * hc_next = ggml_ds4_hc_post(ctx, hc_after_attn, ffn_out, split_ffn, n_hc);
        ggml_tensor * state_copy = ggml_cpy(ctx, hc_next, state_out_);
        ggml_set_output(state_copy);
        ggml_build_forward_expand(gf, state_copy);

        if (!ds4_prefill_alloc_graph(alloc, gf)) { quality_ggml_free(ctx); return fail("scratch allocation failed", il); }
        for (const auto & b : i32_inputs) ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
        for (const auto & b : i32_array_inputs)
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int32_t) * b.values.size());
        for (const auto & b : i64_array_inputs)
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int64_t) * b.values.size());
        for (const auto & b : f32_array_inputs)
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(float) * b.values.size());
        if (hash_ids) {
            const int n_used = w.n_expert_used;
            hash_scratch.resize((size_t) n_used * total);
            const auto & table = hash_tables[(size_t) il];
            for (int t = 0; t < total; ++t) {
                std::memcpy(hash_scratch.data() + (size_t) t * n_used, table.data() + (size_t) ids_[(size_t) t] * n_used,
                            sizeof(int32_t) * (size_t) n_used);
            }
            ggml_backend_tensor_set(hash_ids, hash_scratch.data(), 0, sizeof(int32_t) * hash_scratch.size());
        }
        if (selection_bias) {
            // Same rule as the single-sequence image path: image rows take the
            // image router bias; text rows the layer bias, and on hash-routed
            // layers a large bias on exactly the experts the table names.
            constexpr float HASH_PICK = 1.0e4f;
            const size_t n_expert = (size_t) w.n_expert;
            std::vector<float> image_bias(n_expert), text_bias(n_expert, 0.0f);
            ggml_backend_tensor_get(L.ffn_gate_bias_vl, image_bias.data(), 0, sizeof(float) * n_expert);
            if (!hash_routed && L.ffn_exp_probs_b)
                ggml_backend_tensor_get(L.ffn_exp_probs_b, text_bias.data(), 0, sizeof(float) * n_expert);
            std::vector<float> bias(n_expert * (size_t) total);
            for (int t = 0; t < total; ++t) {
                float * row = bias.data() + (size_t) t * n_expert;
                if (image_row_[(size_t) t]) { std::copy(image_bias.begin(), image_bias.end(), row); continue; }
                std::copy(text_bias.begin(), text_bias.end(), row);
                if (hash_routed) {
                    const int32_t * picks = hash_tables[(size_t) il].data() +
                        (size_t) ids_[(size_t) t] * (size_t) w.n_expert_used;
                    for (int j = 0; j < w.n_expert_used; ++j) row[picks[j]] = HASH_PICK;
                }
            }
            ggml_backend_tensor_set(selection_bias, bias.data(), 0, sizeof(float) * bias.size());
        }
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { quality_ggml_free(ctx); return fail("compute failed", il); }
        quality_ggml_free(ctx);
        const int ratio = (int) w.compress_ratios[(size_t) il];
        for (const auto & s : seqs_) {
            if (ratio <= 0) continue;
            DeepSeek4LayerCache & lc = s.cache->layers[(size_t) il];
            const int next_pos = s.kv_start + s.n_tokens;
            lc.n_comp = std::max(lc.n_comp, next_pos / ratio);
            if (ratio == 4) lc.n_index_comp = std::max(lc.n_index_comp, next_pos / ratio);
        }
        std::swap(state_in_, state_out_);
    }
    next_layer_ = layer_end;
    if (done()) {
        for (const auto & s : seqs_) s.cache->cur_pos = s.kv_start + s.n_tokens;
        release();
    }
    return true;
}

static bool ds4_hc_layer_weights_ready(const HcWeightsCpu & weights,
                                       int n_embd,
                                       int n_hc) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    const size_t mix_dim = (size_t)(2 * n_hc + n_hc * n_hc);
    return weights.loaded &&
           weights.fn_data.size() >= hc_dim * mix_dim &&
           weights.scale_data.size() >= 3 &&
           weights.base_data.size() >= mix_dim;
}

static bool ds4_hc_output_weights_ready(const HcWeightsCpu & weights,
                                        int n_embd,
                                        int n_hc) {
    const size_t hc_dim = (size_t)n_embd * (size_t)n_hc;
    return weights.loaded &&
           weights.fn_data.size() >= hc_dim * (size_t)n_hc &&
           !weights.scale_data.empty() &&
           weights.base_data.size() >= (size_t)n_hc;
}

static bool initialize_layer_range_cache(
        DeepSeek4LayerRangeCache & runtime,
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & w,
        int layer_begin,
        int layer_end,
        bool owns_output) {
    runtime.reset(/*keep_index_selection=*/true);
    if (layer_begin < 0 || layer_end < layer_begin || layer_end > w.n_layer) {
        std::fprintf(stderr,
                     "[deepseek4] invalid HC cache layer range [%d,%d) for %d layers\n",
                     layer_begin, layer_end, w.n_layer);
        return false;
    }

    if (!sequence_quality_host_capacity(&runtime, sizeof(runtime) + size_t(w.n_layer) * (sizeof(HcLayerWeightsCpu) + sizeof(HashRoutingTableCpu) + sizeof(DeepSeek4CachedLayerAlloc) + 2*sizeof(DeepSeek4CachedDecodeHcPreGraph) + sizeof(DeepSeek4CachedDecodeFfnGraph) + sizeof(std::vector<DeepSeek4CachedDecodeAttnGraph>)))) return false;
    runtime.hc_layer_weights.resize((size_t)w.n_layer);
    runtime.hash_routing_tables.assign((size_t)w.n_layer, {});
    runtime.cached_attn_allocs.assign((size_t)w.n_layer, {});
    runtime.cached_decode_attn_hc_pre_graphs.assign((size_t)w.n_layer, {});
    runtime.cached_decode_ffn_hc_pre_graphs.assign((size_t)w.n_layer, {});
    runtime.cached_decode_attn_graphs.assign((size_t)w.n_layer, {});
    runtime.cached_decode_ffn_graphs.assign((size_t)w.n_layer, {});

    for (int il = layer_begin; il < layer_end; ++il) {
        const DeepSeek4Layer & layer = w.layers[(size_t)il];
        HcLayerWeightsCpu & cached = runtime.hc_layer_weights[(size_t)il];
        const bool attn_loaded = load_hc_weights_cpu(
            cached.attn, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, w,backend);
        const bool ffn_loaded = load_hc_weights_cpu(
            cached.ffn, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, w,backend);
        if (!attn_loaded || !ds4_hc_layer_weights_ready(cached.attn, w.n_embd, w.n_hc)) {
            std::fprintf(stderr,
                         "[deepseek4] missing or invalid HC attention weights for layer %d\n", il);
            runtime.reset();
            return false;
        }
        if (!ffn_loaded || !ds4_hc_layer_weights_ready(cached.ffn, w.n_embd, w.n_hc)) {
            std::fprintf(stderr,
                         "[deepseek4] missing or invalid HC FFN weights for layer %d\n", il);
            runtime.reset();
            return false;
        }
        if (il < w.n_hash_layer && layer.ffn_gate_tid2eid) {
            if (!load_hash_routing_cpu(runtime.hash_routing_tables[(size_t)il],
                                  layer.ffn_gate_tid2eid,w,backend) && sequence_quality_allocation) {
                runtime.reset();
                return false;
            }
        }
    }

    // With the staggered pre-mix there is no output_hc_*: the head collapses
    // with the last FFN's pre coefficients (see ds4_hc_collapse).
    if (owns_output && !w.hc_staggered_pre) {
        if (!load_hc_weights_cpu(runtime.hc_output_weights,
                                 w.output_hc_fn,
                                 w.output_hc_scale,
                                 w.output_hc_base, w,backend) ||
            !ds4_hc_output_weights_ready(runtime.hc_output_weights, w.n_embd, w.n_hc)) {
            std::fprintf(stderr, "[deepseek4] missing or invalid HC output weights\n");
            runtime.reset();
            return false;
        }
    }

    runtime.owner_weights = &w;
    runtime.owner_ctx = w.ctx;
    runtime.backend = backend;
    runtime.device = device;
    runtime.layer_begin = layer_begin;
    runtime.layer_end = layer_end;
    runtime.owns_output = owns_output;
    return true;
}

struct Ds4PagedGatheredRuntime {
    uint64_t engram_prefix_submissions=0;
    DeepSeek4LayerRangeCache model;
    std::shared_ptr<PagedEngramWorker> engram_worker; // destroyed before graph/upload owners
    std::shared_ptr<PagedEngramSeedRead> engram_seed; // drains before worker/model retirement

    const MoeHybridStorage * hybrid_identity = nullptr;
    ggml_backend_t hybrid_cpu_backend = nullptr;
    ggml_backend_t hybrid_cold_backend = nullptr;
};

void deepseek4_paged_engram_cancel_seed(DeepSeek4PagedCache &cache) noexcept {
    auto *rt=static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
    if(rt&&rt->engram_seed)rt->engram_seed->cancel();
}
bool deepseek4_paged_engram_prefetch_seed(ggml_backend_t backend,const DeepSeek4Weights &w,
    DeepSeek4PagedCache &cache,int32_t token,int position,int slot) {
#if defined(LUCE_BACKEND_HIP)
    if(!ds4_env_flag("LUCE_DS41_ENGRAM_SEED_READ_AHEAD")||!w.adaptive_runtime||
       !w.engram_runtime||w.engram_runtime->n_layers()!=2||w.engram_runtime->hasher().cols()!=24||
       slot<0||size_t(slot)>=cache.engram_tokens.size()||position<0||token<0||token>=w.n_vocab)return false;
    try {
        auto *rt=static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
        if(!rt){auto owner=std::make_unique<Ds4PagedGatheredRuntime>();rt=owner.release();cache.gathered_runtime=rt;}
        auto pool=w.adaptive_runtime->owner_metadata_pool();
        if(!rt->engram_worker)rt->engram_worker=pinned_shared_owner<PagedEngramWorker>(pool);
        if(!rt->engram_seed){
            NumericUploadLayout layout;layout.keys=2*6*24*256;
            layout.reader_bytes=DeepSeek4EngramReadScratch::required_bytes(5,2,24);
            const size_t bytes=layout.bytes();
            auto ticket=ggml_backend_cuda_reserve_workspace(backend,bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
            if(!ticket)return false;
            auto owner=PinnedGraphMetadata::create(pool,bytes,std::move(ticket));
            NumericUploadLayout::Views views;layout.bind(owner->data(),&views);
            auto reader=pinned_shared_owner<DeepSeek4EngramReadScratch>(pool,owner,views.reader,layout.reader_bytes,5,2,24);
            rt->engram_seed=pinned_shared_owner<PagedEngramSeedRead>(pool,rt->engram_worker,owner,reader,views.keys.data());
        }
        return rt->engram_seed->start(w.engram_runtime,cache.engram_tokens[size_t(slot)],token,position,slot);
    }catch(const std::exception &error){
        deepseek4_paged_engram_cancel_seed(cache);
        std::fprintf(stderr,"[ds41-engram-seed] unavailable: %s; using full cohort read\n",error.what());
    }
#else
    (void)backend;(void)w;(void)cache;(void)token;(void)position;(void)slot;
#endif
    return false;
}

bool deepseek4_paged_engram_prefetch_cohort(const DeepSeek4Weights &w,
    DeepSeek4PagedCache &cache,const int32_t *tokens,size_t count,int position,int slot) {
    auto *rt=static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
    if(!rt||!rt->engram_seed||!tokens||count<1||count>5||slot<0||
       size_t(slot)>=cache.engram_tokens.size())return false;
    for(size_t i=0;i<count;++i)if(tokens[i]<0||tokens[i]>=w.n_vocab)return false;
    try{return rt->engram_seed->start_cohort(w.engram_runtime,cache.engram_tokens[size_t(slot)],
        tokens,count,position,slot);}
    catch(const std::exception &error){rt->engram_seed->cancel();
        std::fprintf(stderr,"[ds41-engram-cohort] unavailable: %s; using late cohort read\n",error.what());return false;}
}

void deepseek4_release_paged_gathered_runtime(DeepSeek4PagedCache & cache) {
    delete static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
    cache.gathered_runtime = nullptr;
}

bool deepseek4_evict_paged_gathered_graphs(DeepSeek4PagedCache &cache) {
    auto *runtime = static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
    if (!runtime) return false;
    const auto has_graph_owner = [](const DeepSeek4FusedDecodeGraph &graph) {
        return graph.sg.ctx || graph.sg.alloc || graph.sg.commit_ctx || graph.sg.commit_buffer ||
               graph.sg.meta_pinned_owner || graph.sg.paged_tree_meta_arena ||
               !graph.sg.meta_arena.empty() || graph.sched;
    };
    const auto has_verify_owners = [&](const Ds4FusedVerifyCache &verify) {
        for (size_t i = 0; i < verify.slots.size(); ++i)
            if (has_graph_owner(verify.slots[i]) || verify.extra[i].pinned_upload_owner ||
                verify.extra[i].pinned_upload_reader)
                return true;
        return false;
    };
    if(runtime->engram_seed){runtime->engram_seed->cancel();runtime->engram_seed.reset();}
    auto &model = runtime->model;
    bool live = has_verify_owners(model.fused_verify_graph_cache) ||
                has_verify_owners(model.fused_capture_graph_cache);
    for (const auto &graph : model.fused_decode_graph_cache.slots)
        live = live || has_graph_owner(graph);
    // This runtime is constructed only by gathered execution: its reproducible
    // compute graphs live in the three fused caches above. HC CPU/device mirrors,
    // hash tables and identity bindings are model owners and remain resident.
    if (!live) return false;
    if (model.backend) ggml_backend_synchronize(model.backend);
    model.prepare_for_new_prefill();
    return true;
}

bool deepseek4_make_room_paged_gathered(const DeepSeek4Weights &w,DeepSeek4PagedCache &cache,
                                       size_t required_mandatory_slack) {
#if defined(LUCE_BACKEND_HIP)
    if(!w.adaptive_runtime)return true;
    auto bank=std::atomic_load(&w.adaptive_runtime->maintenance_state()->workspace);
    if(!bank)return false;
    const size_t required=std::max(required_mandatory_slack,size_t(w.admitted_paged_feature_headroom));
    const auto enough=[&]{auto s=bank->snapshot();return s.used<=s.capacity&&required<=s.capacity-s.used;};
    if(enough())return true;
    auto *rt=static_cast<Ds4PagedGatheredRuntime*>(cache.gathered_runtime);
    if(!rt){auto s=bank->snapshot();return s.used<=s.capacity&&required_mandatory_slack<=s.capacity-s.used;}
    if(rt->engram_seed)rt->engram_seed->cancel();
    auto &model=rt->model;
    ds4_fused_cache_admit_bank(model.fused_verify_graph_cache,model.fused_verify_graph_cache.slots.size(),model.backend,nullptr,bank,required);
    if(!enough())ds4_fused_cache_admit_bank(model.fused_capture_graph_cache,model.fused_capture_graph_cache.slots.size(),model.backend,nullptr,bank,required);
    if(!enough()) {if(model.backend)ggml_backend_synchronize(model.backend);model.fused_decode_graph_cache.evict_graphs();}
    // The watermark is an optional-cache target, not a second mandatory
    // reservation. After exhausting optional owners, honor the actual request.
    const auto state=bank->snapshot();
    return state.used<=state.capacity&&required_mandatory_slack<=state.capacity-state.used;
#else
    (void)w;(void)cache;(void)required_mandatory_slack;return true;
#endif
}

// Owner-only admission boundary. Peer graph arenas are reproducible; paged
// KV/compressor/Engram/slot state remains owned by the untouched paged cache.
static void ds4_retire_peer_graphs(ggml_backend_t backend, const DeepSeek4LayerMajorBand *band,
                                   int layer) {
    if (!band || !band->retire_peer_graphs)
        return;
    ggml_backend_synchronize(backend);
    const auto bank = band->mandatory_bank;
    const auto before = bank ? bank->snapshot() : MandatoryWorkspaceBank::Snapshot{};
    band->retire_peer_graphs();
    const auto after = bank ? bank->snapshot() : MandatoryWorkspaceBank::Snapshot{};
    std::fprintf(stderr,
                 "[deepseek4] retired peer paged graph arenas at prefill growth layer=%d "
                 "bank_used=%zu->%zu bank_physical=%zu->%zu\n",
                 layer, before.used, after.used, before.physical, after.physical);
}

static bool ds4_paged_gathered_step_impl(
        ggml_backend_t backend, int device, const DeepSeek4Weights & w,
        DeepSeek4PagedCache & cache, const float * embeddings,
        const int32_t * token_ids, const int64_t * positions,
        const int32_t * slots, uint32_t lanes, const int32_t * block_tables,
        uint32_t block_table_stride, bool bucket_history,
        const uint8_t * logit_lanes,
        std::vector<float> & out_logits, std::vector<int32_t> & out_argmax,
        MoeHybridStorage * hybrid,
        MoeHybridRoutingStats * routing_stats,
        DeepSeek4StepTelemetry * telemetry, const uint64_t * adaptive_rows,
        float * pinned_logits, size_t pinned_logits_capacity,
        const std::vector<int> * capture_layers,
        float * captured_features, size_t captured_features_capacity,
        DeepSeek4PagedObservationTransaction * deferred_observations,
        const DeepSeek4PagedPrefixSnapshots * prefix_snapshots,
        const DeepSeek4PagedCohortGraphInputs *cohort) {
    const uint32_t max_rows=cohort?uint32_t(PagedMtpCohortRows::max_rows):uint32_t(DEEPSEEK4_MAX_GATHERED_ROWS);
    uint64_t row_profiles=0;
    if(adaptive_rows) {
        if(lanes>16)return false;
        const auto *identities=reinterpret_cast<const ds41_sample_row*>(adaptive_rows);
        for(uint32_t row=0;row<lanes;++row) {
            if(identities[row].serving_profile>2)return false;
            if(identities[row].valid)row_profiles |= identities[row].serving_profile<<(2*row);
        }
        if(row_profiles && !w.adaptive_runtime)return false;
    }
    if(cohort) {
        const auto &manifest=cohort->snapshots.manifest;
        if(deferred_observations || prefix_snapshots || !w.adaptive_runtime || lanes!=manifest.rows ||
           !positions || !slots || !adaptive_rows || hybrid || bucket_history)return false;
        const auto canonical=PagedMtpCohortRows::make(manifest.sequences.data(),manifest.slots,cache.plan.max_ctx);
        if(canonical.rows!=manifest.rows)return false;
        for(size_t row=0;row<manifest.rows;++row)
            if(slots[row]!=canonical.row_slots[row] || positions[row]!=int64_t(canonical.identities[row].position) ||
               std::memcmp(&manifest.identities[row],&canonical.identities[row],sizeof(ds41_sample_row)))return false;
    }
    const auto step_t0 = Ds4TimingClock::now();
    if (prefix_snapshots) {
        if (!slots || !positions || lanes < 2) return false;
        for (uint32_t t=0;t<lanes;++t)
            if (slots[t] != slots[0] || positions[t] != positions[0]+t) return false;
    }
    if (deferred_observations && deferred_observations->active()) return false;
    const std::vector<int> no_capture;
    const auto & capture_ids = capture_layers ? *capture_layers : no_capture;
    if (!capture_ids.empty()) {
        if (!captured_features || w.n_embd <= 0 ||
            capture_ids.size() > size_t(w.n_layer) ||
            captured_features_capacity / size_t(w.n_embd) / capture_ids.size() < lanes)
            return false;
        for (int layer : capture_ids)
            if (layer < 0 || layer >= w.n_layer) return false;
    }
    // Adaptive callers must never silently regain a pageable vocabulary
    // readback through the portable legacy vector transport.
    if(w.adaptive_runtime&&!pinned_logits)return false;
    if(pinned_logits && (w.n_vocab<=0||lanes>max_rows||
       pinned_logits_capacity<size_t(w.n_vocab)*lanes))return false;
    if (!backend || !embeddings || !positions || !slots || !block_tables ||
        !logit_lanes ||
        lanes < 1 || lanes > max_rows ||
        cache.layers.size() != (size_t) w.n_layer ||
        block_table_stride < cache.plan.max_blocks_per_sequence) return false;
    // Bound opaque addressing/control vectors BEFORE their first resize.
    // These integer page maps are not KV/activation payloads, but must fit
    // the source-qualified platform allowance rather than arbitrary input.
    if(w.adaptive_runtime && (lanes>max_rows||hybrid||bucket_history||!token_ids||
       cache.plan.slots<1||cache.plan.slots>5||!ds41_adaptive_context_supported(cache.plan.max_ctx)||
       block_table_stride!=cache.plan.max_blocks_per_sequence||
       uint64_t(cache.plan.physical_blocks)>uint64_t(cache.plan.slots)*((uint64_t(cache.plan.max_ctx)+127)/128)))return false;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (slots[lane] < 0) continue;
        if ((uint32_t) slots[lane] >= cache.plan.slots || positions[lane] < 0 ||
            (uint64_t) positions[lane] >= cache.plan.max_ctx ||
            positions[lane] > INT32_MAX) return false;
        int64_t previous_position = -1;
        for (uint32_t prior = 0; prior < lane; ++prior) {
            if (slots[prior] != slots[lane]) continue;
            previous_position = positions[prior];
            for (uint32_t logical = 0; logical < block_table_stride; ++logical) {
                if (block_tables[(size_t)prior * block_table_stride + logical] !=
                    block_tables[(size_t)lane * block_table_stride + logical]) return false;
            }
        }
        if (previous_position >= 0 && (hybrid || bucket_history ||
                         positions[lane] != previous_position + 1)) return false;
    }
    // Immutable prefix pages may alias across slots. Every page written by
    // this invocation must remain exclusive, including reads by other rows.
    if (!paged_step_aliases_valid(cache.plan.physical_blocks,DS4_PAGE_TOKENS,
            positions,slots,lanes,block_tables,block_table_stride)) {
        std::fprintf(stderr,"[deepseek4-paged] writable or misaligned shared page mapping\n");
        return false;
    }
    const auto build_t0 = Ds4TimingClock::now();
    const DeepSeek4RoctxRange roctx_range(
        "ds4.paged_gathered_step",
        {InferencePhase::Batched, static_cast<int>(lanes), 0, w.n_layer,
         device});
#if defined(GGML_USE_HIP)
    auto adaptive_runtime=w.adaptive_runtime;
    hipStream_t adaptive_stream=nullptr;
    std::shared_ptr<void> adaptive_transaction;
    size_t adaptive_valid=0;
    if(adaptive_runtime) {
        if(!adaptive_rows || lanes>max_rows || hybrid)return false;
        adaptive_stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        auto *rows=reinterpret_cast<const ds41_sample_row*>(adaptive_rows);
        for(uint32_t i=0;i<lanes;++i) {
            if(rows[i].valid!=uint64_t(slots[i]>=0) ||
               (rows[i].valid && rows[i].position!=uint64_t(positions[i])))return false;
            adaptive_valid+=rows[i].valid==1;
        }
        if(cohort) {
            if(!adaptive_runtime->validate_paged_cohort_execution(adaptive_stream,cohort->snapshots.manifest,cohort->active_transaction))return false;
            adaptive_transaction=cohort->active_transaction;
        } else adaptive_transaction=adaptive_runtime->begin_paged_batch(adaptive_stream,rows,lanes);
    }
#endif
    auto * rt = static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
    if (!rt) {
        rt = new (std::nothrow) Ds4PagedGatheredRuntime;
        if (!rt) return false;
        cache.gathered_runtime = rt;
    }
    if (rt->hybrid_identity != hybrid ||
        rt->hybrid_cpu_backend != (hybrid ? hybrid->cpu_backend : nullptr) ||
        rt->hybrid_cold_backend != (hybrid ? hybrid->cold_backend : nullptr)) {
        rt->model.fused_verify_graph_cache.destroy();
        rt->hybrid_identity = hybrid;
        rt->hybrid_cpu_backend = hybrid ? hybrid->cpu_backend : nullptr;
        rt->hybrid_cold_backend = hybrid ? hybrid->cold_backend : nullptr;
    }
    if (!rt->model.matches(w, backend, device, 0, w.n_layer, true) &&
        !initialize_layer_range_cache(rt->model, backend, device, w,
                                      0, w.n_layer, true)) {
        std::fprintf(stderr,
            "[deepseek4-paged] failed to initialize whole-model graph cache\n");
        return false;
    }

    luce::deepseek4::ffn_route_diagnostic::Capture ffn_route_capture(
        bool(w.adaptive_runtime) && !hybrid && prefix_snapshots, positions, slots, lanes);
    const bool map_cost_timing=ds4_env_flag("LUCE_DS41_PAGED_MAP_TIMING");
    const auto map_prepare_t0=map_cost_timing?Ds4TimingClock::now():Ds4TimingClock::time_point{};
    std::vector<std::vector<DeepSeek4GatheredLaneRows>> prepared((size_t) w.n_layer);
    // Scope is one bounded gathered invocation, never bulk prefill. No identity
    // survives this invocation: page COW, rollback and slot reuse revalidate.
    const bool share_paged_maps=lanes<=max_rows && !hybrid && !bucket_history &&
        ds4_env_flag("LUCE_DS41_SHARE_PAGED_MAP_INPUTS");
    struct SharedRowsOwner {uint32_t ratio,capacity;std::unique_ptr<std::vector<DeepSeek4GatheredLaneRows>> rows;};
    std::vector<SharedRowsOwner> shared_owners;
    std::vector<const std::vector<DeepSeek4GatheredLaneRows> *> prepared_views(size_t(w.n_layer),nullptr);
    const auto prepared_layer=[&](size_t il)->const std::vector<DeepSeek4GatheredLaneRows>& {
        return share_paged_maps ? *prepared_views[il] : prepared[il];
    };
    std::vector<int64_t> key = {0x5041474544LL, (int64_t) lanes,
                                token_ids ? 1 : 0, hybrid ? 1 : 0,
                                bucket_history ? 1 : 0};
    const bool binary_vocab = deepseek4_binary_vocab_tensor(w) != nullptr;
    const bool mapped_buckets = !bucket_history && w.shared_index_topk &&
        ds4_env_flag("LUCE_DS41_PAGED_MAP_BUCKETS");
    key.push_back(mapped_buckets);
    key.push_back(share_paged_maps);
    key.push_back(binary_vocab);
    key.push_back(ds4_env_flag("LUCE_DS41_BATCHED_VOCAB"));
    key.push_back(ffn_route_capture.active()); // Output lifetimes differ only for this armed graph.
    key.push_back(int64_t(row_profiles));
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        key.push_back(slots[lane]);
        key.push_back(logit_lanes[lane] != 0);
    }
    key.push_back(int64_t(capture_ids.size()));
    for (int layer : capture_ids) key.push_back(layer);
    // The gathered lane rows depend on the layer only through its compress
    // ratio, so prepare each distinct ratio once per round. The opt-in path
    // pads one read-only owner per source geometry; legacy keeps layer copies.
    std::vector<std::pair<uint32_t, std::vector<DeepSeek4GatheredLaneRows>>> rows_by_ratio;
    for (int il = 0; il < w.n_layer; ++il) {
        const uint32_t ratio = cache.layers[(size_t) il].ratio;
        auto rows_it = std::find_if(rows_by_ratio.begin(), rows_by_ratio.end(),
                                    [&](const auto & entry) { return entry.first == ratio; });
        if (rows_it == rows_by_ratio.end()) {
            rows_by_ratio.emplace_back(ratio, std::vector<DeepSeek4GatheredLaneRows>{});
            rows_it = rows_by_ratio.end() - 1;
            if (!prepare_deepseek4_gathered_lane_rows(
                    slots, positions, lanes, block_tables, block_table_stride,
                    cache.plan.physical_blocks, ratio, rows_it->second)) return false;
        }
        std::vector<DeepSeek4GatheredLaneRows> *output_rows=nullptr;
        bool new_owner=true;
        if(share_paged_maps) {
            // Padding is part of the immutable owner geometry, not a property
            // inferred from a different layer's source tensor capacity.
            const uint32_t capacity=ratio>0 ? uint32_t(ds4_comp_cache(cache,w,il).physical_rows) : 0;
            auto found=std::find_if(shared_owners.begin(),shared_owners.end(),[&](const auto&o){return o.ratio==ratio&&o.capacity==capacity;});
            if(found==shared_owners.end()) {
                shared_owners.push_back({ratio,capacity,std::make_unique<std::vector<DeepSeek4GatheredLaneRows>>(rows_it->second)});
                found=shared_owners.end()-1;
            } else new_owner=false;
            output_rows=found->rows.get();prepared_views[size_t(il)]=output_rows;
            key.push_back(int64_t(found-shared_owners.begin()));
        } else {prepared[size_t(il)]=rows_it->second;output_rows=&prepared[size_t(il)];}
        if(new_owner)for (auto & row : *output_rows) {
            if (mapped_buckets && ratio > 0 && w.head_dim == 512 &&
                w.n_rot == 64 && w.n_indexer_top_k > 0 && w.n_indexer_top_k <= 1024 &&
                row.slot >= 0 && row.compressed_history.size() > size_t(w.n_indexer_top_k)) {
                if (!bucket_deepseek4_compressed_map(row, 256,
                        uint32_t(ds4_comp_cache(cache, w, il).physical_rows))) return false;
            }
            if (bucket_history) {
                row.raw_history.resize(
                    (size_t) ds4_padded_gathered_raw_rows(
                        (int) row.raw_history_valid),
                    0);
            }
            if (bucket_history && ratio > 0) {
                row.compressed_history.resize(
                    (size_t) ds4_padded_comp_rows(
                        (int) row.compressed_history_valid,
                        // Readers pad to their kv source rows.
                        (int) ds4_comp_cache(cache, w, il).physical_rows),
                    0);
            }
        }
        for(const auto &row:prepared_layer(size_t(il))) {
            key.push_back(row.compressed_map_includes_current);
            key.push_back((int64_t) row.raw_history.size());
            key.push_back((int64_t) row.compressed_history.size());
            // The gathered graph's topology depends on the lane's position only
            // through whether this round emits a compressed row: the state
            // row, the APE row, the compressed write row, the ring scatter row,
            // and the gather lists are all device inputs uploaded every round.
            // Keying on the emit flag (as the bucketed path already does) lets
            // the exact path reuse its graph on rounds whose history sizes
            // repeat, which is every non-emit round once the raw window is
            // full, instead of rebuilding every round.
            key.push_back(row.slot < 0 ? -1
                : (ratio > 0 && row.compressed_emitted ? 1 : 0));
        }
    }

    const uint64_t map_prepare_us=map_cost_timing?ds4_elapsed_us(map_prepare_t0,Ds4TimingClock::now()):0;
    auto & vc = rt->model.fused_verify_graph_cache;
    auto & mc = rt->model.fused_decode_graph_cache;
    if (vc.owner_ctx != w.ctx || vc.backend != backend ||
        vc.peer_backend != (hybrid ? hybrid->cold_backend : nullptr)) {
        vc.destroy(); vc.owner_ctx = w.ctx; vc.backend = backend;
        vc.peer_backend = hybrid ? hybrid->cold_backend : nullptr;
    }
    if (mc.owner_ctx != w.ctx || mc.backend != backend) {
        mc.destroy(); mc.owner_ctx = w.ctx; mc.backend = backend;
    }
    if (!ds4_fused_ensure_fn_mirrors(mc, backend, w,
            rt->model.hc_layer_weights, rt->model.hc_output_weights)) return false;
    if(cohort) {
        key.push_back(0x434f484f5254LL);
        key.push_back(w.admitted_cohort_mxfp8_hilo);
        key.push_back(w.admitted_cohort_mxfp8_hilo_allocation);
        key.push_back(int64_t(reinterpret_cast<uintptr_t>(w.mxfp8_hilo_weight_owner.get())));
        key.push_back(int64_t(w.mxfp8_hilo_receipts.size()));
        key.push_back(int64_t(reinterpret_cast<uintptr_t>(cohort->journal_device)));
        for(size_t sequence=0;sequence<cohort->snapshots.manifest.slots;++sequence) {
            const auto &snapshot=cohort->snapshots.slot_snapshots[sequence];
            key.push_back(int64_t(reinterpret_cast<uintptr_t>(snapshot.device_data)));
            key.push_back(int64_t(snapshot.stride));
            key.push_back(cohort->snapshots.manifest.sequences[sequence].width);
            // Profile changes select different FFN graph metadata even when
            // slot shapes, journal storage and KV addresses are unchanged.
            key.push_back(int64_t(cohort->snapshots.manifest.sequences[sequence].serving_profile));
        }
    }
    key.push_back(prefix_snapshots ? int64_t(reinterpret_cast<uintptr_t>(prefix_snapshots->data)) : 0);
    key.push_back(prefix_snapshots ? int64_t(prefix_snapshots->stride) : 0);
    key.push_back(prefix_snapshots ? int64_t(reinterpret_cast<uintptr_t>(prefix_snapshots->device_data)) : 0);
    key.push_back(prefix_snapshots ? int64_t(reinterpret_cast<uintptr_t>(prefix_snapshots->journal_device_data)) : 0);
    key.push_back(prefix_snapshots ? int64_t(reinterpret_cast<uintptr_t>(prefix_snapshots->journal_data)) : 0);
    key.push_back(prefix_snapshots ? int64_t(prefix_snapshots->journal_layer_bytes) : 0);
    key.push_back(prefix_snapshots ? int64_t(prefix_snapshots->journal_layers) : 0);
    key.push_back(prefix_snapshots ? int64_t(prefix_snapshots->journal_prefixes) : 0);
    key.push_back(ds4_env_flag("LUCE_DS41_INDEXER_DIRECT_PAGED_B"));
    const char * wmma_splits = std::getenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS");
    const int split_count = wmma_splits ? std::atoi(wmma_splits) : 1;
    key.push_back(split_count == 4 || split_count == 5 ? split_count : 1);
    key.push_back(ds4_independent_paged_attention_enabled());
    vc.counter++;
    DeepSeek4FusedDecodeGraph * fg = nullptr;
    Ds4FusedVerifyCache::Extra * ex = nullptr;
    const size_t slot_limit = hybrid ? ds4_fused_verify_hybrid_slot_limit()
                                     : vc.slots.size();
    for (size_t i = 0; i < slot_limit; ++i) {
        if (vc.slots[i].built() && vc.slots[i].shape_key == key) {
            fg = &vc.slots[i]; ex = &vc.extra[i]; break;
        }
    }
    const auto admit_workspace = [&](size_t required) {
#if defined(LUCE_BACKEND_HIP)
        if (w.adaptive_runtime) {
            auto bank = std::atomic_load(&w.adaptive_runtime->maintenance_state()->workspace);
            const size_t future=size_t(w.admitted_paged_feature_headroom);
            if(required>SIZE_MAX-future)throw std::bad_alloc();
            ds4_fused_cache_admit_bank(vc, slot_limit, backend, fg, bank, required+future);
        }
#else
        (void)required;
#endif
    };
    const bool cache_hit = fg != nullptr;
    uint64_t cache_build_us = 0;
    if (!fg) {
        ds4_fused_cache_make_room(vc, slot_limit, backend);
        size_t pick = 0;
        for (size_t i = 0; i < slot_limit; ++i) {
            if (!vc.slots[i].built()) { pick = i; break; }
            if (vc.slots[i].last_use < vc.slots[pick].last_use) pick = i;
        }
        fg = &vc.slots[pick]; ex = &vc.extra[pick];
        const auto cache_build_t0 = Ds4TimingClock::now();
        fg->release_for_rebuild(vc.backend, vc.peer_backend);
        ex->reset(bool(w.adaptive_runtime));
        if (!ds4_build_fused_verify_graph(
                mc, *fg, *ex, backend, w, nullptr,
                rt->model.hc_layer_weights, rt->model.hc_output_weights,
                rt->model.hash_routing_tables, 0, (int) lanes,
                token_ids != nullptr, capture_ids, hybrid, /*vocab_split=*/false, std::move(key),
                &cache, share_paged_maps ? nullptr : &prepared, bucket_history, admit_workspace, prefix_snapshots, nullptr,
                logit_lanes, binary_vocab, ffn_route_capture.active(), share_paged_maps ? &prepared_views : nullptr,cohort,row_profiles)) {
            std::fprintf(stderr,
                "[deepseek4-paged] failed to build gathered graph "
                "(lanes=%u)\n", lanes);
            fg->destroy(vc.backend, vc.peer_backend);
            ex->reset();
            return false;
        }
        cache_build_us = ds4_elapsed_us(cache_build_t0, Ds4TimingClock::now());
    }
    if (ds4_env_flag("LUCE_DS41_PAGED_CACHE_TIMING"))
        std::fprintf(stderr, "[ds41-paged-cache] position=%lld rows=%u buckets=%d hit=%d build_us=%llu prepare_build_us=%llu\n",
            (long long) positions[0], lanes, mapped_buckets, cache_hit,
            (unsigned long long) cache_build_us,
            (unsigned long long) ds4_elapsed_us(build_t0, Ds4TimingClock::now()));
    if (telemetry) telemetry->full_graph_build_us += ds4_elapsed_us(build_t0, Ds4TimingClock::now());
    const auto set_t0 = Ds4TimingClock::now();
    fg->last_use = vc.counter;
    ds4_fv_set(fg->inp_embed, embeddings,
               sizeof(float) * (size_t) w.n_embd * lanes);
#if defined(GGML_USE_HIP)
    if(adaptive_runtime) {
        if(!ex->adaptive_rows)return false;
        ds4_fv_set(ex->adaptive_rows,cohort?cohort->snapshots.manifest.identities.data():adaptive_runtime->paged_rows(),lanes*sizeof(ds41_sample_row));
    }
#endif
    const bool pinned_upload=bool(w.adaptive_runtime);
    if(pinned_upload){
        if(hybrid||bucket_history||lanes>max_rows||!ds41_adaptive_context_supported(cache.plan.max_ctx)||!token_ids)return false;
        try {
        NumericUploadLayout layout;
        if(ex->paged_i32_n<0||ex->paged_i64_n<0||ex->paged_gather_n<0)return false;
        layout.i32=size_t(ex->paged_i32_n);layout.i64=size_t(ex->paged_i64_n);layout.gather=size_t(ex->paged_gather_n);
        layout.keys=ex->engram_keys?size_t(ggml_nelements(ex->engram_keys)):0;
        layout.mask=bucket_history&&fg->mask_bundle?size_t(ggml_nelements(fg->mask_bundle)):0;
        if(layout.keys){if(!w.engram_runtime||w.engram_runtime->n_layers()!=2||w.engram_runtime->hasher().cols()!=24)return false;
            layout.reader_bytes=DeepSeek4EngramReadScratch::required_bytes(5,2,24);}
        if(!ex->pinned_upload_owner||!ex->pinned_upload_layout.contains(layout)){
            if(ex->pinned_upload_owner)ggml_backend_synchronize(backend);
            NumericUploadLayout capacity=layout;
            const auto&old=ex->pinned_upload_layout;
            capacity.keys=std::max(capacity.keys,old.keys);capacity.i32=std::max(capacity.i32,old.i32);capacity.i64=std::max(capacity.i64,old.i64);
            capacity.mask=std::max(capacity.mask,old.mask);capacity.reader_bytes=std::max(capacity.reader_bytes,old.reader_bytes);
            constexpr size_t gather_quantum=262144; // 1MiB; bounded growth, not per-token remapping
            capacity.gather=std::max(capacity.gather,old.gather);
            if(capacity.gather>SIZE_MAX-(gather_quantum-1))return false;
            capacity.gather=(capacity.gather+gather_quantum-1)/gather_quantum*gather_quantum;
            auto pool=w.adaptive_runtime->owner_metadata_pool();const size_t bytes=capacity.bytes();
            admit_workspace(bytes);
            auto ticket=ggml_backend_cuda_reserve_workspace(backend,bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
            auto owner=PinnedGraphMetadata::create(pool,bytes,std::move(ticket));NumericUploadLayout::Views views;capacity.bind(owner->data(),&views);
            std::shared_ptr<DeepSeek4EngramReadScratch>reader;
            if(capacity.reader_bytes)reader=pinned_shared_owner<DeepSeek4EngramReadScratch>(pool,owner,views.reader,capacity.reader_bytes,5,2,24);
            ex->pinned_upload_layout=capacity;ex->pinned_upload_owner=std::move(owner);ex->pinned_upload_reader=std::move(reader);
        }
        ex->pinned_upload_layout.bind(ex->pinned_upload_owner->data(),&ex->pinned_upload);
        // Capacity is retained, but only actual tensor extents are uploaded.
        ex->pinned_upload.keys.count=layout.keys;ex->pinned_upload.i32.count=layout.i32;ex->pinned_upload.i64.count=layout.i64;
        ex->pinned_upload.gather.count=layout.gather;ex->pinned_upload.mask.count=layout.mask;
        }catch(const std::exception&e){std::fprintf(stderr,"[ds41-paged-upload] admission/initialization rejected: %s\n",e.what());return false;}
    }
    // Start disk reads before CPU page-map/hash uploads. The worker owns
    // snapshots and admitted payload leases; early returns drain without
    // publishing histories or allowing upload scratch to be recycled.
    PagedEngramWorker *engram_job=nullptr;
    PagedEngramSeedRead *early_cohort=nullptr;
    if(ex->engram_keys&&pinned_upload) {
        if(cache.engram_tokens.size()!=cache.plan.slots)return false;
        try {
            if(!rt->engram_worker)rt->engram_worker=pinned_shared_owner<PagedEngramWorker>(w.adaptive_runtime->owner_metadata_pool());
            engram_job=rt->engram_worker.get();
            const float *seed_keys=nullptr;
            bool consecutive=slots[0]>=0;
            for(uint32_t lane=1;lane<lanes;++lane)
                consecutive=consecutive&&slots[lane]==slots[0]&&positions[lane]==positions[0]+lane;
            if(consecutive && rt->engram_seed && rt->engram_seed->matches_cohort(w.engram_runtime.get(),
                cache.engram_tokens[size_t(slots[0])],token_ids,lanes,int(positions[0]),slots[0]))
                early_cohort=rt->engram_seed.get();
            if(rt->engram_seed && !early_cohort) {
                if(consecutive)seed_keys=rt->engram_seed->take(w.engram_runtime.get(),
                    cache.engram_tokens[size_t(slots[0])],token_ids[0],int(positions[0]),slots[0],
                    telemetry?&telemetry->engram_read_us:nullptr,telemetry?&telemetry->engram_wait_us:nullptr);
                else rt->engram_seed->cancel();
            }
            if(!early_cohort && !engram_job->start(w.engram_runtime,ex->pinned_upload_owner,ex->pinned_upload_reader,
                ex->pinned_upload.keys.data(),ex->pinned_upload.keys.size(),cache.engram_tokens.data(),cache.engram_tokens.size(),
                token_ids,positions,slots,lanes,seed_keys,cohort?&cohort->snapshots.manifest:nullptr))return false;
        }catch(const std::exception&error){std::fprintf(stderr,"[ds41-paged-engram] worker admission failed: %s\n",error.what());return false;}
    }
    PagedEngramWorker::Drain engram_drain(engram_job);
    if(ex->engram_keys&&!pinned_upload) {
        const auto &engram=*w.engram_runtime;
        const size_t width=engram.key_floats();
        if(cache.engram_tokens.size()<cache.plan.slots)cache.engram_tokens.resize(cache.plan.slots);
        std::vector<float>legacy_keys(size_t(engram.n_layers())*lanes*width,0.f),lane_keys;
        NumericUploadSpan<float>keys{legacy_keys.data(),legacy_keys.size()};
        for(uint32_t lane=0;lane<lanes;++lane) {
            if(slots[lane]<0)continue;
            if (!ds4_engram_read_keys(w, cache.engram_tokens[(size_t) slots[lane]], token_ids ? token_ids + lane : nullptr,
                                      (int) positions[lane], 1, lane_keys, telemetry))return false;
            for (int e = 0; e < engram.n_layers(); ++e)std::memcpy(keys.data() + ((size_t) e * lanes + lane) * width,
                                lane_keys.data() + (size_t) e * width, width * sizeof(float));
        }
        ds4_fv_set(ex->engram_keys,keys.data(),sizeof(float)*keys.size());
    }
    // The shared Q/KV prologue rotates all gathered lanes at once. Padding
    // lanes use position zero, matching their passive prepared row record.
    {
        std::vector<int32_t> pos_batch(lanes, 0);
        std::vector<int32_t> neg_batch(lanes, 0);
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            if (slots[lane] < 0) continue;
            pos_batch[lane] = (int32_t) positions[lane];
            neg_batch[lane] = -(int32_t) positions[lane];
        }
        ds4_fv_set(ex->pos_q, pos_batch.data(), sizeof(int32_t) * lanes);
        ds4_fv_set(ex->neg_q, neg_batch.data(), sizeof(int32_t) * lanes);
    }

    if(!pinned_upload){
        ex->bundle_i32.resize(size_t(std::max<int64_t>(ex->paged_i32_n,0)),0);
        ex->bundle_i64.resize(size_t(std::max<int64_t>(ex->paged_i64_n,0)),0);
        ex->bundle_gather.resize(size_t(std::max<int64_t>(ex->paged_gather_n,0)),0);
    }
    auto bundle_i32=pinned_upload?ex->pinned_upload.i32:NumericUploadSpan<int32_t>{ex->bundle_i32.data(),ex->bundle_i32.size()};
    auto bundle_i64=pinned_upload?ex->pinned_upload.i64:NumericUploadSpan<int64_t>{ex->bundle_i64.data(),ex->bundle_i64.size()};
    auto bundle_gather=pinned_upload?ex->pinned_upload.gather:NumericUploadSpan<int32_t>{ex->bundle_gather.data(),ex->bundle_gather.size()};
    auto mask_values=pinned_upload?ex->pinned_upload.mask:NumericUploadSpan<float>{ex->mask_values.data(),ex->mask_values.size()};
    if (bucket_history) {
        const size_t mask_count = (size_t) ggml_nelements(fg->mask_bundle);
        if (mask_values.size() != mask_count) {
            if(pinned_upload)return false;
            ex->mask_values.resize(mask_count);mask_values={ex->mask_values.data(),ex->mask_values.size()};
        }
        std::fill(mask_values.begin(), mask_values.end(), 0.0f);
    }
    size_t pi = 0;
    const auto map_fill_t0=map_cost_timing?Ds4TimingClock::now():Ds4TimingClock::time_point{};
    PagedGatherFilledSpans filled_maps;
    for (int il = 0; il < w.n_layer; ++il) {
        const int ratio = (int) cache.layers[(size_t) il].ratio;
        for (uint32_t lane = 0; lane < lanes; ++lane, ++pi) {
            const auto & row = prepared_layer(size_t(il))[lane];
            const auto & px = ex->paged[pi];
            if (px.i32_base < 0 || px.i64_base < 0) return false;
            const int32_t pos = (int32_t) row.position;
            bundle_i32[(size_t) px.i32_base + 0] = pos;
            bundle_i32[(size_t) px.i32_base + 1] = -pos;
            if (px.raw_off < 0 ||
                px.raw_off + px.raw_n > ex->paged_gather_n ||
                (int64_t) row.raw_history.size() > px.raw_n) return false;
            if ((!share_paged_maps || filled_maps.first(px.raw_off,px.raw_n)) && !fill_paged_gather_indices(
                    {bundle_gather.data() + px.raw_off, size_t(px.raw_n)}, row.raw_history)) return false;
            for (int i = 0; i < 4; ++i) bundle_i64[(size_t) px.i64_base + 3 + i] = i;
            bundle_i64[(size_t) (7 * w.n_layer * lanes + il * lanes + lane)] =
                px.raw_off - ex->paged[(size_t) il * lanes].raw_off + row.raw_history.size();
            bundle_i64[(size_t) px.i64_base + 0] =
                std::max<int64_t>(row.raw_scatter, 0);
            if (ratio > 0 && px.comp_off >= 0) {
                if (px.comp_off + px.comp_n > ex->paged_gather_n ||
                    (int64_t) row.compressed_history.size() > px.comp_n) {
                    return false;
                }
                if ((!share_paged_maps || filled_maps.first(px.comp_off,px.comp_n)) && !fill_paged_gather_indices(
                        {bundle_gather.data() + px.comp_off, size_t(px.comp_n)},
                        row.compressed_history)) return false;
                if (px.index_off >= 0) {
                    if (px.index_off + px.comp_n > ex->paged_gather_n ||
                        ((!share_paged_maps || filled_maps.first(px.index_off,px.comp_n)) && !fill_paged_gather_indices(
                            {bundle_gather.data() + px.index_off, size_t(px.comp_n)},
                            row.compressed_history))) return false;
                }
                const int64_t cw = std::max<int64_t>(row.compressed_scatter, 0);
                const int32_t ape = pos % ratio;
                bundle_i64[(size_t) px.i64_base + 1] = cw;
                bundle_i64[(size_t) px.i64_base + 2] =
                    ratio == 4 ? 4 + ape : ape;
                bundle_i32[(size_t) px.i32_base + 2] = (int32_t) cw;
                bundle_i32[(size_t) px.i32_base + 3] = ape;
                bundle_i32[(size_t) px.i32_base + 4] = pos + 1 - ratio;
            }
            if (bucket_history) {
                if (px.mask_off < 0 || px.mask_n < 1 ||
                    px.mask_off + px.mask_n > (int64_t) mask_values.size()) {
                    return false;
                }
                for (size_t i = row.raw_history_valid;
                     i < row.raw_history.size(); ++i) {
                    mask_values[(size_t) px.mask_off + i] = -1.0e30f;
                }
                const size_t comp_base = (size_t) px.mask_off +
                                         row.raw_history.size() + 1;
                for (size_t i = row.compressed_history_valid;
                     i < row.compressed_history.size(); ++i) {
                    mask_values[comp_base + i] = -1.0e30f;
                }
            }
        }
    }
    const uint64_t map_fill_us=map_cost_timing?ds4_elapsed_us(map_fill_t0,Ds4TimingClock::now()):0;
    const auto map_upload_t0=map_cost_timing?Ds4TimingClock::now():Ds4TimingClock::time_point{};
    ds4_fv_set(ex->paged_i32, bundle_i32.data(),
               bundle_i32.size() * sizeof(int32_t));
    ds4_fv_set(ex->paged_i64, bundle_i64.data(),
               bundle_i64.size() * sizeof(int64_t));
    ds4_fv_set(ex->paged_gather, bundle_gather.data(),
               bundle_gather.size() * sizeof(int32_t));
    if(map_cost_timing)std::fprintf(stderr,"[ds41-paged-map-cost] shared=%d lanes=%u prepare_us=%llu fill_us=%llu upload_us=%llu gather_bytes=%zu\n",
        int(share_paged_maps),lanes,(unsigned long long)map_prepare_us,(unsigned long long)map_fill_us,
        (unsigned long long)ds4_elapsed_us(map_upload_t0,Ds4TimingClock::now()),bundle_gather.size()*sizeof(int32_t));
    if (bucket_history) {
        ds4_fv_set(fg->mask_bundle, mask_values.data(),
                   mask_values.size() * sizeof(float));
    }
    if (token_ids) {
        for (int il = 0; il < w.n_layer; ++il) {
            ggml_tensor * ids = fg->hash_ids[(size_t) il]; if (!ids) continue;
            std::vector<int32_t> values((size_t) ids->ne[0] * lanes);
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                const int32_t * src = hash_routing_row(rt->model.hash_routing_tables[(size_t) il],
                                                       slots[lane] < 0 ? 0 : token_ids[lane],
                                                       w.n_expert_used);
                if (!src) return false;
                std::memcpy(values.data() + lane * ids->ne[0], src,
                            (size_t) ids->ne[0] * sizeof(int32_t));
            }
            ds4_fv_set(ids, values.data(), values.size() * sizeof(int32_t));
        }
    }
    // The owner supplied both the speculative transaction and its rollback
    // snapshots. AR/prefill and unsupported providers wait before any mutation.
    // Both views retain ORIGINAL tensor/allocation addresses; only headers live
    // on this stack. A captured suffix never owns or refers to these headers.
    ScopedCudaGraphOverrides monolithic_eager_scope(
        !hybrid, 0, false,
        !hybrid ? GGML_CUDA_DS4_MIX_MMV_PAGED_MAX_TOKENS : 0,
        /*mmvq_batch_invariant=*/w.hc_staggered_pre);
    ggml_cgraph engram_prefix{}, engram_suffix{};
    Ds4FusedResidentScope engram_invocation;
    bool split_engram=false;
#if defined(LUCE_BACKEND_HIP)
    if (engram_job && paged_engram_split_owned_round(bool(adaptive_transaction),
            deferred_observations!=nullptr,prefix_snapshots!=nullptr,
            prefix_snapshots && bool(prefix_snapshots->owner),
            !hybrid && !bucket_history && !fg->sched,early_cohort!=nullptr,int(lanes)) &&
            ggml_backend_is_cuda(backend)) {
        if(ex->engram_prefix_nodes<0)
            ex->engram_prefix_nodes=paged_engram_prefix_cut(fg->sg.gf,ex->engram_keys);
        const int cut=ex->engram_prefix_nodes;
        if(cut>0 && cut<fg->sg.gf->n_nodes) {
            engram_prefix=ggml_graph_view(fg->sg.gf,0,cut);
            engram_suffix=ggml_graph_view(fg->sg.gf,cut,fg->sg.gf->n_nodes);
            ggml_cuda_graph_pool_estimate pre{},post{};
            // Do this once, before either read-only preflight and before any
            // prefix submission. Never retire scratch between live slices.
            const bool admitted=ggml_backend_cuda_retire_completed_graph_memos(backend) &&
                ggml_backend_cuda_preflight_eager_arena(backend,&engram_prefix,&pre) &&
                ggml_backend_cuda_preflight_eager_arena(backend,&engram_suffix,&post);
            if(admitted) {
                engram_invocation.acquire(w,*fg,backend,hybrid);
                if(engram_invocation.lease) {
                    // Qualified arena storage is the full fixed admitted cap;
                    // changing region plans does not resize/discard its backing.
                    // Same-stream scratch reuse is ordered after prefix reads.
                    engram_invocation.pending=true;
                    const auto prefix_status=ggml_backend_graph_compute_async(backend,&engram_prefix);
                    if(prefix_status!=GGML_STATUS_SUCCESS)return false;
                    split_engram=true;
                    if(++rt->engram_prefix_submissions==1)
                        std::fprintf(stderr,"[ds41-engram-prefix] q=%u prefix_nodes=%d suffix_nodes=%d original_allocations=1\n",lanes,cut,engram_suffix.n_nodes);
                }
            }
        }
    }
#endif
    // Consumer boundary: all independent page-map/hash preparation is done.
    // Publish chronological slot histories only after a successful worker read.
    if(engram_job) {
        std::string error;
        const bool read_ok=early_cohort
            ? early_cohort->finish_cohort(cache.engram_tokens[size_t(slots[0])],ex->pinned_upload.keys.data(),
                ex->pinned_upload.keys.size(),telemetry?&telemetry->engram_read_us:nullptr,
                telemetry?&telemetry->engram_wait_us:nullptr,&error)
            : engram_job->finish(cache.engram_tokens.data(),cache.engram_tokens.size(),
                telemetry?&telemetry->engram_read_us:nullptr,telemetry?&telemetry->engram_wait_us:nullptr,&error);
        if(!read_ok) {
            std::fprintf(stderr,"[ds41-paged-engram] read failed: %s\n",error.c_str());return false;
        }
        ds4_fv_set(ex->engram_keys,ex->pinned_upload.keys.data(),sizeof(float)*ex->pinned_upload.keys.size());
    }
    // Monolithic exact serving reuses a gathered graph for only a few rounds
    // (history sizes change at every compressed-row emit), so a HIP graph
    // capture of this node count (about 12 ms on gfx1151) never amortizes:
    // replay saves only about 0.2 us per launch. Keep the ggml graph reuse
    // and execute eagerly; this also skips the per-round node-property scan.
    // The heterogeneous path keeps its long-lived bucketed graphs and replay.
    if (telemetry) telemetry->full_graph_set_us += ds4_elapsed_us(set_t0, Ds4TimingClock::now());
    const auto compute_t0 = Ds4TimingClock::now();
    // Keep bounded paged rows on the same registry-aware mixed FP2/FP3
    // vector arithmetic. The default five-row cutoff sends eight-row prefill
    // parts to activation-quantized MMQ while four-client decode uses MMV,
    // which can change the next token for an identical prefix.
    // V4.1 gathers under batch-invariant products, so a sequence decodes
    // exactly as it does alone.
    const enum ggml_status status =
        ds4_fused_graph_compute(w, *fg, backend, hybrid, "deepseek4-paged",
            split_engram?&engram_suffix:nullptr,split_engram?&engram_invocation:nullptr);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr,
            "[deepseek4-paged] gathered graph compute failed: status=%d\n",
            (int) status);
        return false;
    }
    if (telemetry) telemetry->full_graph_compute_us += ds4_elapsed_us(compute_t0, Ds4TimingClock::now());
    const auto read_t0 = Ds4TimingClock::now();
    ds4_fused_consume_route_diagnostics(*fg, hybrid, routing_stats, slots);
    if (ffn_route_capture.active()) {
        try {
            using luce::deepseek4::ffn_route_diagnostic::Json;
            Json layers = Json::array();
            std::set<int> captured_layers;
            for (const auto &route : fg->authoritative_routes) {
                const auto *node = route.typed_ffn;
                if (!node) continue;
                const int layer = route.layer;
                if (layer < 0 || layer >= w.n_layer || !captured_layers.insert(layer).second ||
                    route.lane_start != 0 || route.n_tokens != int(lanes) || node->ne[1] != lanes)
                    throw std::runtime_error("route capture requires one q-wide typed FFN per layer: layer=" +
                        std::to_string(layer) + " first=" + std::to_string(route.lane_start) +
                        " tokens=" + std::to_string(route.n_tokens) + " node_q=" +
                        std::to_string(node->ne[1]) + " expected_q=" + std::to_string(lanes));
                const int width = int(node->src[1]->ne[0]);
                const int experts = int(node->src[4]->ne[0]);
                std::vector<int32_t> ids; std::vector<float> weights;
                if (!ds4_fused_read_route_matrix(node->src[1], GGML_TYPE_I32, width, lanes, ids) ||
                    !ds4_fused_read_route_matrix(node->src[2], GGML_TYPE_F32, width, lanes, weights))
                    throw std::runtime_error("route capture tensor read failed");
                std::vector<uint8_t> formats(size_t(experts), uint8_t(0));
                ggml_backend_tensor_get(node->src[4], formats.data(), 0, formats.size());
                Json rows = Json::array();
                for (uint32_t t = 0; t < lanes; ++t) {
                    Json row = Json::array();
                    for (int r = 0; r < width; ++r) {
                        const size_t index = size_t(t) * width + r;
                        const int id = ids[index];
                        row.push_back({{"id", id}, {"weight", weights[index]},
                                       {"format", id >= 0 && id < experts ? int(formats[size_t(id)]) : -1}});
                    }
                    rows.push_back(std::move(row));
                }
                int inter = 0; std::memcpy(&inter, node->op_params, sizeof(inter));
                const uint64_t payload = uint64_t(node->ne[0]) * uint64_t(inter) / 256 * 84;
                layers.push_back({{"layer", layer}, {"q", lanes}, {"routes_per_token", width},
                    {"positions", std::vector<int64_t>(positions, positions + lanes)},
                    {"routes", rows},
                    {"summary", luce::deepseek4::ffn_route_diagnostic::summarize(rows, experts, payload)}});
            }
            if (captured_layers.size() != size_t(w.n_layer))
                throw std::runtime_error("route capture did not retain every target layer");
            ffn_route_capture.finish(std::move(layers));
        } catch (const std::exception &error) { ffn_route_capture.fail(error.what()); }
    }

    if (!capture_ids.empty()) {
        if (!ex->capture) return false;
        ggml_backend_tensor_get(ex->capture, captured_features, 0,
            size_t(lanes) * capture_ids.size() * size_t(w.n_embd) * sizeof(float));
    }
    const unsigned exact_count = unsigned(std::count_if(logit_lanes, logit_lanes+lanes,
        [](uint8_t x){return x!=0;}));
    if (fg->greedy_ids) {
        deepseek4_record_vocab_lookup(true, lanes-exact_count);
        if (exact_count) deepseek4_record_vocab_lookup(false, exact_count);
    } else deepseek4_record_vocab_lookup(false, lanes);
    out_argmax.resize(lanes);
    ggml_backend_tensor_get(ex->argmax, out_argmax.data(), 0,
                            out_argmax.size() * sizeof(int32_t));

    const uint32_t requested_logits = static_cast<uint32_t>(std::count_if(
        logit_lanes, logit_lanes + lanes,
        [](uint8_t requested) { return requested != 0; }));
    float*logit_data=nullptr;
    if (requested_logits == 0) {
        out_logits.clear();
    } else {
        if(pinned_logits){out_logits.clear();logit_data=pinned_logits;std::fill_n(logit_data,size_t(w.n_vocab)*lanes,0.f);}
        else {out_logits.assign(size_t(w.n_vocab)*lanes,0.f);logit_data=out_logits.data();}
        const size_t row_bytes = (size_t) w.n_vocab * sizeof(float);
        if (requested_logits == lanes) {
            ggml_backend_tensor_get(
                fg->logits, logit_data, 0,
                size_t(w.n_vocab)*lanes*sizeof(float));
        } else {
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                if (!logit_lanes[lane]) continue;
                ggml_backend_tensor_get(
                    ex->exact_lane_logits.empty() ? fg->logits : ex->exact_lane_logits[lane],
                    logit_data + (size_t) lane * w.n_vocab,
                    ex->exact_lane_logits.empty() ? (size_t) lane * fg->logits->nb[1] : 0, row_bytes);
            }
        }
    }
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (slots[lane] >= 0) continue;
        if (logit_data) {
            std::fill_n(logit_data + (size_t) lane * w.n_vocab,
                        w.n_vocab, 0.0f);
        }
        out_argmax[lane] = -1;
    }
    if (telemetry) {
        telemetry->full_graph_read_us += ds4_elapsed_us(read_t0, Ds4TimingClock::now());
        telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
    }
#if defined(GGML_USE_HIP)
    if (adaptive_runtime) {
        // Graph-owned ID outputs survive allocator reuse until this bounded
        // readback. Sample only Fast1 identities; never populate full evidence.
        if((row_profiles&0x5555555555555555ULL) && (uint64_t(positions[0])&7)==0) {
            const auto *identities=reinterpret_cast<const ds41_sample_row*>(adaptive_rows);
            const int begin=int(uint64_t(positions[0])%uint64_t(w.n_layer));
            for(int pass=0;pass<2;++pass)for(int node=0;node<fg->sg.gf->n_nodes;++node) {
                auto *op=fg->sg.gf->nodes[node];
                if(op->op!=GGML_OP_DS41_ADAPTIVE_FFN)continue;
                const int layer=ggml_get_op_params_i32(op,GGML_DS41_FFN_DEMAND_LAYER_PARAM)-1;
                const int first=ggml_get_op_params_i32(op,GGML_DS41_FFN_DEMAND_FIRST_ROW_PARAM);
                if(layer<0 || layer>=w.n_layer || (layer>=begin)!=(pass==0))continue;
                auto *ids=op->src[1];
                for(int local=0;local<ids->ne[1];++local) {
                    const int row=first+local;
                    if(row<0 || row>=int(lanes) || !identities[row].valid || identities[row].serving_profile!=1)continue;
                    offer_fast_expert_sample(ServingProfile::fast_1bit,w.n_expert,int(ids->ne[1]),int(ids->ne[0]),uint64_t(local),
                        [&](size_t selected,int32_t *out,size_t count){ggml_backend_tensor_get(ids,out,selected*ids->nb[1],count*sizeof(int32_t));},
                        [&](int expert){adaptive_runtime->request_fast_expert(layer,expert);});
                    break; // one actual routed row per FFN slice
                }
            }
        }
        if(cohort) {
            adaptive_runtime->after_paged_cohort_graph(adaptive_stream,cohort->snapshots.manifest);
        } else if (deferred_observations) {
            deferred_observations->adopt(adaptive_runtime, backend,
                std::move(adaptive_transaction), uint32_t(adaptive_valid));
        } else if (!adaptive_runtime->commit_paged_batch(adaptive_stream, adaptive_valid)) {
            return false;
        }
    }
#endif
    return true;
}

bool deepseek4_paged_gathered_step(
        ggml_backend_t backend, int device, const DeepSeek4Weights & w,
        DeepSeek4PagedCache & cache, const float * embeddings,
        const int32_t * token_ids, const int64_t * positions,
        const int32_t * slots, uint32_t lanes, const int32_t * block_tables,
        uint32_t block_table_stride, bool bucket_history,
        const uint8_t * logit_lanes,
        std::vector<float> & out_logits, std::vector<int32_t> & out_argmax,
        MoeHybridStorage * hybrid,
        MoeHybridRoutingStats * routing_stats,
        DeepSeek4StepTelemetry * telemetry, const uint64_t * adaptive_rows,
        float * pinned_logits, size_t pinned_logits_capacity,
        const std::vector<int> * capture_layers,
        float * captured_features, size_t captured_features_capacity,
        DeepSeek4PagedObservationTransaction * deferred_observations,
        const DeepSeek4PagedPrefixSnapshots * prefix_snapshots) {
    return ds4_paged_gathered_step_impl(backend,device,w,cache,embeddings,token_ids,positions,slots,lanes,block_tables,block_table_stride,bucket_history,logit_lanes,out_logits,out_argmax,hybrid,routing_stats,telemetry,adaptive_rows,pinned_logits,pinned_logits_capacity,capture_layers,captured_features,captured_features_capacity,deferred_observations,prefix_snapshots,nullptr);
}

bool deepseek4_paged_cohort_step(
        ggml_backend_t backend, int device, const DeepSeek4Weights & w,
        DeepSeek4PagedCache & cache, const float * embeddings,
        const int32_t * token_ids, const int64_t * positions,
        const int32_t * slots, uint32_t lanes, const int32_t * block_tables,
        uint32_t block_table_stride, bool bucket_history,
        const uint8_t * logit_lanes,
        std::vector<float> & out_logits, std::vector<int32_t> & out_argmax,
        MoeHybridStorage * hybrid,
        MoeHybridRoutingStats * routing_stats,
        DeepSeek4StepTelemetry * telemetry,
        float * pinned_logits, size_t pinned_logits_capacity,
        const std::vector<int> * capture_layers,
        float * captured_features, size_t captured_features_capacity,
        const DeepSeek4PagedCohortGraphInputs &cohort) {
    return ds4_paged_gathered_step_impl(backend,device,w,cache,embeddings,token_ids,positions,slots,lanes,block_tables,block_table_stride,bucket_history,logit_lanes,out_logits,out_argmax,hybrid,routing_stats,telemetry,reinterpret_cast<const uint64_t*>(cohort.snapshots.manifest.identities.data()),pinned_logits,pinned_logits_capacity,capture_layers,captured_features,captured_features_capacity,nullptr,nullptr,&cohort);
}

// The rows of a layer-major band in its device residual, laid out like `like`
// (a contiguous F32 [hc_dim, n_tokens] graph tensor). Null when they differ.
static ggml_tensor * ds4_band_residual_view(ggml_context * ctx,
                                             const DeepSeek4LayerMajorBand & band,
                                             const ggml_tensor * like) {
    ggml_tensor * res = band.device_residual;
    if (!res || !like || like->type != GGML_TYPE_F32 || !ggml_is_contiguous(like)) return nullptr;
    const size_t offset = (size_t) band.selection_first * (size_t) res->nb[1];
    if (offset + ggml_nbytes(like) > ggml_nbytes(res)) return nullptr;
    ggml_tensor * v = ggml_view_4d(ctx, res, like->ne[0], like->ne[1], like->ne[2], like->ne[3],
                                   like->nb[1], like->nb[2], like->nb[3], offset);
    if (ggml_backend_view_init(v) != GGML_STATUS_SUCCESS) return nullptr;
    return v;
}

// Chunk size of the shared layer-major prefill attention arena.
static constexpr size_t kDs4PrefillArenaChunk = (size_t) 128 << 20;
static size_t ds41_serial_prefill_chunk_size() {
    static const size_t bytes = [] {
        const char *value = std::getenv("LUCE_DS4_PREFILL_ARENA_CHUNK_MB");
        const long mb = value && *value ? std::strtol(value, nullptr, 10) : -1L;
        return mb < 0 ? kDs4PrefillArenaChunk : mb == 0 ? SIZE_MAX / 2 : size_t(mb) << 20;
    }();
    return bytes;
}

size_t deepseek4_serial_prefill_arena_chunk_bytes() { return ds41_serial_prefill_chunk_size(); }

// One generation owns these three physical allocators. The main allocator is
// time-shared by attention/Engram and packed FFN; HC inputs can overlap those
// phases and retain their separately admitted auxiliary allocators.
class AdaptivePrefillPhaseWorkspace {
public:
    std::shared_ptr<const void> generation;
    std::shared_ptr<MandatoryWorkspaceBank> bank;
    std::shared_ptr<PinnedOwnerPool> metadata;
    const DeepSeek4Weights *weights;
    ggml_backend_t backend;
    uint64_t generation_id;
    size_t canonical_cap=0,physical_highwater=0;
    ggml_gallocr_t main=nullptr,pre=nullptr,post=nullptr;
    // Attention contexts are serial even across different members. Keep one
    // pinned mapping for the generation, not one mmap/mlock per layer/member.
    ReusableGraphMetadata serial_metadata;
    bool metadata_retired=false;
    std::vector<BorrowedInputForbiddenSpan> pre_spans;
    DeepSeek4Cache *active_cache=nullptr;
    bool packed=false;
    AdaptivePrefillPhaseWorkspace(ggml_backend_t b,const DeepSeek4Weights&w,
            std::shared_ptr<MandatoryWorkspaceBank> k,std::shared_ptr<const void> g,size_t request_phase_peak)
        :generation(std::move(g)),bank(std::move(k)),metadata(w.adaptive_runtime->owner_metadata_pool()),
         weights(&w),backend(b),generation_id(bank->snapshot().stager_generation) {
        if(!generation || !generation_id || !bank->ready_for_staging())
            throw std::invalid_argument("phase workspace requires one live generation");
        canonical_cap=w.admitted_prefill_cohort_phase_arena_bytes;
        if(canonical_cap && (!request_phase_peak || request_phase_peak>canonical_cap))
            throw std::invalid_argument("canonical arena requires complete fitting request preflight");
    }
    ~AdaptivePrefillPhaseWorkspace(){
        // Cancellation fences on the owner before abandoning this object.
        // Remaining IO children can retire it on a worker without backend use.
        if(active_cache || packed || serial_metadata.size())std::terminate();
        for(auto a:{main,pre,post})if(a)quality_gallocr_free(a);
    }
    void validate(ggml_backend_t b,const DeepSeek4Weights&w,DeepSeek4Cache&cache)const {
        const auto *band=cache.layer_major_band;
        if(b!=backend || &w!=weights || !band || band->mandatory_bank!=bank ||
           band->phase_workspace.get()!=this || !bank->ready_for_staging() ||
           bank->snapshot().stager_generation!=generation_id)
            throw std::invalid_argument("phase workspace generation or member changed");
    }
};
std::shared_ptr<AdaptivePrefillPhaseWorkspace> deepseek4_create_prefill_phase_workspace(
        ggml_backend_t backend,const DeepSeek4Weights&w,std::shared_ptr<MandatoryWorkspaceBank> bank,
        std::shared_ptr<const void> generation,size_t request_phase_peak) {
    if(!backend || !bank || !w.adaptive_runtime)throw std::invalid_argument("phase workspace owner");
    return pinned_shared_owner<AdaptivePrefillPhaseWorkspace>(w.adaptive_runtime->owner_metadata_pool(),
        backend,w,std::move(bank),std::move(generation),request_phase_peak);
}
size_t deepseek4_prefill_phase_workspace_control_bytes(){
    // HC-pre records at most one span per vbuffer chunk (current GGML limit16).
    return sizeof(AdaptivePrefillPhaseWorkspace)+16*sizeof(BorrowedInputForbiddenSpan);
}
void deepseek4_retire_prefill_phase_metadata(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&o){
    if(!o)return;
    if(o->active_cache || o->packed)
        throw std::logic_error("prefill metadata retirement overlaps a phase");
    // Explicit foreground retirement is necessary: asynchronous Engram tickets
    // can retain this workspace after the backend itself has been destroyed.
    o->serial_metadata.reset();o->metadata_retired=true;
}
#if defined(DS41_PREFILL_METADATA_OWNER_TEST)
// Private fixture-only ownership control; absent from production builds.
static thread_local bool ds41_test_per_member_metadata = false;
static thread_local void (*ds41_test_prefill_attention_observer)(ggml_backend_t,ggml_cgraph*,int,int,int)=nullptr;
#endif
static ReusableGraphMetadata &ds4_prefill_metadata_owner(DeepSeek4Cache&cache){
    const auto *band=cache.layer_major_band;
    if(band && band->phase_workspace){
        auto &o=*band->phase_workspace;
        if(o.active_cache!=&cache || o.metadata_retired)
            throw std::logic_error("prefill metadata has no live phase borrower");
#if defined(DS41_PREFILL_METADATA_OWNER_TEST)
        if(ds41_test_per_member_metadata)
            return cache.layer_range_cache->serial_prefill_metadata;
#endif
        return o.serial_metadata;
    }
    return cache.layer_range_cache->serial_prefill_metadata;
}
class Ds4PrefillPhaseBorrow {
    std::shared_ptr<AdaptivePrefillPhaseWorkspace> owner;
    DeepSeek4LayerRangeCache *runtime=nullptr;
    bool main_phase=false;
public:
    Ds4PrefillPhaseBorrow(std::shared_ptr<AdaptivePrefillPhaseWorkspace> o,
            ggml_backend_t backend,const DeepSeek4Weights&w,DeepSeek4Cache&cache,bool prepare)
        :owner(std::move(o)),main_phase(prepare) {
        if(!owner)return;
        owner->validate(backend,w,cache);
        runtime=cache.layer_range_cache;
        if(!runtime || owner->active_cache || (prepare?owner->packed:!owner->packed) ||
           runtime->shared_prefill_attn_alloc.alloc || runtime->prefill_hc_pre_graph.sg.alloc ||
           runtime->prefill_hc_post_graph.sg.alloc)
            throw std::logic_error("phase workspace already has an arena borrower");
        owner->active_cache=&cache;
        if(prepare){
            auto &main=runtime->shared_prefill_attn_alloc;
            main.alloc=std::exchange(owner->main,nullptr);main.owner_ctx=w.ctx;main.backend=backend;
            auto &pre=runtime->prefill_hc_pre_graph;
            pre.sg.alloc=std::exchange(owner->pre,nullptr);pre.owner_ctx=w.ctx;pre.backend=backend;
            pre.arena_spans.swap(owner->pre_spans);
        }
        auto &post=runtime->prefill_hc_post_graph;
        post.sg.alloc=std::exchange(owner->post,nullptr);post.owner_ctx=w.ctx;post.backend=backend;
    }
    ~Ds4PrefillPhaseBorrow(){
        if(!owner)return;
        ggml_backend_synchronize(owner->backend);
        auto &post=runtime->prefill_hc_post_graph;
        post.free(true);owner->post=std::exchange(post.sg.alloc,nullptr);
        if(main_phase){
            auto &pre=runtime->prefill_hc_pre_graph;
            pre.reset_graph();owner->pre=std::exchange(pre.sg.alloc,nullptr);
            pre.arena_spans.swap(owner->pre_spans);
            auto &main=runtime->shared_prefill_attn_alloc;
            owner->main=std::exchange(main.alloc,nullptr);main.owner_ctx=nullptr;main.backend=nullptr;
        }
        owner->active_cache=nullptr;
    }
};
ggml_gallocr *deepseek4_begin_packed_prefill_phase(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&o){
    if(!o || o->active_cache || o->packed || o->bank->snapshot().stager_generation!=o->generation_id)
        throw std::logic_error("packed phase workspace is busy or retired");
    ScopedPinnedGgmlEnvironment environment(o->backend,o->metadata);
    if(!o->main)o->main=ggml_gallocr_new_with_max_chunk_size(
        ggml_backend_get_default_buffer_type(o->backend),o->canonical_cap?SIZE_MAX/2:ds41_serial_prefill_chunk_size());
    if(!o->main)throw std::bad_alloc();
    o->packed=true;return o->main;
}
void deepseek4_validate_prefill_phase_allocation(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&o,ggml_gallocr *alloc){
    if(!o || !o->canonical_cap)return;
    if(!alloc || (ggml_gallocr_get_buffer_n_chunks(alloc,0)!=1 &&
        !(ggml_gallocr_get_buffer_n_chunks(alloc,0)==0 && ggml_gallocr_get_buffer_size(alloc,0)==0)) ||
       ggml_gallocr_get_buffer_size(alloc,0)>o->canonical_cap)
        throw std::logic_error("runtime arena contradicts complete request preflight");
    o->physical_highwater=std::max(o->physical_highwater,ggml_gallocr_get_buffer_size(alloc,0));
}
size_t deepseek4_prefill_phase_arena_highwater(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&o){
    return o?o->physical_highwater:0;
}
void deepseek4_end_packed_prefill_phase(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&o){
    if(!o || !o->packed)return;
    if(o->active_cache)std::terminate();
    ggml_backend_synchronize(o->backend);o->packed=false;
}



// The heterogeneous prefill's routing and hot-owner arenas (completed work).
static void ds4_free_route_and_hot_arenas(MoeHybridStorage * moe_hybrid) {
    if (!moe_hybrid) return;
    if (moe_hybrid->prefill_route_alloc) {
        quality_gallocr_free(moe_hybrid->prefill_route_alloc);
        moe_hybrid->prefill_route_alloc = nullptr;
    }
    if (moe_hybrid->prefill_hot_alloc) {
        quality_gallocr_free(moe_hybrid->prefill_hot_alloc);
        moe_hybrid->prefill_hot_alloc = nullptr;
    }
}

static ggml_context * ds4_band_view_ctx() {
    ggml_init_params p{};
    p.mem_size = 4 * ggml_tensor_overhead();
    p.no_alloc = true;
    return quality_ggml_init(p);
}

// Copy rows [first, first + rows) of a device residual ([hc_dim, N] F32)
// from (to_device = false) or to host memory.
static bool ds4_residual_rows_copy(ggml_tensor * residual, int first, int rows,
                                   float * host, bool to_device) {
    ggml_context * vctx = ds4_band_view_ctx();
    ggml_tensor * v = vctx ? ggml_view_2d(vctx, residual, residual->ne[0], rows, residual->nb[1],
                                          (size_t) first * residual->nb[1]) : nullptr;
    const bool ok = v && ggml_backend_view_init(v) == GGML_STATUS_SUCCESS;
    if (ok) {
        const size_t bytes = sizeof(float) * (size_t) residual->ne[0] * (size_t) rows;
        if (to_device) ggml_backend_tensor_set(v, host, 0, bytes);
        else           ggml_backend_tensor_get(v, host, 0, bytes);
    }
    if (vctx) quality_ggml_free(vctx);
    return ok;
}

// Pipelined layer-major prefill keeps up to two bands' routed-expert FFNs
// running on the cold owner, one per HC graph slot (DeepSeek4LayerMajorBand::
// graph_slot). A slot's HC post graph already holds the band's residual,
// split and hot partial; its cold partial lands in block_out_cold, and the
// slot is joined when the next band to use it starts.
struct Ds4PrefillPipelineSlot {
    MoeDeferredColdJoin cold;
    bool pending = false;
    unsigned seq = 0;  // launch order, to join the older slot first
    int layer = -1;
    int first = 0;
    ggml_tensor * device_residual = nullptr;
    DeepSeek4PrefillHcPostGraph * post = nullptr;
};

struct Ds4PrefillPipeline {
    Ds4PrefillPipelineSlot slots[2];
    // Per slot: the staging input on the cold device and the event its cold
    // owner records after copying the partial back.
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_backend_event_t events[2] = {nullptr, nullptr};
    unsigned launches = 0;

    bool init(ggml_backend_t cold_backend, int n_embd, int max_rows) {
        ggml_init_params p{};
        p.mem_size = 3 * ggml_tensor_overhead();
        p.no_alloc = true;
        ctx = quality_ggml_init(p);
        if (!ctx) return false;
        for (Ds4PrefillPipelineSlot & slot : slots) {
            slot.cold.input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, max_rows);
        }
        buf = quality_alloc_ctx(ctx, cold_backend);
        if (!buf) return false;
        for (int i = 0; i < 2; ++i) {
            events[i] = ggml_backend_event_new(ggml_backend_get_device(cold_backend));
            if (!events[i]) return false;
            slots[i].cold.done = events[i];
        }
        return true;
    }
    ~Ds4PrefillPipeline() {
        for (ggml_backend_event_t e : events) if (e) ggml_backend_event_free(e);
        if (buf) quality_buffer_free(buf);
        if (ctx) quality_ggml_free(ctx);
    }
};

static bool ds4_pipeline_finish(Ds4PrefillPipelineSlot & p, ggml_backend_t backend) {
    if (!p.pending) return true;
    p.pending = false;
    std::string err;
    if (!p.cold.wait(&err)) {
        std::fprintf(stderr, "[deepseek4] pipelined cold FFN failed layer %d: %s\n", p.layer, err.c_str());
        return false;
    }
    ggml_backend_event_wait(backend, p.cold.done);
    if (ggml_backend_graph_compute(backend, p.post->sg.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[deepseek4] pipelined HC-post compute failed layer %d\n", p.layer);
        return false;
    }
    DeepSeek4LayerMajorBand band;
    band.device_residual = p.device_residual;
    band.selection_first = p.first;
    ggml_context * vctx = ds4_band_view_ctx();
    ggml_tensor * dst = vctx ? ds4_band_residual_view(vctx, band, p.post->sg.hidden_states) : nullptr;
    if (!dst) {
        if (vctx) quality_ggml_free(vctx);
        std::fprintf(stderr, "[deepseek4] pipelined residual view failed layer %d\n", p.layer);
        return false;
    }
    ggml_backend_tensor_copy(p.post->sg.hidden_states, dst);
    quality_ggml_free(vctx);
    return true;
}

// Join every pending slot, older first (on failure: wait them out).
static bool ds4_pipeline_finish_all(Ds4PrefillPipeline & pipe, ggml_backend_t backend, bool ok) {
    Ds4PrefillPipelineSlot * order[2] = {&pipe.slots[0], &pipe.slots[1]};
    if (order[1]->pending && (!order[0]->pending || order[1]->seq < order[0]->seq)) {
        std::swap(order[0], order[1]);
    }
    for (Ds4PrefillPipelineSlot * slot : order) {
        if (ok) {
            ok = ds4_pipeline_finish(*slot, backend);
        } else {
            std::string ignored;
            slot->cold.wait(&ignored);
            slot->pending = false;
        }
    }
    return ok;
}


// The non-executing and executing callers share this exact definition. Input
// values, backend allocation, uploads and execution belong to the caller.
static ggml_tensor * ds4_define_prefill_attention(
        ggml_context *ctx, ggml_cgraph *graph, ggml_tensor *input,
        const DeepSeek4Weights &w, const DeepSeek4Layer &layer,
        DeepSeek4LayerCache &cache, DeepSeek4LayerCache &compressed,
        int layer_id, int position, int tokens, DeepSeek4AttentionImpl implementation,
        const Ds4IndexSelectionStore &selection_store, int selection_first,
        ggml_tensor *&store_view, ggml_tensor *&selection,
        std::vector<DeepSeek4I32InputBinding> &i32,
        std::vector<DeepSeek4I32ArrayBinding> &i32_arrays,
        std::vector<DeepSeek4I64ArrayBinding> &i64_arrays,
        std::vector<DeepSeek4F32ArrayBinding> &f32_arrays,
        vision::ImageSpanView images = {}, int head_begin = 0, int head_count = 0,
        const luce::deepseek4::GraphBackendCapabilities *capabilities = nullptr,
        size_t *sizing_mask_bytes = nullptr) {
    auto *normalized = build_rms_norm(ctx, input, layer.attn_norm, w.rms_eps);
    store_view = selection_store.view(ctx, selection_first, tokens);
    selection = store_view;
    return build_mla_attention(ctx, graph, normalized, w, layer, cache, compressed,
        layer_id, position, tokens, nullptr, i32, i32_arrays, i64_arrays, &f32_arrays,
        implementation, nullptr, images, &selection, head_begin, head_count, capabilities, sizing_mask_bytes);
}

static void ds4_finish_prefill_attention(ggml_context *ctx, ggml_cgraph *graph,
        const DeepSeek4Weights &w, int layer, ggml_tensor *store_view,
        ggml_tensor *selection, ggml_tensor *output, bool kv_only) {
    // build_mla_attention has already expanded every KV/compressor write.
    // Keep index-source publication explicit even when its data is shared by
    // later layers, and prune query output only for the real KV-only interval.
    if (!kv_only) {
        ds4_publish_index_selection(ctx, graph, w, layer, store_view, selection);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }
}


std::array<uint8_t,32> deepseek4_prefill_topology_identity(
        ggml_cgraph *graph, ggml_backend_buffer_type_t buft,
        size_t chunk, const std::vector<ggml_tensor *> &external) {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> digest(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!digest || EVP_DigestInit_ex(digest.get(),EVP_sha256(),nullptr)!=1)throw std::bad_alloc();
    const auto append=[&](const void *p,size_t n){if(EVP_DigestUpdate(digest.get(),p,n)!=1)throw std::runtime_error("prefill topology digest failed");};
    const auto scalar=[&](auto value){append(&value,sizeof(value));};
    scalar(uint32_t(1));scalar(chunk);scalar(ggml_backend_buft_get_alignment(buft));
    const std::string backend_name=ggml_backend_buft_name(buft);scalar(backend_name.size());append(backend_name.data(),backend_name.size());
    std::vector<std::string> policy;
    for(char **e=::environ;e&&*e;++e)if(!std::strncmp(*e,"LUCE_",5)||!std::strncmp(*e,"GGML_",5))policy.emplace_back(*e);
    std::sort(policy.begin(),policy.end());scalar(policy.size());
    for(const auto &entry:policy){scalar(entry.size());append(entry.data(),entry.size());}
    std::unordered_map<const ggml_tensor *,uint64_t> ids;
    std::vector<ggml_tensor *> tensors;
    for(int i=0;i<ggml_graph_n_nodes(graph);++i){auto*t=ggml_graph_node(graph,i);if(ids.emplace(t,ids.size()).second)tensors.push_back(t);}
    // Resolve every dependency deterministically, including external/view
    // descriptors; addresses and payload contents are deliberately excluded.
    for(size_t i=0;i<tensors.size();++i){auto*t=tensors[i];
        for(auto*src:t->src)if(src && ids.emplace(src,ids.size()).second)tensors.push_back(src);
        if(t->view_src && ids.emplace(t->view_src,ids.size()).second)tensors.push_back(t->view_src);
    }
    scalar(tensors.size());
    for(auto*t:tensors){
        const bool admitted_external=std::find(external.begin(),external.end(),t)!=external.end();
        scalar(t->type);scalar(t->op);scalar(admitted_external?int32_t(0):t->flags);
        append(t->ne,sizeof(t->ne));append(t->nb,sizeof(t->nb));
        auto params=std::array<int32_t,GGML_MAX_OP_PARAMS/sizeof(int32_t)>{};
        std::memcpy(params.data(),t->op_params,sizeof(t->op_params));
        // Uploaded HC coefficients change values, never allocation/dispatch.
        // Metadata descriptors cannot read these payloads; preserve all shape
        // and iteration fields while normalizing only the three math scalars.
        if(t->op==GGML_OP_DS4_HC && params[0]==0)params[4]=params[5]=params[6]=0;
        append(params.data(),sizeof(t->op_params));
        scalar(t->view_offs);scalar(t->view_src?ids.at(t->view_src):UINT64_MAX);
        scalar(admitted_external);
        for(auto*src:t->src)scalar(src?ids.at(src):UINT64_MAX);
    }
    scalar(ggml_graph_n_nodes(graph));
    for(int i=0;i<ggml_graph_n_nodes(graph);++i)scalar(ids.at(ggml_graph_node(graph,i)));
    std::array<uint8_t,32> result{};unsigned n=0;
    if(EVP_DigestFinal_ex(digest.get(),result.data(),&n)!=1 || n!=result.size())throw std::runtime_error("prefill topology digest failed");
    if(const char *directory=std::getenv("DS41_PREFILL_TOPOLOGY_DUMP")) {
        static const char hex[]="0123456789abcdef";
        std::string key;for(auto b:result){key+=hex[b>>4];key+=hex[b&15];}
        std::ofstream out(std::string(directory)+"/"+key+".txt");
        out << "backend " << backend_name << " chunk " << chunk << " alignment " << ggml_backend_buft_get_alignment(buft) << '\n';
        for(const auto &entry:policy)out << "policy " << entry << '\n';
        for(auto*t:tensors){
            const bool ext=std::find(external.begin(),external.end(),t)!=external.end();
            out << ids.at(t) << " type " << t->type << " op " << t->op << " flags " << (ext?0:t->flags) << " external " << ext;
            out << " ne";for(auto v:t->ne)out << ' ' << v;
            out << " nb";for(auto v:t->nb)out << ' ' << v;
            out << " params";for(size_t i=0;i<sizeof(t->op_params)/sizeof(int32_t);++i){
                int32_t v;std::memcpy(&v,reinterpret_cast<const uint8_t*>(t->op_params)+i*sizeof(v),sizeof(v));
                if(t->op==GGML_OP_DS4_HC && t->op_params[0]==0 && i>=4 && i<=6)v=0;
                out << ' ' << v;
            }
            out << " view " << t->view_offs << ' ' << (t->view_src?ids.at(t->view_src):UINT64_MAX) << " src";
            for(auto*src:t->src)out << ' ' << (src?ids.at(src):UINT64_MAX);
            out << " name " << t->name << '\n';
        }
    }
    return result;
}

DeepSeek4PrefillArenaEstimate deepseek4_size_prefill_layer(
        const DeepSeek4Weights &w, DeepSeek4Cache &cache, int layer,
        int position, int tokens, ggml_backend_buffer_type_t buft,
        const DeepSeek4PrefillSizingInputs &inputs) {
    if (!buft || !inputs.backend_capabilities || !w.ctx || !cache.ctx ||
        layer < 0 || layer >= w.n_layer || w.layers.size() != size_t(w.n_layer) ||
        cache.layers.size() != size_t(w.n_layer) ||
        w.compress_ratios.size() != size_t(w.n_layer) || tokens < 6 || tokens > 8192 ||
        inputs.selection_first < 0 || inputs.selection_columns < 0 ||
        inputs.selection_first > INT_MAX - tokens ||
        position < 0 || position > cache.max_ctx - tokens || !w.hc_staggered_pre ||
        cache.cluster_rt || !inputs.adaptive ||
        !ds4_env_flag("LUCE_DS41_MONOLITHIC_PREFILL_FLASH"))
        throw std::invalid_argument("unsupported cold-prefill sizing profile");
    const auto &L = w.layers[size_t(layer)];
    if (!L.adaptive_expert_pointers || !L.adaptive_expert_formats ||
        !L.hc_attn_fn || !L.hc_ffn_fn ||
        (L.hc_attn_fn->type != GGML_TYPE_F16 && L.hc_attn_fn->type != GGML_TYPE_F32) ||
        (L.hc_ffn_fn->type != GGML_TYPE_F16 && L.hc_ffn_fn->type != GGML_TYPE_F32))
        throw std::invalid_argument("prefill sizing requires adaptive and native HC mirror descriptors");
    const bool hash = layer < w.n_hash_layer && L.ffn_gate_tid2eid;
    if (hash != inputs.hash_routing_loaded)
        throw std::invalid_argument("prefill hash routing facts disagree with descriptors");
    if (inputs.kv_only && (w.compress_ratios[size_t(layer)] != 1 || L.engram_q))
        throw std::invalid_argument("invalid KV-only prefill interval");

    DeepSeek4PrefillArenaEstimate result;
    const bool hip = inputs.backend_capabilities->hip_backend;
    result.hc_pre_borrowed = ds4_prefill_hc_pre_borrow_supported(w, hip) &&
        ds4_env_flag("LUCE_DS41_HC_PRE_BORROW_INPUT");
    result.hc_post_inplace = ds4_prefill_hc_post_inplace(w, tokens, hip);
    result.hc_post_borrowed = result.hc_post_inplace &&
        ds4_env_flag("LUCE_DS41_HC_POST_BORROW_BOUNDARY");
    result.attention_ffn_share_arena = tokens > 8 &&
        ds4_env_flag("LUCE_DS41_PREFILL_SHARED_ARENA");
    result.ffn_retained_per_layer = !inputs.kv_only && !result.attention_ffn_share_arena;
    result.engram_share_arena = result.attention_ffn_share_arena &&
        result.hc_post_borrowed && ds4_engram_on_device();

    std::vector<ggml_tensor *> external;
    const auto add_context = [&](ggml_context *ctx) {
        if (!ctx) return;
        for (auto *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t))
            external.push_back(t);
    };
    add_context(w.ctx);
    add_context(w.routing_ctx);
    add_context(w.static_norm_ctx);
    add_context(w.adaptive_ctx);
    add_context(cache.ctx);
    for (const auto &binding : w.layers)
        for (auto *t : {binding.adaptive_expert_pointers, binding.adaptive_expert_formats,
                        binding.adaptive_expert_usage})
            if (t) external.push_back(t);
    const auto measure = [&](ggml_context *ctx, ggml_cgraph *graph, size_t metadata,
                             const std::vector<ggml_tensor *> &borrowed = {}) {
        auto owners = external;
        owners.insert(owners.end(), borrowed.begin(), borrowed.end());
        auto *alloc = inputs.allocator_max_chunk_bytes
            ? ggml_gallocr_new_with_max_chunk_size(buft,inputs.allocator_max_chunk_bytes)
            : ds4_prefill_new_allocator(buft);
        if (!alloc) throw std::bad_alloc();
        DeepSeek4PrefillPhaseEstimate phase;
        ggml_gallocr_reserve_n_size_external(alloc, graph, nullptr, nullptr,
            owners.data(), owners.size(), &phase.arena_bytes);
        ggml_gallocr_free(alloc);
        if(inputs.record_topology_identity){
            phase.topology_identity=deepseek4_prefill_topology_identity(graph,buft,inputs.allocator_max_chunk_bytes,owners);
            phase.topology_identity_complete=true;
        }
        phase.metadata_bytes = metadata;
        phase.metadata_used_bytes = ggml_used_mem(ctx);
        phase.graph_nodes = ggml_graph_n_nodes(graph);
        phase.kernel_scratch = size_graph_kernel_scratch(buft, graph);
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        if (!alignment) throw std::invalid_argument("invalid prefill backend alignment");
        for (auto *tensor = ggml_get_first_tensor(ctx); tensor;
             tensor = ggml_get_next_tensor(ctx, tensor)) {
            if (tensor->view_src || std::find(owners.begin(), owners.end(), tensor) != owners.end())
                continue;
            const size_t bytes = ggml_backend_buft_get_alloc_size(buft, tensor);
            const size_t aligned = prefill_owner_sum(bytes, alignment - 1) / alignment * alignment;
            phase.all_temporaries_bytes = prefill_owner_sum(phase.all_temporaries_bytes, aligned);
        }
        if (phase.arena_bytes > phase.all_temporaries_bytes)
            throw std::runtime_error("prefill arena exceeds all-temporary topology bound");
        return phase;
    };
    const auto make_context = [](size_t bytes) {
        ggml_init_params params{bytes, nullptr, true};
        auto *ctx = quality_ggml_init(params);
        if (!ctx) throw std::bad_alloc();
        return std::unique_ptr<ggml_context, decltype(&quality_ggml_free)>(
            ctx, &quality_ggml_free);
    };
    auto descriptors = make_context(ggml_tensor_overhead() * (inputs.record_topology_identity ? size_t(w.n_layer)+24 : 8));
    Ds4IndexSelectionStore store;
    if (w.shared_index_topk) {
        const int columns = std::max(inputs.selection_columns, inputs.selection_first + tokens);
        const int rows = w.n_indexer_top_k + (w.candidate_source_layer >= 0 ? w.candidate_topk_blocks : 0);
        store.rows = ggml_new_tensor_2d(descriptors.get(), GGML_TYPE_I32, rows,
            Ds4IndexSelectionStore::required_columns(columns));
        external.push_back(store.rows);
    }
    ggml_tensor *journal=nullptr;
    if(inputs.record_topology_identity){
        // The producer passes a layer view of one shared transport journal.
        // Preserve its exact root geometry and byte offset in the receipt.
        const auto layout=adaptive_prefill_chunk_layout(w,tokens);
        const auto transport=define_adaptive_prefill_chunk_tensors(descriptors.get(),w,tokens,layout);
        journal=transport.layer_journals[size_t(layer)];
        external.push_back(transport.journal);
    } else journal=ggml_new_tensor_1d(descriptors.get(), GGML_TYPE_I64,
        2 * w.n_expert + sizeof(ds41_sample_tail) / sizeof(int64_t));
    external.push_back(journal);

    const size_t attn_metadata = ds4_attn_step_meta_size(tokens);
    auto attention = make_context(attn_metadata);
    auto *input = ggml_new_tensor_2d(attention.get(), GGML_TYPE_F32, w.n_embd, tokens);
    ggml_set_input(input);
    auto *graph = ggml_new_graph_custom(attention.get(), ds4_attn_step_graph_size(tokens), false);
    std::vector<DeepSeek4I32InputBinding> i32;
    std::vector<DeepSeek4I32ArrayBinding> i32_arrays;
    std::vector<DeepSeek4I64ArrayBinding> i64_arrays;
    std::vector<DeepSeek4F32ArrayBinding> f32_arrays;
    ggml_tensor *store_view = nullptr, *selection = nullptr;
    size_t mask_staging = 0;
    const vision::TokenSpan symbolic_image{uint64_t(position),uint64_t(position),
        uint64_t(position)+uint64_t(tokens),uint64_t(position)+uint64_t(tokens)};
    const vision::ImageSpanView sizing_images=inputs.images
        ? vision::ImageSpanView{&symbolic_image,1} : vision::ImageSpanView{};
    auto *output = ds4_define_prefill_attention(attention.get(), graph, input, w, L,
        cache.layers[size_t(layer)], ds4_comp_cache(cache, w, layer), layer, position,
        tokens, DeepSeek4AttentionImpl::DenseFlash, store, inputs.selection_first,
        store_view, selection, i32, i32_arrays, i64_arrays, f32_arrays,
        sizing_images, 0, 0, &*inputs.backend_capabilities, &mask_staging);
    if (!output) throw std::runtime_error("prefill attention definition failed");
    ds4_finish_prefill_attention(attention.get(), graph, w, layer, store_view,
        selection, output, inputs.kv_only);
    result.attention = measure(attention.get(), graph, attn_metadata);
    result.attention.host_input_bytes = mask_staging + i32.size() * sizeof(int32_t);
    for (const auto &binding : i32_arrays)
        result.attention.host_input_bytes += binding.values.size() * sizeof(int32_t);
    for (const auto &binding : i64_arrays)
        result.attention.host_input_bytes += binding.values.size() * sizeof(int64_t);
    for (const auto &binding : f32_arrays)
        result.attention.host_input_bytes += binding.values.size() * sizeof(float);

    struct MetadataPhaseCleanup {
        StepGraph &graph;
        ~MetadataPhaseCleanup() { quality_step_graph_destroy(graph); }
    };
    DeepSeek4PrefillHcPreGraph pre;
    MetadataPhaseCleanup pre_cleanup{pre.sg};
    pre.sg.ctx = quality_ggml_init({ds4_prefill_hc_pre_metadata, nullptr, true});
    if (!pre.sg.ctx) throw std::bad_alloc();
    ds4_define_prefill_hc_pre_input(pre, w, tokens);
    const float scales[3] = {1, 1, 1};
    ds4_define_prefill_hc_pre(pre, w, L.hc_attn_fn, L.hc_attn_base, scales, tokens, true);
    result.hc_pre = measure(pre.sg.ctx, pre.sg.gf, ds4_prefill_hc_pre_metadata,
        result.hc_pre_borrowed ? std::vector<ggml_tensor *>{pre.sg.inp_embed}
                               : std::vector<ggml_tensor *>{});
    DeepSeek4PrefillHcPostGraph post;
    MetadataPhaseCleanup post_cleanup{post.sg};
    post.sg.ctx = quality_ggml_init({ds4_prefill_hc_post_metadata, nullptr, true});
    if (!post.sg.ctx) throw std::bad_alloc();
    ds4_define_prefill_hc_post_inputs(post, w, tokens, false);
    ds4_define_prefill_hc_post_output(post, w, post.block_out, result.hc_post_inplace);
    result.hc_post = measure(post.sg.ctx, post.sg.gf, ds4_prefill_hc_post_metadata,
        result.hc_post_borrowed ? std::vector<ggml_tensor *>{post.residual_hc}
                                : std::vector<ggml_tensor *>{});
    if (!inputs.kv_only) {
        for(int policy=0;policy<=(inputs.profiled_experts?1:0);++policy) {
            if(policy && !inputs.adaptive)throw std::invalid_argument("profiled prefill sizing requires adaptive FFN");
            DeepSeek4CachedDecodeFfnGraph ffn;
            MetadataPhaseCleanup ffn_cleanup{ffn.sg};
            if (!ds4_define_prefill_ffn(ffn,w,L,layer,tokens,hash,journal,nullptr,nullptr,
                    inputs.images,policy?ServingProfile::fast_1bit:ServingProfile::full))
                throw std::runtime_error("prefill FFN definition failed");
            const auto estimate=measure(ffn.sg.ctx,ffn.sg.gf,ds4_cached_small_graph_meta_size());
            if(!policy)result.ffn=estimate;
            else {
                merge_mtp_evaluation_scratch(result.ffn.kernel_scratch,estimate.kernel_scratch,"profiled prefill");
                result.ffn.arena_bytes=std::max(result.ffn.arena_bytes,estimate.arena_bytes);
                result.ffn.all_temporaries_bytes=std::max(result.ffn.all_temporaries_bytes,estimate.all_temporaries_bytes);
                result.ffn.metadata_bytes=std::max(result.ffn.metadata_bytes,estimate.metadata_bytes);
                result.ffn.metadata_used_bytes=std::max(result.ffn.metadata_used_bytes,estimate.metadata_used_bytes);
                result.ffn.graph_nodes=std::max(result.ffn.graph_nodes,estimate.graph_nodes);
            }
        }
        if(inputs.images) result.ffn.host_input_bytes=size_t(w.n_expert)*size_t(tokens+2)*sizeof(float);
    }
    if (L.engram_wkv) {
        const int chunk = deepseek4_engram_apply_chunk_tokens();
        if (!chunk) throw std::invalid_argument("invalid Engram chunk policy");
        const size_t bytes = deepseek4_engram_apply_metadata_bytes();
        // Production slices the residual into fixed chunks plus an exact tail.
        // Enumerate those actual DAGs; one first=0 digest cannot authorize a
        // later offset or shorter tail even when their arena cap is shared.
        auto *residual = ggml_new_tensor_2d(descriptors.get(), GGML_TYPE_F32,
            int64_t(w.n_embd) * w.n_hc, tokens);
        const int measured_end=inputs.record_topology_identity?tokens:std::min(tokens,chunk);
        for(int first=0;first<measured_end;first+=chunk){
            auto context = make_context(bytes);
            const int count=std::min(chunk,tokens-first);
            auto definition=deepseek4_define_engram_apply_graph(context.get(),L,
                w.n_embd,w.n_hc,w.rms_eps,residual,first,count,inputs.images);
            if(!definition.graph)throw std::runtime_error("Engram sizing definition failed");
            auto estimate=measure(context.get(),definition.graph,bytes,{residual});
            estimate.host_input_bytes=ggml_nbytes(definition.keys)+
                (definition.text_mask?ggml_nbytes(definition.text_mask):0);
            if(!first)result.engram=estimate;
            else {
                merge_mtp_evaluation_scratch(result.engram.kernel_scratch,estimate.kernel_scratch,"Engram chunk");
                result.engram.arena_bytes=std::max(result.engram.arena_bytes,estimate.arena_bytes);
                result.engram.all_temporaries_bytes=std::max(result.engram.all_temporaries_bytes,estimate.all_temporaries_bytes);
                result.engram.host_input_bytes=std::max(result.engram.host_input_bytes,estimate.host_input_bytes);
            }
            if(inputs.record_topology_identity)
                result.engram.topology_variants.push_back({first,count,estimate.topology_identity});
        }
    }
    result.reusable_attention_ffn_bytes = result.attention_ffn_share_arena
        ? std::max(result.attention.arena_bytes, result.ffn.arena_bytes) : 0;
    return result;
}

static DeepSeek4PrefillOwnerPlan deepseek4_size_prefill_owners_impl(
        const DeepSeek4Weights &w, ggml_backend_buffer_type_t buft,
        const DeepSeek4PrefillOwnerRequest &request, bool persistent_only) {
    if (!buft || !request.backend_capabilities || request.max_context < 6 ||
        request.prefix_tokens < 6 || request.prefix_tokens > request.max_context ||
        request.maximum_chunk_rows < 6 || request.maximum_chunk_rows > 8192 ||
        (request.checkpoint && (request.checkpoint < 6 ||
                               request.checkpoint > request.prefix_tokens - 6)) ||
        !w.hc_staggered_pre || w.moe_hybrid || w.n_layer < 1 || w.n_layer > 128 ||
        w.layers.size() != size_t(w.n_layer))
        throw std::invalid_argument("unsupported prefill owner request");
    const long page_query = ::sysconf(_SC_PAGESIZE);
    if (page_query <= 0) throw std::runtime_error("unknown prefill owner page size");
    const size_t page = size_t(page_query);
    const auto pinned = [page](size_t n) {
        return n ? prefill_owner_sum(n, page - 1) / page * page : 0;
    };
    const auto sum = [](std::initializer_list<size_t> values) {
        size_t n = 0;
        for (size_t value : values) n = prefill_owner_sum(n, value);
        return n;
    };
    struct CacheOwner {
        DeepSeek4Cache cache;
        ~CacheOwner() { if (cache.ctx) quality_ggml_free(cache.ctx); }
    } cache_owner;
    auto &cache = cache_owner.cache;
    const int cache_context = request.bounded_cache ? request.history_ceiling : request.max_context;
    if (cache_context<6 || cache_context>request.max_context)
        throw std::invalid_argument("invalid bounded prefill cache horizon");
    if (!deepseek4_define_cache(w, cache_context, cache)) throw std::bad_alloc();
    DeepSeek4PrefillOwnerPlan plan;
    plan.cache_native_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(cache.ctx, buft);
    plan.cache_metadata_bytes = pinned(ggml_get_mem_size(cache.ctx));
    plan.prompt_tokens_bytes = pinned(paged_feature_product(size_t(request.prefix_tokens), 4));
    if (request.capture) {
        const auto layout = paged_target_feature_layout(*request.capture, w.n_layer,
            w.n_embd, w.n_hc, w.n_swa);
        plan.feature_window_bytes = pinned(layout.window_bytes);
        plan.feature_hc_scratch_bytes = pinned(layout.hc_scratch_bytes);
    }
    const size_t descriptor_bytes = ggml_tensor_overhead() * size_t(2 * w.n_layer + 16) + 4096;
    std::unique_ptr<ggml_context, decltype(&quality_ggml_free)> descriptors(
        quality_ggml_init({descriptor_bytes, nullptr, true}), &quality_ggml_free);
    if (!descriptors) throw std::bad_alloc();
    if (w.shared_index_topk) {
        Ds4IndexSelectionStore store;
        const int rows = w.n_indexer_top_k +
            (w.candidate_source_layer >= 0 ? w.candidate_topk_blocks : 0);
        store.rows = ggml_new_tensor_2d(descriptors.get(), GGML_TYPE_I32, rows,
            Ds4IndexSelectionStore::required_columns(request.maximum_chunk_rows));
        plan.selection_native_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(descriptors.get(), buft);
        plan.selection_metadata_bytes = pinned(ggml_tensor_overhead());
    }
    // Immutable HC CPU mirrors are keyed by the complete source triple.
    std::vector<std::array<ggml_tensor *, 3>> seen_hc;
    std::vector<ggml_tensor *> mirror_descriptors;
    for (int layer = 0; layer < w.n_layer; ++layer) {
        const auto &L = w.layers[size_t(layer)];
        for (auto triple : {std::array<ggml_tensor *, 3>{L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base},
                            std::array<ggml_tensor *, 3>{L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base}}) {
            if (!triple[0] || !triple[1] || !triple[2] ||
                (triple[0]->type != GGML_TYPE_F16 && triple[0]->type != GGML_TYPE_F32) ||
                triple[1]->type != GGML_TYPE_F32 || triple[2]->type != GGML_TYPE_F32)
                throw std::invalid_argument("unsupported prefill HC owner codec");
            if (std::find(seen_hc.begin(), seen_hc.end(), triple) == seen_hc.end()) {
                seen_hc.push_back(triple);
                for (auto *t : triple)
                    plan.shared_hc_host_bytes = prefill_owner_sum(plan.shared_hc_host_bytes,
                                                                 pinned(ggml_nbytes(t)));
            }
            mirror_descriptors.push_back(ggml_new_tensor_2d(descriptors.get(), triple[0]->type,
                int64_t(w.n_embd) * w.n_hc, int64_t(w.n_hc) * (w.n_hc + 2)));
        }
        if (layer < w.n_hash_layer && L.ffn_gate_tid2eid) {
            if (L.ffn_gate_tid2eid->type != GGML_TYPE_I32)
                throw std::invalid_argument("unsupported prefill hash owner codec");
            plan.cache_hash_host_bytes = prefill_owner_sum(plan.cache_hash_host_bytes,
                pinned(ggml_nbytes(L.ffn_gate_tid2eid)));
        }
    }
    const size_t all_descriptors = ggml_backend_alloc_ctx_tensors_from_buft_size(descriptors.get(), buft);
    plan.shared_hc_native_bytes = all_descriptors - plan.selection_native_bytes;
    plan.shared_hc_metadata_bytes = pinned(
        ggml_tensor_overhead() * size_t(2 * w.n_layer + 4) + 4096);
    // The envelope below sizes phase families independently. It needs these
    // exact persistent owners, not an enumeration of every hypothetical chunk
    // at max_context (which can build hundreds of thousands of graphs).
    if (persistent_only) return plan;
    size_t key_floats = 0, read_scratch = 0;
    if (w.engram.present()) {
        DeepSeek4EngramHasher hasher;
        std::string error;
        if (!hasher.init(w, &error)) throw std::invalid_argument(error);
        key_floats = paged_feature_product(size_t(hasher.cols()), DeepSeek4EngramTable::kDim);
        read_scratch = pinned(DeepSeek4EngramReadScratch::required_bytes(
            64, w.engram.layer_ids.size(), size_t(hasher.cols())));
    }
    const bool causal = !request.images && ds4_env_flag("LUCE_DS41_CAUSAL_DECODER_TAIL");
    const bool kv_only_enabled = ds4_env_flag("LUCE_DS41_KV_ONLY_SOURCE_PREFIX");
    int decoder_cutoff = -1;
    if (causal) {
        for (int layer = 0; layer < w.n_layer; ++layer)
            decoder_cutoff = std::max(decoder_cutoff, deepseek4_kv_source_layer(w, layer));
        if (w.n_swa < 2 || decoder_cutoff < 0 || decoder_cutoff + 1 >= w.n_layer)
            throw std::invalid_argument("unsupported prefill owner dependency cone");
        for (int layer = decoder_cutoff + 1; layer < w.n_layer; ++layer)
            if (deepseek4_is_kv_source(w, layer) || w.layers[size_t(layer)].engram_q)
                throw std::invalid_argument("late prefill KV/Engram source");
    }
    // A resumed interval has the same chronological frontier as the full
    // schedule at this position, without rebuilding all preceding graphs.
    if(request.first_token)for(int layer=0;layer<w.n_layer;++layer)
        ds4_advance_comp_counters(w,cache,layer,request.first_token);
    const int interval_end=request.end_token?request.end_token:request.prefix_tokens;
    for (int position = request.first_token; position < interval_end;) {
        DeepSeek4PrefillChunkOwners chunk;
        chunk.first = position;
        chunk.rows = ds41_stager_chunk_rows(position, request.prefix_tokens,
                                            request.checkpoint, request.decoders_present,
                                            request.maximum_chunk_rows);
        if(chunk.rows>interval_end-position)
            throw std::invalid_argument("prefill interval ends inside a producer chunk");
        const auto layout = adaptive_prefill_chunk_layout(w, chunk.rows);
        chunk.pinned_transport_bytes = pinned(layout.cpu_payload_bytes);
        chunk.pinned_tensor_metadata_bytes = pinned(layout.tensor_metadata_bytes);
        std::unique_ptr<ggml_context, decltype(&quality_ggml_free)> transport(
            quality_ggml_init({chunk.pinned_tensor_metadata_bytes, nullptr, true}), &quality_ggml_free);
        if (!transport) throw std::bad_alloc();
        define_adaptive_prefill_chunk_tensors(transport.get(), w, chunk.rows, layout);
        chunk.native_transport_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(transport.get(), buft);
        chunk.engram_keys_bytes = pinned(paged_feature_product(
            paged_feature_product(size_t(chunk.rows), key_floats), 4));
        chunk.engram_read_scratch_bytes = read_scratch;
        chunk.engram_reader_stack_bytes = key_floats ? adaptive_prefill_reader_stack_charge() : 0;
        size_t shared_bound = 0, retained_bound = 0;
        size_t pre_bound = 0, post_bound = 0, engram_bound = 0;
        size_t phase_metadata = 0, retained_metadata = 0;
        size_t pre_metadata = 0, post_metadata = 0, engram_metadata = 0;
        const int endpoint = ds4_prefill_dependency_endpoint(request.prefix_tokens,
            request.dependency_tokens?request.dependency_tokens:request.prefix_tokens,request.checkpoint,position);
        for (int layer = 0; layer < w.n_layer; ++layer) {
            const auto cone = ds4_prefill_layer_rows(endpoint, w.n_layer, layer,
                                                     decoder_cutoff, w.n_swa, causal);
            const auto slice = ds4_prefill_bulk_suffix_slice(position, chunk.rows, cone.first);
            if (!slice.count) continue;
            const auto &L = w.layers[size_t(layer)];
            const bool kv_only = causal && layer == decoder_cutoff &&
                w.compress_ratios[size_t(layer)] == 1 && !L.engram_q && kv_only_enabled &&
                ds4_prefill_kv_only_band(layer, decoder_cutoff, position, chunk.rows, cone);
            DeepSeek4PrefillSizingInputs inputs;
            inputs.backend_capabilities = request.backend_capabilities;
            inputs.adaptive = true;
            inputs.allocator_max_chunk_bytes=request.allocator_max_chunk_bytes;
            inputs.record_topology_identity=request.end_token!=0;
            inputs.profiled_experts=request.profiled_experts;
            inputs.hash_routing_loaded = layer < w.n_hash_layer && L.ffn_gate_tid2eid;
            inputs.kv_only = kv_only;
            inputs.images = request.images;
            inputs.selection_first = slice.first - position;
            inputs.selection_columns = chunk.rows;
            const int old_floor = cache.layers[size_t(layer)].swa_floor;
            if (cone.first) cache.layers[size_t(layer)].swa_floor = cone.first;
            const auto phases = deepseek4_size_prefill_layer(w, cache, layer,
                slice.first, slice.count, buft, inputs);
            cache.layers[size_t(layer)].swa_floor = old_floor;
            for(const auto *phase:{&phases.attention,&phases.ffn,&phases.hc_pre,&phases.hc_post,&phases.engram})
                merge_mtp_evaluation_scratch(plan.kernel_scratch,phase->kernel_scratch,"prefill interval");
            if(request.retain_diagnostics)plan.intervals.push_back({position, chunk.rows, layer, slice.first,
                                      slice.count, kv_only, phases});
            chunk.shared_attention_ffn_bytes = std::max(chunk.shared_attention_ffn_bytes,
                phases.attention.arena_bytes);
            shared_bound = std::max(shared_bound, phases.attention.all_temporaries_bytes);
            phase_metadata = std::max(phase_metadata, pinned(phases.attention.metadata_bytes));
            if (phases.ffn_retained_per_layer) {
                chunk.retained_ffn_bytes = prefill_owner_sum(chunk.retained_ffn_bytes, phases.ffn.arena_bytes);
                retained_bound = prefill_owner_sum(retained_bound, phases.ffn.all_temporaries_bytes);
                retained_metadata = prefill_owner_sum(retained_metadata, pinned(phases.ffn.metadata_bytes));
            } else {
                chunk.shared_attention_ffn_bytes = std::max(chunk.shared_attention_ffn_bytes, phases.ffn.arena_bytes);
                shared_bound = std::max(shared_bound, phases.ffn.all_temporaries_bytes);
                phase_metadata = std::max(phase_metadata, pinned(phases.ffn.metadata_bytes));
            }
            chunk.hc_pre_bytes = std::max(chunk.hc_pre_bytes, phases.hc_pre.arena_bytes);
            chunk.hc_post_bytes = std::max(chunk.hc_post_bytes, phases.hc_post.arena_bytes);
            if (phases.engram_share_arena) {
                chunk.shared_attention_ffn_bytes = std::max(chunk.shared_attention_ffn_bytes,
                    phases.engram.arena_bytes);
                shared_bound = std::max(shared_bound, phases.engram.all_temporaries_bytes);
            } else {
                chunk.engram_apply_bytes = std::max(chunk.engram_apply_bytes, phases.engram.arena_bytes);
                engram_bound = std::max(engram_bound, phases.engram.all_temporaries_bytes);
            }
            pre_bound = std::max(pre_bound, phases.hc_pre.all_temporaries_bytes);
            post_bound = std::max(post_bound, phases.hc_post.all_temporaries_bytes);
            pre_metadata = std::max(pre_metadata, pinned(phases.hc_pre.metadata_bytes));
            post_metadata = std::max(post_metadata, pinned(phases.hc_post.metadata_bytes));
            engram_metadata = std::max(engram_metadata, pinned(phases.engram.metadata_bytes));
            chunk.attention_host_staging_bytes = std::max(chunk.attention_host_staging_bytes,
                                                          std::max(phases.attention.host_input_bytes, phases.ffn.host_input_bytes));
            ds4_advance_comp_counters(w, cache, layer, slice.first + slice.count);
        }
        chunk.phase_native_bytes = sum({chunk.shared_attention_ffn_bytes, chunk.retained_ffn_bytes,
            chunk.hc_pre_bytes, chunk.hc_post_bytes, chunk.engram_apply_bytes});
        chunk.phase_all_temporaries_bound = sum({shared_bound, retained_bound, pre_bound, post_bound, engram_bound});
        chunk.phase_metadata_bytes = sum({phase_metadata, retained_metadata, pre_metadata, post_metadata, engram_metadata});
        const size_t persistent_native = sum({plan.cache_native_bytes, plan.selection_native_bytes});
        plan.peak_stager_native_bytes = std::max(plan.peak_stager_native_bytes,
            sum({persistent_native, chunk.native_transport_bytes, chunk.phase_native_bytes}));
        plan.peak_native_all_temporaries_bound = std::max(plan.peak_native_all_temporaries_bound,
            sum({persistent_native, chunk.native_transport_bytes, chunk.phase_all_temporaries_bound}));
        plan.peak_stager_host_bytes = std::max(plan.peak_stager_host_bytes,
            sum({plan.prompt_tokens_bytes, plan.feature_window_bytes, plan.feature_hc_scratch_bytes,
                 plan.cache_hash_host_bytes, chunk.pinned_transport_bytes, chunk.engram_keys_bytes,
                 chunk.engram_read_scratch_bytes, chunk.engram_reader_stack_bytes,
                 chunk.attention_host_staging_bytes}));
        plan.peak_stager_metadata_bytes = std::max(plan.peak_stager_metadata_bytes,
            sum({plan.cache_metadata_bytes, plan.selection_metadata_bytes,
                 chunk.pinned_tensor_metadata_bytes, chunk.phase_metadata_bytes}));
        plan.peak_shared_phase_arena_bytes=std::max(plan.peak_shared_phase_arena_bytes,chunk.shared_attention_ffn_bytes);
        if(request.retain_diagnostics)plan.chunks.push_back(chunk);
        position += chunk.rows;
    }
    return plan;
}

DeepSeek4PrefillOwnerPlan deepseek4_size_prefill_owners(
        const DeepSeek4Weights &w, ggml_backend_buffer_type_t buft,
        const DeepSeek4PrefillOwnerRequest &request) {
    if(request.first_token || request.end_token || request.dependency_tokens || request.allocator_max_chunk_bytes)
        throw std::invalid_argument("interval fields require concrete prefill interval API");
    return deepseek4_size_prefill_owners_impl(w, buft, request, false);
}

DeepSeek4PrefillOwnerPlan deepseek4_size_prefill_interval(
        const DeepSeek4Weights &w, ggml_backend_buffer_type_t buft,
        const DeepSeek4PrefillOwnerRequest &request) {
    if(request.first_token<0 || request.end_token<=request.first_token ||
       request.end_token>request.prefix_tokens || request.true_prompt_tokens<request.prefix_tokens ||
       (request.dependency_tokens && (request.dependency_tokens<request.prefix_tokens || request.dependency_tokens>request.true_prompt_tokens)) ||
       !request.allocator_max_chunk_bytes ||
       !request.retain_diagnostics)
        throw std::invalid_argument("exact prefill interval and allocator policy required");
    auto result=deepseek4_size_prefill_owners_impl(w,buft,request,false);
    result.concrete_interval=true;result.interval_identity=request;
    result.allocator_alignment=ggml_backend_buft_get_alignment(buft);
    return result;
}

DeepSeek4PrefillOwnerEnvelope deepseek4_size_prefill_owner_envelope(
        const DeepSeek4Weights &w, ggml_backend_buffer_type_t buft,
        const DeepSeek4PrefillOwnerRequest &request) {
    // The two-row compressor period and chronological indexed-mask proof are
    // audited here; larger/overlapping compressors require another family.
    const int cap = request.maximum_chunk_rows;
    const int history = request.history_ceiling ? request.history_ceiling : request.max_context;
    if ((cap != 128 && cap != 256 && cap != 512 && cap != 1024 &&
            cap != 2048 && cap != 3072 && cap != 4096 && cap != 8192 &&
            !(cap == 1280 && request.images)) || request.max_context < cap ||
        request.max_context < 128 || request.max_context > 524288 ||
        history < cap || history > request.max_context || request.checkpoint || request.decoders_present ||
        w.n_swa != 128 || w.n_indexer_top_k != 512 || !w.shared_comp_cache ||
        !w.shared_index_topk || !ds4_env_flag("LUCE_DS4_PREFILL_F16_KV_ALL") ||
        !request.backend_capabilities ||
        !request.backend_capabilities->hip_backend)
        throw std::invalid_argument("unsupported prefill envelope profile");
    for (int ratio : w.compress_ratios)
        if (ratio < 0 || ratio > 2)
            throw std::invalid_argument("unsupported prefill envelope compressor period");
    auto concrete_request = request;
    concrete_request.prefix_tokens = request.bounded_cache ? history : request.max_context;
    auto concrete = deepseek4_size_prefill_owners_impl(w, buft, concrete_request, true);
    struct CacheOwner {
        DeepSeek4Cache cache;
        ~CacheOwner() { if (cache.ctx) quality_ggml_free(cache.ctx); }
    } owner;
    // This is metadata only. Independent maximal history and maximal query
    // dimensions deliberately exceed a realizable endpoint. Charge the real
    // persistent cache above, never this larger non-executing descriptor.
    if (!deepseek4_define_cache(w, request.max_context + request.maximum_chunk_rows + 2,
                               owner.cache))
        throw std::bad_alloc();
    const long page_query = ::sysconf(_SC_PAGESIZE);
    if (page_query <= 0) throw std::runtime_error("unknown prefill envelope page size");
    const size_t page = size_t(page_query);
    const auto pinned = [page](size_t n) {
        return n ? prefill_owner_sum(n, page - 1) / page * page : 0;
    };
    DeepSeek4PrefillOwnerEnvelope result;
    result.maximum_context = history;
    result.maximum_chunk_rows = request.maximum_chunk_rows;
    result.shared_hc_native_bytes = concrete.shared_hc_native_bytes;
    result.shared_hc_host_bytes = concrete.shared_hc_host_bytes;
    result.shared_hc_metadata_bytes = concrete.shared_hc_metadata_bytes;
    result.cache_and_selection_bytes = prefill_owner_sum(
        pinned(concrete.cache_native_bytes), pinned(concrete.selection_native_bytes));
    size_t metadata = 0, pre_metadata = 0, post_metadata = 0, engram_metadata = 0;
    size_t attention_host = 0;
    std::vector<size_t> retained(size_t(w.n_layer)), retained_metadata(size_t(w.n_layer));
    // Within each row class, aligned allocation sizes are nondecreasing in
    // query width: tensor dimensions are products/sums, compressor ceil/floor
    // counts and monotone padding. Both parity endpoints cover ratio 1/2;
    // thresholds change retention/HC/F16-transport topology, not just sizes.
    // Two-pass attention has nonmonotone topology at exactly 1024/2048
    // rows. A larger batch ceiling also admits those internal chunks.
    std::set<int> row_classes{7,8,62,63,127,128,cap-1,cap};
    for (int rows : {1024,2048}) if (rows<=cap) row_classes.insert(rows);
    for (int rows : row_classes) {
        std::set<int> positions{0, 1, history, history + 1};
        // Indexer identity/score and candidate-block branches depend on both
        // query start and end. Include either side, including mixed prefixes.
        for (int ratio : {1, 2}) {
            for (int threshold : {w.n_indexer_top_k,
                                  w.candidate_topk_blocks * w.candidate_block_size}) {
                for (int delta : {-1, 0, 1}) {
                    for (int edge : {0, rows}) {
                        const int position = ratio * threshold - edge + delta;
                        if (position >= 0 && position <= history + 1)
                            positions.insert(position);
                    }
                }
            }
        }
        for (int position : positions) {
            // Zero prior removes the gather/concat branch. Positive prior
            // dimensions increase up to 128; positions below 128 are already
            // dominated by this full-prior metadata case at larger history.
            for (int prior : {0, 128}) {
                if (prior > position) continue;
                for (int layer = 0; layer < w.n_layer; ++layer) {
                    // Capability is not a request: image masking disables
                    // text-only attention paths, including two-pass scratch.
                    // A vision-capable proof must cover both graph families.
                    for (bool images : {false,true}) {
                        if (images && !request.images) continue;
                        for (auto &cache_layer : owner.cache.layers) {
                            cache_layer.n_comp = 0;
                            cache_layer.n_index_comp = 0;
                        }
                        auto &cache_layer = owner.cache.layers[size_t(layer)];
                        cache_layer.swa_floor = position - prior;
                        ds4_advance_comp_counters(w, owner.cache, layer, position);
                        DeepSeek4PrefillSizingInputs inputs;
                        inputs.backend_capabilities = request.backend_capabilities;
                        inputs.adaptive = true;
                        inputs.profiled_experts=request.profiled_experts;
                        inputs.hash_routing_loaded = layer < w.n_hash_layer &&
                            w.layers[size_t(layer)].ffn_gate_tid2eid;
                        inputs.selection_columns = request.maximum_chunk_rows;
                        inputs.selection_first = request.maximum_chunk_rows - rows;
                        inputs.images = images;
                        const auto phase = deepseek4_size_prefill_layer(w, owner.cache,
                            layer, position, rows, buft, inputs);
                        // Image-capable descriptors remain bound in a text proof.
                        // Both native owners and kernel scratch are phase demand.
                        // A later image request proves and funds its own union.
                        if (!images || request.include_image_topologies) {
                            result.attention_only_bytes = std::max(result.attention_only_bytes, phase.attention.all_temporaries_bytes);
                            result.attention_arena_bytes = std::max(result.attention_arena_bytes, phase.attention.arena_bytes);
                            result.ordinary_ffn_arena_bytes = std::max(result.ordinary_ffn_arena_bytes, phase.ffn.arena_bytes);
                            result.ordinary_ffn_bytes = std::max(result.ordinary_ffn_bytes, phase.ffn.all_temporaries_bytes);
                            result.engram_only_bytes = std::max(result.engram_only_bytes, phase.engram.all_temporaries_bytes);
                            result.shared_attention_ffn_bytes = std::max(
                                result.shared_attention_ffn_bytes, phase.attention.all_temporaries_bytes);
                            metadata = std::max(metadata, pinned(phase.attention.metadata_bytes));
                            result.member_serial_attention_metadata = std::max(
                                result.member_serial_attention_metadata, pinned(phase.attention.metadata_bytes));
                            if (phase.ffn_retained_per_layer) {
                                retained[size_t(layer)] = std::max(retained[size_t(layer)],
                                    phase.ffn.all_temporaries_bytes);
                                retained_metadata[size_t(layer)] = std::max(retained_metadata[size_t(layer)],
                                    pinned(phase.ffn.metadata_bytes));
                            } else {
                                result.shared_attention_ffn_bytes = std::max(
                                    result.shared_attention_ffn_bytes, phase.ffn.all_temporaries_bytes);
                                metadata = std::max(metadata, pinned(phase.ffn.metadata_bytes));
                            }
                            result.hc_pre_bytes = std::max(result.hc_pre_bytes, phase.hc_pre.all_temporaries_bytes);
                            result.hc_post_bytes = std::max(result.hc_post_bytes, phase.hc_post.all_temporaries_bytes);
                            if (phase.engram_share_arena)
                                result.shared_attention_ffn_bytes = std::max(
                                    result.shared_attention_ffn_bytes, phase.engram.all_temporaries_bytes);
                            else
                                result.engram_apply_bytes = std::max(result.engram_apply_bytes,
                                    phase.engram.all_temporaries_bytes);
                            pre_metadata = std::max(pre_metadata, pinned(phase.hc_pre.metadata_bytes));
                            post_metadata = std::max(post_metadata, pinned(phase.hc_post.metadata_bytes));
                            engram_metadata = std::max(engram_metadata, pinned(phase.engram.metadata_bytes));
                            attention_host = std::max(attention_host, std::max(phase.attention.host_input_bytes,phase.ffn.host_input_bytes));
                        }
                        if (!images || request.include_image_topologies)
                        for (const auto *p : {&phase.attention, &phase.ffn, &phase.hc_pre,
                                              &phase.hc_post, &phase.engram}) {
                            auto &scratch = result.kernel_scratch;
                            scratch.transient_charge = std::max(scratch.transient_charge,
                                p->kernel_scratch.transient_charge);
                            scratch.largest_request = std::max(scratch.largest_request,
                                p->kernel_scratch.largest_request);
                            // Qualified Q8 memos are cleared before each graph;
                            // retain their largest invocation alongside the largest
                            // transient. Persistent MMB caches remain unsupported
                            // in the backend query and therefore fail completeness.
                            scratch.retained_charge = std::max(scratch.retained_charge,
                                p->kernel_scratch.retained_charge);
                            if (!p->kernel_scratch.complete) {
                                scratch.complete = false;
                                if (scratch.reason.empty()) scratch.reason = p->kernel_scratch.reason;
                            }
                        }
                        ++result.topology_cases;
                    }
                }
            }
        }
    }
    const auto add = [](size_t &a, size_t b) { a = prefill_owner_sum(a, b); };
    for (size_t n : retained) add(result.retained_small_ffn_bytes, pinned(n));
    for (size_t n : retained_metadata) add(metadata, n);
    add(metadata, pre_metadata); add(metadata, post_metadata); add(metadata, engram_metadata);
    result.metadata_bytes = metadata;
    // Charge maximum chunk transport directly, not the largest observed
    // chunk: a 1..5-token remainder can shorten even the first real chunk.
    const auto layout = adaptive_prefill_chunk_layout(w, request.maximum_chunk_rows);
    std::unique_ptr<ggml_context, decltype(&quality_ggml_free)> transport(
        quality_ggml_init({pinned(layout.tensor_metadata_bytes), nullptr, true}), &quality_ggml_free);
    if (!transport) throw std::bad_alloc();
    define_adaptive_prefill_chunk_tensors(transport.get(), w, request.maximum_chunk_rows, layout);
    result.native_transport_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(transport.get(), buft);
    add(result.metadata_bytes, concrete.cache_metadata_bytes);
    add(result.metadata_bytes, concrete.selection_metadata_bytes);
    add(result.metadata_bytes, pinned(layout.tensor_metadata_bytes));
    result.host_bytes = concrete.prompt_tokens_bytes;
    for (size_t n : {concrete.feature_window_bytes, concrete.feature_hc_scratch_bytes,
                    concrete.cache_hash_host_bytes, pinned(layout.cpu_payload_bytes), attention_host})
        add(result.host_bytes, n);
    if (w.engram.present()) {
        DeepSeek4EngramHasher hasher;
        std::string error;
        if (!hasher.init(w, &error)) throw std::invalid_argument(error);
        const size_t key_floats = paged_feature_product(size_t(hasher.cols()), DeepSeek4EngramTable::kDim);
        add(result.host_bytes, pinned(paged_feature_product(
            paged_feature_product(size_t(request.maximum_chunk_rows), key_floats), sizeof(float))));
        add(result.host_bytes, pinned(DeepSeek4EngramReadScratch::required_bytes(
            64, w.engram.layer_ids.size(), size_t(hasher.cols()))));
        add(result.host_bytes, adaptive_prefill_reader_stack_charge());
    }
    // A mixed identity/scored prefix adds an input identity tensor and a
    // concatenated selection. Charge their independent maximal dimensions
    // on top of maximal-history scoring, even though these maxima cannot
    // occur together. This avoids relying on a competing-prefix tradeoff.
    std::unique_ptr<ggml_context, decltype(&quality_ggml_free)> selection_descriptor(
        quality_ggml_init({2 * ggml_tensor_overhead() + 4096, nullptr, true}), &quality_ggml_free);
    if (!selection_descriptor) throw std::bad_alloc();
    auto *selection = ggml_new_tensor_2d(selection_descriptor.get(), GGML_TYPE_I32,
        w.n_indexer_top_k, request.maximum_chunk_rows);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t selection_bytes = prefill_owner_sum(
        ggml_backend_buft_get_alloc_size(buft, selection), alignment - 1) / alignment * alignment;
    add(result.shared_attention_ffn_bytes, selection_bytes);
    add(result.shared_attention_ffn_bytes, selection_bytes);
    add(result.attention_only_bytes, selection_bytes);
    add(result.attention_only_bytes, selection_bytes);
    add(result.attention_arena_bytes, selection_bytes);
    add(result.attention_arena_bytes, selection_bytes);
    result.attention_only_bytes = pinned(result.attention_only_bytes);
    result.ordinary_ffn_bytes = pinned(result.ordinary_ffn_bytes);
    result.engram_only_bytes = pinned(result.engram_only_bytes);
    result.native_transport_bytes = pinned(result.native_transport_bytes);
    result.shared_attention_ffn_bytes = pinned(result.shared_attention_ffn_bytes);
    result.hc_pre_bytes = pinned(result.hc_pre_bytes);
    result.hc_post_bytes = pinned(result.hc_post_bytes);
    result.engram_apply_bytes = pinned(result.engram_apply_bytes);
    result.native_bytes = result.cache_and_selection_bytes;
    for (size_t n : {result.native_transport_bytes, result.shared_attention_ffn_bytes,
                    result.retained_small_ffn_bytes, result.hc_pre_bytes,
                    result.hc_post_bytes, result.engram_apply_bytes})
        add(result.native_bytes, n);
    result.kernel_scratch.total_charge = prefill_owner_sum(
        result.kernel_scratch.transient_charge, result.kernel_scratch.retained_charge);
    return result;
}


// Actual maintained packed producer, metadata only. Boundary and journal
// storage are external admitted owners; a descriptor token is NOT a runtime
// version lease and cannot authorize numerical execution.
DeepSeek4PackedPrefillPhaseEstimate deepseek4_size_packed_prefill_ffn(
        const DeepSeek4Weights &w, ggml_backend_buffer_type_t buft, int maximum_member_rows,
        bool diagnostic_endpoints_only,bool profiled_experts) {
    if((maximum_member_rows!=512 && maximum_member_rows!=1024 && maximum_member_rows!=2048 && !(diagnostic_endpoints_only && maximum_member_rows==4096))||!buft||w.n_layer!=40||w.n_expert!=384||w.n_embd!=5120||w.n_hc!=4||w.n_hash_layer)
        throw std::invalid_argument("unsupported packed prefill metadata family");
    DeepSeek4PackedPrefillPhaseEstimate peak;
    const auto add_context=[](ggml_context *ctx,std::vector<ggml_tensor*> &v){
        if(ctx)for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))v.push_back(t);
    };
    const size_t alignment=ggml_backend_buft_get_alignment(buft);
    if(!alignment)throw std::invalid_argument("invalid packed prefill alignment");
    const auto aligned=[alignment](size_t n){return prefill_owner_sum(n,alignment-1)/alignment*alignment;};
    // One independent journal plane per member, matching ALL layer journals in
    // physical member transport. The current layer gets disjoint source views.
    std::unique_ptr<ggml_context,decltype(&quality_ggml_free)> descriptors(
        quality_ggml_init({32*ggml_tensor_overhead()+4096,nullptr,true}),&quality_ggml_free);
    if(!descriptors)throw std::bad_alloc();
    const int rows[4]={maximum_member_rows,maximum_member_rows,maximum_member_rows,maximum_member_rows};
    auto boundary=define_adaptive_prefill_cohort_boundary(descriptors.get(),w,rows,4);
    const int64_t stride=2*w.n_expert+sizeof(ds41_sample_tail)/8;
    auto *journals=ggml_new_tensor_2d(descriptors.get(),GGML_TYPE_I64,stride*w.n_layer,4);
    auto descriptor_owner=std::make_shared<int>(0);
    std::unordered_map<std::string,int> classes;
    const auto measure_policy=[&](int layer,int member_rows,int members,bool schema,bool banked) {

        const size_t meta=adaptive_prefill_packed_metadata_bytes;
        std::unique_ptr<ggml_context,decltype(&quality_ggml_free)> ctx(
            quality_ggml_init({meta,nullptr,true}),&quality_ggml_free);
        if(!ctx)throw std::bad_alloc();
        auto *graph=ggml_new_graph_custom(ctx.get(),adaptive_prefill_packed_graph_nodes,false);
        PackedPrefillFfnSegment segments[4];
        for(int i=0;i<members;++i){
            auto &seg=segments[i];
            seg.input=ggml_view_2d(ctx.get(),boundary.member_collapsed[size_t(i)],w.n_embd,member_rows,
                boundary.collapsed->nb[1],0);
            seg.journal=ggml_view_1d(ctx.get(),journals,stride,
                // Layer journal offsets affect addressing, not allocation: use
                // the first real layer image in each independent member plane.
                size_t(i*w.n_layer)*size_t(stride)*sizeof(int64_t));
            seg.request_hash=uint64_t(i+1);seg.first_position=131072-maximum_member_rows;
            seg.owner=descriptor_owner;
            // Include an IQ1-capable member for every banked shape. The
            // workspace layout is independent of the segment policy values;
            // larger cohorts also exercise full and IQ2 capture bindings.
            if(banked)seg.serving_profile=ServingProfile(i?i%3:1);
        }
        const auto packed=deepseek4_define_packed_prefill_ffn(ctx.get(),graph,w,layer,
            segments,size_t(members),descriptor_owner);
        if(!packed.producer||packed.count!=size_t(members))throw std::runtime_error("incomplete packed FFN graph");
        std::vector<ggml_tensor*> external;
        for(auto*c:{w.ctx,w.routing_ctx,w.adaptive_ctx,descriptors.get()})add_context(c,external);
        for(const auto &L:w.layers)for(auto*t:{L.adaptive_expert_pointers,L.adaptive_expert_formats,L.adaptive_expert_usage,
                L.adaptive_profile_pointers,L.adaptive_profile_formats})
            if(t)external.push_back(t);
        size_t arena=0;auto *alloc=ds4_prefill_new_allocator(buft);if(!alloc)throw std::bad_alloc();
        ggml_gallocr_reserve_n_size_external(alloc,graph,nullptr,nullptr,external.data(),external.size(),&arena);
        ggml_gallocr_free(alloc);
        size_t temporaries=0;
        for(auto*t=ggml_get_first_tensor(ctx.get());t;t=ggml_get_next_tensor(ctx.get(),t))
            if(!t->view_src&&std::find(external.begin(),external.end(),t)==external.end())
                temporaries=prefill_owner_sum(temporaries,aligned(ggml_backend_buft_get_alloc_size(buft,t)));
        if(arena>temporaries)throw std::runtime_error("packed FFN arena exceeds temporary proof");
        peak.arena_bytes=std::max(peak.arena_bytes,arena);
        peak.all_temporaries_bytes=std::max(peak.all_temporaries_bytes,temporaries);
        peak.metadata_bytes=std::max(peak.metadata_bytes,meta);
        peak.metadata_used_bytes=std::max(peak.metadata_used_bytes,ggml_used_mem(ctx.get()));
        peak.graph_nodes=std::max(peak.graph_nodes,size_t(ggml_graph_n_nodes(graph)));
        auto kernel=size_graph_kernel_scratch(buft,graph);
        peak.kernel_scratch.transient_charge=std::max(peak.kernel_scratch.transient_charge,kernel.transient_charge);
        peak.kernel_scratch.retained_charge=std::max(peak.kernel_scratch.retained_charge,kernel.retained_charge);
        peak.kernel_scratch.largest_request=std::max(peak.kernel_scratch.largest_request,kernel.largest_request);
        if(!kernel.complete){peak.kernel_scratch.complete=false;peak.kernel_scratch.reason=kernel.reason;}
        ++peak.topology_cases;
        std::string key;
        if(schema) {
            // Exact allocation metadata identity, including source DAG aliases,
            // views, flags, params and external owner classes. Exclude payload
            // addresses/names/values; the pool sizing interface does likewise.
            std::unordered_map<const ggml_tensor*,uint32_t> ids;
            std::vector<const ggml_tensor*> tensors;
            std::function<void(const ggml_tensor*)> visit=[&](const ggml_tensor*t){
                if(!t||ids.count(t))return;
                ids.emplace(t,uint32_t(tensors.size()+1));tensors.push_back(t);
                visit(t->view_src);for(auto*src:t->src)visit(src);
            };
            for(auto*t=ggml_get_first_tensor(ctx.get());t;t=ggml_get_next_tensor(ctx.get(),t))visit(t);
            // Include every builder-consumed weight even if a row-specific
            // fused branch omits its standalone node at the schema endpoint.
            const auto &L=w.layers[size_t(layer)];
            for(auto*t:{L.ffn_norm,L.ffn_gate_inp,L.ffn_exp_probs_b,L.ffn_gate_shexp,
                        L.ffn_up_shexp,L.ffn_down_shexp,L.native_selection_bias,L.protected_mask,
                        L.adaptive_expert_pointers,L.adaptive_expert_formats,
                        L.adaptive_profile_pointers,L.adaptive_profile_formats})visit(t);
            const auto append=[&](const void*p,size_t n){key.append(static_cast<const char*>(p),n);};
            const auto scalar=[&](auto value){append(&value,sizeof(value));};
            scalar(tensors.size());
            for(const auto*t:tensors){
                const bool ext=std::find(external.begin(),external.end(),t)!=external.end();
                int owner=ext?1:0;
                for(auto*d=ggml_get_first_tensor(descriptors.get());d;d=ggml_get_next_tensor(descriptors.get(),d))
                    if(d==t){owner=2;break;}
                scalar(owner);scalar(t->type);scalar(t->op);scalar(t->flags);
                append(t->ne,sizeof(t->ne));append(t->nb,sizeof(t->nb));
                append(t->op_params,sizeof(t->op_params));scalar(t->view_offs);
                scalar(t->view_src?ids.at(t->view_src):0u);
                for(auto*src:t->src)scalar(src?ids.at(src):0u);
            }
            scalar(ggml_graph_n_nodes(graph));
            for(int i=0;i<ggml_graph_n_nodes(graph);++i)scalar(ids.at(ggml_graph_node(graph,i)));
        }
        return key;
    };
    const auto measure=[&](int layer,int rows,int members,bool schema) {
        auto key=measure_policy(layer,rows,members,schema,false);
        if(profiled_experts) {
            auto banked=measure_policy(layer,rows,members,schema,true);
            if(schema) {
                const uint64_t length=banked.size();
                key.append(reinterpret_cast<const char*>(&length),sizeof(length));key+=banked;
            }
        }
        return key;
    };
    // Forty actual weight bindings establish allocation-equivalent model
    // classes. Data is never read. Refuse unexpected architecture diversity.
    for(int layer=0;layer<w.n_layer;++layer){
        auto key=measure(layer,maximum_member_rows,4,true);
        classes.emplace(std::move(key),layer);
        if(classes.size()>4)throw std::runtime_error("packed FFN exceeds four metadata classes");
    }
    peak.metadata_classes=classes.size();
    // Runtime enforces UNIFORM live-member row counts; cancellation only
    // changes count. Exhaust this finite family, not a heterogeneous Cartesian
    // product, and query actual gallocr and backend pool for EVERY width.
    if(diagnostic_endpoints_only) {
        for(const auto &entry:classes)for(int members=1;members<4;++members)
            (void)measure(entry.second,maximum_member_rows,members,false);
    } else for(const auto &entry:classes)
        for(int members=1;members<=4;++members)
            for(int rows=6;rows<=maximum_member_rows;++rows)
                if(members!=4||rows!=maximum_member_rows)(void)measure(entry.second,rows,members,false);
    peak.kernel_scratch.total_charge=prefill_owner_sum(peak.kernel_scratch.transient_charge,
                                                     peak.kernel_scratch.retained_charge);
    return peak;
}

DeepSeek4PrefillCohortOwnerEnvelope deepseek4_size_prefill_cohort_owners(
        const DeepSeek4Weights &w, ggml_backend_buffer_type_t buft,
        const DeepSeek4PrefillCohortOwnerRequest &request) {
    if (request.configured_context != 401408 || request.history_ceiling != 131072 ||
        request.members != 4 || (request.member_rows != 512 && request.member_rows != 1024 && request.member_rows != 2048 && !(request.diagnostic_endpoints_only && request.member_rows==4096)))
        throw std::invalid_argument("unsupported bounded prefill cohort family");
    DeepSeek4PrefillOwnerRequest member;
    member.max_context = request.history_ceiling;
    member.maximum_chunk_rows = request.member_rows;
    member.backend_capabilities = request.backend_capabilities;
    member.profiled_experts=request.profiled_experts;
    const auto one = deepseek4_size_prefill_owner_envelope(w, buft, member);
    const long page_query = ::sysconf(_SC_PAGESIZE);
    if (page_query <= 0) throw std::runtime_error("unknown cohort owner page size");
    const auto page = [p=size_t(page_query)](size_t n) {
        return n ? prefill_owner_sum(n, p-1)/p*p : 0;
    };
    const auto times = [](size_t n, size_t count) { return paged_feature_product(n,count); };
    DeepSeek4PrefillCohortOwnerEnvelope out;
    out.configured_context=request.configured_context;
    out.history_ceiling=request.history_ceiling;
    out.total_rows=request.members*request.member_rows;
    out.histories_and_selections=times(one.cache_and_selection_bytes,request.members);
    out.member_transport=times(one.native_transport_bytes,request.members);
    // Residual [20480,B] and carried pre coefficients are ALREADY in member
    // transport. Retain only collapsed FFN input and HC split independently.
    std::unique_ptr<ggml_context, decltype(&quality_ggml_free)> boundary(
        quality_ggml_init({adaptive_prefill_cohort_boundary_metadata_bytes(w.n_hash_layer>0),nullptr,true}), &quality_ggml_free);
    if(!boundary)throw std::bad_alloc();
    const int boundary_rows[4]={request.member_rows,request.member_rows,request.member_rows,request.member_rows};
    define_adaptive_prefill_cohort_boundary(boundary.get(),w,boundary_rows,request.members);
    out.retained_collapsed_and_split=page(ggml_backend_alloc_ctx_tensors_from_buft_size(boundary.get(),buft));
    out.serial_attention=one.attention_only_bytes;
    out.serial_attention_arena=one.attention_arena_bytes;
    out.ordinary_ffn_arena=one.ordinary_ffn_arena_bytes;
    out.engram_phase_bound=one.engram_only_bytes;
    const auto packed=deepseek4_size_packed_prefill_ffn(w,buft,request.member_rows,request.diagnostic_endpoints_only,
        request.profiled_experts);
    out.packed_ffn=page(packed.all_temporaries_bytes);
    out.canonical_phase_arena_bytes=page(std::max({one.attention_arena_bytes,packed.arena_bytes,one.ordinary_ffn_arena_bytes,one.engram_only_bytes}));
    out.packed_ffn_arena=page(packed.arena_bytes);out.packed_ffn_nodes=packed.graph_nodes;
    out.packed_metadata_classes=packed.metadata_classes;out.packed_topology_cases=packed.topology_cases;
    // Engram may borrow the attention owner in the serial producer; retaining
    // its original combined bound avoids claiming unproved overlap savings.
    out.shared_phase=std::max({out.serial_attention,out.packed_ffn,one.engram_only_bytes,
        one.ordinary_ffn_bytes});
    out.native_bytes=out.histories_and_selections;
    for(size_t n:{out.member_transport,out.retained_collapsed_and_split,out.shared_phase,
                  one.retained_small_ffn_bytes,one.hc_pre_bytes,one.hc_post_bytes})
        out.native_bytes=prefill_owner_sum(out.native_bytes,n);
    // Conservative four-member pinned controls/keys/readers: sharing the
    // reader may reduce this later, but no unimplemented sharing is credited.
    out.member_control_bytes=times(page(AdaptivePrefillStager::control_payload_bytes()),request.members);
    out.coordinator_control_bytes=page(AdaptivePrefillCohortCoordinator::control_payload_bytes());
    out.host_bytes=prefill_owner_sum(times(one.host_bytes,request.members),
        prefill_owner_sum(out.member_control_bytes,out.coordinator_control_bytes));
    // Contexts retire before the next member; one generation mapping is reused
    // or retired before legacy small paths. All other per-member metadata stays charged.
    // The packed context is live across those calls and stays separately additive.
    out.member_serial_attention_metadata=one.member_serial_attention_metadata;
    const size_t member_metadata=prefill_cohort_member_metadata_bytes(
        one.metadata_bytes,one.member_serial_attention_metadata,size_t(request.members));
    out.retired_attention_metadata_credit=times(one.member_serial_attention_metadata,request.members-1);
    out.metadata_bytes=prefill_owner_sum(member_metadata,
        page(ggml_get_mem_size(boundary.get())));
    out.metadata_bytes=prefill_owner_sum(out.metadata_bytes,page(packed.metadata_bytes));
    out.shared_hc_native_bytes=one.shared_hc_native_bytes;
    out.shared_hc_host_bytes=one.shared_hc_host_bytes;
    out.shared_hc_metadata_bytes=one.shared_hc_metadata_bytes;
    out.kernel_scratch=one.kernel_scratch;
    {
        const auto &p=packed.kernel_scratch;
        out.kernel_scratch.transient_charge=std::max(out.kernel_scratch.transient_charge,p.transient_charge);
        out.kernel_scratch.retained_charge=std::max(out.kernel_scratch.retained_charge,p.retained_charge);
        out.kernel_scratch.largest_request=std::max(out.kernel_scratch.largest_request,p.largest_request);
        out.kernel_scratch.complete=out.kernel_scratch.complete&&p.complete;
        out.kernel_scratch.total_charge=prefill_owner_sum(out.kernel_scratch.transient_charge,
                                                        out.kernel_scratch.retained_charge);
        out.complete=out.kernel_scratch.complete;
        if(!out.complete)out.reason="incomplete cohort kernel scratch receipt";
        if(request.diagnostic_endpoints_only){out.complete=false;out.reason="endpoint diagnostic is not a complete family admission proof";}
    }
    return out;
}

class Ds4PrefillIntervalGuard {
    const Ds4PrefillAllocationCheck *previous=nullptr;
    size_t previous_chunk=0;
    Ds4PrefillAllocationCheck check;
    const DeepSeek4PrefillOwnerInterval *interval=nullptr;
    const DeepSeek4PrefillOwnerPlan *plan=nullptr;
    ggml_backend_buffer_type_t buft=nullptr;
    ggml_backend_t backend=nullptr;
    const DeepSeek4Weights *weights=nullptr;
    std::vector<ggml_tensor*> owners;
    int hc_dim=0;
    size_t main_cap=0,pre_cap=0,post_cap=0,engram_cap=0;
    std::vector<ggml_tensor*> bindings(ggml_cgraph *graph,bool borrow)const{
        auto result=owners;
        // Mirrors can be lazily published after this layer scope begins.
        if(auto shared=std::atomic_load(&weights->shared_hc_mirrors)){
            std::lock_guard<std::mutex> lock(shared->mutex);
            if(auto i=shared->device.find(backend);i!=shared->device.end())
                for(auto*t=ggml_get_first_tensor(i->second->ctx);t;t=ggml_get_next_tensor(i->second->ctx,t))result.push_back(t);
        }
        if(borrow){
            std::vector<ggml_tensor*> pending;
            for(int i=0;i<ggml_graph_n_nodes(graph);++i)pending.push_back(ggml_graph_node(graph,i));
            std::unordered_map<ggml_tensor*,bool> seen;
            for(size_t i=0;i<pending.size();++i){auto*t=pending[i];if(!seen.emplace(t,true).second)continue;
                if(t->op==GGML_OP_NONE && t->ne[0]==hc_dim && t->ne[1]==interval->rows)result.push_back(t);
                for(auto*src:t->src)if(src)pending.push_back(src);
            }
        }
        return result;
    }
    bool matches(ggml_cgraph *graph,const DeepSeek4PrefillPhaseEstimate &phase,bool borrow)const{
        return phase.topology_identity_complete && deepseek4_prefill_topology_identity(graph,buft,
            plan->interval_identity.allocator_max_chunk_bytes,bindings(graph,borrow))==phase.topology_identity;
    }
public:
    Ds4PrefillIntervalGuard(ggml_backend_t backend,const DeepSeek4Weights&w,
            DeepSeek4Cache&cache,int layer,int position,int rows){
        const auto*band=cache.layer_major_band;
        if(!band || !band->interval_receipt)return;
        plan=band->interval_receipt.get();this->backend=backend;weights=&w;buft=ggml_backend_get_default_buffer_type(backend);hc_dim=w.n_embd*w.n_hc;
        if(!plan->concrete_interval || sequence_quality_allocation ||
           plan->allocator_alignment!=ggml_backend_buft_get_alignment(buft) ||
           plan->interval_identity.allocator_max_chunk_bytes!=deepseek4_serial_prefill_arena_chunk_bytes())
            throw std::logic_error("concrete prefill allocator receipt changed");
        for(const auto &candidate:plan->intervals)
            if(candidate.layer==layer && candidate.first==position && candidate.rows==rows &&
               candidate.chunk_first==position-band->selection_first){interval=&candidate;break;}
        if(!interval)throw std::logic_error("concrete prefill interval changed");
        const auto add_context=[&](ggml_context*ctx){if(ctx)for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t))owners.push_back(t);};
        for(auto*ctx:{w.ctx,w.routing_ctx,w.static_norm_ctx,w.adaptive_ctx,cache.ctx})add_context(ctx);
        if(band->tentative_layer_journal){
            owners.push_back(band->tentative_layer_journal);
            if(band->tentative_layer_journal->view_src)owners.push_back(band->tentative_layer_journal->view_src);
        }
        if(cache.layer_range_cache && cache.layer_range_cache->index_selection.rows)
            owners.push_back(cache.layer_range_cache->index_selection.rows);
        for(const auto&l:w.layers)for(auto*t:{l.adaptive_expert_pointers,l.adaptive_expert_formats,l.adaptive_expert_usage})if(t)owners.push_back(t);
        if(auto shared=std::atomic_load(&w.shared_hc_mirrors)){
            std::lock_guard<std::mutex> lock(shared->mutex);
            if(auto i=shared->device.find(backend);i!=shared->device.end())add_context(i->second->ctx);
        }
        for(const auto&chunk:plan->chunks){main_cap=std::max(main_cap,chunk.shared_attention_ffn_bytes);
            pre_cap=std::max(pre_cap,chunk.hc_pre_bytes);post_cap=std::max(post_cap,chunk.hc_post_bytes);
            engram_cap=std::max(engram_cap,chunk.engram_apply_bytes);}
        check=[this](ggml_gallocr_t arena,ggml_cgraph*graph){return allocate(arena,graph);};
        previous=ds4_interval_allocation_check;previous_chunk=ds4_interval_allocator_chunk;
        ds4_interval_allocation_check=&check;ds4_interval_allocator_chunk=plan->interval_identity.allocator_max_chunk_bytes;
    }
    ~Ds4PrefillIntervalGuard(){if(plan){ds4_interval_allocation_check=previous;ds4_interval_allocator_chunk=previous_chunk;}}
    bool allocate(ggml_gallocr_t arena,ggml_cgraph*graph)const{
        if(!plan)return quality_alloc_graph(arena,graph);
        const auto&p=interval->phases;size_t cap=0;
        if(matches(graph,p.attention,false)||matches(graph,p.ffn,false))cap=main_cap;
        else if(matches(graph,p.hc_pre,p.hc_pre_borrowed))cap=pre_cap;
        else if(matches(graph,p.hc_post,p.hc_post_borrowed))cap=post_cap;
        else {
            const auto key=[](const std::array<uint8_t,32>&value){static const char hex[]="0123456789abcdef";std::string text;for(auto b:value){text+=hex[b>>4];text+=hex[b&15];}return text;};
            throw std::logic_error("concrete prefill graph topology changed before allocation: actual="+
                key(deepseek4_prefill_topology_identity(graph,buft,plan->interval_identity.allocator_max_chunk_bytes,bindings(graph,false)))+
                " ffn="+key(p.ffn.topology_identity)+" attention="+key(p.attention.topology_identity)+
                " layer="+std::to_string(interval->layer)+" first="+std::to_string(interval->first)+" rows="+std::to_string(interval->rows));
        }
        return allocate_prefill_arena_checked(arena,buft,graph,plan->interval_identity.allocator_max_chunk_bytes,cap);
    }
    DeepSeek4EngramAllocationGuard engram()const{
        DeepSeek4EngramAllocationGuard guard;
        if(!plan)return guard;
        guard.cap=interval->phases.engram_share_arena?main_cap:engram_cap;
        guard.max_chunk_bytes=plan->interval_identity.allocator_max_chunk_bytes;
        guard.validate=[this](ggml_cgraph*graph,int first,int count){
            const auto actual=deepseek4_prefill_topology_identity(graph,buft,
                plan->interval_identity.allocator_max_chunk_bytes,bindings(graph,true));
            for(const auto&v:interval->phases.engram.topology_variants)
                if(v.first==first && v.count==count && v.identity==actual)return true;
            return false;
        };
        return guard;
    }
    bool active()const{return plan!=nullptr;}
};

static bool ds4_step_layer_range_impl(
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & w,
        DeepSeek4Cache & cache,
        std::vector<float> & hc_state,
        const float * embed,
        int n_tokens,
        int kv_start,
        int layer_begin,
        int layer_end,
        std::vector<float> * out_logits,
        const int32_t * token_ids,
        DeepSeek4StepTelemetry * telemetry,
        bool allow_decode_graph_reuse,
        Ds4VerifyHooks * verify_hooks,
        MoeHybridStorage * moe_hybrid,
        MoeExpertComputeRuntime * expert_runtime,
        MoeHybridRoutingStats * routing_stats,
        vision::ImageSpanView image_spans, AdaptivePrefillLayerBoundary *phase) {
    if (phase) {
        const auto *band = cache.layer_major_band;
        if (phase->state != AdaptivePrefillLayerBoundary::State::Empty ||
            !adaptive_prefill_boundary_layout_valid(*phase) ||
            !band || !band->tentative_layer_journal || band->kv_only_prefix ||
            !band->device_residual || !band->device_only_boundary || band->pipeline ||
            (!layer_begin && !band->device_initial_hc_valid) || !token_ids ||
            !band->preferred_version_lease || !band->tentative_epoch_valid ||
            phase->version_lease.get() != band->preferred_version_lease.get() ||
            phase->journal != band->tentative_layer_journal ||
            ggml_nelements(phase->journal) < 2*w.n_expert+int64_t(sizeof(ds41_sample_tail)/8) ||
            layer_begin != phase->layer || layer_end != layer_begin+1 ||
            n_tokens != phase->rows || kv_start != phase->position ||
            layer_begin < 0 || layer_end > w.n_layer || w.n_embd != 5120 || w.n_hc != 4 ||
            !w.hc_staggered_pre || w.moe_hybrid || cache.cluster_rt ||
            cache.prefill_mode != PrefillAttentionMode::Dense || out_logits || verify_hooks ||
            moe_hybrid || expert_runtime || routing_stats || image_spans.size ||
            !ds4_backend_is_hip(backend))
            throw std::invalid_argument("unsupported adaptive prefill prepare phase");
    }
    Ds4ModelWorkspaceScope model_workspace_scope(w,cache);
    const auto step_t0 = Ds4TimingClock::now();
    if(cache.layer_major_band&&cache.layer_major_band->tentative_layer_journal){
        const auto&band=*cache.layer_major_band;
        AdaptivePrefillProfile profile{w.hc_staggered_pre,cache.prefill_mode==PrefillAttentionMode::Dense,
            ds4_env_flag("LUCE_DS41_MONOLITHIC_LAYER_MAJOR"),ds4_env_flag("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC"),
            ds4_env_flag("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL"),bool(moe_hybrid),bool(cache.cluster_rt),false};
        if(const char*error=ds41_stager_profile_error(profile))throw std::runtime_error(error);
        if(!band.mandatory_bank||!band.mandatory_bank->ready_for_staging()||
            !band.mandatory_bank->snapshot().stager_generation)
            throw std::runtime_error("adaptive prefill requires complete physical workspace coverage and an active stager permit");
        if(!band.preferred_version_lease||!band.tentative_epoch_valid||layer_end!=layer_begin+1||n_tokens<=5||
            verify_hooks||band.pipeline||!band.device_only_boundary||out_logits||
            !band.pinned_hc_owner||!band.pinned_staggered_pre||!band.pinned_hc_split)
            throw std::runtime_error("adaptive prefill capture requires one fenced preferred-version layer slice");
    }
    // This band's HC graph slot may still hold an earlier band's pending
    // join: complete it before the slot's graphs are reused.
    if (cache.layer_major_band && cache.layer_major_band->pipeline) {
        const auto join_t0 = Ds4TimingClock::now();
        if (!ds4_pipeline_finish(cache.layer_major_band->pipeline->slots[cache.layer_major_band->graph_slot],
                                 backend)) {
            return false;
        }
        if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(join_t0, Ds4TimingClock::now());
    }

    bool image_batch = false;
    std::string image_error;
    if (!deepseek4_validate_image_batch(w, cache, moe_hybrid, token_ids,
            n_tokens, kv_start, image_spans, image_batch, image_error) ||
        (image_batch && ((!(cache.layer_major_band && cache.layer_major_band->tentative_layer_journal) &&
         (!embed || layer_begin != 0 || layer_end != w.n_layer)) ||
         verify_hooks || expert_runtime ||
         !vision::detail::hip_bias_workspace(backend) ||
         (moe_hybrid && moe_hybrid->cold_backend == backend)))) {
        std::fprintf(stderr, "[deepseek4] image prefill rejected before evaluation: %s\n",
                     image_error.empty() ? "unsupported execution path" : image_error.c_str());
        return false;
    }

    if (!deepseek4_cuda_hc_set_device(device)) {
        std::fprintf(stderr,
                     "[deepseek4] failed to select HC device %d for layer range [%d,%d)\n",
                     device, layer_begin, layer_end);
        return false;
    }

    // ── Partial layer-range forward with HC ─────────────────────────────
    const int n_embd = w.n_embd;
    const int n_hc = w.n_hc;
    const int hc_dim = n_hc * n_embd;
    const bool is_last_shard = (layer_end >= w.n_layer);
    // Expert-parallel cluster: the whole-model fused verify/decode graph
    // carries one in-graph all-reduce per MoE layer once the communicator is
    // attached; otherwise the per-layer loop below reduces host-side.
    const bool cluster_mode = cache.cluster_rt != nullptr;
    const bool cluster_fused_ok =
        !cluster_mode || ds4_cluster_fused_graph_available(cache.cluster_rt);
    const bool fused_hybrid_ready =
        moe_hybrid && !expert_runtime &&
        moe_hybrid->materialized_cold_experts &&
        moe_hybrid->cold_backend_kind == MoeHybridColdBackend::Gpu &&
        moe_hybrid->cold_backend && moe_hybrid->cold_backend != backend &&
        cluster_fused_ok;
    const bool wide_verify_candidate =
        n_tokens == DS4_Q5_VERIFY_TOKENS &&
        ds4_env_flag("LUCE_DS4_Q5_VERIFY");
    // With the staggered pre-mix the fused graph verifies token by token
    // (ds4_fused_attention_lanes), so no compressor boundary limits the width
    // of a verify batch (one that asks for every token's logits or argmax). A
    // prefill chunk that only captures DSpark features is not one: it takes
    // the batched prefill below.
    const bool verify_batch = verify_hooks &&
        (verify_hooks->all_logits_out || verify_hooks->argmax_out);
    const bool fused_verify_width_ok =
        n_tokens <= DS4_CONSERVATIVE_VERIFY_MAX_TOKENS || wide_verify_candidate ||
        (w.hc_staggered_pre && verify_batch);
    const bool fused_verify_candidate =
        (!moe_hybrid || fused_hybrid_ready) &&
        n_tokens >= 2 && fused_verify_width_ok && verify_hooks &&
        layer_begin == 0 && is_last_shard && out_logits &&
        ds4_backend_is_gpu(backend) && ds4_fused_verify_enabled();
    // Fused verify has many preconditions and declining any of them is
    // invisible: the request still decodes, still reports a healthy acceptance
    // rate, and only the throughput differs. Name the failed condition once so
    // a slow DSpark run can be attributed from the log instead of guessed at.
    // (No run has yet tripped this on gfx1151 — it is here so that the next
    // "spec decode is slow" report starts from evidence.)
    if (ds4_fused_verify_enabled() && !fused_verify_candidate &&
        n_tokens >= 2 && layer_begin == 0 && is_last_shard) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                "[deepseek4] LUCE_DS4_FUSED_VERIFY=1 but fused verify is "
                "inactive: n_tokens=%d (cap %d) verify_hooks=%d out_logits=%d "
                "backend_gpu=%d moe_hybrid=%d expert_runtime=%d "
                "materialized_cold=%d cold_backend_kind_gpu=%d "
                "cold_backend_distinct=%d; verify falls back to the dense "
                "full-expert path\n",
                n_tokens, GGML_CUDA_DS4_MIX_MMV_MAX_TOKENS,
                verify_hooks ? 1 : 0, out_logits ? 1 : 0,
                ds4_backend_is_gpu(backend) ? 1 : 0,
                moe_hybrid ? 1 : 0, expert_runtime ? 1 : 0,
                moe_hybrid && moe_hybrid->materialized_cold_experts ? 1 : 0,
                moe_hybrid && moe_hybrid->cold_backend_kind ==
                    MoeHybridColdBackend::Gpu ? 1 : 0,
                moe_hybrid && moe_hybrid->cold_backend &&
                    moe_hybrid->cold_backend != backend ? 1 : 0);
        }
    }
    // Mixed-owner (hybrid) batched prefill: host hyper-connections per token,
    // one attention graph and one routed-expert pass per layer for the batch.
    // Sparse prefill uses the indexer's top-k on ratio-4 layers; dense prefill
    // attends to every visible compressed row.
    const bool heterogeneous_batched_prefill =
        !fused_verify_candidate && moe_hybrid &&
        cache.prefill_mode != PrefillAttentionMode::Exact &&
        n_tokens > 4 && n_tokens <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS &&
        ((layer_begin == 0 && is_last_shard) || cache.layer_major_band) &&
        ds4_backend_is_gpu(backend);
    const bool layer_major_hooks_supported =
        !verify_hooks ||
        (!verify_hooks->all_logits_out && !verify_hooks->argmax_out &&
         !verify_hooks->prefer_argmax_only);
    // The standard layer-major pipeline owns an exact batched compressor.
    // Let it see the wide prompt before the generic boundary splitter turns
    // the request into ratio-sized (typically four-token) forwards. It also
    // owns DSpark feature capture, so the final capture window stays batched.
    const bool standard_layer_major_prefill =
        !w.moe_hybrid && cache.prefill_mode != PrefillAttentionMode::Exact &&
        n_tokens > 4 && n_tokens <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS &&
        layer_begin == 0 && is_last_shard &&
        ds4_backend_is_gpu(backend) && layer_major_hooks_supported;
    // Both layer-major paths execute layers serially and do not retain an
    // attention graph after each layer completes. Reuse one allocator across
    // the layers instead of keeping one large batch arena per layer. This is
    // especially important for long-context unified-memory systems, where
    // otherwise identical per-layer arenas can evict model pages.
    const bool monolithic_layer_band = !moe_hybrid && cache.layer_major_band &&
        ds4_env_flag("LUCE_DS41_MONOLITHIC_LAYER_MAJOR") &&
        cache.prefill_mode != PrefillAttentionMode::Exact && n_tokens > 4 &&
        n_tokens <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS && ds4_backend_is_gpu(backend);
    const bool shared_layer_major_prefill =
        heterogeneous_batched_prefill || standard_layer_major_prefill || monolithic_layer_band;
    // These graphs are rebuilt around an owner join on every layer, so tensor
    // metadata addresses can be recycled for different topologies.  Until
    // the full heterogeneous layer is captured as one stable scheduler graph,
    // eager execution prevents a prefill graph entry from being replayed by
    // the following decode/request.  The override is thread-local and scoped
    // to this forward call; decode graph replay is restored on every return.
    ScopedCudaGraphOverrides heterogeneous_prefill_eager_scope(
        heterogeneous_batched_prefill &&
        (image_batch || ds4_env_flag("LUCE_DS4_HYBRID_PREFILL_EAGER")));

    // V4.1 verification (staggered pre-mix): each layer's attention is one
    // graph that runs the single-token decode lane of every token in position
    // order (ds4_run_verify_attention), so the batch may span any number of
    // compressor boundaries; hyper-connections run per token as in decode,
    // and the FFN and output head run once for the whole batch (each routed
    // expert is read once per layer). All products are batch-invariant, so
    // every token matches single-token decode bit for bit.
    const bool decode_tokenwise_verify =
        w.hc_staggered_pre && n_tokens > 1 && verify_hooks &&
        verify_hooks->all_logits_out && allow_decode_graph_reuse &&
        layer_begin == 0 && is_last_shard && out_logits && !image_batch &&
        ds4_backend_is_gpu(backend);

    // A dynamic batch may be supplied by callers other than the DSpark
    // verifier. Split it whenever it spans a learned-compressor boundary:
    // each sub-forward then writes at most one window and, if present, its
    // boundary is the final token. This preserves the same pool/rotate order
    // as sequential execution while retaining safe batched prefixes.
    const bool exact_prefill_band =
        cache.prefill_mode == PrefillAttentionMode::Exact &&
        allow_decode_graph_reuse && !fused_verify_candidate;
    const int first_chunk = std::min(
        deepseek4_safe_compressor_batch_tokens(w, kv_start, n_tokens),
        exact_prefill_band ? 4 : n_tokens);
    const bool exact_multi_token_band =
        exact_prefill_band && n_tokens > 1 && n_tokens <= 4;
    ScopedCudaGraphOverrides verify_invariance_scope(
        /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
        /*skip_property_check=*/false, /*ds4_mix_mmv_max_tokens=*/0,
        /*mmvq_batch_invariant=*/decode_tokenwise_verify);
    ScopedCudaGraphOverrides exact_mmvq_scope(
        /*disable_graphs=*/false,
        /*mmvq_max_ncols=*/exact_multi_token_band ? 4 : 0);
    if (first_chunk > 0 && first_chunk < n_tokens &&
        !fused_verify_candidate && !heterogeneous_batched_prefill &&
        !standard_layer_major_prefill && !monolithic_layer_band && !decode_tokenwise_verify) {
        const int input_width = layer_begin == 0 ? n_embd : hc_dim;
        std::vector<float> hc_all;
        std::vector<float> shard_out_all;
        std::vector<float> capture_all;
        std::vector<float> logits_all;
        std::vector<float> last_out;
        hc_all.reserve((size_t) hc_dim * n_tokens);
        if (out_logits && !is_last_shard) {
            shard_out_all.reserve((size_t) hc_dim * n_tokens);
        }
        if (verify_hooks && verify_hooks->capture_out &&
            verify_hooks->capture_layer_ids) {
            capture_all.reserve((size_t) verify_hooks->capture_layer_ids->size() *
                                n_embd * n_tokens);
        }
        if (verify_hooks && verify_hooks->all_logits_out) {
            logits_all.reserve((size_t) w.n_vocab * n_tokens);
        }

        for (int off = 0; off < n_tokens;) {
            const int remaining = n_tokens - off;
            const int chunk = std::min(
                deepseek4_safe_compressor_batch_tokens(w, kv_start + off, remaining),
                exact_prefill_band ? 4 : remaining);
            std::vector<float> chunk_hc;
            std::vector<float> chunk_out;
            std::vector<float> chunk_capture;
            std::vector<float> chunk_logits;
            Ds4VerifyHooks chunk_hooks;
            Ds4VerifyHooks * chunk_hooks_ptr = nullptr;
            if (verify_hooks) {
                chunk_hooks.capture_layer_ids = verify_hooks->capture_layer_ids;
                chunk_hooks.capture_out = verify_hooks->capture_out ? &chunk_capture : nullptr;
                chunk_hooks.all_logits_out = verify_hooks->all_logits_out ? &chunk_logits : nullptr;
                chunk_hooks_ptr = &chunk_hooks;
            }
            if (!deepseek4_step_layer_range(
                    backend, device, w, cache, chunk_hc,
                    embed + (size_t) off * input_width,
                    chunk, kv_start + off, layer_begin, layer_end,
                    out_logits ? &chunk_out : nullptr,
                    token_ids ? token_ids + off : nullptr,
                    telemetry, allow_decode_graph_reuse, chunk_hooks_ptr,
                    moe_hybrid, expert_runtime, routing_stats, image_spans)) {
                return false;
            }
            hc_all.insert(hc_all.end(), chunk_hc.begin(), chunk_hc.end());
            if (out_logits) {
                if (is_last_shard) {
                    last_out = std::move(chunk_out);
                } else {
                    shard_out_all.insert(shard_out_all.end(),
                                         chunk_out.begin(), chunk_out.end());
                }
            }
            capture_all.insert(capture_all.end(),
                               chunk_capture.begin(), chunk_capture.end());
            logits_all.insert(logits_all.end(), chunk_logits.begin(), chunk_logits.end());
            off += chunk;
        }

        hc_state = std::move(hc_all);
        if (out_logits) {
            *out_logits = is_last_shard ? std::move(last_out) : std::move(shard_out_all);
        }
        if (verify_hooks && verify_hooks->capture_out) {
            *verify_hooks->capture_out = std::move(capture_all);
        }
        if (verify_hooks && verify_hooks->all_logits_out) {
            *verify_hooks->all_logits_out = std::move(logits_all);
        }
        return true;
    }

    // Emit only executable leaf ranges. The compressor-boundary wrapper above
    // recursively invokes this function, and marking both parent and children
    // would double-count the phase in external trace summaries.
    const InferencePhase roctx_phase = deepseek4_roctx_layer_phase(
        verify_hooks != nullptr, n_tokens,
        deepseek4_roctx_prefill_phase(
            prefill_attention_mode_name(cache.prefill_mode)));
    const DeepSeek4RoctxRange roctx_range(
        "ds4.layer_range",
        {roctx_phase, n_tokens, layer_begin, layer_end, device});

    // Initialize HC state.
    // First shard (layer_begin=0): embed is token embeddings [n_embd × n_tokens],
    //   replicate into n_hc streams.
    // Later shards: embed is full HC state [hc_dim × n_tokens] from previous
    //   shard — either hc_state's own buffer (local in-process handoff) or a
    //   separate buffer (IPC daemon). Detect the alias before any resize, which
    //   would invalidate embed.
    const size_t hc_state_elems = (size_t)hc_dim * (size_t)n_tokens;
    // A layer-major band past layer 0 with a device residual takes its input
    // from the device (or, without the device HC path, copies it down below).
    const bool band_device_input = cache.layer_major_band &&
        cache.layer_major_band->device_residual && (layer_begin > 0 ||
        cache.layer_major_band->device_initial_hc_valid);
    const bool lean_boundary = band_device_input && cache.layer_major_band->device_only_boundary;
    const bool embed_points_to_hc_state = embed != nullptr && embed == hc_state.data();
    if(lean_boundary)std::vector<float>().swap(hc_state);
    if (!lean_boundary && hc_state.size() != hc_state_elems) {
        if (embed_points_to_hc_state) {
            std::fprintf(stderr,
                         "[deepseek4] HC boundary state size mismatch for layer range [%d,%d): "
                         "have %zu want %zu\n",
                         layer_begin, layer_end, hc_state.size(), hc_state_elems);
            return false;
        }
        hc_state.resize(hc_state_elems);
    }
    if (layer_begin == 0 && !band_device_input) {
        // First shard: replicate embedding into all HC streams
        for (int t = 0; t < n_tokens; t++) {
            for (int h = 0; h < n_hc; h++) {
                memcpy(hc_state.data() + (size_t)t * hc_dim + (size_t)h * n_embd,
                       embed + (size_t)t * n_embd, (size_t)n_embd * sizeof(float));
            }
        }
    } else if (band_device_input) {
        // Filled from the band's device residual once the HC path is known.
    } else {
        // Later shard: embed contains full HC state from previous shard
        if (!embed) {
            std::fprintf(stderr, "[deepseek4] missing HC boundary state for layer range [%d,%d)\n",
                         layer_begin, layer_end);
            return false;
        }
        if (!embed_points_to_hc_state) {
            memcpy(hc_state.data(), embed, sizeof(float) * hc_state_elems);
        }
    }

    // Keep HC and graph runtime state per DeepSeek4Cache. This isolates model
    // and shard instances that may execute interleaved in the same process and
    // ties the cached resources to the owning cache's lifetime.
    if (!cache.layer_range_cache) {
        cache.layer_range_cache = new DeepSeek4LayerRangeCache();
    }
    DeepSeek4LayerRangeCache & layer_range_cache = *cache.layer_range_cache;
    // A layer-major pass steps through single layers of the full model: keep
    // the full-range runtime the prompt's other chunks and decode use.
    const DeepSeek4LayerMajorBand * layer_major_band = cache.layer_major_band;
    const bool kv_only_prefix=layer_major_band && layer_major_band->kv_only_prefix;
    if(kv_only_prefix && (!lean_boundary || moe_hybrid || verify_hooks || out_logits ||
       layer_end!=layer_begin+1 || !deepseek4_is_kv_source(w,layer_begin) ||
       w.compress_ratios[(size_t)layer_begin]!=1 || w.layers[(size_t)layer_begin].engram_q ||
       cache.cluster_rt || layer_major_band->pipeline)) {
        std::fprintf(stderr,"[deepseek4] invalid KV-only prefix contract\n");
        return false;
    }

    const int runtime_begin = layer_major_band ? 0 : layer_begin;
    const int runtime_end = layer_major_band ? w.n_layer : layer_end;
    const bool runtime_output = layer_major_band ? true : is_last_shard;
    if (!layer_range_cache.matches(w, backend, device, runtime_begin, runtime_end, runtime_output) &&
        !initialize_layer_range_cache(
            layer_range_cache, backend, device, w, runtime_begin, runtime_end, runtime_output)) {
        return false;
    }

    auto & hc_layer_weights_range = layer_range_cache.hc_layer_weights;
    auto & hc_output_weights_range = layer_range_cache.hc_output_weights;
    auto & hash_routing_tables_range = layer_range_cache.hash_routing_tables;
    auto & cached_attn_allocs = layer_range_cache.cached_attn_allocs;
    auto & cached_decode_attn_hc_pre_graphs = layer_range_cache.cached_decode_attn_hc_pre_graphs;
    auto & cached_decode_ffn_hc_pre_graphs = layer_range_cache.cached_decode_ffn_hc_pre_graphs;
    auto & cached_decode_hc_post_graph = layer_range_cache.cached_decode_hc_post_graph;
    auto & shared_prefill_attn_alloc = layer_range_cache.shared_prefill_attn_alloc;
    const bool serial_shared_arena = shared_layer_major_prefill && !moe_hybrid && n_tokens > 8 &&
        (!cache.layer_major_band || !cache.layer_major_band->pipeline) &&
        ds4_env_flag("LUCE_DS41_PREFILL_SHARED_ARENA");
    const bool serial_metadata_reuse = serial_shared_arena && !sequence_quality_allocation &&
        layer_major_band && layer_major_band->mandatory_bank &&
        layer_major_band->device_only_boundary && pinned_ggml_environment &&
        pinned_ggml_environment->backend == backend;
    const bool alt_graph_slot = cache.layer_major_band && cache.layer_major_band->graph_slot == 1;
    auto & prefill_hc_pre_graph = alt_graph_slot ? layer_range_cache.prefill_hc_pre_graph_alt
                                                 : layer_range_cache.prefill_hc_pre_graph;
    auto & prefill_hc_post_graph = alt_graph_slot ? layer_range_cache.prefill_hc_post_graph_alt
                                                  : layer_range_cache.prefill_hc_post_graph;
    auto & prefill_moe_hc_post_graph = alt_graph_slot ? layer_range_cache.prefill_moe_hc_post_graph_alt
                                                      : layer_range_cache.prefill_moe_hc_post_graph;
    auto & cached_decode_attn_graphs = layer_range_cache.cached_decode_attn_graphs;
    auto & cached_decode_ffn_graphs = layer_range_cache.cached_decode_ffn_graphs;
    auto & cached_decode_output_graph = layer_range_cache.cached_decode_output_graph;
    auto & cached_dynamic_output_alloc = layer_range_cache.cached_dynamic_output_alloc;
    auto & fused_decode_graph_cache = layer_range_cache.fused_decode_graph_cache;
    auto & decode_shared_inputs = layer_range_cache.decode_shared_inputs;

    // Tiny request prefixes comfortably coexist with the verifier's cached
    // q<=8 graphs. Evicting those graphs for every multi-token request turns
    // steady-state speculative decode back into a cold graph-build path. The
    // attention workspace starts its bulk growth regime at 512 tokens, so
    // reserve the destructive cleanup for those genuinely large prefills.
    constexpr int k_bulk_prefill_cleanup_tokens = 512;
    if (shared_layer_major_prefill && kv_start == 0 && layer_begin == 0 &&
        n_tokens >= k_bulk_prefill_cleanup_tokens) {
        ggml_backend_synchronize(backend);
        if (moe_hybrid && moe_hybrid->cold_backend &&
            moe_hybrid->cold_backend != backend) {
            ggml_backend_synchronize(moe_hybrid->cold_backend);
        }
        layer_range_cache.prepare_for_new_prefill();
        if (moe_hybrid) {
            // Speculative verification also owns per-layer q<=8 MoE graph
            // caches outside DeepSeek4LayerRangeCache. They can retain enough
            // primary VRAM to make the next 2K-token attention arena fail,
            // especially when the full cold verifier stack is duplicated.
            moe_hybrid->release_graph_caches();
            if (moe_hybrid->prefill_route_alloc) {
                quality_gallocr_free(moe_hybrid->prefill_route_alloc);
                moe_hybrid->prefill_route_alloc = nullptr;
            }
            if (moe_hybrid->prefill_hot_alloc) {
                quality_gallocr_free(moe_hybrid->prefill_hot_alloc);
                moe_hybrid->prefill_hot_alloc = nullptr;
            }
            if (moe_hybrid->prefill_cold_alloc) {
                quality_gallocr_free(moe_hybrid->prefill_cold_alloc);
                moe_hybrid->prefill_cold_alloc = nullptr;
            }
        }
        // Gallocr teardown does not return cached operator temporaries to
        // the driver. Retire backend captures/memos and trim free pool blocks
        // before allocating the new bulk-prefill scratch on either owner.
        if (ds4_image_capable(w)) {
            ggml_backend_cuda_trim_pool(backend);
            if (moe_hybrid && moe_hybrid->cold_backend &&
                moe_hybrid->cold_backend != backend) {
                ggml_backend_cuda_trim_pool(moe_hybrid->cold_backend);
            }
        }
        std::fprintf(stderr,
                     "[deepseek4] released prior decode/tail arenas before "
                     "new layer-major prefill\n");
    }
    Ds4PrefillIntervalGuard interval_guard(backend,w,cache,layer_begin,kv_start,n_tokens);
    Ds4PrefillPhaseBorrow phase_borrow(layer_major_band?layer_major_band->phase_workspace:nullptr,
        backend,w,cache,true);
    // Small (6..8-row) and other legacy paths allocate their own contexts.
    // Their metadata envelope is a maximum, not additive with a retained large
    // mapping. Retire the idle generation mapping before entering that path.
    if(layer_major_band && (layer_major_band->phase_workspace || layer_major_band->interval_receipt) && !serial_metadata_reuse){
        ds4_prefill_metadata_owner(cache).reset();
        if(layer_major_band && (layer_major_band->interval_receipt ||
                (layer_major_band->phase_workspace && w.admitted_prefill_cohort_phase_arena_bytes))){
            // Legacy small attention does not borrow main. Retire its old
            // physical backing before the independent small graph exists.
            ggml_backend_synchronize(backend);
            layer_range_cache.shared_prefill_attn_alloc.free();
        }
    }

    // Per-layer execution with CPU-side HC
    DeepSeek4LayerRangeScratch & scratch = layer_range_cache.scratch;
    const int n_expert_used = ds4_effective_expert_count(w);
    const char * lean_hc_override = std::getenv("LUCE_DS4_HYBRID_PREFILL_GPU_HC");
    const bool device_only_prefill = monolithic_layer_band && w.hc_staggered_pre &&
        !verify_hooks && ds4_env_flag("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC") &&
        (!lean_hc_override || ds4_env_flag("LUCE_DS4_HYBRID_PREFILL_GPU_HC")) &&
        ds4_env_flag("LUCE_DS41_DEVICE_ONLY_PREFILL");
    const bool hash_required=std::any_of(hash_routing_tables_range.begin(),hash_routing_tables_range.end(),
        [](const auto &table){return table.loaded;});
    scratch.ensure(w.ctx, n_tokens, n_embd, n_hc, n_expert_used, device_only_prefill,hash_required);
    const bool trace_prefill =
        heterogeneous_batched_prefill &&
        ds4_env_flag("LUCE_DS4_PREFILL_TRACE");
    if (trace_prefill) {
        std::fprintf(stderr,
                     "[deepseek4-prefill-trace] step begin pos=%d tokens=%d\n",
                     kv_start, n_tokens);
    }

    // Large full-model prefill batches use the device-resident layer-major
    // pipeline. DSpark verification remains on its exact q=2..4 path below.
    if (standard_layer_major_prefill) {
        const int prc = ds4_try_layer_major_prefill(
            fused_decode_graph_cache, backend, w, cache,
            hc_layer_weights_range, hc_output_weights_range,
            hash_routing_tables_range, scratch.hash_expert_ids, embed,
            n_tokens, kv_start, out_logits, token_ids, verify_hooks,
            telemetry, image_batch ? image_spans : vision::ImageSpanView{});
        if (prc < 0) return false;
        if (prc > 0) {
            if (telemetry) {
                telemetry->total_us += ds4_elapsed_us(
                    step_t0, Ds4TimingClock::now());
            }
            return true;
        }
    }
    // Only the two batched prefill paths know about image rows.
    if (image_batch && !heterogeneous_batched_prefill && !monolithic_layer_band) {
        std::fprintf(stderr, "[deepseek4] image prefill has no batched path for this configuration\n");
        return false;
    }

    // The batched verifier graph is also the only whole-model graph that can
    // currently own tensors on both GPU backends.  Reuse it for q=1 hybrid
    // decode so native AR does not fall back to 43 host-synchronized FFN
    // calls.  DSpark prefill also needs this q=1 path: feature-capture hooks
    // must not silently force it back to the numerically different per-layer
    // implementation, otherwise the first speculative seed can diverge from
    // native AR before the drafter has run at all.
    const bool fused_hybrid_decode =
        fused_hybrid_ready && n_tokens == 1 && allow_decode_graph_reuse &&
        ds4_env_flag("LUCE_DS4_FUSED_HYBRID_DECODE");
    // The verifier already models V4.1 staggered HC and shared caches.
    // Qualify its one-lane graph independently from the legacy fused decoder.
    const bool monolithic_verify_decode = !moe_hybrid && w.hc_staggered_pre &&
        n_tokens == 1 && allow_decode_graph_reuse &&
        ds4_env_flag("LUCE_DS41_VERIFY_GRAPH_DECODE");
    const bool fused_q1_decode = fused_hybrid_decode || monolithic_verify_decode;
    std::vector<int> fused_hybrid_decode_capture_ids;
    Ds4VerifyHooks fused_hybrid_decode_hooks;
    if (fused_q1_decode && !verify_hooks) {
        fused_hybrid_decode_hooks.capture_layer_ids =
            &fused_hybrid_decode_capture_ids;
    }
    Ds4VerifyHooks * fused_graph_hooks =
        (fused_q1_decode && !verify_hooks)
            ? &fused_hybrid_decode_hooks : verify_hooks;
    if ((!moe_hybrid || fused_hybrid_ready) &&
        ((n_tokens >= 2 && fused_verify_width_ok && verify_hooks) ||
         fused_q1_decode) &&
        layer_begin == 0 && is_last_shard &&
        out_logits && ds4_backend_is_gpu(backend) && ds4_fused_verify_enabled()) {
        const bool q1_feature_capture =
            n_tokens == 1 && verify_hooks && verify_hooks->capture_out;
        // q=1 target-feature capture walks many prompt-position shapes. Keep
        // it separate from q>=2 verification so prefill cannot evict the
        // expensive warm q=3/q=4 verifier working set.
        Ds4FusedVerifyCache & graph_cache = q1_feature_capture
            ? layer_range_cache.fused_capture_graph_cache
            : layer_range_cache.fused_verify_graph_cache;
#if defined(LUCE_BACKEND_HIP)
        auto adaptive_stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        if(w.adaptive_runtime){
            if(ds4_severe_pressure_cancel(w))return false;
            try{w.adaptive_runtime->before_graph(adaptive_stream,verify_hooks!=nullptr||n_tokens!=1,kv_start,verify_hooks!=nullptr&&n_tokens==1);}
            catch(const std::exception&error){std::fprintf(stderr,"[ds41-adaptive] publication failed: %s\n",error.what());return false;}
        }
#endif
        const int vrc = ds4_try_fused_verify_step(
            graph_cache, q1_feature_capture, fused_decode_graph_cache,
            backend, w, cache,
            hc_layer_weights_range, hc_output_weights_range, hash_routing_tables_range,
            scratch.hash_expert_ids, embed, n_tokens, kv_start, *out_logits, token_ids,
            fused_graph_hooks, telemetry, fused_hybrid_ready ? moe_hybrid : nullptr,
            routing_stats);
#if defined(LUCE_BACKEND_HIP)
        if(w.adaptive_runtime){
            try{
                w.adaptive_runtime->after_graph(adaptive_stream,vrc>0&&n_tokens==1,
                                                vrc>0?size_t(n_tokens):0);
                const auto stats=w.adaptive_runtime->stats();
                if(vrc>0&&n_tokens==1&&stats.steps%16==0){
                    const auto phases=w.adaptive_runtime->phase_timings();
                    using PT=luce::common::PinnedExpertTiming;
                    std::fprintf(stderr,"[ds41-maintenance] {\"steps\":%llu,\"samples_offered\":%llu,\"samples_dropped\":%llu,\"idle_evaluated\":%llu,\"compact_published\":%llu,\"failed\":%s}\n",
                        (unsigned long long)stats.steps,(unsigned long long)stats.samples_offered,(unsigned long long)stats.samples_dropped,
                        (unsigned long long)stats.idle_evaluated,(unsigned long long)stats.compact_published,stats.maintenance_failed?"true":"false");
                    std::fprintf(stderr,"[ds41-adaptive-phases] {\"steps\":%llu,\"collect_ms\":%.3f,\"pressure_ms\":%.3f,\"journal_ms\":%.3f,\"policy_ms\":%.3f,\"publication_ms\":%.3f,\"after_ms\":%.3f,\"wanted\":%zu,\"capacity_deferrals\":%llu,\"allocations\":%llu,\"frees\":%llu,\"allocation_ms\":%.3f,\"lock_ms\":%.3f,\"fill_ms\":%.3f,\"unlock_ms\":%.3f,\"free_ms\":%.3f}\n",
                        (unsigned long long)stats.steps,phases.collect_ns/1e6,phases.pressure_ns/1e6,phases.journal_ns/1e6,phases.policy_ns/1e6,phases.publish_ns/1e6,phases.after_ns/1e6,phases.wanted,(unsigned long long)stats.capacity_deferrals,
                        (unsigned long long)PT::allocations.load(),(unsigned long long)PT::frees.load(),PT::allocation_ns.load()/1e6,PT::lock_ns.load()/1e6,PT::fill_ns.load()/1e6,PT::unlock_ns.load()/1e6,PT::free_ns.load()/1e6);
                }
                if(vrc>0&&n_tokens==1&&stats.steps%16==0)std::fprintf(stderr,
                    "[ds41-adaptive-stats] {\"steps\":%llu,\"published\":%llu,\"demoted\":%llu,\"load_failures\":%llu,\"loaded_bytes\":%llu,\"published_bytes\":%llu,\"reclaimed_bytes\":%llu,\"worker_tid\":%llu,\"owner_tid\":%llu,\"queued\":%zu,\"ready\":%zu,\"retired\":%zu,\"hot_bytes\":%zu,\"hot_versions\":%zu,\"routed_total\":%llu,\"routed_hot\":%llu,\"window_routes\":%llu,\"window_hot\":%llu}\n",
                    (unsigned long long)stats.steps,(unsigned long long)stats.published,(unsigned long long)stats.demoted,
                    (unsigned long long)stats.load_failures,(unsigned long long)stats.loaded_bytes,(unsigned long long)stats.published_bytes,(unsigned long long)stats.reclaimed_bytes,(unsigned long long)stats.worker_tid,(unsigned long long)stats.owner_tid,
                    stats.queued,stats.ready,stats.retired,stats.hot_bytes,stats.hot_versions,
                    (unsigned long long)stats.routed_total,(unsigned long long)stats.hot_total,(unsigned long long)stats.window_routes,(unsigned long long)stats.window_hot);
            }catch(const std::exception&error){std::fprintf(stderr,"[ds41-adaptive] completion failed: %s\n",error.what());return false;}
        }
#endif
        if (cluster_mode && !cache.cluster_rt->node_error.empty()) {
            std::fprintf(stderr, "[deepseek4-cluster] in-graph collective failed: %s\n",
                         cache.cluster_rt->node_error.c_str());
            cache.cluster_rt->node_error.clear();
            return false;
        }
        if (vrc < 0) return false;
        if (monolithic_verify_decode && vrc == 0) {
            std::fprintf(stderr, "[ds41-verify-q1] requested graph unavailable\n");
            return false;
        }
        if (vrc > 0) {
            if (monolithic_verify_decode) {
                static bool logged = false;
                if (!logged) {
                    std::fprintf(stderr, "[ds41-verify-q1] whole-model verifier graph active\n");
                    logged = true;
                }
            }
            const int np = kv_start + n_tokens;
            for (int il = layer_begin; il < layer_end; ++il) {
                ds4_advance_comp_counters(w, cache, il, np);
            }
            cache.cur_pos = np;
            if (telemetry) telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
            return true;
        }
        // The generic dynamic graph cannot safely span a learned-compressor
        // boundary. A fused candidate deliberately bypassed the splitter
        // above because the fused graph models that boundary explicitly. If
        // graph construction was unavailable, fail closed instead of running
        // an unsafe dynamic batch or silently degrading into q=3 + q=1.
        if ((first_chunk > 0 && first_chunk < n_tokens) ||
            n_tokens > DS4_CONSERVATIVE_VERIFY_MAX_TOKENS) {
            std::fprintf(stderr,
                         "[ds4-fused-verify] safe graph unavailable for q=%d\n",
                         n_tokens);
            return false;
        }
    }
    std::vector<float> fused_debug_logits;
    if (!moe_hybrid && n_tokens == 1 && allow_decode_graph_reuse && layer_begin == 0 && is_last_shard &&
        !(verify_hooks && verify_hooks->capture_layer_ids &&
          verify_hooks->capture_out) &&
        out_logits && ds4_backend_is_gpu(backend) &&
        ds4_fused_decode_enabled(w)) {
        const int rc = ds4_try_fused_decode_step(
            fused_decode_graph_cache, backend, w, cache, hc_layer_weights_range,
            hc_output_weights_range, hash_routing_tables_range, scratch.hash_expert_ids,
            embed, kv_start, *out_logits, token_ids, telemetry);
        if (rc < 0) return false;
        if (rc > 0) {
            const int np = kv_start + 1;
            for (int il = layer_begin; il < layer_end; ++il) {
                const uint32_t ratio = w.compress_ratios[il];
                if (ratio <= 0 || (np % (int) ratio) != 0) continue;
                ds4_advance_comp_counters(w, cache, il, np);
            }
            cache.cur_pos = np;
            if (telemetry) telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
            return true;
        }
    }
    std::vector<float> & cur = scratch.cur;
    std::vector<float> & ffn_working = scratch.ffn_working;
    std::vector<float> & hc_post = scratch.hc_post;
    std::vector<float> & hc_comb = scratch.hc_comb;
    std::vector<float> & next_hc = scratch.next_hc;
    std::vector<float> & attn_out_host = scratch.attn_out_host;
    std::vector<float> & ffn_out_host = scratch.ffn_out_host;
    std::vector<int32_t> & hash_expert_ids_host = scratch.hash_expert_ids;
    // Verification hooks need per-position captures and logits. The cached
    // single-token decode graphs only expose the final decode outputs, so
    // honor the caller's request to take the dynamic path for verification.
    const bool reuse_decode_graphs = n_tokens == 1 && allow_decode_graph_reuse;
    Ds4DecodeSharedInputs * shared_inputs = nullptr;
    if (reuse_decode_graphs && ds4_backend_is_gpu(backend) &&
        decode_shared_inputs.ensure(w, backend)) {
        decode_shared_inputs.set_step(w, kv_start);
        shared_inputs = &decode_shared_inputs;
    }

    // Engram rows only for a range that holds an Engram layer (a layer-major
    // pass steps through the others too).
    bool range_has_engram = false;
    for (int il = layer_begin; il < layer_end && w.engram_runtime; ++il) {
        range_has_engram = range_has_engram || w.engram_runtime->layer_index(il) >= 0;
    }
    std::vector<float> engram_keys_local;
    std::vector<float> * band_engram_keys =
        layer_major_band ? layer_major_band->engram_keys : nullptr;
    const auto pinned_keys=layer_major_band?layer_major_band->pinned_engram_keys:DeepSeek4EngramKeyView{};
    const bool pinned_keys_hit=range_has_engram&&pinned_keys.data;
    if(pinned_keys_hit&&(!layer_major_band->pinned_engram_owner||cache.cluster_rt))return false;
    if(layer_major_band&&layer_major_band->mandatory_bank&&range_has_engram&&!pinned_keys_hit)
        throw std::runtime_error("admitted stager Engram keys must use its retained pinned view");
    if(pinned_keys_hit&&layer_end!=layer_begin+1)return false;
    if(pinned_keys_hit&&!pinned_keys.select(w.engram_runtime->layer_index(layer_begin),w.engram_runtime->n_layers(),size_t(n_tokens)*w.engram_runtime->key_floats()))return false;
    const bool band_keys_hit = pinned_keys_hit||(range_has_engram && band_engram_keys && !band_engram_keys->empty());
    const int stored_key_layer=pinned_keys_hit?pinned_keys.stored_layer:(layer_major_band?layer_major_band->engram_keys_layer:-1);
    if(stored_key_layer>=0 && (!band_keys_hit || cache.cluster_rt))return false;
    if (range_has_engram && !band_keys_hit) {
        if (!ds4_engram_read_keys(w, cache.engram_tokens, token_ids, kv_start, n_tokens,
                                  engram_keys_local, telemetry)) {
            return false;
        }
        if (band_engram_keys) *band_engram_keys = std::move(engram_keys_local);
    }
    std::vector<float> & engram_keys_mut =
        band_engram_keys && range_has_engram ? *band_engram_keys : engram_keys_local;
    // The band's keys hold every Engram layer's rows: one broadcast per band.
    uint8_t * keys_shared = band_engram_keys && range_has_engram && layer_major_band
        ? layer_major_band->engram_keys_shared : nullptr;
    if (cache.cluster_rt && range_has_engram && !(keys_shared && *keys_shared)) {
        // Engram tables live on rank 0: its rows replace every other rank's.
        const auto bcast_t0 = Ds4TimingClock::now();
        std::string bcast_err;
        if (!ds4_cluster_broadcast_host(*cache.cluster_rt, backend, engram_keys_mut.data(),
                                        engram_keys_mut.size(), &bcast_err)) {
            std::fprintf(stderr, "[deepseek4-cluster] Engram row broadcast failed: %s\n",
                         bcast_err.c_str());
            return false;
        }
        if (keys_shared) *keys_shared = 1;
        if (telemetry) telemetry->engram_read_us += ds4_elapsed_us(bcast_t0, Ds4TimingClock::now());
    }
    const std::vector<float> & engram_keys = engram_keys_mut;
    const DeepSeek4EngramKeyView engram_key_view=pinned_keys_hit?pinned_keys:DeepSeek4EngramKeyView{engram_keys.data(),engram_keys.size(),stored_key_layer};
    if (!layer_range_cache.index_selection.ensure(
            backend, w, layer_major_band ? layer_major_band->selection_columns : n_tokens)) {
        std::fprintf(stderr, "[deepseek4] index selection store allocation failed\n");
        return false;
    }
    if (layer_range_cache.index_selection_generation != layer_range_cache.index_selection.generation) {
        // Cached decode graphs view the store: rebuild them over the new one.
        for (auto & per_layer : cached_decode_attn_graphs) {
            for (auto & graph : per_layer) graph.free();
            per_layer.clear();
        }
        layer_range_cache.decode_attn_cache_bytes = 0;
        layer_range_cache.index_selection_generation = layer_range_cache.index_selection.generation;
    }

    bool backend_decode_hc_supported = true;
    for (int il = layer_begin; il < layer_end; ++il) {
        const DeepSeek4Layer & L = w.layers[(size_t)il];
        const HcLayerWeightsCpu & hc_lw = hc_layer_weights_range[(size_t)il];
        if (!hc_fn_device_ptr(hc_lw.attn, L.hc_attn_fn) ||
            !hc_fn_device_ptr(hc_lw.ffn, L.hc_ffn_fn)) {
            backend_decode_hc_supported = false;
            break;
        }
    }
    // The staggered pre-mix (see ds4_hc_collapse) carries the previous
    // sub-block's coefficients from layer 0 (host-side: [n_hc] per token).
    const bool staggered_pre = w.hc_staggered_pre;
    std::vector<float> * carried_pre = layer_major_band ? layer_major_band->staggered_pre : nullptr;
    float * pinned_pre=layer_major_band?layer_major_band->pinned_staggered_pre:nullptr;
    const size_t pre_count=size_t(n_tokens)*n_hc;
    if(layer_major_band&&layer_major_band->mandatory_bank&&staggered_pre&&!pinned_pre)
        throw std::runtime_error("admitted stager HC coefficients require pinned transport");
    if(pinned_pre&&(!layer_major_band->pinned_hc_owner||layer_major_band->pinned_staggered_pre_count!=pre_count||
        layer_major_band->pinned_hc_split_count<size_t(n_tokens)*n_hc*(n_hc+2)||!layer_major_band->pinned_hc_split))
        throw std::runtime_error("invalid pinned stager HC workspace");
    if (staggered_pre &&
        ((!carried_pre&&!pinned_pre && (layer_begin != 0 || layer_end != w.n_layer)) || n_hc > 4 ||
         (carried_pre && carried_pre->size() != (size_t) n_tokens * (size_t) n_hc))) {
        std::fprintf(stderr, "[deepseek4] staggered hyper-connections need the full layer range "
                     "or a layer-major pass (got %d..%d)\n", layer_begin, layer_end);
        return false;
    }
    std::vector<float> hc_prev_pre, hc_own_pre;
    if(staggered_pre&&pinned_pre){}
    else if (staggered_pre && carried_pre) {
        hc_prev_pre = *carried_pre;
    } else if (staggered_pre) {
        hc_prev_pre.assign((size_t) n_tokens * (size_t) n_hc, 0.0f);
        for (int t = 0; t < n_tokens; ++t) hc_prev_pre[(size_t) t * n_hc] = 1.0f;
    }
    float*pre_data=pinned_pre?pinned_pre:hc_prev_pre.data();
    const bool use_backend_decode_hc =
        reuse_decode_graphs &&
        ds4_backend_is_gpu(backend) &&
        backend_decode_hc_supported && !staggered_pre;
    const bool use_backend_decode_hc_direct = use_backend_decode_hc && ds4_backend_is_hip(backend);
    const bool use_backend_decode_hc_graph =
        use_backend_decode_hc && !use_backend_decode_hc_direct;
    // Batched prefill mixes the hyper-connections on the device: by default
    // with the staggered pre-mix (V4.1), opt-in for V4.
    // LUCE_DS4_HYBRID_PREFILL_GPU_HC=0|1 overrides.
    const char * prefill_gpu_hc_env = std::getenv("LUCE_DS4_HYBRID_PREFILL_GPU_HC");
    // The monolithic V4.1 fallback can reuse the same staggered HC graphs.
    // Keep this experimental until full-model numerical and memory checks pass;
    // it changes execution placement, not the HC equations or model weights.
    const bool monolithic_gpu_hc = (standard_layer_major_prefill || monolithic_layer_band) && staggered_pre &&
        ds4_env_flag("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC");
    const bool use_backend_prefill_hc =
        (heterogeneous_batched_prefill || monolithic_gpu_hc) &&
        (prefill_gpu_hc_env ? ds4_env_flag("LUCE_DS4_HYBRID_PREFILL_GPU_HC") : staggered_pre);
    if(stored_key_layer>=0 && (!use_backend_prefill_hc || !ds4_engram_on_device()))return false;
    if (phase && (!use_backend_prefill_hc || !staggered_pre || !pinned_pre))
        throw std::runtime_error("adaptive prepare cannot use CPU HC fallback");
    if(lean_boundary && !use_backend_prefill_hc) {
        std::fprintf(stderr,"[deepseek4] device-only boundary requires GPU HC\n");
        return false;
    }
    // The device pre graph takes the previous coefficients and hands its own
    // back ([pre | post | comb] split rows) for the next sub-block.
    const auto set_prev_hc_pre = [&](DeepSeek4PrefillHcPreGraph & g) {
        if (staggered_pre) {
            ggml_backend_tensor_set(g.prev_pre, pre_data, 0, sizeof(float) * pre_count);
        }
    };
    const auto take_own_hc_pre = [&](DeepSeek4PrefillHcPreGraph & g) {
        if (!staggered_pre) return;
        const int64_t mix_dim = g.split->ne[0];
        std::vector<float> split;
        float*split_data=nullptr;
        const size_t split_count=size_t(mix_dim)*n_tokens;
        if(pinned_pre){
            if(split_count>layer_major_band->pinned_hc_split_count)throw std::runtime_error("pinned HC split workspace exceeded");
            split_data=layer_major_band->pinned_hc_split;
        }else{split.resize(split_count);split_data=split.data();}
        ggml_backend_tensor_get(g.split, split_data, 0, sizeof(float) * split_count);
        for (int t = 0; t < n_tokens; ++t) {
            std::memcpy(pre_data + (size_t) t * n_hc, split_data + (size_t) t * mix_dim,
                        sizeof(float) * (size_t) n_hc);
        }
    };
    ggml_tensor * hc_state_backend = nullptr;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> hc_borrow_ctx(nullptr,&ggml_free);
    ggml_tensor * hc_borrow_source = nullptr;
    const bool borrow_hc_boundary = use_backend_prefill_hc && band_device_input &&
        monolithic_layer_band && !moe_hybrid && !cache.cluster_rt && !out_logits &&
        !cache.layer_major_band->pipeline && n_tokens >= 64 &&
        ds4_backend_is_hip(backend) && ds4_env_flag("LUCE_DS41_HC_POST_INPLACE") &&
        ds4_env_flag("LUCE_DS41_HC_POST_BORROW_BOUNDARY");
    if (borrow_hc_boundary) {
        const auto &band=*cache.layer_major_band;
        const auto *canonical=band.device_residual;
        if (canonical && canonical->type==GGML_TYPE_F32 && ggml_is_contiguous(canonical) &&
            canonical->ne[0]==hc_dim && canonical->ne[2]==1 && canonical->ne[3]==1 &&
            band.selection_first>=0 && band.selection_first<=canonical->ne[1] &&
            n_tokens<=canonical->ne[1]-band.selection_first) {
            hc_borrow_ctx.reset(ds4_band_view_ctx());
            if (hc_borrow_ctx) {
                auto *like=ggml_new_tensor_2d(hc_borrow_ctx.get(),GGML_TYPE_F32,hc_dim,n_tokens);
                hc_borrow_source=ds4_band_residual_view(hc_borrow_ctx.get(),band,like);
            }
        }
    }
    if (use_backend_prefill_hc) {
        // HCpre is rebuilt later in this call. Retire its old borrowed
        // consumers before HCpost can free/reuse a private parent arena
        // (including independent flags and small-tail fallback transitions).
        ds4_retire_hc_pre_borrowers(layer_range_cache);
        if (!ds4_fused_ensure_fn_mirrors(
                fused_decode_graph_cache, backend, w,
                hc_layer_weights_range, hc_output_weights_range) ||
            !build_prefill_hc_post_graph(
                prefill_hc_post_graph, backend, w, n_tokens,
                /*owner_join=*/false, /*cluster_rt=*/nullptr, hc_borrow_source) ||
            (moe_hybrid && !build_prefill_hc_post_graph(
                prefill_moe_hc_post_graph, backend, w, n_tokens,
                /*owner_join=*/true, cache.cluster_rt))) {
            std::fprintf(stderr,
                         "[deepseek4-prefill] batched GPU HC initialization failed\n");
            return false;
        }
        bool from_device = false;
        if (band_device_input) {
            ggml_context * vctx = ds4_band_view_ctx();
            ggml_tensor * src = vctx ? ds4_band_residual_view(
                vctx, *cache.layer_major_band, prefill_hc_post_graph.residual_hc) : nullptr;
            if (src) {
                if (src->buffer != prefill_hc_post_graph.residual_hc->buffer ||
                    src->data != prefill_hc_post_graph.residual_hc->data) {
                    ggml_backend_tensor_copy(src, prefill_hc_post_graph.residual_hc);
                }
                from_device = true;
            }
            if (vctx) quality_ggml_free(vctx);
            if (!from_device) {
                std::fprintf(stderr, "[deepseek4] band residual view mismatch layer %d\n", layer_begin);
                return false;
            }
        }
        if (!from_device) {
            ggml_backend_tensor_set(prefill_hc_post_graph.residual_hc,
                                    hc_state.data(), 0,
                                    sizeof(float) * hc_state.size());
        }
        hc_state_backend = prefill_hc_post_graph.residual_hc;
    } else if (use_backend_decode_hc_graph || use_backend_decode_hc_direct) {
        if (!cached_decode_hc_post_graph.valid() ||
            cached_decode_hc_post_graph.owner_ctx != w.ctx ||
            cached_decode_hc_post_graph.backend != backend) {
            if (!build_cached_decode_hc_post_graph(cached_decode_hc_post_graph, backend, w)) {
                return false;
            }
        }
        ggml_backend_tensor_set(cached_decode_hc_post_graph.residual_hc,
                                hc_state.data(), 0, sizeof(float) * hc_state.size());
        hc_state_backend = cached_decode_hc_post_graph.residual_hc;
    }
    if (band_device_input && !use_backend_prefill_hc) {
        if (!ds4_residual_rows_copy(cache.layer_major_band->device_residual,
                                    cache.layer_major_band->selection_first, n_tokens,
                                    hc_state.data(), /*to_device=*/false)) {
            return false;
        }
        if (hc_state_backend) {
            ggml_backend_tensor_set(hc_state_backend, hc_state.data(), 0, sizeof(float) * hc_state.size());
        }
    }
    const auto capture_requested = [&](int layer) {
        if (!verify_hooks || !verify_hooks->capture_layer_ids ||
            !verify_hooks->capture_out) {
            return false;
        }
        const std::vector<int> & ids = *verify_hooks->capture_layer_ids;
        return std::find(ids.begin(), ids.end(), layer) != ids.end();
    };
    const auto capture_hc_layer = [&](int layer, const float * state) {
        if (!state || !capture_requested(layer)) return;
        const std::vector<int> & ids = *verify_hooks->capture_layer_ids;
        std::vector<float> & capture = *verify_hooks->capture_out;
        if ((int) capture.size() != (int) ids.size() * n_embd * n_tokens) {
            capture.assign(
                (size_t) ids.size() * n_embd * n_tokens, 0.0f);
        }
        for (size_t ci = 0; ci < ids.size(); ++ci) {
            if (ids[ci] != layer) continue;
            for (int t = 0; t < n_tokens; ++t) {
                float * dst = capture.data() +
                    (size_t) t * ids.size() * n_embd + ci * n_embd;
                const float * hs = state + (size_t) t * hc_dim;
                for (int d = 0; d < n_embd; ++d) {
                    float sum = 0.0f;
                    for (int h = 0; h < n_hc; ++h) {
                        sum += hs[(size_t) h * n_embd + d];
                    }
                    dst[d] = sum / (float) n_hc;
                }
            }
        }
    };
    for (int il = layer_begin; il < layer_end; ++il) {
        // Cancel only between submitted subgraphs. Physical reclaim additionally
        // waits for the whole foreground lease and a background device fence.
        if(ds4_severe_pressure_cancel(w))return false;
        const DeepSeek4Layer & L = w.layers[(size_t)il];
        DeepSeek4LayerCache & lc = cache.layers[(size_t)il];
        DeepSeek4LayerCache & comp_lc = ds4_comp_cache(cache, w, il);
        const HcLayerWeightsCpu & hc_lw = hc_layer_weights_range[(size_t)il];
        const int ratio = (int)w.compress_ratios[il];
        bool hash_routed = false;
        bool ffn_deferred = false;
        Ds4PrefillPipeline * pipe = cache.layer_major_band
            ? cache.layer_major_band->pipeline : nullptr;
        const ggml_tensor * attn_in_backend = nullptr;
        const ggml_tensor * ffn_in_backend = nullptr;
        const ggml_tensor * attn_post_backend = nullptr;
        const ggml_tensor * attn_comb_backend = nullptr;
        const ggml_tensor * ffn_post_backend = nullptr;
        const ggml_tensor * ffn_comb_backend = nullptr;
        const ggml_tensor * attn_split_backend = nullptr;
        const ggml_tensor * ffn_split_backend = nullptr;
        if (trace_prefill) {
            std::fprintf(stderr,
                         "[deepseek4-prefill-trace] layer=%d attention begin\n",
                         il);
        }
        // The residual copies stay in host memory on the staggered pre-mix
        // paths, the only ones a model with Engram layers takes.
        bool engram_done_on_device = false;
        if (ds4_engram_on_device() && engram_key_view.count!=0 && use_backend_prefill_hc && hc_state_backend &&
            w.engram_runtime && w.engram_runtime->layer_index(il) >= 0) {
            if (hc_state_backend != prefill_hc_post_graph.residual_hc) {
                ggml_backend_tensor_copy(hc_state_backend, prefill_hc_post_graph.residual_hc);
                hc_state_backend = prefill_hc_post_graph.residual_hc;
            }
            ggml_gallocr_t engram_arena = nullptr;
            if (serial_shared_arena && prefill_hc_post_graph.inplace && layer_major_band &&
                layer_major_band->mandatory_bank && layer_major_band->device_only_boundary &&
                ds4_env_flag("LUCE_DS41_HC_POST_BORROW_BOUNDARY")) {
                // The qualified stager's canonical residual has an independent
                // owner. Never lend an arena to a graph whose surviving output
                // could be part of that same arena's old allocation epoch.
                const auto *canonical = layer_major_band ? layer_major_band->device_residual : nullptr;
                const auto *residual = prefill_hc_post_graph.residual_hc;
                if (!canonical || !layer_major_band->device_only_boundary ||
                    !layer_major_band->mandatory_bank || !prefill_hc_post_graph.borrowed_buffer ||
                    residual->buffer != canonical->buffer ||
                    residual->data != static_cast<const char *>(canonical->data) +
                        size_t(layer_major_band->selection_first) * canonical->nb[1]) {
                    std::fprintf(stderr, "[deepseek4] shared Engram arena requires independent canonical residual\n");
                    return false;
                }
                ggml_backend_synchronize(backend);
                layer_range_cache.invalidate_serial_prefill_borrowers();
                if (!shared_prefill_attn_alloc.valid()) {
                    shared_prefill_attn_alloc.alloc = ggml_gallocr_new_with_max_chunk_size(
                        ggml_backend_get_default_buffer_type(backend),
                        layer_major_band && layer_major_band->phase_workspace && w.admitted_prefill_cohort_phase_arena_bytes
                            ? SIZE_MAX/2 : ds41_serial_prefill_chunk_size());
                    shared_prefill_attn_alloc.owner_ctx = w.ctx;
                    shared_prefill_attn_alloc.backend = backend;
                }
                if (!shared_prefill_attn_alloc.alloc) return false;
                engram_arena = shared_prefill_attn_alloc.alloc;
            }
            auto interval_engram_guard=interval_guard.engram();
            if (!ds4_engram_apply_device(backend, w, il,
                                         engram_key_view, prefill_hc_post_graph.residual_hc,
                                         n_tokens, layer_range_cache.engram_apply, telemetry, engram_arena, image_spans, kv_start,
                                         interval_guard.active()?&interval_engram_guard:nullptr)) {
                return false;
            }
            if(engram_arena && layer_major_band && layer_major_band->phase_workspace)
                deepseek4_validate_prefill_phase_allocation(layer_major_band->phase_workspace,engram_arena);
            engram_done_on_device = true;
        }
        if(!engram_done_on_device&&pinned_keys_hit)return false;
        if (!engram_done_on_device && engram_key_view.count!=0 && use_backend_prefill_hc && hc_state_backend) {
            // Engram adds to the residual on the host: bring it over and back.
            ggml_backend_tensor_get(hc_state_backend, hc_state.data(), 0, sizeof(float) * hc_state.size());
        }
        if (!engram_done_on_device && engram_key_view.count!=0 &&
            ((hc_state_backend && !use_backend_prefill_hc) ||
             !ds4_engram_apply_host(backend, w, il, engram_keys, hc_state.data(), n_tokens,
                                    layer_range_cache.engram_apply, telemetry, image_spans, kv_start))) {
            if (hc_state_backend) {
                std::fprintf(stderr, "[deepseek4] engram needs the host hyper-connection path\n");
            }
            return false;
        }
        if (!engram_done_on_device && engram_key_view.count!=0 && use_backend_prefill_hc && hc_state_backend) {
            ggml_backend_tensor_set(prefill_hc_post_graph.residual_hc, hc_state.data(), 0,
                                    sizeof(float) * hc_state.size());
            hc_state_backend = prefill_hc_post_graph.residual_hc;
        }

        // ── HC pre (attention) ──────────────────────────────────────
        const auto hc_pre_attn_t0 = Ds4TimingClock::now();
        if (use_backend_prefill_hc) {
            const auto hc_pre_attn_build_t0 = Ds4TimingClock::now();
            if (!build_prefill_hc_pre_graph(
                    prefill_hc_pre_graph, backend, w,
                    fused_decode_graph_cache.fn_attn[(size_t)il],
                    L.hc_attn_base, hc_lw.attn.scale_data.data(),
                    il, /*ffn=*/false, n_tokens, staggered_pre,
                    ds4_env_flag("LUCE_DS41_HC_PRE_BORROW_INPUT") ? hc_state_backend : nullptr)) {
                std::fprintf(stderr,
                             "[deepseek4-prefill] batched HC-pre build failed "
                             "layer %d attn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(
                hc_pre_attn_build_t0, Ds4TimingClock::now());
            if (!prefill_hc_pre_graph.borrowed_input)
                ggml_backend_tensor_copy(hc_state_backend,
                                         prefill_hc_pre_graph.sg.inp_embed);
            set_prev_hc_pre(prefill_hc_pre_graph);
            const auto hc_pre_attn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(
                    backend, prefill_hc_pre_graph.sg.gf) !=
                GGML_STATUS_SUCCESS) {
                std::fprintf(stderr,
                             "[deepseek4-prefill] batched HC-pre compute failed "
                             "layer %d attn\n", il);
                return false;
            }
            take_own_hc_pre(prefill_hc_pre_graph);
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(
                hc_pre_attn_compute_t0, Ds4TimingClock::now());
            attn_in_backend = prefill_hc_pre_graph.sg.hidden_states;
            attn_split_backend = prefill_hc_pre_graph.split;
        } else if (use_backend_decode_hc_direct) {
            auto & cached = cached_decode_attn_hc_pre_graphs[(size_t)il];
            if (!cached.valid() ||
                cached.owner_ctx != w.ctx ||
                cached.backend != backend ||
                cached.layer_idx != il ||
                cached.ffn) {
                const auto hc_pre_attn_build_t0 = Ds4TimingClock::now();
                if (!build_cached_decode_hc_pre_graph(cached, backend, w, L, hc_lw.attn.scale_data.data(), il, false)) {
                    std::fprintf(stderr, "[deepseek4] cached hc-pre graph alloc failed layer %d attn\n", il);
                    return false;
                }
                if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(hc_pre_attn_build_t0, Ds4TimingClock::now());
            }
            const auto hc_pre_attn_compute_t0 = Ds4TimingClock::now();
            if (!ds4_try_gpu_hc_pre_device(cached.sg.hidden_states,
                                           cached.post,
                                           cached.comb,
                                           backend,
                                           il,
                                           false,
                                           hc_state_backend,
                                           L.hc_attn_fn,
                                           hc_fn_device_ptr(hc_lw.attn, L.hc_attn_fn),
                                           L.hc_attn_scale,
                                           L.hc_attn_base,
                                           hc_lw.attn.scale_data.data(),
                                           hc_lw.attn.base_data.data(),
                                           n_embd,
                                           n_hc,
                                           w.n_hc_sinkhorn_iter,
                                           w.hc_eps)) {
                std::fprintf(stderr, "[deepseek4] direct hc-pre compute failed layer %d attn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(hc_pre_attn_compute_t0, Ds4TimingClock::now());
            attn_in_backend = cached.sg.hidden_states;
            attn_post_backend = cached.post;
            attn_comb_backend = cached.comb;
        } else if (use_backend_decode_hc_graph) {
            auto & cached = cached_decode_attn_hc_pre_graphs[(size_t)il];
            if (!cached.valid() ||
                cached.owner_ctx != w.ctx ||
                cached.backend != backend ||
                cached.layer_idx != il ||
                cached.ffn) {
                const auto hc_pre_attn_build_t0 = Ds4TimingClock::now();
                if (!build_cached_decode_hc_pre_graph(cached, backend, w, L, hc_lw.attn.scale_data.data(), il, false)) {
                    std::fprintf(stderr, "[deepseek4] cached hc-pre graph alloc failed layer %d attn\n", il);
                    return false;
                }
                if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(hc_pre_attn_build_t0, Ds4TimingClock::now());
            }
            const auto hc_pre_attn_input_t0 = Ds4TimingClock::now();
            ggml_backend_tensor_copy(hc_state_backend, cached.sg.inp_embed);
            if (telemetry) telemetry->hc_pre_input_us += ds4_elapsed_us(hc_pre_attn_input_t0, Ds4TimingClock::now());
            const auto hc_pre_attn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(backend, cached.sg.gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[deepseek4] cached hc-pre compute failed layer %d attn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(hc_pre_attn_compute_t0, Ds4TimingClock::now());
            attn_in_backend = cached.sg.hidden_states;
            attn_post_backend = cached.post;
            attn_comb_backend = cached.comb;
        } else {
            hc_pre_batch(cur, hc_post, hc_comb,
                         hc_state.data(), hc_lw.attn, L.hc_attn_fn,
                         n_tokens, n_embd, n_hc, w.n_hc_sinkhorn_iter, w.hc_eps,
                         staggered_pre ? &hc_own_pre : nullptr);
            if (staggered_pre) {
                for (int t = 0; t < n_tokens; ++t) {
                    ds4_hc_collapse(cur.data() + (size_t) t * n_embd,
                                     hc_state.data() + (size_t) t * hc_dim,
                                     pre_data + (size_t) t * n_hc, n_embd, n_hc);
                }
                if(pinned_pre)throw std::runtime_error("pinned stager cannot use CPU HC fallback");
                if(pinned_pre)std::copy(hc_own_pre.begin(),hc_own_pre.end(),pinned_pre);
                else {hc_prev_pre.swap(hc_own_pre);pre_data=hc_prev_pre.data();}
            }
        }
        if (telemetry) telemetry->hc_pre_attn_us += ds4_elapsed_us(hc_pre_attn_t0, Ds4TimingClock::now());

        // ── Build & run attention graph ─────────────────────────────
        {
            const int token_pos = kv_start + n_tokens - 1;
            const bool reuse_decode_attn = reuse_decode_graphs;
            ggml_tensor * attn_out = nullptr;
            ggml_cgraph * gf = nullptr;
            ggml_context * ctx = nullptr;
            struct ContextRetirement {
                ggml_context *&context;
                bool active;
                ~ContextRetirement() { if (active && context) quality_ggml_free(context); }
            } context_retirement{ctx, serial_metadata_reuse};
            DeepSeek4CachedDecodeAttnGraph * cached_attn = nullptr;

            const bool exact_tokenwise_prefill =
                !reuse_decode_attn && !decode_tokenwise_verify && n_tokens > 1 &&
                cache.prefill_mode == PrefillAttentionMode::Exact;
            if (decode_tokenwise_verify) {
                if (!ds4_run_verify_attention(
                        backend, w, L, lc, comp_lc, il, cur.data(), n_tokens, kv_start,
                        attn_out_host, cached_attn_allocs[(size_t) il],
                        verify_hooks->window_rows, layer_range_cache.index_selection, telemetry)) {
                    return false;
                }
            } else if (exact_tokenwise_prefill) {
                const DeepSeek4AttentionImpl attention_impl =
                    cache.prefill_mode == PrefillAttentionMode::Sparse
                        ? DeepSeek4AttentionImpl::SparseFlash
                        : DeepSeek4AttentionImpl::Explicit;
                if (!ds4_run_exact_tokenwise_prefill_attention(
                        backend, w, L, lc, comp_lc, il, cur.data(), n_tokens, kv_start,
                        attention_impl, attn_out_host,
                        cached_attn_allocs[(size_t) il], layer_range_cache.index_selection,
                        telemetry)) {
                    return false;
                }
            } else if (reuse_decode_attn) {
                const int n_raw = std::min(kv_start + 1, w.n_swa);
                const bool stable_f16_decode = !moe_hybrid && w.hc_staggered_pre &&
                    w.shared_index_topk && ds4_env_flag("LUCE_DS41_DECODE_STABLE_F16");
                const int live_comp = (ratio > 0) ? ds4_comp_rows_used(comp_lc.comp_kv, ds4_committed_comp_rows(w, comp_lc.n_comp), ratio, token_pos) : 0;
                const int live_index_comp = comp_lc.index_comp_kv ? ds4_comp_rows_used(comp_lc.index_comp_kv, ds4_committed_comp_rows(w, comp_lc.n_index_comp), ratio, token_pos) : 0;
                const int n_comp_attn = stable_f16_decode && comp_lc.comp_kv
                    ? ds4_padded_comp_rows(live_comp, (int)comp_lc.comp_kv->ne[1]) : live_comp;
                const int n_index_comp = stable_f16_decode && comp_lc.index_comp_kv
                    ? ds4_padded_comp_rows(live_index_comp, (int)comp_lc.index_comp_kv->ne[1]) : live_index_comp;
                const bool attn_flush = ratio > 0 && (((token_pos + 1) % ratio) == 0);
                const bool index_flush = ratio == 4 && (((token_pos + 1) % ratio) == 0);
                auto & per_layer = cached_decode_attn_graphs[(size_t)il];
                auto it = std::find_if(per_layer.begin(), per_layer.end(),
                    [&](const DeepSeek4CachedDecodeAttnGraph & candidate) {
                        return candidate.valid() &&
                               candidate.owner_ctx == w.ctx &&
                               candidate.backend == backend &&
                               candidate.layer_idx == il &&
                               candidate.n_raw == n_raw &&
                               candidate.stable_f16_decode == stable_f16_decode &&
                               candidate.n_comp_attn == n_comp_attn &&
                               candidate.n_index_comp == n_index_comp &&
                               candidate.attn_flush == attn_flush &&
                               candidate.index_flush == index_flush;
                    });
                if (it == per_layer.end()) {
                    const bool reuse_arena = ds4_env_flag("LUCE_DS41_DECODE_REUSE_ARENA");
                    const bool recycle_slot = reuse_arena && !per_layer.empty();
                    if (recycle_slot) {
                        // This layer's preceding q=1 graph is finished. Retire
                        // its executable/metadata but retain bounded capacity.
                        ggml_backend_synchronize(backend);
                        layer_range_cache.decode_attn_cache_bytes -= std::min(
                            layer_range_cache.decode_attn_cache_bytes,
                            per_layer.back().device_bytes);
                    } else {
                        if (per_layer.size() >= 20) {
                            layer_range_cache.decode_attn_cache_bytes -= std::min(
                                layer_range_cache.decode_attn_cache_bytes,
                                per_layer.front().device_bytes);
                            per_layer.front().free();
                            per_layer.erase(per_layer.begin());
                        }
                        ds4_decode_attn_cache_trim(layer_range_cache,
                            std::max(layer_range_cache.decode_attn_cache_max_entry,
                                     per_layer.empty() ? (size_t)0 : per_layer.back().device_bytes), nullptr);
                        per_layer.emplace_back();
                    }
                    auto & candidate = per_layer.back();
                    const auto attn_build_t0 = Ds4TimingClock::now();
                    if (!build_cached_decode_attn_graph(candidate, backend, w, L, lc, comp_lc, il, kv_start,
                                                        n_raw, n_comp_attn, n_index_comp,
                                                        shared_inputs, &layer_range_cache.index_selection, reuse_arena, stable_f16_decode)) {
                        // Out of memory (tight primary GPU in split mode):
                        // the decode attention graphs accumulate one ~16 MiB
                        // entry per (layer, shape) as n_comp grows. Evict all
                        // reproducible decode/prefill caches and retry once
                        // before giving up.
                        std::fprintf(stderr,
                                     "[deepseek4] cached attn graph alloc failed layer %d; "
                                     "evicting decode caches and retrying\n", il);
                        ggml_backend_synchronize(backend);
                        for (auto & other : cached_decode_attn_graphs) {
                            for (auto & g : other) g.free();
                            other.clear();
                        }
                        layer_range_cache.decode_attn_cache_bytes = 0;
                        layer_range_cache.release_serial_prefill_arena();
                        for (auto & alloc : layer_range_cache.cached_attn_allocs) {
                            alloc.free();
                        }
                        layer_range_cache.fused_decode_graph_cache.evict_graphs();
                        layer_range_cache.fused_verify_graph_cache.destroy();
                        layer_range_cache.fused_capture_graph_cache.destroy();
                        per_layer.emplace_back();
                        auto & candidate2 = per_layer.back();
                        if (!build_cached_decode_attn_graph(
                                candidate2, backend, w, L, lc, comp_lc, il, kv_start,
                                n_raw, n_comp_attn, n_index_comp,
                                shared_inputs, &layer_range_cache.index_selection, reuse_arena, stable_f16_decode)) {
                            std::fprintf(stderr,
                                         "[deepseek4] cached attn graph alloc failed layer %d "
                                         "after eviction\n", il);
                            return false;
                        }
                        it = std::prev(per_layer.end());
                    } else {
                        it = std::prev(per_layer.end());
                    }
                    it->device_bytes = it->sg.alloc
                        ? ggml_gallocr_get_buffer_size(it->sg.alloc, 0) : 0;
                    layer_range_cache.decode_attn_cache_bytes += it->device_bytes;
                    layer_range_cache.decode_attn_cache_max_entry = std::max(
                        layer_range_cache.decode_attn_cache_max_entry, it->device_bytes);
                    // Stamp the new graph as most recently used, then trim with
                    // it excluded; it stays the back of its layer, re-fetch.
                    it->last_use = ++layer_range_cache.decode_attn_cache_tick;
                    ds4_decode_attn_cache_trim(layer_range_cache, 0, &per_layer);
                    it = std::prev(per_layer.end());
                    ++layer_range_cache.decode_attn_graph_builds;
                    if (ds4_env_flag("LUCE_DS41_DECODE_CACHE_STATS") &&
                        layer_range_cache.decode_attn_graph_builds % 128 == 1) {
                        size_t free_bytes = 0, total_bytes = 0;
                        ggml_backend_cuda_get_device_memory(device, &free_bytes, &total_bytes);
                        std::fprintf(stderr,
                            "[ds41-decode-cache] pos=%d layer=%d builds=%llu evictions=%llu "
                            "resident=%.1f MiB budget=%.1f MiB entry=%.1f MiB meta=%.3f MiB free=%.1f MiB\n",
                            kv_start, il,
                            (unsigned long long)layer_range_cache.decode_attn_graph_builds,
                            (unsigned long long)layer_range_cache.decode_attn_cache_evictions,
                            layer_range_cache.decode_attn_cache_bytes / 1048576.0,
                            layer_range_cache.decode_attn_cache_budget / 1048576.0,
                            it->device_bytes / 1048576.0,
                            ggml_used_mem(it->sg.ctx) / 1048576.0, free_bytes / 1048576.0);
                    }
                    if (telemetry) telemetry->attn_build_us += ds4_elapsed_us(attn_build_t0, Ds4TimingClock::now());
                }
                it->last_use = ++layer_range_cache.decode_attn_cache_tick;
                cached_attn = &*it;
                gf = cached_attn->sg.gf;
                attn_out = cached_attn->sg.hidden_states;

                if (stable_f16_decode) {
                    auto & mask = cached_attn->mask_values;
                    mask.assign((size_t)w.n_swa + n_comp_attn, 0.0f);
                    std::fill(mask.begin() + n_raw, mask.begin() + w.n_swa, -1.0e30f);
                    std::fill(mask.begin() + w.n_swa + live_comp, mask.end(), -1.0e30f);
                    ggml_backend_tensor_set(cached_attn->inputs.attn_row_mask,
                        mask.data(), 0, mask.size() * sizeof(float));
                }
                const int64_t raw_row = kv_start % w.n_swa;
                const int32_t rope_pos = kv_start;
                const int32_t neg_pos = -kv_start;
                if (attn_in_backend) {
                    ggml_backend_tensor_copy(attn_in_backend, cached_attn->sg.inp_embed);
                } else {
                    ggml_backend_tensor_set(cached_attn->sg.inp_embed, cur.data(), 0, sizeof(float) * cur.size());
                }
                if (!cached_attn->uses_shared_inputs) {
                ggml_backend_tensor_set(cached_attn->inputs.rope_pos, &rope_pos, 0, sizeof(rope_pos));
                ggml_backend_tensor_set(cached_attn->inputs.neg_pos, &neg_pos, 0, sizeof(neg_pos));
                ggml_backend_tensor_set(cached_attn->inputs.raw_kv_rows, &raw_row, 0, sizeof(raw_row));
                if (ratio > 0) {
                    const int pos_mod = token_pos % ratio;
                    const int32_t ape_row = pos_mod;
                    const int64_t state_row = (ratio == 4) ? (ratio + pos_mod) : pos_mod;
                    const int64_t comp_row = token_pos / ratio;
                    const int32_t comp_pos = token_pos + 1 - ratio;
                    const bool flush_boundary = ((token_pos + 1) % ratio) == 0;
                    ggml_backend_tensor_set(cached_attn->inputs.attn_ape_row, &ape_row, 0, sizeof(ape_row));
                    ggml_backend_tensor_set(cached_attn->inputs.attn_state_rows, &state_row, 0, sizeof(state_row));
                    if (flush_boundary) {
                        ggml_backend_tensor_set(cached_attn->inputs.attn_comp_rows, &comp_row, 0, sizeof(comp_row));
                        ggml_backend_tensor_set(cached_attn->inputs.attn_comp_pos, &comp_pos, 0, sizeof(comp_pos));
                    }
                }
                if (ratio == 4) {
                    const int pos_mod = token_pos % ratio;
                    const int32_t ape_row = pos_mod;
                    const int64_t state_row = ratio + pos_mod;
                    const int64_t comp_row = token_pos / ratio;
                    const int32_t comp_pos = token_pos + 1 - ratio;
                    const bool flush_boundary = ((token_pos + 1) % ratio) == 0;
                    ggml_backend_tensor_set(cached_attn->inputs.index_ape_row, &ape_row, 0, sizeof(ape_row));
                    ggml_backend_tensor_set(cached_attn->inputs.index_state_rows, &state_row, 0, sizeof(state_row));
                    if (flush_boundary) {
                        ggml_backend_tensor_set(cached_attn->inputs.index_comp_rows, &comp_row, 0, sizeof(comp_row));
                        ggml_backend_tensor_set(cached_attn->inputs.index_comp_pos, &comp_pos, 0, sizeof(comp_pos));
                    }
                }
                }
            } else {
                const auto attn_build_t0 = Ds4TimingClock::now();
                const size_t ctx_size = ds4_attn_step_meta_size(n_tokens);
                ggml_init_params params{};
                params.mem_size = ctx_size;
                params.mem_buffer = nullptr;
                params.no_alloc = true;
                ctx = serial_metadata_reuse
                    ? ds4_serial_metadata_context(ds4_prefill_metadata_owner(cache), backend, ctx_size)
                    : quality_ggml_init(params);
                if (!ctx) return false;

                ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
                ggml_set_input(inp);
                std::vector<DeepSeek4I32InputBinding> i32_inputs;
                std::vector<DeepSeek4I32ArrayBinding> i32_array_inputs;
                std::vector<DeepSeek4I64ArrayBinding> i64_array_inputs;
                std::vector<DeepSeek4F32ArrayBinding> f32_array_inputs;
                const size_t graph_size = ds4_attn_step_graph_size(n_tokens);
                gf = ggml_new_graph_custom(ctx, graph_size, false);

                const DeepSeek4AttentionImpl attention_impl =
                    cache.prefill_mode == PrefillAttentionMode::Sparse
                        ? DeepSeek4AttentionImpl::SparseFlash
                        : (heterogeneous_batched_prefill ||
                           ((standard_layer_major_prefill || monolithic_layer_band) && w.hc_staggered_pre &&
                            ds4_env_flag("LUCE_DS41_MONOLITHIC_PREFILL_FLASH")))
                            ? DeepSeek4AttentionImpl::DenseFlash
                            : DeepSeek4AttentionImpl::Explicit;
                ggml_tensor *store_view = nullptr;
                ggml_tensor *index_selection = nullptr;
                // Cluster head split in the uncached graphs
                // (prefill bands, short first decodes): each rank holds and
                // attends with its own output groups, and one all-reduce sums
                // the partials.
                Ds4ClusterRuntime * split_rt = cache.cluster_rt;
                const bool split_heads = split_rt && split_rt->size() > 1 &&
                    split_rt->attn_head_count > 0 && w.cluster_heads_local > 0;
                attn_out = ds4_define_prefill_attention(ctx, gf, inp, w, L, lc, comp_lc,
                    il, kv_start, n_tokens, attention_impl, layer_range_cache.index_selection,
                    layer_major_band ? layer_major_band->selection_first : 0,
                    store_view, index_selection, i32_inputs, i32_array_inputs,
                    i64_array_inputs, f32_array_inputs,
                    image_batch ? image_spans : vision::ImageSpanView{},
                    split_heads ? split_rt->attn_head_begin : 0,
                    split_heads ? split_rt->attn_head_count : 0);
                if (!attn_out) { quality_ggml_free(ctx); ctx = nullptr; return false; }
                if (split_heads) {
                    std::string scratch_err;
                    if (!split_rt->ensure_scratch(backend, (size_t) n_embd * (size_t) n_tokens,
                                                  &scratch_err)) {
                        std::fprintf(stderr, "[deepseek4-cluster] prefill attention scratch: %s\n",
                                     scratch_err.c_str());
                        quality_ggml_free(ctx); ctx = nullptr;
                        return false;
                    }
                    attn_out = ds4_cluster_allreduce_node(ctx, ggml_cont(ctx, attn_out), *split_rt, /*inplace=*/true);
                    if (!attn_out) { quality_ggml_free(ctx); ctx = nullptr; return false; }
                }
                ds4_finish_prefill_attention(ctx, gf, w, il, store_view,
                    index_selection, attn_out, kv_only_prefix);

                auto & attn_alloc = shared_layer_major_prefill
                    ? shared_prefill_attn_alloc
                    : cached_attn_allocs[(size_t)il];
                // LUCE_DS4_PREFILL_ARENA_CHUNK_MB: chunk size of the shared
                // prefill arena; 0 = a single chunk that only grows, so bands
                // never free and regrow it.
                const size_t shared_prefill_max_chunk = layer_major_band && layer_major_band->phase_workspace &&
                    w.admitted_prefill_cohort_phase_arena_bytes ? SIZE_MAX/2 : ds41_serial_prefill_chunk_size();
                const bool single_chunk_arena = shared_prefill_max_chunk == SIZE_MAX / 2;
                if (!attn_alloc.valid() || attn_alloc.owner_ctx != w.ctx || attn_alloc.backend != backend) {
                    attn_alloc.free();
                    attn_alloc.alloc = shared_layer_major_prefill
                        ? ggml_gallocr_new_with_max_chunk_size(
                              ggml_backend_get_default_buffer_type(backend),
                              shared_prefill_max_chunk)
                        : ds4_prefill_new_allocator(
                              ggml_backend_get_default_buffer_type(backend));
                    attn_alloc.owner_ctx = w.ctx;
                    attn_alloc.backend = backend;
                }
                const size_t attn_bytes_before =
                    shared_layer_major_prefill && attn_alloc.alloc
                        ? ggml_gallocr_get_buffer_size(attn_alloc.alloc, 0)
                        : 0;
                if (shared_layer_major_prefill && attn_alloc.alloc &&
                    !(single_chunk_arena && attn_bytes_before > 0)) {
                    ggml_gallocr_t sizing =
                        ggml_gallocr_new_with_max_chunk_size(
                            ggml_backend_get_default_buffer_type(backend),
                            shared_prefill_max_chunk);
                    size_t required_bytes = 0;
                    ggml_gallocr_reserve_n_size(
                        sizing, gf, nullptr, nullptr, &required_bytes);
                    quality_gallocr_free(sizing);

                    if (required_bytes > attn_bytes_before) {
                        size_t free_bytes = 0;
                        size_t total_bytes = 0;
                        ggml_backend_cuda_get_device_memory(
                            device, &free_bytes, &total_bytes);
                        (void) total_bytes;
                        // The route and hot-owner arenas belong to the
                        // preceding layer at this point. Aggregate HIP free
                        // memory can look sufficient while no individual
                        // chunk is large enough for the replacement attention
                        // arena, so retire these completed workspaces on every
                        // growth instead of relying solely on the byte count.
                        // They are recreated lazily by the FFN later in this
                        // layer and contain no persistent model state.
                        if (moe_hybrid &&
                            (moe_hybrid->prefill_route_alloc ||
                             moe_hybrid->prefill_hot_alloc)) {
                            ggml_backend_synchronize(backend);
                            if (moe_hybrid->cold_backend &&
                                moe_hybrid->cold_backend != backend) {
                                ggml_backend_synchronize(
                                    moe_hybrid->cold_backend);
                            }
                            ds4_free_route_and_hot_arenas(moe_hybrid);
                        }
                        // HIP may split a ~650 MiB gallocr reservation into
                        // several backend buffers. At tightly packed DS4
                        // placements the nominal free-byte check can pass
                        // while the largest follow-up chunk still fails due
                        // to fragmentation and layer-local owner workspaces.
                        // Evict those reproducible workspaces earlier so the
                        // final DSpark capture band has a contiguous cushion.
                        constexpr size_t growth_margin =
                            384u * 1024u * 1024u;
                        const size_t replaceable_bytes =
                            free_bytes + attn_bytes_before;
                        if (replaceable_bytes < required_bytes + growth_margin) {
                            // The shared arena is about to grow after decode
                            // graphs have occupied the remaining VRAM. Retire
                            // those reproducible caches before cudaMalloc: a
                            // failed allocator resize cannot safely be retried
                            // in place on every HIP runtime.
                            ggml_backend_synchronize(backend);
                            if (moe_hybrid && moe_hybrid->cold_backend &&
                                moe_hybrid->cold_backend != backend) {
                                ggml_backend_synchronize(
                                    moe_hybrid->cold_backend);
                            }
                            layer_range_cache.fused_verify_graph_cache.destroy();
                            layer_range_cache.fused_capture_graph_cache.destroy();
                            // q=1 decode slots are also reproducible, while
                            // their F16 HC mirrors are required by the active
                            // prefill and must remain resident.
                            layer_range_cache.fused_decode_graph_cache.evict_graphs();
                            // The previous layer's routing and hot-owner
                            // workspaces are also complete. On large chunks
                            // they can otherwise prevent the shared attention
                            // arena from growing by only a few dozen MiB.
                            ds4_free_route_and_hot_arenas(moe_hybrid);
                            size_t free_after_evict = 0;
                            ggml_backend_cuda_get_device_memory(
                                device, &free_after_evict, &total_bytes);
                            std::fprintf(stderr,
                                "[deepseek4] evicted fused decode graphs "
                                "before prefill scratch growth at pos=%d "
                                "layer=%d required=%.1f MiB current=%.1f MiB "
                                "free=%.1f->%.1f MiB\n",
                                kv_start, il,
                                required_bytes / (1024.0 * 1024.0),
                                attn_bytes_before / (1024.0 * 1024.0),
                                free_bytes / (1024.0 * 1024.0),
                                free_after_evict / (1024.0 * 1024.0));
                        }
                        // The current gallocr releases an old vbuffer before
                        // allocating its replacement. Recreating this allocator
                        // also resets its chunk plan and explicitly fences old
                        // graph readers before assigning the new graph's tensors.
                        if (attn_bytes_before > 0) {
                            ggml_backend_synchronize(backend);
                            attn_alloc.free();
                            attn_alloc.alloc =
                                ggml_gallocr_new_with_max_chunk_size(
                                    ggml_backend_get_default_buffer_type(
                                        backend),
                                    shared_prefill_max_chunk);
                            attn_alloc.owner_ctx = w.ctx;
                            attn_alloc.backend = backend;
                            std::fprintf(stderr,
                                "[deepseek4] released %.1f MiB shared "
                                "prefill scratch before %.1f MiB growth\n",
                                attn_bytes_before / (1024.0 * 1024.0),
                                required_bytes / (1024.0 * 1024.0));
                        }
                    }
                }
                bool attn_allocated = attn_alloc.alloc &&
                    ds4_prefill_alloc_graph(attn_alloc.alloc, gf);
                if (!attn_allocated && shared_layer_major_prefill && single_chunk_arena) {
                    ggml_backend_synchronize(backend);
                    if (moe_hybrid && moe_hybrid->cold_backend &&
                        moe_hybrid->cold_backend != backend) {
                        ggml_backend_synchronize(moe_hybrid->cold_backend);
                    }
                    ds4_retire_peer_graphs(backend, layer_major_band, il);
                    layer_range_cache.fused_verify_graph_cache.destroy();
                    layer_range_cache.fused_capture_graph_cache.destroy();
                    layer_range_cache.fused_decode_graph_cache.evict_graphs();
                    ds4_free_route_and_hot_arenas(moe_hybrid);
                    attn_alloc.free();
                    // A bank admission failure can come from cached physical
                    // kernel scratch, even when native allocation can spill to
                    // locked host memory. Return those completed owners before
                    // the single bounded retry. The context-level trim fences
                    // streams and destroys captured executables before freeing
                    // their temporary addresses; never trim inside pool.alloc.
                    auto retry_bank = layer_major_band ? layer_major_band->mandatory_bank : nullptr;
                    const auto bank_before = retry_bank ? retry_bank->snapshot() : MandatoryWorkspaceBank::Snapshot{};
                    ggml_cuda_scratch_stats scratch_before{}, scratch_after{};
                    const bool have_scratch = ggml_backend_cuda_get_scratch_stats(backend, &scratch_before);
                    const size_t physically_trimmed = ggml_backend_cuda_trim_pool(backend);
                    (void)ggml_backend_cuda_get_scratch_stats(backend, &scratch_after);
                    const auto bank_after = retry_bank ? retry_bank->snapshot() : MandatoryWorkspaceBank::Snapshot{};
                    std::fprintf(stderr,
                        "[deepseek4] prefill admission retry trim layer=%d physical_freed=%zu "
                        "bank_bound=%d bank_used=%zu->%zu bank_physical=%zu->%zu bank_capacity=%zu "
                        "scratch_valid=%d scratch_physical=%zu->%zu scratch_cached=%zu->%zu\n",
                        il, physically_trimmed, int(bool(retry_bank)), bank_before.used, bank_after.used,
                        bank_before.physical, bank_after.physical, bank_after.capacity, int(have_scratch),
                        scratch_before.physical, scratch_after.physical, scratch_before.cached, scratch_after.cached);
                    attn_alloc.alloc = ggml_gallocr_new_with_max_chunk_size(
                        ggml_backend_get_default_buffer_type(backend),
                        layer_major_band && layer_major_band->phase_workspace && w.admitted_prefill_cohort_phase_arena_bytes
                            ? SIZE_MAX/2 : kDs4PrefillArenaChunk);
                    attn_alloc.owner_ctx = w.ctx;
                    attn_alloc.backend = backend;
                    attn_allocated = attn_alloc.alloc &&
                        ds4_prefill_alloc_graph(attn_alloc.alloc, gf);
                    std::fprintf(stderr, "[deepseek4] single-chunk prefill arena could not grow at layer %d; "
                                 "retried with %zu MiB chunks: %s\n", il, kDs4PrefillArenaChunk >> 20,
                                 attn_allocated ? "ok" : "failed");
                }
                if (!attn_allocated) {
                    std::fprintf(stderr, "[deepseek4] attn graph alloc failed layer %d\n", il);
                    quality_ggml_free(ctx); ctx = nullptr;
                    return false;
                }
                if(layer_major_band && layer_major_band->phase_workspace)
                    deepseek4_validate_prefill_phase_allocation(layer_major_band->phase_workspace,attn_alloc.alloc);
                if (shared_layer_major_prefill) {
                    const size_t attn_bytes_after =
                        ggml_gallocr_get_buffer_size(attn_alloc.alloc, 0);
                    if (attn_bytes_after > attn_bytes_before) {
                        std::fprintf(stderr,
                            "[deepseek4] shared prefill scratch grew "
                            "%.1f->%.1f MiB across %d chunk(s)\n",
                            attn_bytes_before / (1024.0 * 1024.0),
                            attn_bytes_after / (1024.0 * 1024.0),
                            ggml_gallocr_get_buffer_n_chunks(
                                attn_alloc.alloc, 0));
                    }
                }
                if (telemetry) telemetry->attn_build_us += ds4_elapsed_us(attn_build_t0, Ds4TimingClock::now());
                if (attn_in_backend) {
                    ggml_backend_tensor_copy(attn_in_backend, inp);
                } else {
                    ggml_backend_tensor_set(inp, cur.data(), 0, sizeof(float) * cur.size());
                }
                for (const auto & b : i32_inputs)
                    if(!kv_only_prefix || b.tensor->data) ggml_backend_tensor_set(b.tensor, &b.value, 0, sizeof(b.value));
                for (const auto & b : i32_array_inputs)
                    if(!kv_only_prefix || b.tensor->data) ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int32_t) * b.values.size());
                for (const auto & b : i64_array_inputs)
                    if(!kv_only_prefix || b.tensor->data) ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(int64_t) * b.values.size());
                for (const auto & b : f32_array_inputs)
                    if(!kv_only_prefix || b.tensor->data) ggml_backend_tensor_set(b.tensor, b.values.data(), 0, sizeof(float) * b.values.size());
            }

            if (!exact_tokenwise_prefill && !decode_tokenwise_verify) {
            const auto attn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[deepseek4] attn compute failed layer %d\n", il);
                if (ctx) { quality_ggml_free(ctx); ctx = nullptr; }
                return false;
            }
            if (std::getenv("LUCE_DS41_FINAL_SELECTION_CAPTURE_DIR") &&
                deepseek4_is_index_source(w, il) && !kv_only_prefix) {
                auto *selected_carrier = layer_range_cache.index_selection.rows;
                // Store columns use canonical band-relative offsets; expose
                // only this graph's rows to the diagnostic planner.
                ggml_tensor capture_view{};
                if (selected_carrier) {
                    capture_view = *selected_carrier;
                    const int first = layer_major_band ? layer_major_band->selection_first : 0;
                    if (first < 0 || n_tokens <= 0 || selected_carrier->nb[1] == 0 || first > selected_carrier->ne[1] ||
                        n_tokens > selected_carrier->ne[1] - first ||
                        !selected_carrier->data || !selected_carrier->buffer ||
                        size_t(first + n_tokens - 1) > SIZE_MAX / selected_carrier->nb[1] ||
                        size_t(first + n_tokens - 1) * selected_carrier->nb[1] +
                            512 * sizeof(int32_t) > ggml_nbytes(selected_carrier))
                        throw std::runtime_error("selection capture carrier slice out of bounds");
                    const uintptr_t allocation = reinterpret_cast<uintptr_t>(
                        ggml_backend_buffer_get_base(selected_carrier->buffer));
                    const uintptr_t address = reinterpret_cast<uintptr_t>(selected_carrier->data);
                    const size_t allocation_bytes=ggml_backend_buffer_get_size(selected_carrier->buffer);
                    const size_t end=size_t(first+n_tokens-1)*selected_carrier->nb[1]+2048;
                    if(address<allocation || address-allocation>allocation_bytes ||
                       end>allocation_bytes-(address-allocation))
                        throw std::runtime_error("selection capture carrier owner out of bounds");
                    capture_view.data = static_cast<char *>(selected_carrier->data) +
                        size_t(first) * selected_carrier->nb[1];
                    capture_view.ne[1] = n_tokens;
                    // Backend get uses tensor data, no graph mutation/capture.
                    ds41_capture_final_selection(backend, &capture_view, &cache,
                        il, kv_start, n_tokens, w.compress_ratios[size_t(il)],
                        w.n_indexer_top_k, w.candidate_topk_blocks, phase ? phase->request_hash : 0);
                }
            }
#if defined(DS41_PREFILL_METADATA_OWNER_TEST)
            if(ds41_test_prefill_attention_observer)
                ds41_test_prefill_attention_observer(backend,gf,il,kv_start,n_tokens);
#endif
            if (const char * prefix = std::getenv("LUCE_DS41_INDEXER_STATE_PREFIX")) {
                if (il == 24 && n_tokens > 1) for (int ni = 0; ni < ggml_graph_n_nodes(gf); ++ni) {
                    ggml_tensor * tensor = ggml_graph_node(gf, ni);
                    if (std::strncmp(tensor->name, "ds41-index-", 11) != 0) continue;
                    const int axis = tensor->ne[2] > 1 ? 2 : 1;
                    const size_t stride = tensor->nb[axis];
                    const int rows = std::min<int64_t>(256, tensor->ne[axis]);
                    std::vector<uint8_t> bytes((size_t)rows * stride);
                    ggml_backend_tensor_get(tensor, bytes.data(),
                        (tensor->ne[axis] - rows) * stride, bytes.size());
                    const std::string path = std::string(prefix) + "-" + tensor->name + ".bin";
                    FILE * file = std::fopen(path.c_str(), "wbx");
                    if (!file) return false;
                    const bool written = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
                    const int closed = std::fclose(file);
                    if (!written || closed != 0) return false;
                    std::fprintf(stderr, "[ds41-index-dump] %s rows=%d stride=%zu type=%d\n",
                                 tensor->name, rows, stride, (int)tensor->type);
                }
            }
            if (telemetry) telemetry->attn_compute_us += ds4_elapsed_us(attn_compute_t0, Ds4TimingClock::now());
            if (trace_prefill) {
                std::fprintf(stderr,
                             "[deepseek4-prefill-trace] layer=%d attention compute=ok\n",
                             il);
            }
            if(kv_only_prefix) {
                ggml_backend_synchronize(backend);
                if(ctx) { quality_ggml_free(ctx); ctx = nullptr; }
                std::fprintf(stderr,"[ds41-kv-only] layer=%d pos=%d rows=%d\n",il,kv_start,n_tokens);
                // No consumer needs these residual/pre coefficients. Preserve
                // the original residual transport and common cache counters.
                continue;
            }
            if (use_backend_prefill_hc) {
                if (!attn_split_backend) {
                    std::fprintf(stderr,
                                 "[deepseek4-prefill] missing HC split layer %d attn\n",
                                 il);
                    if (ctx) { quality_ggml_free(ctx); ctx = nullptr; }
                    return false;
                }
                if (hc_state_backend != prefill_hc_post_graph.residual_hc) {
                    ggml_backend_tensor_copy(
                        hc_state_backend, prefill_hc_post_graph.residual_hc);
                }
                ggml_backend_tensor_copy(
                    attn_out, prefill_hc_post_graph.block_out);
                ggml_backend_tensor_copy(
                    const_cast<ggml_tensor *>(attn_split_backend),
                    prefill_hc_post_graph.split);
                const auto hc_post_attn_t0 = Ds4TimingClock::now();
                if (ggml_backend_graph_compute(
                        backend, prefill_hc_post_graph.sg.gf) !=
                    GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr,
                                 "[deepseek4-prefill] batched HC-post compute "
                                 "failed layer %d attn\n", il);
                    if (ctx) { quality_ggml_free(ctx); ctx = nullptr; }
                    return false;
                }
                hc_state_backend = prefill_hc_post_graph.inplace ? prefill_hc_post_graph.residual_hc : prefill_hc_post_graph.sg.hidden_states;
                if (telemetry) telemetry->hc_post_attn_us += ds4_elapsed_us(
                    hc_post_attn_t0, Ds4TimingClock::now());
            } else if (use_backend_decode_hc_graph || use_backend_decode_hc_direct) {
                if (hc_state_backend != cached_decode_hc_post_graph.residual_hc) {
                    ggml_backend_tensor_copy(hc_state_backend, cached_decode_hc_post_graph.residual_hc);
                }
                ggml_backend_tensor_copy(attn_out, cached_decode_hc_post_graph.block_out);
                ggml_backend_tensor_copy(attn_post_backend, cached_decode_hc_post_graph.post);
                ggml_backend_tensor_copy(attn_comb_backend, cached_decode_hc_post_graph.comb);
                const auto hc_post_attn_t0 = Ds4TimingClock::now();
                if (ggml_backend_graph_compute(backend, cached_decode_hc_post_graph.sg.gf) != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "[deepseek4] cached hc-post compute failed layer %d attn\n", il);
                    if (ctx) { quality_ggml_free(ctx); ctx = nullptr; }
                    return false;
                }
                hc_state_backend = cached_decode_hc_post_graph.sg.hidden_states;
                if (telemetry) telemetry->hc_post_attn_us += ds4_elapsed_us(hc_post_attn_t0, Ds4TimingClock::now());
            } else {
                const auto attn_read_t0 = Ds4TimingClock::now();
                ggml_backend_tensor_get(attn_out, attn_out_host.data(), 0, sizeof(float) * attn_out_host.size());
                if (telemetry) telemetry->attn_read_us += ds4_elapsed_us(attn_read_t0, Ds4TimingClock::now());
            }
            if (ctx) { quality_ggml_free(ctx); ctx = nullptr; }
            }

            // ── HC post (attention) ─────────────────────────────────
            if (!use_backend_prefill_hc &&
                !(use_backend_decode_hc_graph || use_backend_decode_hc_direct)) {
                const auto hc_post_attn_t0 = Ds4TimingClock::now();
                hc_post_batch(next_hc,
                              attn_out_host.data(),
                              hc_state.data(),
                              hc_post.data(),
                              hc_comb.data(),
                              n_tokens,
                              n_embd,
                              n_hc);
                std::memcpy(hc_state.data(), next_hc.data(), next_hc.size() * sizeof(float));
                if (telemetry) telemetry->hc_post_attn_us += ds4_elapsed_us(hc_post_attn_t0, Ds4TimingClock::now());
            }
        }

        // At long contexts the shared attention arena grows past the point
        // where it can coexist with the primary-owner expert workspace on a
        // tightly packed discrete GPU. The attention result has already been
        // copied into, and consumed by, the persistent HC-post graph above;
        // no attention tensor remains live for the FFN. Retire only these
        // large arenas here. The next layer recreates one after releasing the
        // preceding hot-owner workspace, keeping the normal <=12K fast path
        // allocation-free across layers.
        constexpr int k_long_context_attn_release_pos = 14336;
        constexpr size_t k_long_context_attn_release_bytes =
            384u * 1024u * 1024u;
        const bool monolithic_arena_handoff = shared_layer_major_prefill &&
            !moe_hybrid && n_tokens > 4096 &&
            ds4_env_flag("LUCE_DS41_PREFILL_ARENA_HANDOFF");
        if (!serial_shared_arena && !ds4_env_flag(
                "LUCE_DS4_DISABLE_LONG_CONTEXT_ARENA_HANDOFF") &&
            (monolithic_arena_handoff ||
             (heterogeneous_batched_prefill &&
              kv_start >= k_long_context_attn_release_pos)) &&
            shared_prefill_attn_alloc.alloc &&
            ggml_gallocr_get_buffer_size(
                shared_prefill_attn_alloc.alloc, 0) >=
                k_long_context_attn_release_bytes) {
            const size_t released_bytes = ggml_gallocr_get_buffer_size(
                shared_prefill_attn_alloc.alloc, 0);
            ggml_backend_synchronize(backend);
            shared_prefill_attn_alloc.free();
            static std::atomic<bool> logged_long_context_attn_release{false};
            if (!logged_long_context_attn_release.exchange(true)) {
                std::fprintf(stderr,
                    "[deepseek4] long-context attention/FFN arena handoff "
                    "active (released %.1f MiB)\n",
                    released_bytes / (1024.0 * 1024.0));
            }
        }

        // ── HC pre (FFN) ────────────────────────────────────────────
        const auto hc_pre_ffn_t0 = Ds4TimingClock::now();
        if (trace_prefill) {
            std::fprintf(stderr,
                         "[deepseek4-prefill-trace] layer=%d ffn begin\n",
                         il);
        }
        if (use_backend_prefill_hc) {
            const auto hc_pre_ffn_build_t0 = Ds4TimingClock::now();
            if (!build_prefill_hc_pre_graph(
                    prefill_hc_pre_graph, backend, w,
                    fused_decode_graph_cache.fn_ffn[(size_t)il],
                    L.hc_ffn_base, hc_lw.ffn.scale_data.data(),
                    il, /*ffn=*/true, n_tokens, staggered_pre,
                    ds4_env_flag("LUCE_DS41_HC_PRE_BORROW_INPUT") ? hc_state_backend : nullptr)) {
                std::fprintf(stderr,
                             "[deepseek4-prefill] batched HC-pre build failed "
                             "layer %d ffn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(
                hc_pre_ffn_build_t0, Ds4TimingClock::now());
            if (!prefill_hc_pre_graph.borrowed_input)
                ggml_backend_tensor_copy(hc_state_backend,
                                         prefill_hc_pre_graph.sg.inp_embed);
            set_prev_hc_pre(prefill_hc_pre_graph);
            const auto hc_pre_ffn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(
                    backend, prefill_hc_pre_graph.sg.gf) !=
                GGML_STATUS_SUCCESS) {
                std::fprintf(stderr,
                             "[deepseek4-prefill] batched HC-pre compute failed "
                             "layer %d ffn\n", il);
                return false;
            }
            take_own_hc_pre(prefill_hc_pre_graph);
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(
                hc_pre_ffn_compute_t0, Ds4TimingClock::now());
            ffn_in_backend = prefill_hc_pre_graph.sg.hidden_states;
            ffn_split_backend = prefill_hc_pre_graph.split;
        } else if (use_backend_decode_hc_direct) {
            auto & cached = cached_decode_ffn_hc_pre_graphs[(size_t)il];
            if (!cached.valid() ||
                cached.owner_ctx != w.ctx ||
                cached.backend != backend ||
                cached.layer_idx != il ||
                !cached.ffn) {
                const auto hc_pre_ffn_build_t0 = Ds4TimingClock::now();
                if (!build_cached_decode_hc_pre_graph(cached, backend, w, L, hc_lw.ffn.scale_data.data(), il, true)) {
                    std::fprintf(stderr, "[deepseek4] cached hc-pre graph alloc failed layer %d ffn\n", il);
                    return false;
                }
                if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(hc_pre_ffn_build_t0, Ds4TimingClock::now());
            }
            const auto hc_pre_ffn_compute_t0 = Ds4TimingClock::now();
            if (!ds4_try_gpu_hc_pre_device(cached.sg.hidden_states,
                                           cached.post,
                                           cached.comb,
                                           backend,
                                           il,
                                           true,
                                           hc_state_backend,
                                           L.hc_ffn_fn,
                                           hc_fn_device_ptr(hc_lw.ffn, L.hc_ffn_fn),
                                           L.hc_ffn_scale,
                                           L.hc_ffn_base,
                                           hc_lw.ffn.scale_data.data(),
                                           hc_lw.ffn.base_data.data(),
                                           n_embd,
                                           n_hc,
                                           w.n_hc_sinkhorn_iter,
                                           w.hc_eps)) {
                std::fprintf(stderr, "[deepseek4] direct hc-pre compute failed layer %d ffn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(hc_pre_ffn_compute_t0, Ds4TimingClock::now());
            ffn_in_backend = cached.sg.hidden_states;
            ffn_post_backend = cached.post;
            ffn_comb_backend = cached.comb;
        } else if (use_backend_decode_hc_graph) {
            auto & cached = cached_decode_ffn_hc_pre_graphs[(size_t)il];
            if (!cached.valid() ||
                cached.owner_ctx != w.ctx ||
                cached.backend != backend ||
                cached.layer_idx != il ||
                !cached.ffn) {
                const auto hc_pre_ffn_build_t0 = Ds4TimingClock::now();
                if (!build_cached_decode_hc_pre_graph(cached, backend, w, L, hc_lw.ffn.scale_data.data(), il, true)) {
                    std::fprintf(stderr, "[deepseek4] cached hc-pre graph alloc failed layer %d ffn\n", il);
                    return false;
                }
                if (telemetry) telemetry->hc_pre_build_us += ds4_elapsed_us(hc_pre_ffn_build_t0, Ds4TimingClock::now());
            }
            const auto hc_pre_ffn_input_t0 = Ds4TimingClock::now();
            ggml_backend_tensor_copy(hc_state_backend, cached.sg.inp_embed);
            if (telemetry) telemetry->hc_pre_input_us += ds4_elapsed_us(hc_pre_ffn_input_t0, Ds4TimingClock::now());
            const auto hc_pre_ffn_compute_t0 = Ds4TimingClock::now();
            if (ggml_backend_graph_compute(backend, cached.sg.gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[deepseek4] cached hc-pre compute failed layer %d ffn\n", il);
                return false;
            }
            if (telemetry) telemetry->hc_pre_compute_us += ds4_elapsed_us(hc_pre_ffn_compute_t0, Ds4TimingClock::now());
            ffn_in_backend = cached.sg.hidden_states;
            ffn_post_backend = cached.post;
            ffn_comb_backend = cached.comb;
        } else {
            hc_pre_batch(ffn_working, hc_post, hc_comb,
                         hc_state.data(), hc_lw.ffn, L.hc_ffn_fn,
                         n_tokens, n_embd, n_hc, w.n_hc_sinkhorn_iter, w.hc_eps,
                         staggered_pre ? &hc_own_pre : nullptr);
            if (staggered_pre) {
                for (int t = 0; t < n_tokens; ++t) {
                    ds4_hc_collapse(ffn_working.data() + (size_t) t * n_embd,
                                     hc_state.data() + (size_t) t * hc_dim,
                                     pre_data + (size_t) t * n_hc, n_embd, n_hc);
                }
                if(pinned_pre)throw std::runtime_error("pinned stager cannot use CPU HC fallback");
                if(pinned_pre)std::copy(hc_own_pre.begin(),hc_own_pre.end(),pinned_pre);
                else {hc_prev_pre.swap(hc_own_pre);pre_data=hc_prev_pre.data();}
            }
        }
        if (telemetry) telemetry->hc_pre_ffn_us += ds4_elapsed_us(hc_pre_ffn_t0, Ds4TimingClock::now());

        if (phase) {
            if (!ffn_in_backend || !ffn_split_backend || !hc_state_backend)
                throw std::runtime_error("adaptive prepare missing device boundary");
            const bool hash = il < w.n_hash_layer && L.ffn_gate_tid2eid;
            if (bool(phase->hash_ids) != hash)
                throw std::invalid_argument("adaptive prepare hash IDs do not match layer");
            if (hash) {
                if (!phase->hash_ids->data || !phase->hash_ids->buffer ||
                    !hash_routing_tables_range[size_t(il)].loaded)
                    throw std::runtime_error("adaptive prepare hash table/payload unavailable");
                hash_expert_ids_host.resize(size_t(6)*n_tokens);
                for (int row = 0; row < n_tokens; ++row) {
                    const int32_t *selected = hash_routing_row(
                        hash_routing_tables_range[size_t(il)],token_ids[row],6);
                    if (!selected) throw std::invalid_argument("adaptive prepare token outside hash table");
                    std::memcpy(hash_expert_ids_host.data()+size_t(row)*6,selected,6*sizeof(int32_t));
                }
                ggml_backend_tensor_set(phase->hash_ids,hash_expert_ids_host.data(),0,
                    hash_expert_ids_host.size()*sizeof(int32_t));
            }
            ggml_backend_tensor_copy(ffn_in_backend, phase->collapsed);
            if (hc_state_backend->data != phase->residual_hc->data)
                ggml_backend_tensor_copy(hc_state_backend, phase->residual_hc);
            ggml_backend_tensor_copy(const_cast<ggml_tensor *>(ffn_split_backend), phase->split);
            phase->coefficients_owner = layer_major_band->pinned_hc_owner;
            phase->pre_coefficients = pinned_pre; phase->pre_coefficient_count = pre_count;
            phase->epoch = layer_major_band->tentative_epoch;
            phase->canonical_residual = layer_major_band->device_residual;
            phase->selection_first = layer_major_band->selection_first;
        } else {
        // ── Build & run FFN graph ───────────────────────────────────
        {
            // Hash-routed layers: use pre-computed expert IDs from hash table
            // instead of zeroing out routed_out as build_moe_ffn does.
            hash_routed =
                il < w.n_hash_layer && L.ffn_gate_tid2eid && token_ids &&
                hash_routing_tables_range[(size_t)il].loaded;
            ggml_tensor * ffn_out = nullptr;
            bool ffn_device_join = false;
            const bool device_ffn_handoff = use_backend_prefill_hc && !moe_hybrid &&
                ds4_env_flag("LUCE_DS41_DEVICE_ONLY_PREFILL");
            MoeHybridDeviceOutputs owner_outputs;
            if (moe_hybrid) {
                const MoeHybridLayerStorage & layer_storage =
                    moe_hybrid->layers[(size_t)il];
                ggml_tensor * cold_stack = layer_storage.gate_up_cold
                    ? layer_storage.gate_up_cold
                    : layer_storage.gate_cold;
                const bool local_expert_runtime =
                    !expert_runtime || !expert_runtime->compute_ptr();
                // The device-resident owner join is only populated when the
                // FFN actually writes hot/cold outputs to device tensors
                // (eval_ds4_layer_range_hybrid_ffn forwards device_outputs
                // only when its device_ffn_input conditions hold). Mirror
                // those conditions here: otherwise the moe HC-post graph
                // reads never-written block_out/block_out_cold and the HC
                // state becomes garbage.
                ggml_tensor * hot_stack = layer_storage.gate_up_hot
                    ? layer_storage.gate_up_hot
                    : layer_storage.gate_hot;
                const char * device_input_env =
                    std::getenv("LUCE_MOE_PREFILL_DEVICE_INPUT");
                const bool device_input_enabled =
                    !device_input_env || !*device_input_env ||
                    std::strcmp(device_input_env, "0") != 0;
                const bool ffn_device_join_possible =
                    device_input_enabled &&
                    moe_expert_major_prefill_enabled(n_tokens) &&
                    layer_storage.cold_backend_kind ==
                        MoeHybridColdBackend::Gpu &&
                    layer_storage.cold_backend &&
                    layer_storage.cold_backend != backend &&
                    hot_stack && hot_stack->ne[2] > 0 &&
                    // Only the full-secondary owner path publishes hot/cold
                    // results into the device join tensors. A genuine split
                    // uses the expert-major host-combine path; treating it as
                    // device-resident makes HC-post read stale tensors.
                    cold_stack &&
                    (cold_stack->ne[2] == w.n_expert ||
                     (moe_split_owner_device_join_enabled() &&
                      cold_stack->ne[2] > 0));
                ffn_device_join =
                    use_backend_prefill_hc && ffn_in_backend &&
                    local_expert_runtime &&
                    prefill_moe_hc_post_graph.valid() &&
                    ffn_device_join_possible;
                if (ffn_device_join) {
                    static bool logged_device_join = false;
                    if (!logged_device_join) {
                        std::fprintf(stderr,
                                     "[deepseek4-prefill] device-resident "
                                     "hot+cold owner join active\n");
                        logged_device_join = true;
                    }
                    owner_outputs.backend = backend;
                    owner_outputs.hot = prefill_moe_hc_post_graph.block_out;
                    owner_outputs.cold =
                        prefill_moe_hc_post_graph.block_out_cold;
                }
                // Pipelined prefill: this band's cold owner runs behind the
                // other slot's (the cold arena is shared), its input crosses
                // into the slot's staging tensor, and the routing below may
                // overwrite the previous band's routed input once its copy
                // has run.
                Ds4PrefillPipelineSlot * slot = pipe ? &pipe->slots[cache.layer_major_band->graph_slot] : nullptr;
                Ds4PrefillPipelineSlot * other = pipe ? &pipe->slots[1 - cache.layer_major_band->graph_slot] : nullptr;
                const bool defer_ffn = pipe && ffn_device_join && use_backend_prefill_hc &&
                    cache.layer_major_band->device_residual && !out_logits &&
                    !capture_requested(il) && il + 1 == layer_end;
                if (pipe) ggml_backend_cuda_join_side_copies(backend);
                if (pipe && !defer_ffn && !ds4_pipeline_finish_all(*pipe, backend, true)) return false;
                if (defer_ffn) slot->cold.after = other->pending ? &other->cold : nullptr;
                owner_outputs.defer = defer_ffn ? &slot->cold : nullptr;
                const bool ffn_eval_ok = eval_ds4_layer_range_hybrid_ffn(
                        backend, w, L, il, n_tokens,
                        ffn_working.data(), ffn_in_backend,
                        token_ids, hash_routing_tables_range[(size_t)il],
                        *moe_hybrid, expert_runtime, routing_stats,
                        ffn_out_host, telemetry,
                        ffn_device_join ? &owner_outputs : nullptr,
                        kv_start, image_batch ? image_spans : vision::ImageSpanView{},
                        cache.cluster_rt);
                if (!ffn_eval_ok) {
                    if (pipe) ds4_pipeline_finish_all(*pipe, backend, false);
                    std::fprintf(stderr,
                                 "[deepseek4-moe-tp] layer-range FFN failed layer %d\n",
                                 il);
                    return false;
                }
                ffn_deferred = defer_ffn && slot->cold.pending();
            } else {
                if (hash_routed && !image_batch) {
                    const int n_used = n_expert_used;
                    hash_expert_ids_host.resize((size_t)n_used * (size_t)n_tokens);
                    for (int ti = 0; ti < n_tokens; ti++) {
                        const int32_t tok = token_ids[ti];
                        const int32_t * row = hash_routing_row(
                            hash_routing_tables_range[(size_t)il], tok,
                            w.n_expert_used);
                        if (!row) {
                            std::fprintf(stderr,
                                         "[deepseek4] token id %d outside hash table for layer %d\n",
                                         tok, il);
                            return false;
                        }
                        memcpy(hash_expert_ids_host.data() + (size_t)ti * n_used,
                               row, (size_t)n_used * sizeof(int32_t));
                    }
                }

                auto & cached = cached_decode_ffn_graphs[(size_t)il];
                ggml_tensor *tentative_journal=layer_major_band?layer_major_band->tentative_layer_journal:nullptr;
                const auto profile=layer_major_band?layer_major_band->serving_profile:ServingProfile::full;
                ggml_gallocr_t borrowed = nullptr;
                if (serial_shared_arena) {
                    if (!shared_prefill_attn_alloc.valid()) return false;
                    // HC-post has consumed the attention output; no graph
                    // using that storage may still be running when replanned.
                    ggml_backend_synchronize(backend);
                    borrowed = shared_prefill_attn_alloc.alloc;
                }
                if (!cached.valid() || cached.borrowed_alloc != borrowed ||
                    (borrowed && cached.borrowed_epoch != layer_range_cache.serial_prefill_allocation_epoch) ||
                    cached.owner_ctx != w.ctx ||
                    cached.backend != backend ||
                    cached.layer_idx != il ||
                    cached.n_tokens != n_tokens || cached.serving_profile!=profile ||
                    cached.n_expert_used != n_expert_used ||
                    cached.hash_routed != hash_routed || bool(cached.image_bias) != image_batch || cached.capture_journal != tentative_journal) {
                    const auto ffn_build_t0 = Ds4TimingClock::now();
                    if (!build_cached_decode_ffn_graph(cached, backend, w, L, il, n_tokens, hash_routed, borrowed,tentative_journal,
                            borrowed ? layer_range_cache.serial_prefill_allocation_epoch : 0,
                            borrowed && serial_metadata_reuse ? &ds4_prefill_metadata_owner(cache) : nullptr, image_batch,profile)) {
                        std::fprintf(stderr, "[deepseek4] cached ffn graph alloc failed layer %d\n", il);
                        return false;
                    }
                    if (telemetry) telemetry->ffn_build_us += ds4_elapsed_us(ffn_build_t0, Ds4TimingClock::now());
                }

                if(interval_guard.active() && !interval_guard.allocate(cached.sg.alloc,cached.sg.gf))return false;
                ffn_out = cached.sg.hidden_states;
                if (ffn_in_backend) {
                    ggml_backend_tensor_copy(ffn_in_backend, cached.sg.inp_embed);
                } else {
                    ggml_backend_tensor_set(cached.sg.inp_embed, ffn_working.data(), 0,
                                            sizeof(float) * ffn_working.size());
                }
                if (cached.image_bias) {
                    std::vector<float> image(w.n_expert), text(w.n_expert,0), bias(size_t(w.n_expert)*n_tokens);
                    ggml_backend_tensor_get(L.ffn_gate_bias_vl,image.data(),0,image.size()*sizeof(float));
                    if (!hash_routed && L.ffn_exp_probs_b)
                        ggml_backend_tensor_get(L.ffn_exp_probs_b,text.data(),0,text.size()*sizeof(float));
                    for (int t=0;t<n_tokens;++t) {
                        float *row=bias.data()+size_t(t)*w.n_expert;
                        if (vision::image_block_at(image_spans,uint64_t(kv_start)+t)) {
                            std::copy(image.begin(),image.end(),row); continue;
                        }
                        std::copy(text.begin(),text.end(),row);
                        if (hash_routed) {
                            const auto *ids=hash_routing_row(hash_routing_tables_range[size_t(il)],token_ids[t],w.n_expert_used);
                            if (!ids) return false;
                            for (int k=0;k<w.n_expert_used;++k) row[ids[k]]=1.e4f;
                        }
                    }
                    ggml_backend_tensor_set(cached.image_bias,bias.data(),0,bias.size()*sizeof(float));
                }
                if (cached.hash_ids) {
                    ggml_backend_tensor_set(cached.hash_ids, hash_expert_ids_host.data(), 0,
                                            sizeof(int32_t) * hash_expert_ids_host.size());
                }

                const auto ffn_compute_t0 = Ds4TimingClock::now();
                auto status = ggml_backend_graph_compute(backend, cached.sg.gf);
                if (telemetry) telemetry->ffn_compute_us += ds4_elapsed_us(ffn_compute_t0, Ds4TimingClock::now());
                if (status != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "[deepseek4] cached ffn compute failed layer %d\n", il);
                    return false;
                }
#if defined(LUCE_BACKEND_HIP)
                if(const auto*band=cache.layer_major_band;band && band->tentative_epoch_valid)
                    luce::common::dump_serial_bulk_histogram(backend,cached.sg.gf,il,kv_start,n_tokens,
                        band->route_histogram_request_hash,band->route_histogram_quantum_position,
                        band->tentative_epoch,band->preferred_version_lease);
                if(profile==ServingProfile::fast_1bit && w.adaptive_runtime) {
                    auto *ids=ffn_out->src[1];
                    offer_fast_expert_sample(profile,w.n_expert,int(ids->ne[1]),int(ids->ne[0]),uint64_t(kv_start),
                        [&](size_t row,int32_t *out,size_t count){ggml_backend_tensor_get(ids,out,row*ids->nb[1],count*sizeof(int32_t));},
                        [&](int expert){w.adaptive_runtime->request_fast_expert(il,expert);});
                }
#endif
                if (!(use_backend_decode_hc_graph || use_backend_decode_hc_direct || device_ffn_handoff)) {
                    const auto ffn_read_t0 = Ds4TimingClock::now();
                    ggml_backend_tensor_get(ffn_out, ffn_out_host.data(), 0,
                                            sizeof(float) * ffn_out_host.size());
                    if (telemetry) telemetry->ffn_read_us +=
                        ds4_elapsed_us(ffn_read_t0, Ds4TimingClock::now());
                }
            }

            if (use_backend_prefill_hc) {
                if (!ffn_split_backend) {
                    std::fprintf(stderr,
                                 "[deepseek4-prefill] missing HC split layer %d ffn\n",
                                 il);
                    return false;
                }
                DeepSeek4PrefillHcPostGraph & hc_post_graph =
                    ffn_device_join
                        ? prefill_moe_hc_post_graph
                        : prefill_hc_post_graph;
                if (hc_state_backend != hc_post_graph.residual_hc) {
                    ggml_backend_tensor_copy(
                        hc_state_backend, hc_post_graph.residual_hc);
                }
                if (!ffn_device_join) {
                    if (device_ffn_handoff) {
                        ggml_backend_tensor_copy(ffn_out, hc_post_graph.block_out);
                    } else {
                        ggml_backend_tensor_set(hc_post_graph.block_out,
                            ffn_out_host.data(), 0, sizeof(float) * ffn_out_host.size());
                    }
                }
                ggml_backend_tensor_copy(
                    const_cast<ggml_tensor *>(ffn_split_backend),
                    hc_post_graph.split);
                if (ffn_deferred) {
                    Ds4PrefillPipelineSlot & slot = pipe->slots[cache.layer_major_band->graph_slot];
                    slot.pending = true;
                    slot.seq = pipe->launches++;
                    slot.layer = il;
                    slot.first = cache.layer_major_band->selection_first;
                    slot.device_residual = cache.layer_major_band->device_residual;
                    slot.post = &hc_post_graph;
                    hc_state_backend = nullptr;
                } else {
                const auto hc_post_ffn_t0 = Ds4TimingClock::now();
                if (ggml_backend_graph_compute(
                        backend, hc_post_graph.sg.gf) !=
                    GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr,
                                 "[deepseek4-prefill] batched HC-post compute "
                                 "failed layer %d ffn\n", il);
                    return false;
                }
                hc_state_backend = hc_post_graph.inplace ? hc_post_graph.residual_hc : hc_post_graph.sg.hidden_states;
                if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(
                    hc_post_ffn_t0, Ds4TimingClock::now());
                }
            } else if (use_backend_decode_hc_graph || use_backend_decode_hc_direct) {
                if (hc_state_backend != cached_decode_hc_post_graph.residual_hc) {
                    ggml_backend_tensor_copy(hc_state_backend,
                                             cached_decode_hc_post_graph.residual_hc);
                }
                if (moe_hybrid) {
                    ggml_backend_tensor_set(cached_decode_hc_post_graph.block_out,
                                            ffn_out_host.data(), 0,
                                            sizeof(float) * ffn_out_host.size());
                } else {
                    ggml_backend_tensor_copy(ffn_out,
                                             cached_decode_hc_post_graph.block_out);
                }
                ggml_backend_tensor_copy(ffn_post_backend,
                                         cached_decode_hc_post_graph.post);
                ggml_backend_tensor_copy(ffn_comb_backend,
                                         cached_decode_hc_post_graph.comb);
                const auto hc_post_ffn_t0 = Ds4TimingClock::now();
                if (ggml_backend_graph_compute(backend, cached_decode_hc_post_graph.sg.gf) != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "[deepseek4] cached hc-post compute failed layer %d ffn\n", il);
                    return false;
                }
                hc_state_backend = cached_decode_hc_post_graph.sg.hidden_states;
                if (telemetry) telemetry->hc_post_ffn_us +=
                    ds4_elapsed_us(hc_post_ffn_t0, Ds4TimingClock::now());
            }

            // ── HC post (FFN) ───────────────────────────────────────
            if (!use_backend_prefill_hc &&
                !(use_backend_decode_hc_graph || use_backend_decode_hc_direct)) {
                const auto hc_post_ffn_t0 = Ds4TimingClock::now();
                hc_post_batch(next_hc,
                              ffn_out_host.data(),
                              hc_state.data(),
                              hc_post.data(),
                              hc_comb.data(),
                              n_tokens,
                              n_embd,
                              n_hc);
                std::memcpy(hc_state.data(), next_hc.data(), next_hc.size() * sizeof(float));
                if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(hc_post_ffn_t0, Ds4TimingClock::now());
                capture_hc_layer(il, hc_state.data());
            }
            if ((use_backend_prefill_hc || use_backend_decode_hc_graph ||
                 use_backend_decode_hc_direct) &&
                hc_state_backend && capture_requested(il)) {
                ggml_backend_tensor_get(
                    hc_state_backend, hc_state.data(), 0,
                    sizeof(float) * hc_state.size());
                capture_hc_layer(il, hc_state.data());
            }
        }
        } // Complete serial FFN/post versus retained prepare boundary.
        // Serial full-GPU prefill has consumed this layer's FFN output by
        // now (HC-post owns the next residual). Retaining one large batch
        // arena per layer can exhaust UMA next to the target and drafter.
        // Opt-in diagnosis: reclaim only prefill-sized graphs, preserving
        // the small decode/verification caches and all hybrid pipelines.
        if (shared_layer_major_prefill && !moe_hybrid && n_tokens > 8 &&
            (serial_shared_arena || ds4_env_flag("LUCE_DS4_RECLAIM_PREFILL_FFN"))) {
            auto & cached = cached_decode_ffn_graphs[(size_t) il];
            if (cached.valid()) {
                ggml_backend_synchronize(backend);
                cached.free();
            }
        }
    }

    if (!phase) {
    bool output_on_device = false;
    if (use_backend_prefill_hc && hc_state_backend && layer_major_band &&
        layer_major_band->device_residual && !out_logits) {
        ggml_context * vctx = ds4_band_view_ctx();
        ggml_tensor * dst = vctx ? ds4_band_residual_view(vctx, *layer_major_band, hc_state_backend) : nullptr;
        if (dst) {
            if (dst->buffer != hc_state_backend->buffer || dst->data != hc_state_backend->data) {
                ggml_backend_tensor_copy(hc_state_backend, dst);
            }
            output_on_device = true;
        }
        if (vctx) quality_ggml_free(vctx);
    }
    if(!output_on_device&&layer_major_band&&layer_major_band->mandatory_bank&&layer_major_band->device_only_boundary) {
        std::fprintf(stderr,"[deepseek4] admitted stager canonical output view failed; host HC fallback denied\n");
        return false;
    }
    if (!output_on_device &&
        (use_backend_prefill_hc || use_backend_decode_hc_graph ||
         use_backend_decode_hc_direct) && hc_state_backend) {
        if(lean_boundary)hc_state.resize(hc_state_elems);
        ggml_backend_tensor_get(hc_state_backend, hc_state.data(), 0, sizeof(float) * hc_state.size());
        if (layer_major_band && layer_major_band->device_residual && !out_logits) {
            // Keep the residual coherent when this band left the device path.
            if (!ds4_residual_rows_copy(layer_major_band->device_residual,
                                        layer_major_band->selection_first, n_tokens,
                                        hc_state.data(), /*to_device=*/true)) {
                return false;
            }
        }
    }

    if(layer_major_band && layer_major_band->device_output_written)
        *layer_major_band->device_output_written=output_on_device;

    if (carried_pre) {if(pinned_pre)carried_pre->assign(pre_data,pre_data+pre_count);else *carried_pre = hc_prev_pre;}

    // ── Output: HC pre → norm → lm_head (or return hidden state) ────────
    if (is_last_shard && out_logits) {
        // Final HC pre for output
        const auto output_t0 = Ds4TimingClock::now();
        std::vector<float> & final_embd = scratch.final_embd;
        if (staggered_pre) {
            final_embd.resize((size_t) n_tokens * (size_t) n_embd);
            for (int t = 0; t < n_tokens; ++t) {
                ds4_hc_collapse(final_embd.data() + (size_t) t * n_embd,
                                 hc_state.data() + (size_t) t * hc_dim,
                                 pre_data + (size_t) t * n_hc, n_embd, n_hc);
            }
        } else {
            hc_output_batch(final_embd,
                            hc_state.data(),
                            hc_output_weights_range,
                            n_tokens,
                            n_embd,
                            n_hc,
                            w.hc_eps);
        }

        if (reuse_decode_graphs) {
            if (!cached_decode_output_graph.valid() ||
                cached_decode_output_graph.owner_ctx != w.ctx ||
                cached_decode_output_graph.backend != backend ||
                cached_decode_output_graph.n_tokens != n_tokens) {
                if (!build_cached_decode_output_graph(cached_decode_output_graph, backend, w, n_tokens)) {
                    return false;
                }
            }
            ggml_backend_tensor_set(cached_decode_output_graph.sg.hidden_input,
                                    final_embd.data(), 0, sizeof(float) * final_embd.size());
            if (ggml_backend_graph_compute(backend, cached_decode_output_graph.sg.gf) != GGML_STATUS_SUCCESS) {
                return false;
            }
            out_logits->resize((size_t)w.n_vocab);
            ggml_backend_tensor_get(cached_decode_output_graph.sg.logits,
                                    out_logits->data(), 0, sizeof(float) * (size_t)w.n_vocab);
            if (verify_hooks && verify_hooks->all_logits_out) {
                // reuse_decode_graphs implies n_tokens == 1, so this single
                // row IS the whole verify batch of this call. Leaving the
                // hook empty is invisible until a caller concatenates it:
                // the compressor-boundary splitter above runs a q-token
                // verify as q single-token chunks and joins their hook
                // vectors, so an empty chunk silently drops the logits of
                // the entire verify batch and the verify fails with
                // "all_logits too small".
                *verify_hooks->all_logits_out = *out_logits;
            }
        } else {
            const size_t ctx_size = 16 * 1024 * 1024;
            ggml_init_params params{};
            params.mem_size = ctx_size;
            params.mem_buffer = nullptr;
            params.no_alloc = true;
            ggml_context * ctx = quality_ggml_init(params);
            if (!ctx) return false;

            const bool need_all_logits =
                verify_hooks && verify_hooks->all_logits_out;
            const bool last_only = n_tokens > 1 && !need_all_logits;
            const int output_tokens = last_only ? 1 : n_tokens;
            ggml_tensor * inp = ggml_new_tensor_2d(
                ctx, GGML_TYPE_F32, n_embd, output_tokens);
            ggml_set_input(inp);
            ggml_tensor * normed = build_rms_norm(ctx, inp, w.out_norm, w.rms_eps);
            ggml_tensor * logits = ggml_mul_mat(ctx, w.output, normed);
            ggml_set_output(logits);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);
            ggml_build_forward_expand(gf, logits);

            if (!cached_dynamic_output_alloc.valid() ||
                cached_dynamic_output_alloc.owner_ctx != w.ctx ||
                cached_dynamic_output_alloc.backend != backend) {
                cached_dynamic_output_alloc.free();
                cached_dynamic_output_alloc.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
                cached_dynamic_output_alloc.owner_ctx = w.ctx;
                cached_dynamic_output_alloc.backend = backend;
            }
            if (!cached_dynamic_output_alloc.alloc ||
                !ds4_prefill_alloc_graph(cached_dynamic_output_alloc.alloc, gf)) {
                quality_ggml_free(ctx);
                return false;
            }
            const float * output_input = last_only
                ? final_embd.data() + (size_t)(n_tokens - 1) * n_embd
                : final_embd.data();
            ggml_backend_tensor_set(inp, output_input, 0,
                                    sizeof(float) * (size_t)n_embd * output_tokens);
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                quality_ggml_free(ctx);
                return false;
            }

            out_logits->resize((size_t)w.n_vocab);
            const size_t logits_offset = last_only ? 0 :
                (size_t)(n_tokens - 1) * (size_t)w.n_vocab * sizeof(float);
            ggml_backend_tensor_get(logits, out_logits->data(), logits_offset,
                                    sizeof(float) * (size_t)w.n_vocab);
            if (verify_hooks && verify_hooks->all_logits_out) {
                verify_hooks->all_logits_out->resize((size_t) w.n_vocab * n_tokens);
                ggml_backend_tensor_get(logits, verify_hooks->all_logits_out->data(), 0,
                                        sizeof(float) * (size_t) w.n_vocab * n_tokens);
            }
            quality_ggml_free(ctx);
        }
        if (telemetry) telemetry->output_us += ds4_elapsed_us(output_t0, Ds4TimingClock::now());
    } else if (out_logits) {
        // Return full HC state for next shard (all n_hc streams)
        out_logits->resize((size_t)hc_dim * n_tokens);
        memcpy(out_logits->data(), hc_state.data(), sizeof(float) * hc_dim * n_tokens);
    }

    } // Prepared phase deliberately has no completed residual/logits publication.
    // Update compressor state.  Multi-token prefill may cross one or more
    // boundaries even when the chunk itself does not end on a boundary.
    const int next_pos = kv_start + n_tokens;
    for (int il = layer_begin; il < layer_end; ++il) {
        ds4_advance_comp_counters(w, cache, il, next_pos);
    }

    cache.cur_pos = next_pos;
    if (phase) {
        ggml_backend_synchronize(backend);
        phase->weights = &w; phase->cache = &cache; phase->backend = backend;
        phase->state = AdaptivePrefillLayerBoundary::State::Prepared;
    }

    if (telemetry) telemetry->total_us += ds4_elapsed_us(step_t0, Ds4TimingClock::now());
    return true;
}

bool deepseek4_step_layer_range(
        ggml_backend_t backend, int device, const DeepSeek4Weights &w, DeepSeek4Cache &cache,
        std::vector<float> &hc_state, const float *embed, int n_tokens, int kv_start,
        int layer_begin, int layer_end, std::vector<float> *out_logits,
        const int32_t *token_ids, DeepSeek4StepTelemetry *telemetry,
        bool allow_decode_graph_reuse, Ds4VerifyHooks *verify_hooks, MoeHybridStorage *moe_hybrid,
        MoeExpertComputeRuntime *expert_runtime, MoeHybridRoutingStats *routing_stats,
        vision::ImageSpanView image_spans) {
    return ds4_step_layer_range_impl(backend,device,w,cache,hc_state,embed,n_tokens,kv_start,
        layer_begin,layer_end,out_logits,token_ids,telemetry,allow_decode_graph_reuse,
        verify_hooks,moe_hybrid,expert_runtime,routing_stats,image_spans,nullptr);
}

bool deepseek4_prepare_adaptive_prefill_layer(
        ggml_backend_t backend, int device, const DeepSeek4Weights &w, DeepSeek4Cache &cache,
        const float *embedding, const int32_t *token_ids, AdaptivePrefillLayerBoundary &b,
        DeepSeek4StepTelemetry *telemetry) {
    if (b.state != AdaptivePrefillLayerBoundary::State::Empty)
        throw std::logic_error("adaptive prepare boundary already consumed");
    bool ok = false;
    struct Failure { AdaptivePrefillLayerBoundary &b; bool &ok;
        ~Failure() { if (!ok) b.state = AdaptivePrefillLayerBoundary::State::Failed; } } failure{b,ok};
    for (auto *t : {b.collapsed,b.residual_hc,b.split,b.journal})
        if (!t || !t->data || !t->buffer) throw std::invalid_argument("unallocated adaptive boundary");
    if (cache.layer_major_band && cache.layer_major_band->device_output_written)
        *cache.layer_major_band->device_output_written = false;
    std::vector<float> unused;
    const bool computed = ds4_step_layer_range_impl(backend,device,w,cache,unused,embedding,b.rows,b.position,
        b.layer,b.layer+1,nullptr,token_ids,telemetry,true,nullptr,nullptr,nullptr,nullptr,{},&b);
    if (!unused.empty()) throw std::runtime_error("adaptive prepare allocated host HC payload");
    ok = computed;
    return ok;
}

bool deepseek4_finish_adaptive_prefill_layer(
        ggml_backend_t backend, const DeepSeek4Weights &w, DeepSeek4Cache &cache,
        AdaptivePrefillLayerBoundary &b, ggml_tensor *ffn_output, ggml_tensor *completion,
        DeepSeek4StepTelemetry *telemetry) {
    const auto *band = cache.layer_major_band;
    if (b.state != AdaptivePrefillLayerBoundary::State::Prepared || b.weights != &w ||
        b.cache != &cache || b.backend != backend || !cache.layer_range_cache || !band ||
        band->pipeline || !band->device_only_boundary || band->tentative_layer_journal != b.journal ||
        !band->tentative_epoch_valid || band->tentative_epoch != b.epoch ||
        band->preferred_version_lease.get() != b.version_lease.get() ||
        !b.coefficients_owner || band->pinned_hc_owner != b.coefficients_owner ||
        band->pinned_staggered_pre != b.pre_coefficients ||
        band->pinned_staggered_pre_count != b.pre_coefficient_count ||
        band->device_residual != b.canonical_residual || band->selection_first != b.selection_first ||
        cache.cur_pos != b.position+b.rows ||
        !packed_prefill_matrix(ffn_output,GGML_TYPE_F32,5120,b.rows) ||
        !completion || completion->op != GGML_OP_DS41_PREFILL_CAPTURE ||
        completion->src[0] != ffn_output || completion->src[4] != b.journal)
        throw std::invalid_argument("adaptive finish boundary/capture mismatch");
    bool ok = false;
    struct Failure { AdaptivePrefillLayerBoundary &b; bool &ok;
        ~Failure() { if (!ok) b.state = AdaptivePrefillLayerBoundary::State::Failed; } } failure{b,ok};
    Ds4ModelWorkspaceScope workspace(w,cache);
    Ds4PrefillPhaseBorrow phase_borrow(band->phase_workspace,backend,w,cache,false);
    ggml_backend_synchronize(backend); // all packed FFN + journal captures must have completed
    auto &post = cache.layer_range_cache->prefill_hc_post_graph;
    if (!build_prefill_hc_post_graph(post,backend,w,b.rows,false,nullptr,b.residual_hc)) return false;
    if (b.residual_hc->data != post.residual_hc->data)
        ggml_backend_tensor_copy(b.residual_hc,post.residual_hc);
    ggml_backend_tensor_copy(ffn_output,post.block_out);
    ggml_backend_tensor_copy(b.split,post.split);
    const auto start = Ds4TimingClock::now();
    if (ggml_backend_graph_compute(backend,post.sg.gf) != GGML_STATUS_SUCCESS) return false;
    auto *result = post.inplace ? post.residual_hc : post.sg.hidden_states;
    ggml_context *ctx = ds4_band_view_ctx();
    ggml_tensor *dst = ctx ? ds4_band_residual_view(ctx,*band,result) : nullptr;
    if (dst) ggml_backend_tensor_copy(result,dst);
    if (ctx) quality_ggml_free(ctx);
    if (!dst) return false;
    ggml_backend_synchronize(backend);
    if (band->device_output_written) *band->device_output_written = true;
    if (telemetry) telemetry->hc_post_ffn_us += ds4_elapsed_us(start,Ds4TimingClock::now());
    b.state = AdaptivePrefillLayerBoundary::State::Finished;
    ok = true;
    return true;
}

void deepseek4_retire_adaptive_prefill_layer_graphs(
        ggml_backend_t backend, const DeepSeek4Weights &w, DeepSeek4Cache &cache,
        const AdaptivePrefillLayerBoundary *b) {
    const auto *band = cache.layer_major_band;
    auto *runtime = cache.layer_range_cache;
    if (!w.adaptive_runtime || !runtime || runtime->backend != backend || runtime->owner_weights != &w ||
        !band || !band->mandatory_bank || !band->mandatory_bank->ready_for_staging() ||
        !band->mandatory_bank->snapshot().stager_generation || !band->device_only_boundary ||
        band->pipeline || !band->preferred_version_lease || !band->tentative_epoch_valid ||
        !band->tentative_layer_journal || !ds4_backend_is_hip(backend) || w.moe_hybrid || cache.cluster_rt)
        throw std::invalid_argument("adaptive phase retirement requires an active member band");
    if (b) {
        if ((b->state != AdaptivePrefillLayerBoundary::State::Prepared &&
             b->state != AdaptivePrefillLayerBoundary::State::Finished) ||
            b->weights != &w || b->cache != &cache || b->backend != backend || !b->owner ||
            b->version_lease.get() != band->preferred_version_lease.get() ||
            b->epoch != band->tentative_epoch || b->journal != band->tentative_layer_journal)
            throw std::invalid_argument("adaptive retirement boundary is not retained");
    } else if (!band->kv_only_prefix) {
        throw std::invalid_argument("boundary-free retirement requires KV-only member work");
    }
    // This is a quiescent retirement boundary, not graph execution. Acquiring
    // Ds4ModelWorkspaceScope here would itself hold an in-flight Operation and
    // make release_retry_scratch's visit_quiescent reject its own retirement.
    if (ds4_model_workspace_operation)
        throw std::logic_error("adaptive phase retirement overlaps a graph workspace borrower");
    const auto store=cache.graph_workspaces.lock();
    if (store && (!store->matches(&w,w.ctx) || store!=std::atomic_load(&w.graph_workspaces)))
        throw std::invalid_argument("adaptive retirement model workspace identity changed");
    ScopedPinnedGgmlEnvironment environment(backend,w.adaptive_runtime->owner_metadata_pool());
    ggml_backend_synchronize(backend);
    // Existing retirement frees attention/HC/FFN arenas and metadata, but not
    // the layer-range object, index selection, HC mirrors, hash tables or KV.
    deepseek4_release_retry_scratch(cache,nullptr);
    // The independent Engram runner may own an allocator or stale arena-borrow
    // metadata. It is reproducible; immutable table/weight/key owners are not.
    runtime->engram_apply.release();
    GGML_ASSERT(cache.layer_range_cache == runtime);
}

// ─── Cache management ───────────────────────────────────────────────────

// Borrowed leaves/captures cannot outlive the canonical residual owner. This
// runs on all prefill exits before its external backend buffer is released.
static void ds4_retire_borrowed_hc_graphs(DeepSeek4LayerRangeCache *runtime,
                                         ggml_backend_buffer_t buffer) {
    if (!runtime || !buffer) return;
    for (auto *pre : {&runtime->prefill_hc_pre_graph,&runtime->prefill_hc_pre_graph_alt}) {
        if (pre->borrowed_input && pre->sg.inp_embed && pre->sg.inp_embed->buffer==buffer) pre->free();
    }
    for (auto *post : {&runtime->prefill_hc_post_graph,&runtime->prefill_hc_post_graph_alt,
                      &runtime->prefill_moe_hc_post_graph,&runtime->prefill_moe_hc_post_graph_alt}) {
        if (post->borrowed_buffer==buffer) post->free();
    }
}

bool deepseek4_prefill_layer_major(
        ggml_backend_t backend, int device, const DeepSeek4Weights & w, DeepSeek4Cache & cache,
        const float * embed, const int32_t * token_ids, int kv_start,
        const std::vector<int> & bands, DeepSeek4StepTelemetry * telemetry,
        MoeHybridStorage * moe_hybrid, MoeExpertComputeRuntime * expert_runtime,
        MoeHybridRoutingStats * routing_stats, int layer_end,
        DeepSeek4LayerMajorTail * tail, std::vector<float> * last_logits,
        std::vector<float> * releasable_embed,std::function<void()>release_pinned_embed) {
    const int n_embd = w.n_embd, n_hc = w.n_hc;
    const int n_run_layers = layer_end > 0 ? std::min(layer_end, w.n_layer) : w.n_layer;
    const size_t hc_dim = (size_t) n_hc * (size_t) n_embd;
    int n_tokens = 0;
    for (int count : bands) {
        if (count < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS || count > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS) return false;
        n_tokens += count;
    }
    const bool monolithic = !moe_hybrid &&
        ds4_env_flag("LUCE_DS41_MONOLITHIC_LAYER_MAJOR") && w.hc_staggered_pre &&
        cache.prefill_mode == PrefillAttentionMode::Dense && ds4_backend_is_gpu(backend);
    if ((!moe_hybrid && !monolithic) || bands.empty() || cache.layer_major_band) return false;
    const bool release_embed=monolithic&&(bool(release_pinned_embed)||
        (releasable_embed&&ds4_env_flag("LUCE_DS41_RELEASE_PROMPT_EMBEDDINGS")));
    if(releasable_embed&&release_embed && (releasable_embed->data()!=embed ||
        releasable_embed->size()!=size_t(n_tokens)*n_embd)) {
        std::fprintf(stderr,"[deepseek4] releasable embedding ownership mismatch\n");
        return false;
    }
    const bool causal_tail = monolithic && ds4_env_flag("LUCE_DS41_CAUSAL_DECODER_TAIL");
    int decoder_cut = -1;
    if (causal_tail) {
        // Experimental dependency-cone schedule, not fixed-window replay.
        // Only a cold complete text prompt without hooks is admitted.
        if (kv_start != 0 || n_run_layers != w.n_layer ||
            !last_logits || tail || w.n_swa < 2) return false;
        for (int il = 0; il < w.n_layer; ++il)
            decoder_cut = std::max(decoder_cut, deepseek4_kv_source_layer(w, il));
        if (decoder_cut < 0 || decoder_cut + 1 >= w.n_layer) return false;
        for (int il = decoder_cut + 1; il < w.n_layer; ++il)
            if (deepseek4_is_kv_source(w, il) || w.layers[(size_t)il].engram_q) return false;
    }

    // The residual copies of every position between layers, and each token's
    // staggered pre-mix (one-hot copy 0 before the first layer).
    // Adaptive residuals always use an admitted GPU-addressable allocation;
    // the allocator selects native or locked-host mapping from actual runway.
    // Only the legacy path may choose a pageable host residual by telemetry.
    ggml_context * resid_ctx = nullptr;
    ggml_backend_buffer_t resid_buf = nullptr;
    ggml_tensor * device_residual = nullptr;
    static const bool device_residual_requested =
        ds4_env_flag("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL");
    const bool admitted_residual=bool(w.adaptive_runtime);
    if ((device_residual_requested || admitted_residual) && device >= 0) {
        const size_t bytes = (size_t) n_tokens * hc_dim * sizeof(float);
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(device, &free_b, &total_b);
        if (luce::deepseek4::attempt_prefill_device_residual(admitted_residual,
                device_residual_requested,device,bytes,free_b)) {
            ggml_init_params p{};
            p.mem_size = 2 * ggml_tensor_overhead();
            p.no_alloc = true;
            resid_ctx = quality_ggml_init(p);
            if (resid_ctx) {
                device_residual = ggml_new_tensor_2d(resid_ctx, GGML_TYPE_F32, (int64_t) hc_dim, n_tokens);
                resid_buf = quality_alloc_ctx(resid_ctx, backend);
                if (!resid_buf) device_residual = nullptr;
            }
        }
        static bool logged = false;
        if (!logged) {
            logged = true;
            std::fprintf(stderr, "[deepseek4] layer-major residual on %s (%.1f MiB, free %.1f MiB)\n",
                         device_residual ? "device" : "host", bytes / 1048576.0, free_b / 1048576.0);
        }
    }
    struct ResidualRelease {
        ggml_context * ctx; ggml_backend_buffer_t buf; DeepSeek4Cache * cache;
        ~ResidualRelease() {
            ds4_retire_borrowed_hc_graphs(cache ? cache->layer_range_cache : nullptr,buf);
            if (buf) quality_buffer_free(buf);
            if (ctx) quality_ggml_free(ctx);
        }
    } residual_release{resid_ctx, resid_buf, &cache};
    if(admitted_residual&&!device_residual)
        throw std::runtime_error("adaptive prefill residual requires admitted GPU-addressable storage; pageable fallback forbidden");
    std::vector<float> residual(device_residual ? 0 : (size_t) n_tokens * hc_dim);
    const size_t pre_count=size_t(n_tokens)*n_hc;
    const size_t split_count=size_t(*std::max_element(bands.begin(),bands.end()))*n_hc*(n_hc+2);
    std::unique_ptr<AdmittedHostPayload> pinned_hc;
    std::vector<float> pre;
    float *pre_values=nullptr;
    if(w.adaptive_runtime) {
        const size_t bytes=(pre_count+split_count)*sizeof(float);
        auto ticket=ggml_backend_cuda_reserve_workspace(backend,AdmittedHostPayload::page_charge(bytes),ggml_cuda_workspace_kind::HostPhysical);
        if(!ticket)throw std::runtime_error("prefill HC coefficients lack mandatory physical admission");
        pinned_hc=std::make_unique<AdmittedHostPayload>(w.adaptive_runtime->owner_metadata_pool(),bytes,std::move(ticket),
            [backend]{ggml_backend_synchronize(backend);});
        pre_values=static_cast<float*>(pinned_hc->data());
    } else {pre.resize(pre_count,0.f);pre_values=pre.data();}
    for(int t=0;t<n_tokens;++t)pre_values[size_t(t)*n_hc]=1.f;
    // Each band hashes its Engram rows from the tokens before it, whatever
    // the context holds after a previous layer's pass.
    const DeepSeek4EngramTokens context_before = cache.engram_tokens;

    // Pipelined prefill: overlap one band's cold-owner FFN with the next
    // band's attention on the primary (needs the device residual and the
    // device owner join). Each caller band, a chunk the caller starts at
    // every restore point, runs as max(N, 2) equal parts of at least 64 rows
    // (the grouped MoE kernels' minimum), so two parts in flight hold one
    // chunk's rows. The parts depend on the chunk alone, not on free memory
    // or on where the pass starts: a restored prefix and a cold prefill of
    // the same prompt run the same bands. Without the device residual, or
    // after a failed prefill turned the pipeline off, the same parts run in
    // turn.
    const int pipeline_bands = moe_hybrid ? deepseek4_prefill_pipeline_bands() : 0;
    const bool pipeline_requested = pipeline_bands > 0;
    // A cluster rank pipelines only when every rank does: every band is a
    // collective, so the ranks agree on pipelining (the parts depend on the
    // agreed chunks alone, so they match). Without cluster pipelining a rank
    // keeps the caller's bands whole.
    const bool cluster_multi = cache.cluster_rt && cache.cluster_rt->size() > 1;
    const bool cluster_pipeline = !cluster_multi || ds4_cluster_prefill_pipeline_enabled(bands);
    const std::vector<int> run_bands = pipeline_requested && cluster_pipeline
        ? deepseek4_pipeline_parts(bands, pipeline_bands)
        : bands;
    Ds4PrefillPipeline pipeline_state;
    bool pipelined = pipeline_requested && cluster_pipeline && device_residual && !cache.pipeline_off;
    if (cluster_multi && pipeline_requested && cluster_pipeline) {
        std::vector<int32_t> flags;
        std::string agree_err;
        if (!ds4_cluster_allgather_i32(*cache.cluster_rt, backend, pipelined ? 1 : 0, flags, &agree_err)) {
            std::fprintf(stderr, "[deepseek4-cluster] pipeline agreement failed: %s\n", agree_err.c_str());
            return false;
        }
        for (int32_t v : flags) if (v <= 0) pipelined = false;
        if (flags.empty()) pipelined = false;
    }
    {
        static bool logged = false;
        if (pipeline_requested && !logged) {
            logged = true;
            std::fprintf(stderr, "[deepseek4] layer-major prefill pipeline %s (%zu bands)\n",
                         pipelined ? "active"
                         : !cluster_pipeline ? "inactive (cluster bands too short)"
                         : !device_residual ? "inactive (needs the device residual)"
                                            : "inactive (off after a failed prefill)",
                         run_bands.size());
        }
    }

    DeepSeek4LayerMajorBand band;
    band.selection_columns = n_tokens;
    band.device_residual = device_residual;
    if (pipelined && run_bands.size() >= 2) {
        int max_rows = 0;
        for (int c : run_bands) max_rows = std::max(max_rows, c);
        if (pipeline_state.init(moe_hybrid->cold_backend, n_embd, max_rows)) {
            band.pipeline = &pipeline_state;
        } else {
            std::fprintf(stderr, "[deepseek4] pipeline staging allocation failed; bands run in turn\n");
        }
    }
    const char * boundary_override=std::getenv("LUCE_DS4_HYBRID_PREFILL_GPU_HC");
    band.device_only_boundary = monolithic && device_residual && !band.pipeline &&
        n_run_layers==w.n_layer && last_logits && !tail &&
        ds4_env_flag("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC") &&
        (!boundary_override || ds4_env_flag("LUCE_DS4_HYBRID_PREFILL_GPU_HC")) &&
        (!w.engram_runtime || ds4_engram_on_device()) &&
        ds4_env_flag("LUCE_DS41_DEVICE_ONLY_BOUNDARY");
    if (band.device_only_boundary) {
        const auto metadata=w.adaptive_runtime?w.adaptive_runtime->owner_metadata_pool():nullptr;
        if (!initialize_prefill_hc(backend,embed,device_residual,n_embd,n_hc,n_tokens,metadata)) {
            std::fprintf(stderr,"[ds41-boundary] bounded initial device HC replication failed\n");
            return false;
        }
        band.device_initial_hc_valid=true;
        std::fprintf(stderr,"[ds41-boundary] initial HC ready on device rows=%d host_hc_replication=0\n",n_tokens);
    }
    unsigned pipeline_step = 0;
    // Engram rows depend only on a band's tokens: read once, ahead of the
    // pass, and reused by the band's second Engram layer.
    DeepSeek4EngramReadAhead engram_ahead;
    std::vector<uint8_t> band_keys_shared(run_bands.size(), 0);
    if (ds4_engram_on_device() && w.engram_runtime && token_ids) {
        const bool layer_keys=monolithic && causal_tail && band.device_only_boundary && !cache.cluster_rt &&
            ds4_env_flag("LUCE_DS41_LAYER_SCOPED_ENGRAM_KEYS");
        const bool pinned_reader=bool(w.adaptive_runtime)&&!cache.cluster_rt&&!band.pipeline;
        engram_ahead.start(w,context_before,token_ids,kv_start,run_bands,layer_keys,
            pinned_reader?w.adaptive_runtime->owner_metadata_pool():nullptr,
            [backend](size_t bytes){return ggml_backend_cuda_reserve_workspace(backend,bytes,ggml_cuda_workspace_kind::HostPhysical);});
    }
    int last_engram_layer = -1;
    if (w.engram_runtime) {
        for (int il = 0; il < w.n_layer; ++il)
            if (w.engram_runtime->layer_index(il) >= 0) last_engram_layer = il;
    }
    const bool release_engram_keys = monolithic && !band.pipeline &&
        ds4_env_flag("LUCE_DS41_RELEASE_ENGRAM_KEYS");
    std::vector<float> band_pre, band_out;
    bool ok = true;
    for (int il = 0; il < n_run_layers && ok; ++il) {
        if(ds4_severe_pressure_cancel(w)){ok=false;break;}
        size_t released_layer_keys=0;
        const int engram_layer = !engram_ahead.active() ? -1 : w.engram_runtime->layer_index(il);
        const auto layer_rows = ds4_prefill_layer_rows(
            n_tokens, w.n_layer, il, decoder_cut, w.n_swa, causal_tail);
        const int suffix_first = layer_rows.first;
        const int suffix_rows = layer_rows.count;
        int first = suffix_first;
        const int saved_floor = cache.layers[(size_t)il].swa_floor;
        if (suffix_first > 0) cache.layers[(size_t)il].swa_floor = kv_start + suffix_first;
        if (causal_tail) std::fprintf(stderr,
            "[ds41-causal-tail] layer=%d first=%d rows=%d warmup=%d\n",
            il, first, suffix_rows, il > decoder_cut ? w.n_swa - 1 : 0);
        int band_first = 0;
        for (size_t bi = 0; bi < run_bands.size(); ++bi) {
            if(ds4_severe_pressure_cancel(w)){ok=false;break;}
            const auto slice = ds4_prefill_suffix_slice(band_first, run_bands[bi], suffix_first);
            band_first += run_bands[bi];
            if (slice.count == 0) {
                if(engram_ahead.layer_scoped()&&engram_layer>=0) {
                    if(!engram_ahead.wait(int(bi),engram_layer,telemetry)){ok=false;break;}
                    released_layer_keys+=engram_ahead.release_band(engram_layer,bi);
                }
                continue;
            }
            first = slice.first;
            if (engram_layer >= 0 && !engram_ahead.wait((int) bi, engram_layer, telemetry)) {
                ok = false;
                break;
            }
            const int count = slice.count;
            const int pos = kv_start + first;
            band.graph_slot = band.pipeline ? (int) (pipeline_step++ & 1) : 0;
            cache.engram_tokens = context_before;
            for (int t = std::max(0, first - DeepSeek4EngramTokens::kSize); t < first; ++t) {
                cache.engram_tokens.put(kv_start + t, token_ids[t]);
            }
            if(pinned_hc) {
                band.pinned_hc_owner=pinned_hc->owner();
                band.pinned_staggered_pre=pre_values+size_t(first)*n_hc;
                band.pinned_staggered_pre_count=size_t(count)*n_hc;
                band.pinned_hc_split=pre_values+pre_count;
                band.pinned_hc_split_count=split_count;
                band.staggered_pre=nullptr;
            } else {
                band_pre.assign(pre.begin()+ptrdiff_t(first)*n_hc,pre.begin()+ptrdiff_t(first+count)*n_hc);
                band.staggered_pre=&band_pre;
            }
            band.selection_first = first;
            band.kv_only_prefix=causal_tail && band.device_only_boundary && il==decoder_cut &&
                w.compress_ratios[(size_t)il]==1 && !w.layers[(size_t)il].engram_q &&
                ds4_prefill_kv_only_band(il, decoder_cut, first, count, layer_rows) && !cache.cluster_rt &&
                ds4_env_flag("LUCE_DS41_KV_ONLY_SOURCE_PREFIX");

            band.engram_keys = engram_layer<0 ? nullptr : engram_ahead.buffer(engram_layer,bi);
            auto locked_keys=engram_layer>=0?engram_ahead.pinned_buffer(engram_layer,bi):nullptr;
            band.pinned_engram_owner=locked_keys;
            band.pinned_engram_keys=locked_keys?DeepSeek4EngramKeyView{
                locked_keys->data()+size_t(slice.first-(band_first-run_bands[bi]))*w.engram_runtime->key_floats(),
                size_t(slice.count)*w.engram_runtime->key_floats(),engram_layer}:DeepSeek4EngramKeyView{};
            band.engram_keys_layer=engram_ahead.layer_scoped() && engram_layer>=0?engram_layer:-1;
            band.engram_keys_shared = !engram_ahead.active() ? nullptr : &band_keys_shared[bi];
            cache.layer_major_band = &band;
            const float * input = il == 0 ? embed + (size_t) first * n_embd
                                : device_residual ? nullptr
                                                  : residual.data() + (size_t) first * hc_dim;
            bool device_output_written=false;
            band.device_output_written=monolithic ? &device_output_written : nullptr;
            ok = deepseek4_step_layer_range(
                backend, device, w, cache, band_out, input, count, pos, il, il + 1,
                il + 1 == w.n_layer && bi + 1 == run_bands.size() ? last_logits : nullptr,
                token_ids + first, telemetry,
                /*allow_decode_graph_reuse=*/true, /*verify_hooks=*/nullptr,
                moe_hybrid, expert_runtime, routing_stats);
            cache.layer_major_band = nullptr;
            if (!ok || (!device_output_written && band_out.size() != (size_t) count * hc_dim)) {
                std::fprintf(stderr, "[deepseek4] layer-major prefill failed at layer %d pos %d\n", il, pos);
                ok = false;
                break;
            }
            if (!device_residual) {
                std::memcpy(residual.data() + (size_t) first * hc_dim, band_out.data(),
                            band_out.size() * sizeof(float));
            }
            if(engram_ahead.layer_scoped() && engram_layer>=0) {
                ggml_backend_synchronize(backend);
                band.pinned_engram_keys={};band.pinned_engram_owner.reset();locked_keys.reset();
                released_layer_keys+=engram_ahead.release_band(engram_layer,bi);
            }
            if(!pinned_hc)std::copy(band_pre.begin(),band_pre.end(),pre.begin()+ptrdiff_t(first)*n_hc);
            first += count;
        }
        if(released_layer_keys)std::fprintf(stderr,"[ds41-engram-keys] layer=%d released %.1f MiB after use\n",il,released_layer_keys/1048576.0);
        cache.layers[(size_t)il].swa_floor = saved_floor;
        if(ok && il==0 && band.device_only_boundary) {
            ggml_backend_synchronize(backend);
            const size_t bytes=band_out.capacity()*sizeof(float);
            std::vector<float>().swap(band_out);
            std::fprintf(stderr,"[ds41-boundary] released %.1f MiB host boundary after layer0\n",bytes/1048576.0);
        }
        if(ok && il==0 && release_embed) {
            // Every numerical band now owns its residual. No later layer reads
            // embed; ensure no queued device copy still refers to its storage.
            ggml_backend_synchronize(backend);
            const size_t bytes=size_t(n_tokens)*n_embd*sizeof(float);
            if(release_pinned_embed)release_pinned_embed();
            else std::vector<float>().swap(*releasable_embed);
            embed=nullptr;
            std::fprintf(stderr,"[ds41-prompt-embed] released %.1f MiB after layer0\n",bytes/1048576.0);
        }

        if (ok && release_engram_keys && il == last_engram_layer) {
            // All applies completed synchronously; later layers depend on
            // their residuals, not on the CPU table rows themselves.
            const size_t released = engram_ahead.release_consumed();
            std::fprintf(stderr, "[ds41-engram-keys] released %.1f MiB after layer%d\n",
                         released / 1048576.0, il);
        }
        // Diagnostic only: compare the same retained absolute rows across
        // full and dependency-pruned passes, including staggered HC state.
        const char * dump_prefix = std::getenv("LUCE_DS41_LAYER_STATE_PREFIX");
        if (ok && dump_prefix && *dump_prefix) {
            const bool wide = ds4_env_flag("LUCE_DS41_LAYER_STATE_WIDE");
            if (wide && (il < 20 || il > 24)) continue;
            const int rows = std::min(wide ? 256 : 8, suffix_rows);
            std::vector<float> sample((size_t) rows * hc_dim);
            if (device_residual && !(il + 1 == w.n_layer && last_logits)) {
                ok = ds4_residual_rows_copy(device_residual, n_tokens - rows,
                                            rows, sample.data(), false);
            } else {
                const float * source = device_residual
                    ? band_out.data() + band_out.size() - sample.size()
                    : residual.data() + (size_t)(n_tokens - rows) * hc_dim;
                std::copy(source, source + sample.size(), sample.begin());
            }
            auto dump = [&](const char * kind, const void * data, size_t count) {
                char suffix[64];
                std::snprintf(suffix, sizeof(suffix), "-layer%02d-%s.bin", il, kind);
                const std::string path = std::string(dump_prefix) + suffix;
                FILE * file = std::fopen(path.c_str(), "wbx");
                if (!file) return false;
                const bool written = std::fwrite(data, sizeof(float), count, file) == count;
                const int closed = std::fclose(file);
                return written && closed == 0;
            };
            ok = ok && dump("hc", sample.data(), sample.size()) &&
                 dump("pre", pre_values + (size_t)(n_tokens - rows) * n_hc,
                      (size_t)rows * n_hc);
            if (ok && wide && cache.layer_range_cache) {
                ggml_tensor * selections = cache.layer_range_cache->index_selection.rows;
                if (selections) {
                    std::vector<int32_t> selected((size_t)rows * selections->ne[0]);
                    ggml_backend_tensor_get(selections, selected.data(),
                        (size_t)(n_tokens - rows) * selections->nb[1],
                        selected.size() * sizeof(int32_t));
                    ok = dump("selection", selected.data(), selected.size());
                }
            }
            if (!ok) std::fprintf(stderr, "[deepseek4] layer-state diagnostic failed at %d\n", il);
        }
    }
    if (band.pipeline) ok = ds4_pipeline_finish_all(pipeline_state, backend, ok);
    if (ok && tail) {
        // tail->rows on entry: how many trailing rows to hand back (0 = the
        // whole last band).
        const int rows = tail->rows > 0 ? std::min(tail->rows, n_tokens) : run_bands.back();
        const int first = n_tokens - rows;
        tail->rows = rows;
        tail->selection_first = first;
        tail->selection_columns = n_tokens;
        tail->residual.resize((size_t) rows * hc_dim);
        if (device_residual) {
            ok = ds4_residual_rows_copy(device_residual, first, rows, tail->residual.data(),
                                        /*to_device=*/false);
        } else {
            std::memcpy(tail->residual.data(), residual.data() + (size_t) first * hc_dim,
                        sizeof(float) * tail->residual.size());
        }
        if (ok && device_residual && last_logits && n_run_layers == w.n_layer) {
            // The logits-producing final band returns HC in band_out instead
            // of updating device_residual. Earlier bands remain coherent on
            // device; overlay only this last band's requested host rows.
            const size_t final_rows = band_out.size() / size_t(hc_dim);
            if (!final_rows || final_rows > size_t(n_tokens) ||
                band_out.size() % size_t(hc_dim)) {
                ok = false;
            } else {
                const int final_first = n_tokens - int(final_rows);
                const int overlap = std::max(first, final_first);
                std::memcpy(tail->residual.data() + size_t(overlap - first) * hc_dim,
                            band_out.data() + size_t(overlap - final_first) * hc_dim,
                            size_t(n_tokens - overlap) * hc_dim * sizeof(float));
            }
        }
        tail->pre.assign(pre_values+size_t(first)*n_hc,pre_values+pre_count);
    }
    // The context after the whole prompt, as a chunked prefill leaves it.
    cache.engram_tokens = context_before;
    for (int t = std::max(0, n_tokens - DeepSeek4EngramTokens::kSize); t < n_tokens; ++t) {
        cache.engram_tokens.put(kv_start + t, token_ids[t]);
    }
    cache.cur_pos = kv_start + n_tokens;
    return ok;
}

DeepSeek4LayerGeometry deepseek4_layer_geometry(const DeepSeek4Weights & w, int layer) {
    const uint32_t ratio = (layer >= 0 && (size_t) layer < w.compress_ratios.size())
        ? w.compress_ratios[(size_t) layer] : 0;
    return deepseek4_layer_geometry_from_ratio(
        ratio, w.head_dim, w.n_swa, w.n_indexer_head_dim,
        deepseek4_is_kv_source(w, layer), deepseek4_is_index_source(w, layer));
}

std::vector<DeepSeek4LayerGeometry> deepseek4_layer_geometries(const DeepSeek4Weights & w) {
    std::vector<DeepSeek4LayerGeometry> out;
    out.reserve((size_t) std::max(0, w.n_layer));
    for (int il = 0; il < w.n_layer; ++il) out.push_back(deepseek4_layer_geometry(w, il));
    return out;
}

bool deepseek4_define_cache(const DeepSeek4Weights &w, int max_ctx, DeepSeek4Cache &out) {
    if (out.ctx || out.buf || out.layer_range_cache || max_ctx <= 0) return false;
    out.n_layer = w.n_layer;
    out.max_ctx = max_ctx;
    out.cur_pos = 0;
    out.layers.resize(w.n_layer);

    ggml_init_params ctx_params{};
    ctx_params.mem_size = ggml_tensor_overhead() * (size_t)(w.n_layer * 9 + 8) + 4096;
    ctx_params.no_alloc = true;
    out.ctx = quality_ggml_init(ctx_params);
    if (!out.ctx) {
        return false;
    }

    for (int il = 0; il < w.n_layer; ++il) {
        DeepSeek4LayerCache & lc = out.layers[il];
        const DeepSeek4LayerGeometry g = deepseek4_layer_geometry(w, il);

        lc.raw_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, g.head_dim, g.raw_rows);
        char name[64];
        std::snprintf(name, sizeof(name), "ds4_raw_kv_%d", il);
        ggml_set_name(lc.raw_kv, name);

        lc.n_comp = 0;
        lc.n_index_comp = 0;

        // Readers of a shared compressed cache (V4.1) allocate nothing beyond
        // the raw ring; they reach the source's rows through ds4_comp_cache().
        if (!g.has_comp) {
            continue;
        }

        const int64_t comp_cap = g.comp_capacity(max_ctx);
        lc.comp_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, g.head_dim, comp_cap);
        std::snprintf(name, sizeof(name), "ds4_comp_kv_%d", il);
        ggml_set_name(lc.comp_kv, name);

        if (g.has_comp_state()) {
            lc.attn_compressor.state_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows);
            lc.attn_compressor.state_score = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows);
            std::snprintf(name, sizeof(name), "ds4_comp_state_kv_%d", il);
            ggml_set_name(lc.attn_compressor.state_kv, name);
            std::snprintf(name, sizeof(name), "ds4_comp_state_score_%d", il);
            ggml_set_name(lc.attn_compressor.state_score, name);
        }

        if (g.has_index) {
            lc.index_comp_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, g.index_dim, comp_cap);
            std::snprintf(name, sizeof(name), "ds4_index_comp_kv_%d", il);
            ggml_set_name(lc.index_comp_kv, name);
            if (g.has_index_state()) {
                lc.indexer_compressor.state_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32,
                                                                    g.index_state_width, g.index_state_rows);
                lc.indexer_compressor.state_score = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32,
                                                                       g.index_state_width, g.index_state_rows);
                std::snprintf(name, sizeof(name), "ds4_index_state_kv_%d", il);
                ggml_set_name(lc.indexer_compressor.state_kv, name);
                std::snprintf(name, sizeof(name), "ds4_index_state_score_%d", il);
                ggml_set_name(lc.indexer_compressor.state_score, name);
            }
        }
    }

    out.hc_state = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, deepseek4_hc_state_elements(w));
    ggml_set_name(out.hc_state, "ds4_hc_state");

    return true;
}

bool create_deepseek4_cache(ggml_backend_t backend,
                             const DeepSeek4Weights & w,
                             int max_ctx,
                             DeepSeek4Cache & out, int selection_columns) {
    if (out.ctx || out.buf || out.layer_range_cache || selection_columns < 0) return false;
    std::optional<ScopedPinnedGgmlEnvironment> pinned_context_environment;
    if(w.adaptive_runtime)pinned_context_environment.emplace(backend,w.adaptive_runtime->owner_metadata_pool());
    if(!luce::deepseek4::diagnostic_cache_context_allowed(w.admitted_diagnostic_max_context,max_ctx)) {
        std::fprintf(stderr,"[deepseek4] cache context exceeds admitted short diagnostic plan\n");
        return false;
    }
    if (!deepseek4_define_cache(w, max_ctx, out)) return false;
    out.allocation_generation = luce::deepseek4::next_cache_allocation_generation();

    out.buf = quality_alloc_ctx(out.ctx, backend);
    if (!out.buf) {
        quality_ggml_free(out.ctx);
        out.ctx = nullptr;
        return false;
    }

    ggml_backend_buffer_clear(out.buf, 0);
    size_t total_bytes = ggml_backend_buffer_get_size(out.buf);
    // Legacy layer-major callers retain a column per context token. The
    // adaptive stager explicitly supplies its bounded band width: shared
    // index selections live across layers within that band, not across bands.
    if (w.shared_index_topk) {
        if (!out.layer_range_cache) out.layer_range_cache = new DeepSeek4LayerRangeCache();
        Ds4IndexSelectionStore & store = out.layer_range_cache->index_selection;
        if (!store.ensure(backend, w, selection_columns ? selection_columns : max_ctx)) {
            std::fprintf(stderr, "[deepseek4] index selection store allocation failed (ctx=%d)\n", max_ctx);
            return false;
        }
        total_bytes += ggml_nbytes(store.rows);
    }
    std::fprintf(stderr, "[deepseek4] KV cache: %.1f MB for ctx=%d\n",
                 (double)total_bytes / (1024.0 * 1024.0), max_ctx);
    return true;
}

void deepseek4_release_cache_graphs(DeepSeek4Cache & c) {
    luce::deepseek4::retire_owned_cache_graphs(ds4_layer_major_graph_caches,&c,
        [](Ds4LayerMajorGraphCache &graph){graph.destroy();});
    delete c.layer_range_cache;c.layer_range_cache=nullptr;
}

void free_deepseek4_cache(DeepSeek4Cache & c) {
    if(auto store=c.graph_workspaces.lock())store->visit_quiescent([](void*p,void*argument){
        auto&workspace=*static_cast<Ds4LayerMajorWorkspace*>(p);
        if(workspace.backend)ggml_backend_synchronize(workspace.backend);
        luce::deepseek4::retire_owned_cache_graphs(workspace.graphs,static_cast<DeepSeek4Cache*>(argument),[](Ds4LayerMajorGraphCache&g){g.destroy();});
    },&c);
    c.graph_workspaces.reset();
    // Captured layer-major nodes bind this allocation's KV tensors. Retire
    // them before freeing either metadata or payload, on the owning executor.
    luce::deepseek4::retire_owned_cache_graphs(
        ds4_layer_major_graph_caches, &c,
        [](Ds4LayerMajorGraphCache &graph) { graph.destroy(); });
    c.allocation_generation = 0;
    delete c.layer_range_cache;
    c.layer_range_cache = nullptr;
    if (c.ctx) { quality_ggml_free(c.ctx); c.ctx = nullptr; }
    if (c.buf) { quality_buffer_free(c.buf); c.buf = nullptr; }
    c.layers.clear();
    c.hc_state = nullptr;
}

void reset_deepseek4_cache(DeepSeek4Cache & c) {
    c.cur_pos = 0;
    c.engram_tokens.reset();
    for (DeepSeek4LayerCache & lc : c.layers) {
        lc.n_comp = 0;
        lc.n_index_comp = 0;
    }
    if (c.buf) {
        ggml_backend_buffer_clear(c.buf, 0);
    }
}

void deepseek4_quality_prepare_seed(DeepSeek4Cache &cache) {
    if (!sequence_quality_allocation)
        throw std::logic_error("quality seed retirement requires private allocation scope");
    auto *runtime = cache.layer_range_cache;
    if (!runtime) return;
    if (runtime->backend) ggml_backend_synchronize(runtime->backend);
    // Reproducible private q1 graphs must not coexist with the next seed's
    // 160MiB metadata arena. Persistent KV/HC/compressor/history are untouched.
    runtime->prepare_for_new_prefill();
}

void deepseek4_release_prefill_scratch(
        DeepSeek4Cache & c,
        MoeHybridStorage * moe_hybrid) {
    if(auto store=c.graph_workspaces.lock())store->visit_quiescent([](void*p,void*){static_cast<Ds4LayerMajorWorkspace*>(p)->retire();},nullptr);
    DeepSeek4LayerRangeCache * runtime = c.layer_range_cache;
    ggml_backend_t primary_backend = runtime ? runtime->backend : nullptr;
    ggml_backend_t cold_backend = moe_hybrid ? moe_hybrid->cold_backend : nullptr;

    // The last owner/attention graph can still be executing asynchronously.
    // All arenas below are backend allocations, so synchronize both owners
    // before destroying either side.
    if (primary_backend) {
        ggml_backend_synchronize(primary_backend);
    }
    if (cold_backend && cold_backend != primary_backend) {
        ggml_backend_synchronize(cold_backend);
    }

    size_t free_before = 0;
    size_t total_bytes = 0;
    if (runtime && runtime->device >= 0) {
        ggml_backend_cuda_get_device_memory(
            runtime->device, &free_before, &total_bytes);
    }

    if (runtime) {
        runtime->release_prefill_scratch();
    }
    if (runtime && ds4_layer_major_shared_owner == runtime->owner_ctx) {
        if (ds4_layer_major_shared_alloc) {
            quality_gallocr_free(ds4_layer_major_shared_alloc);
            ds4_layer_major_shared_alloc = nullptr;
        }
        ds4_layer_major_shared_owner = nullptr;
        ds4_layer_major_shared_backend = nullptr;
    }
    if (runtime && ds4_layer_major_meta_owner == runtime->owner_ctx) {
        quality_retire_host_vector(ds4_layer_major_meta_arena);
        ds4_layer_major_meta_owner = nullptr;
    }
    if (moe_hybrid) {
        if (moe_hybrid->prefill_route_alloc) {
            quality_gallocr_free(moe_hybrid->prefill_route_alloc);
            moe_hybrid->prefill_route_alloc = nullptr;
        }
        if (moe_hybrid->prefill_hot_alloc) {
            quality_gallocr_free(moe_hybrid->prefill_hot_alloc);
            moe_hybrid->prefill_hot_alloc = nullptr;
        }
        if (moe_hybrid->prefill_cold_alloc) {
            quality_gallocr_free(moe_hybrid->prefill_cold_alloc);
            moe_hybrid->prefill_cold_alloc = nullptr;
        }
    }

    static const bool report_release = [] {
        const char * value = std::getenv("LUCE_DS4_TIMING");
        return value != nullptr && value[0] != '\0' &&
               std::strcmp(value, "0") != 0;
    }();
    if (report_release && runtime && runtime->device >= 0) {
        size_t free_after = 0;
        ggml_backend_cuda_get_device_memory(
            runtime->device, &free_after, &total_bytes);
        std::fprintf(stderr,
                     "[deepseek4] released prefill scratch: "
                     "primary free %.1f->%.1f MiB\n",
                     free_before / (1024.0 * 1024.0),
                     free_after / (1024.0 * 1024.0));
    }
}

std::vector<int> deepseek4_pipeline_parts(const std::vector<int> & bands, int pipeline_bands) {
    constexpr int kMinPartRows = 64;  // the grouped MoE kernels' minimum
    const int per_band = std::max(2, pipeline_bands);
    std::vector<int> parts;
    for (int c : bands) {
        const int n = std::max(1, std::min(per_band, c / kMinPartRows));
        for (int p = 0; p < n; ++p) parts.push_back(c / n + (p < c % n ? 1 : 0));
    }
    return parts;
}

int deepseek4_prefill_pipeline_bands() {
    static const int bands = [] {
        const char * v = std::getenv("LUCE_DS4_PREFILL_PIPELINE");
        return v && *v ? std::max(0, std::atoi(v)) : 0;
    }();
    return bands;
}

void deepseek4_release_retry_scratch(DeepSeek4Cache & c,
                                     MoeHybridStorage * moe_hybrid) {
    deepseek4_release_prefill_scratch(c, moe_hybrid);
    if (c.layer_range_cache) c.layer_range_cache->prepare_for_new_prefill();
    if (moe_hybrid) moe_hybrid->release_graph_caches();
}

void deepseek4_release_image_scratch(DeepSeek4Cache & c,
                                     MoeHybridStorage * moe_hybrid) {
    deepseek4_release_prefill_scratch(c, moe_hybrid);
    delete c.layer_range_cache;
    c.layer_range_cache = nullptr;
    if (moe_hybrid) moe_hybrid->release_graph_caches();
}

}  // namespace luce::common

// ══════════════════════════════════════════════════════════════════════
//  DSpark drafter forward graph (appended to deepseek4_graph.cpp so it can
//  reuse the file-static DS4 sub-builders: build_rms_norm, build_tail_rope_*,
//  build_moe_ffn, build_shared_ffn). See deepseek4_dspark.h for the contract.
//
//  Mirrors deepseek-ai/DeepSeek-V4-Flash-DSpark inference/model.py:
//    forward_embed -> main_x = main_norm(main_proj(cat[h40,h41,h42]))
//    per layer (DSparkBlock): HC-pre (per block position) -> attn_norm ->
//      DSparkAttention (bidirectional over [ctx main-KV ++ block-KV]) ->
//      HC-post ; HC-pre -> ffn_norm -> MoE -> HC-post
//    tail: hc_head collapse -> out_norm  (input to the tied lm_head + Markov)
//
//  The ggml_ds4_hc_* ops are single-token, so HC-pre/HC-post run per block
//  position; attention batches all block positions together (bidirectional).
// ══════════════════════════════════════════════════════════════════════

#include "deepseek4_dspark.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace luce::common {

namespace {

// Qualification-only direct reference arithmetic; production defaults stay unchanged.
static bool dspark_reference_linears() {
    static const bool enabled = ds4_env_flag("LUCE_DS41_DSPARK_REFERENCE_LINEAR");
    return enabled;
}

static ggml_tensor * dspark_bf16_round(ggml_context *ctx, ggml_tensor *value) {
    return dspark_reference_linears()
        ? ggml_cast(ctx, ggml_cast(ctx, value, GGML_TYPE_BF16), GGML_TYPE_F32) : value;
}

// F32 graph transport contains the reference's BF16-rounded dequantized values.
static ggml_tensor * dspark_reference_fp8_qat(ggml_context *ctx, ggml_tensor *value) {
    static const bool enabled = ds4_env_flag("LUCE_DS41_DSPARK_REFERENCE_QAT");
    return (enabled || dspark_reference_linears())
        ? ggml_ds41_dspark_fp8_qat(ctx, ggml_cont(ctx, value)) : value;
}

// Use the existing NORMAL/TAIL RoPE operator with its reserved final parameter.
// Only DSpark private reference qualification sets it; main-model nodes stay zero.
static ggml_tensor * dspark_reference_rope(ggml_tensor *rope) {
    if (dspark_reference_linears()) {
        const int32_t reference_fp32 = 1;
        static_assert(GGML_MAX_OP_PARAMS >= 16 * sizeof(int32_t));
        ggml_tensor *operation = rope;
        while (operation->op == GGML_OP_RESHAPE || operation->op == GGML_OP_VIEW)
            operation = operation->src[0];
        if (operation->op != GGML_OP_ROPE)
            throw std::logic_error("DSpark reference precision requires a RoPE operation");
        operation->op_params[15] = reference_fp32;
    }
    return rope;
}

static ggml_tensor * dspark_linear_input(ggml_context *ctx, const DSparkDrafter &d, ggml_tensor *weight, ggml_tensor *input) {
    if (!dspark_reference_linears()) return input;
    input = dspark_bf16_round(ctx, input);
    return dspark_requires_fp8_input(d.fp8_activation_origins,weight)
        ? ggml_ds41_dspark_fp8_qat(ctx, ggml_cont(ctx, input)) : input;
}

static ggml_tensor * dspark_linear(ggml_context *ctx, const DSparkDrafter &d, ggml_tensor *weight, ggml_tensor *input) {
    return dspark_bf16_round(ctx, ggml_mul_mat(ctx, weight, dspark_linear_input(ctx, d, weight, input)));
}

static ggml_tensor * dspark_norm(ggml_context *ctx, ggml_tensor *input, ggml_tensor *weight, float eps) {
    return dspark_bf16_round(ctx, build_rms_norm(ctx, input, weight, eps));
}

static ggml_tensor * dspark_main_projection_input(ggml_context *ctx,ggml_tensor *value,float eps) {
    static const bool normalize=[] {
        const char *raw=std::getenv("LUCE_DS41_DSPARK_INPUT_RMS");
        return !raw || std::strcmp(raw,"0")!=0;
    }();
    return normalize ? ggml_rms_norm(ctx,value,eps) : value;
}

// Private reference port only. Keep the main model's FFN graph and kernels unchanged.
static ggml_tensor * dspark_reference_ffn(ggml_context *ctx, ggml_tensor *cur,
        const DSparkDrafter &d, const DeepSeek4Layer &L, int tokens) {
    const auto &w=d.core;
    auto routing = build_moe_routing(ctx, cur, w, L, tokens, nullptr);
    const int used = int(routing.selected->ne[0]);
    auto *shared_input = dspark_linear_input(ctx, d, L.ffn_gate_shexp, cur);
    auto *shared_gate = dspark_bf16_round(ctx, ggml_mul_mat(ctx, L.ffn_gate_shexp, shared_input));
    auto *shared_up = dspark_bf16_round(ctx, ggml_mul_mat(ctx, L.ffn_up_shexp, shared_input));
    auto *shared_mid = build_clamped_swiglu(ctx, shared_gate, shared_up, w.swiglu_clamp_exp);
    auto *shared = dspark_linear(ctx, d, L.ffn_down_shexp, shared_mid);

    auto *expert_input = dspark_linear_input(ctx, d, L.ffn_gate_exps, cur);
    expert_input = ggml_reshape_3d(ctx, expert_input, w.n_embd, 1, tokens);
    auto *gate = ggml_mul_mat_id(ctx, L.ffn_gate_exps, expert_input, routing.selected);
    auto *up = ggml_mul_mat_id(ctx, L.ffn_up_exps, expert_input, routing.selected);
    ggml_mul_mat_set_mixed_mmq(gate, w.mixed_mmq_policy);
    ggml_mul_mat_set_mixed_mmq(up, w.mixed_mmq_policy);
    gate = dspark_bf16_round(ctx, ggml_reshape_3d(ctx, gate, w.n_ff_exp, used, tokens));
    up = dspark_bf16_round(ctx, ggml_reshape_3d(ctx, up, w.n_ff_exp, used, tokens));
    auto *mid = build_clamped_swiglu(ctx, gate, up, w.swiglu_clamp_exp);
    // Official Expert.forward weights the FP32 product before BF16 conversion
    // and down-projection quantization, not the completed down result.
    auto *weights = ggml_reshape_3d(ctx, routing.weights, 1, used, tokens);
    mid = ggml_mul(ctx, mid, weights);
    mid = dspark_linear_input(ctx, d, L.ffn_down_exps, mid);
    auto *down = ggml_mul_mat_id(ctx, L.ffn_down_exps, mid, routing.selected);
    ggml_mul_mat_set_mixed_mmq(down, w.mixed_mmq_policy);
    down = dspark_bf16_round(ctx, ggml_reshape_3d(ctx, down, w.n_embd, used, tokens));
    down = ggml_cont(ctx, ggml_permute(ctx, down, 1, 0, 2, 3));
    auto *routed = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, down), w.n_embd, tokens);
    return dspark_bf16_round(ctx, ggml_add(ctx, routed, shared));
}

// Fresh MLA attention for the drafter: no KV cache, no compression. The 5
// block queries attend over an explicit [ctx main-context KV ++ block KV]
// tensor with full (bidirectional) visibility, plus the learned per-head sink.
static ggml_tensor * build_dspark_attention(
        ggml_context * ctx,
        ggml_tensor * cur,      // [n_embd, block]  (post attn_norm)
        ggml_tensor * main_x,   // [n_embd, ctx_len] (post main_norm, shared)
        ggml_tensor * cached_ctx_kv, // optional [head_dim, ctx_len], already normed+RoPE
        const DSparkDrafter & d,
        const DeepSeek4Layer & L,
        int ctx_len,
        ggml_tensor * pos_block,   // I32[block]    absolute positions committed..committed+block-1
        ggml_tensor * neg_block,   // I32[block]    -(block positions)
        ggml_tensor * pos_ctx,     // I32[ctx_len]  absolute positions committed-ctx_len..committed-1
        ggml_tensor * attn_mask,   // F32[ctx_len+block], 0 or -inf
        bool flash,                // D=512 flash kernel instead of BLAS products
        ggml_tensor ** flash_mask_cache = nullptr,  // the F16 flash mask, shared by the layers
        int head_begin = 0,        // cluster split: this rank's heads; the result is
        int head_count = 0,       // then a partial sum over its output groups
        const std::function<void(const std::string &, ggml_tensor *)> &tap = {}) {
    const auto &w=d.core;
    const int head_dim  = w.head_dim;
    const int n_head_all = w.n_head;
    const bool head_split = head_count > 0 && head_count != n_head_all;
    const int n_head    = head_split ? head_count : n_head_all;
    const int n_rot     = w.n_rot;
    const int n_lora_o  = w.n_lora_o;
    const int n_out_group = w.n_out_group;
    const int block     = (int) cur->ne[1];
    const float eps     = w.rms_eps;
    // DSparkAttention has compress_ratio==0 -> base RoPE, YaRN disabled.
    const float rope_freq = w.rope_freq_base;
    const float rope_scale = 1.0f, rope_ext = 0.0f, rope_attn = 1.0f;
    const int rope_orig = (int) w.rope_orig_ctx;

    auto debug = [&](const char *name, ggml_tensor *value) { if (tap) tap(name, value); };

    // ── Q path (block queries) ──────────────────────────────────────
    ggml_tensor * qr = dspark_norm(ctx, dspark_linear(ctx, d, L.attn_q_a, cur), L.attn_q_a_norm, eps);
    debug("qr", qr);
    ggml_tensor * q_b_w = head_split
        ? ggml_view_2d(ctx, L.attn_q_b, L.attn_q_b->ne[0], (int64_t) n_head * head_dim,
                       L.attn_q_b->nb[1], (size_t) head_begin * head_dim * L.attn_q_b->nb[1])
        : L.attn_q_b;
    ggml_tensor * sinks = L.attn_sinks && head_split
        ? ggml_view_1d(ctx, L.attn_sinks, n_head, (size_t) head_begin * ggml_element_size(L.attn_sinks))
        : L.attn_sinks;
    ggml_tensor * q = dspark_linear(ctx, d, q_b_w, qr);               // [n_head*head_dim, block]
    q = ggml_reshape_3d(ctx, q, head_dim, n_head, block);
    debug("q_b", q);
    if (w.attn_q_head_norm) {
        q = ggml_rms_norm(ctx, q, eps);                           // per-head unweighted (V4)
    }
    q = dspark_reference_rope(build_tail_rope_3d(ctx, q, pos_block, n_rot, head_dim, n_head, block,
                           rope_freq, rope_scale, rope_ext, rope_attn,
                           w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig));

    q = dspark_bf16_round(ctx, q);
    debug("q_rope", q);

    // ── KV: block positions ─────────────────────────────────────────
    ggml_tensor * kv_b = dspark_norm(ctx, dspark_linear(ctx, d, L.attn_kv, cur), L.attn_kv_a_norm, eps);
    kv_b = dspark_reference_rope(build_tail_rope_2d(ctx, kv_b, pos_block, n_rot, head_dim, block,
                              rope_freq, rope_scale, rope_ext, rope_attn,
                              w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig));

    kv_b=dspark_reference_fp8_qat(ctx,kv_b);
    debug("kv_block", kv_b);

    // ── KV: context positions (from shared main_x) ──────────────────
    ggml_tensor * kv_attn = kv_b;
    int n_attn = block;
    if (ctx_len > 0) {
        ggml_tensor * kv_c = cached_ctx_kv;
        if (!kv_c) {
            kv_c = dspark_norm(ctx, dspark_linear(ctx, d, L.attn_kv, main_x), L.attn_kv_a_norm, eps);
            kv_c = dspark_reference_rope(build_tail_rope_2d(ctx, kv_c, pos_ctx, n_rot, head_dim, ctx_len,
                                      rope_freq, rope_scale, rope_ext, rope_attn,
                                      w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig));
        }
        // Cached context already went through the same reference QAT stage.
        if(!cached_ctx_kv)kv_c=dspark_reference_fp8_qat(ctx,kv_c);
        debug("kv_context", kv_c);
        kv_attn = ggml_concat(ctx, kv_c, kv_b, 1);               // [head_dim, ctx_len+block]
        n_attn = ctx_len + block;
    }

    ggml_tensor * context = nullptr;
    if (flash) {
        // The same scores, sink softmax and value product in the DS4 D=512
        // kernel (one shared latent head is both key and value).
        ggml_tensor * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);          // [head_dim, block, n_head]
        ggml_tensor * kv_fa = ggml_reshape_3d(ctx, kv_attn, head_dim, n_attn, 1);
        ggml_tensor * mask_fa = nullptr;
        if (attn_mask) {
            // Every layer attends over the same rows: build the F16 mask once.
            if (flash_mask_cache && *flash_mask_cache &&
                (*flash_mask_cache)->ne[0] == n_attn && (*flash_mask_cache)->ne[1] == block) {
                mask_fa = *flash_mask_cache;
            } else {
                mask_fa = ggml_cast(ctx, ggml_repeat(ctx, ggml_reshape_2d(ctx, attn_mask, n_attn, 1),
                                                     ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_attn, block)),
                                    GGML_TYPE_F16);
                if (flash_mask_cache) *flash_mask_cache = mask_fa;
            }
        }
        context = ggml_flash_attn_ext(ctx, q_fa, kv_fa, kv_fa, mask_fa,
                                      1.0f / sqrtf((float) head_dim), 0.0f, 0.0f);
        if (sinks) {
            ggml_flash_attn_ext_add_sinks(context, sinks);
        }
        ggml_flash_attn_ext_set_prec(context, GGML_PREC_F32);
        ggml_flash_attn_ext_set_ds4_sparse(context, n_attn, n_attn, 0, 32);
    }

    // ── Scores + sink softmax (full visibility, no causal mask) ─────
    if (!context) {
        ggml_tensor * q_flat = ggml_reshape_2d(ctx, q, head_dim, n_head * block);
        ggml_tensor * scores = ggml_mul_mat(ctx, kv_attn, q_flat);    // [n_attn, n_head*block]
        scores = ggml_scale(ctx, scores, 1.0f / sqrtf((float) head_dim));
        if (attn_mask) {
            // Runtime mask keeps a fixed n_swa-wide graph mathematically
            // equivalent to the shorter valid prompt window. Padded context
            // columns receive -inf; block columns remain visible.
            scores = ggml_add(ctx, scores, ggml_repeat(ctx, attn_mask, scores));
        }
        ggml_tensor * probs = nullptr;
        if (sinks) {
            ggml_tensor * sink = ggml_reshape_2d(ctx, sinks, 1, n_head);
            ggml_tensor * sink_shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head * block);
            sink = ggml_repeat(ctx, sink, sink_shape);
            ggml_tensor * sws = ggml_concat(ctx, scores, sink, 0);    // [n_attn+1, n_head*block]
            ggml_tensor * pws = ggml_soft_max(ctx, sws);
            probs = ggml_view_2d(ctx, pws, n_attn, n_head * block, pws->nb[1], 0);
        } else {
            probs = ggml_soft_max(ctx, scores);
        }

        // ── Context, inverse RoPE, grouped low-rank output ──────────────
        ggml_tensor * kv_T = ggml_cont(ctx, ggml_transpose(ctx, kv_attn));  // [n_attn, head_dim]
        context = ggml_mul_mat(ctx, kv_T, probs);                           // [head_dim, n_head*block]
    }
    context = dspark_bf16_round(ctx, context);
    context = ggml_reshape_3d(ctx, context, head_dim, n_head, block);
    debug("attention_raw", context);
    context = dspark_reference_rope(build_tail_rope_3d(ctx, context, neg_block, n_rot, head_dim, n_head, block,
                                 rope_freq, rope_scale, rope_ext, rope_attn,
                                 w.rope_yarn_beta_fast, w.rope_yarn_beta_slow, rope_orig));
    context=dspark_reference_fp8_qat(ctx,context);
    debug("attention_post_qat", context);
    ggml_tensor * attn_out = ggml_reshape_2d(ctx, context, head_dim * n_head, block);
    const int heads_per_group = n_head_all / n_out_group;
    const int group_dim = head_dim * heads_per_group;
    const int n_groups = head_split ? n_head / heads_per_group : n_out_group;
    const int group_first = head_split ? head_begin / heads_per_group : 0;
    attn_out = ggml_reshape_3d(ctx, attn_out, group_dim, n_groups, block);
    attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3));  // [group_dim, block, n_groups]
    ggml_tensor * out_a_3d = ggml_reshape_3d(ctx, L.attn_output_a, group_dim, n_lora_o, n_out_group);
    if (head_split) {
        out_a_3d = ggml_view_3d(ctx, out_a_3d, group_dim, n_lora_o, n_groups,
                                out_a_3d->nb[1], out_a_3d->nb[2],
                                (size_t) group_first * out_a_3d->nb[2]);
    }
    ggml_tensor * attn_low = dspark_bf16_round(ctx, ggml_mul_mat(ctx, out_a_3d, attn_out));      // [n_lora_o, block, n_groups]
    attn_low = ggml_cont(ctx, ggml_permute(ctx, attn_low, 0, 2, 1, 3));  // [n_lora_o, n_groups, block]
    attn_low = ggml_reshape_2d(ctx, attn_low, n_lora_o * n_groups, block);
    debug("wo_a", attn_low);
    ggml_tensor * out_b_w = head_split
        ? ggml_view_2d(ctx, L.attn_output_b, (int64_t) n_lora_o * n_groups,
                       L.attn_output_b->ne[1], L.attn_output_b->nb[1],
                       ggml_row_size(L.attn_output_b->type, (int64_t) group_first * n_lora_o))
        : L.attn_output_b;
    return dspark_linear(ctx, d, out_b_w, attn_low);                         // [n_embd, block]
}

// Cluster split MoE: the router and its top-k run on every rank; each rank
// evaluates the routes that land on its experts (the others map to -1, which
// the MoE MMVQ skips and the masked combine drops) plus its slice of the
// shared expert. The result is this rank's partial of the FFN output.
static ggml_tensor * build_dspark_moe_split(ggml_context * ctx,
                                            ggml_tensor * cur,
                                            const DeepSeek4Weights & w,
                                            const DeepSeek4Layer & L,
                                            int n_tokens,
                                            ggml_tensor * expert_lut,    // I32 [1, n_expert, T]
                                            ggml_tensor * expert_valid,  // F32 [1, n_expert, T]
                                            int shexp_begin, int shexp_count) {
    const int n_embd = w.n_embd;
    const int n_ff_exp = w.n_ff_exp;
    Ds4MoeRouting routing = build_moe_routing(ctx, cur, w, L, n_tokens, nullptr);
    const int n_used = (int) routing.selected->ne[0];
    ggml_tensor * local_ids = ggml_reshape_2d(
        ctx, ggml_get_rows(ctx, expert_lut, routing.selected), n_used, n_tokens);
    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    ggml_tensor * gate_e = ggml_mul_mat_id(ctx, L.ffn_gate_exps, cur_3d, local_ids);
    ggml_tensor * up_e = ggml_mul_mat_id(ctx, L.ffn_up_exps, cur_3d, local_ids);
    ggml_mul_mat_set_mixed_mmq(gate_e, w.mixed_mmq_policy);
    ggml_mul_mat_set_mixed_mmq(up_e, w.mixed_mmq_policy);
    gate_e = ggml_reshape_3d(ctx, gate_e, n_ff_exp, n_used, n_tokens);
    up_e = ggml_reshape_3d(ctx, up_e, n_ff_exp, n_used, n_tokens);
    ggml_tensor * mid_e = build_clamped_swiglu(ctx, gate_e, up_e, w.swiglu_clamp_exp);
    ggml_tensor * down_e = ggml_mul_mat_id(ctx, L.ffn_down_exps, mid_e, local_ids);
    ggml_mul_mat_set_mixed_mmq(down_e, w.mixed_mmq_policy);
    down_e = ggml_reshape_3d(ctx, down_e, n_embd, n_used, n_tokens);
    ggml_tensor * routed = ggml_moe_combine_masked(ctx, down_e, routing.weights, expert_valid,
                                                   routing.selected);
    ggml_tensor * shared = build_shared_ffn_slice(ctx, cur, w, L, shexp_begin, shexp_count);
    return shared ? ggml_add(ctx, routed, shared) : nullptr;
}

// Read a small F32 GPU tensor (HC scale, [k]) into host floats.
static void ds4_read_f32(ggml_tensor * t, float * dst, int k) {
    if (t) ggml_backend_tensor_get(t, dst, 0, sizeof(float) * (size_t) k);
    else   for (int i = 0; i < k; i++) dst[i] = 0.0f;
}

}  // namespace

// ── Cached drafter graph ────────────────────────────────────────────────
// The drafter forward runs every spec step with identical topology (ctx_len
// is constant once the feature window fills at n_swa). Rebuilding the
// multi-thousand-node graph, zero-initializing a fresh 256 MB arena and
// re-planning gallocr each call used to cost more than the 3-layer compute
// itself (~63 ms/step). Cache the built graph keyed by (ctx_len, block,
// drafter instance) and re-set only the inputs per call.
struct DSparkContextKvState {
    uint64_t request_identity = 0;
    const void *drafter = nullptr;
    ggml_backend_t backend = nullptr;
    int end_pos = -1, valid = 0, win_cur = 0;
    ggml_context *win_ctx = nullptr;
    ggml_backend_buffer_t win_buf = nullptr;
    ggml_tensor *win[2] = {nullptr, nullptr};
    std::vector<float> host_kv;
    ~DSparkContextKvState() {
        // Session finish/destruction owns the final reference. Every queued
        // projection/copy must retire before these persistent windows are freed.
        if (backend && win_buf) ggml_backend_synchronize(backend);
        if (win_buf) ggml_backend_buffer_free(win_buf);
        if (win_ctx) ggml_free(win_ctx);
    }
};

size_t deepseek4_dspark_context_bytes(const DSparkDrafter &draft) {
    const auto bytes=dspark_projected_context_bytes({uint64_t(draft.core.head_dim),
        uint64_t(draft.core.n_swa),uint64_t(draft.core.n_layer)});
    if(bytes>SIZE_MAX)throw std::overflow_error("DSpark projected-window size overflow");
    return size_t(bytes);
}
size_t deepseek4_dspark_context_host_bytes(const DSparkDrafter &draft) {
    return deepseek4_dspark_context_bytes(draft)/2;
}
std::shared_ptr<DSparkContextKvState> create_deepseek4_dspark_context_state() {
    return std::make_shared<DSparkContextKvState>();
}

namespace {

// Cache DSpark context KV projections across speculative steps. Only newly
// committed target-feature columns are projected on the draft GPU, into a
// normed+RoPE KV window kept on that device.
// One projection graph for a given count of new columns.
struct DsparkContextKvGraph {
    int n_cols = -1;
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * inp_features = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * out = nullptr;   // [head_dim, n_cols, n_layer]
    void release() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
        *this = DsparkContextKvGraph{};
    }
};

struct DsparkContextKvProjector {
    DsparkContextKvProjector() = default;
    DsparkContextKvProjector(const DsparkContextKvProjector &) = delete;
    DsparkContextKvProjector &operator=(const DsparkContextKvProjector &) = delete;
    // Serving can execute on a worker whose TLS differs from the unloading
    // thread. Retire raw graph owners on that worker before its backend dies.
    ~DsparkContextKvProjector() { release(); }
    const void * drafter = nullptr;
    ggml_backend_t backend = nullptr;
    // A step projects accepted + 1 new columns, so the count changes from step
    // to step: one graph per count (slot = n_cols for 1..7, slot 0 for larger
    // counts such as the first full-window projection) instead of rebuilding
    // and re-planning one graph whenever the count differs from the last.
    static constexpr int kGraphSlots = int(DSparkContextProjectionGraphSlots);
    DsparkContextKvGraph graphs[kGraphSlots];

    // Graphs/staging are shared by the serialized execution domain. Persistent
    // projected history belongs to the request instead of being rebuilt with a
    // different GEMM shape whenever the scheduler selects another session.
    PinnedStage stage; // Serialized projection input staging, not request history.
    std::weak_ptr<DSparkContextKvState> active;
    std::shared_ptr<DSparkContextKvState> fallback;
    void release() {
        if (backend) ggml_backend_synchronize(backend);
        for (DsparkContextKvGraph & g : graphs) g.release();
        stage = PinnedStage{};
        active.reset();
        fallback.reset();
        drafter = nullptr;
        backend = nullptr;
    }
};

thread_local DsparkContextKvProjector g_dspark_ctx_kv;

static size_t dspark_projection_metadata_bytes() {
    return ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(4096, false);
}

static size_t dspark_projection_transport_bytes(const DsparkContextKvGraph &G) {
    return ggml_nbytes(G.inp_features) + ggml_nbytes(G.positions) + 4096;
}

// Payload-free topology definition shared by serving and startup sizing.
static bool dspark_build_context_projection_graph(DsparkContextKvGraph &G,
        const DSparkDrafter &d, int n_cols) {
    if (G.ctx) throw std::logic_error("context projection graph must be empty");
    const auto &w = d.core;
    const int fc_in = d.n_target_layers * w.n_embd;
    const int head_dim = w.head_dim;
    ggml_init_params ip{};
    ip.mem_size = dspark_projection_metadata_bytes();
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    G.ctx = ggml_init(ip);
    if (!G.ctx) return false;
    G.gf = ggml_new_graph_custom(G.ctx, 4096, false);
    G.inp_features = ggml_new_tensor_2d(
        G.ctx, GGML_TYPE_F32, fc_in, n_cols);
    ggml_set_input(G.inp_features);
    G.positions = ggml_new_tensor_1d(
        G.ctx, GGML_TYPE_I32, n_cols);
    ggml_set_input(G.positions);

    ggml_tensor * feature_norm =
        dspark_main_projection_input(G.ctx, G.inp_features, w.rms_eps);
    ggml_tensor * main_x = dspark_norm(
        G.ctx, dspark_linear(G.ctx, d, d.main_proj, feature_norm),
        d.main_norm, w.rms_eps);
    ggml_tensor * stacked = nullptr;
    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4Layer & L = w.layers[(size_t) il];
        ggml_tensor * kv = dspark_norm(
            G.ctx, dspark_linear(G.ctx, d, L.attn_kv, main_x),
            L.attn_kv_a_norm, w.rms_eps);
        kv = dspark_reference_rope(build_tail_rope_2d(
            G.ctx, kv, G.positions, w.n_rot, head_dim, n_cols,
            w.rope_freq_base, 1.0f, 0.0f, 1.0f,
            w.rope_yarn_beta_fast, w.rope_yarn_beta_slow,
            (int) w.rope_orig_ctx));
        kv=dspark_reference_fp8_qat(G.ctx,kv);
        kv = ggml_reshape_3d(G.ctx, kv, head_dim, n_cols, 1);
        stacked = stacked ? ggml_concat(G.ctx, stacked, kv, 2) : kv;
    }
    G.out = ggml_cont(G.ctx, stacked);
    ggml_set_output(G.out);
    ggml_build_forward_expand(G.gf, G.out);
    return true;
}

// Projects n_cols new feature columns to the drafter's per-layer context K/V,
// [head_dim, n_cols, n_layer] in *dev_out, queued on backend's stream.
static bool dspark_project_context_columns(
        ggml_backend_t backend,
        const DSparkDrafter & d,
        const float * features,
        int n_cols,
        int first_pos,
        ggml_tensor ** dev_out) {
    if (!backend || !features || n_cols <= 0) return false;
    DsparkContextKvProjector & P = g_dspark_ctx_kv;
    if (P.drafter != (const void *) &d || P.backend != backend) {
        for (DsparkContextKvGraph & g : P.graphs) g.release();
        P.drafter = (const void *) &d;
        P.backend = backend;
    }
    DsparkContextKvGraph & G =
        P.graphs[n_cols < DsparkContextKvProjector::kGraphSlots ? n_cols : 0];

    if (!G.ctx || G.n_cols != n_cols) {
        G.release();
        if (!dspark_build_context_projection_graph(G, d, n_cols)) return false;
        G.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
        if (!G.alloc || !ggml_gallocr_alloc_graph(G.alloc, G.gf)) {
            G.release();
            return false;
        }
        G.n_cols = n_cols;
    }

    // The inputs go through pinned slices; without the pinned block the stage
    // falls back to blocking copies.
    const size_t in_bytes = ggml_nbytes(G.inp_features);
    P.stage.reserve(backend, dspark_projection_transport_bytes(G));
    P.stage.reset();
    std::vector<int32_t> pos((size_t) n_cols);
    for (int i = 0; i < n_cols; ++i) pos[(size_t) i] = first_pos + i;
    P.stage.set(backend, G.inp_features, features, 0, in_bytes);
    P.stage.set(backend, G.positions, pos.data(), 0, sizeof(int32_t) * pos.size());
    if (ggml_backend_graph_compute_async(backend, G.gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(backend);
        return false;
    }
    *dev_out = G.out;
    return true;
}

static bool dspark_update_context_kv_cache(
        ggml_backend_t backend,
        const DSparkDrafter & d,
        const float * ctx_features,
        int ctx_len,
        int committed,
        const std::vector<float> ** out_host_kv,
        ggml_tensor ** out_dev_kv) {
    const DeepSeek4Weights & w = d.core;
    const int n_swa = w.n_swa;
    const int head_dim = w.head_dim;
    const int fc_in = d.n_target_layers * w.n_embd;
    DsparkContextKvProjector & P = g_dspark_ctx_kv;
    auto state = P.active.lock();
    if (!state) {
        if (!P.fallback) P.fallback = create_deepseek4_dspark_context_state();
        state = P.fallback;
    }
    auto &W = *state;
    if (ctx_len > 0) {
        if (!ctx_features || ctx_len > n_swa) return false;
        // Two device windows, valid rows end-aligned. Zeroed when (re)made;
        // the valid span only grows until it fills, so the rows ahead of it
        // stay zero in both buffers.
        if (!W.win_buf || W.backend != backend || W.drafter != (const void *) &d) {
            if (W.win_buf) {
                if (W.backend) ggml_backend_synchronize(W.backend);
                ggml_backend_buffer_free(W.win_buf);
            }
            if (W.win_ctx) ggml_free(W.win_ctx);
            W.win_buf = nullptr; W.win_ctx = nullptr; W.win[0] = W.win[1] = nullptr;
            ggml_init_params ip{};
            ip.mem_size = ggml_tensor_overhead() * 4;
            ip.mem_buffer = nullptr;
            ip.no_alloc = true;
            W.win_ctx = ggml_init(ip);
            if (!W.win_ctx) return false;
            for (int b = 0; b < 2; ++b) {
                W.win[b] = ggml_new_tensor_3d(W.win_ctx, GGML_TYPE_F32, head_dim, n_swa, w.n_layer);
            }
            W.win_buf = ggml_backend_alloc_ctx_tensors(W.win_ctx, backend);
            if (!W.win_buf) return false;
            W.backend = backend;
            W.drafter = (const void *)&d;
            const auto expected = deepseek4_dspark_context_bytes(d);
            if (ggml_backend_buffer_get_size(W.win_buf) != expected)
                throw std::runtime_error("projected DSpark windows differ from declared admission size");
            W.end_pos = -1;   // force the full projection below
        }
        int n_new = committed - W.end_pos;
        const bool rebuild =
            W.drafter != (const void *) &d || W.backend != backend ||
            W.end_pos < 0 || n_new <= 0 || n_new > ctx_len ||
            std::min(n_swa, W.valid + n_new) != ctx_len;
        if (rebuild) {
            ggml_backend_buffer_clear(W.win_buf, 0);
            W.win_cur = 0;
            W.valid = 0;
            n_new = ctx_len;
        }
        const int first_new_pos = committed - n_new;
        const float * new_features = ctx_features + (size_t) (ctx_len - n_new) * fc_in;
        ggml_tensor * projected = nullptr;
        if (!dspark_project_context_columns(backend, d, new_features, n_new, first_new_pos,
                                            &projected) || !projected) {
            return false;
        }
        const int keep = std::max(0, std::min(W.valid, n_swa - n_new));
        const int valid_next = keep + n_new;
        const size_t row = sizeof(float) * (size_t) head_dim;
        const uint8_t * src = (const uint8_t *) W.win[W.win_cur]->data;
        uint8_t * dst = (uint8_t *) W.win[1 - W.win_cur]->data;
        const uint8_t * fresh = (const uint8_t *) projected->data;
        std::vector<ggml_cuda_copy_desc> copies;
        copies.reserve((size_t) w.n_layer * 2);
        for (int il = 0; il < w.n_layer; ++il) {
            const size_t layer = (size_t) il * (size_t) n_swa * row;
            if (keep > 0) {
                copies.push_back({src + layer + (size_t) (n_swa - keep) * row,
                                  dst + layer + (size_t) (n_swa - valid_next) * row,
                                  (size_t) keep * row});
            }
            copies.push_back({fresh + (size_t) il * (size_t) n_new * row,
                              dst + layer + (size_t) (n_swa - n_new) * row,
                              (size_t) n_new * row});
        }
        ggml_backend_cuda_copy_batch_async(backend, copies.data(), (int) copies.size());
        W.win_cur = 1 - W.win_cur;
        W.valid = valid_next;
        W.end_pos = committed;
        W.drafter = (const void *) &d;
        if (W.valid != ctx_len) return false;
        *out_dev_kv = W.win[W.win_cur];
        *out_host_kv = nullptr;
        return true;
    }
    // No committed context yet: an all-zero window, which the mask hides.
    W.end_pos = committed;
    W.valid = 0;
    W.host_kv.assign((size_t) w.n_layer * n_swa * head_dim, 0.0f);
    *out_host_kv = &W.host_kv;
    return true;
}

struct DsparkDraftCache {
    DsparkDraftCache() = default;
    DsparkDraftCache(const DsparkDraftCache &) = delete;
    DsparkDraftCache &operator=(const DsparkDraftCache &) = delete;
    ~DsparkDraftCache() { release(); } // The unloading thread has different TLS.
    int ctx_len = -1;       // allocated graph context width
    int valid_ctx_len = -1; // valid columns in the last uploaded context
    int block   = -1;
    const void * drafter = nullptr;
    ggml_backend_t backend = nullptr;
    bool fixed_context = false;
    bool context_kv_cache = false;
    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * inp_noise = nullptr;
    ggml_tensor * inp_ctx = nullptr;
    ggml_tensor * inp_ctx_kv = nullptr;
    ggml_tensor * pos_block = nullptr;
    ggml_tensor * neg_block = nullptr;
    ggml_tensor * pos_ctx = nullptr;
    ggml_tensor * attn_mask = nullptr;
    ggml_tensor * out = nullptr;
    ggml_tensor * confidence_out = nullptr;
    ggml_tensor * expert_lut = nullptr;     // cluster split: global -> local expert, -1 elsewhere
    ggml_tensor * expert_valid = nullptr;   // cluster split: 1 for this rank's experts
    std::vector<int32_t> host_expert_lut;
    std::vector<float> host_expert_valid;
    std::vector<float> padded_ctx;
    std::vector<float> host_attn_mask;
    PinnedStage stage;   // one forward's inputs and readbacks
    std::vector<std::pair<std::string, ggml_tensor *>> dbg_taps;
    // HC scales are immutable weights: read from the backend once.
    std::vector<std::array<float, 3>> s_attn, s_ffn;
    float s_out = 0.0f;

    void release() {
        if (backend) ggml_backend_synchronize(backend);
        if (alloc) ggml_gallocr_free(alloc);
        alloc = nullptr;
        if (ctx) ggml_free(ctx);
        ctx = nullptr;
        stage = PinnedStage{};
        decltype(arena){}.swap(arena);
        decltype(host_expert_lut){}.swap(host_expert_lut);
        decltype(host_expert_valid){}.swap(host_expert_valid);
        decltype(padded_ctx){}.swap(padded_ctx);
        decltype(host_attn_mask){}.swap(host_attn_mask);
        decltype(dbg_taps){}.swap(dbg_taps);
        decltype(s_attn){}.swap(s_attn);
        decltype(s_ffn){}.swap(s_ffn);
        s_out = 0.0f;
        ctx_len = valid_ctx_len = block = -1;
        drafter = nullptr; backend = nullptr;
        fixed_context = context_kv_cache = false;
        gf = nullptr;
        inp_noise = inp_ctx = inp_ctx_kv = pos_block = neg_block = pos_ctx = nullptr;
        attn_mask = out = confidence_out = expert_lut = expert_valid = nullptr;
    }
};

thread_local DsparkDraftCache g_dspark_draft_cache;

static size_t dspark_draft_transport_bytes(const DsparkDraftCache &C) {
    return (C.inp_noise ? ggml_nbytes(C.inp_noise) : 0) +
            (C.inp_ctx ? ggml_nbytes(C.inp_ctx) : 0) +
            (C.inp_ctx_kv ? ggml_nbytes(C.inp_ctx_kv) : 0) +
            (C.pos_ctx ? ggml_nbytes(C.pos_ctx) : 0) +
            (C.attn_mask ? ggml_nbytes(C.attn_mask) : 0) +
            (C.expert_lut ? ggml_nbytes(C.expert_lut) + ggml_nbytes(C.expert_valid) : 0) +
            2 * (C.out ? ggml_nbytes(C.out) : 0) + 8192;
}

// Defines the same draft topology for execution and startup arena sizing.
// Immutable HC scalars are supplied by the caller; this boundary never reads
// checkpoint payload, allocates backend storage, uploads inputs or executes.
static bool dspark_build_draft_graph(DsparkDraftCache &C, const DSparkDrafter &d,
        int graph_ctx_len, bool context_kv_cache, Ds4ClusterRuntime *split_rt,
        bool dspark_split, bool DS4_DBG, int effective_block = 0) {
    const auto &w = d.core;
    const int n_embd = w.n_embd, n_hc = w.n_hc, block = effective_block ? effective_block : d.block_size;
    const int fc_in = d.n_target_layers * n_embd;
    const int mix_dim = 2 * n_hc + n_hc * n_hc;
    const float hc_eps = w.hc_eps;
    if (C.ctx || C.s_attn.size() != size_t(w.n_layer) || C.s_ffn.size() != size_t(w.n_layer))
        throw std::logic_error("draft graph definition requires empty graph and HC scalar metadata");
    C.gf = nullptr;
    C.dbg_taps.clear();
    if (C.arena.empty()) C.arena.resize(256u * 1024 * 1024);
    ggml_init_params ip{};
    ip.mem_size = C.arena.size();
    ip.mem_buffer = C.arena.data();
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    C.ctx = ctx;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32768, false);
    C.gf = gf;
    auto dbg_tap = [&](const std::string & nm, ggml_tensor * t) {
        if (!DS4_DBG || !t) return;
        if (!ggml_is_contiguous(t)) t = ggml_cont(ctx, t);
        ggml_set_output(t);
        for (auto *backing = t->view_src; backing; backing = backing->view_src)
            ggml_set_output(backing);
        ggml_build_forward_expand(gf, t);
        C.dbg_taps.push_back({nm, t});
    };

    // Inputs.
    C.inp_noise = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, block);
    ggml_set_input(C.inp_noise);
    C.inp_ctx = nullptr;
    C.inp_ctx_kv = nullptr;
    if (context_kv_cache) {
        C.inp_ctx_kv = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, w.head_dim,
            graph_ctx_len > 0 ? graph_ctx_len : 1, w.n_layer);
        ggml_set_input(C.inp_ctx_kv);
    } else {
        C.inp_ctx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fc_in,
                                       graph_ctx_len > 0 ? graph_ctx_len : 1);
        ggml_set_input(C.inp_ctx);
    }
    C.pos_block = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block);
    ggml_set_input(C.pos_block);
    C.neg_block = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block);
    ggml_set_input(C.neg_block);
    C.pos_ctx = nullptr;
    if (!context_kv_cache) {
        C.pos_ctx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                                       graph_ctx_len > 0 ? graph_ctx_len : 1);
        ggml_set_input(C.pos_ctx);
    }
    C.attn_mask = ggml_new_tensor_1d(
        ctx, GGML_TYPE_F32, graph_ctx_len + block);
    ggml_set_input(C.attn_mask);
    C.expert_lut = nullptr;
    C.expert_valid = nullptr;
    if (dspark_split) {
        C.expert_lut = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 1, w.n_expert, block);
        ggml_set_input(C.expert_lut);
        ggml_set_output(C.expert_lut);
        C.expert_valid = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, w.n_expert, block);
        ggml_set_input(C.expert_valid);
        ggml_set_output(C.expert_valid);
    }

    // main_x = main_norm(main_proj(ctx_features)).  Shared across layers.
    ggml_tensor * main_x = nullptr;
    if (graph_ctx_len > 0 && !context_kv_cache) {
        // Historical input pre-normalization is retained by default for the
        // paired reference ablation. Current official-prepared main_proj uses
        // MXFP8: <=8-column F32-activation GEMV, otherwise BF16 GEMM/F32
        // accumulation. The legacy ROCmFP4 overflow rationale does not apply
        // to that path. Reference uses raw features before main_proj; the
        // private INPUT_RMS=0 switch tests it without changing model weights.
        ggml_tensor * fc_in_normed = dspark_main_projection_input(ctx, C.inp_ctx, w.rms_eps);
        ggml_tensor * fc_out = dspark_linear(ctx, d, d.main_proj, fc_in_normed);   // [n_embd, ctx_len]
        dbg_tap("fc_out", fc_out);
        main_x = dspark_norm(ctx, fc_out, d.main_norm, w.rms_eps);
        dbg_tap("main_x", main_x);
    }

    // HC state: [n_embd*n_hc, block], init = block embeds replicated over
    // streams. The HC kernels take a token axis, so every sub-block
    // boundary is one batched launch per op over all block positions
    // (the per-position arithmetic is unchanged: rows normalize, mix and
    // post independently), instead of per-position ops joined by concats.
    ggml_tensor * noise3 = ggml_reshape_3d(ctx, C.inp_noise, n_embd, 1, block);
    ggml_tensor * hc_cur = ggml_reshape_2d(
        ctx, ggml_repeat_4d(ctx, noise3, n_embd, n_hc, block, 1),
        (int64_t) n_embd * n_hc, block);

    dbg_tap("initial_hc", hc_cur);

    // Staggered pre-mix (V4.1, see ds4_hc_collapse): each sub-block's
    // input collapses the HC copies with the previous sub-block's pre
    // coefficients; the first attention takes copy 0 (identity mix) and
    // the head the last FFN's. prev_pre is null before layer 0.
    const bool staggered = w.hc_staggered_pre;
    ggml_tensor * prev_pre = nullptr;   // [n_hc, block]
    ggml_tensor * flash_mask = nullptr;  // shared by the layers' flash attention
    // HC pre of one sub-block: returns its input [n_embd, block] and the
    // split [mix_dim, block] that its HC post consumes.
    auto hc_pre_block = [&](ggml_tensor * fn, ggml_tensor * base_w,
                            const std::array<float, 3> & s,
                            ggml_tensor ** split_out) -> ggml_tensor * {
        ggml_tensor * normed = ggml_rms_norm(ctx, hc_cur, hc_eps);
        ggml_tensor * mix = ggml_mul_mat(ctx, fn, normed);        // [mix_dim, block]
        ggml_tensor * base = ggml_reshape_1d(ctx, base_w, mix_dim);
        ggml_tensor * pre = ggml_ds4_hc_pre(ctx, mix, base, hc_cur, n_hc,
                                            w.n_hc_sinkhorn_iter, s[0], s[1], s[2]);
        const size_t row = block > 1 ? pre->nb[1] : ggml_nbytes(pre);
        *split_out = ggml_view_2d(ctx, pre, mix_dim, block, row,
                                  (size_t) n_embd * sizeof(float));
        if (staggered) {
            ggml_tensor * in = ds4_build_hc_collapse(ctx, hc_cur, prev_pre, n_embd, n_hc);
            prev_pre = ds4_hc_split_pre(ctx, *split_out, n_hc);
            return dspark_bf16_round(ctx, in);
        }
        return dspark_bf16_round(ctx, ggml_cont(ctx, ggml_view_2d(ctx, pre, n_embd, block, row, 0)));
    };
    auto hc_post_block = [&](ggml_tensor * block_out, ggml_tensor * split) {
        ggml_tensor * hp = ggml_ds4_hc_post(ctx, hc_cur, block_out, split, n_hc);
        return dspark_bf16_round(ctx, ggml_reshape_2d(ctx, hp, (int64_t) n_embd * n_hc, block));
    };

    for (int il = 0; il < w.n_layer; il++) {
        const DeepSeek4Layer & L = w.layers[il];

        // ── HC pre (attention) ──────────────────────────────────────
        ggml_tensor * split_attn = nullptr;
        ggml_tensor * attn_in = hc_pre_block(L.hc_attn_fn, L.hc_attn_base, C.s_attn[il], &split_attn);
        ggml_tensor * attn_normed = dspark_norm(ctx, attn_in, L.attn_norm, w.rms_eps);
        dbg_tap("attn_input_L" + std::to_string(il), attn_normed);
        ggml_tensor * layer_ctx_kv = nullptr;
        if (context_kv_cache && graph_ctx_len > 0) {
            layer_ctx_kv = ggml_view_2d(
                ctx, C.inp_ctx_kv, w.head_dim, graph_ctx_len,
                C.inp_ctx_kv->nb[1],
                (size_t) il * C.inp_ctx_kv->nb[2]);
        }
        const int split_heads = dspark_split ? w.n_head / d.split_size : 0;
        ggml_tensor * attn_out = build_dspark_attention(
                                                        ctx, attn_normed, main_x,
                                                        layer_ctx_kv, d, L,
                                                        graph_ctx_len, C.pos_block,
                                                        C.neg_block, C.pos_ctx,
                                                        C.attn_mask, d.flash_attention,
                                                        &flash_mask,
                                                        d.split_rank * split_heads, split_heads,
                                                        [&](const std::string &name, ggml_tensor *value) {
                                                            dbg_tap("attn_L" + std::to_string(il) + "_" + name, value);
                                                        });
        if (dspark_split) {
            attn_out = ds4_cluster_allreduce_node(ctx, attn_out, *split_rt, /*inplace=*/true);
            if (!attn_out) { ggml_free(C.ctx); C.ctx = nullptr; C.gf = nullptr; return false; }
        }
        dbg_tap(std::string("attn_L") + std::to_string(il), attn_out);
        // ── HC post (attention) ─────────────────────────────────────
        hc_cur = hc_post_block(attn_out, split_attn);
        dbg_tap("stage" + std::to_string(2 * il) + "_hc", hc_cur);
        dbg_tap("stage" + std::to_string(2 * il) + "_pre_mix", prev_pre);

        // ── HC pre (FFN) ────────────────────────────────────────────
        ggml_tensor * split_ffn = nullptr;
        ggml_tensor * ffn_in = hc_pre_block(L.hc_ffn_fn, L.hc_ffn_base, C.s_ffn[il], &split_ffn);
        ggml_tensor * ffn_normed = dspark_norm(ctx, ffn_in, L.ffn_norm, w.rms_eps);
        dbg_tap("ffn_input_L" + std::to_string(il), ffn_normed);
        ggml_tensor * ffn_out = nullptr;
        if (dspark_split) {
            const int shexp_ff = L.ffn_gate_shexp ? (int) L.ffn_gate_shexp->ne[1] : 0;
            const int shexp_count = shexp_ff / d.split_size;
            ffn_out = build_dspark_moe_split(ctx, ffn_normed, w, L, block, C.expert_lut,
                                             C.expert_valid, d.split_rank * shexp_count,
                                             shexp_count);
            if (ffn_out) {
                ffn_out = ds4_cluster_allreduce_node(ctx, ffn_out, *split_rt, /*inplace=*/true);
            }
        } else {
            ffn_out = dspark_reference_linears()
                ? dspark_reference_ffn(ctx, ffn_normed, d, L, block)
                : build_moe_ffn(ctx, ffn_normed, w, L, il, block);
        }
        if (!ffn_out) { ggml_free(C.ctx); C.ctx = nullptr; C.gf = nullptr; return false; }
        dbg_tap(std::string("ffn_L") + std::to_string(il), ffn_out);
        // ── HC post (FFN) ───────────────────────────────────────────
        hc_cur = hc_post_block(ggml_is_contiguous(ffn_out) ? ffn_out : ggml_cont(ctx, ffn_out),
                               split_ffn);
        dbg_tap(std::string("hcL") + std::to_string(il), hc_cur);
        dbg_tap("stage" + std::to_string(2 * il + 1) + "_hc", hc_cur);
        dbg_tap("stage" + std::to_string(2 * il + 1) + "_pre_mix", prev_pre);
    }

    // ── Tail: hc_head collapse -> out_norm ──────────────────────────
    // The tied lm_head consumes the normalized state. The confidence head
    // was trained on the HC-collapsed state before this output RMSNorm, so
    // keep both instead of reusing the normalized state for confidence.
    ggml_tensor * final_2d = nullptr;
    if (staggered) {
        final_2d = ds4_build_hc_collapse(ctx, hc_cur, prev_pre, n_embd, n_hc);
    } else {
        ggml_tensor * onorm = ggml_rms_norm(ctx, hc_cur, hc_eps);
        ggml_tensor * omix = ggml_mul_mat(ctx, w.output_hc_fn, onorm);   // [n_hc, block]
        ggml_tensor * obase = ggml_reshape_1d(ctx, w.output_hc_base, n_hc);
        ggml_tensor * final_embd = ggml_ds4_hc_out(ctx, omix, obase, hc_cur, n_hc, C.s_out);
        final_2d = ggml_reshape_2d(ctx, final_embd, n_embd, block);
    }
    final_2d = dspark_bf16_round(ctx, final_2d);
    ggml_tensor * out = dspark_norm(ctx, final_2d, w.out_norm, w.rms_eps);
    ggml_tensor * confidence_out = final_2d;
    ggml_set_output(out);
    ggml_set_output(confidence_out);
    // Output views do not retain their backing allocation in gallocr. The
    // post-normalization consumers may otherwise recycle the raw confidence
    // state before its readback, while the normalized hidden stays correct.
    for (ggml_tensor *backing = confidence_out->view_src; backing; backing = backing->view_src) {
        ggml_set_output(backing);
    }
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, confidence_out);
    C.out = out;
    C.confidence_out = confidence_out;
    return true;
}

}  // namespace

DSparkContextProjectionArenaEstimate deepseek4_size_dspark_context_projection(
        const DSparkDrafter &d, int columns, ggml_backend_buffer_type_t buffer_type) {
    const auto &w = d.core;
    if (!buffer_type || !w.ctx || w.n_layer < 1 || w.n_layer > 64 ||
        w.layers.size() != size_t(w.n_layer) || w.n_embd < 1 || w.n_embd > 32768 ||
        w.head_dim < 1 || w.head_dim > 32768 || d.n_target_layers < 1 ||
        d.n_target_layers > 64 || columns < 1 || columns > w.n_swa ||
        d.split_size != 1 || d.cluster_rt || !d.main_proj || !d.main_norm)
        throw std::invalid_argument("unsupported context projection sizing descriptors");
    for (const auto &layer : w.layers)
        if (!layer.attn_kv || !layer.attn_kv_a_norm)
            throw std::invalid_argument("missing context projection weights");
    struct Owner {
        DsparkContextKvGraph graph;
        ~Owner() { graph.release(); }
    } owner;
    auto &G = owner.graph;
    if (!dspark_build_context_projection_graph(G, d, columns))
        throw std::runtime_error("cannot define context projection sizing graph");
    std::vector<ggml_tensor *> external;
    for (auto *tensor = ggml_get_first_tensor(w.ctx); tensor;
         tensor = ggml_get_next_tensor(w.ctx, tensor)) external.push_back(tensor);
    auto *allocator = ds4_prefill_new_allocator(buffer_type);
    if (!allocator) throw std::runtime_error("cannot create context projection allocator");
    DSparkContextProjectionArenaEstimate result;
    ggml_gallocr_reserve_n_size_external(allocator, G.gf, nullptr, nullptr,
        external.data(), external.size(), &result.arena_bytes);
    ggml_gallocr_free(allocator);
    result.metadata_bytes = dspark_projection_metadata_bytes();
    result.metadata_used_bytes = ggml_used_mem(G.ctx);
    result.transport_bytes = std::max(dspark_projection_transport_bytes(G), size_t(1) << 20);
    result.graph_nodes = ggml_graph_n_nodes(G.gf);
    result.kernel_scratch = size_graph_kernel_scratch(buffer_type, G.gf);
    result.cache_slot = columns < int(DSparkContextProjectionGraphSlots) ? size_t(columns) : 0;
    return result;
}

DSparkGraphArenaEstimate deepseek4_size_dspark_draft_graph(
        const DSparkDrafter &d, int context_rows, bool projected_context,
        ggml_backend_buffer_type_t buffer_type) {
    const auto &w = d.core;
    if (!buffer_type || !w.ctx || w.n_layer < 1 || w.n_layer > 64 ||
        w.layers.size() != size_t(w.n_layer) || w.n_embd < 1 || w.n_embd > 32768 ||
        w.n_hc < 1 || w.n_hc > 64 || d.n_target_layers < 1 || d.n_target_layers > 64 ||
        d.block_size < 2 || d.block_size > 16 || context_rows < 0 || context_rows > w.n_swa ||
        d.split_size != 1 || d.cluster_rt || !d.main_proj || !d.main_norm)
        throw std::invalid_argument("unsupported draft graph sizing descriptors");
    if (std::getenv("LUCE_DS4_DSPARK_DEBUG"))
        throw std::invalid_argument("draft sizing does not qualify retained diagnostic taps");
    struct Owner {
        DsparkDraftCache graph;
    } owner;
    auto &C = owner.graph;
    // HC scales change arithmetic, never topology. Sizing is non-executable.
    C.s_attn.assign(size_t(w.n_layer), {1.f, 1.f, 1.f});
    C.s_ffn.assign(size_t(w.n_layer), {1.f, 1.f, 1.f});
    C.s_out = 1.f;
    if (!dspark_build_draft_graph(C, d, context_rows, projected_context, nullptr, false, false))
        throw std::runtime_error("cannot define draft sizing graph");
    std::vector<ggml_tensor *> external;
    for (auto *tensor = ggml_get_first_tensor(w.ctx); tensor;
         tensor = ggml_get_next_tensor(w.ctx, tensor)) external.push_back(tensor);
    auto *allocator = ds4_prefill_new_allocator(buffer_type);
    if (!allocator) throw std::runtime_error("cannot create draft sizing allocator");
    DSparkGraphArenaEstimate result;
    ggml_gallocr_reserve_n_size_external(allocator, C.gf, nullptr, nullptr,
        external.data(), external.size(), &result.arena_bytes);
    ggml_gallocr_free(allocator);
    result.metadata_bytes = C.arena.size();
    result.metadata_used_bytes = ggml_used_mem(C.ctx);
    // PinnedStage reserves at least one MiB even for tiny graph inputs.
    result.transport_bytes = std::max(dspark_draft_transport_bytes(C), size_t(1) << 20);
    result.graph_nodes = ggml_graph_n_nodes(C.gf);
    result.kernel_scratch = size_graph_kernel_scratch(buffer_type, C.gf);
    return result;
}

void deepseek4_dspark_bind_request(uint64_t request_identity,
        const std::shared_ptr<DSparkContextKvState> &state) {
    if (!request_identity) throw std::invalid_argument("DSpark request identity must be nonzero");
    auto &projector = g_dspark_ctx_kv;
    if (state) {
        if (state->request_identity && state->request_identity != request_identity)
            throw std::logic_error("projected DSpark history belongs to a different session");
        state->request_identity = request_identity;
        projector.active = state;
    } else {
        if (!projector.fallback) projector.fallback = create_deepseek4_dspark_context_state();
        auto &fallback = *projector.fallback;
        if (fallback.request_identity != request_identity) {
            fallback.end_pos = -1;
            fallback.valid = 0;
            fallback.request_identity = request_identity;
        }
        projector.active = projector.fallback;
    }
}

void reset_deepseek4_dspark_runtime_cache() {
    g_dspark_draft_cache.release();

    g_dspark_ctx_kv.release();
}

static bool deepseek4_dspark_draft_forward_impl(
                                    ggml_backend_t backend,
                                    const DSparkDrafter & d,
                                    const float * noise_embed,
                                    const float * ctx_features,
                                    int ctx_len,
                                    int committed,
                                    DSparkFloatOutput * out_hidden,
                                    DSparkFloatOutput * confidence_hidden,
                                    bool upload_context, int effective_block = 0) {
    const DeepSeek4Weights & w = d.core;
    const int n_embd  = w.n_embd;
    const int block   = effective_block ? effective_block : d.block_size;
    if(block<2 || block>d.block_size)throw std::invalid_argument("unsupported effective draft block");
    const size_t output_values = size_t(n_embd) * size_t(block);
    if ((out_hidden && output_values > out_hidden->capacity()) ||
        (confidence_hidden && output_values > confidence_hidden->capacity()))
        throw std::length_error("DSpark bounded drafter output too small");
    const int fc_in   = d.n_target_layers * n_embd;
    if (ctx_len < 0) ctx_len = 0;
    const int valid_ctx_len = ctx_len;
    const bool context_kv_cache =
        ds4_env_flag("LUCE_DS4_DRAFT_CONTEXT_KV_CACHE");
    const bool fixed_context = context_kv_cache ||
        ds4_env_flag("LUCE_DS4_DRAFT_FIXED_CONTEXT");
    const int graph_ctx_len = fixed_context
        ? std::max(valid_ctx_len, w.n_swa)
        : valid_ctx_len;

    const std::vector<float> * cached_host_kv = nullptr;
    ggml_tensor * cached_dev_kv = nullptr;
    if (context_kv_cache && upload_context &&
        !dspark_update_context_kv_cache(
            backend, d, ctx_features, valid_ctx_len, committed,
            &cached_host_kv, &cached_dev_kv)) {
        return false;
    }

    DsparkDraftCache & C = g_dspark_draft_cache;
    const char *tap_directory = std::getenv("LUCE_DS41_DRAFT_TAPS_DIR");
    const bool DS4_DBG = std::getenv("LUCE_DS4_DSPARK_DEBUG") != nullptr ||
        (tap_directory && *tap_directory);
    // LUCE_CLUSTER_DRAFT_SPLIT: half the heads and this rank's experts, the
    // partial sums all-reduced after the attention and after the FFN.
    Ds4ClusterRuntime * split_rt = d.split_size > 1 ? (Ds4ClusterRuntime *) d.cluster_rt : nullptr;
    const bool dspark_split = split_rt && split_rt->size() == d.split_size && d.expert_local > 0;

    // Context reuse is deliberately strict: never submit a graph with an
    // uninitialized or differently-shaped context tensor.  The normal warm
    // forward must have populated this exact cache first.
    if (!upload_context &&
        (!C.ctx || C.ctx_len != graph_ctx_len ||
         C.valid_ctx_len != valid_ctx_len || C.block != block ||
         C.fixed_context != fixed_context ||
         C.context_kv_cache != context_kv_cache ||
         C.drafter != (const void *) &d || C.backend != backend)) {
        return false;
    }

    if (C.drafter != (const void *) &d || C.backend != backend) {
        // HC scales (host) per layer + output — immutable, read once per drafter.
        C.s_attn.assign((size_t) w.n_layer, {0.0f, 0.0f, 0.0f});
        C.s_ffn.assign((size_t) w.n_layer, {0.0f, 0.0f, 0.0f});
        for (int il = 0; il < w.n_layer; il++) {
            ds4_read_f32(w.layers[il].hc_attn_scale, C.s_attn[il].data(), 3);
            ds4_read_f32(w.layers[il].hc_ffn_scale,  C.s_ffn[il].data(), 3);
        }
        float so[1] = {0.0f};
        ds4_read_f32(w.output_hc_scale, so, 1);
        C.s_out = so[0];
    }

    if (!C.ctx || C.ctx_len != graph_ctx_len || C.block != block ||
        C.fixed_context != fixed_context ||
        C.context_kv_cache != context_kv_cache ||
        C.drafter != (const void *) &d || C.backend != backend) {
        // ── (Re)build the graph ─────────────────────────────────────────
        if (C.backend != backend && C.alloc) {
            ggml_gallocr_free(C.alloc);
            C.alloc = nullptr;
        }
        if (C.ctx) { ggml_free(C.ctx); C.ctx = nullptr; }
        if (!dspark_build_draft_graph(C, d, graph_ctx_len, context_kv_cache,
                                      split_rt, dspark_split, DS4_DBG, block)) return false;
        if (!C.alloc) C.alloc = ds4_prefill_new_allocator(ggml_backend_get_default_buffer_type(backend));
        if (!C.alloc || !ggml_gallocr_alloc_graph(C.alloc, C.gf)) {
            ggml_free(C.ctx); C.ctx = nullptr; C.gf = nullptr;
            return false;
        }
        if (ds4_env_flag("LUCE_DS4_DRAFT_GRAPH_STATS")) {
            std::fprintf(stderr,
                "[ds4-draft-graph] ctx=%d valid=%d nodes=%d scratch=%.2f MiB\n",
                graph_ctx_len, valid_ctx_len, ggml_graph_n_nodes(C.gf),
                (double) ggml_gallocr_get_buffer_size(C.alloc, 0) /
                    (1024.0 * 1024.0));
        }
        C.ctx_len = graph_ctx_len;
        C.valid_ctx_len = -1;
        C.block   = block;
        C.fixed_context = fixed_context;
        C.context_kv_cache = context_kv_cache;
        C.drafter = (const void *) &d;
        C.backend = backend;
    }

    // ── Set inputs + compute (cached graph) ─────────────────────────────
    // Every upload and readback of the forward goes through pinned slices,
    // so it costs one wait instead of a round trip per tensor.
    const bool pinned_io = C.stage.reserve(backend, dspark_draft_transport_bytes(C));
    C.stage.reset();
    // Without the pinned block the stage falls back to blocking copies.
    const auto set_in = [&](ggml_tensor * t, const void * data, size_t bytes) {
        C.stage.set(backend, t, data, 0, bytes);
    };
    set_in(C.inp_noise, noise_embed, sizeof(float) * (size_t) n_embd * block);
    if (upload_context) {
        if (graph_ctx_len > 0) {
            if (context_kv_cache && cached_dev_kv) {
                // The device window is already in the input's layout
                // (graph_ctx_len == n_swa, valid rows end-aligned).
                if (graph_ctx_len != w.n_swa ||
                    ggml_nbytes(cached_dev_kv) != ggml_nbytes(C.inp_ctx_kv)) return false;
                const ggml_cuda_copy_desc to_input{cached_dev_kv->data, C.inp_ctx_kv->data,
                                                   ggml_nbytes(cached_dev_kv)};
                ggml_backend_cuda_copy_batch_async(backend, &to_input, 1);
            } else if (context_kv_cache) {
                if (!cached_host_kv) return false;
                const int head_dim = w.head_dim;
                const int source_stride = w.n_swa * head_dim;
                const float * upload = cached_host_kv->data();
                if (valid_ctx_len < graph_ctx_len || graph_ctx_len != w.n_swa) {
                    C.padded_ctx.assign(
                        (size_t) w.n_layer * graph_ctx_len * head_dim, 0.0f);
                    for (int il = 0; il < w.n_layer; ++il) {
                        std::memcpy(
                            C.padded_ctx.data() +
                                ((size_t) il * graph_ctx_len +
                                 (graph_ctx_len - valid_ctx_len)) * head_dim,
                            cached_host_kv->data() +
                                (size_t) il * source_stride,
                            sizeof(float) * (size_t) valid_ctx_len * head_dim);
                    }
                    upload = C.padded_ctx.data();
                }
                set_in(C.inp_ctx_kv, upload, sizeof(float) * (size_t) w.n_layer *
                        graph_ctx_len * head_dim);
            } else {
                const float * upload = ctx_features;
                if (valid_ctx_len < graph_ctx_len) {
                    C.padded_ctx.assign((size_t) fc_in * graph_ctx_len, 0.0f);
                    if (valid_ctx_len > 0 && ctx_features) {
                        std::memcpy(
                            C.padded_ctx.data() +
                                (size_t)(graph_ctx_len - valid_ctx_len) * fc_in,
                            ctx_features,
                            sizeof(float) * (size_t) fc_in * valid_ctx_len);
                    }
                    upload = C.padded_ctx.data();
                }
                if (!upload) return false;
                set_in(C.inp_ctx, upload, sizeof(float) * (size_t) fc_in * graph_ctx_len);
                std::vector<int32_t> pc(graph_ctx_len);
                for (int i = 0; i < graph_ctx_len; i++) {
                    pc[i] = committed - graph_ctx_len + i;
                }
                set_in(C.pos_ctx, pc.data(), sizeof(int32_t) * graph_ctx_len);
            }
        }
        C.host_attn_mask.assign((size_t) graph_ctx_len + block, 0.0f);
        const int n_pad = graph_ctx_len - valid_ctx_len;
        for (int i = 0; i < n_pad; ++i) {
            C.host_attn_mask[(size_t)i] =
                -std::numeric_limits<float>::infinity();
        }
        set_in(C.attn_mask, C.host_attn_mask.data(), sizeof(float) * C.host_attn_mask.size());
        C.valid_ctx_len = valid_ctx_len;
    }
    std::vector<int32_t> pb(block), nb(block);
    for (int i = 0; i < block; i++) { pb[i] = committed + i; nb[i] = -(committed + i); }
    set_in(C.pos_block, pb.data(), sizeof(int32_t) * block);
    set_in(C.neg_block, nb.data(), sizeof(int32_t) * block);
    if (C.expert_lut && C.expert_valid) {
        const int n_expert = w.n_expert;
        if (C.host_expert_lut.size() != (size_t) n_expert * block) {
            C.host_expert_lut.resize((size_t) n_expert * block);
            C.host_expert_valid.resize((size_t) n_expert * block);
            for (int t = 0; t < block; ++t) {
                for (int e = 0; e < n_expert; ++e) {
                    const bool local = e >= d.expert_first && e < d.expert_first + d.expert_local;
                    C.host_expert_lut[(size_t) t * n_expert + e] = local ? e - d.expert_first : -1;
                    C.host_expert_valid[(size_t) t * n_expert + e] = local ? 1.0f : 0.0f;
                }
            }
        }
        set_in(C.expert_lut, C.host_expert_lut.data(), sizeof(int32_t) * C.host_expert_lut.size());
        set_in(C.expert_valid, C.host_expert_valid.data(), sizeof(float) * C.host_expert_valid.size());
    }

    // This cache owns a single immutable graph: topology, tensor addresses,
    // and shapes remain fixed until the cache is explicitly rebuilt above.
    // ggml's conservative property scan sees backend-populated tensor metadata
    // change and repeatedly drops otherwise valid HIP-graph replay.  Once the
    // backend has captured the warm graph, bypass that scan for this call only.
    // The backend still performs its normal warmup/capture before the bypass
    // can take effect.  Keep this opt-in until exact output and replay stats
    // have both been qualified on the deployment GPUs.
    const bool force_graph_replay =
        ds4_env_flag("LUCE_DS4_DRAFT_FORCE_GRAPH_REPLAY");
    ScopedCudaGraphOverrides graph_replay_scope(
        /*disable_graphs=*/false,
        /*mmvq_max_ncols=*/0,
        /*skip_property_check=*/force_graph_replay);
    const ggml_status st = ggml_backend_graph_compute_async(backend, C.gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(backend);
        // Invalidate: a failed compute leaves no reusable state guarantees.
        ggml_free(C.ctx); C.ctx = nullptr; C.gf = nullptr; C.ctx_len = -1;
        return false;
    }
    if (!out_hidden) {
        // The async probe path keeps the pinned inputs until it waits.
        if (pinned_io) ggml_backend_synchronize(backend);
        return true;
    }

    const size_t hidden_bytes = sizeof(float) * (size_t) n_embd * block;
    out_hidden->resize((size_t) n_embd * block);
    if (confidence_hidden) confidence_hidden->resize((size_t) n_embd * block);
    const void * hidden_src = C.stage.get(backend, C.out, 0, hidden_bytes);
    const void * conf_src = confidence_hidden
        ? C.stage.get(backend, C.confidence_out, 0, hidden_bytes) : nullptr;
    ggml_backend_synchronize(backend);
    if (hidden_src) std::memcpy(out_hidden->data(), hidden_src, hidden_bytes);
    else ggml_backend_tensor_get(C.out, out_hidden->data(), 0, hidden_bytes);
    if (confidence_hidden) {
        if (conf_src) std::memcpy(confidence_hidden->data(), conf_src, hidden_bytes);
        else ggml_backend_tensor_get(C.confidence_out, confidence_hidden->data(), 0, hidden_bytes);
    }

    if (DS4_DBG) {
        std::ofstream manifest;
        if (tap_directory && *tap_directory) {
            std::filesystem::create_directories(tap_directory);
            manifest.open(std::filesystem::path(tap_directory) / "manifest.json");
            if (!manifest) throw std::runtime_error("DSpark diagnostic manifest open failed");
            manifest << "{\"dtype\":\"float32-native-endian\",\"layout\":\"ggml dimension zero contiguous; numpy shape reverses ne\",\"tensors\":[";
        }
        bool first_tap = true;
        for (auto & tp : C.dbg_taps) {
            const size_t ne = ggml_nelements(tp.second);
            std::vector<float> buf(ne);
            ggml_backend_tensor_get(tp.second, buf.data(), 0, sizeof(float) * ne);
            if (manifest.is_open()) {
                const std::string filename = tp.first + ".f32";
                std::ofstream raw(std::filesystem::path(tap_directory) / filename, std::ios::binary);
                raw.write(reinterpret_cast<const char *>(buf.data()), std::streamsize(buf.size() * sizeof(float)));
                if (!raw) throw std::runtime_error("DSpark diagnostic tap write failed");
                if (!first_tap) manifest << ',';
                first_tap = false;
                manifest << "{\"name\":\"" << tp.first << "\",\"file\":\"" << filename << "\",\"ne\":[";
                for (int dimension = 0; dimension < GGML_MAX_DIMS; ++dimension) {
                    if (dimension) manifest << ',';
                    manifest << tp.second->ne[dimension];
                }
                manifest << "]}";
            }
            double ss = 0.0; size_t nnan = 0; float mn = 1e30f, mx = -1e30f;
            for (float v : buf) {
                if (!std::isfinite(v)) { nnan++; }
                else { ss += (double) v * v; if (v < mn) mn = v; if (v > mx) mx = v; }
            }
            std::fprintf(stderr, "[ds4-dspark-dbg] %-10s ne=%zu nnan=%zu rms=%.4f min=%.3f max=%.3f\n",
                         tp.first.c_str(), ne, nnan, std::sqrt(ss / (double) ne), mn, mx);
        }
        if (manifest.is_open()) {
            manifest << "]}\n";
            if (!manifest) throw std::runtime_error("DSpark diagnostic manifest write failed");
        }
    }

    return true;
}

bool deepseek4_dspark_draft_forward(ggml_backend_t backend,
                                    const DSparkDrafter & d,
                                    const float * noise_embed,
                                    const float * ctx_features,
                                    int ctx_len,
                                    int committed,
                                    std::vector<float> & out_hidden,
                                    std::vector<float> * confidence_hidden, int effective_block) {
    DSparkFloatOutput output(out_hidden);
    std::vector<float> unused;
    DSparkFloatOutput confidence(confidence_hidden ? *confidence_hidden : unused);
    return deepseek4_dspark_draft_forward_impl(
        backend, d, noise_embed, ctx_features, ctx_len, committed,
        &output, confidence_hidden ? &confidence : nullptr, true, effective_block);
}

bool deepseek4_dspark_draft_forward(ggml_backend_t backend, const DSparkDrafter &d,
        const float *noise, const float *features, int context, int committed,
        DSparkSpan<float> hidden, DSparkSpan<float> confidence, int effective_block) {
    DSparkFloatOutput output(hidden), confidence_output(confidence);
    return deepseek4_dspark_draft_forward_impl(backend, d, noise, features, context, committed,
        &output, confidence.empty() ? nullptr : &confidence_output, true, effective_block);
}

bool deepseek4_dspark_draft_forward_async(ggml_backend_t backend,
                                          const DSparkDrafter & d,
                                          const float * noise_embed,
                                          const float * ctx_features,
                                          int ctx_len,
                                          int committed) {
    return deepseek4_dspark_draft_forward_impl(
        backend, d, noise_embed, ctx_features, ctx_len, committed,
        nullptr, nullptr, true);
}

bool deepseek4_dspark_draft_forward_async_reuse_context(
                                          ggml_backend_t backend,
                                          const DSparkDrafter & d,
                                          const float * noise_embed,
                                          int ctx_len,
                                          int committed) {
    return deepseek4_dspark_draft_forward_impl(
        backend, d, noise_embed, nullptr, ctx_len, committed,
        nullptr, nullptr, false);
}

bool deepseek4_dspark_draft_read_async_output(
                                          ggml_backend_t backend,
                                          std::vector<float> & out_hidden,
                                          std::vector<float> * confidence_hidden) {
    DsparkDraftCache & C = g_dspark_draft_cache;
    if (!backend || backend != C.backend || !C.ctx || !C.out ||
        (confidence_hidden && !C.confidence_out) ||
        C.block <= 0 || !C.drafter) {
        return false;
    }
    const DSparkDrafter * d =
        static_cast<const DSparkDrafter *>(C.drafter);
    const size_t count = (size_t) d->core.n_embd * (size_t) C.block;
    out_hidden.resize(count);
    ggml_backend_tensor_get(
        C.out, out_hidden.data(), 0, sizeof(float) * count);
    if (confidence_hidden) {
        confidence_hidden->resize(count);
        ggml_backend_tensor_get(
            C.confidence_out, confidence_hidden->data(), 0,
            sizeof(float) * count);
    }
    return true;
}

void deepseek4_dspark_draft_wait(ggml_backend_t backend) {
    ggml_backend_synchronize(backend);
}

}  // namespace luce::common
