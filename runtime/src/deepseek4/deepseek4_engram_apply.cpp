// DeepSeek V4.1 Engram: init from loaded weights and the ggml apply subgraph.
#include "deepseek4_engram.h"
#include "deepseek4_internal.h"
#include "prefill_arena_guard.h"
#include "common/pinned_ggml_context.h"
#include "common/pinned_graph_metadata.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace luce::common {

void deepseek4_engram_projection_precision(ggml_tensor * product,
                                           const ggml_tensor * weight) {
    if (weight->type != GGML_TYPE_MXFP8) {
        ggml_mul_mat_set_prec(product, GGML_PREC_F32);
    }
}

bool DeepSeek4EngramHasher::init(const DeepSeek4Weights & w, std::string * err) {
    const auto & e = w.engram;
    n_layers_ = 0;
    if (!e.present()) return true;
    if (e.token_map.size() != (size_t) w.n_vocab) {
        if (err) *err = "engram token_map does not cover the vocabulary";
        return false;
    }
    return init_raw(e.layer_ids, e.n_heads, e.max_ngram, e.pad_id, e.token_map,
                    e.multipliers, e.primes, e.offsets, e.rows, err);
}

bool DeepSeek4EngramRuntime::init(const DeepSeek4Weights & w, const std::string & gguf_path, std::string * err) {
    tables_.clear();
    rows_read_ = 0;
    if (!hasher_.init(w, err)) return false;
    if (!hasher_.present()) return true;
    for (int l = 0; l < hasher_.n_layers(); ++l) {
        const int il = hasher_.layer_id(l);
        const DeepSeek4Weights::Engram::Table * tab = nullptr;
        for (const auto & t : w.engram.tables) if (t.layer_id == il) tab = &t;
        if (!tab || tab->rows == 0 || tab->row_bytes != (uint32_t) DeepSeek4EngramTable::kRowBytes) {
            if (err) *err = "engram: layer " + std::to_string(il) + " has no embedded 264-byte-row table in the GGUF "
                            "(PR #28696 files carry Q8_0 tables, which this reader does not decode)";
            return false;
        }
        if (tab->rows != hasher_.rows(l)) {
            if (err) *err = "engram: layer " + std::to_string(il) + " table rows disagree with the hash";
            return false;
        }
        DeepSeek4EngramTable table;
        if (!table.open(gguf_path, tab->file_offset, tab->rows, err)) return false;
        tables_.push_back(std::move(table));
    }
    return true;
}

// ── 3. the apply ──────────────────────────────────────────────────────────

ggml_tensor * deepseek4_build_engram_apply(ggml_context * ctx,
                                           ggml_tensor * h,
                                           ggml_tensor * keys,
                                           const DeepSeek4Layer & L,
                                           int n_embd, int n_hc,
                                           float rms_eps,
                                           ggml_tensor ** gate_out,
                                           ggml_tensor * kv_pre, ggml_tensor * text_mask) {
    if (!ctx || !h || !keys || !L.engram_wkv || !L.engram_q || !L.engram_k) return nullptr;
    const int64_t n_tokens = keys->ne[1];
    GGML_ASSERT(h->ne[0] == n_embd && h->ne[1] == n_hc && h->ne[2] == n_tokens);
    GGML_ASSERT(L.engram_wkv->ne[0] == keys->ne[0]);
    GGML_ASSERT(L.engram_wkv->ne[1] == (int64_t) n_embd * (n_hc + 1));

    // [n_embd * (n_hc + 1), n_tokens]: the n_hc keys first, the value last.
    ggml_tensor * kv = kv_pre;
    if (!kv) {
        ggml_tensor * projection = L.engram_wkv;
        const char * direct_lt = std::getenv("LUCE_DS41_ENGRAM_F16_LT");
        const bool use_f16_lt = direct_lt && direct_lt[0]=='1' && n_tokens>=512 && projection->type==GGML_TYPE_F16;
        if (use_f16_lt) keys = ggml_cast(ctx,keys,GGML_TYPE_F16);
        const char * split = std::getenv("LUCE_DS41_ENGRAM_SPLIT_BF16");
        if (!use_f16_lt && split && split[0] == '1' && n_tokens >= 512 && projection->type == GGML_TYPE_F16) {
            // Materialize the exact F16 weights as F32 for the explicitly
            // enabled split-BF16 backend; keys remain F32, with no in-place
            // BF16 activation truncation or Qwen expert profile.
            projection = ggml_cast(ctx, projection, GGML_TYPE_F32);
        }
        kv = ggml_mul_mat(ctx, projection, keys);
        deepseek4_engram_projection_precision(kv, projection);
    }
    GGML_ASSERT(kv->ne[0] == L.engram_wkv->ne[1] && kv->ne[1] == n_tokens);
    ggml_tensor * key = ggml_view_3d(ctx, kv, n_embd, n_hc, n_tokens,
                                     (size_t) n_embd * ggml_element_size(kv), kv->nb[1], 0);
    ggml_tensor * value = ggml_view_3d(ctx, kv, n_embd, 1, n_tokens,
                                       (size_t) n_embd * ggml_element_size(kv), kv->nb[1],
                                       (size_t) n_embd * n_hc * ggml_element_size(kv));

    // weight[c, d] = q[c, d] * k[c, d] (the reference only ever uses the product).
    // Keep checkpoint affine parameters in their original storage precision.
    // Elementwise CUDA/HIP operations consume F32 here; BF16 checkpoint
    // parameters need an execution cast, rather than a lossy F16 rewrite.
    ggml_tensor * q = L.engram_q;
    ggml_tensor * k = L.engram_k;
    if (q->type != GGML_TYPE_F32) q = ggml_cast(ctx, q, GGML_TYPE_F32);
    if (k->type != GGML_TYPE_F32) k = ggml_cast(ctx, k, GGML_TYPE_F32);
    ggml_tensor * weight = ggml_mul(ctx, q, k);                            // [n_embd, n_hc]
    ggml_tensor * h_n = ggml_rms_norm(ctx, h, rms_eps);                      // per (copy, token)
    ggml_tensor * k_n = ggml_rms_norm(ctx, ggml_cont(ctx, key), rms_eps);
    ggml_tensor * prod = ggml_mul(ctx, ggml_mul(ctx, h_n, weight), k_n);     // [n_embd, n_hc, n_tokens]
    ggml_tensor * dot = ggml_scale(ctx, ggml_sum_rows(ctx, prod),
                                   1.0f / std::sqrt((float) n_embd));       // [1, n_hc, n_tokens]

    // gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)): a zero dot takes
    // the positive branch, as copysign does (sign = 1 - 2 * (dot < 0)).
    ggml_tensor * mag = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx, ggml_step(ctx, ggml_neg(ctx, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul(ctx, sign, mag));
    // Official V4.1 token_mask closes the gate, not the n-gram lookup.
    // Keep image-row residuals untouched while preserving text graph math.
    if (text_mask) {
        GGML_ASSERT(text_mask->type == GGML_TYPE_F32 && text_mask->ne[0] == 1 &&
                    text_mask->ne[1] == 1 && text_mask->ne[2] == n_tokens);
        gate = ggml_mul(ctx, gate, text_mask);
    }
    if (gate_out) *gate_out = gate;

    // h_c += gate_c * value
    ggml_tensor * value_rep = ggml_repeat(ctx, ggml_cont(ctx, value), h);    // [n_embd, n_hc, n_tokens]
    return ggml_add(ctx, h, ggml_mul(ctx, value_rep, gate));
}

DeepSeek4EngramApplyRunner::~DeepSeek4EngramApplyRunner() { release(); }

void DeepSeek4EngramApplyRunner::release() {
    release_arena();
    release_metadata();
}

void DeepSeek4EngramApplyRunner::release_arena() {
    if (alloc_) {
        ggml_backend_synchronize(alloc_backend_);
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        if (ggml_backend_is_cuda(alloc_backend_)) {
            void *data = meta_owner_ ? meta_owner_->data() : meta_.data();
            const size_t bytes = meta_owner_ ? meta_owner_->size() : meta_.size();
            if (data && bytes)
                ggml_backend_cuda_graph_invalidate_range(alloc_backend_, data, bytes);
        }
#endif
        ggml_gallocr_free(alloc_);
    }
    alloc_ = nullptr;
    alloc_backend_ = nullptr;
    alloc_max_chunk_bytes_ = 0;
    // Metadata belongs to this runner, not to an arena borrow. Retain it across
    // private/borrowed transitions. Public release/cache teardown, backend/pool
    // replacement and destruction retire it after all references have drained.
}

void DeepSeek4EngramApplyRunner::release_metadata() {
    if (meta_backend_) {
        ggml_backend_synchronize(meta_backend_);
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        if (ggml_backend_is_cuda(meta_backend_)) {
            void *data = meta_owner_ ? meta_owner_->data() : meta_.data();
            const size_t bytes = meta_owner_ ? meta_owner_->size() : meta_.size();
            if (data && bytes)
                ggml_backend_cuda_graph_invalidate_range(meta_backend_, data, bytes);
        }
#endif
    }
    meta_owner_.reset();
    meta_pool_.reset();
    std::vector<uint8_t>().swap(meta_);
    meta_backend_ = nullptr;
}

bool DeepSeek4EngramApplyRunner::run(ggml_backend_t backend, const DeepSeek4Layer & L, int n_embd, int n_hc,
                                     float rms_eps, float * hc, const float * keys, int n_tokens, vision::ImageSpanView images, int position) {
    return hc && run_chunks(backend, L, n_embd, n_hc, rms_eps, hc, nullptr, keys, n_tokens, nullptr, images, position);
}

bool DeepSeek4EngramApplyRunner::run_device(ggml_backend_t backend, const DeepSeek4Layer & L, int n_embd,
                                            int n_hc, float rms_eps, ggml_tensor * hc_dev,
                                            const float * keys, int n_tokens, ggml_gallocr * borrowed_arena, vision::ImageSpanView images, int position,
                                            const DeepSeek4EngramAllocationGuard * guard) {
    if (!hc_dev || hc_dev->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_dev) ||
        ggml_nelements(hc_dev) != (int64_t) n_embd * n_hc * n_tokens) {
        return false;
    }
    return run_chunks(backend, L, n_embd, n_hc, rms_eps, nullptr, hc_dev, keys, n_tokens, borrowed_arena, images, position, guard);
}

// The residual comes from and returns to host memory (hc_host) or is
// updated in place on the device (hc_dev); only the keys upload then.
size_t deepseek4_engram_apply_metadata_bytes() {
    return ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false);
}

int deepseek4_engram_apply_chunk_tokens() {
    const char * split = std::getenv("LUCE_DS41_ENGRAM_SPLIT_BF16");
    int chunk_tokens = split && split[0] == '1' ? 1024 : DeepSeek4EngramApplyRunner::kDefaultChunkTokens;
    if (const char * value = std::getenv("LUCE_DS41_ENGRAM_CHUNK")) {
        char * end = nullptr;
        const long requested = std::strtol(value, &end, 10);
        if (end == value || *end != '\0' || requested < 256 || requested > 8192) {
            std::fprintf(stderr, "[deepseek4] Engram chunk must be between 256 and 8192 tokens\n");
            return 0;
        }
        chunk_tokens = (int)requested;
    }
    return chunk_tokens;
}

DeepSeek4EngramApplyGraph deepseek4_define_engram_apply_graph(
    ggml_context *ctx, const DeepSeek4Layer &L, int n_embd, int n_hc, float rms_eps,
    ggml_tensor *hc_dev, int first, int count, bool masked) {
    const size_t hc_width = size_t(n_embd) * n_hc;
    const int64_t key_width = L.engram_wkv->ne[0];
    ggml_tensor * h = hc_dev
        ? ggml_view_3d(ctx, hc_dev, n_embd, n_hc, count, sizeof(float) * (size_t) n_embd,
                       sizeof(float) * hc_width, (size_t) first * sizeof(float) * hc_width)
        : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, count);
    ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, key_width, count);
    if (!hc_dev) ggml_set_input(h);
    ggml_set_input(k);
    auto *mask = masked ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, count) : nullptr;
    if (mask) ggml_set_input(mask);
    ggml_tensor * out = deepseek4_build_engram_apply(ctx, h, k, L, n_embd, n_hc, rms_eps, nullptr, nullptr, mask);
    if (!out) return {};
    if (hc_dev) out = ggml_cpy(ctx, out, h);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(gf, out);
    return {h, k, out, mask, gf};
}

bool DeepSeek4EngramApplyRunner::run_chunks(ggml_backend_t backend, const DeepSeek4Layer & L, int n_embd,
                                            int n_hc, float rms_eps, float * hc_host, ggml_tensor * hc_dev,
                                            const float * keys, int n_tokens, ggml_gallocr * borrowed_arena, vision::ImageSpanView images, int position,
                                            const DeepSeek4EngramAllocationGuard * guard) {
    if (!backend || !L.engram_wkv || n_tokens <= 0 || position < 0 || (images.size && !images.data)) return false;
    if (guard && (!guard->cap || !guard->max_chunk_bytes || !guard->validate))
        return false;
    // A receipt can replan either arena. The canonical residual must have
    // independent storage through that replan.
    if ((borrowed_arena || guard) && (!hc_dev || !hc_dev->data || !hc_dev->buffer))
        return false;
    auto *current_arena = borrowed_arena ? borrowed_arena : alloc_;
    if ((borrowed_arena || guard) && current_arena && ggml_gallocr_owns_tensor(current_arena, hc_dev))
        return false;
    auto *environment = pinned_ggml_environment;
    if (environment && environment->backend != backend)
        throw std::logic_error("Engram metadata environment backend mismatch");
    bool admitted_metadata = false;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    admitted_metadata = environment && ggml_backend_is_cuda(backend);
#endif
    if (meta_backend_ && (meta_backend_ != backend ||
            (admitted_metadata && meta_pool_ != environment->pool) ||
            (!admitted_metadata && meta_owner_))) {
        release();
    }
    if (admitted_metadata && !meta_owner_) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        auto ticket = ggml_backend_cuda_reserve_workspace(backend,
            deepseek4_engram_apply_metadata_bytes(), ggml_cuda_workspace_kind::HostGraphBuffer);
        meta_owner_ = PinnedGraphMetadata::create(environment->pool,
            deepseek4_engram_apply_metadata_bytes(), std::move(ticket));
        meta_pool_ = environment->pool;
#endif
    } else if (!admitted_metadata && meta_.empty())
        meta_.resize(deepseek4_engram_apply_metadata_bytes());
    meta_backend_ = backend;
    const size_t max_chunk_bytes = guard ? guard->max_chunk_bytes : 0;
    if (borrowed_arena) {
        ggml_backend_synchronize(backend);
        release_arena(); // Retire the private arena while retaining metadata.
    } else if (alloc_backend_ != backend || alloc_max_chunk_bytes_ != max_chunk_bytes ||
               (guard && ggml_gallocr_get_buffer_size(alloc_, 0) > guard->cap)) {
        release_arena();
        auto *buffer_type = ggml_backend_get_default_buffer_type(backend);
        alloc_ = guard ? ggml_gallocr_new_with_max_chunk_size(buffer_type, max_chunk_bytes)
                       : ggml_gallocr_new(buffer_type);
        if (!alloc_) return false;
        alloc_backend_ = backend;
        alloc_max_chunk_bytes_ = max_chunk_bytes;
    }
    auto *allocator = borrowed_arena ? borrowed_arena : alloc_;
    if (!allocator) return false;
    const int64_t key_width = L.engram_wkv->ne[0];
    const size_t hc_width = (size_t) n_embd * n_hc;
    const char *split = std::getenv("LUCE_DS41_ENGRAM_SPLIT_BF16");
    const int chunk_tokens = deepseek4_engram_apply_chunk_tokens();
    if (!chunk_tokens) return false;
    std::array<float,8192> text_mask{}; // Bounded chunk policy; no heap owner.
    for (int first = 0; first < n_tokens; first += chunk_tokens) {
        const int count = std::min(chunk_tokens, n_tokens - first);
        bool masked = false;
        for (int t=0; images.size && t<count; ++t) {
            text_mask[size_t(t)] = vision::image_block_at(images, uint64_t(position)+first+t) ? 0.f : 1.f;
            masked = masked || text_mask[size_t(t)] == 0.f;
        }
        ggml_init_params params{};
        params.mem_size = meta_owner_ ? meta_owner_->size() : meta_.size();
        params.mem_buffer = meta_owner_ ? meta_owner_->data() : meta_.data();
        params.no_alloc = true;
        ggml_context * ctx = meta_owner_
            ? pinned_ggml_init(params, meta_pool_, meta_owner_) : ggml_init(params);
        if (!ctx) return false;
        struct GraphRetirement {
            ggml_backend_t backend;
            ggml_context *context;
            bool fence;
            ~GraphRetirement() {
                if (fence) {
                    ggml_backend_synchronize(backend);
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
                    if (ggml_backend_is_cuda(backend))
                        ggml_backend_cuda_graph_invalidate_range(backend,
                            ggml_get_mem_buffer(context), ggml_get_mem_size(context));
#endif
                }
                ggml_free(context);
            }
        } retirement{backend, ctx, borrowed_arena != nullptr || guard != nullptr};
        const auto definition = deepseek4_define_engram_apply_graph(
            ctx, L, n_embd, n_hc, rms_eps, hc_dev, first, count, masked);
        ggml_tensor *h = definition.hc, *k = definition.keys, *out = definition.output;
        ggml_cgraph *gf = definition.graph;
        if (!gf) return false;
        // Exact receipt validation precedes even sizing/allocation. Rejection
        // cannot silently fall through to the broad, unguarded allocator path.
        if (guard && !guard->validate(gf, first, count)) return false;
        bool ok = guard
            ? allocate_prefill_arena_checked(allocator,
                ggml_backend_get_default_buffer_type(backend), gf,
                guard->max_chunk_bytes, guard->cap)
            : ggml_gallocr_alloc_graph(allocator, gf);
        if (ok) {
            if (definition.text_mask) ggml_backend_tensor_set(definition.text_mask, text_mask.data(), 0, size_t(count)*sizeof(float));
            if (!hc_dev) {
                ggml_backend_tensor_set(h, hc_host + (size_t) first * hc_width, 0, sizeof(float) * hc_width * count);
            }
            ggml_backend_tensor_set(k, keys + (size_t) first * key_width, 0, sizeof(float) * key_width * count);
            ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok && !hc_dev) {
            ggml_backend_tensor_get(out, hc_host + (size_t) first * hc_width, 0, sizeof(float) * hc_width * count);
        }
        if (!ok) return false;
    }
    // Only the updated caller-owned residual survives this operation. Large
    // split-BF16 staging must not occupy the following attention/FFN budget.
    bool reclaim = split && split[0] == '1';
    if (const char * value = std::getenv("LUCE_DS41_ENGRAM_RELEASE_ARENA")) {
        reclaim = value[0] == '1';
    }
    // Borrowed graph retirement already fenced every temporary before the
    // next metadata reuse, allocator replan, owner yield, or failure return.
    if (!borrowed_arena && reclaim && n_tokens >= 512) {
        ggml_backend_synchronize(backend);
        const size_t bytes = ggml_gallocr_get_buffer_size(alloc_, 0);
        release_arena();
        std::fprintf(stderr, "[deepseek4-engram] released %.1f MiB temporary arena\n",
                     bytes / 1048576.0);
    }
    return true;
}

static uint64_t elapsed_us(std::chrono::steady_clock::time_point t0) {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
}

// ─── Engram on the host hyper-connection paths ──────────────────────────
// A step reads the Engram rows of its tokens once, for every Engram layer;
// each Engram layer then updates the residual copies entering it, before its
// attention HC pre (model.py Transformer.forward), on the GPU that holds its
// weights. `ctx` is the sequence's n-gram context (deepseek4_engram.h).
bool ds4_engram_read_keys(const DeepSeek4Weights & w, DeepSeek4EngramTokens & ctx,
                          const int32_t * token_ids, int kv_start, int n_tokens,
                          std::vector<float> & keys, DeepSeek4StepTelemetry * telemetry) {
    const DeepSeek4EngramRuntime * engram = w.engram_runtime.get();
    if (!engram) return true;
    if (!token_ids) {
        std::fprintf(stderr, "[deepseek4] engram: the step carries no token ids\n");
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    keys.resize((size_t) engram->n_layers() * (size_t) n_tokens * engram->key_floats());
    std::string err;
    if (!engram->prepare(ctx, token_ids, kv_start, (size_t) n_tokens, keys.data(), &err)) {
        std::fprintf(stderr, "[deepseek4] %s\n", err.c_str());
        return false;
    }
    if (telemetry) telemetry->engram_read_us += elapsed_us(t0);
    return true;
}

bool ds4_engram_apply_host(ggml_backend_t backend, const DeepSeek4Weights & w, int il,
                           const std::vector<float> & keys, float * hc_state, int n_tokens,
                           DeepSeek4EngramApplyRunner & runner,
                           DeepSeek4StepTelemetry * telemetry, vision::ImageSpanView images, int position) {
    const DeepSeek4EngramRuntime * engram = w.engram_runtime.get();
    const int e = engram ? engram->layer_index(il) : -1;
    if (e < 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const float * layer_keys = keys.data() + (size_t) e * (size_t) n_tokens * engram->key_floats();
    if (!runner.run(backend, w.layers[(size_t) il], w.n_embd, w.n_hc, w.rms_eps,
                    hc_state, layer_keys, n_tokens, images, position)) {
        std::fprintf(stderr, "[deepseek4] engram apply failed at layer %d\n", il);
        return false;
    }
    if (telemetry) telemetry->engram_apply_us += elapsed_us(t0);
    return true;
}

bool ds4_engram_apply_device(ggml_backend_t backend, const DeepSeek4Weights & w, int il,
                             DeepSeek4EngramKeyView keys, ggml_tensor * hc_dev, int n_tokens,
                             DeepSeek4EngramApplyRunner & runner,
                             DeepSeek4StepTelemetry * telemetry,
                             ggml_gallocr * borrowed_arena, vision::ImageSpanView images, int position,
                             const DeepSeek4EngramAllocationGuard * guard) {
    const DeepSeek4EngramRuntime * engram = w.engram_runtime.get();
    const int e = engram ? engram->layer_index(il) : -1;
    if (e < 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const float * layer_keys = n_tokens>0
        ? keys.select(e,engram->n_layers(),(size_t)n_tokens*engram->key_floats()) : nullptr;
    if(!layer_keys) {std::fprintf(stderr,"[deepseek4] invalid Engram key view at layer %d\n",il);return false;}
    if (!runner.run_device(backend, w.layers[(size_t) il], w.n_embd, w.n_hc, w.rms_eps,
                           hc_dev, layer_keys, n_tokens, borrowed_arena, images, position, guard)) {
        std::fprintf(stderr, "[deepseek4] engram device apply failed at layer %d\n", il);
        return false;
    }
    if (telemetry) telemetry->engram_apply_us += elapsed_us(t0);
    return true;
}

}  // namespace luce::common
