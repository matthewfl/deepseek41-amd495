#include "dspark_head_bindings.h"
#include "draft_block_policy.h"
#include <ctime>
#include "deepseek4_vocab.h"
#include "common/dspark_draft_vocab_policy.h"
// DeepSeek-V4-Flash DSpark speculative decode: DFlashTarget adapter + spec loop.
//
// The drafter (DSparkDrafter, deepseek4_dspark.{h,cpp}) proposes block_size
// candidates conditioned on captured target features; the DS4 target verifies
// them in one batched forward. Feature capture + verify live in
// deepseek4_dspark_verify_forward (deepseek4_graph.cpp). The DSpark Markov head
// (common/dspark_head.cpp) is target-agnostic and reused verbatim.
//
// Fast spec loop (default): ONE batched verify per step, verify width capped
// at DS4_SPEC_Q=4 tokens (seed + 3 candidates). With q <= ratio(4) the verify
// crosses at most one compression boundary and never aliases rolling-state
// rows, so rejection rollback needs no full KV snapshot:
//   - at-risk raw ring rows are saved before the verify and rejected rows are
//     restored after wrap (accepted rows remain committed),
//   - comp rows are index-addressed (pos / ratio)        -> idempotent,
//   - n_comp / n_index_comp are pure functions of commit position,
//   - rejected compressor ring rows are restored in both ratio-4 and
//     ratio-128 layers; a later pool reads these even before replacement,
//   - the ratio-4 prev-half is also restored when a rejected boundary flushed
//     current rows into it. Accepted boundaries and current rows are kept.
// The legacy full-snapshot + double-verify path is kept behind
// LUCE_DS4_FULL_SNAP=1 for A/B validation.

#include "deepseek4_dspark.h"
#include "deepseek4_dspark_target.h"
#include "deepseek4_dspark_session.h"
#include "dspark_request_progress.h"
#include "dspark_greedy_accept.h"
#include "dspark_reference_capture.h"
#include "thinking_budget.h"
#include "deepseek4_internal.h"
#include "cluster/cluster_decision_hooks.h"
#include "cluster/fast_reduce.h"
#include "deepseek4_cluster.h"
#include "deepseek4_snapshot.h"
#include "deepseek4_roctx.h"
#include "internal.h"
#include "common/adaptive_spec_width.h"
#include "common/dspark_head.h"
#include "common/dspark_head_sizing.h"
#include "common/cuda_graph_overrides.h"
#include "common/pinned_snapshot_buffer.h"
#include "diagnostic_workspace_plan.h"
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
#include "adaptive_mixed_registry.h"
#include "common/gpu_runtime_compat.h"
#endif

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cuda-eager-replay.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <limits>
#include <optional>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace luce::common {

// ── DFlashTarget adapter over the DS4 target ────────────────────────────
class DeepSeek4DFlashTarget : public DFlashTarget {
public:
    DeepSeek4DFlashTarget(const DeepSeek4Weights & w, DeepSeek4Cache * cache,
                          ggml_backend_t backend, int device, ggml_backend_t snap_backend,
                          std::vector<int> capture_ids, int mask_tok,
                          MoeHybridStorage * moe_hybrid,
                          MoeExpertComputeRuntime * expert_runtime,
                          MoeHybridRoutingStats * routing_stats,
                          DeepSeek4SnapshotAllocator snapshot_allocator = {},
                          DSparkTargetOperations * operations = nullptr)
        : w_(w), cache_(cache), backend_(backend), device_(device), snap_backend_(snap_backend),
          capture_ids_(std::move(capture_ids)), mask_tok_(mask_tok),
          moe_hybrid_(moe_hybrid), expert_runtime_(expert_runtime),
          routing_stats_(routing_stats), snapshot_allocator_(std::move(snapshot_allocator)), operations_(operations) {}

    void bind_host_scratch(const DSparkHostScratch &scratch) {
        if (!scratch.owner) return;
        verify_features_.bind(scratch.verify_features);
        verify_logits_.bind(scratch.verify_logits);
    }
    ~DeepSeek4DFlashTarget() override { if (operations_) { operations_->set_telemetry(nullptr); operations_->cancel(); } clear_snapshot(); }

    bool verify_batch(const std::vector<int32_t> & tokens, int base_pos, int & last_tok,
                      std::vector<int32_t> * all_argmax = nullptr,
                      bool capture_ssm_intermediates = false) override {
        (void) capture_ssm_intermediates;
        if (operations_) {
            std::vector<int32_t> argmax;
            bool verified;
            if (verify_features_.bounded()) {
                verify_features_.resize(tokens.size() * capture_ids_.size() * size_t(w_.n_embd));
                verify_logits_.resize(keep_logits_ ? tokens.size() * size_t(w_.n_vocab) : 0);
                verified = operations_->verify_bounded(tokens, base_pos, argmax,
                    verify_logits_.span(), verify_features_.span());
            } else verified = operations_->verify(tokens, base_pos, argmax,
                    keep_logits_ ? &verify_logits_.legacy() : nullptr, verify_features_.legacy());
            if (!verified ||
                argmax.size() != tokens.size() ||
                verify_features_.size() != tokens.size() * capture_ids_.size() * size_t(w_.n_embd) ||
                (keep_logits_ && verify_logits_.size() != tokens.size() * size_t(w_.n_vocab)))
                return false;
            verify_n_ = int(tokens.size());
            last_tok = argmax.back();
            if (all_argmax) *all_argmax = std::move(argmax);
            return true;
        }
        const int n = (int) tokens.size();
        embed_buf_.resize((size_t) n * w_.n_embd);
        if (!w_.embedder.embed(tokens.data(), n, embed_buf_.data())) {
            std::fprintf(stderr, "[ds4-verify] embed FAILED n=%d tok0=%d tok1=%d vocab=%d\n",
                         n, n > 0 ? tokens[0] : -1, n > 1 ? tokens[1] : -1, w_.n_vocab);
            return false;
        }
        // Sequential verify: q single-token forwards through the same cached
        // graph as ordinary AR decode. This preserves target arithmetic; exact
        // rollback still requires a full snapshot and replay after rejection.
        // LUCE_DS4_SEQ_VERIFY is a diagnostic. The supported reference mode,
        // LUCE_DS4_SPEC_REFERENCE_EXACT, enables both requirements together.
        const bool seq_verify = [] {
            const char * exact =
                std::getenv("LUCE_DS4_SPEC_REFERENCE_EXACT");
            const char * sequential =
                std::getenv("LUCE_DS4_SEQ_VERIFY");
            return (exact && *exact && *exact != '0') ||
                   (sequential && *sequential && *sequential != '0');
        }();
        if (seq_verify) {
            boundary_checkpoint_.clear();
            std::vector<int32_t> am_all;
            std::vector<float> feat_all;
            std::vector<float> logits_all;
            am_all.reserve(n);
            for (int t = 0; t < n; t++) {
                std::vector<int32_t> am1;
                std::vector<float> feat1;
                std::vector<float> logits1;
                if (!deepseek4_dspark_verify_forward(backend_, device_, w_, *cache_, capture_ids_,
                                                     embed_buf_.data() + (size_t) t * w_.n_embd,
                                                     tokens.data() + t, 1, base_pos + t, am1,
                                                     keep_logits_ ? &logits1 : nullptr,
                                                     feat1, telemetry_,
                                                     /*allow_graph_reuse=*/true,
                                                     moe_hybrid_, expert_runtime_,
                                                     routing_stats_, nullptr)) {
                    return false;
                }
                if (am1.empty()) return false;
                am_all.push_back(am1[0]);
                feat_all.insert(feat_all.end(), feat1.begin(), feat1.end());
                if (keep_logits_) logits_all.insert(logits_all.end(), logits1.begin(), logits1.end());
            }
            verify_features_.legacy() = std::move(feat_all);
            if (keep_logits_) verify_logits_.legacy() = std::move(logits_all);
            last_tok = am_all.back();
            verify_n_ = n;
            if (all_argmax) *all_argmax = std::move(am_all);
            return true;
        }
        std::vector<int32_t> am;
        // Reuse the normal cached graph for q==1 so reference verification has
        // exactly the same target arithmetic as ordinary AR decode.
        if (!deepseek4_dspark_verify_forward(backend_, device_, w_, *cache_, capture_ids_,
                                             embed_buf_.data(), tokens.data(), n, base_pos, am,
                                             keep_logits_ ? &verify_logits_.legacy() : nullptr,
                                             verify_features_.legacy(), telemetry_,
                                             /*allow_graph_reuse=*/true,
                                             moe_hybrid_, expert_runtime_,
                                             routing_stats_,
                                             &boundary_checkpoint_,
                                             &window_rows_)) {
            return false;
        }
        if (am.empty()) return false;
        last_tok = am.back();
        verify_n_ = n;
        if (all_argmax) *all_argmax = std::move(am);
        return true;
    }

    // Hands the verify logits over instead of copying them (q rows of the
    // full vocabulary per sampled step): one read per verify, and the next
    // verify rebuilds the buffer. A second read fails rather than return a
    // stale step.
    bool read_verify_logits(int n_tokens, std::vector<float> & out) override {
        if (!keep_logits_ || n_tokens < 1 || verify_logits_.empty()) return false;
        const size_t need = size_t(n_tokens) * size_t(w_.n_vocab);
        if (verify_logits_.size() < need) return false;
        if (verify_logits_.bounded()) {
            // An explicitly requested legacy EndState owns its result vector;
            // ordinary paged inference keeps this payload in admitted storage.
            out.assign(verify_logits_.data(), verify_logits_.data() + need);
        } else {
            out.swap(verify_logits_.legacy());
            out.resize(need);
        }
        verify_logits_.clear();
        return true;
    }

    bool read_verify_logits_buffer(int count, DSparkFloatBuffer &out) {
        if (!out.bounded()) return read_verify_logits(count, out.legacy());
        const size_t values = size_t(count) * size_t(w_.n_vocab);
        if (!keep_logits_ || verify_logits_.size() < values) return false;
        out.resize(values);
        std::memmove(out.data(), verify_logits_.data(), values * sizeof(float));
        verify_logits_.clear(); // The separate output view retains its own size.
        return true;
    }
    bool snapshot_kv() override { return deepseek4_snapshot_save(*cache_, snap_backend_, snap_, nullptr, snapshot_allocator_); }
    bool restore_kv() override { return deepseek4_snapshot_restore(snap_, *cache_); }

    bool is_eos(int token) const override { return deepseek4_is_eos_tok(token, w_); }

    bool embed_tokens(const int32_t * tokens, int n, float * out) const override {
        return w_.embedder.embed(tokens, n, out);
    }

    bool project_hidden_to_tokens(const float * hidden, int n_tokens,
                                  std::vector<int32_t> & tokens_out) override {
        std::vector<float> logits;
        if (!project_hidden_to_logits(hidden, n_tokens, logits)) return false;
        tokens_out.resize(n_tokens);
        for (int t = 0; t < n_tokens; t++) {
            const float * row = logits.data() + (size_t) t * w_.n_vocab;
            int best = 0; float bv = row[0];
            for (int i = 1; i < w_.n_vocab; i++) if (row[i] > bv) { bv = row[i]; best = i; }
            tokens_out[t] = best;
        }
        return true;
    }

    // The drafter hidden is already out_norm'd (drafter tail); project with the
    // tied target lm_head only (mul_mat, no norm), matching the reference head.
    bool project_hidden_to_logits(const float * hidden, int n_tokens,
                                  std::vector<float> & logits_out) override {
        if (n_tokens <= 0) return false;
        ggml_init_params ip{};
        ip.mem_size = DSparkHiddenLogitsMetadataBytes;
        ip.no_alloc = true;
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) return false;
        const auto graph = dspark_define_hidden_logits_graph(ctx, w_.output, w_.n_embd, n_tokens);
        auto *gf = graph.graph;
        auto *h = graph.hidden;
        auto *logits = graph.logits;
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
            if (alloc) ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_tensor_set(h, hidden, 0, sizeof(float) * (size_t) w_.n_embd * n_tokens);
        const ggml_status st = ggml_backend_graph_compute(backend_, gf);
        if (st != GGML_STATUS_SUCCESS) { ggml_gallocr_free(alloc); ggml_free(ctx); return false; }
        logits_out.resize((size_t) n_tokens * w_.n_vocab);
        ggml_backend_tensor_get(logits, logits_out.data(), 0, sizeof(float) * logits_out.size());
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return true;
    }

    ggml_tensor * lm_head_tensor() override { return w_.output; }
    int hidden_size() const override { return w_.n_embd; }
    int mask_token_id() const override { return mask_tok_; }
    const std::vector<int> & capture_layer_ids() const override { return capture_ids_; }

    void set_keep_logits(bool b) { keep_logits_ = b; }
    void set_telemetry(DeepSeek4StepTelemetry * t) { telemetry_ = t; if (operations_) operations_->set_telemetry(t); }
    DSparkSpan<const float> last_features() const { return {verify_features_.data(), verify_features_.size()}; }
    int last_verify_n() const { return verify_n_; }
    bool restore_first_boundary_checkpoint() {
        if (!boundary_checkpoint_.available ||
            boundary_checkpoint_.layers.size() != cache_->layers.size()) {
            return false;
        }
        auto valid_pair = [](ggml_tensor * src, ggml_tensor * dst) {
            if (!src && !dst) return true;
            return src && dst && src->type == dst->type &&
                ggml_nelements(src) == ggml_nelements(dst) &&
                src->buffer && dst->buffer;
        };
        for (const DeepSeek4SpecBoundaryCheckpointLayer & layer :
             boundary_checkpoint_.layers) {
            if (!valid_pair(layer.attn_kv_src, layer.attn_kv_dst) ||
                !valid_pair(layer.attn_score_src, layer.attn_score_dst) ||
                !valid_pair(layer.index_kv_src, layer.index_kv_dst) ||
                !valid_pair(layer.index_score_src, layer.index_score_dst)) {
                return false;
            }
        }
        bool copied = false;
        // One launch for every layer's pair on a CUDA/HIP backend (a blit per
        // tensor costs a dispatch each, four per layer); the pairs are
        // disjoint, so their order does not matter.
        std::vector<ggml_cuda_copy_desc> descs;
        const bool batch = ggml_backend_is_cuda(backend_);
        auto copy_pair = [&](ggml_tensor * src, ggml_tensor * dst) {
            if (!src) return;
            if (batch && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
                ggml_nbytes(src) == ggml_nbytes(dst)) {
                descs.push_back({src->data, dst->data, ggml_nbytes(src)});
            } else {
                ggml_backend_tensor_copy_async(backend_, backend_, src, dst);
            }
            copied = true;
        };
        for (const DeepSeek4SpecBoundaryCheckpointLayer & layer :
             boundary_checkpoint_.layers) {
            copy_pair(layer.attn_kv_src, layer.attn_kv_dst);
            copy_pair(layer.attn_score_src, layer.attn_score_dst);
            copy_pair(layer.index_kv_src, layer.index_kv_dst);
            copy_pair(layer.index_score_src, layer.index_score_dst);
        }
        if (!descs.empty()) {
            ggml_backend_cuda_copy_batch_async(backend_, descs.data(), (int) descs.size());
        }
        return copied;
    }
    void clear_snapshot() { free_deepseek4_snapshot(snap_); }
    const Ds4VerifyWindowRows & last_window_rows() const { return window_rows_; }

private:
    const DeepSeek4Weights & w_;
    DeepSeek4Cache * cache_;
    ggml_backend_t backend_;
    int device_;
    ggml_backend_t snap_backend_;
    std::vector<int> capture_ids_;
    int mask_tok_;
    DeepSeek4Snapshot snap_{};
    DeepSeek4StepTelemetry * telemetry_ = nullptr;
    bool keep_logits_ = false;
    int verify_n_ = 0;
    std::vector<float> embed_buf_;
    DSparkFloatBuffer verify_logits_;
    DSparkFloatBuffer verify_features_;
    DeepSeek4SpecBoundaryCheckpoint boundary_checkpoint_;
    Ds4VerifyWindowRows window_rows_;
    MoeHybridStorage * moe_hybrid_ = nullptr;
    MoeExpertComputeRuntime * expert_runtime_ = nullptr;
    MoeHybridRoutingStats * routing_stats_ = nullptr;
    DeepSeek4SnapshotAllocator snapshot_allocator_;
    DSparkTargetOperations * operations_ = nullptr;
};

namespace {

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
// Phase-only loans are released to the normal inference promise before this
// owner can start another prefill. The receipt is actual freed pool storage,
// not a HIP-free estimate or promised future deallocation.
struct MtpDecodeWorkspacePhase {
    std::shared_ptr<luce::deepseek4::AdaptiveMixedRegistry> runtime;
    std::shared_ptr<OptionalWorkspaceLoans> loans;
    size_t credit=0;
    MtpDecodeWorkspacePhase(std::shared_ptr<luce::deepseek4::AdaptiveMixedRegistry> r,
                            size_t actual_trimmed)
      :runtime(std::move(r)),loans(runtime->mtp_decode_workspace_loans()) {
        credit=std::min(actual_trimmed,size_t(256u<<20));
        if(!loans||!credit)throw std::runtime_error("no actual trimmed inference workspace receipt for MTP snapshot");
        loans->release_verified_workspace_reservation(credit);
    }
    ~MtpDecodeWorkspacePhase(){
        try {
            if(!loans->acquire_workspace(credit)) {
                runtime->poison_inference();
                std::fprintf(stderr,"[ds4-spec] MTP snapshot workspace still borrowed at phase exit; inference poisoned\n");
            }
        }catch(...){runtime->poison_inference();}
    }
};
#endif

// Owns the serial call's numerical resources, not its borrowed request/cache
// bindings. Declaration order is intentional: rollback and target snapshots
// retire before their CPU backend; workspace credit is returned last. No
// suspended round may outlive this object or its external model/cache owners.
struct DSparkDenseCacheBinding {
    DeepSeek4Cache * value;
    DSparkDenseCacheBinding(DeepSeek4Cache & cache) : value(&cache) {}
    DSparkDenseCacheBinding(std::nullptr_t) : value(nullptr) {}
    DeepSeek4Cache & require() const {
        if (!value) throw std::logic_error("dense DSpark cache is unavailable");
        return *value;
    }
};
using SnapshotBackendLease = std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)>;
struct DSparkSerialExecutionOwner {
    std::shared_ptr<void> workspace_phase;
    SnapshotBackendLease snapshot_backend;
    DeepSeek4DFlashTarget target;
    DeepSeek4SpecRollback rollback;
    DeepSeek4StepTelemetry telemetry{};
    DraftWeights draft;

    DSparkSerialExecutionOwner(const DeepSeek4Weights & weights, DSparkDenseCacheBinding cache,
            ggml_backend_t backend, int device, const DSparkDrafter & drafter,
            SnapshotBackendLease snapshots, DeepSeek4SnapshotAllocator allocator,
            std::shared_ptr<void> workspace, MoeHybridStorage * hybrid,
            MoeExpertComputeRuntime * expert_runtime, MoeHybridRoutingStats * routing_stats,
            DSparkTargetOperations * operations = nullptr)
        : workspace_phase(std::move(workspace)), snapshot_backend(std::move(snapshots)),
          target(weights, cache.value, backend, device, snapshot_backend.get(),
                 drafter.capture_layer_ids, drafter.mask_token_id, hybrid,
                 expert_runtime, routing_stats, std::move(allocator), operations),
          draft(make_dspark_shim(drafter)) {}

    DSparkSerialExecutionOwner(const DSparkSerialExecutionOwner &) = delete;
    DSparkSerialExecutionOwner & operator=(const DSparkSerialExecutionOwner &) = delete;
};


bool spec_env_flag(const char * name) {
    const char * v = std::getenv(name);
    return v && *v && *v != '0';
}

// True unless the variable is set to an explicit "0": for switches whose
// default is on.
bool spec_env_default_on(const char * name) {
    const char * value = std::getenv(name);
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// Adaptive verify width policy. The controller may pick any seed-inclusive
// width from kDs4AdaptiveMinWidth up to the request cap (DS4_Q5_VERIFY_TOKENS
// on the q5 path). kDs4VerifyWidthCostMs[q] is the total target-step cost of
// width q measured with the six-expert gfx1151 fused verifier, including the
// fixed drafter/head work (DSpark computes its whole proposal block whatever
// the verify width). Only the ratios matter: q3 costs almost as much as q4,
// so high-acceptance text settles on q4/q5 while low-acceptance prose drops
// to q2/q3. The controller takes the curve as a shape: it scales it to the
// widths measured on this machine and measures a wider width before trusting
// the curve's price for it, so a machine with a flatter curve (a two-box
// cluster) widens on its own. The fused verify cache is sized so every width
// stays resident across the ratio-4 phases.
constexpr int kDs4AdaptiveMinWidth = 2;
// Depths whose confidence-head score decides the width. The head was
// calibrated on q<=4 traffic (three candidates); the fourth candidate of a q5
// verify is decided by the learned conditional acceptance until its own
// score is shown calibrated (see the per-depth calibration line under
// LUCE_DS4_TIMING).
constexpr int kDs4ConfidenceDepths = 3;
constexpr float kDs4VerifyWidthCostMs[DS4_Q5_VERIFY_TOKENS + 1] = {
    0.0f, 0.0f, 75.0f, 100.0f, 122.0f, 123.0f};

// ── Light rollback state ────────────────────────────────────────────────
// Save the ratio-4 rolling state, HC state, and the ring rows a speculative
// verify may overwrite. Pinned host storage lets the GPU copy this compact
// rollback state on its stream before the verifier without a host fence.
// prev-half = first 4 rows of a [comp_width, 8] ratio-4 rolling state.
// Ratio-128 states need only the touched ring rows, not the full 128 rows.
constexpr int kRollbackMaxTokens = 6; // Preserve the existing raw-ring staging capacity.
// Default V4.1 verify width (seed + two drafts): q=3 beat q=4..6 on the
// hybrid tier (count 13.0, code 15.0 tok/s against 13.4/13.7 at q=4).
constexpr int kDs4TokenwiseVerifyDefaultWidth = 3;

size_t prev_half_bytes(const ggml_tensor * t) {
    return t && t->ne[1] == 8 ? (size_t) t->nb[1] * 4 : 0;
}

size_t rollback_state_bytes(const ggml_tensor * t) {
    if (!t) return 0;
    if (t->ne[1] == 8) return 2 * prev_half_bytes(t);
    return t->ne[1] == 128 ? t->nb[1] * kRollbackMaxTokens : 0;
}

int rollback_ring_row(const ggml_tensor * t, int pos) {
    const int period = t->ne[1] == 8 ? 4 : (int) t->ne[1];
    const int row = pos % period;
    return row < 0 ? row + period : row;
}

size_t align_up_rollback(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

void assign_pinned_span(DeepSeek4SpecRollback::PinnedSpan & span, size_t bytes,
                        size_t & total) {
    if (bytes == 0) {
        span = {};
        return;
    }
    total = align_up_rollback(total, 64);
    span.offset = total;
    span.size = bytes;
    total += bytes;
}

size_t assign_rollback_spans(const DeepSeek4Cache & cache, DeepSeek4SpecRollback & rb) {
    rb.layers.resize(cache.layers.size());
    size_t total = 0;
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const DeepSeek4LayerCache & lc = cache.layers[il];
        DeepSeek4SpecRollback::Layer & s = rb.layers[il];
        assign_pinned_span(
            s.pinned_attn_kv, rollback_state_bytes(lc.attn_compressor.state_kv), total);
        assign_pinned_span(
            s.pinned_attn_sc, rollback_state_bytes(lc.attn_compressor.state_score), total);
        assign_pinned_span(
            s.pinned_idx_kv, rollback_state_bytes(lc.indexer_compressor.state_kv), total);
        assign_pinned_span(
            s.pinned_idx_sc, rollback_state_bytes(lc.indexer_compressor.state_score), total);
        s.raw_row_bytes = lc.raw_kv
            ? ggml_row_size(lc.raw_kv->type, lc.raw_kv->ne[0]) : 0;
        // The DSpark artifact exposes five proposal rows, so the widest
        // verifier batch is seed + five candidates.
        assign_pinned_span(s.pinned_raw_rows, s.raw_row_bytes * kRollbackMaxTokens, total);
    }
    assign_pinned_span(
        rb.pinned_hc, cache.hc_state ? ggml_nbytes(cache.hc_state) : 0, total);
    return total;
}

bool init_pinned_rollback(const DeepSeek4Cache & cache, DeepSeek4SpecRollback & rb,
                          ggml_backend_t backend) {
    if (rb.pinned_buf) return true;
    const size_t total = assign_rollback_spans(cache, rb);
    if (total == 0) return false;

    if (rb.pinned_allocator) {
        rb.pinned_context=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
        if (!rb.pinned_context) throw std::bad_alloc();
        ggml_new_tensor_1d(rb.pinned_context,GGML_TYPE_I8,int64_t(total));
        rb.pinned_buf=rb.pinned_allocator(rb.pinned_context);
        if (!rb.pinned_buf)
            throw std::runtime_error("bounded MTP tail rollback arena exhausted");
    } else {
        ggml_backend_dev_t device = ggml_backend_get_device(backend);
        ggml_backend_buffer_type_t buft =
            device ? ggml_backend_dev_host_buffer_type(device) : nullptr;
        if (!buft) return false;
        rb.pinned_buf = ggml_backend_buft_alloc_buffer(buft, total);
    }
    if (!rb.pinned_buf) return false;
    rb.pinned_base =
        static_cast<uint8_t *>(ggml_backend_buffer_get_base(rb.pinned_buf));
    if (!rb.pinned_base) {
        ggml_backend_buffer_free(rb.pinned_buf);
        rb.pinned_buf = nullptr;
        return false;
    }
    return true;
}

bool device_rollback_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LUCE_DS4_DEVICE_ROLLBACK");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

bool rollback_tensor_on(const ggml_tensor * t, ggml_backend_buffer_type_t buft) {
    if (!t) return true;
    const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    const bool on = buf && ggml_backend_buffer_get_type(buf) == buft;
    if (!on) {
        // Device staging falls back to one copy per saved row; say which
        // tensor forced that, once.
        static bool reported = false;
        if (!reported) {
            reported = true;
            std::fprintf(stderr,
                "[ds4-spec] device rollback staging off: %s is in %s, not %s\n",
                t->name, buf ? ggml_backend_buft_name(ggml_backend_buffer_get_type(buf)) : "(no buffer)",
                ggml_backend_buft_name(buft));
        }
    }
    return on;
}

// Device staging needs every saved tensor in the backend's own device memory,
// because the batched copy runs as one kernel on that device.
bool init_device_rollback(const DeepSeek4Cache & cache, DeepSeek4SpecRollback & rb,
                          ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) return false;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    if (!rollback_tensor_on(cache.hc_state, buft)) return false;
    for (const DeepSeek4LayerCache & lc : cache.layers) {
        if (!rollback_tensor_on(lc.attn_compressor.state_kv, buft) ||
            !rollback_tensor_on(lc.attn_compressor.state_score, buft) ||
            !rollback_tensor_on(lc.indexer_compressor.state_kv, buft) ||
            !rollback_tensor_on(lc.indexer_compressor.state_score, buft) ||
            !rollback_tensor_on(lc.raw_kv, buft)) {
            return false;
        }
    }
    const size_t total = assign_rollback_spans(cache, rb);
    if (total == 0) return false;
    if (rb.device_buf && rb.device_backend == backend && rb.device_bytes == total) {
        return true;
    }
    // A different backend or cache layout: retire the old staging once its
    // copies have drained, then allocate for the new one.
    if (rb.device_buf) {
        if (rb.device_backend) ggml_backend_synchronize(rb.device_backend);
        ggml_backend_buffer_free(rb.device_buf);
        rb.device_buf = nullptr;
        rb.device_base = nullptr;
        rb.device_backend = nullptr;
        rb.device_bytes = 0;
    }
    rb.device_buf = ggml_backend_alloc_buffer(backend, total);
    if (!rb.device_buf) return false;
    rb.device_base =
        static_cast<uint8_t *>(ggml_backend_buffer_get_base(rb.device_buf));
    if (!rb.device_base) {
        ggml_backend_buffer_free(rb.device_buf);
        rb.device_buf = nullptr;
        return false;
    }
    rb.device_backend = backend;
    rb.device_bytes = total;
    return true;
}

// Collects the copies of one save or apply for a single batched launch. A
// later copy to the same destination replaces the earlier one, matching the
// last-writer-wins order of the per-row path.
struct RollbackCopies {
    std::vector<ggml_cuda_copy_desc> descs;
    void add(const void * src, void * dst, size_t nbytes) {
        for (ggml_cuda_copy_desc & d : descs) {
            if (d.dst == dst && d.nbytes == nbytes) {
                d.src = src;
                return;
            }
        }
        descs.push_back({src, dst, nbytes});
    }
    void flush(ggml_backend_t backend) {
        ggml_backend_cuda_copy_batch_async(backend, descs.data(), (int) descs.size());
        descs.clear();
    }
};

void save_rollback_state(ggml_backend_t backend, ggml_tensor * t,
                         uint8_t * dst, bool async_copy, int pos, int count,
                         RollbackCopies * copies = nullptr) {
    if (rollback_state_bytes(t) == 0) return;
    const bool rolling = t->ne[1] == 8;
    const size_t bytes = rolling ? rollback_state_bytes(t) : t->nb[1];
    for (int i = 0; i < (rolling ? 1 : count); ++i) {
        const size_t offset = rolling ? 0 : rollback_ring_row(t, pos + i) * t->nb[1];
        if (copies) {
            copies->add((const uint8_t *) t->data + offset, dst + i * bytes, bytes);
        } else if (async_copy) {
            ggml_backend_tensor_get_async(backend, t, dst + i * bytes, offset, bytes);
        } else {
            ggml_backend_tensor_get(t, dst + i * bytes, offset, bytes);
        }
    }
}

void restore_rollback_state(ggml_backend_t backend, ggml_tensor * t,
                            const uint8_t * src, bool async_copy,
                            int pos, int count, int first_rejected, bool restore_prev,
                            RollbackCopies * copies = nullptr) {
    if (rollback_state_bytes(t) == 0) return;
    const bool rolling = t->ne[1] == 8;
    if (rolling && restore_prev) {
        const size_t bytes = prev_half_bytes(t);
        if (copies) copies->add(src, t->data, bytes);
        else if (async_copy) ggml_backend_tensor_set_async(backend, t, src, 0, bytes);
        else            ggml_backend_tensor_set(t, src, 0, bytes);
    }
    // A rejected row whose ring slot is shared with a committed row of the
    // same batch keeps the committed write: with five tokens the fifth
    // token's slot is the seed's. In an undone flush the seed row is put
    // back by deepseek4_spec_restore_seed_row before this runs; in a kept
    // flush the slot belongs to a rejected post-boundary position and is
    // rewritten before it is ever pooled.
    const int period = rolling ? 4 : (int) t->ne[1];
    for (int i = first_rejected; i < count; ++i) {
        if (i >= period && i - period < first_rejected) continue;
        const int row = (rolling ? 4 : 0) + rollback_ring_row(t, pos + i);
        const size_t offset = row * t->nb[1];
        const uint8_t * saved = src + (rolling ? offset : i * t->nb[1]);
        if (copies) {
            copies->add(saved, (uint8_t *) t->data + offset, t->nb[1]);
        } else if (async_copy) {
            ggml_backend_tensor_set_async(backend, t, saved, offset, t->nb[1]);
        } else {
            ggml_backend_tensor_set(t, saved, offset, t->nb[1]);
        }
    }
}

void spec_rollback_save(const DeepSeek4Cache & cache, DeepSeek4SpecRollback & rb,
                        ggml_backend_t backend, bool async_copy,
                        bool pinned_copy, int raw_pos, int raw_count) {
    if (rb.pinned_allocator && !backend)
        throw std::invalid_argument("admitted MTP rollback requires an execution backend");
    // Device staging does not depend on the legacy async/pinned switches:
    // without them every row would otherwise be a blocking host copy.
    const bool use_device = !rb.pinned_allocator && backend && device_rollback_enabled() &&
        init_device_rollback(cache, rb, backend);
    ggml_backend_t saved_backend =
        (use_device || async_copy || pinned_copy || rb.pinned_allocator) ? backend : nullptr;
    if (rb.async_backend && rb.async_backend != saved_backend) {
        ggml_backend_synchronize(rb.async_backend);
    }
    rb.async_backend = saved_backend;
    rb.raw_pos = raw_pos;
    rb.raw_count = std::clamp(raw_count, 0, kRollbackMaxTokens);
    rb.layers.resize(cache.layers.size());
    const bool use_pinned =
        !use_device && (pinned_copy || rb.pinned_allocator) && init_pinned_rollback(cache, rb, backend);
    rb.uses_pinned_copy = use_pinned;
    rb.uses_device_copy = use_device;
    const bool use_staged = use_device || use_pinned;
    uint8_t * staged_base = use_device ? rb.device_base : rb.pinned_base;
    RollbackCopies device_copies;
    RollbackCopies * copies = use_device ? &device_copies : nullptr;
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const DeepSeek4LayerCache & lc = cache.layers[il];
        DeepSeek4SpecRollback::Layer & s = rb.layers[il];
        auto save_state = [&](ggml_tensor * t, std::vector<uint8_t> & buf,
                              const DeepSeek4SpecRollback::PinnedSpan & span) {
            const size_t bytes = rollback_state_bytes(t);
            if (bytes == 0) { buf.clear(); return; }
            if (use_staged) {
                GGML_ASSERT(span.size == bytes);
            } else {
                buf.resize(bytes);
            }
            save_rollback_state(backend, t,
                use_staged ? staged_base + span.offset : buf.data(),
                use_staged || async_copy, rb.raw_pos, rb.raw_count, copies);
        };
        save_state(lc.attn_compressor.state_kv, s.attn_kv, s.pinned_attn_kv);
        save_state(lc.attn_compressor.state_score, s.attn_sc, s.pinned_attn_sc);
        save_state(lc.indexer_compressor.state_kv, s.idx_kv, s.pinned_idx_kv);
        save_state(lc.indexer_compressor.state_score, s.idx_sc, s.pinned_idx_sc);

        s.raw_row_bytes = lc.raw_kv
            ? ggml_row_size(lc.raw_kv->type, lc.raw_kv->ne[0]) : 0;
        if (!lc.raw_kv || lc.raw_kv->ne[1] <= 0 ||
            s.raw_row_bytes == 0 || rb.raw_count == 0) {
            s.raw_rows.clear();
            continue;
        }
        if (!use_staged) {
            s.raw_rows.resize(s.raw_row_bytes * kRollbackMaxTokens);
        }
        for (int t = 0; t < rb.raw_count; ++t) {
            int row = (rb.raw_pos + t) % (int) lc.raw_kv->ne[1];
            if (row < 0) row += (int) lc.raw_kv->ne[1];
            uint8_t * dst = use_staged
                ? staged_base + s.pinned_raw_rows.offset +
                      (size_t) t * s.raw_row_bytes
                : s.raw_rows.data() + (size_t) t * s.raw_row_bytes;
            if (copies) {
                copies->add((const uint8_t *) lc.raw_kv->data +
                                (size_t) row * lc.raw_kv->nb[1],
                            dst, s.raw_row_bytes);
            } else if (use_pinned || async_copy) {
                ggml_backend_tensor_get_async(
                    backend, lc.raw_kv, dst,
                    (size_t) row * lc.raw_kv->nb[1], s.raw_row_bytes);
            } else {
                ggml_backend_tensor_get(
                    lc.raw_kv, dst,
                    (size_t) row * lc.raw_kv->nb[1], s.raw_row_bytes);
            }
        }
    }
    if (cache.hc_state) {
        const size_t bytes = ggml_nbytes(cache.hc_state);
        if (copies) {
            copies->add(cache.hc_state->data, staged_base + rb.pinned_hc.offset, bytes);
        } else if (use_pinned) {
            ggml_backend_tensor_get_async(
                backend, cache.hc_state,
                rb.pinned_base + rb.pinned_hc.offset, 0, bytes);
        } else {
            if (rb.hc_state.size() != bytes) rb.hc_state.resize(bytes);
            if (async_copy) {
                ggml_backend_tensor_get_async(
                    backend, cache.hc_state, rb.hc_state.data(), 0, bytes);
            } else {
                ggml_backend_tensor_get(cache.hc_state, rb.hc_state.data(), 0, bytes);
            }
        }
    }
    if (copies) copies->flush(backend);
}

// Truncate the cache to commit_pos. restore_prev is set when the verify
// crossed a ratio-4 boundary at-or-past commit_pos: that flush filled the
// prev-half rows with a chunk containing rejected tokens, so put the
// pre-verify rows back. (A boundary strictly inside the committed range is a
// legitimate flush and must be kept.) Rejected current/ring rows are restored
// regardless of whether a ratio-4 boundary was crossed.
void spec_rollback_apply(const DeepSeek4SpecRollback & rb, const DeepSeek4Weights & w,
                         DeepSeek4Cache & cache, int commit_pos, bool restore_prev) {
    ggml_backend_t backend = rb.async_backend;
    const bool async_copy = backend != nullptr;
    const bool use_pinned = rb.uses_pinned_copy;
    const bool use_device = rb.uses_device_copy;
    GGML_ASSERT(!use_pinned || (backend && rb.pinned_buf && rb.pinned_base));
    GGML_ASSERT(!use_device || (backend && rb.device_buf && rb.device_base));
    const bool use_staged = use_device || use_pinned;
    const uint8_t * staged_base = use_device ? rb.device_base : rb.pinned_base;
    RollbackCopies device_copies;
    RollbackCopies * copies = use_device ? &device_copies : nullptr;
    cache.cur_pos = commit_pos;
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        DeepSeek4LayerCache & lc = cache.layers[il];
        const uint32_t ratio = il < w.compress_ratios.size() ? w.compress_ratios[il] : 0;
        // Only the owner of the compressed rows counts them (V4.1 readers own none).
        if (ratio > 0 && deepseek4_is_kv_source(w, (int) il)) lc.n_comp = commit_pos / (int) ratio;
        if (lc.index_comp_kv) lc.n_index_comp = commit_pos / (int) ratio;
        const int first_rejected = std::clamp(commit_pos - rb.raw_pos, 0, rb.raw_count);
        if (il < rb.layers.size()) {
            const DeepSeek4SpecRollback::Layer & s = rb.layers[il];
            auto restore_state = [&](ggml_tensor * t, const std::vector<uint8_t> & buf,
                                     const DeepSeek4SpecRollback::PinnedSpan & span) {
                const size_t bytes = rollback_state_bytes(t);
                if (bytes == 0) return;
                GGML_ASSERT((use_staged ? span.size : buf.size()) == bytes);
                restore_rollback_state(backend, t,
                    use_staged ? staged_base + span.offset : buf.data(),
                    use_staged || async_copy, rb.raw_pos, rb.raw_count,
                    first_rejected, restore_prev, copies);
            };
            restore_state(lc.attn_compressor.state_kv, s.attn_kv, s.pinned_attn_kv);
            restore_state(lc.attn_compressor.state_score, s.attn_sc, s.pinned_attn_sc);
            restore_state(lc.indexer_compressor.state_kv, s.idx_kv, s.pinned_idx_kv);
            restore_state(lc.indexer_compressor.state_score, s.idx_sc, s.pinned_idx_sc);
        }
        if (il < rb.layers.size() && lc.raw_kv && lc.raw_kv->ne[1] > 0) {
            const DeepSeek4SpecRollback::Layer & s = rb.layers[il];
            for (int t = first_rejected;
                 t < rb.raw_count && s.raw_row_bytes > 0;
                 ++t) {
                int row = (rb.raw_pos + t) % (int) lc.raw_kv->ne[1];
                if (row < 0) row += (int) lc.raw_kv->ne[1];
                const uint8_t * src = nullptr;
                if (use_staged &&
                    s.pinned_raw_rows.size >=
                        (size_t) (t + 1) * s.raw_row_bytes) {
                    src = staged_base + s.pinned_raw_rows.offset +
                          (size_t) t * s.raw_row_bytes;
                } else if (s.raw_rows.size() >=
                           (size_t) (t + 1) * s.raw_row_bytes) {
                    src = s.raw_rows.data() + (size_t) t * s.raw_row_bytes;
                }
                if (!src) continue;
                if (copies) {
                    copies->add(src, (uint8_t *) lc.raw_kv->data +
                                         (size_t) row * lc.raw_kv->nb[1],
                                s.raw_row_bytes);
                } else if (use_pinned || async_copy) {
                    ggml_backend_tensor_set_async(
                        backend, lc.raw_kv, src,
                        (size_t) row * lc.raw_kv->nb[1], s.raw_row_bytes);
                } else {
                    ggml_backend_tensor_set(
                        lc.raw_kv, src,
                        (size_t) row * lc.raw_kv->nb[1], s.raw_row_bytes);
                }
            }
        }
    }
    if (restore_prev && cache.hc_state) {
        if (copies && rb.pinned_hc.size > 0) {
            copies->add(staged_base + rb.pinned_hc.offset, cache.hc_state->data,
                        rb.pinned_hc.size);
        } else if (use_pinned && rb.pinned_hc.size > 0) {
            ggml_backend_tensor_set_async(
                backend, cache.hc_state,
                rb.pinned_base + rb.pinned_hc.offset, 0, rb.pinned_hc.size);
        } else if (!rb.hc_state.empty()) {
            if (async_copy) {
                ggml_backend_tensor_set_async(
                    backend, cache.hc_state,
                    rb.hc_state.data(), 0, rb.hc_state.size());
            } else {
                ggml_backend_tensor_set(
                    cache.hc_state, rb.hc_state.data(), 0, rb.hc_state.size());
            }
        }
    }
    if (copies) copies->flush(backend);
}

// V4.1 pooled windows (ratio 2): after a rejection at commit_pos, the rows
// of the window commit_pos falls in that belong to accepted tokens must hold
// those tokens' projections, but a later (rejected) token of the batch may
// have overwritten them. Put them back from the rows the verify kept. The
// window starts at or after verify_pos because the seed is always accepted
// and a window is at most two tokens; its remaining rows are rewritten by
// the next tokens before the window is pooled.
void spec_restore_window_rows(const Ds4VerifyWindowRows & rows, const DeepSeek4Weights & w,
                              DeepSeek4Cache & cache, int verify_pos, int commit_pos,
                              ggml_backend_t backend) {
    // Rows the fused verify left on the device go back in one batched copy on
    // the compute stream, ordered before the next verify reads the state.
    std::vector<ggml_cuda_copy_desc> copies;
    for (size_t il = 0; il < cache.layers.size() &&
                        (il < rows.kv.size() || il < rows.kv_dev.size()); ++il) {
        DeepSeek4LayerCache & lc = cache.layers[il];
        const int ratio = il < w.compress_ratios.size() ? (int) w.compress_ratios[il] : 0;
        if (!deepseek4_is_window_state(lc.attn_compressor, ratio)) continue;
        const size_t row_bytes = lc.attn_compressor.state_kv->nb[1];
        const int window_start = commit_pos / ratio * ratio;
        for (int p = std::max(window_start, verify_pos); p < commit_pos; ++p) {
            const size_t t = (size_t) (p - verify_pos);
            if (il < rows.kv_dev.size() && t < rows.kv_dev[il].size() &&
                t < rows.score_dev[il].size()) {
                const ggml_tensor * kv = rows.kv_dev[il][t];
                const ggml_tensor * score = rows.score_dev[il][t];
                if (kv && score && ggml_nbytes(kv) >= row_bytes && ggml_nbytes(score) >= row_bytes) {
                    const size_t offset = (size_t) (p % ratio) * row_bytes;
                    copies.push_back({kv->data, (char *) lc.attn_compressor.state_kv->data + offset,
                                      row_bytes});
                    copies.push_back({score->data,
                                      (char *) lc.attn_compressor.state_score->data + offset,
                                      row_bytes});
                }
                continue;
            }
            if (il >= rows.kv.size()) continue;
            if (rows.kv[il].size() < (t + 1) * row_bytes ||
                rows.score[il].size() < (t + 1) * row_bytes) {
                continue;
            }
            const size_t offset = (size_t) (p % ratio) * row_bytes;
            ggml_backend_tensor_set(lc.attn_compressor.state_kv,
                                    rows.kv[il].data() + t * row_bytes, offset, row_bytes);
            ggml_backend_tensor_set(lc.attn_compressor.state_score,
                                    rows.score[il].data() + t * row_bytes, offset, row_bytes);
        }
    }
    if (!copies.empty()) {
        ggml_backend_cuda_copy_batch_async(backend, copies.data(), (int) copies.size());
    }
}

// The split draft head's Markov weights on the target's device, for a rank
// whose drafter sits elsewhere (--draft-device) or whose rows of markov_w2 do
// not start at row 0: markov_w1 whole (the previous token's row is any row)
// and the rank's rows of markov_w2, copied once per drafter.
struct SplitMarkovCopies {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         w1 = nullptr;
    ggml_tensor *         w2 = nullptr;
    uint64_t              generation = 0;
    ggml_backend_t        backend = nullptr;
    int64_t               row_offset = -1;
    int64_t               n_rows = -1;

    void release() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
        buf = nullptr;
        ctx = nullptr;
        w1 = w2 = nullptr;
    }
};

bool spec_tensor_on(const ggml_tensor * t, ggml_backend_t backend) {
    return t && t->buffer &&
           ggml_backend_buffer_get_type(t->buffer) == ggml_backend_get_default_buffer_type(backend);
}

bool split_markov_copies(SplitMarkovCopies & m, const DraftWeights & dw, ggml_backend_t backend,
                         int64_t row_offset, int64_t n_rows) {
    const uint64_t generation = dspark_drafter_generation();
    if (m.w1 && m.generation == generation && m.backend == backend &&
        m.row_offset == row_offset && m.n_rows == n_rows) {
        return true;
    }
    m.release();
    const ggml_tensor * s1 = dw.dspark.markov_w1;
    const ggml_tensor * s2 = dw.dspark.markov_w2;
    if (!s1 || !s2 || !ggml_is_contiguous(s1) || !ggml_is_contiguous(s2) ||
        row_offset + n_rows > s2->ne[1]) {
        return false;
    }
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4;
    ip.no_alloc = true;
    m.ctx = ggml_init(ip);
    if (!m.ctx) return false;
    m.w1 = ggml_new_tensor_2d(m.ctx, s1->type, s1->ne[0], s1->ne[1]);
    m.w2 = ggml_new_tensor_2d(m.ctx, s2->type, s2->ne[0], n_rows);
    m.buf = ggml_backend_alloc_ctx_tensors(m.ctx, backend);
    if (!m.buf) {
        m.release();
        return false;
    }
    std::vector<uint8_t> rows(ggml_nbytes(s1));
    ggml_backend_tensor_get(s1, rows.data(), 0, rows.size());
    ggml_backend_tensor_set(m.w1, rows.data(), 0, rows.size());
    rows.resize((size_t) n_rows * s2->nb[1]);
    ggml_backend_tensor_get(s2, rows.data(), (size_t) row_offset * s2->nb[1], rows.size());
    ggml_backend_tensor_set(m.w2, rows.data(), 0, rows.size());
    m.generation = generation;
    m.backend = backend;
    m.row_offset = row_offset;
    m.n_rows = n_rows;
    return true;
}

using SpecClock = std::chrono::steady_clock;

double spec_ms_since(SpecClock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(SpecClock::now() - t0).count() / 1000.0;
}

}  // namespace

bool deepseek4_spec_restore_seed_row(ggml_backend_t backend, ggml_tensor * state,
                                     int seed_pos) {
    if (!state || !state->buffer || state->ne[1] != 8) return false;
    const int slot = seed_pos & (DS4_SPEC_ROLLING_RATIO - 1);
    // Two views on the same device buffer: the rotated copy of the seed row
    // in the previous half and the seed's current-window slot. A backend
    // copy between them is one device-side row copy on the compute stream,
    // ordered before the previous-half restore that follows it.
    ggml_init_params params = {};
    params.mem_size = 2 * ggml_tensor_overhead();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_tensor * src = ggml_view_2d(ctx, state, state->ne[0], 1, state->nb[1],
                                     (size_t) slot * state->nb[1]);
    ggml_tensor * dst = ggml_view_2d(ctx, state, state->ne[0], 1, state->nb[1],
                                     (size_t) (DS4_SPEC_ROLLING_RATIO + slot) * state->nb[1]);
    bool ok = ggml_backend_view_init(src) == GGML_STATUS_SUCCESS &&
              ggml_backend_view_init(dst) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_copy_async(backend, backend, src, dst);
    }
    ggml_free(ctx);
    return ok;
}

namespace {
// Free only the borrowed GGML views. The admitted physical arena and its
// allocator stay model-owned; the next round can borrow the same storage.
void retire_rollback_views(DeepSeek4SpecRollback & rollback) {
    if (rollback.async_backend) ggml_backend_synchronize(rollback.async_backend);
    if (rollback.pinned_buf) ggml_backend_buffer_free(rollback.pinned_buf);
    if (rollback.pinned_context) ggml_free(rollback.pinned_context);
    if (rollback.device_buf) ggml_backend_buffer_free(rollback.device_buf);
    rollback.pinned_buf = nullptr;
    rollback.pinned_context = nullptr;
    rollback.pinned_base = nullptr;
    rollback.device_buf = nullptr;
    rollback.device_base = nullptr;
    rollback.device_backend = nullptr;
    rollback.device_bytes = 0;
    rollback.async_backend = nullptr;
    rollback.uses_pinned_copy = rollback.uses_device_copy = false;
}
struct DSparkRoundRollbackLease {
    DeepSeek4SpecRollback & rollback;
    bool scoped;
    ggml_backend_t backend = nullptr;
    void retire() {
        if (!scoped) return;
        // Restore can enqueue D2D copies even when the save was synchronous.
        // The view must remain borrowed until all target work has completed,
        // independently of adaptive-journal cleanup and async-save bookkeeping.
        if (backend) ggml_backend_synchronize(backend);
        retire_rollback_views(rollback);
        scoped = false;
    }
    ~DSparkRoundRollbackLease() { retire(); }
};
// An async probe can be launched before journal/snapshot admission fails. Its
// inputs cannot be lent to another session until even that early exit waits.
struct DSparkDraftProbeLease {
    ggml_backend_t backend;
    bool active = false;
    void wait() {
        if (!active) return;
        deepseek4_dspark_draft_wait(backend);
        active = false;
    }
    ~DSparkDraftProbeLease() { wait(); }
};
} // namespace

DeepSeek4SpecRollback::~DeepSeek4SpecRollback() { retire_rollback_views(*this); }

void deepseek4_spec_rollback_save(const DeepSeek4Cache & cache,
                                  DeepSeek4SpecRollback & rollback,
                                  int raw_pos,
                                  int raw_count,
                                  ggml_backend_t backend,
                                  bool pinned_copy) {
    GGML_ASSERT(!pinned_copy || backend);
    spec_rollback_save(cache, rollback, backend,
                       /*async_copy=*/backend != nullptr, pinned_copy,
                       raw_pos, raw_count);
}

void deepseek4_spec_rollback_apply(const DeepSeek4SpecRollback & rollback,
                                   const DeepSeek4Weights & weights,
                                   DeepSeek4Cache & cache,
                                   int commit_pos,
                                   bool restore_prev) {
    spec_rollback_apply(rollback, weights, cache, commit_pos, restore_prev);
}

// Batched target verify + capture: wraps the existing multi-token
// deepseek4_step_layer_range (dynamic attention + batched HC), which never
// touches the fused single-token 23 tok/s path, with the Ds4VerifyHooks that
// add per-layer mean-over-HC capture and full per-position logits.
bool deepseek4_dspark_verify_forward(ggml_backend_t backend,
                                     int device,
                                     const DeepSeek4Weights & w,
                                     DeepSeek4Cache & cache,
                                     const std::vector<int> & capture_layer_ids,
                                     const float * embed,
                                     const int32_t * token_ids,
                                     int n_tokens,
                                     int kv_start,
                                     std::vector<int32_t> & argmax_out,
                                     std::vector<float> * logits_out,
                                     std::vector<float> & capture_out,
                                     DeepSeek4StepTelemetry * telemetry,
                                     bool allow_graph_reuse,
                                     MoeHybridStorage * moe_hybrid,
                                     MoeExpertComputeRuntime * expert_runtime,
                                     MoeHybridRoutingStats * routing_stats,
                                     DeepSeek4SpecBoundaryCheckpoint *
                                         boundary_checkpoint_out,
                                     Ds4VerifyWindowRows * window_rows) {
    const DeepSeek4RoctxPhaseScope roctx_phase(InferencePhase::Verify);
    std::vector<float> hc_state;
    std::vector<float> all_logits;
    std::vector<float> last_logits;
    std::vector<int32_t> gpu_argmax;
    Ds4VerifyHooks hooks;
    hooks.capture_layer_ids = &capture_layer_ids;
    hooks.capture_out = &capture_out;
    hooks.all_logits_out = &all_logits;
    hooks.argmax_out = &gpu_argmax;
    if (boundary_checkpoint_out) boundary_checkpoint_out->clear();
    hooks.boundary_checkpoint_out = boundary_checkpoint_out;
    hooks.window_rows = window_rows;
    hooks.prefer_argmax_only =
        spec_env_flag("LUCE_DS4_GPU_ARGMAX_VERIFY") && logits_out == nullptr;
    if (!deepseek4_step_layer_range(backend, device, w, cache, hc_state, embed, n_tokens, kv_start,
                                    0, w.n_layer, &last_logits, token_ids,
                                    telemetry, allow_graph_reuse,
                                    &hooks, moe_hybrid, expert_runtime,
                                    routing_stats)) {
        std::fprintf(stderr, "[ds4-verify] step_layer_range returned false (n_tokens=%d kv_start=%d)\n",
                     n_tokens, kv_start);
        return false;
    }
    if (hooks.prefer_argmax_only &&
        (int) gpu_argmax.size() == n_tokens) {
        argmax_out = std::move(gpu_argmax);
        return true;
    }
    if (n_tokens == 1 && (int) all_logits.size() < w.n_vocab &&
        (int) last_logits.size() >= w.n_vocab) {
        // The reference-exact q1 path reuses the normal AR graph. That graph
        // returns its logits through the regular output vector rather than
        // the verifier's q-wide hook.
        all_logits = last_logits;
    }
    if ((int) all_logits.size() < w.n_vocab * n_tokens) {
        std::fprintf(stderr, "[ds4-verify] all_logits too small: got=%zu need=%d (cap=%zu)\n",
                     all_logits.size(), w.n_vocab * n_tokens, capture_out.size());
        return false;
    }
    argmax_out.resize(n_tokens);
    for (int t = 0; t < n_tokens; t++) {
        const float * row = all_logits.data() + (size_t) t * w.n_vocab;
        int best = 0; float bv = row[0];
        for (int i = 1; i < w.n_vocab; i++) if (row[i] > bv) { bv = row[i]; best = i; }
        argmax_out[t] = best;
    }
    if (logits_out) *logits_out = std::move(all_logits);
    return true;
}

namespace {
struct DSparkSessionBindings {
    ggml_backend_t backend;
    int device;
    const DeepSeek4Weights & target_w;
    DSparkDenseCacheBinding target_cache;
    const DSparkDrafter & drafter;
    int committed, last_tok, n_gen;
    ThinkingBudget & budget;
    std::function<bool(int32_t)> on_token;
    MoeHybridStorage * moe_hybrid;
    MoeExpertComputeRuntime * expert_runtime;
    MoeHybridRoutingStats * routing_stats;
    DSparkSpecSampling * sampling;
    std::function<bool()> is_cancelled;
    luce::cluster::Ds4ClusterHooks * cluster_hooks;
    std::shared_ptr<DSparkTargetOperations> target_operations = {};
    DeepSeek4PagedTargetFeatureWindow feature_window = {};
    DSparkHostScratch host_scratch = {};
};

// Backend-internal owning numerical session. Model/cache and request authority
// are explicit whole-call borrows for compatibility. Until round workspace
// leasing is qualified, callers must not interleave sessions between steps.
class DSparkSerialSession {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit DSparkSerialSession(DSparkSessionBindings bindings);
    ~DSparkSerialSession();
    bool initialize(const float * features, int count);
    bool can_step() const;
    bool can_yield() const;
    DeepSeek4PagedTargetFeatures feature_tail() const;
    DSparkTargetSessionRound target_step(int remaining_outputs, bool allow_speculation);
    bool prepare_target_step(int remaining_outputs, bool allow_speculation, DSparkTargetProposal &proposal);
    DSparkTargetSessionRound complete_target_step();
    void cancel_target_step() noexcept;
    DSparkRoundProgress step();
    const std::vector<int32_t> & last_emitted_tokens() const;
    bool finish(float * accept_rate_out, DSparkEndState * end_state);
};

struct DSparkSerialSession::Impl : DSparkSessionBindings {
    int n_embd=0, n_tgt=0, block=0, n_swa=0, feat_row=0, q_cap=0;
    bool draft_block_requested=false;
    uint64_t draft_block_forwards=0;
    bool cluster_spec=false, cluster_spec_head=false, draft_split=false, worker_skips_draft=false;
    uint64_t cluster_req=0;
    uint64_t request_identity=0;
    int64_t profile_begin_monotonic_ns=0;
    static int64_t profile_monotonic_ns() {
        timespec value{};
        return ::clock_gettime(CLOCK_MONOTONIC, &value) == 0
            ? int64_t(value.tv_sec)*1000000000 + value.tv_nsec : 0;
    }
    std::array<uint64_t, 2> observation_identity{};
    void bind_request();
    void flush_observations();
    bool debug=false, timing=false, reference_exact=false, full_snap=false, seq_verify_mode=false;
    InferencePhase roctx_phase=InferencePhase::Unspecified;
    bool async_rollback=false, pinned_rollback=false, boundary_checkpoint_enabled=false, token_trace=false;
    bool q5_verify=false, wide_verify=false, draft_overlap_probe=false, draft_overlap_reuse_context=false;
    ggml_backend_t drafter_backend=nullptr;
    bool draft_overlap_probe_enabled=false, adaptive_width=false, use_confidence_width=false, tokenwise_verify=false;
    // Held for legacy full-snapshot/cluster execution only. Normal local
    // rounds take the same domain for one call and release it before yield.
    std::unique_lock<std::mutex> whole_call_lease;
    static std::mutex & execution_domain() { static std::mutex mutex; return mutex; }
    std::unique_ptr<DSparkRequestProgress> request_state;
    std::unique_ptr<DSparkSerialExecutionOwner> execution;
    std::shared_ptr<DSparkContextKvState> projected_context;
    DSparkFloatBuffer noise_embed, local_hidden, confidence_hidden, padded_hidden, padded_confidence_hidden;
    std::vector<int32_t> noise_ids, draft_tok, tgt_am, round_tokens;
    std::vector<float> draft_confidence, step_confidence;
    DSparkFloatBuffer spec_logits;
    DSparkGreedyAcceptance greedy_acceptance;
    bool acceptance_audit=false;
    uint64_t near_examined=0, near_extra=0, near_rejected=0;
    std::vector<BoundedHostBuffer<std::pair<float,int>>> spec_rows;
    std::array<SamplerDistributionWorkspace,5> sampling_workspace;
    std::vector<BoundedHostBuffer<int32_t>> spec_hist;
    std::unique_ptr<DSparkRowPool> row_pool;
    double tm_draft=0, tm_head=0, tm_save=0, tm_verify=0, tm_apply=0, tm_feat=0;
    double tm_probe_submit=0, tm_probe_wait=0, tm_sample=0;
    SpecClock::time_point run_t0;
    Ds4ClusterRuntime * split_rt=nullptr;
    bool draft_vocab_split=false, initialized=false, finished=false;
    DsparkVocabSplit vocab_split;
    struct WidthCosts { std::mutex mutex; SpecWidthCostMemory memory; };
    static WidthCosts & width_cost_memory() { static WidthCosts costs; return costs; }
    explicit Impl(DSparkSessionBindings bindings) : DSparkSessionBindings(std::move(bindings)) {}
    ~Impl() {
        if (prepared_round && target_operations) target_operations->cancel();
        prepared_round.reset();
        save_width_costs();
        if (timing && initialized && request_state) {
            const auto &r = *request_state;
            const DeepSeek4StepTelemetry empty{};
            const auto &t = execution ? execution->telemetry : empty;
            const auto per_round_ms = [&](uint64_t us) { return r.steps > 0 ? double(us)/(1000.0*double(r.steps)) : 0.0; };
            std::fprintf(stderr, "[ds4-spec-summary] request=%llu start_pos=%d steps=%ld generated=%d proposed=%ld accepted=%ld ok=%d stop_requested=%d cancellation=unknown begin_monotonic_ns=%lld end_monotonic_ns=%lld engram_read_ms_per_round=%.6f engram_wait_ms_per_round=%.6f full_set_ms_per_round=%.6f full_set_ex_wait_ms_per_round=%.6f\n",
                (unsigned long long)request_identity, committed, r.steps, r.generated,
                r.offered, r.accepted, int(r.ok), int(r.stop_requested),
                (long long)profile_begin_monotonic_ns, (long long)profile_monotonic_ns(),
                per_round_ms(t.engram_read_us), per_round_ms(t.engram_wait_us),
                per_round_ms(t.full_graph_set_us),
                per_round_ms(t.full_graph_set_us>=t.engram_wait_us?t.full_graph_set_us-t.engram_wait_us:0));
        }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        // Owner lifetime is still valid; getter only reads atomic counters.
        // Cumulative backend snapshots are differenced externally, not labelled
        // as this request's exclusive work. No synchronization or per-step work.
        if(timing && initialized && request_state) {
            ggml_cuda_eager_replay_stats stats;
            const bool available=ggml_backend_cuda_eager_replay_get_stats(backend,&stats);
            std::fprintf(stderr,"[ds4-spec-replay] request=%llu available=%d",
                (unsigned long long)request_identity,int(available));
            if(available) {
                std::fprintf(stderr," captures=%llu",(unsigned long long)stats.captures);
                std::fprintf(stderr," replays=%llu",(unsigned long long)stats.replays);
                std::fprintf(stderr," warmups=%llu",(unsigned long long)stats.warmups);
                std::fprintf(stderr," evictions=%llu",(unsigned long long)stats.evictions);
                std::fprintf(stderr," key_misses=%llu",(unsigned long long)stats.key_misses);
                std::fprintf(stderr," fallbacks=%llu",(unsigned long long)stats.fallbacks);
                std::fprintf(stderr," scope_eligible=%llu",(unsigned long long)stats.scope_eligible);
                std::fprintf(stderr," graph_nodes=%llu",(unsigned long long)stats.graph_nodes);
                std::fprintf(stderr," hip_nodes_current=%llu",(unsigned long long)stats.hip_nodes_current);
                std::fprintf(stderr," live_execs_current=%llu",(unsigned long long)stats.live_execs_current);
                std::fprintf(stderr," signature_bytes_current=%llu",(unsigned long long)stats.signature_bytes_current);
                std::fprintf(stderr," signature_capacity_current=%llu",(unsigned long long)stats.signature_capacity_current);
                std::fprintf(stderr," evicted_signatures_lru=%llu",(unsigned long long)stats.evicted_signatures_lru);
                std::fprintf(stderr," evicted_execs_lru=%llu",(unsigned long long)stats.evicted_execs_lru);
                std::fprintf(stderr," evicted_signatures_range=%llu",(unsigned long long)stats.evicted_signatures_range);
                std::fprintf(stderr," evicted_execs_range=%llu",(unsigned long long)stats.evicted_execs_range);
                std::fprintf(stderr," evicted_signatures_arena=%llu",(unsigned long long)stats.evicted_signatures_arena);
                std::fprintf(stderr," evicted_execs_arena=%llu",(unsigned long long)stats.evicted_execs_arena);
                std::fprintf(stderr," evicted_signatures_provider=%llu",(unsigned long long)stats.evicted_signatures_provider);
                std::fprintf(stderr," evicted_execs_provider=%llu",(unsigned long long)stats.evicted_execs_provider);
                std::fprintf(stderr," evicted_signatures_other=%llu",(unsigned long long)stats.evicted_signatures_other);
                std::fprintf(stderr," evicted_execs_other=%llu",(unsigned long long)stats.evicted_execs_other);
                std::fprintf(stderr," last_fallback=%s last_eviction=%s",stats.last_fallback,stats.last_eviction);
            }
            std::fputc('\n',stderr);
        }
#endif
        // Owner-only, after the native summary timestamp. No allocating strings.
        if (timing && initialized && request_state) {
            const auto &r=*request_state;
            const auto &controller=r.width_controller;
            std::fprintf(stderr,"[ds4-spec-widths] request=%llu q1=%ld q2=%ld q3=%ld q4=%ld q5=%ld\n",
                (unsigned long long)request_identity,
                r.width_steps.size()>1?r.width_steps[1]:0L,r.width_steps.size()>2?r.width_steps[2]:0L,
                r.width_steps.size()>3?r.width_steps[3]:0L,r.width_steps.size()>4?r.width_steps[4]:0L,
                r.width_steps.size()>5?r.width_steps[5]:0L);
            std::fprintf(stderr,"[ds4-spec-width-costs] request=%llu",(unsigned long long)request_identity);
            const auto &costs=controller.measured_costs();
            for(int width=1;width<=5;++width) {
                if(size_t(width)<costs.size()&&std::isfinite(costs[size_t(width)]))
                    std::fprintf(stderr," q%d_ms=%.6f",width,costs[size_t(width)]);
                else std::fprintf(stderr," q%d_ms=unknown",width);
            }
            std::fputc('\n',stderr);
            if(use_confidence_width) {
                std::fprintf(stderr,"[ds4-spec-confidence] request=%llu",(unsigned long long)request_identity);
                for(int depth=1;depth<q_cap;++depth)
                    std::fprintf(stderr," d%d_pred=%.6f d%d_actual=%.6f d%d_scale=%.6f",depth,
                        controller.confidence_predicted(depth),depth,controller.confidence_observed(depth),
                        depth,controller.confidence_scale(depth));
                std::fputc('\n',stderr);
            }
        }
        if(draft_block_requested && initialized)std::fprintf(stderr,
            "[ds4-draft-block-summary] checkpoint=%d effective=%d q_cap=%d forwards=%llu\n",
            drafter.block_size,block,q_cap,(unsigned long long)draft_block_forwards);
        // Paged HTTP sessions retire directly after their final round and do
        // not call the legacy finish() handoff. Report at the owning lifetime.
        if (greedy_acceptance.approximate() || acceptance_audit) std::fprintf(stderr,
            "[ds4-spec-near-summary] minimum_ratio=%.8g mismatches=%llu extra_kept=%llu rejected=%llu\n",
            greedy_acceptance.minimum_ratio, (unsigned long long)near_examined,
            (unsigned long long)near_extra, (unsigned long long)near_rejected);
    }
    void save_width_costs() noexcept {
        if (!initialized || !request_state) return;
        try {
            auto &costs = width_cost_memory();
            std::lock_guard<std::mutex> lock(costs.mutex);
            request_state->save_width_costs(costs.memory);
        } catch (...) {
            // Timing-cache allocation failure must not interrupt request/owner
            // teardown. Accepted inference state is independent of this cache.
        }
    }
    bool initialize(const float * prompt_feature_window, int win_len);
    bool run_split_head(const float * hidden, bool read, std::vector<int32_t> & toks,
                        std::vector<float> * conf, const float * conf_hidden);
    void build_distribution(const float *logits,size_t row) {
        if (host_scratch.owner) sampler_distribution_bounded(logits,target_w.n_vocab,sampling->cfg,
            spec_hist[row].view(),spec_rows[row],sampling_workspace[row]);
        else sampler_distribution(logits,target_w.n_vocab,sampling->cfg,
            spec_hist[row].legacy(),spec_rows[row].legacy());
    }
    struct PreparedRound {
        SpecClock::time_point step_t0;
        bool forcing = false;
        int q = 0, first_boundary = 0;
        bool boundary_crossed = false, multiple_boundaries_crossed = false;
        DSparkDraftProbeLease probe;
        std::shared_ptr<void> adaptive_transaction;
        DSparkTargetOperations *seed_target = nullptr;
        explicit PreparedRound(ggml_backend_t backend) : probe{backend} {}
        ~PreparedRound() { if (seed_target) seed_target->cancel_seed(); }
    };
    std::unique_ptr<PreparedRound> prepared_round;
    int prepared_old_width = 0, prepared_old_limit = 0;
    long prepared_accepted = 0, prepared_offered = 0;
    void restore_prepared_limits() noexcept {
        q_cap = prepared_old_width;
        n_gen = prepared_old_limit;
    }
    bool prepare_round(PreparedRound &round);
    void complete_round(PreparedRound &round);
    void numerical_round();
    bool finish(float * accept_rate_out, DSparkEndState * end_state);
};

bool DSparkSerialSession::Impl::initialize(const float * prompt_feature_window, int win_len) {
    if (initialized) throw std::logic_error("DSpark session already initialized");
    n_embd = target_w.n_embd;
    if (const char * value = std::getenv("LUCE_DS41_SPEC_MIN_PROB_RATIO")) {
        char * end = nullptr;
        const double ratio = std::strtod(value, &end);
        if (!*value || !end || *end) throw std::invalid_argument("invalid speculation_min_probability_ratio");
        greedy_acceptance = DSparkGreedyAcceptance(ratio);
    }
    acceptance_audit = spec_env_flag("LUCE_DS41_SPEC_ACCEPT_AUDIT");
    // Cluster lockstep. Only a real
    // head/worker hook changes behaviour.
    cluster_spec = cluster_hooks && cluster_hooks->is_cluster();
    cluster_spec_head = cluster_spec && cluster_hooks->is_head();
    // Workers verify the head's draft block, never their own, so with
    // LUCE_CLUSTER_WORKER_SKIP_DRAFT=1 they skip the drafter forward and the
    // head. The drafter can then sit off the worker's dGPU (--draft-device),
    // which frees that memory for hot experts.
    // LUCE_CLUSTER_DRAFT_SPLIT: the drafter itself is split across the ranks
    // (half the heads and experts each, all-reduces in its graph), so every
    // rank runs it every step, in the same place in the collective order.
    draft_split = cluster_spec && drafter.split_size > 1;
    worker_skips_draft = cluster_spec && !cluster_spec_head && !draft_split &&
        spec_env_flag("LUCE_CLUSTER_WORKER_SKIP_DRAFT");
    cluster_req = cluster_hooks ? cluster_hooks->current_request() : 0;
    // A cluster request that drafts carries no thinking budget (the head
    // decodes budgeted requests AR) and the head alone stops early (an empty
    // draft block tells the workers): every rank must keep the same tokens.
    if (cluster_spec && (!budget.settled() || is_cancelled)) {
        std::fprintf(stderr, "[ds4-spec] a cluster rank drafts with a thinking budget or a "
                     "local cancel check; refusing\n");
        return false;
    }
    n_tgt = drafter.n_target_layers;
    block = drafter.block_size;
    n_swa = target_operations ? std::min(target_w.n_swa, drafter.core.n_swa) : target_w.n_swa;
    feat_row = n_tgt * n_embd;

    debug = spec_env_flag("LUCE_DS4_DSPARK_DEBUG");
    timing = spec_env_flag("LUCE_DS4_TIMING");
    reference_exact =
        spec_env_flag("LUCE_DS4_SPEC_REFERENCE_EXACT");
    full_snap = reference_exact ||
        spec_env_flag("LUCE_DS4_FULL_SNAP");
    std::unique_lock<std::mutex> call_lease;
    if (full_snap || cluster_spec) {
        call_lease = std::unique_lock<std::mutex>(execution_domain(), std::try_to_lock);
        if (!call_lease.owns_lock())
            throw std::logic_error("noninterleavable DSpark execution domain is busy");
    }
    if (target_operations && (full_snap || cluster_spec))
        throw std::invalid_argument("injected DSpark target requires the local bounded profile");
    if (!target_operations && !target_cache.value)
        throw std::invalid_argument("serial DSpark requires a dense target cache");
    if (target_operations && (committed < 0 || n_gen < 0 ||
        target_operations->position() != committed ||
        target_operations->max_context() < committed))
        throw std::invalid_argument("injected DSpark target position mismatch");
    if (target_operations) n_gen = std::min(n_gen, target_operations->max_context() - committed);
    seq_verify_mode = reference_exact ||
        spec_env_flag("LUCE_DS4_SEQ_VERIFY");
    roctx_phase = reference_exact
        ? InferencePhase::ReferenceExact
        : (seq_verify_mode ? InferencePhase::Sequential : InferencePhase::Batched);
    async_rollback = spec_env_flag("LUCE_DS4_ASYNC_ROLLBACK");
    pinned_rollback = spec_env_flag("LUCE_DS4_PINNED_ROLLBACK");
    // Kill switch for the q5 two-boundary checkpoint restore (falls back to
    // restore-and-replay) and the per-token diagnostic trace.
    boundary_checkpoint_enabled =
        !spec_env_flag("LUCE_DS4_DISABLE_BOUNDARY_CHECKPOINT");
    token_trace = spec_env_flag("LUCE_DS4_TOKEN_TRACE");
    if (spec_env_flag("LUCE_DS4_Q6_VERIFY")) {
        std::fprintf(stderr,
            "[ds4-spec] q=6 verification is unsupported; use q=5\n");
        return false;
    }
    q5_verify =
        spec_env_flag("LUCE_DS4_Q5_VERIFY") && block >= 4;
    wide_verify = q5_verify;
    draft_overlap_probe =
        spec_env_flag("LUCE_DS4_DRAFT_OVERLAP_PROBE");
    draft_overlap_reuse_context =
        spec_env_flag("LUCE_DS4_DRAFT_OVERLAP_REUSE_CONTEXT");
    if (reference_exact) {
        std::fprintf(stderr,
            "[ds4-spec] reference-exact verifier: sequential target replay "
            "with full rollback snapshots\n");
    }
    drafter_backend =
        drafter.core.backend ? drafter.core.backend : backend;
    const bool draft_overlap_probe_active =
        draft_overlap_probe && drafter_backend != backend;
    draft_overlap_probe_enabled = draft_overlap_probe_active;
    if (draft_overlap_probe && !draft_overlap_probe_active) {
        std::fprintf(stderr,
            "[ds4-spec] draft overlap probe requested without an independent "
            "in-process backend; probe disabled\n");
    }
    // Shared adaptive verify width is opt-in. The DS4-specific setting wins
    // over the global setting so one backend can be qualified in isolation.
    adaptive_width = adaptive_spec_width_globally_enabled();
    if (const char * raw = std::getenv("LUCE_DS4_ADAPTIVE_WIDTH")) {
        adaptive_width = raw[0] && std::strcmp(raw, "0") != 0;
    }
    // A drafter confidence head scores every candidate of this very step, so
    // the width follows the text as it changes instead of lagging behind an
    // acceptance estimate. The controller extends a head that covers fewer
    // depths than the q5 verifier with the learned conditional acceptance of
    // the remaining depth, and target feedback keeps refining that estimate
    // (kDs4ConfidenceDepths bounds the depths taken from the head).
    // LUCE_DS4_CONFIDENCE_WIDTH=0 is the kill switch back to the learned
    // acceptance policy for A/B runs and drafters with a miscalibrated head.
    use_confidence_width = adaptive_width && !seq_verify_mode &&
        spec_env_default_on("LUCE_DS4_CONFIDENCE_WIDTH") &&
        drafter.confidence_w != nullptr && drafter.confidence_b != nullptr &&
        (drafter.confidence_dim == n_embd ||
         drafter.confidence_dim == n_embd + drafter.markov_rank);

    // The conservative fast path remains capped at the compression ratio.
    // The explicit wide path handles a second ratio-4 boundary in-graph and
    // restores/replays only a rejected prefix, avoiding full snapshots on the
    // overwhelmingly common all-accepted path.
    // V4.1 verifies each token through its decode lane, so no compressor
    // boundary limits its width, only the rollback staging does
    // (LUCE_DS4_SPEC_Q up to six); the default width measured best on the
    // R9700 + Strix Halo hybrid tier.
    tokenwise_verify = target_w.hc_staggered_pre;
    const int fast_cap = tokenwise_verify
        ? std::min(block + 1, kRollbackMaxTokens)
        : std::min(block + 1,
                   q5_verify ? DS4_Q5_VERIFY_TOKENS
                             : DS4_CONSERVATIVE_VERIFY_MAX_TOKENS);
    q_cap = full_snap ? block + 1
              : tokenwise_verify ? std::min(fast_cap, kDs4TokenwiseVerifyDefaultWidth)
              : fast_cap;
    if (const char * qs = std::getenv("LUCE_DS4_SPEC_Q")) {
        const int v = std::atoi(qs);
        if (v >= 2 && v <= block + 1) {
            q_cap = full_snap ? v : std::min(v, fast_cap);
        }
    }
    if (target_w.adaptive_runtime) q_cap=std::min(q_cap,DS41_SAMPLE_MAX_ROWS);
    if (seq_verify_mode &&
        q_cap > DS4_CONSERVATIVE_VERIFY_MAX_TOKENS) {
        std::fprintf(stderr,
                     "[ds4-spec] sequential verify supports q<=%d; "
                     "capping requested q=%d to %d\n",
                     DS4_CONSERVATIVE_VERIFY_MAX_TOKENS, q_cap,
                     DS4_CONSERVATIVE_VERIFY_MAX_TOKENS);
        q_cap = DS4_CONSERVATIVE_VERIFY_MAX_TOKENS;
    }
    // Proposal-only approximation: all target verify/commit widths are already
    // selected above and remain unchanged. Model metadata stays immutable.
    if(const char *raw=std::getenv("LUCE_DS41_DRAFT_BLOCK_SIZE")) {
        char *end=nullptr;const long parsed=std::strtol(raw,&end,10);
        const int requested=end && *end==0 && end!=raw && parsed>=0 && parsed<=5?int(parsed):-1;
        draft_block_requested=requested!=0;
        DSparkDraftBlockProfile profile;
        profile.checkpoint=drafter.block_size;profile.q_cap=q_cap;
        profile.paged=target_operations!=nullptr;profile.adaptive=adaptive_width;
        profile.confidence=use_confidence_width;profile.sampling=sampling!=nullptr;
        profile.approximate=greedy_acceptance.approximate();profile.cluster=cluster_spec||draft_split;
        profile.full_snapshot=full_snap;profile.sequential=seq_verify_mode;
        profile.overlap=draft_overlap_probe||draft_overlap_reuse_context;
        profile.reference_linear=spec_env_flag("LUCE_DS41_DSPARK_REFERENCE_LINEAR");
        profile.reference_qat=spec_env_flag("LUCE_DS41_DSPARK_REFERENCE_QAT");
        profile.input_rms=spec_env_flag("LUCE_DS41_DSPARK_INPUT_RMS");
        block=dspark_effective_draft_block(requested,profile);
        if(draft_block_requested)std::fprintf(stderr,
            "[ds4-draft-block] requested=%d checkpoint=%d effective=%d q_cap=%d qualified=%d immutable_weights=1\n",
            requested,drafter.block_size,block,q_cap,int(block==requested));
    }
    // See kDs4AdaptiveMinWidth / kDs4VerifyWidthCostMs for the policy.
    request_state = std::make_unique<DSparkRequestProgress>(committed, last_tok, n_gen, q_cap,
                                      kDs4AdaptiveMinWidth, adaptive_width && !seq_verify_mode);
    auto & width_controller = request_state->width_controller;
    std::vector<float> width_cost_ms((size_t) q_cap + 1, 0.0f);
    for (int width = kDs4AdaptiveMinWidth;
         width <= std::min(q_cap, DS4_Q5_VERIFY_TOKENS); ++width) {
        width_cost_ms[(size_t) width] = kDs4VerifyWidthCostMs[width];
    }
    // The table is one machine's curve: a shape that prices the widths this
    // machine has not measured yet, never mixed with its measurements.
    width_controller.set_relative_costs(width_cost_ms, AdaptiveSpecWidth::CostSeed::kShape);
    // Step costs belong to the machine and the context length, not to the
    // text: every request starts from the costs earlier ones measured at a
    // similar context (their warmup hold re-arms).
    auto & costs = width_cost_memory();
    {
        std::lock_guard<std::mutex> lock(costs.mutex);
        costs.memory.load(width_controller, committed);
    }
    if (timing && width_controller.enabled()) {
        std::fprintf(stderr,
                     "[ds4-spec] adaptive width policy=%s\n",
                     use_confidence_width
                         ? "confidence (acceptance fallback)"
                         : "acceptance-and-cost");
    }

    DeepSeek4SnapshotAllocator adaptive_snapshot_allocator;
    std::shared_ptr<void> adaptive_workspace_phase;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(target_w.adaptive_runtime && !target_operations) {
        try {
            auto runtime=target_w.adaptive_runtime;
            runtime->require_execution_ready();
            const size_t needed=runtime->owner_freeze_journal_bytes();
            if(!drafter.adaptive_journal_owner||!drafter.adaptive_journal_data||drafter.adaptive_journal_bytes<needed)
                throw std::runtime_error("native MTP journal was not admitted inside its weight reservation");
            const int64_t max_end=std::min<int64_t>(target_cache.require().max_ctx,
                int64_t(committed)+std::max(0,n_gen)+std::max(0,block)+1);
            if (!full_snap) {
                if (!drafter.adaptive_short_rollback_allocator)
                    throw std::runtime_error("MTP bounded tail rollback arena was not admitted");
            } else if(drafter.adaptive_short_rollback_allocator&&max_end<=512) {
                // This permanently charged bounded arena belongs to the same
                // <=8GiB draft reservation, never a workspace/free-memory loan.
                adaptive_snapshot_allocator=drafter.adaptive_short_rollback_allocator;
                std::fprintf(stderr,"[ds4-spec] short reference rollback uses admitted MTP arena max_position=%lld\n",(long long)max_end);
            } else {
                // Drop shape-specific prefill arenas before borrowing their
                // actual returned pool bytes. This q1 owner cannot overlap a
                // fresh prefill, and all loans retire before this call returns.
                if(target_w.admitted_workspace_capacity<(256u<<20))
                    throw std::runtime_error("MTP snapshot exceeds admitted inference workspace plan");
                ggml_backend_synchronize(backend);
                if(drafter_backend!=backend)ggml_backend_synchronize(drafter_backend);
                deepseek4_release_prefill_scratch(target_cache.require(),moe_hybrid);
                // Pool trim also releases address-keyed MMB shadows. Retire
                // drafter captures before those cached pointers can disappear,
                // as in the existing backend image-transition trim sequence.
                reset_deepseek4_dspark_runtime_cache();
                const size_t actual_trimmed=ggml_backend_cuda_trim_pool(backend);
                auto phase=std::make_shared<MtpDecodeWorkspacePhase>(runtime,actual_trimmed);
                adaptive_workspace_phase=phase;
                auto loans=phase->loans;
                adaptive_snapshot_allocator=[loans](ggml_context *ctx) {
                    return allocate_budgeted_pinned_snapshot_context(ctx,*loans);
                };
                std::fprintf(stderr,"[ds4-spec] MTP workspace actual_trimmed=%zuB credited=%zuB cap=256MiB; no prefill overlap\n",actual_trimmed,phase->credit);
            }
            std::fprintf(stderr,"[ds4-spec] adaptive reference-exact journal transactions enabled journal=%zuB; only accepted target forwards contribute routing/calibration samples\n",runtime->owner_freeze_journal_bytes());
        } catch(const std::exception &error) {
            std::fprintf(stderr,"[ds4-spec] adaptive MTP freeze admission failed: %s\n",error.what());
            return false;
        }
    }
#endif

    // Snapshot backend for the legacy full-snapshot rollback path.
    SnapshotBackendLease snapshot_backend(target_operations ? nullptr : ggml_backend_cpu_init(), ggml_backend_free);
    if (!target_operations && !snapshot_backend) { std::fprintf(stderr, "[ds4-spec] no CPU snapshot backend\n"); return false; }
    execution = std::make_unique<DSparkSerialExecutionOwner>(target_w, target_cache, backend, device, drafter,
        std::move(snapshot_backend), std::move(adaptive_snapshot_allocator),
        std::move(adaptive_workspace_phase), moe_hybrid, expert_runtime, routing_stats, target_operations.get());
    auto & target = execution->target;
    auto & dw = execution->draft;
    auto & rollback = execution->rollback;
    auto & tel = execution->telemetry;
    if (target_w.adaptive_runtime && !full_snap)
        rollback.pinned_allocator=drafter.adaptive_short_rollback_allocator;
    if (timing) target.set_telemetry(&tel);
    target.bind_host_scratch(host_scratch);
    if (host_scratch.owner) spec_logits.bind(host_scratch.verify_logits);

    // CPU request state is separate from this call's numerical/workspace
    // owners. The latter still must outlive every synchronous round below.
    if (target_operations) request_state->bind_feature_window(feature_window);
    request_state->seed_features(prompt_feature_window, win_len, feat_row, n_swa);
    if (host_scratch.owner) {
        const DSparkHostScratchGeometry required{size_t(n_embd), size_t(block),
                                                size_t(n_tgt), size_t(target_w.n_vocab)};
        if (host_scratch.noise.size() < size_t(n_embd) * block ||
            host_scratch.hidden.size() < size_t(n_embd) * block ||
            host_scratch.confidence.size() < size_t(n_embd) * block ||
            host_scratch.padded.size() < size_t(n_embd) * (block + 1) ||
            host_scratch.padded_confidence.size() < size_t(n_embd) * (block + 1))
            throw std::invalid_argument("DSpark admitted draft scratch shape mismatch");
        (void) required.bytes();
        noise_embed.bind(host_scratch.noise);
        local_hidden.bind(host_scratch.hidden);
        confidence_hidden.bind(host_scratch.confidence);
        padded_hidden.bind(host_scratch.padded);
        padded_confidence_hidden.bind(host_scratch.padded_confidence);
    }
    local_hidden.resize(size_t(n_embd) * block);
    confidence_hidden.resize(size_t(n_embd) * block);
    noise_embed.resize((size_t) n_embd * block);
    noise_ids.resize(block);
    padded_hidden.assign((size_t) n_embd * (block + 1), 0.0f);
    padded_confidence_hidden.assign((size_t) n_embd * (block + 1), 0.0f);
    draft_tok.reserve((size_t) q_cap);

    if (sampling && host_scratch.owner) {
        if (host_scratch.history.empty()) throw std::invalid_argument("DSpark sampled request lacks admitted history");
        if (!sampling->admitted_history.bounded()) sampling->bind_history(host_scratch.history);
        else if (sampling->admitted_history.data()!=host_scratch.history.data() ||
                 sampling->history_limit!=host_scratch.history.size())
            throw std::invalid_argument("DSpark sampler history owner mismatch");
        sampling->history_owner=host_scratch.owner;
        spec_rows.resize(5);spec_hist.resize(5);
        for (size_t i=0;i<5;++i) {
            const auto &source=host_scratch.sampling[i];
            spec_rows[i].bind(source.distribution);
            spec_hist[i].bind(source.history);
            auto &workspace=sampling_workspace[i];
            workspace.logits.bind(source.logits); workspace.probabilities.bind(source.probabilities);
            workspace.masses.bind(source.masses); workspace.candidates.bind(source.candidates);
            workspace.counts.bind(source.counts);
        }
    }
    // Reuse the admitted, pinned full-logit path. Approximate acceptance is
    // greedy-only; probabilistic sampling keeps its exact acceptance rule.
    if (sampling || greedy_acceptance.approximate() || acceptance_audit) target.set_keep_logits(true);
    if (greedy_acceptance.approximate()) std::fprintf(stderr,
        "[ds4-spec-near] enabled=%d minimum_ratio=%.8g greedy_only=1 full_logits=1\n",
        sampling ? 0 : 1, greedy_acceptance.minimum_ratio);
    run_t0 = SpecClock::now();
    if (timing) profile_begin_monotonic_ns = profile_monotonic_ns();

    // LUCE_CLUSTER_DRAFT_VOCAB_SPLIT=1 (two ranks): the draft head reads the
    // target's whole lm_head every step on the head's dGPU while the worker's
    // waits for the block. Split it like the verifier's
    // head (LUCE_CLUSTER_VOCAB_SPLIT): each rank projects its half of the
    // vocabulary and of the Markov bias, the head's hidden states reach the
    // worker exactly, and the ranks agree on every depth's token in the graph.
    // Same tokens as the unsplit head. Both ranks run it once per step, the
    // worker right before it waits for the head's block.
    split_rt = target_cache.value ? target_cache.require().cluster_rt : nullptr;
    draft_vocab_split = cluster_spec && split_rt && split_rt->size() == 2 &&
        split_rt->fast && split_rt->fast->ok() && q_cap >= 2 &&
        spec_env_flag("LUCE_CLUSTER_DRAFT_VOCAB_SPLIT");
    if (draft_vocab_split) {
        const int split_rank = split_rt->rank();
        ggml_tensor * head = target.lm_head_tensor();
        const int64_t V = head->ne[1];
        const int64_t half = ((V / 2) + 255) / 256 * 256;
        vocab_split.row_offset = split_rank == 0 ? 0 : half;
        vocab_split.n_rows = split_rank == 0 ? half : V - half;
        vocab_split.markov_w1 = dw.dspark.markov_w1;
        vocab_split.markov_w2 = dw.dspark.markov_w2;
        if (vocab_split.row_offset != 0 || !spec_tensor_on(dw.dspark.markov_w1, backend) ||
            !spec_tensor_on(dw.dspark.markov_w2, backend)) {
            static SplitMarkovCopies split_copies;
            if (!split_markov_copies(split_copies, dw, backend, vocab_split.row_offset,
                                     vocab_split.n_rows)) {
                std::fprintf(stderr, "[ds4-spec] draft vocab split: Markov weight copy failed\n");
                return false;
            }
            vocab_split.markov_w1 = split_copies.w1;
            vocab_split.markov_w2 = split_copies.w2;
        }
        const int64_t r0 = vocab_split.row_offset;
        // A split drafter leaves the same hidden states on every rank.
        if (draft_split) {
            vocab_split.share = [](ggml_context *, ggml_tensor * t) { return t; };
        } else {
            vocab_split.share = [split_rt = split_rt](ggml_context * ctx, ggml_tensor * t) {
                return ds4_cluster_broadcast_exact_node(ctx, t, *split_rt);
            };
        }
        vocab_split.pick = [split_rt = split_rt, r0, split_rank](ggml_context * ctx, ggml_tensor * logits) -> ggml_tensor * {
            ggml_tensor * pair = ggml_ds4_argmax_pair(ctx, logits, (int) r0, split_rank, 2);
            pair = ds4_cluster_allreduce_node(ctx, pair, *split_rt, /*inplace=*/true);
            return pair ? ggml_ds4_argmax_pick(ctx, pair, 2) : nullptr;
        };
        vocab_split.id = split_rt;
        static bool split_reported = false;
        if (!split_reported) {
            split_reported = true;
            std::fprintf(stderr, "[ds4-spec] draft vocab split: rank %d rows %lld..%lld of %lld (%s Markov weights)\n",
                         split_rank, (long long) r0, (long long) (r0 + vocab_split.n_rows), (long long) V,
                         vocab_split.markov_w1 == dw.dspark.markov_w1 ? "drafter's" : "copied");
        }
    }
    static std::atomic<uint64_t> next_identity{1};
    request_identity = next_identity.load(std::memory_order_relaxed);
    do {
        if (request_identity == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("DSpark request identity exhausted");
    } while (!next_identity.compare_exchange_weak(request_identity, request_identity + 1,
                                                  std::memory_order_relaxed));
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (spec_env_flag("LUCE_DS4_DRAFT_CONTEXT_KV_CACHE")) {
        projected_context = create_deepseek4_dspark_context_state();
        std::fprintf(stderr, "[ds4-spec] projected_context=%zuB per-session; allocation=%s\n",
                     deepseek4_dspark_context_bytes(drafter),
                     target_w.adaptive_runtime ? "mandatory-bank" : "standalone-backend");
    }
    if (target_w.adaptive_runtime) observation_identity = target_w.adaptive_runtime->sample_request_identity();
#endif
    round_tokens.reserve(size_t(q_cap));
    whole_call_lease = std::move(call_lease);
    initialized = true;
    return true;
}

void DSparkSerialSession::Impl::bind_request() {
    deepseek4_dspark_bind_request(request_identity, projected_context);
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (target_w.adaptive_runtime) {
        target_w.adaptive_runtime->begin_sample_request(observation_identity[0], observation_identity[1]);
    }
#endif
}

void DSparkSerialSession::Impl::flush_observations() {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (target_w.adaptive_runtime) {
        target_w.adaptive_runtime->finish_sample_request(
            reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend)));
    }
#endif
}

bool DSparkSerialSession::Impl::run_split_head(const float * hidden, bool read,
        std::vector<int32_t> & toks, std::vector<float> * conf, const float * conf_hidden) {
    auto & target = execution->target;
    auto & dw = execution->draft;
    const int lt = request_state->pending_token;
    const ScopedCudaGraphOverrides head_products(
        /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
        /*skip_property_check=*/false, /*ds4_mix_mmv_max_tokens=*/0,
        /*mmvq_batch_invariant=*/true);
    split_rt->node_error.clear();
    const bool ran = dspark_markov_chain_vocab_split(
        dw, backend, target.lm_head_tensor(), vocab_split, hidden, q_cap - 1, lt, read,
        toks, conf, conf_hidden);
    if (ran && read && !split_rt->node_error.empty()) {
        std::fprintf(stderr, "[ds4-spec] draft vocab split: %s\n", split_rt->node_error.c_str());
        return false;
    }
    return ran;

}


bool DSparkSerialSession::Impl::prepare_round(PreparedRound &round) {
    auto & target = execution->target;
    auto & dw = execution->draft;
    auto & rollback = execution->rollback;
    const auto feature_data = [&] { return request_state->feature_data(); };
    auto & feat_count = request_state->feature_count;
    auto & lt = request_state->pending_token;
    auto & pos = request_state->position;
    auto & n_generated = request_state->generated;
    auto & steps = request_state->steps;
    auto & width_steps = request_state->width_steps;
    auto & ok = request_state->ok;
    auto & stop_requested = request_state->stop_requested;
    auto & width_controller = request_state->width_controller;
    do {
        if (is_cancelled && is_cancelled()) break;
        round.step_t0 = SpecClock::now();
        const int ctx_len = feat_count < n_swa ? feat_count : n_swa;
        // The close sequence is under way: verify its remaining tokens as
        // forced drafts instead of asking the drafter.
        const bool forcing = round.forcing = budget.injecting();

        // Read only the already committed pending seed while the MTP block runs.
        // Every exit joins the worker; target history remains transactional.
        round.seed_target = target_operations.get();
        if(target_operations && !forcing && q_cap>=2 && spec_env_flag("LUCE_DS41_ENGRAM_SEED_READ_AHEAD"))
            target_operations->prefetch_seed(lt,pos);
        // Noise block = [seed] + [MASK]*(block-1).
        SpecClock::time_point t0 = SpecClock::now();
        if (q_cap >= 2 && (draft_split || (!forcing && !worker_skips_draft))) {
            noise_ids[0] = lt;
            for (int i = 1; i < block; i++) {
                noise_ids[i] = drafter.mask_token_id;
            }
            if (!target.embed_tokens(
                    noise_ids.data(), block, noise_embed.data())) {
                std::fprintf(stderr,
                    "[ds4-spec] draft embedding lookup failed\n");
                ok = false;
                break;
            }

            ds41_draft_diagnostic::Capture diagnostic(
                ctx_len > 0 ? feature_data() : nullptr, ctx_len,
                drafter.n_target_layers, n_embd, noise_embed.data(),
                noise_ids.data(), block, pos, drafter.capture_layer_ids,
                ggml_type_name(drafter.main_proj->type));
            // Drafter forward -> block normed hidden states.
            const bool draft_ok = deepseek4_dspark_draft_forward(
                drafter_backend,
                drafter, noise_embed.data(),
                ctx_len > 0 ? feature_data() : nullptr,
                ctx_len, pos, local_hidden.span(),
                (use_confidence_width || diagnostic.active())
                    ? confidence_hidden.span() : DSparkSpan<float>{},block);
            if(draft_ok)++draft_block_forwards;
            diagnostic.finish(local_hidden.data(), confidence_hidden.data(),
                              size_t(block) * n_embd, draft_ok);
            if (!draft_ok) {
                std::fprintf(stderr, "[ds4-spec] drafter forward failed\n");
                ok = false;
                break;
            }
        }
        tm_draft += spec_ms_since(t0);
        if (debug && wide_verify && steps == 0) {
            std::fprintf(stderr, "[ds4-wide] draft-ready block=%d hidden=%zu\n",
                         block, local_hidden.size());
        }

        if (debug) {
            size_t lh_nan = 0; double lh_ss = 0;
            for (float v : local_hidden) { if (!std::isfinite(v)) lh_nan++; else lh_ss += (double) v * v; }
            std::fprintf(stderr, "[ds4-spec] hidden nnan=%zu/%zu rms=%.4f ctx_len=%d\n",
                         lh_nan, local_hidden.size(),
                         lh_nan < local_hidden.size() ? std::sqrt(lh_ss / (double) local_hidden.size()) : 0.0,
                         ctx_len);
        }

        // DSpark Markov chain over the first q_cap-1 candidates. Reference
        // predicts token i+1 from block slot i, so prepend a dummy row 0 and
        // let the (row-0-skipping) chain use slots 1..q-1.
        t0 = SpecClock::now();
        draft_tok.clear();
        draft_confidence.clear();
        bool ds_ok = false;
        bool split_head_ran = false;
        // Batched-verify exactness: the batch must not cross a ratio-4
        // boundary except at its last token (state rows stay distinct and the
        // comp emission matches AR). Boundaries sit at p % 4 == 3. The
        // sequential verify has no such limit.
        // The fused verifier handles a ratio-4 compressor boundary at any
        // position inside the batch.  Keep the legacy boundary clamp only for
        // the dynamic batched path; otherwise "fixed q3" degenerates into q1
        // whenever pos % 4 == 3 and pays a full target verify for one token.
        static const bool fused_verify_mode = [] {
            const char * v = std::getenv("LUCE_DS4_FUSED_VERIFY");
            return v && *v && *v != '0';
        }();
        int q_step_cap = tokenwise_verify ? q_cap
                       : (seq_verify_mode || fused_verify_mode)
                       ? std::min(
                             q_cap,
                             q5_verify ? DS4_Q5_VERIFY_TOKENS
                                       : DS4_CONSERVATIVE_VERIFY_MAX_TOKENS)
                       : std::min(
                             q_cap,
                             DS4_CONSERVATIVE_VERIFY_MAX_TOKENS - (pos & 3));
        // A calibrated confidence head already predicts this individual
        // step. Do not stack the slower acceptance-regime cap on top of it;
        // acceptance feedback remains the fallback and drives q5/artifacts
        // without confidence metadata.
        if (!use_confidence_width && !forcing) {
            q_step_cap = width_controller.next_width_cost_aware(
                {}, q_step_cap);
        }
        if (forcing) {
            draft_tok.push_back(lt);
            const int pending = (int) budget.pending_close_tokens();
            const int k = std::min(pending, std::max(0, q_step_cap - 1));
            for (int i = 0; i < k; i++) {
                draft_tok.push_back(budget.pending_close_token((size_t) i));
            }
            ds_ok = true;
        } else if (q_step_cap >= 2 && !worker_skips_draft) {
            std::memcpy(padded_hidden.data() + n_embd, local_hidden.data(),
                        sizeof(float) * (size_t) n_embd * block);
            if (use_confidence_width) {
                std::memcpy(padded_confidence_hidden.data() + n_embd,
                            confidence_hidden.data(),
                            sizeof(float) * (size_t) n_embd * block);
            }
            if (draft_vocab_split) {
                // Every depth the head always offers, so the worker's graph
                // matches; the controller's narrower cap keeps the prefix.
                split_head_ran = true;
                if (!run_split_head(padded_hidden.data(), /*read=*/true, draft_tok,
                                    use_confidence_width ? &draft_confidence : nullptr,
                                    use_confidence_width ? padded_confidence_hidden.data() : nullptr)) {
                    std::fprintf(stderr, "[ds4-spec] split draft head failed\n");
                    ok = false;
                    break;
                }
                ds_ok = true;
                if ((int) draft_tok.size() > q_step_cap) draft_tok.resize((size_t) q_step_cap);
                if ((int) draft_confidence.size() > q_step_cap - 1) {
                    draft_confidence.resize((size_t) std::max(0, q_step_cap - 1));
                }
            } else {
                // The head projects every candidate column through the
                // vocabulary rows; batch-invariant products read those rows
                // once for all columns on the single-column kernel (the RDNA4
                // Q8_0 path).
                const ScopedCudaGraphOverrides head_products(
                    /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
                    /*skip_property_check=*/false, /*ds4_mix_mmv_max_tokens=*/0,
                    /*mmvq_batch_invariant=*/true);
                const int shortlist_candidates = dspark_draft_vocab_candidates(
                    std::getenv("LUCE_DS41_DRAFT_VOCAB_CANDIDATES"),
                    {bool(sampling), greedy_acceptance.approximate(), acceptance_audit,
                     use_confidence_width, false,
                     bool(sampling) || greedy_acceptance.approximate() || acceptance_audit});
                ds_ok = dspark_markov_correct_greedy_chain_fused(
                            dw, backend, target.lm_head_tensor(), padded_hidden.data(),
                            q_step_cap, lt, draft_tok,
                            use_confidence_width ? &draft_confidence : nullptr,
                            use_confidence_width
                                ? padded_confidence_hidden.data() : nullptr,
                            nullptr,
                            shortlist_candidates ? deepseek4_binary_vocab_tensor(target_w) : nullptr,
                            shortlist_candidates);
            }
            if (!ds_ok) {
                ds_ok = dspark_markov_correct_greedy_chain(dw, backend, target,
                            padded_hidden.data(), q_step_cap, lt, 0.0f, draft_tok);
            }
            if (!ds_ok || (int) draft_tok.size() < 2) {
                // Fallback: plain projection of the block hiddens.
                std::vector<int32_t> pj;
                if (!target.project_hidden_to_tokens(
                        local_hidden.data(), q_step_cap - 1, pj)) {
                    std::fprintf(stderr,
                        "[ds4-spec] draft projection fallback failed\n");
                    ok = false;
                    break;
                }
                draft_tok.clear();
                draft_tok.push_back(lt);
                for (int i = 0; i < q_step_cap - 1; i++) {
                    draft_tok.push_back(pj[(size_t) i]);
                }
            }
        } else {
            draft_tok.push_back(lt);   // q=1: seed only, no speculation
        }
        // Confidence estimates are conditional per candidate. Select the
        // width with the best predicted committed-tokens/step-cost ratio;
        // this avoids treating a narrower verifier as proportionally cheaper
        // when q3 and q4 are nearly the same cost on gfx1151.
        if (forcing) {
            // Forced drafts keep their width.
        } else if (use_confidence_width && !draft_confidence.empty()) {
            if (draft_confidence.size() > (size_t) kDs4ConfidenceDepths) {
                step_confidence.assign(draft_confidence.begin(),
                                       draft_confidence.begin() + kDs4ConfidenceDepths);
            } else {
                step_confidence = draft_confidence;
            }
            const int selected_q = width_controller.next_width_cost_aware(
                step_confidence, (int) draft_tok.size());
            if ((int) draft_tok.size() > selected_q) draft_tok.resize((size_t) selected_q);
        } else if (use_confidence_width && !seq_verify_mode) {
            const int selected_q = width_controller.next_width((int)draft_tok.size());
            if ((int)draft_tok.size() > selected_q) {
                draft_tok.resize((size_t)selected_q);
            }
        }
        if ((int) draft_tok.size() > q_step_cap) draft_tok.resize(q_step_cap);
        // A step emits at most q tokens (kept candidates + bonus); never verify
        // more than the request can still emit, or the cache would commit
        // tokens (drafted or forced close tokens) that are never returned.
        const int remaining_out = std::max(1, n_gen - n_generated);
        if ((int) draft_tok.size() > remaining_out) draft_tok.resize((size_t) remaining_out);
        // The split draft head runs on every rank every step: here on a worker
        // (it then waits for the head's block below with its share already
        // queued) and on a head step that did not project (forced tokens).
        if (draft_vocab_split && !split_head_ran) {
            std::vector<int32_t> unused_tok;
            if (!run_split_head((cluster_spec_head || draft_split) ? padded_hidden.data() : nullptr,
                                /*read=*/cluster_spec_head, unused_tok, nullptr, nullptr)) {
                std::fprintf(stderr, "[ds4-spec] split draft head failed\n");
                ok = false;
                break;
            }
        }
        // Cluster lockstep: the head's draft block is authoritative. Every
        // rank drafts (the drafter forwards run concurrently on all ranks, so
        // the redundant work costs no wall-clock and keeps every feature
        // window warm), but only rank 0's block and adaptive width are
        // verified, so the verify batch is identical everywhere. An EMPTY
        // block is the head's end marker for a head-only stop (cancel).
        if (cluster_spec_head) {
            std::string err;
            if (!cluster_hooks->decide_draft(cluster_req, (uint32_t) steps, pos, draft_tok, &err)) {
                std::fprintf(stderr, "[ds4-spec] cluster draft broadcast failed: %s\n", err.c_str());
                ok = false;
                break;
            }
        } else if (cluster_spec) {
            std::string err;
            const bool got_draft =
                cluster_hooks->decide_draft(cluster_req, (uint32_t) steps, pos, draft_tok, &err);
            if (!got_draft) {
                std::fprintf(stderr, "[ds4-spec] cluster draft missing: %s\n", err.c_str());
                ok = false;
                break;
            }
            if (draft_tok.empty()) {
                stop_requested = true;
                break;
            }
            if (draft_tok[0] != lt) {
                std::fprintf(stderr, "[ds4-spec] cluster draft seed %d != local seed %d\n",
                             draft_tok[0], lt);
                ok = false;
                break;
            }
        }
        // All proposal IDs and the final width are now known. Overlap exact
        // Engram reads with target checkpoint/embedding/graph preparation.
        if(target_operations && !forcing && spec_env_flag("LUCE_DS41_ENGRAM_SEED_READ_AHEAD"))
            target_operations->prefetch_cohort(draft_tok.data(),draft_tok.size(),pos);
        const int q = round.q = (int) draft_tok.size();   // seed + candidates
        if (q >= 0 && q <= q_cap) width_steps[(size_t) q]++;
        tm_head += spec_ms_since(t0);
        if (debug && wide_verify && steps == 0) {
            std::fprintf(stderr, "[ds4-wide] head-ready q=%d\n", q);
        }

        if (debug) {
            std::fprintf(stderr, "[ds4-spec] dbg ds_ok=%d q=%d lt=%d draft=[%d %d %d %d]\n",
                         (int) ds_ok, q, lt,
                         q > 0 ? draft_tok[0] : -1, q > 1 ? draft_tok[1] : -1,
                         q > 2 ? draft_tok[2] : -1, q > 3 ? draft_tok[3] : -1);
        }

        // Feasibility-only control: duplicate the current draft and discard it.
        auto &probe = round.probe;
        if (draft_overlap_probe_enabled && q_cap >= 2 && !forcing) {   // no fresh draft on forced steps
            const SpecClock::time_point probe_t0 = SpecClock::now();
            probe.active = draft_overlap_reuse_context
                ? deepseek4_dspark_draft_forward_async_reuse_context(
                    drafter_backend, drafter, noise_embed.data(), ctx_len, pos)
                : deepseek4_dspark_draft_forward_async(
                    drafter_backend, drafter, noise_embed.data(),
                    ctx_len > 0 ? feature_data() : nullptr, ctx_len, pos);
            tm_probe_submit += spec_ms_since(probe_t0);
            if (!probe.active) {
                draft_overlap_probe_enabled = false;
                std::fprintf(stderr,
                    "[ds4-spec] draft overlap probe launch failed; disabling\n");
            }
        }

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        auto &adaptive_transaction = round.adaptive_transaction;
        if(target_w.adaptive_runtime && !target_operations) {
            try {
                auto runtime=target_w.adaptive_runtime;
                auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
                // Stage the request/position and isolate tentative learning
                // observations. Each target invocation still selects its best
                // resident experts; rejected observations are rewound.
                runtime->before_graph(stream,false,pos);
                adaptive_transaction=runtime->begin_speculation_transaction(stream,
                    drafter.adaptive_journal_owner,drafter.adaptive_journal_data,
                    drafter.adaptive_journal_bytes);
            } catch(const std::exception &error) {
                std::fprintf(stderr,"[ds4-spec] journal transaction admission failed: %s\n",error.what());
                ok=false;break;
            }
        }
#endif

        // ── Rollback state save (cheap) or legacy full snapshot ──
        t0 = SpecClock::now();
        if (target_operations) {
            // The injected verifier reserves and snapshots its own round.
        } else if (full_snap) {
            if (!target.snapshot_kv()) {
                std::fprintf(stderr, "[ds4-spec] snapshot failed\n");
                ok = false;
                break;
            }
        } else {
            spec_rollback_save(
                target_cache.require(), rollback, backend,
                async_rollback || pinned_rollback, pinned_rollback,
                pos, q);
        }
        tm_save += spec_ms_since(t0);
        if (debug && wide_verify && steps == 0) {
            std::fprintf(stderr, "[ds4-wide] rollback-ready rows=%d\n",
                         rollback.raw_count);
        }

        // First ratio-4 boundary position at or after the seed (p % 4 == 3).
        const int first_boundary = round.first_boundary = deepseek4_first_ratio4_boundary(pos);
        round.boundary_crossed = first_boundary <= pos + q - 1;
        round.multiple_boundaries_crossed =
            deepseek4_verify_crosses_multiple_ratio4_boundaries(pos, q);

        return true;
    } while (false);
    return false;
}

void DSparkSerialSession::Impl::complete_round(PreparedRound &round) {
    auto & target = execution->target;
    auto & rollback = execution->rollback;
    const auto feature_data = [&] { return request_state->feature_data(); };
    auto & feat_count = request_state->feature_count;
    auto & lt = request_state->pending_token;
    auto & pos = request_state->position;
    auto & n_generated = request_state->generated;
    auto & accept_sum = request_state->accepted;
    auto & offered_sum = request_state->offered;
    auto & steps = request_state->steps;
    auto & ok = request_state->ok;
    auto & stop_requested = request_state->stop_requested;
    auto & width_controller = request_state->width_controller;
    const auto step_t0 = round.step_t0;
    const bool forcing = round.forcing;
    const int q = round.q, first_boundary = round.first_boundary;
    const bool boundary_crossed = round.boundary_crossed;
    const bool multiple_boundaries_crossed = round.multiple_boundaries_crossed;
    auto &probe = round.probe;
    auto &adaptive_transaction = round.adaptive_transaction;
    auto t0 = SpecClock::now();
    do {
        // ── ONE batched verify (writes cache + captures features for all q) ──
        t0 = SpecClock::now();
        int verify_last = -1;
        if (debug && wide_verify && steps == 0) {
            std::fprintf(stderr, "[ds4-wide] verify-begin q=%d pos=%d\n", q, pos);
        }
        const bool verify_ok =
            target.verify_batch(draft_tok, pos, verify_last, &tgt_am);
        tm_verify += spec_ms_since(t0);
        if (probe.active) {
            const SpecClock::time_point probe_t0 = SpecClock::now();
            probe.wait();
            tm_probe_wait += spec_ms_since(probe_t0);
        }
        // Drop the whole verified batch from the cache (restore to pos).
        const auto undo_verify = [&] {
            if (target_operations) { target_operations->cancel(); return; }
            if (full_snap) {
                if (!target.restore_kv()) {
                    std::fprintf(stderr, "[ds4-spec] restore after verify failure failed\n");
                }
            } else {
                spec_rollback_apply(
                    rollback, target_w, target_cache.require(), pos, boundary_crossed);
            }
        };
        if (!verify_ok) {
            undo_verify();
            std::fprintf(stderr, "[ds4-spec] verify failed\n");
            ok = false;
            break;
        }

        // Accept the longest matching prefix. accept counts the seed (slot 0)
        // plus each candidate the target agrees with.
        int accept = 1;
        int bonus = -1;
        if (forcing) {
            // Every forced candidate is kept; the bonus is the target's next
            // token after the last one, drawn with the request's sampler.
            accept = q;
            // While close tokens remain after this step's forced candidates,
            // the hook replaces the bonus with the next one; only the step that
            // finishes the sequence keeps it (the first answer token).
            const bool bonus_kept = (size_t) (q - 1) >= budget.pending_close_tokens();
            if (sampling && bonus_kept) {
                t0 = SpecClock::now();
                if (!target.read_verify_logits_buffer(q, spec_logits)) {
                    undo_verify();
                    std::fprintf(stderr, "[ds4-spec] sampling: verify logits unavailable\n");
                    ok = false;
                    break;
                }
                if (spec_rows.empty()) spec_rows.resize(1);
                if (spec_hist.empty()) spec_hist.resize(1);
                dspark_row_history(sampling->cfg, sampling->history_view(), draft_tok.data(), q - 1,
                                   spec_hist[0]);
                build_distribution(spec_logits.data() + size_t(q-1)*target_w.n_vocab,0);
                std::uniform_real_distribution<double> unif(0.0, 1.0);
                bonus = sampler_draw(spec_rows[0], unif(*sampling->rng));
                tm_sample += spec_ms_since(t0);
            } else {
                bonus = tgt_am[q - 1];   // greedy, or a bonus the hook replaces
            }
        } else if (sampling) {
            // Verify row i is the target's next-token logits after
            // draft_tok[i]. Each row's distribution depends only on its logits
            // and on the history extended by draft_tok[1..i], all known now,
            // so the rows are built concurrently (serially this was 4-6 ms per
            // q5 step on the host); the walk consumes them in order.
            t0 = SpecClock::now();
            if (!target.read_verify_logits_buffer(q, spec_logits)) {
                undo_verify();
                std::fprintf(stderr, "[ds4-spec] sampling: verify logits unavailable\n");
                ok = false;
                break;
            }
            if (spec_rows.size() < (size_t) q) spec_rows.resize((size_t) q);
            if (spec_hist.size() < (size_t) q) spec_hist.resize((size_t) q);
            const std::function<void(int)> build_row = [&](int i) {
                dspark_row_history(sampling->cfg, sampling->history_view(), draft_tok.data(), i,
                                   spec_hist[(size_t) i]);
                build_distribution(spec_logits.data() + size_t(i)*target_w.n_vocab,size_t(i));
            };
            if (!row_pool) row_pool = std::make_unique<DSparkRowPool>(std::max(0, q_cap - 1));
            row_pool->run(q, build_row);
            const DSparkSampleStep step =
                dspark_spec_sample_accept(spec_rows, draft_tok.data(), q, *sampling->rng);
            accept = step.accept;
            bonus = step.bonus;
            tm_sample += spec_ms_since(t0);
        } else {
            const bool inspect_logits = greedy_acceptance.approximate() || acceptance_audit;
            if (inspect_logits && !target.read_verify_logits_buffer(q, spec_logits)) {
                undo_verify();
                std::fprintf(stderr, "[ds4-spec] near-tie verify logits unavailable\n");
                ok = false;
                break;
            }
            for (int i = 0; i < q - 1; i++) {
                const int proposal = draft_tok[i + 1], top1 = tgt_am[i];
                bool keep = proposal == top1;
                if (inspect_logits && !keep) {
                    if (proposal < 0 || proposal >= target_w.n_vocab || top1 < 0 || top1 >= target_w.n_vocab) {
                        undo_verify();
                        throw std::runtime_error("near-tie candidate outside vocabulary");
                    }
                    const float * row = spec_logits.data() + size_t(i) * target_w.n_vocab;
                    keep = greedy_acceptance.accepts(proposal, top1, row[proposal], row[top1]);
                    ++near_examined;
                    if (acceptance_audit) {
                        int rank = 1;
                        for (int v = 0; v < target_w.n_vocab; ++v) if (row[v] > row[proposal]) ++rank;
                        const double gap = double(row[top1]) - row[proposal];
                        std::fprintf(stderr, "[ds4-spec-near-row] step=%ld pos=%d row=%d proposal=%d top1=%d rank=%d gap=%.9g ratio=%.9g kept=%d\n",
                            steps, pos, i, proposal, top1, rank, gap, std::exp(-gap), int(keep));
                    }
                    if (!keep) ++near_rejected;
                }
                if (keep) accept++; else break;
            }
            bonus = tgt_am[accept - 1];                       // target's token at the accept point
        }
        // Cluster: the head's accept/bonus are authoritative. Workers compute
        // their own (identical when the expert-parallel graph is exact) but
        // adopt the head's, so a numerically different argmax on one rank
        // cannot desynchronize the rollback below.
        if (cluster_spec) {
            int32_t accept_msg = accept;
            int32_t bonus_msg = bonus;
            uint8_t accept_flags = 0;
            std::string err;
            if (!cluster_hooks->decide_accept(cluster_req, (uint32_t) steps,
                                              accept_msg, bonus_msg, accept_flags, &err)) {
                std::fprintf(stderr, "[ds4-spec] cluster accept exchange failed: %s\n", err.c_str());
                ok = false;
                break;
            }
            if (!cluster_spec_head) {
                if (accept_msg < 1 || accept_msg > q) {
                    std::fprintf(stderr, "[ds4-spec] cluster accept=%d outside [1,%d]\n",
                                 accept_msg, q);
                    ok = false;
                    break;
                }
                accept = accept_msg;
                bonus = bonus_msg;
            }
        }
        // Apply the shared controller and emit the accepted drafts/bonus in
        // order, without copying a block or advancing over a stopped suffix.
        // Any cut (including a forced close equal to the draft) defers its
        // token as the bonus; the rollback below retains only its predecessors.
        const bool budget_was_forced = budget.forced_close();
        bool hit_eos = false;
        for (int i = 1; i <= accept; i++) {
            if (is_cancelled && is_cancelled()) {
                stop_requested = true;
                // The seed was emitted before this verify. Keep it even if
                // cancellation stops all new output: pooled-window rollback
                // cannot recover a pre-seed row overwritten by verification.
                accept = std::max(1, i - 1);
                bonus = draft_tok[i - 1];
                break;
            }
            const int32_t candidate = i < accept ? draft_tok[i] : bonus;
            const ThinkingBudget::Decision decision = budget.apply(candidate);
            const int32_t t = decision.token;
            if (decision.cut) {
                accept = i;
                bonus = t;
            }
            if (token_trace) {
                std::fprintf(stderr,
                             "[ds4-spec-token] out=%d step=%ld slot=%d token=%d%s\n",
                             n_generated, steps, i, t,
                             i == accept ? " bonus" : "");
            }
            round_tokens.push_back(t);
            if (sampling) sampling->append_history(t);
            n_generated++;
            if (on_token && !on_token(t)) stop_requested = true;
            hit_eos = target.is_eos(t);
            if (stop_requested || hit_eos) {
                // A cluster head's local stop must not change what the ranks
                // keep: the workers keep the whole accepted block, so the head
                // does too (an EOS is seen by every rank at the same token).
                if (!(cluster_spec && stop_requested && !hit_eos)) {
                    accept = i;
                    bonus = t;
                }
                break;
            }
        }
        const bool close_bonus = !budget_was_forced && budget.forced_close();
        // Count only candidates retained after output budget/EOS handling.
        if (!forcing && !sampling && greedy_acceptance.approximate())
            for (int i = 1; i < accept; ++i) if (draft_tok[i] != tgt_am[i-1]) ++near_extra;
        const int matched = accept - 1;                       // accepted candidates
        const int commit_pos = pos + accept;                  // seed + accepted candidates in KV

        if (timing && steps < 8 && q >= 2) {
            // Alignment probe: draft candidate i should match tgt_am[i-1]. A
            // consistent draft[i]==tgt_am[i] pattern instead = off-by-one.
            std::fprintf(stderr, "[ds4-spec-cmp] step=%ld pos=%d draft=[%d %d %d] tgt=[%d %d %d %d] acc=%d\n",
                         steps, pos,
                         q > 1 ? draft_tok[1] : -1, q > 2 ? draft_tok[2] : -1, q > 3 ? draft_tok[3] : -1,
                         tgt_am[0], q > 1 ? tgt_am[1] : -1, q > 2 ? tgt_am[2] : -1, q > 3 ? tgt_am[3] : -1,
                         accept);
        }

        // ── Rollback: truncate to the committed prefix ──
        // The bonus token is DEFERRED: it becomes the next step's seed, whose
        // KV is written then.
        t0 = SpecClock::now();
        if (target_operations) {
            if (!target_operations->commit(accept) || target_operations->position() != commit_pos) {
                target_operations->cancel();
                ok = false;
                break;
            }
        } else if (full_snap && accept < q) {
            // Legacy: full restore + replay the committed tokens through the
            // target so ring/compressor/n_comp advance exactly.
            draft_tok.resize((size_t) accept);
            if (!target.restore_kv()) {
                std::fprintf(stderr, "[ds4-spec] snapshot restore failed\n");
                ok = false;
                break;
            }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
            if(adaptive_transaction) {
                // Discard the tentative routes/activations BEFORE the replay
                // already required to restore exact accepted KV state.
                auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
                target_w.adaptive_runtime->rewind_owner_freeze_journal(stream);
            }
#endif
            int replay_last = -1;
            if (!target.verify_batch(draft_tok, pos, replay_last)) {
                std::fprintf(stderr, "[ds4-spec] replay verify failed\n");
                ok = false;
                break;
            }
        } else if (!full_snap && accept < q && tokenwise_verify) {
            // Raw rows and compressed-row counters as below; the V4.1
            // compressors keep no ratio-4 halves, only pooled windows.
            spec_rollback_apply(rollback, target_w, target_cache.require(), commit_pos, false);
            spec_restore_window_rows(target.last_window_rows(), target_w, target_cache.require(),
                                     pos, commit_pos, backend);
        } else if (!full_snap && accept < q &&
                   q > DS4_CONSERVATIVE_VERIFY_MAX_TOKENS) {
            // Rejected wide (q5) verify over positions [pos, pos + 4].
            // Recoveries, cheapest first:
            // (1) two ratio-4 boundaries touched (pos % 4 == 3, see
            //     deepseek4_verify_crosses_multiple_ratio4_boundaries): the
            //     fused graph checkpointed the ratio-4 state right after its
            //     first flush, so copy those rows back on-device and truncate
            //     the counters/ring instead of replaying every target layer;
            // (2) one boundary touched: truncate directly like the q<=4
            //     verifier (gfx1151 at 123K: 169.8 -> 160.1 ms/step). The
            //     fifth token writes the seed's rolling slot (4 + pos % 4).
            //     If the accepted prefix reaches past the boundary the flush
            //     stays and that slot belongs to a rejected post-boundary
            //     position, rewritten before it is ever pooled. If the flush
            //     must be undone the seed's row is still on the device in
            //     the rotated previous half, so it is copied back into its
            //     slot before the previous half is restored.
            // (3) two boundaries without a usable checkpoint: restore the
            //     compact pre-verify state and replay the accepted prefix.
            if (multiple_boundaries_crossed && boundary_checkpoint_enabled &&
                target.restore_first_boundary_checkpoint()) {
                spec_rollback_apply(
                    rollback, target_w, target_cache.require(), commit_pos, false);
            } else if (!multiple_boundaries_crossed) {
                const bool undo_flush = commit_pos <= first_boundary;
                if (undo_flush) {
                    for (DeepSeek4LayerCache & lc : target_cache.require().layers) {
                        deepseek4_spec_restore_seed_row(
                            backend, lc.attn_compressor.state_kv, pos);
                        deepseek4_spec_restore_seed_row(
                            backend, lc.attn_compressor.state_score, pos);
                        deepseek4_spec_restore_seed_row(
                            backend, lc.indexer_compressor.state_kv, pos);
                        deepseek4_spec_restore_seed_row(
                            backend, lc.indexer_compressor.state_score, pos);
                    }
                }
                spec_rollback_apply(
                    rollback, target_w, target_cache.require(), commit_pos, undo_flush);
            } else {
                spec_rollback_apply(
                    rollback, target_w, target_cache.require(), pos, true);
                draft_tok.resize((size_t) accept);
                int replay_last = -1;
                if (!target.verify_batch(draft_tok, pos, replay_last)) {
                    std::fprintf(stderr,
                                 "[ds4-spec] wide rollback replay failed\n");
                    ok = false;
                    break;
                }
            }
        } else if (!full_snap && accept < q) {
            // The prev-half flush is bad only if the boundary sits at-or-past
            // the commit point (its chunk then contains rejected tokens).
            const bool restore_prev = boundary_crossed && first_boundary >= commit_pos;
            spec_rollback_apply(
                rollback, target_w, target_cache.require(), commit_pos, restore_prev);
        }
        // accept == q on the fast path: cur_pos/n_comp already exact, keep.
        tm_apply += spec_ms_since(t0);

        // Push the committed positions' features (slots 0..accept-1 = positions
        // pos..pos+accept-1) into the drafter's context window.
        t0 = SpecClock::now();
        const auto feats = target.last_features();
        const int fN = full_snap ? target.last_verify_n() : accept;
        request_state->push_features(feats.data(), fN);
        tm_feat += spec_ms_since(t0);
        // Forced steps and the step the hook cut short say nothing about the
        // drafter: keep both out of the width controller and the statistics.
        const bool hook_step = forcing || close_bonus;
        if (!hook_step) {
            request_state->observe_width_costs(
                accept, q, (float) spec_ms_since(step_t0));
            if (use_confidence_width) {
                width_controller.observe_confidence(draft_confidence, accept, q);
            }
        }

        pos = commit_pos;              // seed + accepted candidates now in KV
        lt = bonus;                    // deferred bonus becomes next seed
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        if(adaptive_transaction) {
            auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
            const bool retain_learning=full_snap || accept==q;
            const bool committed_journal=retain_learning &&
                target_w.adaptive_runtime->commit_owner_freeze_journal(stream,uint64_t(accept));
            if(!committed_journal && retain_learning)
                std::fprintf(stderr,"[ds4-spec] incomplete target journal discarded retained_prefix=%d\n",accept);
            // The bonus was emitted but is not in KV yet. It is deliberately
            // excluded; the next transaction records it as that step's seed.
            adaptive_transaction.reset();
        }
#endif
        if (!hook_step) {
            accept_sum += matched;
            offered_sum += q - 1;
        }
        steps++;
        if (timing && (steps <= 4 || (steps & 31) == 0)) {
            std::fprintf(stderr,
                "[ds4-spec-t] step=%ld q=%d acc=%d | draft=%.1f head=%.1f save=%.1f "
                "verify=%.1f probe(submit/wait)=%.1f/%.1f apply=%.1f feat=%.1f "
                "ms (cum means)\n",
                steps, q, accept,
                tm_draft / steps, tm_head / steps, tm_save / steps,
                tm_verify / steps, tm_probe_submit / steps,
                tm_probe_wait / steps, tm_apply / steps, tm_feat / steps);
        }
        if (hit_eos || stop_requested) {
            request_state->finish();
            // Head-local stop while the workers would keep going: send the
            // empty end marker for the step they are about to ask for. When
            // the loop ends on every rank anyway (EOS, or the token budget is
            // exhausted) no marker is sent.
            if (cluster_spec_head && stop_requested && !hit_eos && n_generated < n_gen) {
                std::vector<int32_t> end_marker;
                std::string err;
                // A split drafter runs on every rank as well: the workers
                // are in its all-reduces first, so run this rank's share.
                if (draft_split) {
                    const int stop_ctx_len = feat_count < n_swa ? feat_count : n_swa;
                    noise_ids[0] = lt;
                    for (int i = 1; i < block; i++) noise_ids[i] = drafter.mask_token_id;
                    if (!target.embed_tokens(noise_ids.data(), block, noise_embed.data()) ||
                        !deepseek4_dspark_draft_forward(
                            drafter_backend, drafter, noise_embed.data(),
                            stop_ctx_len > 0 ? feature_data() : nullptr, stop_ctx_len, pos,
                            local_hidden.span(), use_confidence_width ? confidence_hidden.span() : DSparkSpan<float>{})) {
                        std::fprintf(stderr, "[ds4-spec] split drafter before the end marker failed\n");
                        ok = false;
                    } else {
                        std::memcpy(padded_hidden.data() + n_embd, local_hidden.data(),
                                    sizeof(float) * (size_t) n_embd * block);
                    }
                }
                // The workers queue their split head before they read the
                // marker: release it with the head's share of that step.
                std::vector<int32_t> unused_tok;
                if (draft_vocab_split &&
                    !run_split_head(padded_hidden.data(), /*read=*/true, unused_tok, nullptr, nullptr)) {
                    std::fprintf(stderr, "[ds4-spec] split draft head before the end marker failed\n");
                    ok = false;
                }
                if (!cluster_hooks->decide_draft(cluster_req, (uint32_t) steps, pos,
                                                 end_marker, &err)) {
                    std::fprintf(stderr, "[ds4-spec] cluster end marker failed: %s\n",
                                 err.c_str());
                    ok = false;
                }
            }
            break;
        }
    } while (false);
}

void DSparkSerialSession::Impl::numerical_round() {
    PreparedRound round(drafter_backend);
    if (prepare_round(round)) complete_round(round);
}

bool DSparkSerialSession::Impl::finish(float * accept_rate_out, DSparkEndState * end_state) {
    if (!initialized || finished || prepared_round) throw std::logic_error("DSpark session cannot finish");
    std::unique_lock<std::mutex> round_lease;
    if (!whole_call_lease.owns_lock()) {
        round_lease = std::unique_lock<std::mutex>(execution_domain(), std::try_to_lock);
        if (!round_lease.owns_lock()) throw std::logic_error("DSpark execution domain is busy");
    }
    const DeepSeek4RoctxRange range("ds4.spec_decode.finish",
        {roctx_phase, n_gen, 0, target_w.n_layer, device});
    bind_request();
    struct TargetCancel {
        DSparkTargetOperations * operations;
        ~TargetCancel() { if (operations) operations->cancel(); }
    } cancel{target_operations.get()};
    if (end_state) *end_state = {};
    finished = true;
    auto & target = execution->target;
    auto & n_generated = request_state->generated;
    auto & accept_sum = request_state->accepted;
    auto & offered_sum = request_state->offered;
    auto & steps = request_state->steps;
    auto & ok = request_state->ok;
    auto & width_controller = request_state->width_controller;
    auto & tel = execution->telemetry;
    if (end_state && !cluster_spec && ok &&
        (!target_operations || target_operations->position() < target_operations->max_context())) {
        const auto cancelled = [&] { return is_cancelled && is_cancelled(); };
        const auto consume_pending = [&](int32_t token, int position,
                                         std::vector<float> & logits,
                                         std::vector<float> & features) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
            std::shared_ptr<void> transaction;
            auto runtime = target_w.adaptive_runtime;
            auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
            if (runtime && !target_operations) {
                runtime->before_graph(stream, false, position);
                transaction = runtime->begin_speculation_transaction(stream,
                    drafter.adaptive_journal_owner, drafter.adaptive_journal_data,
                    drafter.adaptive_journal_bytes);
            }
#endif
            target.set_keep_logits(true);
            int ignored_next_token = -1;
            if (!target.verify_batch({token}, position, ignored_next_token) ||
                (!target_operations && target_cache.require().cur_pos != position + 1) ||
                !target.read_verify_logits(1, logits)) return false;
            if (target_operations && (!target_operations->commit(1) ||
                target_operations->position() != position + 1)) return false;
            const auto captured = target.last_features();
            features.assign(captured.data(), captured.data() + captured.size());
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
            if (transaction && !runtime->commit_owner_freeze_journal(stream, 1))
                std::fprintf(stderr, "[ds4-spec] final q1 journal discarded\n");
#endif
            return true;
        };
        const auto status = request_state->finish_pending(target_w.n_vocab, *end_state,
                                                         consume_pending, cancelled);
        if (status == DSparkEndStateStatus::failed) {
            std::fprintf(stderr, "[ds4-spec] final pending-token handoff failed\n");
            ok = false;
        }
    }

    const double total_ms = spec_ms_since(run_t0);
    if (accept_rate_out) {
        *accept_rate_out = request_state->acceptance_rate();
    }
    std::fprintf(stderr,
                 "[ds4-spec] gen=%d steps=%ld mean_accept=%.2f/%.2f "
                 "q_cap=%d full_snap=%d sampling=%d sample=%.2f ms/step\n",
                 n_generated, steps,
                 steps ? (double) accept_sum / steps : 0.0,
                 steps ? (double) offered_sum / steps : 0.0, q_cap,
                 (int) full_snap, sampling ? 1 : 0,
                 steps ? tm_sample / steps : 0.0);
    // Preserve legacy cost publication; diagnostics are owned by retirement.
    if (width_controller.enabled()) save_width_costs();
    if (steps > 0) {
        std::fprintf(stderr,
            "[ds4-spec-t] TOTAL %.1f ms, %ld steps (%.1f ms/step), %d tok (%.1f tok/s) | "
            "means: draft=%.1f head=%.1f save=%.1f verify=%.1f "
            "probe_submit=%.1f probe_wait=%.1f apply=%.1f feat=%.1f ms\n",
            total_ms, steps, total_ms / steps, n_generated,
            total_ms > 0 ? n_generated * 1000.0 / total_ms : 0.0,
            tm_draft / steps, tm_head / steps, tm_save / steps,
            tm_verify / steps, tm_probe_submit / steps,
            tm_probe_wait / steps, tm_apply / steps, tm_feat / steps);
    }
    if (timing && steps > 0) {
        const double s = 1000.0 * steps;   // us -> ms per-step means
        std::fprintf(stderr,
            "[ds4-spec-t] verify tel/step: hc_pre_a=%.1f attn_b=%.1f attn_c=%.1f attn_r=%.1f "
            "hc_post_a=%.1f hc_pre_f=%.1f route(b/c/r/s)=%.1f/%.1f/%.1f/%.1f "
            "ffn(b/c/r)=%.1f/%.1f/%.1f eval=%.1f hot=%.1f cold=%.1f comb=%.1f part=%.1f "
            "full(b/s/c/r)=%.1f/%.1f/%.1f/%.1f engram(read/apply)=%.1f/%.1f engram_wait=%.1f full_set_ex_wait=%.1f ghits=%llu gbuilds=%llu ms\n",
            tel.hc_pre_attn_us / s, tel.attn_build_us / s, tel.attn_compute_us / s,
            tel.attn_read_us / s, tel.hc_post_attn_us / s, tel.hc_pre_ffn_us / s,
            tel.route_build_us / s, tel.route_compute_us / s, tel.route_read_us / s,
            tel.route_select_us / s,
            tel.ffn_build_us / s, tel.ffn_compute_us / s, tel.ffn_read_us / s,
            tel.ffn_eval_us / s, tel.ffn_hot_us / s, tel.ffn_cold_us / s,
            tel.ffn_combine_us / s, tel.ffn_partition_us / s,
            tel.full_graph_build_us / s, tel.full_graph_set_us / s,
            tel.full_graph_compute_us / s, tel.full_graph_read_us / s,
            tel.engram_read_us / s, tel.engram_apply_us / s,
            tel.engram_wait_us / s,
            (tel.full_graph_set_us >= tel.engram_wait_us ? tel.full_graph_set_us-tel.engram_wait_us : 0) / s,
            (unsigned long long) tel.ffn_hot_graph_hits,
            (unsigned long long) tel.ffn_hot_graph_builds);
    }
    // Retire whole-call resources before releasing their exclusion domain.
    // Normal local rounds have already returned each rollback view at yield.
    execution.reset();
    projected_context.reset();
    flush_observations();
    if (whole_call_lease.owns_lock()) whole_call_lease.unlock();
    return ok;
}

DSparkSerialSession::DSparkSerialSession(DSparkSessionBindings bindings)
    : impl_(std::make_unique<Impl>(std::move(bindings))) {}
DSparkSerialSession::~DSparkSerialSession() = default;
bool DSparkSerialSession::initialize(const float * features, int count) { return impl_->initialize(features, count); }
bool DSparkSerialSession::can_step() const {
    return impl_->initialized && !impl_->finished && !impl_->prepared_round && impl_->request_state->can_advance();
}
DeepSeek4PagedTargetFeatures DSparkSerialSession::feature_tail() const {
    return impl_->request_state ? impl_->request_state->feature_view() : DeepSeek4PagedTargetFeatures{};
}
bool DSparkSerialSession::can_yield() const {
    if (!impl_->initialized || impl_->full_snap || impl_->cluster_spec || impl_->prepared_round) return false;
    if (!impl_->execution) return true;
    const auto & rollback = impl_->execution->rollback;
    return !rollback.pinned_buf && !rollback.device_buf && !impl_->whole_call_lease.owns_lock();
}
DSparkRoundProgress DSparkSerialSession::step() {
    if (!impl_->initialized || impl_->finished || impl_->prepared_round) throw std::logic_error("DSpark session cannot step");
    std::unique_lock<std::mutex> round_lease;
    if (!impl_->whole_call_lease.owns_lock()) {
        round_lease = std::unique_lock<std::mutex>(Impl::execution_domain(), std::try_to_lock);
        if (!round_lease.owns_lock()) throw std::logic_error("DSpark execution domain is busy");
    }
    const DeepSeek4ProfilerRegion profile_decode(impl_->committed);
    DSparkRoundRollbackLease rollback{impl_->execution->rollback,
        !impl_->full_snap && !impl_->cluster_spec, impl_->backend};
    const DeepSeek4RoctxRange range("ds4.spec_decode.round",
        {impl_->roctx_phase, impl_->n_gen, 0, impl_->target_w.n_layer, impl_->device});
    struct TargetCancel {
        DSparkTargetOperations * operations;
        ~TargetCancel() { if (operations) operations->cancel(); }
    } cancel{impl_->target_operations.get()};
    impl_->bind_request();
    impl_->round_tokens.clear();
    const auto result = impl_->request_state->advance_round([this] { impl_->numerical_round(); });
    rollback.retire();
    if (cancel.operations) cancel.operations->cancel();
    impl_->flush_observations();
    return result;
}

DSparkTargetSessionRound DSparkSerialSession::target_step(int remaining_outputs, bool allow_speculation) {
    if (remaining_outputs < 1) throw std::invalid_argument("DSpark round output budget must be positive");
    if (!impl_->initialized || impl_->finished || impl_->prepared_round) throw std::logic_error("DSpark session cannot step");
    const int old_width = impl_->q_cap, old_limit = impl_->n_gen;
    struct RestoreLimits {
        Impl & impl; int width, limit;
        ~RestoreLimits() { impl.q_cap = width; impl.n_gen = limit; }
    } restore{*impl_, old_width, old_limit};
    if (!allow_speculation) impl_->q_cap = 1;
    impl_->n_gen = impl_->request_state->generated + std::min(remaining_outputs,
        std::max(0, old_limit - impl_->request_state->generated));
    const auto accepted = impl_->request_state->accepted, offered = impl_->request_state->offered;
    DSparkTargetSessionRound output;
    output.progress = step();
    if (output.progress.ok) output.emitted_tokens = impl_->round_tokens;
    output.accepted = uint64_t(impl_->request_state->accepted - accepted);
    output.proposed = uint64_t(impl_->request_state->offered - offered);
    output.position = impl_->request_state->position;
    output.pending_token = impl_->request_state->pending_token;
    return output;
}

// Two-phase paged execution keeps proposals in request-owned host storage.
// The coordinator may run a joint target evaluation between these calls; the
// injected TargetOperations then supplies that request's verified result.
// No backend/global draft scratch is borrowed across the phase boundary.
bool DSparkSerialSession::prepare_target_step(int remaining, bool allow, DSparkTargetProposal &proposal) {
    proposal = {};
    auto &p = *impl_;
    if (remaining < 1) throw std::invalid_argument("DSpark round output budget must be positive");
    if (!p.initialized || p.finished || p.prepared_round || !p.target_operations ||
        p.full_snap || p.cluster_spec || p.draft_overlap_probe_enabled)
        throw std::logic_error("DSpark staged round requires an idle local paged session");
    std::unique_lock<std::mutex> lease(Impl::execution_domain(), std::try_to_lock);
    if (!lease.owns_lock()) throw std::logic_error("DSpark execution domain is busy");
    auto frame = std::make_unique<Impl::PreparedRound>(p.drafter_backend);
    if (!p.request_state->begin_round()) return false;
    p.prepared_old_width = p.q_cap;
    p.prepared_old_limit = p.n_gen;
    p.prepared_accepted = p.request_state->accepted;
    p.prepared_offered = p.request_state->offered;
    if (!allow) p.q_cap = 1;
    p.n_gen = p.request_state->generated + std::min(remaining,
        std::max(0, p.prepared_old_limit - p.request_state->generated));
    try {
        p.prepared_round = std::move(frame);
        p.bind_request();
        p.round_tokens.clear();
        if (!p.prepare_round(*p.prepared_round)) {
            cancel_target_step();
            return false;
        }
        proposal.position = p.request_state->position;
        proposal.want_full_logits = bool(p.sampling) || p.greedy_acceptance.approximate() || p.acceptance_audit;
        proposal.tokens = p.draft_tok;
        return true;
    } catch (...) {
        cancel_target_step();
        throw;
    }
}
DSparkTargetSessionRound DSparkSerialSession::complete_target_step() {
    auto &p = *impl_;
    if (!p.prepared_round) throw std::logic_error("DSpark has no prepared round");
    std::unique_lock<std::mutex> lease(Impl::execution_domain(), std::try_to_lock);
    if (!lease.owns_lock()) throw std::logic_error("DSpark execution domain is busy");
    try {
        p.bind_request();
        p.complete_round(*p.prepared_round);
        DSparkTargetSessionRound output;
        output.progress = p.request_state->complete_round();
        if (output.progress.ok) output.emitted_tokens = p.round_tokens;
        output.accepted = uint64_t(p.request_state->accepted - p.prepared_accepted);
        output.proposed = uint64_t(p.request_state->offered - p.prepared_offered);
        output.position = p.request_state->position;
        output.pending_token = p.request_state->pending_token;
        p.target_operations->cancel();
        p.prepared_round.reset();
        p.restore_prepared_limits();
        p.flush_observations();
        return output;
    } catch (...) {
        cancel_target_step();
        throw;
    }
}
void DSparkSerialSession::cancel_target_step() noexcept {
    auto &p = *impl_;
    if (!p.prepared_round) return;
    p.target_operations->cancel();
    p.prepared_round.reset();
    p.restore_prepared_limits();
    p.request_state->fail_round();
}

const std::vector<int32_t> & DSparkSerialSession::last_emitted_tokens() const { return impl_->round_tokens; }
bool DSparkSerialSession::finish(float * rate, DSparkEndState * state) { return impl_->finish(rate, state); }
} // namespace

struct DSparkTargetSession::Impl {
    int committed, columns, window_rows;
    DSparkSerialSession session;
    explicit Impl(DSparkTargetSessionOptions options)
        : committed(options.committed),
          columns(options.drafter.n_target_layers * options.weights.n_embd),
          window_rows(std::min(options.weights.n_swa, options.drafter.core.n_swa)),
          session({options.backend, options.device, options.weights, nullptr,
                   options.drafter, options.committed, options.pending_token,
                   options.output_limit, options.budget, {}, nullptr, nullptr, nullptr,
                   options.sampling, std::move(options.cancelled), nullptr, std::move(options.target),
                   std::move(options.feature_window), std::move(options.host_scratch)}) {}
};
DSparkTargetSession::DSparkTargetSession(DSparkTargetSessionOptions options) {
    if (!options.target) throw std::invalid_argument("DSpark numerical target is required");
    impl_ = std::make_unique<Impl>(std::move(options));
}
DSparkTargetSession::~DSparkTargetSession() = default;
bool DSparkTargetSession::initialize(const DeepSeek4PagedTargetFeatures & features) {
    const int required = std::min(impl_->committed, impl_->window_rows);
    if (required < 0 || features.rows != size_t(required) ||
        features.columns != size_t(impl_->columns) ||
        features.first_position != int64_t(impl_->committed) - required ||
        (required && (!features.data || !features.owner)))
        throw std::invalid_argument("DSpark incoming target feature interval mismatch");
    return impl_->session.initialize(features.data, required);
}
bool DSparkTargetSession::can_step() const { return impl_->session.can_step(); }
DeepSeek4PagedTargetFeatures DSparkTargetSession::feature_tail() const { return impl_->session.feature_tail(); }
DSparkTargetSessionRound DSparkTargetSession::step(int remaining, bool allow) { return impl_->session.target_step(remaining, allow); }
bool DSparkTargetSession::prepare(int remaining, bool allow, DSparkTargetProposal &proposal) {
    return impl_->session.prepare_target_step(remaining, allow, proposal);
}
DSparkTargetSessionRound DSparkTargetSession::complete() { return impl_->session.complete_target_step(); }
void DSparkTargetSession::cancel_prepared() noexcept { impl_->session.cancel_target_step(); }
bool DSparkTargetSession::finish(float * acceptance, DSparkEndState * state) { return impl_->session.finish(acceptance, state); }

bool run_deepseek4_dspark_spec_decode(
        ggml_backend_t backend,
        int device,
        const DeepSeek4Weights & target_w,
        DeepSeek4Cache & target_cache,
        const DSparkDrafter & drafter,
        int committed,
        int last_tok,
        int n_gen,
        ThinkingBudget & budget,
        const float * prompt_feature_window,
        int win_len,
        std::vector<int32_t> & out_tokens,
        float * accept_rate_out,
        const std::function<bool(int32_t)> & on_token,
        MoeHybridStorage * moe_hybrid,
        MoeExpertComputeRuntime * expert_runtime,
        MoeHybridRoutingStats * routing_stats,
        DSparkSpecSampling * sampling,
        const std::function<bool()> & is_cancelled,
        luce::cluster::Ds4ClusterHooks * cluster_hooks,
        DSparkEndState * end_state) {
    if (end_state) *end_state = {};
    // Compatibility binding preserves append-before-callback behavior. The
    // numerical session itself retains no caller-owned output-vector pointer.
    auto emit = [&](int32_t token) {
        out_tokens.push_back(token);
        return !on_token || on_token(token);
    };
    DSparkSerialSession session({backend, device, target_w, target_cache, drafter,
        committed, last_tok, n_gen, budget, emit, moe_hybrid, expert_runtime,
        routing_stats, sampling, is_cancelled, cluster_hooks});
    if (!session.initialize(prompt_feature_window, win_len)) return false;
    out_tokens.reserve(out_tokens.size() + size_t(std::max(0, n_gen)));
    while (session.can_step()) session.step();
    return session.finish(accept_rate_out, end_state);
}

}  // namespace luce::common
