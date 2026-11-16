#include "fast_expert_demand.h"
#include "adaptive_prefill_stager.h"
#include "selected_id_capture_plan.h"
#include "deepseek4_roctx.h"
#include "prefill_cohort_wall_timing.h"
#include "paged_target_feature_storage.h"
#include "adaptive_prefill_handoff.h"
#include "adaptive_prefill_policy.h"
#include "adaptive_prefill_layout.h"
#include "adaptive_prefill_boundary_layout.h"
#include "deepseek4_prefill_owners.h"
#include "prefill_phase_arena_policy.h"
#include "prefill_roster_snapshot.h"
#include "prefill_route_histogram.h"
#include "sequence_quality_ggml_allocation.h"
#include <optional>
#include <string_view>
#include "deepseek4_prefill_plan.h"
#include "common/pinned_ggml_context.h"
#include "ggml-cuda.h"
#include "ggml-cuda-ds41-prefill.h"
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-layout.h"
#include <algorithm>
#include <atomic>
#include <pthread.h>
#include <limits>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#if defined(LUCE_BACKEND_HIP)
#include "adaptive_mixed_registry.h"
#endif
extern char **environ;
namespace luce::common {
struct AdaptivePrefillStager::EngramReadState {
    std::shared_ptr<const DeepSeek4EngramRuntime> runtime;
    std::shared_ptr<AdaptivePrefillPinnedStorage> tokens, keys;
    std::shared_ptr<DeepSeek4EngramReadScratch> scratch;
    std::shared_ptr<AdaptivePrefillPhaseWorkspace> phase_workspace;
    DeepSeek4EngramTokens context;
    int position = 0, rows = 0, index = 0;
    std::atomic<bool> complete{false}, cancelled{false};
    bool success = false;
    std::string error;
    EngramReadState(std::shared_ptr<const DeepSeek4EngramRuntime> r,
                    std::shared_ptr<AdaptivePrefillPinnedStorage> t,
                    std::shared_ptr<AdaptivePrefillPinnedStorage> k, DeepSeek4EngramTokens c, int p,
                    int n, int i, std::shared_ptr<DeepSeek4EngramReadScratch> s,
                    std::shared_ptr<AdaptivePrefillPhaseWorkspace> phase)
        : runtime(std::move(r)), tokens(std::move(t)), keys(std::move(k)), scratch(std::move(s)), phase_workspace(std::move(phase)),
          context(c), position(p), rows(n), index(i) {}
};
std::shared_ptr<AdaptivePrefillStager>
AdaptivePrefillStager::create(const std::shared_ptr<PinnedOwnerPool> &metadata,
                              std::shared_ptr<MandatoryWorkspaceBank> bank, ggml_backend_t backend,
                              int device, const DeepSeek4Weights &w, int max_context,
                              std::function<void()> retire_peer_graphs) {
    if (!metadata || !bank || !backend)
        throw std::invalid_argument(
            "adaptive prefill needs admitted owner metadata and the existing physical bank");
#if defined(LUCE_BACKEND_HIP)
    if (!w.adaptive_runtime || !w.adaptive_runtime->prefill_capture_available())
        throw std::invalid_argument(
            "adaptive bulk prefill requires actual activation capture journal");
#endif
    return pinned_shared_owner<AdaptivePrefillStager>(metadata, metadata, std::move(bank), backend,
                                                      device, w, max_context,
                                                      std::move(retire_peer_graphs));
}
AdaptivePrefillStager::AdaptivePrefillStager(std::shared_ptr<PinnedOwnerPool> metadata,
                                             std::shared_ptr<MandatoryWorkspaceBank> bank,
                                             ggml_backend_t backend, int device,
                                             const DeepSeek4Weights &w, int max_context,
                                             std::function<void()> retire_peer_graphs)
    : retire_peer_graphs_(std::move(retire_peer_graphs)), metadata_(std::move(metadata)),
      bank_(std::move(bank)), backend_(backend), device_(device), w_(w), max_context_(max_context) {
}
AdaptivePrefillStager::~AdaptivePrefillStager() { reset(); }
void AdaptivePrefillStager::release_chunk() noexcept {
    ggml_backend_synchronize(backend_);
    cache_.layer_major_band = nullptr;
    // A cancelled NVMe read owns its immutable model/context/tokens/key pages
    // until completion. Dropping this observer NEVER joins on the owner. Its
    // outstanding stager child tickets prevent another stager from admission.
    if (reader_)
        reader_->cancelled.store(true, std::memory_order_release);
    reader_.reset();
    reader_layer_ = -1;
    // Retire captures which borrow journal headers BEFORE destroying them.
    if (cache_live_)
        deepseek4_release_cache_graphs(cache_);
    band_ = {};
    layer_prepared_ = layer_finished_ = false;
    if (buffer_)
        ggml_backend_buffer_free(buffer_);
    buffer_ = nullptr;
    if (ctx_)
        ggml_free(ctx_);
    ctx_ = nullptr;
    tensor_meta_.reset();
    cpu_.reset();
    engram_keys_.reset();
    engram_scratch_.reset();
    residual_ = journal_ = epochs_ = ranges_ = status_ = nullptr;
    embedding_ = nullptr;
    cpu_journal_ = cpu_epochs_ = cpu_ranges_ = nullptr;
    hc_pre_ = hc_split_ = nullptr;
    cpu_status_ = nullptr;
}
void AdaptivePrefillStager::reset() noexcept {
    release_chunk();
    if (cache_live_)
        free_deepseek4_cache(cache_);
    cache_live_ = false;
    tokens_.reset();
    feature_owner_.reset();
    feature_hc_.reset();
    images_ = {};
    capture_plan_ = {};
    feature_counts_.clear();
    feature_rows_ = feature_columns_ = 0;
    feature_first_ = 0;
    phase_workspace_.reset();
    interval_receipt_.reset();
    generation_.reset();
    permit_.reset();
    complete_ = false;
    checkpoint_ready_=false;checkpoint_=0;
    request_hash_ = 0;
    serving_profile_=ServingProfile::full;
    prefix_ = request_end_ = position_ = rows_ = layer_ = 0;
}
bool AdaptivePrefillStager::begin(uint64_t hash, const int32_t *tokens, int prefix, bool decoders,
                                  std::string &error, int checkpoint,
                                  const DeepSeek4PagedTargetCapturePlan *capture, AdaptivePrefillImages images, AdaptivePrefillResume resume,
                                  ServingProfile profile,
                                  std::shared_ptr<const DeepSeek4PrefillOwnerPlan> interval_receipt,
                                  AdaptivePrefillRequestEndpoint request_endpoint) {
    if (bool(images.owner) != bool(images.spans.size) ||
        (images.owner && (!images.ready || !images.embed || checkpoint || prefix < 0 ||
         !vision::valid_image_spans(images.spans, uint64_t(prefix))))) {
        error="invalid image handoff or image prefix checkpoint"; return false;
    }
    return begin_in_generation(hash, tokens, prefix, decoders, error, checkpoint, capture, {}, {}, 0, std::move(images), std::move(resume),profile,std::move(interval_receipt),request_endpoint);
}
bool AdaptivePrefillStager::begin_in_generation(uint64_t hash, const int32_t *tokens,
        int prefix, bool decoders, std::string &error, int checkpoint,
        const DeepSeek4PagedTargetCapturePlan *capture,
        std::shared_ptr<AdaptivePrefillGeneration> generation,
        std::shared_ptr<AdaptivePrefillPhaseWorkspace> phase_workspace, int qualified_rows,
        AdaptivePrefillImages images, AdaptivePrefillResume resume, ServingProfile profile,
        std::shared_ptr<const DeepSeek4PrefillOwnerPlan> interval_receipt,
        AdaptivePrefillRequestEndpoint request_endpoint) {
    reset();
    (void)serving_profile_desired_expert_bits(profile);
    serving_profile_=profile;
    images_ = std::move(images);
    try {
        const auto enabled = [](const char *key) {
            const char *v = std::getenv(key);
            return v && *v && std::strcmp(v, "0") != 0;
        };
        AdaptivePrefillProfile profile{w_.hc_staggered_pre,
                                       true,
                                       enabled("LUCE_DS41_MONOLITHIC_LAYER_MAJOR"),
                                       enabled("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC"),
                                       enabled("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL"),
                                       w_.moe_hybrid,
                                       false,
                                       false};
        if (const char *reason = ds41_stager_profile_error(profile))
            throw std::runtime_error(reason);
        if (!enabled("LUCE_DS41_DEVICE_ONLY_PREFILL"))
            throw std::runtime_error("adaptive staging requires device-only prefill handoff");
        const char *hc = std::getenv("LUCE_DS4_HYBRID_PREFILL_GPU_HC");
        if (hc && !enabled("LUCE_DS4_HYBRID_PREFILL_GPU_HC"))
            throw std::runtime_error("adaptive staging cannot use CPU HC fallback");
        if (w_.engram_runtime && !enabled("LUCE_DS4_ENGRAM_DEVICE"))
            throw std::runtime_error("adaptive staging requires device Engram apply");
        int effective = w_.routed_expert_top_k;
        if (const char *topk = std::getenv("LUCE_DS4_TOPK")) {
            const int n = std::atoi(topk);
            if (n > 0)
                effective = n;
        }
        if (effective > 0 && effective < 6)
            throw std::invalid_argument("adaptive bulk prefill requires all six checkpoint routes");
        if (!hash || !tokens || prefix < 6 || prefix > max_context_ || w_.n_layer < 1 ||
            w_.n_layer > 128 || w_.n_embd != 5120 || w_.n_hc != 4 || w_.n_expert_used != 6)
            throw std::invalid_argument("unsupported adaptive prefill chunk geometry");
        request_end_=request_endpoint.tokens?request_endpoint.tokens:prefix;
        if(request_end_<prefix || request_end_>max_context_)
            throw std::invalid_argument("invalid full request dependency endpoint");
        if(generation && !adaptive_prefill_cohort_rows_supported(w_.admitted_prefill_cohort_member_rows))
            throw std::invalid_argument("unsupported admitted cohort member row profile");
        if (interval_receipt) {
            const auto &proof = *interval_receipt;
            const auto &identity = proof.interval_identity;
            if (generation || images_.owner || serving_profile_ != ServingProfile::full ||
                !proof.concrete_interval ||
                identity.images || identity.max_context != max_context_ ||
                identity.first_token != resume.tokens || identity.end_token != prefix ||
                identity.prefix_tokens != prefix || identity.true_prompt_tokens < prefix ||
                (identity.dependency_tokens?identity.dependency_tokens:prefix)!=request_end_ ||
                identity.true_prompt_tokens > max_context_ ||
                identity.checkpoint != checkpoint || identity.decoders_present != decoders ||
                proof.chunks.empty() || !proof.kernel_scratch.complete)
                throw std::invalid_argument("prefill interval receipt geometry mismatch");
            const bool proof_capture = identity.capture && !identity.capture->layer_ids.empty();
            const bool actual_capture = capture && !capture->layer_ids.empty();
            if (proof_capture != actual_capture || (actual_capture &&
                (identity.capture->layer_ids != capture->layer_ids ||
                 identity.capture->window_rows != capture->window_rows)))
                throw std::invalid_argument("prefill interval capture identity mismatch");
            interval_receipt_ = std::move(interval_receipt);
        }
        maximum_chunk_rows_ = interval_receipt_ ? interval_receipt_->interval_identity.maximum_chunk_rows
            : generation ? (qualified_rows?qualified_rows:int(w_.admitted_prefill_cohort_member_rows))
                         : w_.admitted_prefill_max_rows;
        if(generation && (!adaptive_prefill_cohort_rows_supported(maximum_chunk_rows_) ||
            maximum_chunk_rows_>int(w_.admitted_prefill_cohort_member_rows)))
            throw std::invalid_argument("cohort preflight exceeds admitted row ceiling");
        // Validate the admitted ceiling before acquiring physical ownership.
        (void)ds41_stager_chunk_rows(0, prefix, checkpoint, decoders,
                                     maximum_chunk_rows_);
        if (generation) {
            if (generation->bank != bank_ || !generation->permit)
                throw std::invalid_argument("prefill member generation belongs to another bank");
            generation_ = std::move(generation);
            phase_workspace_=std::move(phase_workspace);
        } else {
            if (!bank_->ready_for_staging())
                throw std::runtime_error(bank_->staging_block_reason());
            permit_ = bank_->try_begin_stager();
            if (!permit_)
                throw std::runtime_error("another prefill stager owns physical payloads");
        }
        if (retire_peer_graphs_) {
            // The serialized owner is switching from gathered execution to a
            // fresh bulk cache. Retire only reproducible peer arenas before
            // even the initial KV/token owners ask the bank for capacity.
            retire_peer_graphs_();
        }
        tokens_ =
            AdaptivePrefillPinnedStorage::create(metadata_, bank_, permit(), size_t(prefix) * 4);
        std::memcpy(tokens_->data(), tokens, size_t(prefix) * 4);
        cache_live_ = true;
        const auto scoped_history = interval_receipt_
            ? interval_receipt_->interval_identity.history_ceiling : w_.admitted_history_ceiling;
        const int cache_context = scoped_history
            ? std::min(max_context_,int(scoped_history)) : max_context_;
        if (prefix>cache_context) throw std::runtime_error("bulk prefix exceeds admitted temporary cache history");
        if (!create_deepseek4_cache(backend_, w_, cache_context, cache_, maximum_chunk_rows_))
            throw std::runtime_error("adaptive staging cache allocation denied");
        cache_.prefill_mode = PrefillAttentionMode::Dense;
        if (resume.tokens) {
            if (!resume.cache || resume.tokens < 0 || resume.tokens >= prefix ||
                    (checkpoint && checkpoint <= resume.tokens) || images_.owner)
                throw std::invalid_argument("invalid bulk continuation boundary");
            if (!export_deepseek4_paged_slot(*resume.cache,resume.slot,resume.table,
                    resume.table_length,resume.tokens,cache_,error,true))
                throw std::runtime_error(error);
            position_ = resume.tokens;
        }
        request_hash_ = hash;
        if (checkpoint && (checkpoint < 6 || checkpoint > prefix - 6))
            throw std::invalid_argument("bulk checkpoint requires six rows on each side");
        checkpoint_ = checkpoint;
        if (capture) {
            const auto layout =
                paged_target_feature_layout(*capture, w_.n_layer, w_.n_embd, w_.n_hc, w_.n_swa);
            capture_plan_ = *capture;
            feature_columns_ = layout.columns;
            feature_owner_ = allocate_paged_feature_owner(backend_, metadata_, layout.window_bytes);
            feature_hc_ =
                allocate_paged_feature_owner(backend_, metadata_, layout.hc_scratch_bytes);
            begin_feature_endpoint(ds4_prefill_dependency_endpoint(prefix,request_end_,checkpoint,resume.tokens));
            // Short suffixes retain the overlapping committed feature tail.
            const int retained_end = std::min(resume.tokens,feature_first_+int(feature_rows_));
            const int retained = std::max(0,retained_end-feature_first_);
            if (retained) {
                const auto &old = resume.features;
                if (!old.owner || !old.data || old.columns!=feature_columns_ ||
                        old.first_position>feature_first_ ||
                        old.first_position+int64_t(old.rows)<retained_end)
                    throw std::runtime_error("bulk continuation lacks committed feature overlap");
                std::copy_n(old.data+size_t(feature_first_-old.first_position)*feature_columns_,
                    size_t(retained)*feature_columns_,static_cast<float *>(feature_owner_->data()));
                std::fill(feature_counts_.begin(),feature_counts_.end(),size_t(retained));
            }
        }
        causal_tail_ = !images_.owner && enabled("LUCE_DS41_CAUSAL_DECODER_TAIL");
        kv_only_enabled_ = enabled("LUCE_DS41_KV_ONLY_SOURCE_PREFIX");
        decoder_cut_ = -1;
        if (causal_tail_) {
            for (int il=0; il<w_.n_layer; ++il)
                decoder_cut_ = std::max(decoder_cut_, deepseek4_kv_source_layer(w_, il));
            if (w_.n_swa < 2 || decoder_cut_ < 0 || decoder_cut_+1 >= w_.n_layer)
                throw std::invalid_argument("unsupported staged causal dependency cone");
            for (int il=decoder_cut_+1; il<w_.n_layer; ++il)
                if (deepseek4_is_kv_source(w_, il) || w_.layers[size_t(il)].engram_q)
                    throw std::invalid_argument("staged causal cone has a late KV/Engram source");
        }
        prefix_ = prefix;
        if (!start_chunk(decoders, error)) {
            reset();
            return false;
        }
        return true;
    } catch (const std::exception &e) {
        error = e.what();
        reset();
        return false;
    }
}
bool AdaptivePrefillStager::start_chunk(bool decoders, std::string &error) {
    try {
        // A decoder arriving at a yield may change fairness, but cannot alter
        // the already proved chunk schedule of this interval.
        const bool schedule_decoders = interval_receipt_
            ? interval_receipt_->interval_identity.decoders_present : decoders;
        rows_ = ds41_stager_chunk_rows(position_, prefix_, checkpoint_, schedule_decoders,
                                      maximum_chunk_rows_);
        if (interval_receipt_) {
            const auto &chunks = interval_receipt_->chunks;
            const auto match = std::find_if(chunks.begin(),chunks.end(),[&](const auto &chunk) {
                return chunk.first == position_ && chunk.rows == rows_;
            });
            if (match == chunks.end())
                throw std::runtime_error("prefill interval chunk schedule mismatch");
        }
        if (images_.owner) {
            rows_ = vision::staged_prefill_chunk(images_.spans, position_, prefix_-position_, rows_, 6,
                                                maximum_chunk_rows_);
            if (rows_ < 6 || rows_ > maximum_chunk_rows_)
                throw std::runtime_error("image block exceeds admitted prefill row ceiling");
            if (!images_.ready(position_, rows_, error))
                throw std::runtime_error(error.empty()?"image rows not ready":error);
        }
        const auto layout = adaptive_prefill_chunk_layout(w_, rows_);
        stride_ = layout.journal_stride_words;
        const size_t embedding_bytes = layout.embedding_bytes;
        const size_t hc_bytes = layout.hc_bytes;
        const size_t journal_bytes = layout.journal_bytes;
        const size_t epoch_bytes = layout.epoch_bytes;
        const size_t range_bytes = layout.range_bytes;
        cpu_ = AdaptivePrefillPinnedStorage::create(metadata_, bank_, permit(),
                                                    layout.cpu_payload_bytes);
        auto *raw = static_cast<unsigned char *>(cpu_->data());
        embedding_ = reinterpret_cast<float *>(raw);
        auto *hc = reinterpret_cast<float *>(raw + embedding_bytes);
        cpu_journal_ = reinterpret_cast<uint64_t *>(raw + embedding_bytes + hc_bytes);
        cpu_epochs_ = reinterpret_cast<uint64_t *>(reinterpret_cast<unsigned char *>(cpu_journal_) +
                                                   journal_bytes);
        cpu_ranges_ = reinterpret_cast<uint64_t *>(reinterpret_cast<unsigned char *>(cpu_epochs_) + epoch_bytes);
        cpu_status_ = reinterpret_cast<int *>(reinterpret_cast<unsigned char *>(cpu_ranges_) + range_bytes);
        // Header memory is private pinned payload, not an untracked ggml arena.
        tensor_meta_ = AdaptivePrefillPinnedStorage::create(
            metadata_, bank_, permit(), layout.tensor_metadata_bytes);
        ctx_ = pinned_ggml_init({tensor_meta_->charged_bytes(), tensor_meta_->data(), true},
                                metadata_, tensor_meta_);
        if (!ctx_)
            throw std::bad_alloc();
        const auto tensors = define_adaptive_prefill_chunk_tensors(ctx_, w_, rows_, layout);
        residual_ = tensors.residual;
        journal_ = tensors.journal;
        epochs_ = tensors.epochs;
        ranges_ = tensors.ranges;
        status_ = tensors.status;
        std::copy(tensors.layer_journals.begin(), tensors.layer_journals.end(), layer_journals_);
        auto *initial_input = tensors.initial_input;
        auto *initial_residual = tensors.initial_residual;
        // All native physical allocations go through the SAME backend provider.
        buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, backend_);
        if (!buffer_)
            throw std::bad_alloc();
        if (!(images_.owner ? images_.embed(position_, rows_, embedding_, error) :
                w_.embedder.embed(static_cast<const int32_t *>(tokens_->data()) + position_, rows_, embedding_)))
            throw std::runtime_error("adaptive staged embedding failed");
        ggml_backend_tensor_set(initial_input, embedding_, 0, embedding_bytes);
        if (!ggml_backend_cuda_ds41_init_prefill_hc(backend_, initial_input, initial_residual))
            throw std::runtime_error("adaptive initial HC device repeat rejected");
        ggml_backend_synchronize(backend_);
        band_ = {};
        band_.phase_workspace=phase_workspace_;
        band_.device_initial_hc_valid = true;
        if (rows_ > maximum_chunk_rows_)
            throw std::runtime_error("stager selection exceeds admitted band ceiling");
        band_.selection_columns = rows_;
        band_.device_residual = residual_;
        band_.retire_peer_graphs = retire_peer_graphs_;
        band_.device_only_boundary = true;
        band_.pinned_hc_owner = cpu_;
        hc_pre_ = hc; hc_split_ = hc + size_t(rows_) * 4;
        band_.pinned_staggered_pre = hc;
        band_.pinned_staggered_pre_count = size_t(rows_) * 4;
        band_.pinned_hc_split = hc + size_t(rows_) * 4;
        band_.pinned_hc_split_count = size_t(rows_) * 24;
        band_.mandatory_bank = bank_;
        engram_before_ = cache_.engram_tokens;
        for (int row = 0; row < rows_; row++)
            hc[size_t(row) * 4] = 1.f;
        if (w_.engram_runtime) {
            const size_t key_floats = w_.engram_runtime->key_floats();
            if (!key_floats || key_floats > std::numeric_limits<size_t>::max() / size_t(rows_) / 4)
                throw std::bad_alloc();
            engram_keys_ = AdaptivePrefillPinnedStorage::create(metadata_, bank_, permit(),
                                                                size_t(rows_) * key_floats * 4);
            const int layers = w_.engram_runtime->n_layers(),
                      cols = w_.engram_runtime->hasher().cols();
            const size_t bytes = DeepSeek4EngramReadScratch::required_bytes(64, layers, cols);
            auto scratch_payload =
                AdaptivePrefillPinnedStorage::create(metadata_, bank_, permit(), bytes);
            engram_scratch_ = pinned_shared_owner<DeepSeek4EngramReadScratch>(
                metadata_, scratch_payload, scratch_payload->data(),
                scratch_payload->charged_bytes(), 64, layers, cols);
            start_engram_read(0);
        }
        layer_ = 0;
        return true;
    } catch (const std::exception &e) {
        error = e.what();
        return false;
    }
}
void AdaptivePrefillStager::begin_feature_endpoint(int endpoint) {
    if (!feature_owner_)
        return;
    const size_t next_rows = std::min(capture_plan_.window_rows, size_t(endpoint));
    const int next_first = endpoint - int(next_rows);
    size_t retained = 0;
    if (target_features().owner) {
        retained = retain_paged_feature_overlap(static_cast<float *>(feature_owner_->data()),
                                                feature_columns_, feature_first_, feature_rows_,
                                                next_first);
    }
    feature_rows_ = next_rows;
    feature_first_ = next_first;
    feature_counts_.assign(capture_plan_.layer_ids.size(), retained);
}
DeepSeek4PagedTargetFeatures AdaptivePrefillStager::target_features() const {
    if (!feature_owner_ || feature_counts_.empty() ||
        !std::all_of(feature_counts_.begin(), feature_counts_.end(),
                     [&](size_t n) { return n == feature_rows_; }))
        return {};
    return {feature_first_, feature_rows_, feature_columns_,
            static_cast<const float *>(feature_owner_->data()), feature_owner_};
}
DeepSeek4PagedTargetFeatures AdaptivePrefillStager::continuation_features() const {
    if(!complete_ || !feature_owner_)return {};
    const size_t rows=ds4_prefill_continuation_feature_rows(feature_counts_,feature_rows_);
    if(!rows)return {};
    return {feature_first_,rows,feature_columns_,
            static_cast<const float *>(feature_owner_->data()),feature_owner_};
}
DeepSeek4PagedTargetFeatureWindow AdaptivePrefillStager::take_completed_feature_window() {
    if (!complete_ || completion_scope()!=AdaptivePrefillCompletionScope::ReusablePrefix || !target_features().owner)
        return {};
    DeepSeek4PagedTargetFeatureWindow result{capture_plan_.window_rows, feature_columns_,
                                             static_cast<float *>(feature_owner_->data()),
                                             feature_owner_};
    feature_owner_.reset();
    return result;
}
void AdaptivePrefillStager::capture_layer_features(int layer, int first, int count, bool kv_only) {
    if (!feature_owner_)
        return;
    const auto found =
        std::find(capture_plan_.layer_ids.begin(), capture_plan_.layer_ids.end(), layer);
    if (found == capture_plan_.layer_ids.end())
        return;
    const int begin = std::max(position_, feature_first_);
    const int end = std::min(position_ + rows_, feature_first_ + int(feature_rows_));
    if (begin >= end)
        return;
    if (kv_only || begin < first || end > first + count)
        throw std::runtime_error("requested target feature tail was pruned from prefill");
    const size_t hc_width = size_t(w_.n_embd) * w_.n_hc;
    auto *hc = static_cast<float *>(feature_hc_->data());
    ggml_backend_tensor_get(residual_, hc, size_t(begin - position_) * hc_width * 4,
                            size_t(end - begin) * hc_width * 4);
    const size_t ci = size_t(found - capture_plan_.layer_ids.begin());
    auto *out = static_cast<float *>(feature_owner_->data()) +
                size_t(begin - feature_first_) * feature_columns_;
    write_paged_hc_features(out, feature_columns_, ci * size_t(w_.n_embd), hc, size_t(end - begin),
                            w_.n_embd, w_.n_hc);
    feature_counts_[ci] += size_t(end - begin);
}
void AdaptivePrefillStager::start_engram_read(int first_layer) {
    reader_.reset();
    reader_layer_ = -1;
    if (!w_.engram_runtime)
        return;
    for (int il = first_layer; il < w_.n_layer; il++) {
        const int index = w_.engram_runtime->layer_index(il);
        if (index < 0)
            continue;
        auto state = pinned_shared_owner<EngramReadState>(metadata_, w_.engram_runtime, tokens_,
                                                          engram_keys_, engram_before_, position_,
                                                          rows_, index, engram_scratch_, phase_workspace_);
        // No raw stager/backend/weight pointers escape to the worker. In
        // particular model teardown cannot invalidate a blocked table read.
        struct Start {
            std::shared_ptr<EngramReadState> state;
            std::shared_ptr<PinnedOwnerPool> metadata;
        };
        auto *resource = metadata_->resource();
        auto *start =
            new (resource->allocate(sizeof(Start), alignof(Start))) Start{state, metadata_};
        pthread_attr_t attributes;
        if (pthread_attr_init(&attributes) != 0) {
            start->~Start();
            resource->deallocate(start, sizeof(Start), alignof(Start));
            throw std::runtime_error("Engram thread attributes unavailable");
        }
        const bool configured =
            pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED) == 0 &&
            pthread_attr_setstacksize(&attributes, adaptive_prefill_reader_stack_size) == 0;
        pthread_t thread{};
        const int rc =
            configured
                ? pthread_create(
                      &thread, &attributes,
                      [](void *raw) -> void * {
                          auto *start = static_cast<Start *>(raw);
                          auto state = std::move(start->state);
                          auto metadata = std::move(start->metadata);
                          start->~Start();
                          metadata->resource()->deallocate(start, sizeof(Start), alignof(Start));
                          try {
                              // Independent positional reads/rings have no shared runtime lock.
                              // Bound background submissions and cancellation latency instead of
                              // queuing an entire 8192-token band ahead of foreground decode.
                              // This bounds application work; storage-device QoS is not implied.
                              constexpr int read_tokens = 64;
                              auto context = state->context;
                              const auto *tokens =
                                  static_cast<const int32_t *>(state->tokens->data()) +
                                  state->position;
                              auto *keys = static_cast<float *>(state->keys->data());
                              state->success = true;
                              for (int offset = 0; offset < state->rows; offset += read_tokens) {
                                  if (state->cancelled.load(std::memory_order_acquire)) {
                                      state->success = false;
                                      break;
                                  }
                                  const int count = std::min(read_tokens, state->rows - offset);
                                  if (!state->runtime->read_layer(
                                          context, tokens + offset, state->position + offset,
                                          size_t(count), state->index,
                                          keys + size_t(offset) * state->runtime->key_floats(),
                                          &state->error, state->scratch.get())) {
                                      state->success = false;
                                      break;
                                  }
                                  // Preserve the exact n-gram history at each sub-batch boundary.
                                  for (int t = 0; t < count; ++t)
                                      context.put(state->position + offset + t, tokens[offset + t]);
                              }
                          } catch (...) {
                              state->success = false;
                          }
                          state->complete.store(true, std::memory_order_release);
                          return nullptr;
                      },
                      start)
                : -1;
        pthread_attr_destroy(&attributes);
        if (rc != 0) {
            start->~Start();
            resource->deallocate(start, sizeof(Start), alignof(Start));
            throw std::runtime_error("Engram background reader could not start");
        }
        reader_ = std::move(state);
        reader_layer_ = il;
        return;
    }
}
void AdaptivePrefillStager::suspend_graphs_for_decode() {
    if (layer_prepared_ || cache_.layer_major_band || band_.preferred_version_lease)
        throw std::logic_error("cannot suspend an unfinished prefill layer");
    if (!cache_live_) return;
    ggml_backend_synchronize(backend_);
    // Do not release_cache_graphs(): it deletes the selection store required
    // by later layers in this same chunk. Retry retirement keeps that store.
    deepseek4_release_retry_scratch(cache_, nullptr);
}

AdaptivePrefillStager::Progress AdaptivePrefillStager::step(bool decoders, std::string &error) {
    if (layer_prepared_) throw std::logic_error("serial step cannot consume a cohort boundary");
    return step_impl(decoders, error, nullptr);
}
AdaptivePrefillStager::Progress AdaptivePrefillStager::step_impl(bool decoders, std::string &error,
        AdaptivePrefillLayerBoundary *boundary, std::shared_ptr<const void> version_lease, uint64_t epoch,
        DeepSeek4StepTelemetry *telemetry, bool *kv_only_observed) {
    luce::deepseek4::SelectedIdCaptureEndpointScope capture_endpoint(prefix_);
#if !defined(LUCE_BACKEND_HIP)
    error = "adaptive stager requires HIP";
    return Progress::Failed;
#else
    try {
        if(checkpoint_ready_){
            checkpoint_ready_=false;
            begin_feature_endpoint(request_end_);
            // A checkpoint yielded to decoders before allocating this chunk.
            // Reclaim their optional graphs before taking new transport owners.
            if (decoders && retire_peer_graphs_) retire_peer_graphs_();
            if(!start_chunk(decoders,error))return Progress::Failed;
        }
        if (!cache_live_ || complete_ || !cpu_)
            throw std::logic_error("adaptive stager has no active chunk");
        auto runtime = w_.adaptive_runtime;
        if (!runtime)
            throw std::logic_error("adaptive registry missing");
        if (w_.engram_runtime && w_.engram_runtime->layer_index(layer_) >= 0) {
            if (!reader_ || reader_layer_ != layer_)
                throw std::logic_error("missing immutable Engram read state");
            if (!reader_->complete.load(std::memory_order_acquire))
                return Progress::Yielded;
            if (!reader_->success)
                throw std::runtime_error(reader_->error.empty() ? "asynchronous Engram read failed"
                                                                : reader_->error);
            band_.pinned_engram_keys = {static_cast<const float *>(engram_keys_->data()),
                                        size_t(rows_) * w_.engram_runtime->key_floats(),
                                        reader_->index};
            band_.pinned_engram_owner = engram_keys_;
        }

        const int endpoint = ds4_prefill_dependency_endpoint(prefix_,request_end_,checkpoint_,position_);
        const auto cone = ds4_prefill_layer_rows(endpoint, w_.n_layer, layer_,
                                                decoder_cut_, w_.n_swa, causal_tail_);
        const auto slice = ds4_prefill_bulk_suffix_slice(position_, rows_, cone.first);
        const int offset = slice.first - position_;
        const bool kv_only = causal_tail_ && layer_ == decoder_cut_ &&
            w_.compress_ratios[size_t(layer_)] == 1 && !w_.layers[size_t(layer_)].engram_q &&
            kv_only_enabled_ &&
            ds4_prefill_kv_only_band(layer_, decoder_cut_, position_, rows_, cone);
        if (kv_only_observed) *kv_only_observed = kv_only;
        const int executed_rows = kv_only ? 0 : slice.count;
        // Decoder graphs can regrow after every layer-sized yield. This
        // boundary precedes ALL compute phases (including HC/Engram), rather
        // than depending on the later attention-only allocation retry. Do not
        // evict on an asynchronous-I/O-only yield above or a pruned layer.
        // The serialized engine may pass decoders=false to this bounded
        // prefill slice while retaining live decoder slots between slices.
        // Notify actual GPU entry after asynchronous-read readiness, rather
        // than inferring physical ownership from the chunk-sizing hint.
        if (slice.count && retire_peer_graphs_) retire_peer_graphs_();
        auto stream = static_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_));
        if (!version_lease) runtime->prepare_model_admission(stream);
        auto snapshot = version_lease ? luce::deepseek4::AdaptiveMixedRegistry::PrefillLayerSnapshot{version_lease,epoch}
                                      : serving_profile_==ServingProfile::full
                                        ?runtime->active_prefill_layer_snapshot(layer_,stream)
                                        :runtime->profiled_prefill_layer_snapshot(layer_,stream);
        auto *counts = cpu_journal_ + size_t(layer_) * stride_;
        std::memset(counts, 0, stride_ * 8);
        auto *tail = reinterpret_cast<ds41_sample_tail *>(counts + 2 * w_.n_expert);
        tail->magic = DS41_SAMPLE_MAGIC;
        tail->enabled = 1;
        tail->request_hash = request_hash_;
        tail->base_position = uint64_t(kv_only ? position_ : slice.first);
        tail->epoch = snapshot.epoch;
        tail->cadence = 32;
        ggml_backend_tensor_set(layer_journals_[layer_], counts, 0, stride_ * 8);
        cpu_ranges_[2*layer_] = tail->base_position;
        cpu_ranges_[2*layer_+1] = serving_profile_==ServingProfile::full?uint64_t(executed_rows):0;
        ggml_backend_tensor_set(ranges_, cpu_ranges_ + 2*layer_, size_t(layer_)*16, 16);
        cpu_epochs_[layer_] = snapshot.epoch;
        ggml_backend_tensor_set(epochs_, cpu_epochs_ + layer_, size_t(layer_) * 8, 8);
        band_.tentative_layer_journal = layer_journals_[layer_];
        band_.serving_profile=serving_profile_;
        band_.preferred_version_lease = snapshot.lease;
        band_.interval_receipt=interval_receipt_;
        band_.route_histogram_request_hash=request_hash_;
        band_.route_histogram_quantum_position=uint64_t(position_);
        band_.tentative_epoch = snapshot.epoch;
        band_.tentative_epoch_valid = true;
        cache_.engram_tokens = engram_before_;
        layer_written_ = false;
        std::vector<float> unused; // Device-only slices must never allocate this payload.
        bool ok = true;
        if (slice.count) {
            band_.device_output_written = &layer_written_;
            if (!ds41_stager_selection_slice_valid(band_.selection_columns,
                    maximum_chunk_rows_, offset, slice.count))
                throw std::runtime_error("stager selection slice exceeds admitted band");
            band_.selection_first = offset;
            band_.pinned_staggered_pre = hc_pre_ + size_t(offset)*4;
            band_.pinned_staggered_pre_count = size_t(slice.count)*4;
            band_.pinned_hc_split = hc_split_;
            band_.pinned_hc_split_count = size_t(rows_)*24;
            band_.kv_only_prefix = kv_only;
            cache_.layer_major_band = &band_;
            struct FloorRestore {
                int &floor; int old;
                ~FloorRestore() { floor = old; }
            } floor{cache_.layers[size_t(layer_)].swa_floor,
                    cache_.layers[size_t(layer_)].swa_floor};
            if (cone.first) floor.floor = cone.first;
            if (boundary && !kv_only) {
                boundary->request_hash = request_hash_;
                boundary->serving_profile=serving_profile_;
                boundary->layer = layer_;
                boundary->position = slice.first;
                boundary->rows = slice.count;
                boundary->journal = layer_journals_[layer_];
                boundary->version_lease = snapshot.lease;
                ok = deepseek4_prepare_adaptive_prefill_layer(backend_, device_, w_, cache_,
                    layer_ ? nullptr : embedding_ + size_t(offset)*w_.n_embd,
                    static_cast<const int32_t *>(tokens_->data()) + slice.first, *boundary, telemetry);
            } else {
                ok = deepseek4_step_layer_range(
                    backend_, device_, w_, cache_, unused,
                    layer_ ? nullptr : embedding_ + size_t(offset)*w_.n_embd,
                    slice.count, slice.first, layer_, layer_ + 1, nullptr,
                    static_cast<const int32_t *>(tokens_->data()) + slice.first, telemetry,
                    true, nullptr, nullptr, nullptr, nullptr, images_.spans);
            }
            ggml_backend_synchronize(backend_);
            if (boundary && ok)
                deepseek4_retire_adaptive_prefill_layer_graphs(backend_, w_, cache_, kv_only ? nullptr : boundary);
            if (!(boundary && !kv_only && ok)) {
                cache_.layer_major_band = nullptr;
                band_.device_output_written = nullptr;
                band_.kv_only_prefix = false;
            }
        }
        if (boundary && !kv_only && slice.count && ok) {
            layer_prepared_ = true;
            layer_finished_ = false;
            prepared_first_ = slice.first;
            prepared_rows_ = slice.count;
            prepared_kv_only_ = kv_only;
            return Progress::Yielded;
        }
        band_.preferred_version_lease.reset();
        if (!ok || (slice.count && !kv_only && !layer_written_) || !unused.empty())
            throw std::runtime_error(
                "adaptive prefill layer did not preserve device-only canonical state");
        return advance_layer(decoders, slice.first, slice.count, kv_only, error);
    } catch (const std::exception &e) {
        error = e.what();
        ggml_backend_synchronize(backend_);
        cache_.layer_major_band = nullptr;
        band_.device_output_written = nullptr;
        band_.preferred_version_lease.reset();
        return Progress::Failed;
    }
#endif
}

AdaptivePrefillStager::Progress AdaptivePrefillStager::advance_layer(bool decoders,
        int first, int count, bool kv_only, std::string &error) {
#if !defined(LUCE_BACKEND_HIP)
    throw std::logic_error("adaptive stager requires HIP");
#else
    auto runtime = w_.adaptive_runtime;
    auto stream = static_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_));
        capture_layer_features(layer_, first, count, kv_only);
        if (reader_layer_ == layer_) {
            // The previous apply's GPU fence completed; the one physical key
            // buffer can now be reused by the next background layer reader.
            band_.pinned_engram_keys = {};
            band_.pinned_engram_owner.reset();
            start_engram_read(layer_ + 1);
        }
        if (++layer_ < w_.n_layer)
            return Progress::Yielded;
        if (!runtime->commit_prefill_chunk(
                stream, rows_, [&](void *global, size_t stride, int experts, int layers) {
                    return ggml_backend_cuda_ds41_commit_prefill_ranges(
                        backend_, global, journal_->data, stride, experts, layers, rows_,
                        epochs_->data, ranges_->data, status_->data, cpu_status_);
                },serving_profile_))
            throw std::runtime_error("adaptive prefill chunk provenance validation rejected");
        cache_.engram_tokens = engram_before_;
        for (int t = std::max(0, rows_ - DeepSeek4EngramTokens::kSize); t < rows_; ++t)
            cache_.engram_tokens.put(position_ + t,
                                     static_cast<const int32_t *>(tokens_->data())[position_ + t]);
        position_ += rows_;
        if (feature_owner_ && (position_ == request_end_ || position_ == checkpoint_) &&
            !target_features().owner)
            throw std::runtime_error("prefill target feature tail is incomplete");
        if(feature_owner_ && position_==prefix_ && request_end_>prefix_){
            const size_t expected=size_t(std::max(0,std::min(position_,feature_first_+int(feature_rows_))-feature_first_));
            if(ds4_prefill_continuation_feature_rows(feature_counts_,feature_rows_)!=expected)
                throw std::runtime_error("prefill continuation feature prefix is incomplete");
        }
        release_chunk();
        if (position_ == prefix_) {
            complete_ = true;
            return Progress::Complete;
        }
        if(position_==checkpoint_){checkpoint_ready_=true;return Progress::Checkpoint;}
        if (!start_chunk(decoders, error))
            return Progress::Failed;
        return Progress::Yielded;
#endif
}
bool AdaptivePrefillStager::finish_cohort_layer(AdaptivePrefillLayerBoundary &boundary,
        ggml_tensor *output, ggml_tensor *completion, std::string &error) {
    try {
        if (!layer_prepared_ || layer_finished_)
            throw std::logic_error("no unjoined cohort layer");
        if (!deepseek4_finish_adaptive_prefill_layer(backend_, w_, cache_, boundary, output, completion) ||
            !layer_written_)
            throw std::runtime_error("cohort HC post did not publish canonical residual");
        deepseek4_retire_adaptive_prefill_layer_graphs(backend_, w_, cache_, &boundary);
        layer_finished_ = true;
        return true;
    } catch (const std::exception &e) { error=e.what(); return false; }
}
AdaptivePrefillStager::Progress AdaptivePrefillStager::advance_finished_layer(
        bool decoders, std::string &error) {
    try {
        if (!layer_prepared_ || !layer_finished_)
            throw std::logic_error("cohort cannot advance before every HC join fences");
        cache_.layer_major_band = nullptr;
        band_.device_output_written = nullptr;
        band_.preferred_version_lease.reset();
        layer_prepared_ = layer_finished_ = false;
        return advance_layer(decoders, prepared_first_, prepared_rows_, prepared_kv_only_, error);
    } catch (const std::exception &e) { error=e.what(); return Progress::Failed; }
}

struct AdaptivePrefillCohortCoordinator::Impl {
    std::shared_ptr<PinnedOwnerPool> metadata;
    std::shared_ptr<MandatoryWorkspaceBank> bank;
    ggml_backend_t backend;
    int device;
    const DeepSeek4Weights &weights;
    std::function<void()> retire_peers;
    std::shared_ptr<AdaptivePrefillGeneration> generation;
    std::shared_ptr<AdaptivePrefillPhaseWorkspace> phase_workspace;
    std::array<std::shared_ptr<AdaptivePrefillStager>,4> members;
    std::array<AdaptivePrefillCohortRequest,4> requests{};
    std::array<bool,4> cancelled{};
    PrefillCohortWallTiming timing;
    struct PrepareTiming {
        DeepSeek4StepTelemetry nested{};
        uint64_t calls=0, rows=0, full_calls=0, clipped_calls=0, failed_calls=0, outer_ns=0;
    };
    // 0: normal boundary, 1: KV-only execution, 2: no graph executed/yielded.
    std::array<PrepareTiming,3> prepare_timing{};
    int member_rows=0;
    size_t member_count=0;
    PrefillPhaseCache preflight_cache;
    size_t preflight_peak=0;
    bool preflight_cached=false;
    struct BoundaryOwner {
        std::shared_ptr<AdaptivePrefillGeneration> generation;
        ggml_backend_t backend = nullptr;
        ggml_context *ctx = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        AdaptivePrefillCohortBoundaryTensors tensors;
        std::array<std::shared_ptr<AdaptivePrefillStager>,4> members;
        ~BoundaryOwner() {
            if (backend) ggml_backend_synchronize(backend);
            if (buffer) ggml_backend_buffer_free(buffer);
            if (ctx) quality_ggml_free(ctx);
        }
    };
    std::shared_ptr<BoundaryOwner> boundary;
    Impl(std::shared_ptr<PinnedOwnerPool> m, std::shared_ptr<MandatoryWorkspaceBank> b,
         ggml_backend_t h,int d,const DeepSeek4Weights &w,std::function<void()> retire)
        : metadata(std::move(m)),bank(std::move(b)),backend(h),device(d),weights(w),retire_peers(std::move(retire)) {}
};
AdaptivePrefillCohortCoordinator::AdaptivePrefillCohortCoordinator(
        std::shared_ptr<PinnedOwnerPool> metadata, std::shared_ptr<MandatoryWorkspaceBank> bank,
        ggml_backend_t backend,int device,const DeepSeek4Weights &w,std::function<void()> retire) {
    impl_=pinned_shared_owner<Impl>(metadata,metadata,std::move(bank),backend,device,w,std::move(retire));
}
AdaptivePrefillCohortCoordinator::~AdaptivePrefillCohortCoordinator(){reset();}
bool AdaptivePrefillCohortCoordinator::eligible(const AdaptivePrefillCohortRequest *r,size_t count) const {
    return impl_->weights.adaptive_runtime && adaptive_prefill_cohort_eligible(impl_->weights,r,count);
}
int AdaptivePrefillCohortCoordinator::select_preflight_rows(
        const AdaptivePrefillCohortRequest *requests,size_t count,
        const DeepSeek4PagedTargetCapturePlan *capture) {
    auto &p=*impl_;p.preflight_cached=false;
    if(!prefill_canonical_phase_policy() || !p.weights.admitted_prefill_cohort_packed_arena_bytes ||
        p.weights.admitted_prefill_cohort_packed_arena_bytes>p.weights.admitted_prefill_cohort_phase_arena_bytes)return 0;
    // One bounded, exact key; payload contents and slot/request identities do
    // not change allocation. Model tensor layouts and every policy variable
    // DO. Oversized signatures disable caching, never the preflight itself.
    std::string key;bool cacheable=true;
    try{key.reserve(prefill_phase_key_limit);}
    catch(const std::bad_alloc&){cacheable=false;}
    if(key.capacity()>prefill_phase_key_limit){std::string().swap(key);cacheable=false;}
    auto append=[&](const void *data,size_t n){
        if(!cacheable)return;
        if(n>prefill_phase_key_limit-key.size()){cacheable=false;key.clear();return;}
        key.append(static_cast<const char*>(data),n);
    };
    auto scalar=[&](auto value){append(&value,sizeof(value));};
    append(&p.weights,sizeof(p.weights));
    if(capture){scalar(capture->window_rows);scalar(capture->layer_ids.size());
        append(capture->layer_ids.data(),capture->layer_ids.size()*sizeof(int));}
    scalar(count);scalar(requests[0].prefix);scalar(requests[0].checkpoint);
    scalar(p.weights.admitted_prefill_cohort_member_rows);
    scalar(p.weights.admitted_prefill_cohort_phase_arena_bytes);
    scalar(p.weights.n_layer);scalar(p.weights.n_swa);scalar(p.weights.n_hc);
    scalar(p.weights.n_hash_layer);scalar(p.weights.candidate_source_layer);
    scalar(p.weights.candidate_topk_blocks);scalar(p.weights.candidate_block_size);
    for(const auto &layer:p.weights.layers)append(&layer,sizeof(layer));
    scalar(p.weights.compress_ratios.size());append(p.weights.compress_ratios.data(),p.weights.compress_ratios.size()*sizeof(uint32_t));
    for(const auto *values:{&p.weights.kv_src,&p.weights.idx_src,
            &p.weights.kv_source_layer_ids,&p.weights.index_source_layer_ids,&p.weights.engram.layer_ids}){
        scalar(values->size());append(values->data(),values->size()*sizeof(int));
    }
    append(p.weights.kv_source_flags.data(),p.weights.kv_source_flags.size());
    append(p.weights.index_source_flags.data(),p.weights.index_source_flags.size());
    for(auto *ctx:{p.weights.ctx,p.weights.routing_ctx,p.weights.adaptive_ctx}){
        scalar(ctx);
        if(ctx)for(auto*t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t)){
            scalar(t);scalar(t->type);scalar(t->op);scalar(t->flags);
            append(t->ne,sizeof(t->ne));append(t->nb,sizeof(t->nb));
            scalar(t->view_src);scalar(t->view_offs);append(t->op_params,sizeof(t->op_params));
        }
    }
    std::array<std::string_view,256> policy{};size_t policies=0;
    for(char **e=::environ;e&&*e;++e)if(!std::strncmp(*e,"LUCE_",5)||!std::strncmp(*e,"GGML_",5)){
        if(policies==policy.size()){cacheable=false;key.clear();break;}
        policy[policies++]=*e;
    }
    std::sort(policy.begin(),policy.begin()+policies);
    for(size_t i=0;i<policies;++i){const auto v=policy[i];scalar(v.size());append(v.data(),v.size());}
    PrefillPhaseSelection cached;
    if(p.preflight_cache.lookup(key,cacheable,cached)){
        p.preflight_cached=true;p.preflight_peak=cached.peak;return cached.rows;
    }
    const auto selection=select_prefill_phase_rows(int(p.weights.admitted_prefill_cohort_member_rows),
            p.weights.admitted_prefill_cohort_phase_arena_bytes,[&](int rows){
        DeepSeek4PrefillOwnerRequest request;
        request.max_context=131072;request.prefix_tokens=requests[0].prefix;
        // Endpoint checkpoints describe capture eligibility; cohort members execute
        // from zero without an intermediate yield (see begin_in_generation below).
        request.checkpoint=0;request.maximum_chunk_rows=rows;
        request.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
        request.retain_diagnostics=false;
        if(capture)request.capture=*capture;
        return deepseek4_size_prefill_owners(p.weights,
            ggml_backend_get_default_buffer_type(p.backend),request).peak_shared_phase_arena_bytes;
    });
    const int selected=selection.rows;p.preflight_peak=selection.peak;
    p.preflight_cache.store(std::move(key),cacheable,selection);
    return selected;
}
bool AdaptivePrefillCohortCoordinator::begin(const AdaptivePrefillCohortRequest *requests,size_t count,
        std::string &error,const DeepSeek4PagedTargetCapturePlan *capture,bool *declined) {
    if(declined)*declined=false;
    if(active() || !eligible(requests,count)){error="prefill cohort is not admitted or has unsupported members";return false;}
    auto &p=*impl_;
    // This must precede ANY cohort cache/payload allocation. The same bank's
    // generation guard excludes ordinary full-capacity staging and stale IO.
    if(!p.bank->ready_for_staging() || p.bank->snapshot().stager_generation){error=p.bank->staging_block_reason();return false;}
    const char *timing_env=std::getenv("LUCE_DS4_TIMING");
    const bool timing_enabled=timing_env && *timing_env && std::strcmp(timing_env,"0")!=0;
    p.timing.start(timing_enabled,uint32_t(count),timing_enabled?PrefillCohortWallTiming::now():0);
    p.prepare_timing={};
    const PrefillCohortWallTiming::OperationScope timing_operation(p.timing);
    try {
        p.member_rows=int(p.weights.admitted_prefill_cohort_member_rows);
        auto permit=p.bank->try_begin_stager();
        if(!permit)throw std::runtime_error("another prefill generation owns physical payloads");
        p.generation=pinned_shared_owner<AdaptivePrefillGeneration>(p.metadata,p.bank,std::move(permit));
        if(p.retire_peers)p.retire_peers();
        if(p.weights.admitted_prefill_cohort_phase_arena_bytes) {
            ScopedPinnedGgmlEnvironment environment(p.backend,p.metadata);
            const auto started=std::chrono::steady_clock::now();
            try{p.member_rows=select_preflight_rows(requests,count,capture);}
            catch(const std::exception &e){
                // A proof failure is an unqualified optimized request, never
                // a serving failure. No cohort payload/GPU write exists yet.
                std::fprintf(stderr,"[ds41-prefill-preflight] fallback=ordinary512 reason=%s\n",e.what());
                reset();if(declined)*declined=true;error.clear();return false;
            }
            std::fprintf(stderr,"[ds41-prefill-preflight] members=%zu prefix=%d selected_rows=%d cap=%llu cache_hit=%d cpu_ms=%.3f\n",
                count,requests[0].prefix,p.member_rows,(unsigned long long)p.weights.admitted_prefill_cohort_phase_arena_bytes,
                int(p.preflight_cached),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count());
            if(!p.member_rows){reset();if(declined)*declined=true;error.clear();return false;}
        }
        p.phase_workspace=deepseek4_create_prefill_phase_workspace(p.backend,p.weights,p.bank,p.generation,p.preflight_peak);
        p.requests={};p.member_count=count;p.cancelled.fill(true);
        std::fill_n(p.cancelled.begin(),count,false);
        std::copy_n(requests,count,p.requests.begin());
        for(size_t i=0;i<count;++i) {
            p.members[i]=AdaptivePrefillStager::create(p.metadata,p.bank,p.backend,p.device,p.weights,131072);
            if(!p.members[i]->begin_in_generation(requests[i].request_hash,requests[i].tokens,
                    requests[i].prefix,false,error,0,capture,p.generation,p.phase_workspace,p.member_rows,
                    {},{},requests[i].serving_profile))
                throw std::runtime_error(error);
            p.requests[i].tokens=nullptr;
        }
        ScopedPinnedGgmlEnvironment environment(p.backend,p.metadata);
        p.boundary=pinned_shared_owner<Impl::BoundaryOwner>(p.metadata);
        p.boundary->generation=p.generation;p.boundary->backend=p.backend;
        p.boundary->members=p.members;
        p.boundary->ctx=quality_ggml_init({adaptive_prefill_cohort_boundary_metadata_bytes(p.weights.n_hash_layer>0),nullptr,true});
        if(!p.boundary->ctx)throw std::bad_alloc();
        const int rows[4]={p.member_rows,p.member_rows,p.member_rows,p.member_rows};
        p.boundary->tensors=define_adaptive_prefill_cohort_boundary(p.boundary->ctx,p.weights,rows,int(count));
        p.boundary->buffer=ggml_backend_alloc_ctx_tensors(p.boundary->ctx,p.backend);
        if(!p.boundary->buffer)throw std::bad_alloc();
        return true;
    } catch(const std::exception &e){error=e.what();reset();return false;}
}
AdaptivePrefillStager::Progress AdaptivePrefillCohortCoordinator::step(std::string &error) {
#if !defined(LUCE_BACKEND_HIP)
    error="prefill cohort requires HIP";return AdaptivePrefillStager::Progress::Failed;
#else
    using Progress=AdaptivePrefillStager::Progress;
    auto &p=*impl_;
    if(p.timing.live)p.timing.start_step(PrefillCohortWallTiming::now());
    const PrefillCohortWallTiming::OperationScope timing_operation(p.timing);
    try {
        if(!p.generation)throw std::logic_error("prefill cohort has no generation");
        int layer=-1, position=-1, rows=-1, effective_rows=-1;
        bool unfinished=false;
        for(size_t i=0;i<4;++i)if(p.members[i]&&!p.cancelled[i]&&!p.members[i]->complete_) {
            auto &m=*p.members[i];unfinished=true;
            if(layer<0){layer=m.layer_;position=m.position_;rows=m.rows_;}
            if(m.layer_!=layer || m.position_!=position || m.rows_!=rows || rows<6 || rows>p.member_rows || m.maximum_chunk_rows_!=p.member_rows)
                throw std::logic_error("prefill cohort members left the admitted uniform band family");
            const int endpoint=ds4_prefill_dependency_endpoint(m.prefix_,m.request_end_,m.checkpoint_,m.position_);
            const auto cone=ds4_prefill_layer_rows(endpoint,p.weights.n_layer,layer,m.decoder_cut_,p.weights.n_swa,m.causal_tail_);
            const auto slice=ds4_prefill_bulk_suffix_slice(m.position_,m.rows_,cone.first);
            if(effective_rows<0)effective_rows=slice.count;
            if(slice.count!=effective_rows || (slice.count && (slice.count<6 || slice.count>p.member_rows)))
                throw std::logic_error("prefill cohort members left the admitted uniform FFN family");
            if(m.reader_ && m.reader_layer_==layer && !m.reader_->complete.load(std::memory_order_acquire)) {
                if(p.timing.live)++p.timing.not_ready_yields;
                const DeepSeek4RoctxRange wait("ds4.cohort.engram_not_ready",
                    {InferencePhase::Batched,rows,layer,layer+1,p.device,int(i),-1,position});
                return Progress::Yielded;
            }
        }
        if(!unfinished){p.timing.complete=true;return Progress::Complete;}
        const DeepSeek4RoctxMetadata phase_metadata{
            InferencePhase::Batched,rows,layer,layer+1,p.device,-1,-1,position};
        const DeepSeek4RoctxRange layer_scope("ds4.cohort.layer",phase_metadata);
        // All asynchronous inputs are ready before the common layer snapshot;
        // no owner yield or ready-version publication occurs inside this phase.
        ScopedPinnedGgmlEnvironment environment(p.backend,p.metadata);
        auto stream=static_cast<hipStream_t>(ggml_backend_cuda_get_stream(p.backend));
        p.weights.adaptive_runtime->prepare_model_admission(stream);
        bool profiles=false;
        for(size_t i=0;i<4;++i)if(p.members[i]&&!p.cancelled[i]&&!p.members[i]->complete_)
            profiles |= p.members[i]->serving_profile_!=ServingProfile::full;
        auto snapshot=profiles
            ?p.weights.adaptive_runtime->profiled_prefill_layer_snapshot(layer,stream)
            :p.weights.adaptive_runtime->active_prefill_layer_snapshot(layer,stream);
        struct Graph {
            ggml_backend_t backend=nullptr;
            ggml_context *ctx=nullptr;
            ggml_gallocr_t alloc=nullptr;
            std::shared_ptr<AdaptivePrefillPhaseWorkspace> phase_workspace;
            void retire() {
                if(ctx && backend)ggml_backend_cuda_graph_invalidate_range(backend,
                    ggml_get_mem_buffer(ctx),ggml_get_mem_size(ctx));
                if(backend)ggml_backend_synchronize(backend);
                if(alloc&&!phase_workspace)ggml_gallocr_free(alloc);
                alloc=nullptr;
                if(ctx)quality_ggml_free(ctx);
                ctx=nullptr;
                if(phase_workspace)deepseek4_end_packed_prefill_phase(phase_workspace);
                phase_workspace.reset();
            }
            ~Graph(){retire();}
        } graph;
        graph.backend=p.backend;
        // Shared with the actual packed producer's metadata receipt.
        graph.ctx=quality_ggml_init({adaptive_prefill_packed_metadata_bytes,nullptr,true});if(!graph.ctx)throw std::bad_alloc();
        auto *gf=ggml_new_graph_custom(graph.ctx,adaptive_prefill_packed_graph_nodes,false);
        std::array<std::optional<AdaptivePrefillLayerBoundary>,4> boundaries;
        std::array<PackedPrefillFfnSegment,4> segments;
        std::array<size_t,4> packed_members{};size_t count=0;
        bool all_done=true;
        for(size_t i=0;i<4;++i)if(p.members[i]&&!p.cancelled[i]&&!p.members[i]->complete_) {
            auto &m=*p.members[i];
            const int endpoint=ds4_prefill_dependency_endpoint(m.prefix_,m.request_end_,m.checkpoint_,m.position_);
            const auto cone=ds4_prefill_layer_rows(endpoint,p.weights.n_layer,layer,m.decoder_cut_,p.weights.n_swa,m.causal_tail_);
            const auto slice=ds4_prefill_bulk_suffix_slice(m.position_,m.rows_,cone.first);
            // The admitted packed family is 6..member_rows. Production cone
            // boundaries are 64-aligned; reject any future policy escaping it
            // before preparing a member, rather than widening the producer.
            if(slice.count && (slice.count<6 || slice.count>p.member_rows))
                throw std::logic_error("prefill cohort slice is outside the admitted packed family");
            auto &b=boundaries[i].emplace();
            if(slice.count) {
                b.collapsed=ggml_view_2d(graph.ctx,p.boundary->tensors.member_collapsed[i],5120,slice.count,
                    p.boundary->tensors.collapsed->nb[1],0);
                b.split=ggml_view_2d(graph.ctx,p.boundary->tensors.member_split[i],24,slice.count,
                    p.boundary->tensors.split->nb[1],0);
                b.residual_hc=ggml_view_2d(graph.ctx,m.residual_,20480,slice.count,m.residual_->nb[1],
                    size_t(slice.first-m.position_)*m.residual_->nb[1]);
                for(auto *view:{b.collapsed,b.split,b.residual_hc})
                    if(ggml_backend_view_init(view)!=GGML_STATUS_SUCCESS)
                        throw std::runtime_error("cohort boundary view initialization failed");
                b.owner=p.boundary;
            }
            Progress progress;
            std::optional<DeepSeek4StepTelemetry> prepare_nested;
            if(p.timing.live)prepare_nested.emplace();
            bool prepare_kv_only=false;
            const uint64_t prepare_started=p.timing.live?PrefillCohortWallTiming::now():0;
            {
                auto member_metadata=phase_metadata;member_metadata.expert=int(i);
                const DeepSeek4RoctxRange prepare("ds4.cohort.prepare_member",member_metadata);
                const PrefillCohortWallTiming::PhaseScope timing_phase(p.timing,PrefillCohortWallTiming::Prepare);
                progress=m.step_impl(false,error,&b,snapshot.lease,snapshot.epoch,
                    prepare_nested?&*prepare_nested:nullptr,p.timing.live?&prepare_kv_only:nullptr);
            }
            if(p.timing.live) {
                auto &pt=p.prepare_timing[prepare_nested->total_us?(prepare_kv_only?1:0):2];
                ++pt.calls;pt.rows+=uint64_t(slice.count);
                pt.full_calls+=slice.count==p.member_rows;
                pt.clipped_calls+=slice.count>0 && slice.count<p.member_rows;
                pt.failed_calls+=progress==Progress::Failed;
                pt.outer_ns+=PrefillCohortWallTiming::now()-prepare_started;
                add_deepseek4_step_telemetry(pt.nested,*prepare_nested);
            }
            if(progress==Progress::Failed)throw std::runtime_error(error);
            if(b.state==AdaptivePrefillLayerBoundary::State::Prepared) {
                if(p.timing.live)p.timing.prepared_rows+=uint64_t(b.rows);
                packed_members[count]=i;segments[count++]=b.segment();
            }
            all_done &= m.complete_;
        }
        if(count) {
            if(p.timing.live)for(size_t i=0;i<count;++i)p.timing.packed_rows+=uint64_t(segments[i].input->ne[1]);
            PackedPrefillFfnGraph packed;
            {
            const DeepSeek4RoctxRange build("ds4.cohort.packed_build",phase_metadata);
            const PrefillCohortWallTiming::PhaseScope timing_phase(p.timing,PrefillCohortWallTiming::Build);
            packed=deepseek4_define_packed_prefill_ffn(graph.ctx,gf,p.weights,layer,
                segments.data(),count,snapshot.lease);
            }
            PrefillRosterSnapshot roster_snapshot;
            roster_snapshot.prepare(packed.producer,count,layer,position,snapshot.epoch,snapshot.lease);
            {
            const DeepSeek4RoctxRange allocate("ds4.cohort.packed_allocate",phase_metadata);
            const PrefillCohortWallTiming::PhaseScope timing_phase(p.timing,PrefillCohortWallTiming::Allocate);
            graph.phase_workspace=p.phase_workspace;
            graph.alloc=deepseek4_begin_packed_prefill_phase(p.phase_workspace);
            if(!graph.alloc || !ggml_gallocr_alloc_graph(graph.alloc,gf))throw std::bad_alloc();
            deepseek4_validate_prefill_phase_allocation(p.phase_workspace,graph.alloc);
            }
            {
            const DeepSeek4RoctxRange compute("ds4.cohort.packed_compute",phase_metadata);
            const PrefillCohortWallTiming::PhaseScope timing_phase(p.timing,PrefillCohortWallTiming::Compute);
            if(ggml_backend_graph_compute(p.backend,gf)!=GGML_STATUS_SUCCESS)
                throw std::runtime_error("packed prefill FFN compute failed");
            ggml_backend_synchronize(p.backend);
            }
            size_t first_route_row=0;
            for(size_t member=0;member<count;++member) {
                const auto &segment=segments[member];
                auto *ids=packed.producer->src[1];
                const size_t selected=first_route_row+segment.first_position%uint64_t(segment.input->ne[1]);
                offer_fast_expert_sample(segment.serving_profile,p.weights.n_expert,int(ids->ne[1]),int(ids->ne[0]),selected,
                    [&](size_t row,int32_t *out,size_t routes){ggml_backend_tensor_get(ids,out,row*ids->nb[1],routes*sizeof(int32_t));},
                    [&](int expert){p.weights.adaptive_runtime->request_fast_expert(layer,expert);});
                first_route_row+=size_t(segment.input->ne[1]);
            }
            roster_snapshot.finish();
            std::array<PrefillHistogramMember,4> histogram_members{};
            for(size_t i=0;i<count;++i) histogram_members[i]={int(packed_members[i]),segments[i].first_position,int(segments[i].input->ne[1])};
            dump_prefill_route_histogram(gf,packed.producer,layer,position,snapshot.epoch,snapshot.lease,histogram_members.data(),count);
            // Every member join completes before ANY member can retire band
            // owners or start the next chunk and reuse its canonical residual.
            for(size_t k=0;k<count;++k) {
                const size_t i=packed_members[k];
                auto member_metadata=phase_metadata;member_metadata.expert=int(i);
                const DeepSeek4RoctxRange finish("ds4.cohort.finish_member",member_metadata);
                const PrefillCohortWallTiming::PhaseScope timing_phase(p.timing,PrefillCohortWallTiming::Finish);
                if(!p.members[i]->finish_cohort_layer(*boundaries[i],packed.outputs[k],packed.completions[k],error))
                    throw std::runtime_error(error);
            }
            // No graph borrower survives a member's release/start_chunk.
            {
                const DeepSeek4RoctxRange retire("ds4.cohort.packed_retire",phase_metadata);
                const PrefillCohortWallTiming::PhaseScope timing_phase(p.timing,PrefillCohortWallTiming::Retire);
                graph.retire();
            }
            for(size_t k=0;k<count;++k) {
                const PrefillCohortWallTiming::PhaseScope timing_phase(p.timing,PrefillCohortWallTiming::Advance);
                const auto result=p.members[packed_members[k]]->advance_finished_layer(false,error);
                if(result==Progress::Failed)throw std::runtime_error(error);
            }
        }
        all_done=true;for(size_t i=0;i<4;++i)if(p.members[i]&&!p.cancelled[i])all_done &= p.members[i]->complete_;
        if(all_done)p.timing.complete=true;
        return all_done?Progress::Complete:Progress::Yielded;
    } catch(const std::exception &e){error=e.what();reset();return Progress::Failed;}
#endif
}
void AdaptivePrefillCohortCoordinator::cancel(size_t i) {
    if(i>=impl_->member_count)throw std::out_of_range("prefill cohort member");
    auto &p=*impl_;if(p.timing.live)p.timing.cancelled|=uint32_t(1)<<i;
    if(p.members[i])p.members[i]->reset();p.cancelled[i]=true;
    if(std::all_of(p.cancelled.begin(),p.cancelled.end(),[](bool value){return value;}))reset();
}
void AdaptivePrefillCohortCoordinator::reset() {
    if(!impl_)return;
    auto &p=*impl_;
    const uint64_t cleanup_started=p.timing.live?PrefillCohortWallTiming::now():0;
    p.timing.close_operation(cleanup_started);
    if(p.backend)ggml_backend_synchronize(p.backend);
    // Retire member graphs borrowing native boundaries BEFORE their owner;
    // BoundaryOwner also retains these member payloads for typed view lifetime.
    for(auto &member:p.members)if(member)member->reset();
    p.boundary.reset();for(auto &member:p.members)member.reset();
    deepseek4_retire_prefill_phase_metadata(p.phase_workspace);
    p.phase_workspace.reset();
    p.member_count=0;p.requests={};
    p.generation.reset(); // async child tickets still block the next mode
    if(p.timing.live) {
        auto &t=p.timing;
        const uint64_t ended=PrefillCohortWallTiming::now();
        t.cleanup_ns+=ended-cleanup_started;t.wall_ns=ended-t.started;t.live=false;
        const auto ms=[](uint64_t ns){return double(ns)*1e-6;};
        std::fprintf(stderr,"[ds41-cohort-wall] clock=steady_cpu_wall gpu_busy=unmeasured status=%s members=%u cancelled_mask=%u steps=%llu not_ready_yields=%llu prepared_rows=%llu packed_rows=%llu wall_ms=%.3f begin_ms=%.3f step_ms=%.3f cleanup_ms=%.3f scheduler_or_other_gap_ms=%.3f prepare_ms=%.3f build_ms=%.3f allocate_ms=%.3f compute_ms=%.3f finish_ms=%.3f retire_ms=%.3f advance_ms=%.3f control_ms=%.3f calls_prepare=%llu calls_build=%llu calls_allocate=%llu calls_compute=%llu calls_finish=%llu calls_retire=%llu calls_advance=%llu accounting_valid=%d\n",
            t.cancelled?"partial_cancelled":(t.complete?"complete":"partial_reset_or_failed"),
            t.members,t.cancelled,(unsigned long long)t.steps,(unsigned long long)t.not_ready_yields,
            (unsigned long long)t.prepared_rows,(unsigned long long)t.packed_rows,
            ms(t.wall_ns),ms(t.begin_ns),ms(t.step_ns),ms(t.cleanup_ns),ms(t.gap_ns()),
            ms(t.ns[t.Prepare]),ms(t.ns[t.Build]),ms(t.ns[t.Allocate]),ms(t.ns[t.Compute]),
            ms(t.ns[t.Finish]),ms(t.ns[t.Retire]),ms(t.ns[t.Advance]),ms(t.control_ns()),
            (unsigned long long)t.calls[t.Prepare],(unsigned long long)t.calls[t.Build],
            (unsigned long long)t.calls[t.Allocate],(unsigned long long)t.calls[t.Compute],
            (unsigned long long)t.calls[t.Finish],(unsigned long long)t.calls[t.Retire],
            (unsigned long long)t.calls[t.Advance],int(t.closes()));
        for(size_t group=0;group<p.prepare_timing.size();++group) {
            const auto &pt=p.prepare_timing[group];const auto &n=pt.nested;
            const uint64_t classified=n.hc_pre_attn_us+n.attn_build_us+n.attn_compute_us+
                n.attn_read_us+n.hc_post_attn_us+n.hc_pre_ffn_us;
            const char *kind=group==0?"normal":group==1?"kv_only":"no_completed_graph";
            std::fprintf(stderr,"[ds41-cohort-prepare] clock=steady_cpu_wall gpu_busy=unmeasured status=%s kind=%s calls=%llu rows=%llu full_calls=%llu clipped_calls=%llu failed_calls=%llu outer_ms=%.3f engine_total_ms=%.3f hc_pre_attn_ms=%.3f attention_graph_build_ms=%.3f attention_graph_compute_ms=%.3f attention_read_ms=%.3f hc_post_attn_ms=%.3f hc_pre_ffn_ms=%.3f engine_unclassified_ms=%.3f engine_accounting_valid=%d nested_hc_pre_build_ms=%.3f nested_hc_pre_input_ms=%.3f nested_hc_pre_compute_ms=%.3f diagnostic_engram_read_ms=%.3f diagnostic_engram_wait_ms=%.3f diagnostic_engram_apply_ms=%.3f\n",
                t.cancelled?"partial_cancelled":(t.complete?"complete":"partial_reset_or_failed"),kind,
                (unsigned long long)pt.calls,(unsigned long long)pt.rows,
                (unsigned long long)pt.full_calls,(unsigned long long)pt.clipped_calls,
                (unsigned long long)pt.failed_calls,ms(pt.outer_ns),double(n.total_us)*.001,
                double(n.hc_pre_attn_us)*.001,double(n.attn_build_us)*.001,
                double(n.attn_compute_us)*.001,double(n.attn_read_us)*.001,
                double(n.hc_post_attn_us)*.001,double(n.hc_pre_ffn_us)*.001,
                n.total_us>=classified?double(n.total_us-classified)*.001:0.0,int(n.total_us>=classified),
                double(n.hc_pre_build_us)*.001,double(n.hc_pre_input_us)*.001,
                double(n.hc_pre_compute_us)*.001,double(n.engram_read_us)*.001,
                double(n.engram_wait_us)*.001,double(n.engram_apply_us)*.001);
        }
    }
}
int AdaptivePrefillCohortCoordinator::selected_member_rows()const{return impl_->member_rows;}
size_t AdaptivePrefillCohortCoordinator::member_count()const{return impl_->member_count;}
bool AdaptivePrefillCohortCoordinator::active()const{return bool(impl_->generation);}
AdaptivePrefillStager *AdaptivePrefillCohortCoordinator::member(size_t i)const{return i<4?impl_->members[i].get():nullptr;}
const AdaptivePrefillCohortRequest &AdaptivePrefillCohortCoordinator::request(size_t i)const{return impl_->requests.at(i);}
size_t AdaptivePrefillCohortCoordinator::control_payload_bytes(){return sizeof(AdaptivePrefillCohortCoordinator)+sizeof(Impl)+sizeof(Impl::BoundaryOwner)+sizeof(AdaptivePrefillGeneration)+deepseek4_prefill_phase_workspace_control_bytes();}
} // namespace luce::common
