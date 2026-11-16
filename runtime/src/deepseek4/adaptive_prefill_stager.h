#pragma once
#include <functional>
#include "deepseek4_internal.h"
#include "deepseek4_prefill_plan.h"
#include "adaptive_prefill_storage.h"
#include "adaptive_prefill_layer_boundary.h"
#include "deepseek4_paged_target_features.h"
namespace ds41_fixture { struct PrefillCohortFixtureAccess; }
namespace luce::common {
class PinnedGraphMetadata;
class AdaptivePrefillCohortCoordinator;
// Exactly one bank generation. Subordinate member payloads share its lifetime;
// none can independently admit or end a second stager generation.
struct AdaptivePrefillGeneration {
    std::shared_ptr<MandatoryWorkspaceBank> bank;
    MandatoryWorkspaceBank::Ticket permit;
    AdaptivePrefillGeneration(std::shared_ptr<MandatoryWorkspaceBank> owner,
                               MandatoryWorkspaceBank::Ticket ticket)
        : bank(std::move(owner)), permit(std::move(ticket)) {
        if (!bank || !permit) throw std::invalid_argument("invalid prefill generation");
    }
};
// ONE owner-thread prefill executor. A successful step runs exactly one layer
// of one bounded chunk, then fences before yielding to admitted decoders.
struct AdaptivePrefillImages {
    std::shared_ptr<const void> owner;
    vision::ImageSpanView spans;
    std::function<bool(size_t,size_t,std::string &)> ready;
    std::function<bool(size_t,size_t,float *,std::string &)> embed;
};
// Borrowed only during begin(); all copies finish before it returns.
struct AdaptivePrefillResume {
    const DeepSeek4PagedCache *cache = nullptr;
    uint32_t slot = 0;
    const int32_t *table = nullptr;
    uint32_t table_length = 0;
    int tokens = 0;
    DeepSeek4PagedTargetFeatures features;
};
class AdaptivePrefillStager {
  public:
    enum class Progress { Yielded, Checkpoint, Complete, Failed };
    static std::shared_ptr<AdaptivePrefillStager>
    create(const std::shared_ptr<PinnedOwnerPool> &metadata,
           std::shared_ptr<MandatoryWorkspaceBank> bank, ggml_backend_t backend, int device,
           const DeepSeek4Weights &weights, int max_context,
           std::function<void()> retire_peer_graphs = {});
    AdaptivePrefillStager(std::shared_ptr<PinnedOwnerPool>, std::shared_ptr<MandatoryWorkspaceBank>,
                          ggml_backend_t, int, const DeepSeek4Weights &, int,
                          std::function<void()> = {});
    ~AdaptivePrefillStager();
    static size_t control_payload_bytes() { return sizeof(AdaptivePrefillStager); }
    bool begin(uint64_t request_hash, const int32_t *tokens, int prefix, bool decoders,
               std::string &error, int checkpoint = 0,
               const DeepSeek4PagedTargetCapturePlan *capture = nullptr,
               AdaptivePrefillImages images = {}, AdaptivePrefillResume resume = {},
               ServingProfile profile=ServingProfile::full,
               std::shared_ptr<const DeepSeek4PrefillOwnerPlan> interval_receipt = {},
               AdaptivePrefillRequestEndpoint request_endpoint = {});
    Progress step(bool decoders, std::string &error);
    // Owner-thread yield after a completed layer. Retire reproducible graph
    // scratch while preserving private HC, KV, selection and journal state.
    // Never use while a cohort boundary is prepared but unfinished.
    void suspend_graphs_for_decode();
    DeepSeek4Cache *completed_cache() noexcept { return complete_ ? &cache_ : nullptr; }
    DeepSeek4Cache *checkpoint_cache() noexcept { return checkpoint_ready_?&cache_:nullptr; }
    int completed_tokens() const noexcept { return position_; }
    DeepSeek4PagedTargetFeatures target_features() const;
    // Internal transport only: may contain a prefix of the final capture window.
    // It is never a public reusable checkpoint or decode feature receipt.
    DeepSeek4PagedTargetFeatures continuation_features() const;
    AdaptivePrefillCompletionScope completion_scope() const {
        return checkpoint_ready_?AdaptivePrefillCompletionScope::ReusablePrefix:
            ds4_prefill_completion_scope(prefix_,request_end_);
    }
    DeepSeek4PagedTargetFeatureWindow take_completed_feature_window();
    void reset() noexcept;
    bool waiting_for_retired_payloads() const {
        return !generation_ && !permit_ && bank_->snapshot().stager_generation != 0;
    }

  private:
    friend class AdaptivePrefillCohortCoordinator;
    friend struct ::ds41_fixture::PrefillCohortFixtureAccess;
    bool begin_in_generation(uint64_t, const int32_t *, int, bool, std::string &, int,
        const DeepSeek4PagedTargetCapturePlan *, std::shared_ptr<AdaptivePrefillGeneration>,
        std::shared_ptr<AdaptivePrefillPhaseWorkspace> = {}, int qualified_rows = 0,
        AdaptivePrefillImages images = {}, AdaptivePrefillResume resume = {},
        ServingProfile profile=ServingProfile::full,
        std::shared_ptr<const DeepSeek4PrefillOwnerPlan> interval_receipt = {},
        AdaptivePrefillRequestEndpoint request_endpoint = {});
    Progress step_impl(bool, std::string &, AdaptivePrefillLayerBoundary *,
        std::shared_ptr<const void> = {}, uint64_t = 0,
        DeepSeek4StepTelemetry * = nullptr, bool *kv_only_observed = nullptr);
    bool finish_cohort_layer(AdaptivePrefillLayerBoundary &, ggml_tensor *, ggml_tensor *, std::string &);
    Progress advance_finished_layer(bool, std::string &);
    Progress advance_layer(bool, int, int, bool, std::string &);
    bool layer_prepared_ = false, layer_finished_ = false, layer_written_ = false;
    int prepared_first_ = 0, prepared_rows_ = 0;
    bool prepared_kv_only_ = false;
    const MandatoryWorkspaceBank::Ticket &permit() const {
        if (generation_) return generation_->permit;
        if (!permit_) throw std::logic_error("prefill member has no generation");
        return permit_;
    }
    // Owner-only callback must fence actual graph borrowers before freeing;
    // a graph-only no-op must not fence or retire immutable model mirrors.
    std::function<void()> retire_peer_graphs_;
    bool start_chunk(bool decoders, std::string &error);
    void begin_feature_endpoint(int endpoint);
    void capture_layer_features(int layer, int first, int count, bool kv_only);
    void release_chunk() noexcept;
    void start_engram_read(int first_layer);
    struct EngramReadState;
    std::shared_ptr<EngramReadState> reader_;
    std::shared_ptr<DeepSeek4EngramReadScratch> engram_scratch_;
    int reader_layer_ = -1;
    std::shared_ptr<AdaptivePrefillPinnedStorage> engram_keys_;
    std::shared_ptr<PinnedOwnerPool> metadata_;
    std::shared_ptr<MandatoryWorkspaceBank> bank_;
    MandatoryWorkspaceBank::Ticket permit_;
    std::shared_ptr<AdaptivePrefillGeneration> generation_;
    std::shared_ptr<AdaptivePrefillPhaseWorkspace> phase_workspace_;
    std::shared_ptr<const DeepSeek4PrefillOwnerPlan> interval_receipt_;
    ggml_backend_t backend_;
    int device_;
    const DeepSeek4Weights &w_;
    int max_context_;
    DeepSeek4Cache cache_;
    DeepSeek4PagedTargetCapturePlan capture_plan_;
    std::shared_ptr<PinnedGraphMetadata> feature_owner_, feature_hc_;
    std::vector<size_t> feature_counts_;
    size_t feature_rows_ = 0, feature_columns_ = 0;
    int feature_first_ = 0;
    bool cache_live_ = false, complete_ = false,checkpoint_ready_=false;
    int checkpoint_=0;
    bool causal_tail_ = false, kv_only_enabled_ = false;
    int decoder_cut_ = -1;
    float *hc_pre_ = nullptr, *hc_split_ = nullptr;
    AdaptivePrefillImages images_;
    uint64_t request_hash_ = 0;
    ServingProfile serving_profile_=ServingProfile::full;
    int prefix_ = 0, request_end_ = 0, position_ = 0, rows_ = 0, layer_ = 0;
    int maximum_chunk_rows_ = 0;
    std::shared_ptr<AdaptivePrefillPinnedStorage> tokens_, cpu_, tensor_meta_;
    ggml_context *ctx_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_tensor *residual_ = nullptr, *journal_ = nullptr, *epochs_ = nullptr, *ranges_ = nullptr, *status_ = nullptr;
    ggml_tensor *layer_journals_[128]{};
    float *embedding_ = nullptr;
    uint64_t *cpu_journal_ = nullptr, *cpu_epochs_ = nullptr, *cpu_ranges_ = nullptr;
    int *cpu_status_ = nullptr;
    size_t stride_ = 0;
    DeepSeek4LayerMajorBand band_;
    DeepSeek4EngramTokens engram_before_;
};

struct AdaptivePrefillCohortRequest {
    uint64_t request_hash = 0, slot_generation = 0;
    int slot = -1, prefix = 0, checkpoint = 0;
    const int32_t *tokens = nullptr; // copied by begin; never borrowed afterward
    ServingProfile serving_profile=ServingProfile::full;
};
struct AdaptivePrefillCohortAdmission {
    uint32_t admitted_prefill_cohort_members=0, admitted_prefill_cohort_history=0,
             admitted_prefill_cohort_member_rows=0;
    int n_hash_layer=0;
};
inline bool adaptive_prefill_cohort_rows_supported(uint32_t rows) {
    return rows==512 || rows==1024 || rows==2048;
}
inline bool adaptive_prefill_cohort_eligible(const AdaptivePrefillCohortAdmission &w,
        const AdaptivePrefillCohortRequest *r,size_t count) {
    if(!r || count<1 || count>4 || count>w.admitted_prefill_cohort_members ||
       w.admitted_prefill_cohort_history<131072 || !adaptive_prefill_cohort_rows_supported(w.admitted_prefill_cohort_member_rows) || w.n_hash_layer)
        return false;
    for(size_t i=0;i<count;++i) {
        if(uint64_t(r[i].serving_profile)>2)return false;
        if(!r[i].request_hash || !r[i].slot_generation || r[i].slot<0 || !r[i].tokens ||
           r[i].prefix<6 || r[i].prefix>131072 || r[i].prefix!=r[0].prefix ||
           (r[i].checkpoint>0 && r[i].checkpoint<r[i].prefix))return false;
        for(size_t j=0;j<i;++j)if(r[i].slot==r[j].slot || r[i].request_hash==r[j].request_hash)return false;
    }
    return true;
}
inline bool adaptive_prefill_cohort_eligible(const DeepSeek4Weights &w,
        const AdaptivePrefillCohortRequest *r,size_t count) {
    return adaptive_prefill_cohort_eligible(AdaptivePrefillCohortAdmission{
        w.admitted_prefill_cohort_members,w.admitted_prefill_cohort_history,
        w.admitted_prefill_cohort_member_rows,w.n_hash_layer},r,count);
}
// One owner-thread cohort, one bank generation, four subordinate payloads.
// Admission defaults to zero in Weights; this has no environment override.
class AdaptivePrefillCohortCoordinator {
public:
    struct Impl;
    AdaptivePrefillCohortCoordinator(std::shared_ptr<PinnedOwnerPool>,
        std::shared_ptr<MandatoryWorkspaceBank>, ggml_backend_t, int,
        const DeepSeek4Weights &, std::function<void()> = {});
    ~AdaptivePrefillCohortCoordinator();
    bool eligible(const AdaptivePrefillCohortRequest *, size_t count) const;
    bool eligible(const std::array<AdaptivePrefillCohortRequest,4> &r) const { return eligible(r.data(),r.size()); }
    bool begin(const AdaptivePrefillCohortRequest *, size_t count, std::string &,
        const DeepSeek4PagedTargetCapturePlan * = nullptr, bool *declined_to_serial = nullptr);
    bool begin(const std::array<AdaptivePrefillCohortRequest,4> &r, std::string &error,
        const DeepSeek4PagedTargetCapturePlan *capture = nullptr) { return begin(r.data(),r.size(),error,capture); }
    size_t member_count() const;
    int selected_member_rows() const;
    AdaptivePrefillStager::Progress step(std::string &);
    void cancel(size_t member);
    void reset();
    bool active() const;
    AdaptivePrefillStager *member(size_t) const;
    const AdaptivePrefillCohortRequest &request(size_t) const;
    static size_t control_payload_bytes();
private:
    int select_preflight_rows(const AdaptivePrefillCohortRequest *,size_t,const DeepSeek4PagedTargetCapturePlan *);
    std::shared_ptr<Impl> impl_;
};
} // namespace luce::common
