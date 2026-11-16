#pragma once
#include "request_workspace_readiness.h"

#include "common/concurrency/seq_engine.h"
#include "common/concurrency/paged_kv_offload.h"
#include "common/concurrency/seq_slot_manager.h"
#include "deepseek4_internal.h"
#include "adaptive_paged_activity.h"
#include "adaptive_prefill_policy.h"
#include "deepseek4_paged_target_features.h"
#include "paged_target_feature_layout.h"

#include <chrono>
#include <array>
#include <cstdint>
#include <memory>
#include <map>
#include <memory_resource>
#include <string>
#include <vector>

namespace ds41_fixture { struct PagedEngineFixtureAccess; }

namespace luce::common {
class AdaptivePrefillStager;
class AdaptivePrefillCohortCoordinator;
class PinnedGraphMetadata;
class OwnedSnapshot;
class DSparkTargetSession;
class DeepSeek4PagedDSparkTarget;

class DeepSeek4Backend;

// A batched image request's prompt prefix, prefilled into its slot's staging
// cache over several steps before it is copied into the paged slot.
struct DeepSeek4StagedPrefill {
    ImagePromptHandle images;   // empty for a text prompt
    uint64_t request_id = 0;    // identifies the request across slot reuse
    std::vector<int32_t> prompt;
    int prefix = 0;
    DeepSeek4Cache * staging = nullptr;
    int done = 0;        // leading prompt rows already in `staging`
    std::string error;   // set once the request cannot finish
    bool finished() const { return !error.empty() || done >= prefix; }
};

// Exact concurrent serving path for DeepSeek4. Model state remains in
// DeepSeek4PagedCache; this class owns only scheduler-facing slot state and
// the host mirror of the model's block table.
class DeepSeek4SeqEngine final : public SeqEngine {
    friend struct ::ds41_fixture::PagedEngineFixtureAccess;
public:
    DeepSeek4SeqEngine(DeepSeek4Backend & backend, PagedKvPool & pool,
                       int max_ctx, uint32_t table_stride);
    ~DeepSeek4SeqEngine() override;

    bool has_active_requests() const;
    Ds41WorkspaceDemand live_workspace_demand() const;
    void cancel_pending_admission(uint64_t request_id) override;
    int slot_count() const override { return slots_.slot_count(); }
    int max_context() const override { return slots_.max_context(); }
    AdmitResult admit(uint64_t request_id, const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;
    AdmitResult admit_request(uint64_t request_id,const std::vector<int32_t> &prompt,
        const SamplerCfg &sampler,ServingProfile profile,const ImagePromptHandle &images,
        const PrefixStorePlan *prefix=nullptr) override;
    bool supports_prefix_store() const override { return adaptive_paged_; }
    bool prefix_store_uses_admitted_pool() const override { return adaptive_paged_; }
    bool prefix_store_disk_transport() const override { return adaptive_paged_; }
    bool consume_prefix_reclaim_request() override {
        const bool requested=prefix_reclaim_requested_;prefix_reclaim_requested_=false;return requested;
    }
    size_t estimate_prefix_store_bytes(int tokens) const override;
    int prefix_store_min_tokens() const override { return adaptive_bulk_prefill_ ? 6 : 0; }
    AdmitResult admit_with_prefix(uint64_t request_id,const std::vector<int32_t>&prompt,
                                 const SamplerCfg&sampler,const PrefixStorePlan &plan) override;
    int completion_prefix_tokens(int slot, const std::vector<int32_t> &delivered) const override;
    PrefixStoreEvent capture_completion_prefix(int slot, PrefixCaptureTicket ticket) override;
    void discard_prefix_store(PrefixStoreRef ref) override;
    PrefixStoreRef prefix_snapshot_ref(int slot) const;
    OwnedSnapshot copy_prefix_snapshot(int slot);
    OwnedSnapshot take_displaced_prefix_snapshot(int slot);
    void discard_displaced_prefix_snapshot(int slot);
    ggml_context *prefix_snapshot_layout(int slot);
    bool adopt_prefix_snapshot(int slot, ggml_context *ctx,
        ggml_backend_buffer_t buffer, int tokens, int32_t last_token);
    StepResult step(const StepPlan & plan) override;
    StepPlanLimits step_plan_limits(int decode_rows) const override;
    bool reserve_decode(const StepPlan & plan) override;
    size_t kv_offload_capacity() const override;
    KvOffloadState kv_offload_state(int slot) const override { return offload_.state(slot); }
    bool offload_kv(int slot, size_t bytes, std::string & error) override;
    bool restore_kv(int slot, std::string & error) override;
    bool evict_kv(int slot, int32_t pending_token, std::string & error) override;
    bool kv_recomputable(int slot) const override;
    bool kv_restore_feasible(int slot) const override {
        return slots_.kv_restore_feasible(slot);
    }
    void retire(int slot) override;
    bool token_is_eos(int32_t token) const override;
    bool supports_images() const override;
    AdmitResult admit_images(uint64_t request_id, const std::vector<int32_t> &prompt,
                             const SamplerCfg &sampler, const ImagePromptHandle &images) override;

    DeepSeek4PagedTargetCapturePlan paged_target_capture_plan() const;
    const DeepSeek4PagedTargetFeatures &target_feature_tail(int slot) const {
        return target_features_.at(size_t(slot));
    }
    const DeepSeek4PagedTargetFeatureWindow &target_feature_window(int slot) const {
        return target_windows_.at(size_t(slot));
    }
    void store_target_feature_tail(int slot, DeepSeek4PagedTargetFeatures features) {
        (void)paged_target_feature_end(features);
        target_features_.at(size_t(slot)) = std::move(features);
    }

  private:
    AdmitResult admit_slot(uint64_t request_id, const std::vector<int32_t> &prompt,
                           const SamplerCfg &sampler, const PagedKvPrefix *prefix = nullptr,
                           PagedKvPrefixCopy *copy = nullptr,ServingProfile profile=ServingProfile::full);
    AdmitResult admit_text_profile(uint64_t,const std::vector<int32_t> &,const SamplerCfg &,ServingProfile);
    AdmitResult admit_prefix_profile(uint64_t,const std::vector<int32_t> &,const SamplerCfg &,
                                    const PrefixStorePlan &,ServingProfile);
    AdmitResult admit_images_profile(uint64_t,const std::vector<int32_t> &,const SamplerCfg &,
                                    const ImagePromptHandle &,ServingProfile);
    // Stage a text prompt through the layer-major sparse path (only with
    // --ds4-prefill sparse); false leaves it on the gathered prefill.
    bool stage_text_prompt(uint64_t request_id, int slot, const std::vector<int32_t> &prompt);
    void reclaim_feature_headroom(size_t allocation_bytes = 0);
    bool ensure_paged_capacity(uint64_t required_blocks,int producer_slot=-1,uint64_t producer_request=0);
    void trim_idle_paged_capacity();
    uint32_t paged_block_limit_ = 0;
    struct MtpSlot;
    bool mtp_configured() const;
    MtpSlot &ensure_mtp_slot(const StepInput &input, bool cohort);
    DecodeOutput step_mtp(const StepInput & input);
    bool cohort_mtp_configured() const;
    bool cohort_mtp_eligible(const std::vector<StepInput> &inputs) const;
    std::vector<DecodeOutput> step_mtp_cohort(const std::vector<StepInput> &inputs);
    bool set_block(int slot, int logical, int32_t physical);
    void release_adaptive_activity_if_idle();
    std::array<DeepSeek4PagedTargetFeatures, DEEPSEEK4_MAX_PAGED_SEQUENCES> target_features_{};
    std::array<DeepSeek4PagedTargetFeatureWindow, DEEPSEEK4_MAX_PAGED_SEQUENCES> target_windows_{};
    struct PrefixPayload;
    OwnedSnapshot copy_prefix_payload(const std::shared_ptr<PrefixPayload> &payload);
    PrefixStoreEvent capture_prefix(int slot, int completed_tokens = -1,
                                    const DeepSeek4PagedTargetFeatures *features = nullptr);
    std::pmr::map<uint64_t, std::shared_ptr<PrefixPayload>> prefix_store_;
    std::pmr::map<uint64_t, std::shared_ptr<PrefixPayload>> displaced_prefix_store_;
    bool prefix_reclaim_requested_=false;
    std::array<PrefixStoreEvent,4> prefix_events_{};
    void fail_prefill(int slot, std::vector<PrefillOutput> & outputs,
                      const std::string & error);

    // Requests still being staged (images, or text under --ds4-prefill
    // sparse): their slots hold the prompt minus
    // its last token as seeded blocks. Every step advances them by one shared
    // pass (so decode keeps running between passes) and copies each finished
    // one into its paged slot; until then the slot's last-token prefill waits.
    struct PendingImage {
        int slot = -1;
        bool adaptive_bulk = false;
        int imported_tokens=0;
        int resume_tokens=0;
        DeepSeek4PagedTargetFeatures resume_features;
        DeepSeek4StagedPrefill staged;
    };
    std::vector<PendingImage> pending_images_;
    // The shared pass in flight: it runs a few layers per step and cannot be
    // abandoned half-way, so members that retire meanwhile are just skipped
    // when it completes, and their slots' staging caches stay busy until then.
    struct StagedPass {
        struct Member {
            int slot = -1;
            ImagePromptHandle images;  // keeps the pass's image rows alive
            uint64_t request_id = 0;   // identifies the request (text too)
            int rows = 0;
        };
        DeepSeek4PrefillPass pass;
        std::vector<Member> members;
        int slices = 0;
        std::chrono::steady_clock::time_point started;
    };
    std::unique_ptr<StagedPass> staged_pass_;
    bool staging_in_flight(int slot) const;
    PendingImage * pending_image(int slot);
    const PendingImage * pending_image(int slot) const;
    void advance_pending_images(bool decoding, bool idle);
    void advance_adaptive_bulk(bool decoding);
    WorkspaceReadiness prepare_step_workspace(const Ds41WorkspaceDemand &, bool recover_rows = false,
                                               int producer_slot = -1, uint64_t producer_request = 0,
                                               bool existing_bank_only = false);
    WorkspaceReadiness service_workspace_abort();
    Ds41WorkspaceDemand decode_workspace_demand(const StepInput &) const;
    Ds41WorkspaceDemand prefill_workspace_demand(const PrefillSlice &) const;
    bool workspace_execution_ready(const Ds41WorkspaceDemand &) const;
    bool has_ready_decoder() const;
    bool workspace_control_boundary() const;
    void refresh_workspace_forecast();
    void service_workspace_control(const StepPlan *plan, bool peers_ready);
    void report_workspace_wait(StepResult &) const;
    WorkspaceReadiness workspace_wait_ = WorkspaceReadiness::ready;
    uint32_t workspace_wait_history_ = 0;
    uint64_t prefill_service_us_ = 0;
    bool gathered_work_ready_ = false;
    // Count executed turns, never metadata polls. A growth control turn may
    // preempt fitting work only after this bounded service interval.
    unsigned workspace_service_turns_ = 0;
    bool workspace_growth_service_due_ = false;
    uint64_t workspace_control_attempts_ = 0;
    Ds41WorkspaceForecastOwner workspace_forecast_owner_;
    int workspace_growth_owner_slot_ = -1;
    uint64_t workspace_growth_owner_generation_ = 0;
    uint64_t workspace_growth_owner_request_ = 0;
    bool workspace_abort_pending_ = false;
    bool advance_adaptive_cohort();
    bool publish_adaptive_prefix(PendingImage &, AdaptivePrefillStager &, bool, std::string &);
    bool adaptive_bulk_prefill_ = false;
    std::shared_ptr<AdaptivePrefillStager> adaptive_stager_;
    std::shared_ptr<AdaptivePrefillCohortCoordinator> adaptive_prefill_cohort_;
    int adaptive_stager_slot_ = -1;
    int adaptive_prefill_last_slot_ = -1;
    int adaptive_prefill_quantum_rows_ = 8192;
    bool phase_prefill_active_ = false, phase_decode_due_ = false;
    void enter_prefill_phase();
    uint64_t phase_prefill_entries_ = 0, phase_decode_entries_ = 0, phase_deferred_rows_ = 0;

    DeepSeek4Backend & b_;
    PagedKvPool & pool_;
    SeqSlotManager slots_;
    std::array<std::unique_ptr<MtpSlot>, DEEPSEEK4_MAX_PAGED_SEQUENCES> mtp_slots_{};
    std::shared_ptr<PinnedGraphMetadata> mtp_round_scratch_;
    struct MtpCohortScratch;
    std::unique_ptr<MtpCohortScratch> mtp_cohort_scratch_;
    PagedKvOffload offload_;
    uint32_t stride_ = 0;
    std::vector<int32_t> host_tables_;
    std::vector<int> reserve_growth_;
    // Slots whose KV holds image rows: token history cannot rebuild them.
    std::vector<uint8_t> slot_has_images_;
    bool adaptive_paged_ = false;
    uint64_t timed_steps_ = 0; // sparse execution-owner diagnostics, never a metrics-thread backend read
    std::shared_ptr<PinnedGraphMetadata>adaptive_transport_;
    float*adaptive_embeddings_=nullptr,*adaptive_logits_=nullptr;
    int32_t*adaptive_tables_=nullptr;size_t adaptive_logits_capacity_=0;
    AdaptivePagedActivity adaptive_activity_;
    // Maximum four slots in the experimental adaptive profile. Slot reuse
    // increments generation even if the client reuses its request identifier.
    std::array<uint64_t,4> adaptive_request_hash_{};
    std::array<uint64_t,4> adaptive_slot_generation_{};
};

} // namespace luce::common
