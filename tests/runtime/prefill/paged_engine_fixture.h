#pragma once
#include "deepseek4/deepseek4_backend.h"
#include "random_dspark_fixture.h"
#include "deepseek4/adaptive_prefill_stager.h"
#include "deepseek4/adaptive_mixed_registry.h"
#include "common/mandatory_workspace_cuda_provider.h"

namespace ds41_fixture {
// The single friend seam constructs actual owned backend components. All
// request execution below uses DeepSeek4SeqEngine's production public API.
struct PagedEngineFixtureAccess {
    static luce::common::DeepSeek4Weights & weights(luce::common::DeepSeek4Backend & b) { return b.w_; }
    static luce::common::DeepSeek4PagedCache & cache(luce::common::DeepSeek4Backend & b) { return b.paged_cache_; }
    static void initialize(luce::common::DeepSeek4Backend & b, ggml_backend_t backend,
                            std::vector<uint64_t> & pointers) {
        b.backend_ = backend; // Owned by normal backend shutdown.
        initialize_random_target(b.w_, backend, 2, 0, pointers);
        b.w_.layers[1] = b.w_.layers[0];
        initialize_embeddings(b.w_);
        std::vector<unsigned char> zero(ggml_nbytes(b.w_.output));
        ggml_backend_tensor_set(b.w_.output, zero.data(), 0, zero.size());
    }
    // Explicit component dependency construction, not fixed full-model
    // platform qualification. These are the actual accounted provider/bank.
    static void bind_bulk_component(luce::common::DeepSeek4SeqEngine &engine,
                                    luce::common::DeepSeek4Backend &b,
                                    const std::shared_ptr<luce::common::MandatoryWorkspaceCudaProvider> &provider) {
        const auto bank = provider->bank();
        const auto snapshot = bank->snapshot();
        if (snapshot.opaque != size_t(1) << 30 || snapshot.capacity != b.w_.admitted_workspace_capacity ||
            !bank->ready_for_staging() || !b.w_.adaptive_runtime || engine.adaptive_stager_)
            throw std::logic_error("invalid actual bulk component workspace contract");
        engine.adaptive_stager_ = luce::common::AdaptivePrefillStager::create(
            b.w_.adaptive_runtime->owner_metadata_pool(), bank, b.backend_, b.cfg_.device.gpu,
            b.w_, engine.max_context(),
            [&engine] { engine.enter_prefill_phase(); });
        engine.adaptive_bulk_prefill_ = true;
    }
    // Stop at the real cohort ownership callback, before numerical allocation.
    // This isolates engine arbitration order from cohort execution qualification.
    static void probe_cohort_admission(luce::common::DeepSeek4SeqEngine &engine,
            luce::common::DeepSeek4Backend &b,
            const std::shared_ptr<luce::common::MandatoryWorkspaceCudaProvider> &provider,
            std::function<void()> probe) {
        auto metadata=b.w_.adaptive_runtime->owner_metadata_pool();
        engine.adaptive_prefill_cohort_=luce::common::pinned_shared_owner<luce::common::AdaptivePrefillCohortCoordinator>(
            metadata,metadata,provider->bank(),b.backend_,b.cfg_.device.gpu,b.w_,std::move(probe));
    }
    // Scheduling-only fixture: no numerical execution consumes this state.
    static void seed_blocked_decoder(luce::common::DeepSeek4SeqEngine &engine,int slot,int position) {
        engine.pending_images_.erase(std::remove_if(engine.pending_images_.begin(),engine.pending_images_.end(),
            [slot](const auto &p){return p.slot==slot;}),engine.pending_images_.end());
        engine.slots_.slot(slot).phase=luce::common::SeqSlotPhase::decode;
        engine.slots_.slot(slot).cur_pos=position;
    }
    static void advance_bulk(luce::common::DeepSeek4SeqEngine &engine) {
        engine.advance_adaptive_bulk(false);
    }
    static auto feature_capture_plan(luce::common::DeepSeek4SeqEngine &engine){return engine.paged_target_capture_plan();}
    static size_t prefix_count(const luce::common::DeepSeek4SeqEngine &engine){return engine.prefix_store_.size();}
    static const void *cohort_scratch_identity(const luce::common::DeepSeek4SeqEngine &engine) {
        return engine.mtp_cohort_scratch_.get();
    }
    static bool bulk_round_live(const luce::common::DeepSeek4SeqEngine &engine) {
        return engine.adaptive_stager_slot_ >= 0;
    }
    static void service_quantum(luce::common::DeepSeek4SeqEngine &engine,int rows) {
        assert(rows>=6);
        engine.adaptive_prefill_quantum_rows_=rows;
    }
    static bool workspace_reclaim_pending(const luce::common::DeepSeek4SeqEngine &engine) {
        return engine.prefix_reclaim_requested_;
    }
    static void force_workspace_shortfall(luce::common::DeepSeek4Backend &b,bool enabled,
            std::shared_ptr<luce::common::MandatoryWorkspaceCudaProvider> provider = {}, uint32_t admitted_history = 128) {
        assert(!b.workspace_growth_active_);
        if(enabled) {
            assert(b.w_.admitted_history_ceiling==0 && b.operating_profiles_.empty());
            assert(!b.mandatory_workspace_provider_ && provider);
            b.mandatory_workspace_provider_=std::move(provider);
            b.w_.admitted_history_ceiling=admitted_history;
            b.w_.admitted_prefill_image_topologies=false;
            b.warm_workspace_history_=admitted_history;
            b.warm_workspace_rows_=b.w_.admitted_prefill_max_rows;
            // A cached, deliberately unadmittable proof. No huge allocation
            // or official checkpoint is needed to exercise actual admission.
            for (uint32_t history : {128u,256u,512u})
                for (int rows : {b.w_.admitted_prefill_max_rows,512,256,128})
                    b.operating_profiles_.push_back({history,rows,{},size_t(1)<<60});
        } else {
            b.mandatory_workspace_provider_->bank()->set_coverage(luce::common::MandatoryWorkspaceBank::Required);
            b.mandatory_workspace_provider_.reset();
            b.w_.admitted_history_ceiling=0;
            b.warm_workspace_history_=0;b.warm_workspace_rows_=0;
            b.operating_profiles_.clear();
        }
    }
    // Publish the committed profile directly. The tiny component fixture
    // cannot qualify full-model physical admission; backend state tests cover
    // that transaction separately, while these tests exercise actual rows.
    static void publish_committed_workspace_history(luce::common::DeepSeek4Backend &b,
                                                     uint32_t history) {
        force_workspace_shortfall(b,false);
        b.w_.admitted_history_ceiling=history;
        b.warm_workspace_history_=history;
        b.warm_workspace_rows_=b.w_.admitted_prefill_max_rows;
    }
    static void clear_committed_workspace_history(luce::common::DeepSeek4Backend &b) {
        assert(!b.mandatory_workspace_provider_ && !b.workspace_growth_active_);
        b.w_.admitted_history_ceiling=0;
        b.warm_workspace_history_=0;b.warm_workspace_rows_=0;
    }
    static uint64_t workspace_control_attempts(const luce::common::DeepSeek4SeqEngine &engine) {
        return engine.workspace_control_attempts_;
    }
    static void make_workspace_control_due(luce::common::DeepSeek4SeqEngine &engine) {
        engine.workspace_growth_service_due_=true;
    }
    static int workspace_growth_owner(const luce::common::DeepSeek4SeqEngine &engine) {
        return engine.workspace_growth_owner_slot_;
    }
    static bool workspace_abort_pending(const luce::common::DeepSeek4SeqEngine &engine) {
        return engine.workspace_abort_pending_;
    }
    static uint32_t workspace_history(const luce::common::DeepSeek4Backend &b) {
        return b.w_.admitted_history_ceiling;
    }
    static bool phase_prefill_live(const luce::common::DeepSeek4SeqEngine &engine) {
        return engine.phase_prefill_active_;
    }
    static std::array<uint64_t,3> phase_counts(const luce::common::DeepSeek4SeqEngine &engine) {
        return {engine.phase_prefill_entries_,engine.phase_decode_entries_,engine.phase_deferred_rows_};
    }
    static bool set_profile_admission(luce::common::DeepSeek4Backend &b,bool enabled,
            std::shared_ptr<luce::common::MandatoryWorkspaceCudaProvider> provider = {}) {
        const bool previous=b.w_.admitted_serving_profiles;b.w_.admitted_serving_profiles=enabled;return previous;
    }
    static auto serving_profile(const luce::common::DeepSeek4SeqEngine &engine,int slot) {
        return engine.slots_.slot(slot).serving_profile;
    }
    static std::mt19937_64 decoder_rng(const luce::common::DeepSeek4SeqEngine &engine,int slot) {
        return engine.slots_.slot(slot).rng;
    }
    static void bind_activity(luce::common::DeepSeek4Backend & b) {
        b.publish_foreground_handle();
    }
    static luce::common::DSparkDrafter & draft(luce::common::DeepSeek4Backend & b) { return *b.spec_drafter_; }
    static void install_draft(luce::common::DeepSeek4Backend & b, ggml_backend_t backend, bool reject) {
        b.spec_drafter_ = std::make_unique<luce::common::DSparkDrafter>();
        initialize_random_drafter(*b.spec_drafter_, b.w_, backend, reject);
        b.spec_enabled_ = true;
    }
    static void configure_draft_path(luce::common::DeepSeek4Backend &b, const std::string &path) {
        b.spec_draft_path_ = path;
    }
    // The normal backend owns this same engine. Transfer ownership only for
    // the synchronous control call, returning it even when control throws.
    static bool draft_control(luce::common::DeepSeek4Backend &b,
                              std::unique_ptr<luce::common::DeepSeek4SeqEngine> &engine,
                              bool load) {
        if (b.seq_engine_ || !engine) throw std::logic_error("fixture engine ownership");
        b.seq_engine_ = std::move(engine);
        try {
            const bool result = load ? b.unpark(luce::common::ParkTarget::DraftModel)
                                     : b.park(luce::common::ParkTarget::DraftModel);
            engine = std::move(b.seq_engine_);
            return result;
        } catch (...) {
            engine = std::move(b.seq_engine_);
            throw;
        }
    }
    static void release_draft(luce::common::DeepSeek4Backend & b) {
        if (b.spec_drafter_) {
            luce::common::deepseek4_release_runtime_graphs(b.spec_drafter_->core);
            luce::common::free_deepseek4_dspark_drafter(*b.spec_drafter_);
            b.spec_drafter_.reset();
        }
        b.spec_enabled_ = false;
    }
};
} // namespace ds41_fixture
