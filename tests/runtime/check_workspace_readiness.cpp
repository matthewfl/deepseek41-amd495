// CPU-only owner/proof-mailbox regression: no checkpoint, backend or GPU work.
#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/deepseek4_seq_engine.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include <cassert>
#include <future>
#include <iostream>
#include <tuple>
#include <limits>

namespace ds41_fixture {
struct PagedEngineFixtureAccess {
    using Backend=luce::common::DeepSeek4Backend;
    using Profile=Backend::OperatingWorkspaceProfile;
    static Profile proof(uint32_t history,int rows,uint64_t capacity,uint64_t vision=0,bool images=false) {
        Profile p;p.history=history;p.rows=rows;p.capacity=capacity;
        p.execution.complete=true;p.execution.execution_floor=capacity;
        p.execution.image_prefill_topologies=images;
        p.execution.history_ceiling=history;p.execution.maximum_prefill_rows=rows;
        p.execution.vision_workspace_bytes=vision;return p;
    }
    static void check_quiet_idle_workspace() {
        // A quiet gap between requests must not give the proven16K workspace
        // to optional experts and force another slow sole-copy demotion.
        luce::common::DeepSeek4BackendConfig config;config.max_ctx=131072;
        Backend b(config);
        b.warm_workspace_history_=8192;b.warm_workspace_rows_=1280;
        b.w_.admitted_history_ceiling=16384;b.w_.admitted_prefill_max_rows=1280;
        assert(!b.shrink_idle_workspace());
        assert(b.w_.admitted_history_ceiling==16384);
        assert(b.w_.admitted_prefill_max_rows==1280);
    }
    static void check_image_only_cancellation() {
        constexpr uint64_t GiB=uint64_t(1)<<30;
        luce::common::DeepSeek4BackendConfig config;config.max_ctx=131072;
        Backend b(config);
        auto pool=luce::common::PinnedOwnerPool::create(1u<<20);
        auto bank=luce::common::MandatoryWorkspaceBank::create_pinned(pool,10*GiB);
        b.mandatory_workspace_provider_=std::make_shared<luce::common::MandatoryWorkspaceCudaProvider>(bank,4096,pool);
        b.w_.admitted_history_ceiling=8192;b.w_.admitted_prefill_max_rows=1280;
        b.operating_profiles_={proof(8192,1280,10*GiB,3*GiB,true)};
        b.workspace_growth_required_=16384;b.workspace_growth_images_=true;
        // Cancellation can retain the conservative committed image union if
        // no smaller text receipt exists. It must still release ownership.
        assert(b.abort_workspace_growth()==luce::common::WorkspaceReadiness::ready);
        assert(!b.workspace_growth_pending() && b.w_.admitted_prefill_image_topologies);
        assert(b.w_.admitted_vision_workspace_bytes==0);
    }
    static void check_optional_row_upgrade() {
        constexpr uint64_t GiB=uint64_t(1)<<30;
        luce::common::DeepSeek4BackendConfig config;config.max_ctx=131072;config.chunk=2048;
        Backend b(config);
        b.w_.admitted_history_ceiling=65536;b.w_.admitted_prefill_max_rows=512;
        // A short bulk producer shares the engine with longer-context decode.
        // Never trade that covering history for more rows, or use future
        // expert demotions to select an otherwise unfunded larger profile.
        b.operating_profiles_={proof(8192,2048,3*GiB),proof(65536,1280,4*GiB),proof(65536,2048,5*GiB)};
        const auto funded=b.cached_prefill_workspace_row_upgrade(8192,4*GiB);
        assert(funded && funded->history==65536 && funded->rows==1280);
        assert(!b.cached_prefill_workspace_row_upgrade(8192,3*GiB));
        assert(b.w_.admitted_history_ceiling==65536 && b.w_.admitted_prefill_max_rows==512);
        assert(!b.workspace_growth_pending());
        const auto larger=b.cached_prefill_workspace_row_upgrade(8192,5*GiB);
        assert(larger && larger->history==65536 && larger->rows==2048);
        b.operating_profiles_.clear(); // Pending/failed discovery has no upgrade.
        assert(!b.cached_prefill_workspace_row_upgrade(8192,5*GiB));
    }
    static void check_phase_qualification() {
        constexpr uint64_t GiB=uint64_t(1)<<30;
        luce::common::DeepSeek4BackendConfig config;config.max_ctx=460800;config.mmproj_path="configured-vision-artifact";
        Backend b(config);b.image_capable_=true;
        using Bank=luce::common::MandatoryWorkspaceBank;
        auto pool=luce::common::PinnedOwnerPool::create(1u<<20);
        auto bank=Bank::create_pinned(pool,4*GiB);bank->set_coverage(Bank::Required);
        // Seed unrelated hardware/model facts explicitly: this is an owner-
        // lifecycle test, not a claim of full platform qualification without
        // a GPU, Engram tables or the native expert registry. Vision facts and
        // coverage publication come from the real production backend methods.
        luce::common::QualifiedWorkspaceProfileInput facts;
        facts.native_hip_bound=facts.adaptive_ds41=facts.monolithic_local=true;
        facts.opaque_reserved=GiB;
        for(uint32_t history:{8192u,16384u,32768u}) {
            b.w_.admitted_history_ceiling=history;
            b.w_.admitted_vision_workspace_bytes=history==8192?3*GiB:0;
            b.populate_vision_workspace_profile(facts);
            assert(!facts.vision_owners_live);
            const auto qualified=luce::common::qualify_workspace_profile(facts);
            assert(qualified.coverage==48);
            b.update_workspace_qualification(*bank,qualified);
            assert(bank->snapshot().coverage==Bank::Required);
        }
        // Actual resident and in-flight encoder owners still require their
        // complete image-phase allowance; capability alone never requires it.
        b.vision_resident_bytes_=1;b.populate_vision_workspace_profile(facts);
        assert(facts.vision_owners_live);
        b.update_workspace_qualification(*bank,luce::common::qualify_workspace_profile(facts));
        assert(bank->snapshot().coverage==(Bank::Required&~48u));
        b.vision_resident_bytes_=0;b.vision_load_inflight_=true;
        b.populate_vision_workspace_profile(facts);
        assert(!luce::common::qualify_workspace_profile(facts).coverage);
        b.w_.admitted_vision_workspace_bytes=3*GiB;b.populate_vision_workspace_profile(facts);
        assert(luce::common::qualify_workspace_profile(facts).coverage==48);
        bank->set_coverage(Bank::Required); // Explicit independent executor re-audit.
        b.update_workspace_qualification(*bank,luce::common::qualify_workspace_profile(facts));
        assert(bank->snapshot().coverage==Bank::Required);
        b.vision_load_inflight_=false;b.w_.admitted_vision_workspace_bytes=0;
        b.mandatory_workspace_bound_=true;
        std::string error;
        assert(!b.ensure_vision_loaded(error));
        assert(error.find("complete admitted image workspace")!=std::string::npos);
        assert(!b.vision_load_inflight_ && !b.vision_ && b.vision_loads_==0);
        b.mandatory_workspace_bound_=false;
    }
    static void check_publication(Backend &b) {
        auto state=[&] {
            const auto &w=b.w_;
            return std::make_tuple(w.admitted_history_ceiling,w.admitted_prefill_max_rows,w.admitted_prefill_image_topologies,
                w.admitted_workspace_capacity,w.admitted_execution_floor,w.admitted_kernel_pool_bytes,
                w.admitted_vision_workspace_bytes,w.admitted_cohort_phase_handoff,w.admitted_cohort_rows,
                w.admitted_cohort_min_context,w.admitted_cohort_context,w.admitted_cohort_mxfp8_hilo_allocation,
                w.admitted_prefill_cohort_members,w.admitted_prefill_cohort_history,w.admitted_prefill_cohort_member_rows,
                w.admitted_prefill_cohort_phase_arena_bytes,w.admitted_prefill_cohort_packed_arena_bytes,
                w.admitted_cohort_mxfp8_hilo);
        };
        b.workspace_fixed_bytes_=1024;
        b.w_.admitted_quality_inside_mandatory_bank=true;b.w_.admitted_quality_workspace_bytes=512;
        b.w_.admitted_kernel_pool_bytes=256;b.w_.admitted_cohort_mxfp8_hilo=true;
        auto p=proof(131072,512,4096,128);p.capacity=5632;
        auto &e=p.execution;e.kernel_pool_bytes=256;e.phase_exclusive_saved=64;
        e.cohort_rows=12;e.cohort_min_context=1;e.cohort_max_context=131072;
        e.cohort_hilo_allocation_complete=true;
        e.prefill_cohort_members=4;e.prefill_cohort_history=65536;e.prefill_cohort_member_rows=2048;
        e.prefill_cohort_phase_arena_bytes=128;e.prefill_cohort_packed_arena_bytes=64;
        b.publish_workspace_profile(p,7680);
        assert(b.w_.admitted_history_ceiling==131072 && b.w_.admitted_prefill_max_rows==512);
        assert(b.w_.admitted_workspace_capacity==7680 && b.w_.admitted_execution_floor==6656);
        assert(b.w_.admitted_kernel_pool_bytes==256 && b.w_.admitted_vision_workspace_bytes==128);
        assert(b.w_.admitted_cohort_phase_handoff && b.w_.admitted_cohort_rows==12);
        assert(b.w_.admitted_cohort_min_context==1 && b.w_.admitted_cohort_context==131072);
        assert(b.w_.admitted_cohort_mxfp8_hilo_allocation && b.w_.admitted_cohort_mxfp8_hilo);
        assert(b.w_.admitted_prefill_cohort_members==4 && b.w_.admitted_prefill_cohort_history==65536);
        assert(b.w_.admitted_prefill_cohort_member_rows==2048);
        assert(b.w_.admitted_prefill_cohort_phase_arena_bytes==128 && b.w_.admitted_prefill_cohort_packed_arena_bytes==64);
        const auto committed=state();
        auto rejected=[&](const Profile &invalid,uint64_t actual=7680) {
            bool threw=false;try {b.publish_workspace_profile(invalid,actual);}catch(const std::exception &) {threw=true;}
            assert(threw && state()==committed);
        };
        auto bad=p;bad.execution.complete=false;rejected(bad);
        bad=p;bad.history=65536;rejected(bad);
        bad=p;bad.rows=128;rejected(bad);
        bad=p;bad.execution.kernel_pool_bytes=512;rejected(bad);
        bad=p;--bad.capacity;rejected(bad);
        rejected(p,5631);
        bad=p;bad.execution.prefill_cohort_members=0;rejected(bad);
        bad=p;bad.execution.cohort_min_context=131073;rejected(bad);
        bad=p;bad.execution.execution_floor=std::numeric_limits<uint64_t>::max();rejected(bad);
        auto serial=proof(8192,128,4096);serial.capacity=5632;serial.execution.kernel_pool_bytes=256;
        b.publish_workspace_profile(serial,5632);
        assert(!b.w_.admitted_cohort_phase_handoff && !b.w_.admitted_cohort_rows);
        assert(!b.w_.admitted_cohort_min_context && !b.w_.admitted_cohort_context);
        assert(!b.w_.admitted_cohort_mxfp8_hilo_allocation && b.w_.admitted_cohort_mxfp8_hilo);
        assert(!b.w_.admitted_prefill_cohort_members && !b.w_.admitted_prefill_cohort_history);
        assert(!b.w_.admitted_prefill_cohort_member_rows && !b.w_.admitted_prefill_cohort_phase_arena_bytes &&
               !b.w_.admitted_prefill_cohort_packed_arena_bytes);
        b.workspace_fixed_bytes_=0;b.w_.admitted_quality_inside_mandatory_bank=false;
        b.w_.admitted_quality_workspace_bytes=0;b.w_.admitted_kernel_pool_bytes=0;
        b.w_.admitted_cohort_mxfp8_hilo=false;
    }
    static void check() {
        constexpr uint64_t GiB=uint64_t(1)<<30;
        luce::common::DeepSeek4BackendConfig config;config.max_ctx=460800;
        Backend b(config);
        check_publication(b);
        b.operating_profiles_.push_back(proof(262144,128,12*GiB,3*GiB));
        std::promise<std::vector<Profile>> pending;
        b.workspace_proof_job_=pending.get_future();
        // A not-yet-completed unknown proof must never hide an already-cached
        // covering startup profile (current147456 would geometrically double
        // to294912, which is not one of the precomputed startup classes).
        assert(!b.poll_workspace_profiles());
        const auto ready=b.cached_workspace_profile(150000,128,false,10*GiB,0,GiB/8,0);
        assert(ready && ready->history==262144 && ready->capacity==9*GiB);
        assert(b.workspace_proof_job_.valid());
        assert(!b.request_workspace_profiles({294912},{128}));
        // Real mailbox completion is transferred exactly once on the owner.
        pending.set_value({proof(155648,128,11*GiB,3*GiB)});
        assert(b.poll_workspace_profiles());
        assert(!b.workspace_proof_job_.valid() && b.operating_profiles_.size()==2);
        assert(b.poll_workspace_profiles() && b.operating_profiles_.size()==2);
        const auto nearer=b.cached_workspace_profile(150000,128,false,10*GiB,0,0,0);
        assert(nearer && nearer->history==155648);
        // Text cannot release an encoder that still owns real allocations.
        b.vision_resident_bytes_.store(1);
        assert(!b.cached_workspace_profile(150000,128,false,10*GiB,0,0,0));
        b.vision_resident_bytes_.store(0);
        // Image encoding needs the actual full image profile and1280rows.
        b.operating_profiles_.push_back(proof(163840,1280,14*GiB,3*GiB,true));
        assert(!b.cached_workspace_profile(150000,1280,true,10*GiB,0,0,0));
        auto image=b.cached_workspace_profile(150000,1280,true,14*GiB,0,0,0);
        assert(image && image->execution.vision_workspace_bytes==3*GiB);
        assert(image->execution.image_prefill_topologies);
        auto text=proof(163840,1280,10*GiB,3*GiB,false);
        b.operating_profiles_.push_back(text);
        auto selected_text=b.cached_workspace_profile(150000,1280,false,14*GiB,0,0,0);
        assert(selected_text && !selected_text->execution.image_prefill_topologies);
        bool phase_rejected=false;
        try{(void)b.workspace_profile_for_phase(text,true);}catch(const std::logic_error &){phase_rejected=true;}
        assert(phase_rejected);
        // Authenticated proof failure is terminal in the mailbox, not repeated
        // automatic descriptor construction on every scheduler poll.
        std::promise<std::vector<Profile>> failed;
        b.workspace_proof_job_=failed.get_future();
        auto invalid=proof(294912,128,0);invalid.execution.complete=false;
        failed.set_value({invalid});assert(b.poll_workspace_profiles());
        assert(b.workspace_failed_proofs_.size()==1);
        assert(b.request_workspace_profiles({294912},{128}));
        assert(!b.workspace_proof_job_.valid());
        // A lower owner-drain poll must retain the transaction's complete
        // history and image lifetime. Otherwise a placeholder128 poll could
        // shrink150K to8192 or drop an encoder reservation during row retry.
        b.workspace_growth_required_=150000;b.workspace_growth_images_=true;
        auto demand=b.workspace_transition_demand(128,false);
        assert(demand.history==150000 && demand.images);
        assert(luce::common::ds41_workspace_retry_history(demand.history,262144,128,2000)==155648);
        auto larger=b.workspace_transition_demand(180000,false);
        assert(larger.history==180000 && larger.images);
        // Retry-abort preserves the bound even after relinquishing owner
        // control, until a replacement profile can be explicitly committed.
        b.workspace_growth_active_=false;
        demand=b.workspace_transition_demand(128,false);
        assert(demand.history==150000 && demand.images);
        b.workspace_growth_required_=0;b.workspace_growth_images_=false;
        assert(!b.workspace_transition_demand(128,false).images);
        // Cancellation after a physical bank shrink must publish the smaller
        // proven row class, not the still-stale original committed metadata.
        using Bank=luce::common::MandatoryWorkspaceBank;
        auto pool=luce::common::PinnedOwnerPool::create(1u<<20);
        auto bank=Bank::create_pinned(pool,10*GiB);
        b.mandatory_workspace_provider_=std::make_shared<luce::common::MandatoryWorkspaceCudaProvider>(bank,4096,pool);
        b.operating_profiles_.clear();
        b.operating_profiles_.push_back(proof(131072,512,10*GiB));
        b.operating_profiles_.push_back(proof(155648,128,8*GiB));
        b.w_.admitted_history_ceiling=131072;b.w_.admitted_prefill_max_rows=512;
        b.w_.admitted_workspace_capacity=10*GiB;
        b.workspace_growth_required_=150000;
        assert(b.workspace_growth_pending());
        assert(bank->resize_after_admission(8*GiB));
        assert(b.abort_workspace_growth()==luce::common::WorkspaceReadiness::ready);
        assert(!b.workspace_growth_pending());
        assert(b.w_.admitted_history_ceiling==155648 && b.w_.admitted_prefill_max_rows==128);
        assert(b.w_.admitted_workspace_capacity==8*GiB && b.w_.admitted_execution_floor==8*GiB);
        // An unchanged bank can preserve its original committed profile,
        // but never while a canonical stager still owns bank children.
        bank->set_coverage(Bank::Required);
        auto stager=bank->try_begin_stager();assert(stager);
        b.workspace_growth_required_=450000;
        assert(b.abort_workspace_growth()==luce::common::WorkspaceReadiness::owner_draining);
        assert(b.workspace_growth_pending());stager.reset();
        assert(b.abort_workspace_growth()==luce::common::WorkspaceReadiness::ready);
        assert(b.w_.admitted_history_ceiling==155648 && b.w_.admitted_prefill_max_rows==128);
        // The last request can retire while abort is draining. Once idle,
        // maintenance must finish cancellation instead of ensuring the dead
        // request's450K bound (which may never fit physical headroom).
        b.warm_workspace_history_=8192;b.warm_workspace_rows_=128;
        b.workspace_growth_required_=450000;
        assert(b.shrink_idle_workspace());assert(!b.workspace_growth_pending());
        assert(b.w_.admitted_history_ceiling==155648 && b.w_.admitted_prefill_max_rows==128);
        // Never falsely clear ownership if no authenticated fallback fits.
        b.workspace_growth_required_=450000;
        assert(bank->resize_after_admission(7*GiB));
        assert(b.abort_workspace_growth()==luce::common::WorkspaceReadiness::profile_exhausted);
        assert(b.workspace_growth_pending());
        b.workspace_growth_required_=0;b.w_.admitted_history_ceiling=0;
        b.mandatory_workspace_provider_.reset();
        // A scheduler withdrawal cancels only its matching pre-slot image
        // identity. Exercise the actual engine callback and physical-bank
        // fallback metadata without loading a model or creating a backend.
        auto pending_bank=Bank::create_pinned(pool,8*GiB);
        b.mandatory_workspace_provider_=std::make_shared<luce::common::MandatoryWorkspaceCudaProvider>(pending_bank,4096,pool);
        b.operating_profiles_.clear();
        b.operating_profiles_.push_back(proof(155648,128,8*GiB));
        b.w_.admitted_history_ceiling=131072;b.w_.admitted_prefill_max_rows=512;
        b.w_.admitted_workspace_capacity=10*GiB;b.workspace_growth_required_=150000;
        luce::common::PagedKvPool kv(16,2,2);
        luce::common::DeepSeek4SeqEngine engine(b,kv,32,2);
        engine.workspace_growth_owner_request_=11;
        engine.cancel_pending_admission(22);
        assert(engine.workspace_growth_owner_request_==11 && b.workspace_growth_pending());
        engine.cancel_pending_admission(11);
        assert(!b.workspace_growth_pending() && !engine.workspace_abort_pending_);
        assert(engine.workspace_growth_owner_request_==0);
        assert(b.w_.admitted_history_ceiling==155648 && b.w_.admitted_prefill_max_rows==128);
        engine.cancel_pending_admission(11); // Duplicate withdrawal is harmless.
        engine.workspace_growth_owner_slot_=0;
        engine.workspace_growth_owner_request_=11;
        b.workspace_growth_required_=150000;
        engine.cancel_pending_admission(11);
        assert(b.workspace_growth_pending()); // Slot retirement owns admitted requests.
        engine.workspace_growth_owner_slot_=-1;engine.workspace_growth_owner_request_=0;
        b.workspace_growth_required_=0;b.w_.admitted_history_ceiling=0;
        b.mandatory_workspace_provider_.reset();
        // Nonadaptive fixtures remain runnable, even without admittedhistory.
        assert(b.workspace_execution_ready(450000));
    }
};
}
int main() {
    ds41_fixture::PagedEngineFixtureAccess::check();
    ds41_fixture::PagedEngineFixtureAccess::check_phase_qualification();
    ds41_fixture::PagedEngineFixtureAccess::check_quiet_idle_workspace();
    ds41_fixture::PagedEngineFixtureAccess::check_optional_row_upgrade();
    ds41_fixture::PagedEngineFixtureAccess::check_image_only_cancellation();
    std::cout<<"PASS asynchronous proof mailbox, cached covering profiles, phase vision and failed proof lifecycle\n";
}
