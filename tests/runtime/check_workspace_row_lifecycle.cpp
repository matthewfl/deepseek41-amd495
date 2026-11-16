#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/deepseek4_seq_engine.h"
#include "deepseek4/adaptive_mixed_registry.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-cuda.h"
#include <cassert>
#include <iostream>
extern "C" void ds41_fixture_completed_q8_memo(ggml_backend_t);
extern "C" size_t ds41_fixture_q8_memos(ggml_backend_t);
namespace ds41_fixture {
struct PagedEngineFixtureAccess {
    using Backend=luce::common::DeepSeek4Backend;
    using Profile=Backend::OperatingWorkspaceProfile;
    static Profile proof(uint32_t history,int rows,uint64_t capacity,bool images=false) {
        Profile p;p.history=history;p.rows=rows;p.capacity=capacity;
        p.execution.complete=true;p.execution.execution_floor=capacity;
        p.execution.image_prefill_topologies=images;
        p.execution.history_ceiling=history;p.execution.maximum_prefill_rows=rows;
        return p;
    }
    static void check_bulk_recovery_after_decode_history() {
        using namespace luce::common;
        DeepSeek4BackendConfig config;config.max_ctx=32768;config.chunk=8192;
        Backend b(config);b.backend_=ggml_backend_cuda_init(0);assert(b.backend_);
        auto registry=std::make_shared<luce::deepseek4::AdaptiveMixedRegistry>(256,256,1,1u<<20,
            [](int,int,PinnedExpertBudget &)->std::shared_ptr<PinnedExpertStorage>{
                throw std::runtime_error("funded phase recovery must not load experts");},0,false,false);
        b.w_.adaptive_runtime=registry;
        auto bank=MandatoryWorkspaceBank::create_pinned(registry->owner_metadata_pool(),1u<<20);
        b.mandatory_workspace_provider_=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,4096,registry->owner_metadata_pool());
        assert(ggml_backend_cuda_set_workspace_provider(b.backend_,b.mandatory_workspace_provider_));
        b.mandatory_workspace_bound_=true;registry->bind_mandatory_workspace(bank);
        b.w_.admitted_history_ceiling=32768;b.w_.admitted_prefill_max_rows=4096;
        b.w_.admitted_workspace_capacity=1u<<20;b.w_.admitted_execution_floor=1u<<20;
        b.warm_workspace_history_=8192;b.warm_workspace_rows_=8192;
        b.operating_profiles_={proof(32768,4096,262144),proof(16384,8192,524288),proof(32768,8192,2u<<20)};
        // A previous decode's speculative 32K history does not invalidate the
        // already funded 8K-row/16K-history bulk proof.
        auto recovery=b.cached_prefill_workspace_row_upgrade(16384,bank->snapshot().capacity);
        assert(recovery && recovery->history==16384 && recovery->rows==8192);
        assert(b.discover_prefill_workspace_rows(16384,false));
        b.forecast_prefill_workspace(16384,false);
        assert(registry->maintenance_snapshot().future_workspace_reserved==0);
        assert(b.ensure_workspace_history(16384,false,true,true)==WorkspaceReadiness::ready);
        assert(b.w_.admitted_history_ceiling==16384 && b.w_.admitted_prefill_max_rows==8192);
        assert(bank->snapshot().capacity==(1u<<20)); // Retain actual funding.
        // Real canonical peers prevent an unsafe history reduction. Construct
        // their scheduler without numerical target setup, as in the KV fixture.
        PagedKvPool kv(512,4,128);
        b.w_.adaptive_runtime.reset();
        b.seq_engine_=std::make_unique<DeepSeek4SeqEngine>(b,kv,32768,256);
        b.w_.adaptive_runtime=registry;
        auto &engine=*b.seq_engine_;engine.adaptive_paged_=true;
        auto peer=engine.slots_.admit(781,{1},SamplerCfg{});assert(peer.status==SeqEngine::AdmitResult::Status::admitted);
        engine.slots_.slot(peer.slot).phase=SeqSlotPhase::decode;
        engine.slots_.slot(peer.slot).cur_pos=20000;
        b.w_.admitted_history_ceiling=32768;b.w_.admitted_prefill_max_rows=4096;
        assert(b.workspace_transition_demand(16384,false).history==20016);
        assert(!b.cached_prefill_workspace_row_upgrade(16384,bank->snapshot().capacity));
        assert(b.ensure_workspace_history(16384,false,true,true)==WorkspaceReadiness::ready);
        assert(b.w_.admitted_history_ceiling==32768 && b.w_.admitted_prefill_max_rows==4096);
        // Canonical gathered-prefill peers are covered too, rather than only
        // counting decoders. Slot retirement removes the demand immediately.
        engine.slots_.slot(peer.slot).phase=SeqSlotPhase::prefill;
        engine.slots_.slot(peer.slot).prompt_len=24000;
        assert(b.workspace_transition_demand(16384,false).history>20000);
        assert(!b.cached_prefill_workspace_row_upgrade(16384,bank->snapshot().capacity));
        engine.slots_.retire(peer.slot);
        assert(b.workspace_transition_demand(16384,false).history==16384);
        assert(b.ensure_workspace_history(16384,false,true,true)==WorkspaceReadiness::ready);
        assert(b.w_.admitted_history_ceiling==16384 && b.w_.admitted_prefill_max_rows==8192);
        b.seq_engine_.reset();
    }
    static void check_kernel_pool_lifecycle() {
        using namespace luce::common;
        DeepSeek4BackendConfig config;config.max_ctx=32768;config.chunk=2048;
        Backend b(config);b.backend_=ggml_backend_cuda_init(0);assert(b.backend_);
        auto registry=std::make_shared<luce::deepseek4::AdaptiveMixedRegistry>(256,256,1,1u<<20,
            [](int,int,PinnedExpertBudget &)->std::shared_ptr<PinnedExpertStorage>{
                throw std::runtime_error("kernel policy fixture must not load experts");},0,false,false);
        b.w_.adaptive_runtime=registry;
        auto bank=MandatoryWorkspaceBank::create_pinned(registry->owner_metadata_pool(),1u<<20);
        b.mandatory_workspace_provider_=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,4096,registry->owner_metadata_pool());
        assert(ggml_backend_cuda_set_workspace_provider(b.backend_,b.mandatory_workspace_provider_));
        b.mandatory_workspace_bound_=true;registry->bind_mandatory_workspace(bank);
        assert(ggml_backend_cuda_set_eager_pool_budget(b.backend_,
            std::make_shared<ggml_cuda_eager_pool_budget>(b.mandatory_workspace_provider_,4096)));
        b.w_.admitted_kernel_pool_bytes=4096;
        b.w_.admitted_workspace_capacity=1u<<20;b.w_.admitted_execution_floor=1u<<20;
        b.w_.admitted_history_ceiling=8192;b.w_.admitted_prefill_max_rows=512;
        b.warm_workspace_history_=8192;b.warm_workspace_rows_=512;
        auto small=proof(8192,512,65536);small.execution.kernel_pool_bytes=4096;
        auto large=proof(32768,2048,69632);large.execution.kernel_pool_bytes=8192;
        b.operating_profiles_={small,large};
        // A completed graph can leave this exact MMVQ memo owner in the
        // backend after all model graph borrowers retire. Policy resize must
        // reject it until the production owner-control path explicitly retires
        // completed memos; freezing alone cannot make this owner disappear.
        ds41_fixture_completed_q8_memo(b.backend_);
        ggml_cuda_eager_pool_stats held{};
        assert(ggml_backend_cuda_get_eager_pool_stats(b.backend_,&held) && held.active_charge>0);
        assert(!ggml_backend_cuda_resize_eager_pool_budget(b.backend_,4096,8192));
        assert(ds41_fixture_q8_memos(b.backend_)==1);
        // The actual geometry transaction must fund/install the larger policy;
        // the cached proof remains raw rather than adopting installed state.
        assert(b.ensure_workspace_history(8193,false,true)==WorkspaceReadiness::ready);
        ggml_cuda_eager_pool_stats stats{};
        assert(ggml_backend_cuda_get_eager_pool_stats(b.backend_,&stats) && stats.limit==8192);
        assert(!stats.active_charge && ds41_fixture_q8_memos(b.backend_)==0);
        assert(b.w_.admitted_history_ceiling==32768 && b.w_.admitted_kernel_pool_bytes==8192);
        assert(b.operating_profiles_[0].execution.kernel_pool_bytes==4096);
        auto same_geometry=large;same_geometry.execution.kernel_pool_bytes=12288;
        same_geometry.execution.execution_floor+=4096;same_geometry.capacity+=4096;
        b.operating_profiles_[1]=same_geometry;b.workspace_growth_required_=32768;
        assert(b.ensure_workspace_history(32768,false,true)==WorkspaceReadiness::ready);
        assert(ggml_backend_cuda_get_eager_pool_stats(b.backend_,&stats) && stats.limit==12288);
        auto retained=b.workspace_profile_for_phase(small,false);
        assert(retained.execution.kernel_pool_bytes==12288 && retained.execution.execution_floor==73728);
        // Late immutable receipts are consumed with current fixed charge,
        // without treating a different pool as a permanent proof failure.
        std::promise<std::vector<Backend::OperatingWorkspaceProfile>> promise;
        b.workspace_proof_job_=promise.get_future();promise.set_value({small});
        assert(b.poll_workspace_profiles());
        assert(b.operating_profiles_.back().execution.kernel_pool_bytes==4096);
        assert(b.workspace_failed_proofs_.empty());
        // Explicit idle pressure shrink uses the same frozen commit lifecycle.
        b.growing_workspace_=b.workspace_profile_for_phase(small,false,false);
        b.workspace_growth_required_=8192;
        registry->begin_optional_owner_control_transition(0);
        b.workspace_growth_active_=true;b.workspace_growth_existing_bank_only_=true;b.workspace_growth_idle_shrink_=true;
        assert(!b.workspace_execution_ready(1));
        assert(b.ensure_workspace_history(8192,false,false,true)==WorkspaceReadiness::ready);
        assert(ggml_backend_cuda_get_eager_pool_stats(b.backend_,&stats) && stats.limit==4096);
        assert(b.w_.admitted_history_ceiling==8192 && b.w_.admitted_kernel_pool_bytes==4096);
        assert(bank->snapshot().capacity==65536 && !b.workspace_growth_pending());
        // An uncommitted larger receipt cannot change policy on cancellation.
        registry->begin_optional_owner_control_transition(0);
        b.workspace_growth_active_=true;b.workspace_growth_required_=32768;b.growing_workspace_=large;
        b.operating_profiles_.clear();
        assert(b.abort_workspace_growth()==WorkspaceReadiness::profile_exhausted);
        assert(!registry->execution_ready() && b.workspace_growth_pending());
        b.operating_profiles_.push_back(small);
        assert(b.abort_workspace_growth()==WorkspaceReadiness::ready);
        assert(ggml_backend_cuda_get_eager_pool_stats(b.backend_,&stats) && stats.limit==4096);
        assert(b.workspace_execution_ready(8192) && !b.workspace_execution_ready(32768));
    }
    static void check_paged_workspace_lifecycle(bool funded) {
        using namespace luce::common;
        DeepSeek4BackendConfig config;config.max_ctx=1024;config.max_concurrency=4;
        Backend b(config);b.backend_=ggml_backend_cuda_init(0);assert(b.backend_);
        auto registry=std::make_shared<luce::deepseek4::AdaptiveMixedRegistry>(256,256,1,1u<<20,
            [](int,int,PinnedExpertBudget &)->std::shared_ptr<PinnedExpertStorage>{
                throw std::runtime_error("KV fixture must not load experts");},0,false,false);
        b.w_.adaptive_runtime=registry;
        b.w_.n_layer=1;b.w_.head_dim=512;b.w_.n_indexer_head_dim=128;b.w_.n_swa=128;
        b.w_.compress_ratios={1};b.w_.layers.resize(1);
        auto metadata=registry->owner_metadata_pool();
        const auto sample=LinuxPressureProbe{}.sample();
        const uint64_t capacity=funded?(16u<<20):std::min(sample.available,sample.cgroup_headroom);
        auto bank=MandatoryWorkspaceBank::create_pinned(metadata,capacity);
        b.mandatory_workspace_provider_=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,4096,metadata);
        assert(ggml_backend_cuda_set_workspace_provider(b.backend_,b.mandatory_workspace_provider_));
        b.mandatory_workspace_bound_=true;
        registry->bind_mandatory_workspace(bank);
        assert(create_deepseek4_paged_cache(b.backend_,b.w_,4,1024,2,b.paged_cache_));
        const auto old=size_deepseek4_paged_cache_allocation(b.w_,ggml_backend_get_default_buffer_type(b.backend_),4,1024,2);
        b.w_.admitted_paged_pool_bytes=old;b.workspace_fixed_bytes_=old;
        b.w_.admitted_workspace_capacity=capacity;b.w_.admitted_execution_floor=capacity-old;
        b.w_.admitted_history_ceiling=8192;b.w_.admitted_prefill_max_rows=1280;
        auto original=proof(8192,1280,capacity);original.execution.execution_floor=capacity-old;
        b.operating_profiles_={original};
        auto *pool=b.paged_cache_.pool.get();
        // Real scheduler state, without numerical model/transport setup. Its
        // production admission/control/cancellation methods are exercised below.
        b.w_.adaptive_runtime.reset();
        DeepSeek4SeqEngine engine(b,*pool,1024,8);
        b.w_.adaptive_runtime=registry;engine.adaptive_paged_=true;engine.paged_block_limit_=32;
        b.publish_foreground_handle(); // Real admission requires the published backend activity handle.
        PagedKvSequenceHandle handle;
        assert(pool->acquire_reserved(900,256,handle)==PagedKvStatus::Ok);
        assert(pool->append(handle,256));
        PagedKvPrefix prefix;PagedKvPrefixCopy copy;
        assert(pool->retain_prefix(handle,256,prefix,copy)==PagedKvStatus::Ok);
        assert(pool->release(handle)==PagedKvStatus::Ok);
        const auto next=size_deepseek4_paged_cache_allocation(b.w_,ggml_backend_get_default_buffer_type(b.backend_),4,1024,8);
        // Keep a real unrelated owner live: shrinking must never erase its charge.
        auto unrelated=bank->try_acquire(4096,MandatoryWorkspaceBank::Domain::Foreground);
        assert(unrelated);
        registry->begin_optional_owner_control_transition(next);
        b.paged_workspace_growth_blocks_=8;b.paged_workspace_growth_capacity_=capacity+next;
        b.paged_workspace_growth_started_=std::chrono::steady_clock::now();
        engine.workspace_growth_owner_slot_=-1;engine.workspace_growth_owner_request_=917;
        assert(!b.workspace_execution_ready(1));
        if(funded) {
            // Generic registry.execution_ready is false during this transition.
            // Admission MUST service its pending owner before that guard.
            assert(!registry->execution_ready());
            (void)engine.admit_slot(917,{},SamplerCfg{});
            assert(!b.workspace_growth_pending());
            assert(b.paged_cache_.plan.physical_blocks==8 && b.paged_cache_.plan.slots==4);
            assert(b.paged_cache_.pool.get()==pool && prefix.valid());
            assert(b.w_.admitted_paged_pool_bytes==next && b.workspace_fixed_bytes_==next);
            assert(bank->snapshot().capacity==capacity-old+next);
            assert(b.operating_profiles_[0].capacity==capacity-old+next);
            assert(!b.workspace_growth_pending());
            const auto larger=size_deepseek4_paged_cache_allocation(b.w_,ggml_backend_get_default_buffer_type(b.backend_),4,1024,16);
            registry->begin_optional_owner_control_transition(larger);
            b.paged_workspace_growth_blocks_=16;b.paged_workspace_growth_capacity_=bank->snapshot().capacity+larger;
            b.paged_workspace_growth_started_=std::chrono::steady_clock::now();
            engine.workspace_growth_owner_request_=918;
            engine.service_workspace_control(nullptr,false);
            assert(!b.workspace_growth_pending() && b.paged_cache_.plan.physical_blocks==16);
            // Retained prefix IDs prevent shrinking under their actual high-water mark.
            assert(b.resize_paged_workspace(1)==WorkspaceReadiness::profile_exhausted);
            assert(b.paged_cache_.plan.physical_blocks==16);
            prefix.reset();
            assert(b.resize_paged_workspace(1)==WorkspaceReadiness::ready);
            assert(b.paged_cache_.plan.physical_blocks==1 && pool->max_sequences()==4);
        } else {
            (void)engine.admit_slot(917,{},SamplerCfg{});
            assert(b.workspace_growth_pending());
            assert(b.paged_cache_.plan.physical_blocks==2 && b.w_.admitted_paged_pool_bytes==old);
            assert(bank->snapshot().capacity==capacity && b.workspace_fixed_bytes_==old);
            engine.cancel_pending_admission(917); // No admitted slot exists yet.
            assert(!b.workspace_growth_pending() && !registry->mtp_transition_quiescent());
            assert(b.workspace_execution_ready(1));
            assert(engine.workspace_growth_owner_request_==0);
            assert(b.paged_cache_.pool.get()==pool && prefix.valid());
        }
        unrelated.reset();prefix.reset();
    }
    static void check_forecast_after_mandatory_control() {
        using namespace luce::common;
        DeepSeek4BackendConfig config;config.max_ctx=131072;config.chunk=2048;
        Backend b(config);b.backend_=ggml_backend_cuda_init(0);assert(b.backend_);
        // Construct the real scheduler before attaching the fake-numerics
        // registry: this test needs no gathered transport or model geometry.
        PagedKvPool kv(16,1,1);
        DeepSeek4SeqEngine engine(b,kv,131072,1024);
        auto registry=std::make_shared<luce::deepseek4::AdaptiveMixedRegistry>(256,256,1,1u<<20,
            [](int,int,PinnedExpertBudget &) -> std::shared_ptr<PinnedExpertStorage> {
                throw std::runtime_error("forecast ordering must not load an expert");
            },0,false,false);
        b.w_.adaptive_runtime=registry;
        const auto sample=LinuxPressureProbe{}.sample();
        const uint64_t available=std::min(sample.available,sample.cgroup_headroom);
        assert(available>(9ull<<30));
        const uint64_t capacity=available-(9ull<<30); // Existing bank is funded.
        auto pool=PinnedOwnerPool::create(1u<<20);
        auto bank=MandatoryWorkspaceBank::create_pinned(pool,capacity);
        b.mandatory_workspace_provider_=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,4096,pool);
        registry->bind_mandatory_workspace(bank);
        b.warm_workspace_history_=8192;b.warm_workspace_rows_=1280;
        b.w_.admitted_history_ceiling=8192;b.w_.admitted_prefill_max_rows=1280;
        b.w_.admitted_workspace_capacity=capacity;b.w_.admitted_execution_floor=capacity;
        b.operating_profiles_={proof(16384,2048,capacity),proof(16385,2048,capacity+(16ull<<30))};
        engine.adaptive_slot_generation_[0]=7;
        DeepSeek4SeqEngine::PendingImage pending;
        pending.slot=0;pending.adaptive_bulk=true;pending.staged.prefix=16384;
        engine.pending_images_.push_back(std::move(pending));
        assert(!b.workspace_execution_ready(8193));
        engine.service_workspace_control(nullptr,false); // Real mandatory ensure clears forecast.
        assert(b.workspace_execution_ready(8193));
        assert(b.w_.admitted_history_ceiling==16384 && !b.workspace_growth_pending());
        assert(bank->snapshot().capacity==capacity); // Future promise is not geometry/credit.
        assert(registry->maintenance_snapshot().future_workspace_reserved==(16ull<<30));
        // Completion and slot reuse are re-read on refresh, not retained via a
        // pointer captured before the control call.
        engine.pending_images_.clear();
        engine.service_workspace_control(nullptr,false);
        assert(registry->maintenance_snapshot().future_workspace_reserved==0);
        assert(engine.workspace_forecast_owner_.slot==-1);
    }
    static void check_workspace_forecast(bool funded) {
        luce::common::DeepSeek4BackendConfig config;config.max_ctx=131072;config.chunk=2048;
        Backend b(config);b.backend_=ggml_backend_cuda_init(0);assert(b.backend_);
        auto registry=std::make_shared<luce::deepseek4::AdaptiveMixedRegistry>(256,256,1,1u<<20,
            [](int,int,luce::common::PinnedExpertBudget &) -> std::shared_ptr<luce::common::PinnedExpertStorage> {
                throw std::runtime_error("workspace forecast must not load an expert on its owner");
            },0,false,false);
        b.w_.adaptive_runtime=registry;
        auto pool=luce::common::PinnedOwnerPool::create(1u<<20);
        const auto sample=luce::common::LinuxPressureProbe{}.sample();
        const size_t capacity=funded ? 1u<<20 : std::min(sample.available,sample.cgroup_headroom);
        auto bank=luce::common::MandatoryWorkspaceBank::create_pinned(pool,capacity);
        b.mandatory_workspace_provider_=std::make_shared<luce::common::MandatoryWorkspaceCudaProvider>(bank,4096,pool);
        registry->bind_mandatory_workspace(bank);
        b.warm_workspace_history_=16384;b.warm_workspace_rows_=2048;
        b.w_.admitted_history_ceiling=16384;b.w_.admitted_prefill_max_rows=2048;
        b.w_.admitted_workspace_capacity=capacity;b.w_.admitted_execution_floor=capacity;
        b.operating_profiles_={proof(131072,2048,capacity+(1u<<20))};
        assert(b.workspace_execution_ready(8192));
        b.w_.admitted_vision_workspace_bytes=luce::common::DS41_VISION_WORKSPACE_BYTES;
        b.w_.admitted_prefill_image_topologies=false;
        assert(!b.workspace_execution_ready(8192,true)); // encoder allowance is not an image graph proof
        b.w_.admitted_prefill_image_topologies=true;
        assert(b.workspace_execution_ready(8192,true));
        b.w_.admitted_prefill_image_topologies=false;b.w_.admitted_vision_workspace_bytes=0;
        b.forecast_prefill_workspace(131072,false);
        assert(registry->baseline_ready() && !registry->mtp_transition_quiescent());
        assert(b.workspace_execution_ready(8192)); // existing inference is never frozen
        assert(!b.workspace_execution_ready(131072)); // promise is not geometry
        assert(b.w_.admitted_history_ceiling==16384 && b.w_.admitted_prefill_max_rows==2048);
        auto snapshot=registry->maintenance_snapshot();
        if(funded) {
            assert(bank->snapshot().capacity==capacity+(1u<<20));
            assert(snapshot.future_workspace_reserved==0);
        } else {
            // This is deliberately unmaterialized logical overcommit, not an
            // assertion that this much GPU payload could actually be allocated.
            assert(bank->snapshot().capacity==capacity);
            assert(snapshot.future_workspace_reserved==(1u<<20));
            b.forecast_prefill_workspace(131072,false); // never accumulates copies
            assert(registry->maintenance_snapshot().future_workspace_reserved==(1u<<20));
        }
        // A committed row fallback bounds this owner's future full-history
        // promise too; repeated refresh must not resurrect the rejected tier.
        if(!funded) {
            b.workspace_forecast_row_ceiling_=512;
            b.operating_profiles_.push_back(proof(131072,512,capacity+4096));
            b.forecast_prefill_workspace(131072,false);
            assert(registry->maintenance_snapshot().future_workspace_reserved==4096);
        }
        const auto retained=bank->snapshot().capacity;
        b.forecast_prefill_workspace(0,false);
        assert(b.workspace_forecast_row_ceiling_==0);
        assert(registry->maintenance_snapshot().future_workspace_reserved==0);
        assert(bank->snapshot().capacity==retained);
        assert(b.workspace_execution_ready(8192) && !b.workspace_execution_ready(131072));
    }
    static void check_decode_fallback_retention(bool funded) {
        luce::common::DeepSeek4BackendConfig config;config.max_ctx=131072;config.chunk=2048;
        Backend b(config);b.backend_=ggml_backend_cuda_init(0);assert(b.backend_);
        auto registry=std::make_shared<luce::deepseek4::AdaptiveMixedRegistry>(256,256,1,1u<<20,
            [](int,int,luce::common::PinnedExpertBudget &) -> std::shared_ptr<luce::common::PinnedExpertStorage> {
                throw std::runtime_error("cached row fallback must not load an expert");
            },0,false,false);
        b.w_.adaptive_runtime=registry;
        auto pool=luce::common::PinnedOwnerPool::create(1u<<20);
        const auto sample=luce::common::LinuxPressureProbe{}.sample();
        const size_t capacity=funded ? 1u<<20 : std::min(sample.available,sample.cgroup_headroom);
        auto bank=luce::common::MandatoryWorkspaceBank::create_pinned(pool,capacity);
        b.mandatory_workspace_provider_=std::make_shared<luce::common::MandatoryWorkspaceCudaProvider>(bank,4096,pool);
        registry->bind_mandatory_workspace(bank);
        b.warm_workspace_history_=8192;b.warm_workspace_rows_=1280;
        b.w_.admitted_history_ceiling=16384;b.w_.admitted_prefill_max_rows=2048;
        b.w_.admitted_workspace_capacity=capacity;b.w_.admitted_execution_floor=capacity;
        b.operating_profiles_={proof(16384,2048,131072),proof(32768,1280,262144)};
        assert((registry->workspace_growth_room().deficit==0)==funded);
        // The next decode token has only a smaller cached row proof. Quiet
        // funding retains its bank; a deficit releases only the amount needed.
        auto readiness=b.ensure_workspace_history(16385);
        for(int poll=0;readiness!=luce::common::WorkspaceReadiness::ready && poll<100;++poll) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            readiness=b.ensure_workspace_history(16385);
        }
        assert(readiness==luce::common::WorkspaceReadiness::ready);
        assert(b.w_.admitted_history_ceiling==32768 && b.w_.admitted_prefill_max_rows==1280);
        const auto retained=bank->snapshot().capacity;
        assert(funded ? retained==capacity : (retained<capacity && retained>524288));
        b.operating_profiles_.push_back(proof(32768,2048,524288));
        assert(b.ensure_workspace_history(8192,false,true,true)==luce::common::WorkspaceReadiness::ready);
        assert(b.w_.admitted_prefill_max_rows==2048);
        assert(bank->snapshot().capacity==retained);
        assert(!b.workspace_growth_pending() && !registry->mtp_transition_quiescent());
    }
    // Opt-in: real registry owner transitions and backend publication, no
    // model weights, expert reads, matmuls or graph sizing. Run under GPU lock.
    static void check_optional_row_lifecycle() {
        luce::common::DeepSeek4BackendConfig config;config.max_ctx=131072;config.chunk=2048;
        Backend b(config);
        b.backend_=ggml_backend_cuda_init(0);assert(b.backend_);
        auto registry=std::make_shared<luce::deepseek4::AdaptiveMixedRegistry>(256,256,1,1u<<20,
            [](int,int,luce::common::PinnedExpertBudget &) -> std::shared_ptr<luce::common::PinnedExpertStorage> {
                throw std::runtime_error("funded row upgrade must not load an expert");
            },0,false,false);
        b.w_.adaptive_runtime=registry;
        auto pool=luce::common::PinnedOwnerPool::create(1u<<20);
        auto bank=luce::common::MandatoryWorkspaceBank::create_pinned(pool,1u<<20);
        b.mandatory_workspace_provider_=std::make_shared<luce::common::MandatoryWorkspaceCudaProvider>(bank,4096,pool);
        registry->bind_mandatory_workspace(bank);
        b.warm_workspace_history_=8192;b.warm_workspace_rows_=1280;
        b.w_.admitted_history_ceiling=16384;b.w_.admitted_prefill_max_rows=1280;
        b.w_.admitted_workspace_capacity=1u<<20;b.w_.admitted_execution_floor=1u<<20;
        b.operating_profiles_={proof(16384,1280,65536),proof(16384,2048,131072)};
        assert(!registry->mtp_transition_quiescent()); // Ordinary initial state.
        assert(b.ensure_workspace_history(8192,false,true,true)==luce::common::WorkspaceReadiness::ready);
        assert(b.w_.admitted_prefill_max_rows==2048 && b.w_.admitted_history_ceiling==16384);
        assert(bank->snapshot().capacity==(1u<<20));
        assert(!b.workspace_growth_pending() && !registry->mtp_transition_quiescent());
        // A stale/unfunded optional candidate cannot enter mandatory growth.
        b.w_.admitted_prefill_max_rows=1280;
        b.operating_profiles_={proof(16384,2048,2u<<20)};
        assert(b.ensure_workspace_history(8192,false,true,true)==luce::common::WorkspaceReadiness::ready);
        assert(b.w_.admitted_prefill_max_rows==1280 && bank->snapshot().capacity==(1u<<20));
        assert(!b.workspace_growth_pending() && !registry->mtp_transition_quiescent());
        // Cancellation uses the same existing owner lifecycle and leaves no
        // transition freeze or stale request demand behind.
        b.operating_profiles_={proof(16384,1280,65536),proof(16384,2048,131072)};
        registry->begin_optional_owner_control_transition(0);
        b.workspace_growth_active_=true;b.workspace_growth_existing_bank_only_=true;
        b.workspace_growth_required_=8192;b.growing_workspace_=proof(16384,2048,131072);
        assert(b.abort_workspace_growth()==luce::common::WorkspaceReadiness::ready);
        assert(!b.workspace_growth_pending() && !b.workspace_growth_existing_bank_only_);
        assert(!registry->mtp_transition_quiescent());
        assert(b.w_.admitted_prefill_max_rows==1280 && bank->snapshot().capacity==(1u<<20));
        assert(b.ensure_workspace_history(8192,false,true,true)==luce::common::WorkspaceReadiness::ready);
        assert(b.w_.admitted_prefill_max_rows==2048 && !b.workspace_growth_pending());
    }
 };
}
int main() {
    ds41_fixture::PagedEngineFixtureAccess::check_bulk_recovery_after_decode_history();
    ds41_fixture::PagedEngineFixtureAccess::check_kernel_pool_lifecycle();
    ds41_fixture::PagedEngineFixtureAccess::check_paged_workspace_lifecycle(true);
    ds41_fixture::PagedEngineFixtureAccess::check_paged_workspace_lifecycle(false);
    ds41_fixture::PagedEngineFixtureAccess::check_forecast_after_mandatory_control();
    ds41_fixture::PagedEngineFixtureAccess::check_workspace_forecast(true);
    ds41_fixture::PagedEngineFixtureAccess::check_workspace_forecast(false);
    ds41_fixture::PagedEngineFixtureAccess::check_optional_row_lifecycle();
    ds41_fixture::PagedEngineFixtureAccess::check_decode_fallback_retention(true);
    ds41_fixture::PagedEngineFixtureAccess::check_decode_fallback_retention(false);
    std::cout<<"PASS actual funded row owner transition, publication and stale funding rejection\n";
}
