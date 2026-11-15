#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/deepseek4_seq_engine.h"
#include "deepseek4/adaptive_mixed_registry.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-cuda.h"
#include <cassert>
#include <iostream>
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
        const auto retained=bank->snapshot().capacity;
        b.forecast_prefill_workspace(0,false);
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
    ds41_fixture::PagedEngineFixtureAccess::check_forecast_after_mandatory_control();
    ds41_fixture::PagedEngineFixtureAccess::check_workspace_forecast(true);
    ds41_fixture::PagedEngineFixtureAccess::check_workspace_forecast(false);
    ds41_fixture::PagedEngineFixtureAccess::check_optional_row_lifecycle();
    ds41_fixture::PagedEngineFixtureAccess::check_decode_fallback_retention(true);
    ds41_fixture::PagedEngineFixtureAccess::check_decode_fallback_retention(false);
    std::cout<<"PASS actual funded row owner transition, publication and stale funding rejection\n";
}
