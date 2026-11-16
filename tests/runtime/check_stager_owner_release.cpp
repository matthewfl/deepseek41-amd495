// CPU-only actual engine boundary + stager child retirement. No model/HIP work.
#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/deepseek4_seq_engine.h"
#include "deepseek4/adaptive_prefill_stager.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-cpu.h"
#include <cassert>
namespace ds41_fixture {
struct PagedEngineFixtureAccess {
    static void check_live_phase_history() {
        using namespace luce::common;
        DeepSeek4BackendConfig cfg;cfg.max_ctx=32768;cfg.chunk=8192;
        DeepSeek4Backend backend(cfg);
        backend.backend_=ggml_backend_cpu_init();assert(backend.backend_);
        PagedKvPool kv(512,4,128);
        backend.seq_engine_=std::make_unique<DeepSeek4SeqEngine>(backend,kv,32768,256);
        auto &engine=*backend.seq_engine_;engine.adaptive_paged_=true;
        backend.w_.admitted_history_ceiling=32768;backend.w_.admitted_prefill_max_rows=4096;
        backend.warm_workspace_history_=8192;backend.warm_workspace_rows_=8192;
        auto proof=[](uint32_t history,int rows,uint64_t bytes) {
            DeepSeek4Backend::OperatingWorkspaceProfile p;
            p.history=history;p.rows=rows;p.capacity=bytes;
            p.execution.complete=true;p.execution.history_ceiling=history;
            p.execution.maximum_prefill_rows=rows;p.execution.execution_floor=bytes;
            p.execution.image_prefill_topologies=false;
            return p;
        };
        backend.operating_profiles_={proof(32768,4096,262144),proof(16384,8192,524288),proof(32768,8192,2u<<20)};
        assert(backend.cached_prefill_workspace_row_upgrade(16384,1u<<20));
        const auto peer=engine.slots_.admit(981,{1},SamplerCfg{});
        assert(peer.status==SeqEngine::AdmitResult::Status::admitted);
        auto &slot=engine.slots_.slot(peer.slot);
        slot.phase=SeqSlotPhase::decode;slot.cur_pos=20000;
        assert(backend.workspace_transition_demand(16384,false).history==20016);
        assert(!backend.cached_prefill_workspace_row_upgrade(16384,1u<<20));
        slot.phase=SeqSlotPhase::prefill;slot.prompt_len=24000;
        assert(backend.workspace_transition_demand(16384,false).history>20000);
        assert(!backend.cached_prefill_workspace_row_upgrade(16384,1u<<20));
        DeepSeek4SeqEngine::PendingImage pending;
        pending.slot=peer.slot;pending.adaptive_bulk=true;pending.staged.prefix=24000;
        engine.pending_images_.push_back(std::move(pending));
        // Unfinished bulk has no canonical gathered demand. Its future quantum
        // readmits separately; completed held-back tails do remain live.
        assert(backend.workspace_transition_demand(16384,false).history==16384);
        engine.pending_images_.back().staged.done=24000;
        assert(backend.workspace_transition_demand(16384,false).history==24001);
        engine.pending_images_.clear();engine.slots_.retire(peer.slot);
        assert(backend.workspace_transition_demand(16384,false).history==16384);
        assert(backend.cached_prefill_workspace_row_upgrade(16384,1u<<20));
        backend.seq_engine_.reset();
    }
    static void check() {
        using namespace luce::common;
        DeepSeek4BackendConfig cfg;cfg.max_ctx=128;
        DeepSeek4Backend backend(cfg);
        auto metadata=PinnedOwnerPool::create(1u<<20);
        auto bank=MandatoryWorkspaceBank::create_pinned(metadata,1u<<20);
        bank->set_coverage(MandatoryWorkspaceBank::Required);
        auto opaque=bank->try_reserve_opaque(4096);assert(opaque);
        auto cpu=ggml_backend_cpu_init();assert(cpu);
        {
            PagedKvPool kv(16,2,2);
            DeepSeek4SeqEngine engine(backend,kv,128,8);
            engine.adaptive_stager_=std::make_shared<AdaptivePrefillStager>(
                metadata,bank,cpu,0,backend.w_,128);
            assert(engine.workspace_control_boundary());
            auto permit=bank->try_begin_stager();assert(permit);
            auto child=AdaptivePrefillPinnedStorage::create(metadata,bank,permit,4096);
            permit.reset();
            assert(bank->snapshot().stager_generation!=0);
            assert(engine.adaptive_stager_->waiting_for_retired_payloads());
            assert(!engine.workspace_control_boundary());
            // Repeated scheduler polls cannot clear a live physical child.
            for(int i=0;i<100;++i)assert(!engine.workspace_control_boundary());
            // Actual CPU unmap refunds the child and ends the generation.
            // No graph execution or finished-job cleanup is required.
            child.reset();
            assert(bank->snapshot().stager_generation==0);
            assert(!engine.adaptive_stager_->waiting_for_retired_payloads());
            assert(engine.workspace_control_boundary());
            engine.adaptive_stager_.reset();
        }
        ggml_backend_free(cpu);
        bank->retire_opaque_after_context_destroy(std::move(opaque));
    }
};
}
int main(){ds41_fixture::PagedEngineFixtureAccess::check_live_phase_history();ds41_fixture::PagedEngineFixtureAccess::check();}
