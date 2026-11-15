// CPU-only actual engine boundary + stager child retirement. No model/HIP work.
#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/deepseek4_seq_engine.h"
#include "deepseek4/adaptive_prefill_stager.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-cpu.h"
#include <cassert>
namespace ds41_fixture {
struct PagedEngineFixtureAccess {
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
int main(){ds41_fixture::PagedEngineFixtureAccess::check();}
