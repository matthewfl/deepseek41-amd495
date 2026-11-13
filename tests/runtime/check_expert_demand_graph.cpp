// Real GGML dispatch with deliberately unmapped expert groups. Both canonical
// prefill GEMMs (including fusion) and the typed decode FFN must demand-restore.
#include "deepseek4/adaptive_mixed_registry.h"
#include "ggml-alloc.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
using namespace luce::common;
using Registry = luce::deepseek4::AdaptiveMixedRegistry;

int main() {
    constexpr int dim=512, inter=512, experts=8, routes=6;
    assert(hipSetDevice(0)==hipSuccess);
    auto backend=ggml_backend_cuda_init(0);
    assert(backend);
    ggml_init_params params{};
    params.mem_size=128*ggml_tensor_overhead()+ggml_graph_overhead_custom(128,false);
    params.no_alloc=true;
    auto ctx=ggml_init(params);
    auto gate=ggml_new_tensor_3d(ctx,GGML_TYPE_IQ2_XXS,dim,inter,experts);
    auto up=ggml_new_tensor_3d(ctx,GGML_TYPE_IQ2_XXS,dim,inter,experts);
    auto down=ggml_new_tensor_3d(ctx,GGML_TYPE_Q2_K,inter,dim,experts);
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,1);
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,routes,1);
    auto weights=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,routes,1);
    auto shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,1);
    auto pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,experts,6);
    auto formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,experts);
    auto profile_pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,3*experts,6);
    auto profile_formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,3*experts);
    auto profile_rows=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,GGML_DS41_SAMPLE_ROW_WORDS,1);
    auto profile_journal=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,2*experts);
    auto flat=ggml_reshape_3d(ctx,x,dim,1,1);
    auto g=ggml_mul_mat_id(ctx,gate,flat,ids);
    auto u=ggml_mul_mat_id(ctx,up,flat,ids);
    auto hidden=ggml_swiglu_ds4_split(ctx,g,u,10.f);
    auto canonical=ggml_ds4_moe_fused_combine_shared(ctx,
        ggml_mul_mat_id(ctx,down,hidden,ids),weights,shared);
    auto typed=ggml_ds41_adaptive_ffn(ctx,x,ids,weights,pointers,formats,shared,inter,10.f);
    auto profiled=ggml_ds41_profiled_ffn(ctx,x,ids,weights,profile_pointers,profile_formats,
        shared,inter,10.f,experts,profile_journal,profile_rows,nullptr,0,0);
    auto profile_graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(profile_graph,profiled);
    auto graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,canonical);
    ggml_build_forward_expand(graph,typed);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    assert(buffer);
    auto pool=PinnedOwnerPool::create(8u<<20);
    std::array<size_t,3> bytes{gate->nb[2],up->nb[2],down->nb[2]};
    auto arena=std::make_shared<VmmExpertArena>(0,experts,2,bytes,true,pool);
    PinnedExpertBudget baseline_budget(arena->group_bytes()*arena->group_count());
    // Deterministic real quantized payloads, identical on every restoration.
    auto load=[&](int,size_t group) {
        assert(hipSetDevice(0)==hipSuccess);
        return arena->load(baseline_budget,group,[&](size_t slot,void *dest,size_t n) {
            std::mt19937 random(unsigned(495+slot+group*13));
            std::vector<unsigned char> payload(n);
            for(auto &v:payload) v=static_cast<unsigned char>(random());
            const auto type=slot==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
            const size_t block=ggml_type_size(type);
            const auto scale=ggml_fp32_to_fp16(.004f);
            for(size_t offset=0;offset<n;offset+=block) {
                const size_t scale_at=slot==2?block-4:0;
                std::memcpy(payload.data()+offset+scale_at,&scale,2);
                if(slot==2) std::memcpy(payload.data()+offset+block-2,&scale,2);
            }
            assert(hipMemcpy(dest,payload.data(),n,hipMemcpyHostToDevice)==hipSuccess);
        });
    };
    auto catalog=VmmBaselineCatalog::create_pinned(pool,load);
    for(size_t group=0;group<arena->group_count();++group)
        catalog->adopt(0,group,load(0,group));
    catalog->start();
    gate->data=arena->projection_base(0);
    up->data=arena->projection_base(1);
    down->data=arena->projection_base(2);
    std::vector<uintptr_t> table(6*experts);
    for(int slot=0;slot<3;++slot)
        for(int expert=0;expert<experts;++expert)
            table[slot*experts+expert]=reinterpret_cast<uintptr_t>(arena->projection_base(slot))+
                size_t(expert)*bytes[slot];
    ggml_backend_tensor_set(pointers,table.data(),0,table.size()*sizeof(uintptr_t));
    std::vector<uint8_t> codecs(experts,16);
    ggml_backend_tensor_set(formats,codecs.data(),0,codecs.size());
    auto registry=Registry::create_pinned(dim,inter,experts,0,
        [](int,int,auto &)->std::shared_ptr<PinnedExpertStorage>{throw std::logic_error("unused");},
        0,false,false);
    registry->bind_layer(0,pointers->data,formats->data,table,
        profile_pointers->data,profile_formats->data);
    registry->bind_baseline_catalog(catalog,2);
    registry->bind_demand_backend(backend);
    std::vector<float> input(dim,.03125f), shared_data(dim,.0625f);
    std::array<int32_t,routes> selected{0,1,2,3,4,5};
    std::array<float,routes> routing{.1f,.1f,.1f,.2f,.2f,.3f};
    ggml_backend_tensor_set(x,input.data(),0,dim*sizeof(float));
    ggml_backend_tensor_set(shared,shared_data.data(),0,dim*sizeof(float));
    ggml_backend_tensor_set(ids,selected.data(),0,sizeof(selected));
    ggml_backend_tensor_set(weights,routing.data(),0,sizeof(routing));
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    std::vector<float> expected(dim), actual(dim), decoded(dim);
    ggml_backend_tensor_get(canonical,expected.data(),0,dim*sizeof(float));
    ggml_backend_synchronize(backend);
    // Unpublished optional candidates must be freed on pressure even while
    // serving is idle; otherwise their retained bytes prevent baseline relief.
    registry->candidate_budget().set_limit(1u<<20);
    auto candidate=PinnedExpertStorage::allocate_and_fill(registry->candidate_budget(),bytes,
        [](size_t,void *dest,size_t n){std::memset(dest,0,n);});
    assert(registry->submit_compact_candidate(0,0,std::move(candidate),0,""));
    assert(registry->stats().ready==1);
    auto mandatory=MandatoryWorkspaceBank::create_pinned(pool,1u<<20);
    registry->bind_mandatory_workspace(mandatory);
    registry->notify_pressure({true,false,0,PressureReason::moderate});
    assert(!mandatory->snapshot().paused);
    // Ordinary pressure pauses optional promotions, never the execution
    // workspace promise needed to finish the foreground request and drain.
    auto permit=mandatory->try_acquire(4096,MandatoryWorkspaceBank::Domain::Foreground);
    assert(permit);
    permit.reset();
    const auto release_deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while(registry->candidate_budget().stats()[0]) {
        assert(std::chrono::steady_clock::now()<release_deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    assert(registry->stats().ready==0);
    catalog->request_severe_reclaim(arena->group_bytes()*4);
    catalog->grant_reclaim_after_drain(); // Test has synchronized ALL GPU use.
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while(catalog->poll_status().missing_groups!=4) {
        assert(std::chrono::steady_clock::now()<deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    assert(registry->execution_ready() && !registry->baseline_ready());
    // Run the profile operator FIRST, without the canonical graph restoring
    // the missing pages on its behalf. Test all aliases against real VMM holes.
    for(uint64_t profile : {0,1,2}) {
        if(profile) {
            catalog->request_severe_reclaim(arena->group_bytes()*4);
            catalog->grant_reclaim_after_drain();
            const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while(catalog->poll_status().missing_groups!=4) {
                assert(std::chrono::steady_clock::now()<until);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        ds41_sample_row row{991,65536,1,1,profile};
        std::vector<uint64_t> zero(2*experts);
        ggml_backend_tensor_set(profile_rows,&row,0,sizeof(row));
        ggml_backend_tensor_set(profile_journal,zero.data(),0,zero.size()*8);
        assert(ggml_backend_graph_compute(backend,profile_graph)==GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(profiled,decoded.data(),0,dim*sizeof(float));
        assert(catalog->poll_status().missing_groups==1);
        for(int i=0;i<dim;++i)assert(std::isfinite(decoded[i])&&std::abs(decoded[i]-expected[i])<1e-4f);
    }
    registry->maintenance_state()->foreground=1;
    auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
    // Speculation journals observations without demanding or pinning a whole
    // model roster. Missing, unrelated groups remain unloaded across the scope.
    catalog->request_severe_reclaim(arena->group_bytes()*4);
    catalog->grant_reclaim_after_drain();
    const auto evicted=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while(catalog->poll_status().missing_groups!=4) {
        assert(std::chrono::steady_clock::now()<evicted);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    auto transaction=registry->begin_speculation_transaction(stream,pool,nullptr,0);
    assert(catalog->poll_status().missing_groups==4);
    registry->before_graph(stream,true,-1,true);
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    registry->after_graph(stream,true);
    assert(registry->commit_owner_freeze_journal(stream,1));
    transaction.reset();
    registry->maintenance_state()->foreground=0;
    ggml_backend_tensor_get(canonical,actual.data(),0,dim*sizeof(float));
    ggml_backend_tensor_get(typed,decoded.data(),0,dim*sizeof(float));
    assert(catalog->poll_status().missing_groups==1); // Unrouted experts stay evicted.
    for(int i=0;i<dim;++i) {
        assert(std::isfinite(actual[i]) && std::isfinite(decoded[i]));
        assert(actual[i]==expected[i]);
        assert(std::abs(decoded[i]-expected[i])<1e-4f);
    }
    assert(ggml_backend_cuda_set_expert_demand_provider(backend,{}));
    registry->shutdown_maintenance();
    registry.reset();
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::cout << "PASS canonical/fused and typed GGML demand-restored experts; outputs unchanged\n";
}
