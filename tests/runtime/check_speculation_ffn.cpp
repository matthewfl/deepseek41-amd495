// Bounded speculative verifier FFN: numerical parity and per-row usage capture.
#include "deepseek4/adaptive_mixed_registry.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
static void check(int tokens,bool positioned) {
    constexpr int dim=5120,inter=2304;
    constexpr int experts=6,routes=6;
    auto backend=ggml_backend_cuda_init(0);assert(backend);
    ggml_init_params params{};params.mem_size=256*ggml_tensor_overhead()+ggml_graph_overhead_custom(256,false);params.no_alloc=true;
    auto ctx=ggml_init(params);assert(ctx);
    auto gate=ggml_new_tensor_3d(ctx,GGML_TYPE_IQ2_XXS,dim,inter,experts);
    auto up=ggml_new_tensor_3d(ctx,GGML_TYPE_IQ2_XXS,dim,inter,experts);
    auto down=ggml_new_tensor_3d(ctx,GGML_TYPE_Q2_K,inter,dim,experts);
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,tokens);
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,routes,tokens);
    auto weights=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,routes,tokens);
    auto shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,tokens);
    auto pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,experts,6);
    auto formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,experts);
    auto flat=ggml_reshape_3d(ctx,x,dim,1,tokens);
    auto g=ggml_mul_mat_id(ctx,gate,flat,ids);auto u=ggml_mul_mat_id(ctx,up,flat,ids);
    auto hidden=ggml_swiglu_ds4_split(ctx,g,u,10.f);
    auto result=ggml_mul_mat_id(ctx,down,hidden,ids);
    auto reference=ggml_ds4_moe_fused_combine_shared(ctx,result,weights,shared);
    // A q5 canonical MMID may cross RDNA3 IQ2_XXS's q4 MMVQ ceiling
    // and change activation rounding. Independent q1 graphs define the typed
    // verifier's intended arithmetic without forcing backend dispatch settings.
    ggml_tensor *single_reference=nullptr;
    for(int t=0;t<tokens;++t) {
        auto column=[&](ggml_tensor *v) {
            return ggml_view_2d(ctx,v,v->ne[0],1,v->nb[1],size_t(t)*v->nb[1]);
        };
        auto xt=ggml_reshape_3d(ctx,column(x),dim,1,1);
        auto it=column(ids);
        auto gt=ggml_mul_mat_id(ctx,gate,xt,it);
        auto ut=ggml_mul_mat_id(ctx,up,xt,it);
        auto ht=ggml_swiglu_ds4_split(ctx,gt,ut,10.f);
        auto dt=ggml_mul_mat_id(ctx,down,ht,it);
        auto rt=ggml_ds4_moe_fused_combine_shared(ctx,dt,column(weights),column(shared));
        single_reference=single_reference?ggml_concat(ctx,single_reference,rt,1):rt;
    }
    auto mixed=ggml_ds41_adaptive_ffn(ctx,x,ids,weights,pointers,formats,shared,inter,10.f);
    auto journal=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,2*experts+sizeof(ds41_sample_tail)/8);
    auto rows=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,GGML_DS41_SAMPLE_ROW_WORDS,tokens);
    ggml_ds41_adaptive_ffn_set_journal(mixed,journal);
    if(positioned)mixed->src[8]=rows;
    ggml_tensor *prefix_images=nullptr;
    if(positioned) {
        prefix_images=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,ggml_nelements(journal),tokens-1);
        ggml_ds41_adaptive_ffn_set_prefix_journals(mixed,prefix_images,0);
    }
    assert(ggml_backend_supports_op(backend,mixed));
    auto graph=ggml_new_graph_custom(ctx,256,false);
    ggml_build_forward_expand(graph,reference);ggml_build_forward_expand(graph,single_reference);ggml_build_forward_expand(graph,mixed);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
    std::mt19937 rng(4951017);
    for(auto tensor:{gate,up,down}){
        std::vector<uint8_t> bytes(ggml_nbytes(tensor));for(auto&v:bytes)v=uint8_t(rng());
        const auto block_size=ggml_type_size(tensor->type);
        for(size_t off=0;off<bytes.size();off+=block_size){
            auto d=ggml_fp32_to_fp16(.004f);
            if(tensor->type==GGML_TYPE_IQ2_XXS)std::memcpy(bytes.data()+off,&d,2);
            else{std::memcpy(bytes.data()+off+block_size-4,&d,2);std::memcpy(bytes.data()+off+block_size-2,&d,2);}
        }
        ggml_backend_tensor_set(tensor,bytes.data(),0,bytes.size());
    }
    std::vector<uint64_t> table(6*experts,0);
    for(int j=0;j<3;++j){auto tensor=j==0?gate:j==1?up:down;
        for(int e=0;e<experts;++e)table[j*experts+e]=reinterpret_cast<uintptr_t>(tensor->data)+size_t(e)*tensor->nb[2];}
    ggml_backend_tensor_set(pointers,table.data(),0,table.size()*8);
    std::vector<uint8_t> fmts(experts,16);ggml_backend_tensor_set(formats,fmts.data(),0,fmts.size());
    std::normal_distribution<float> normal(0,.1f);std::vector<float> input(dim*tokens),s(dim*tokens);
    for(auto&v:input)v=normal(rng);for(auto&v:s)v=normal(rng);
    ggml_backend_tensor_set(x,input.data(),0,input.size()*4);ggml_backend_tensor_set(shared,s.data(),0,s.size()*4);
    std::vector<int32_t> selected; std::vector<float> route;
    const float weighting[6]={0.f,.08f,.11f,.19f,.23f,.39f};
    for(int t=0;t<tokens;++t)for(int e=0;e<routes;++e) {
        selected.push_back((e+t)%experts);route.push_back(weighting[e]);
    }
    std::vector<uint64_t> empty(2*experts+sizeof(ds41_sample_tail)/8);
    auto *header=reinterpret_cast<ds41_sample_tail *>(empty.data()+2*experts);
    header->magic=DS41_SAMPLE_MAGIC;header->enabled=1;header->cadence=1;header->epoch=17;
    header->request_hash=991;header->base_position=65536;
    ggml_backend_tensor_set(journal,empty.data(),0,empty.size()*8);
    std::vector<ds41_sample_row> controls(tokens);
    for(int t=0;t<tokens;++t)controls[t]={991,uint64_t(65536+t),1,1};
    ggml_backend_tensor_set(rows,controls.data(),0,controls.size()*sizeof(ds41_sample_row));
    ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);ggml_backend_tensor_set(weights,route.data(),0,route.size()*4);
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    std::vector<float> expected(dim*tokens),actual(dim*tokens),batched(dim*tokens);
    ggml_backend_tensor_get(reference,batched.data(),0,dim*tokens*4);ggml_backend_tensor_get(single_reference,expected.data(),0,dim*tokens*4);ggml_backend_tensor_get(mixed,actual.data(),0,dim*tokens*4);
    double squared=0,denominator=0,max_abs=0;
    for(int i=0;i<dim*tokens;++i){assert(std::isfinite(actual[i])&&std::isfinite(expected[i]));double delta=double(actual[i])-expected[i];squared+=delta*delta;denominator+=double(expected[i])*expected[i];max_abs=std::max(max_abs,std::abs(delta));}
    const double nmse=squared/std::max(denominator,1e-30);
    std::cout<<"mixed GGML all-cold vs canonical FFN dim="<<dim<<" inter="<<inter<<" tokens="<<tokens<<" positioned="<<positioned<<" NMSE="<<nmse<<" max_abs="<<max_abs<<std::endl;
    assert(nmse<1e-6);
    double batched_squared=0;
    for(size_t i=0;i<expected.size();++i){double delta=double(batched[i])-expected[i];batched_squared+=delta*delta;}
    std::cout<<"canonical batched vs independent q1 NMSE="<<batched_squared/std::max(denominator,1e-30)<<std::endl;
    std::vector<uint64_t> observed(empty.size());
    ggml_backend_tensor_get(journal,observed.data(),0,observed.size()*8);
    auto *captured=reinterpret_cast<const ds41_sample_tail *>(observed.data()+2*experts);
    assert(captured->counter==uint64_t(tokens));
    uint64_t counts=0;
    for(int e=0;e<experts;++e)counts+=observed[e];
    assert(counts==uint64_t(tokens)*5); // Zero-weight route never contributes.
    for(const auto &record:captured->records)if(record.sequence) {
        assert(record.position>=65536 && record.position<uint64_t(65536+tokens));
        assert(record.request_hash==991 && record.precision_epoch==17);
    }
    if(prefix_images) {
        std::vector<uint64_t> images(size_t(tokens-1)*empty.size());
        ggml_backend_tensor_get(prefix_images,images.data(),0,images.size()*8);
        for(int retained=1;retained<tokens;++retained) {
            const auto *image=images.data()+size_t(retained-1)*empty.size();
            uint64_t total=0;for(int e=0;e<experts;++e)total+=image[e];
            assert(total==uint64_t(retained)*5);
            const auto *tail=reinterpret_cast<const ds41_sample_tail *>(image+2*experts);
            assert(tail->counter==uint64_t(retained));
            for(const auto &record:tail->records)if(record.sequence) {
                assert(record.sequence<=uint64_t(retained));
                assert(record.position<uint64_t(65536+retained));
                const int row=int(record.position-65536);
                for(int d=0;d<dim;++d)assert(record.values[d]==input[size_t(row)*dim+d]);
            }
            // Cadence1 must preserve the two newest ACCEPTED rows even if
            // later rejected rows overwrote both slots in the full journal.
            uint64_t oldest=std::min(tail->records[0].sequence,tail->records[1].sequence);
            uint64_t newest=std::max(tail->records[0].sequence,tail->records[1].sequence);
            assert(newest==uint64_t(retained));
            assert(oldest==uint64_t(std::max(0,retained-1)));
        }
    }
    ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
    std::cout<<"PASS GGML adaptive whole-FFN allocation/dispatch/weighting/shared/reused graph\n";
}
int main(){for(int tokens=2;tokens<=5;++tokens)for(bool positioned:{false,true})check(tokens,positioned);}
