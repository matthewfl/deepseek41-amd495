#include "deepseek4/packed_prefill_ffn_graph.h"
#include <cassert>
#include <cstring>
using namespace luce::common;
int main() {
    auto *ctx=ggml_init({4*1024*1024,nullptr,true});assert(ctx);
    constexpr int experts=8;
    auto *banks=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,3*experts,6);
    auto *formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,3*experts);
    auto owner=std::make_shared<int>(1);
    PackedPrefillFfnPrepared prepared[3];
    for(int i=0;i<3;++i) {
        auto &p=prepared[i];const int rows=6+i;
        p.segment.input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,rows);
        p.segment.journal=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,2*experts+sizeof(ds41_sample_tail)/8);
        p.segment.request_hash=100+i;p.segment.owner=owner;
        p.segment.serving_profile=ServingProfile(i);
        p.normalized=p.segment.input;
        p.shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,rows);
        p.ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,6,rows);
        p.routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,6,rows);
    }
    auto *graph=ggml_new_graph(ctx);
    auto result=define_packed_prefill_ffn_graph(ctx,graph,prepared,3,banks,formats,
        256,10.f,owner,nullptr,nullptr,experts);
    const auto plan=ggml_ds41_bulk_read_plan(result.producer->op_params);
    assert(plan.count==3 && plan.ends[0]==6 && plan.ends[1]==13 && plan.ends[2]==21);
    for(int i=0;i<3;++i) {
        assert(plan.profiles[i]==i);
        assert(ggml_ds41_bulk_capture_profile(result.outputs[i],experts)==i);
        assert(result.completions[i]->op_params[0]==experts);
        assert(result.completions[i]->op_params[1]==i+1);
        assert(result.completions[i]->src[4]==prepared[i].segment.journal);
        assert(result.completions[i]->src[5]==formats);
    }
    assert(ggml_ds41_bulk_capture_profile(result.producer,experts)==-1);
    auto *cross=ggml_view_2d(ctx,result.producer,5120,2,result.producer->nb[1],5*result.producer->nb[1]);
    assert(ggml_ds41_bulk_capture_profile(cross,experts)==-1);
    assert(ggml_ds41_bulk_capture_profile(result.outputs[1],experts+1)==-1);
    bool rejected=false;
    try {(void)define_packed_prefill_ffn_graph(ctx,graph,prepared,3,banks,formats,256,10.f,owner);}
    catch(const std::invalid_argument &){rejected=true;}
    assert(rejected);
    // Policy values change kernels/capture behavior, not banked workspace
    // ownership. Verify full-only, all-fast and mixed packed shapes.
    const auto bytes=ggml_nbytes(result.producer->src[5]);
    for(const auto policies:{std::array<int,3>{0,0,0},std::array<int,3>{1,1,1},
                             std::array<int,3>{2,2,2},std::array<int,3>{2,0,1}}) {
        for(int i=0;i<3;++i)prepared[i].segment.serving_profile=ServingProfile(policies[i]);
        auto *other_graph=ggml_new_graph(ctx);
        const auto other=define_packed_prefill_ffn_graph(ctx,other_graph,prepared,3,banks,formats,
            256,10.f,owner,nullptr,nullptr,experts);
        assert(ggml_nbytes(other.producer->src[5])==bytes);
        assert(ggml_graph_n_nodes(other_graph)==ggml_graph_n_nodes(graph));
    }
    ggml_free(ctx);
}
