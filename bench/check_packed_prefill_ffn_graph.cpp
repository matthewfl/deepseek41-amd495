// CPU metadata only: real GGML bulk/capture producers, no backend/device init.
#include "deepseek4/packed_prefill_ffn_graph.h"
#include "deepseek4/adaptive_prefill_layer_boundary.h"
#include <type_traits>
#include <cassert>
#include <cstdio>
#include <functional>
#include <vector>
using namespace luce::common;
static void rejects(const std::function<void()> &f) {
    bool rejected = false; try { f(); } catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
}
int main() {
    auto *ctx = ggml_init({32*1024*1024, nullptr, true}); assert(ctx);
    auto owner = std::make_shared<int>(1), version = std::make_shared<int>(2);
    auto *pointers = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 384, 6);
    auto *formats = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 384);
    std::array<PackedPrefillFfnPrepared,4> p{};
    for (int i=0;i<4;++i) {
        const int rows = 512-i*17;
        p[i].segment = {ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5120, rows), nullptr,
            ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 768+sizeof(ds41_sample_tail)/8),
            uint64_t(100+i), uint64_t(8192+i*512), owner};
        p[i].normalized = ggml_rms_norm(ctx, p[i].segment.input, 1e-6f);
        p[i].ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 6, rows);
        p[i].routing = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6, rows);
        p[i].shared = ggml_scale(ctx, p[i].normalized, .125f);
    }
    for (size_t count=1;count<=4;++count) {
        auto *g=ggml_new_graph_custom(ctx,2048,false);
        auto r=define_packed_prefill_ffn_graph(ctx,g,p.data(),count,pointers,formats,2304,7.f,version);
        assert(r.count==count && r.version_lease==version);
        int bulk=0,capture=0;for(int n=0;n<ggml_graph_n_nodes(g);++n) {
            auto *node=ggml_graph_node(g,n);
            bulk+=node->op==GGML_OP_DS41_BULK_FFN;
            capture+=node->op==GGML_OP_DS41_PREFILL_CAPTURE;
        }
        assert(bulk==1 && capture==int(count));
        size_t offset=0;
        for(size_t i=0;i<count;++i) {
            assert(r.segments[i].owner==owner && r.segments[i].request_hash==100+i);
            assert(r.completions[i]->src[0]==r.outputs[i]);
            assert(r.completions[i]->src[1]==p[i].normalized);
            assert(r.completions[i]->src[2]==p[i].ids);
            assert(r.completions[i]->src[3]==p[i].routing);
            assert(r.completions[i]->src[4]==p[i].segment.journal);
            assert(r.completions[i]->src[5]==formats);
            assert(r.outputs[i]->ne[1]==p[i].segment.input->ne[1]);
            if(count>1)assert(r.outputs[i]->view_src==r.producer &&
                r.outputs[i]->view_offs==offset*r.producer->nb[1]);
            offset+=size_t(p[i].segment.input->ne[1]);
        }
        assert(r.producer->ne[1]==int64_t(offset));
        if(count==1)assert(r.producer->src[0]==p[0].normalized && r.outputs[0]==r.producer);
        printf("PASS segments=%zu rows=%zu one_bulk independent_capture=%d\n",count,offset,capture);
    }
    // One normalized concat is reused by shared and routed producers. No
    // concatenation of shared-output views, and no per-member shared branch.
    for(size_t count=1;count<=4;++count){
        ggml_tensor *input=nullptr;size_t total=0;
        for(size_t i=0;i<count;++i){input=input?ggml_concat(ctx,input,p[i].normalized,1):p[i].normalized;total+=size_t(p[i].normalized->ne[1]);}
        auto *shared=ggml_scale(ctx,input,.125f);
        auto prepared=p;size_t first=0;
        for(size_t i=0;i<count;++i){prepared[i].shared=count==1?shared:ggml_view_2d(ctx,shared,5120,p[i].normalized->ne[1],shared->nb[1],first*shared->nb[1]);first+=size_t(p[i].normalized->ne[1]);}
        auto *g=ggml_new_graph_custom(ctx,2048,false);
        auto r=define_packed_prefill_ffn_graph(ctx,g,prepared.data(),count,pointers,formats,2304,7.f,version,input,shared);
        assert(r.producer->src[0]==input && r.producer->src[6]==shared);
        int scales=0;for(int n=0;n<ggml_graph_n_nodes(g);++n)scales+=ggml_graph_node(g,n)->op==GGML_OP_SCALE;
        assert(scales==1 && r.producer->ne[1]==int64_t(total));
        rejects([&]{define_packed_prefill_ffn_graph(ctx,g,prepared.data(),count,pointers,formats,2304,7.f,version,input,nullptr);});
        auto *bad=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,int64_t(total)-1);
        rejects([&]{define_packed_prefill_ffn_graph(ctx,g,prepared.data(),count,pointers,formats,2304,7.f,version,input,bad);});
    }
    auto attempt=[&]{auto *g=ggml_new_graph_custom(ctx,2048,false);
        return define_packed_prefill_ffn_graph(ctx,g,p.data(),4,pointers,formats,2304,7.f,version);};
    auto saved=p[1];
    p[1].segment.journal=p[0].segment.journal;rejects(attempt);p[1]=saved;
    p[1].segment.journal=ggml_view_1d(ctx,p[0].segment.journal,ggml_nelements(p[0].segment.journal),0);
    rejects(attempt);p[1]=saved;
    p[1].segment.journal=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,769);rejects(attempt);p[1]=saved;
    p[1].segment.input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,5);rejects(attempt);p[1]=saved;
    p[1].segment.hash_ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,5,495);rejects(attempt);p[1]=saved;
    p[1].segment.owner.reset();rejects(attempt);p[1]=saved;
    p[1].segment.request_hash=0;rejects(attempt);p[1]=saved;
    p[1].segment.first_position=UINT64_MAX;rejects(attempt);p[1]=saved;
    p[1].routing=p[0].routing;rejects(attempt);p[1]=saved;
    std::array<PackedPrefillFfnPrepared,4> too_wide=p;
    for(auto &v:too_wide)v.segment.input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,8192);
    rejects([&]{define_packed_prefill_ffn_graph(ctx,ggml_new_graph_custom(ctx,2048,false),too_wide.data(),4,pointers,formats,2304,7.f,version);});
    // Distinct slices in one admitted slab are legal; overlap is not.
    auto journals=p;
    const int64_t words=ggml_nelements(p[0].segment.journal);
    auto *slab=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,4*words);
    for(int i=0;i<4;++i)p[i].segment.journal=ggml_view_1d(ctx,slab,words,size_t(i*words)*8);
    auto sibling=attempt();assert(sibling.count==4);
    auto *parent=ggml_view_1d(ctx,slab,2*words,size_t(words)*8);
    p[1].segment.journal=ggml_view_1d(ctx,parent,words,0);attempt();
    p[1].segment.journal=ggml_view_1d(ctx,parent,words,size_t(words-1)*8);rejects(attempt);
    p=journals;
    auto retained=version;version.reset();rejects(attempt);version=retained;
    rejects([&]{define_packed_prefill_ffn_graph(ctx,ggml_new_graph_custom(ctx,2048,false),p.data(),0,pointers,formats,2304,7.f,version);});
    static_assert(!std::is_copy_constructible_v<AdaptivePrefillLayerBoundary>);
    AdaptivePrefillLayerBoundary boundary;
    boundary.collapsed=p[0].segment.input;
    boundary.residual_hc=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,20480,512);
    boundary.split=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,24,512);
    boundary.journal=p[0].segment.journal;boundary.layer=0;boundary.position=8192;boundary.rows=512;
    boundary.request_hash=100;boundary.owner=owner;boundary.version_lease=version;
    assert(adaptive_prefill_boundary_layout_valid(boundary));
    bool wrong_state=false;try{boundary.segment();}catch(const std::logic_error &){wrong_state=true;}assert(wrong_state);
    boundary.state=AdaptivePrefillLayerBoundary::State::Prepared;
    assert(boundary.segment().input==boundary.collapsed && boundary.segment().first_position==8192);
    boundary.split=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,23,512);
    assert(!adaptive_prefill_boundary_layout_valid(boundary));
    ggml_free(ctx);puts("PASS malformed boundaries, journal isolation, snapshot retention");
}
