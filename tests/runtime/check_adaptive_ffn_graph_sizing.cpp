#include "deepseek4/adaptive_ffn_graph_bindings.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstring>
#include <cstdio>

int main() {
    for (int q=1; q<=5; ++q) {
        auto *ctx=ggml_init({2*1024*1024,nullptr,true});
        assert(ctx);
        auto *input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,256,q);
        auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,6,q);
        auto *routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,6,q);
        auto *pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,8,6);
        auto *formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,8);
        auto *shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,256,q);
        auto *usage=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,16);
        auto *observations=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,GGML_DS41_SAMPLE_ROW_WORDS,q);
        luce::deepseek4::AdaptiveFfnGraphBindings bindings{pointers,formats,usage,observations};
        auto *metadata=bindings.build(ctx,input,ids,routing,shared,256,10.f);
        auto *reference=ggml_ds41_adaptive_ffn(ctx,input,ids,routing,pointers,formats,shared,256,10.f);
        ggml_ds41_adaptive_ffn_set_journal(reference,usage);
        reference->src[8]=ggml_cont(ctx,observations);
        assert(metadata->op==GGML_OP_DS41_ADAPTIVE_FFN);
        assert(ggml_are_same_shape(metadata,reference));
        assert(!std::memcmp(metadata->op_params,reference->op_params,sizeof(metadata->op_params)));
        for(int i=0;i<GGML_MAX_SRC;++i) {
            assert(bool(metadata->src[i])==bool(reference->src[i]));
            if(!metadata->src[i])continue;
            assert(metadata->src[i]->type==reference->src[i]->type);
            assert(ggml_are_same_shape(metadata->src[i],reference->src[i]));
        }
        auto *a=ggml_new_graph(ctx), *b=ggml_new_graph(ctx);
        ggml_build_forward_expand(a,metadata);ggml_build_forward_expand(b,reference);
        ggml_tensor *external[]={pointers,formats,usage,observations};
        auto alloc=ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        size_t first=0,second=0;
        ggml_gallocr_reserve_n_size_external(alloc,a,nullptr,nullptr,external,4,&first);
        ggml_gallocr_reserve_n_size_external(alloc,b,nullptr,nullptr,external,4,&second);
        assert(first==second && first>=ggml_nbytes(metadata->src[5]));
        for(auto *t:external)assert(!t->data && !t->buffer);
        std::printf("q%d adaptive arena %zu bytes\n",q,first);
        ggml_gallocr_free(alloc);ggml_free(ctx);
    }
    for(int q : {1,3,5,8,12}) {
        const bool cohort=q>5;
        const int dim=cohort?5120:256, experts=8, inter=256;
        auto *ctx=ggml_init({2*1024*1024,nullptr,true});assert(ctx);
        auto *input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,q);
        auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,6,q);
        auto *routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,6,q);
        auto *pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,3*experts,6);
        auto *formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,3*experts);
        auto *shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,q);
        auto *usage=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,2*experts+(cohort?5150:0));
        auto *rows=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,GGML_DS41_SAMPLE_ROW_WORDS,q);
        auto *images=cohort?ggml_new_tensor_2d(ctx,GGML_TYPE_I64,usage->ne[0],q):nullptr;
        auto *op=ggml_ds41_profiled_ffn(ctx,input,ids,routing,pointers,formats,shared,
            inter,10.f,experts,usage,rows,images,0,cohort?q:0);
        if(!cohort) {
            luce::deepseek4::AdaptiveFfnGraphBindings bindings{pointers,formats,usage,rows};
            bindings.profile_experts=experts;
            auto *bound=bindings.build(ctx,input,ids,routing,shared,inter,10.f);
            assert(!std::memcmp(op->op_params,bound->op_params,sizeof(op->op_params)));
            assert(ggml_nbytes(op->src[5])==ggml_nbytes(bound->src[5]));
        }
        const auto layout=ggml_ds41_profiled_layout(dim,inter,6,q);
        assert(layout.bytes && layout.expanded<layout.contributions && layout.contributions<layout.selected);
        assert(layout.bytes==layout.selected+size_t(q)*6*4 && layout.selected%256==0);
        assert(ggml_nbytes(op->src[5])==layout.bytes);
        assert(ggml_get_op_params_i32(op,GGML_DS41_FFN_PROFILE_EXPERTS_PARAM)==experts);
        assert(op->src[7]==usage && op->src[8]==rows && op->src[9]==images);
        auto *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,op);
        auto allocator=ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_tensor *external[]={pointers,formats,usage,rows,images};size_t bytes=0;
        ggml_gallocr_reserve_n_size_external(allocator,graph,nullptr,nullptr,external,cohort?5:4,&bytes);
        assert(bytes>=layout.bytes);
        for(int i=0;i<(cohort?5:4);++i)assert(!external[i]->data&&!external[i]->buffer);
        ggml_gallocr_free(allocator);ggml_free(ctx);
    }
    assert(!ggml_ds41_profiled_layout(256,256,2147483647,12).bytes);
    assert(!ggml_ds41_profiled_layout(256,256,6,13).bytes);

}
