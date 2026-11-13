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
}
