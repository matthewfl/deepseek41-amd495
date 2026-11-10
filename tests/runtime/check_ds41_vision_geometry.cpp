#include "deepseek4/deepseek4_vision.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdio>
int main() {
    for (int n : {4096, 4097, 9216}) {
        auto c=ggml_init({ggml_tensor_overhead()*4096+ggml_graph_overhead_custom(4096,false),nullptr,true});
        assert(c);
        auto q=ggml_new_tensor_3d(c,GGML_TYPE_F32,64,16,n);
        auto k=ggml_new_tensor_3d(c,GGML_TYPE_F32,64,16,n);
        auto v=ggml_new_tensor_3d(c,GGML_TYPE_F32,64,16,n);
        auto out=luce::vision::detail::attention(c,q,k,v);
        assert(out->ne[0]==1024 && out->ne[1]==n);
        auto g=ggml_new_graph_custom(c,4096,false);ggml_build_forward_expand(g,out);
        size_t max_score=0;int scores=0;
        for(int i=0;i<ggml_graph_n_nodes(g);++i) {
            auto t=ggml_graph_node(g,i);
            if(t->op==GGML_OP_SOFT_MAX) {
                assert(t->ne[0]==n && t->ne[1]==n);
                assert(t->ne[2]==(n>4096?2:16));
                max_score=ggml_nbytes(t);++scores;
            }
        }
        assert(scores==(n>4096?8:1));
        auto allocator=ggml_gallocr_new(ggml_backend_cpu_buffer_type());size_t bytes=0;
        ggml_gallocr_reserve_n_size(allocator,g,nullptr,nullptr,&bytes);
        assert(bytes<=size_t(2)*1024*1024*1024);
        std::printf("PASS N=%d heads=16 head_chunks=%d max_score_bytes=%zu graph_scratch_bytes=%zu (CPU sizing only)\n",n,scores,max_score,bytes);
        ggml_gallocr_free(allocator);ggml_free(c);
    }
}
