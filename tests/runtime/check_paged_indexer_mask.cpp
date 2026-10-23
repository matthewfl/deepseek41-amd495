#include "deepseek4/paged_indexer_mask.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace luce::common;
int main() {
    auto *backend=ggml_backend_cpu_init(); assert(backend);
    for(int ratio:{1,2}) {
        constexpr int rows=66048;
        auto *ctx=ggml_init({2<<20,nullptr,true}); assert(ctx);
        auto *position=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1); ggml_set_input(position);
        auto *mask=deepseek4_paged_indexer_mask(ctx,position,rows,ratio); ggml_set_output(mask);
        auto *graph=ggml_new_graph_custom(ctx,64,false); ggml_build_forward_expand(graph,mask);
        auto *allocator=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        assert(ggml_gallocr_alloc_graph(allocator,graph));
        std::vector<float> result(rows);
        // Reuse the same allocated graph while advancing, rolling back, and
        // continuing across bucket boundaries. Inspect every logical column.
        for(int32_t pos:{65534,65535,65536,65537,65533,65535,65791,65792,1,0}) {
            ggml_backend_tensor_set(position,&pos,0,sizeof(pos));
            assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(mask,result.data(),0,result.size()*sizeof(float));
            for(int i=0;i<rows;++i) assert(result[i]==(i<(pos+1)/ratio?0.0f:-1.0e30f));
        }
        ggml_gallocr_free(allocator); ggml_free(ctx);
    }
    ggml_backend_free(backend);
    std::puts("PASS cached runtime causal mask at every column, bucket boundaries, rollback and continuation");
}
