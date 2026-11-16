#include "deepseek4/prefill_arena_guard.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdio>

int main() {
    auto buft = ggml_backend_cpu_buffer_type();
    for (size_t chunk : {size_t(131072), luce::common::prefill_single_chunk_bytes}) {
        auto ctx = ggml_init({2*1024*1024,nullptr,true});
        auto input = ggml_new_tensor_1d(ctx,GGML_TYPE_F32,4096);
        auto output = ggml_scale(ctx,input,2.f);
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,output);
        auto arena = ggml_gallocr_new_with_max_chunk_size(buft,chunk);
        size_t required = 0;
        assert(!luce::common::allocate_prefill_arena_checked(arena,buft,graph,chunk,1,&required));
        assert(required >= ggml_nbytes(input));
        assert(!input->data && !output->data);
        assert(ggml_gallocr_get_buffer_size(arena,0)==0);
        assert(luce::common::allocate_prefill_arena_checked(arena,buft,graph,chunk,required));
        assert(input->data && output->data);
        auto physical = ggml_gallocr_get_buffer_size(arena,0);
        assert(physical<=required);
        // A later larger graph must be rejected before replacing the old buffer.
        auto large_input = ggml_new_tensor_1d(ctx,GGML_TYPE_F32,16384);
        auto large_output = ggml_scale(ctx,large_input,3.f);
        auto large_graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(large_graph,large_output);
        assert(!luce::common::allocate_prefill_arena_checked(arena,buft,large_graph,chunk,required));
        assert(!large_input->data && !large_output->data);
        assert(ggml_gallocr_get_buffer_size(arena,0)==physical);
        // Lower authority cannot borrow an already retained larger allocation.
        assert(!luce::common::allocate_prefill_arena_checked(arena,buft,graph,chunk,physical-1));
        assert(ggml_gallocr_get_buffer_size(arena,0)==physical);
        ggml_gallocr_free(arena);
        ggml_free(ctx);
    }
    puts("Prefill arena preallocation guard PASS");
}
