#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdio>
#include <vector>

// Preserve a raw reshape view while its normalized output is also exported.
// This is the DSpark confidence/normalized-hidden lifetime, without weights.
static bool preserved(bool protect_backing) {
    auto *ctx=ggml_init({2*1024*1024,nullptr,true});
    auto backend=ggml_backend_cpu_init();
    auto *input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,64,5);
    ggml_set_input(input);
    auto *base=ggml_scale(ctx,input,2.f);
    auto *raw=ggml_reshape_2d(ctx,base,64,5);
    ggml_set_output(raw);
    if(protect_backing)for(auto *b=raw->view_src;b;b=b->view_src)ggml_set_output(b);
    auto *norm=ggml_rms_norm(ctx,raw,1e-6f);
    auto *weight=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,64);
    ggml_set_input(weight);
    auto *expanded=ggml_repeat(ctx,weight,norm);
    auto *out=ggml_mul(ctx,norm,expanded);
    ggml_set_output(out);
    auto *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    ggml_build_forward_expand(graph,raw);
    auto allocator=ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    assert(ggml_gallocr_alloc_graph(allocator,graph));
    std::vector<float> x(320),w(64,3.f),read(320);
    for(size_t i=0;i<x.size();++i)x[i]=float(i+1)/100.f;
    ggml_backend_tensor_set(input,x.data(),0,x.size()*sizeof(float));
    ggml_backend_tensor_set(weight,w.data(),0,w.size()*sizeof(float));
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(raw,read.data(),0,read.size()*sizeof(float));
    bool same=true;
    for(size_t i=0;i<x.size();++i)same &= read[i]==2*x[i];
    ggml_gallocr_free(allocator);ggml_backend_free(backend);ggml_free(ctx);
    return same;
}
int main(){
    assert(!preserved(false)); // Regression demonstrated on the real allocator.
    assert(preserved(true));
    std::puts("Output view backing is retained through normalized consumers");
}
