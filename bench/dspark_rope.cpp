// Actual-query RoPE reference qualification; no model weights or server.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
static std::vector<float> read(const char *path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f)throw "input open failed";
    const auto bytes=f.tellg();f.seekg(0);
    std::vector<float> x(size_t(bytes)/4);
    if(!f.read((char*)x.data(),bytes))throw "input read failed";
    return x;
}
int main(int argc,char **argv) {
    if(argc!=3)return 2;
    auto x=read(argv[1]),gold=read(argv[2]);
    if(x.size()!=512*64*5 || gold.size()!=x.size())return 3;
    auto backend=ggml_backend_cuda_init(0);
    for(int reference=0;reference<2;++reference) {
        auto *ctx=ggml_init({ggml_tensor_overhead()*16+ggml_graph_overhead_custom(32,false),nullptr,true});
        auto *input=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,512,64,5);ggml_set_input(input);
        auto *pos=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,5);ggml_set_input(pos);
        auto *rope=ggml_rope_ext(ctx,input,pos,nullptr,64,GGML_ROPE_TYPE_TAIL,0,10000.f,1.f,0.f,1.f,0.f,0.f);
        rope->op_params[15] = reference;
        auto *out=ggml_cast(ctx,ggml_cast(ctx,rope,GGML_TYPE_BF16),GGML_TYPE_F32);ggml_set_output(out);
        auto *graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(graph,out);
        auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!buffer)return 4;
        int positions[]={65745,65746,65747,65748,65749};
        ggml_backend_tensor_set(input,x.data(),0,x.size()*4);
        ggml_backend_tensor_set(pos,positions,0,sizeof positions);
        if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)return 5;
        std::vector<float> y(x.size());ggml_backend_tensor_get(out,y.data(),0,y.size()*4);
        double error=0,norm=0,max_error=0;size_t mismatches=0;
        for(size_t i=0;i<y.size();++i) {
            if(!std::isfinite(y[i]))return 6;
            double e=double(y[i])-gold[i];error+=e*e;norm+=double(gold[i])*gold[i];
            max_error=std::max(max_error,std::abs(e));mismatches+=y[i]!=gold[i];
        }
        std::printf("{\"reference_fp32\":%d,\"elements\":%zu,\"relative_l2\":%.12g,\"max_abs_error\":%.9g,\"mismatches\":%zu}\n",reference,y.size(),std::sqrt(error/norm),max_error,mismatches);
        ggml_backend_buffer_free(buffer);ggml_free(ctx);
    }
    ggml_backend_free(backend);
}
