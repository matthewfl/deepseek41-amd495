// Native DSpark QAT vs independent CPU reference, including replay input changes.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
int main(int argc,char **argv) {
    if(argc!=3)return 2;
    std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
    const auto bytes=size_t(file.tellg());file.seekg(0);
    if(!bytes || bytes%(512*sizeof(float)))return 3;
    std::vector<float> input(bytes/4),expected(bytes/4),output(bytes/4);
    if(!file.read((char*)input.data(),bytes))return 4;
    std::ifstream ref(argv[2],std::ios::binary);
    if(!ref.read((char*)expected.data(),bytes))return 5;
    auto *backend=ggml_backend_cuda_init(0);if(!backend)return 6;
    auto *ctx=ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead_custom(16,false),nullptr,true});
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,512,input.size()/512);ggml_set_input(x);
    auto *y=ggml_ds41_dspark_fp8_qat(ctx,x);ggml_set_output(y);
    auto *graph=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(graph,y);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!buffer)return 7;
    int mismatches=0;double max_error=0;
    for(int round=0;round<3;round++) {
        const bool flip=round==1;
        if(flip)for(auto &value:input)value=-value;
        if(round==2)for(auto &value:input)value=-value;
        ggml_backend_tensor_set(x,input.data(),0,bytes);
        if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)return 8;
        ggml_backend_tensor_get(y,output.data(),0,bytes);
        for(size_t i=0;i<input.size();i++) {
            const float wanted=flip?-expected[i]:expected[i];uint32_t a,b;
            std::memcpy(&a,&output[i],4);std::memcpy(&b,&wanted,4);
            if(a!=b) {if(mismatches<12)std::fprintf(stderr,"round%d i%zu x%.9g got%.9g expected%.9g bits%08x/%08x\n",round,i,input[i],output[i],wanted,a,b);mismatches++;}
            max_error=std::max(max_error,double(std::abs(output[i]-wanted)));
        }
    }
    std::printf("{\"elements_per_round\":%zu,\"rounds\":3,\"bit_mismatches\":%d,\"max_abs_error\":%.9g}\n",input.size(),mismatches,max_error);
    ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
    return mismatches?9:0;
}
