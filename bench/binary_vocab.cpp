// Native vocabulary operator qualification: no server or full-model load.
// Optional args: original BF16 head, F32 queries, I32 gold IDs.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "deepseek4_vocab.h"
#include <cstdlib>
#include <string>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

static void read(const char * path, void * data, size_t bytes) {
    std::ifstream f(path,std::ios::binary);
    if(!f.read(static_cast<char *>(data),bytes))throw std::runtime_error(path);
}
int main(int argc,char ** argv) {
    constexpr int dim=5120;
    const bool real=argc==4;
    const int vocab=real?129280:4096;
    const int count=real?551:15;
    auto backend=ggml_backend_cuda_init(0);
    if(!backend)return 2;
    auto ctx=ggml_init({ggml_tensor_overhead()*256+ggml_graph_overhead_custom(128,false)*4,nullptr,true});
    auto * w=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,dim,vocab);
    // Admission must work before data or model output bindings exist.
    if(w->data || w->buffer)return 9;
    const char * env_mode=std::getenv("LUCE_DS41_VOCAB");
    const std::string old_mode=env_mode?env_mode:"";
    setenv("LUCE_DS41_VOCAB","binary",1);
    const size_t reserve=luce::common::deepseek4_binary_vocab_reserve(w,backend);
    if(reserve<size_t(vocab)*161*4 || reserve>size_t(vocab)*161*4+4095)return 10;
    setenv("LUCE_DS41_VOCAB","exact",1);
    if(luce::common::deepseek4_binary_vocab_reserve(w,backend)!=0)return 11;
    if(env_mode)setenv("LUCE_DS41_VOCAB",old_mode.c_str(),1);else unsetenv("LUCE_DS41_VOCAB");
    std::printf("{\"prebinding_reserve\":%zu,\"head_data_null\":true,\"exact_reserve\":0}\n",reserve);
    auto * pack=ggml_ds41_vocab_pack(ctx,w);
    auto * pack_graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(pack_graph,pack);
    std::vector<ggml_bf16_t> weights(size_t(vocab)*dim);
    std::vector<float> queries(size_t(count)*dim);
    std::vector<int32_t> gold(count);
    if(real){read(argv[1],weights.data(),weights.size()*2);read(argv[2],queries.data(),queries.size()*4);read(argv[3],gold.data(),gold.size()*4);}
    else {
        // Exactly binary weights make the shortlist prediction independently
        // checkable; changing queries exercise native graph replay input updates.
        uint32_t seed=73;
        for(auto & x:weights){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;x.bits=(seed&1)?0x3f80:0xbf80;}
        for(int i=0;i<count;i++){
            gold[i]=i*251;
            for(int j=0;j<dim;j++) queries[size_t(i)*dim+j]=weights[size_t(gold[i])*dim+j].bits==0x3f80?1.f:-1.f;
        }
    }
    // Stable 1/2/3-lane graphs, all allocated before any timed execution.
    ggml_tensor * inputs[3],*outputs[3]; ggml_cgraph * graphs[3];
    for(int n=1;n<=3;n++) {
        inputs[n-1]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,n);ggml_set_input(inputs[n-1]);
        outputs[n-1]=ggml_ds41_vocab_top1(ctx,w,pack,inputs[n-1],1024);ggml_set_output(outputs[n-1]);
        graphs[n-1]=ggml_new_graph_custom(ctx,128,false);ggml_build_forward_expand(graphs[n-1],outputs[n-1]);
    }
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if(!buffer)return 3;
    ggml_backend_tensor_set(w,weights.data(),0,weights.size()*2);
    if(ggml_backend_graph_compute(backend,pack_graph)!=GGML_STATUS_SUCCESS)return 4;
    ggml_backend_synchronize(backend);
    pack->op=GGML_OP_NONE;pack->src[0]=nullptr;
    std::vector<unsigned> packed(size_t(vocab)*161);
    ggml_backend_tensor_get(pack,packed.data(),0,packed.size()*4);
    for(int row: {0,1,vocab/2,vocab-1}) {
        double sum=0;
        for(int j=0;j<dim;j++) {
            float x=ggml_bf16_to_fp32(weights[size_t(row)*dim+j]);sum+=std::abs(x);
            if(((packed[size_t(row)*160+j/32]>>(j%32))&1)!=(x>=0))return 5;
        }
        float scale=reinterpret_cast<float *>(packed.data()+size_t(vocab)*160)[row];
        if(std::abs(scale-float(sum/dim))>1e-6f*std::max(1.f,std::abs(scale)))return 6;
    }
    int allmatch=0,alltested=0;
    for(int n=1;n<=3;n++) {
        std::vector<double> ms;int matched=0,tested=0;
        for(int i=0;i<count;i+=n) {
            std::vector<float> q(size_t(n)*dim);int32_t result[3];
            for(int lane=0;lane<n;lane++)std::copy_n(queries.data()+size_t((i+lane)%count)*dim,dim,q.data()+size_t(lane)*dim);
            ggml_backend_tensor_set(inputs[n-1],q.data(),0,q.size()*4);
            const auto start=std::chrono::steady_clock::now();
            if(ggml_backend_graph_compute(backend,graphs[n-1])!=GGML_STATUS_SUCCESS)return 7;
            ggml_backend_tensor_get(outputs[n-1],result,0,size_t(n)*4);
            auto end=std::chrono::steady_clock::now();
            if(i>=12)ms.push_back(std::chrono::duration<double,std::milli>(end-start).count());
            for(int lane=0;lane<n;lane++){tested++;if(result[lane]==gold[(i+lane)%count])matched++;else std::fprintf(stderr,"mismatch n=%d i=%d id=%d gold=%d\n",n,i+lane,result[lane],gold[(i+lane)%count]);}
        }
        std::sort(ms.begin(),ms.end());
        std::printf("{\"lanes\":%d,\"matched\":%d,\"tested\":%d,\"median_ms\":%.6f,\"p99_ms\":%.6f}\n",n,matched,tested,ms[ms.size()/2],ms[std::min(ms.size()-1,size_t(ms.size()*.99))]);
        allmatch+=matched;alltested+=tested;
    }
    ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
    return allmatch==alltested?0:8;
}
