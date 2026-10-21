// Check native MTP codecs with synthetic weights; no checkpoint/model loading.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
static void check(ggml_backend_t backend,int tokens) {
    constexpr int dim=512,outdim=256,experts=4,routes=3,rank=32,vocab=64;
    ggml_init_params ip{128*ggml_tensor_overhead()+ggml_graph_overhead_custom(128,false),nullptr,true};
    auto ctx=ggml_init(ip);assert(ctx);
    auto w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,dim,outdim,experts);
    auto ref=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dim,outdim,experts);
    auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dim,1,tokens);
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,routes,tokens);
    auto markov=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,rank,vocab);
    auto head=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,rank,vocab);
    auto seed=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
    auto bias=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,vocab);
    auto actual=ggml_mul_mat_id(ctx,w,x,ids),reference=ggml_mul_mat_id(ctx,ref,x,ids);
    auto embedding=ggml_get_rows(ctx,markov,seed);
    assert(embedding->type==GGML_TYPE_F32);
    auto logits=ggml_add(ctx,ggml_mul_mat(ctx,head,embedding),bias);
    auto graph=ggml_new_graph_custom(ctx,128,false);
    for(auto *t:{actual,reference,logits})ggml_build_forward_expand(graph,t);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
    std::vector<block_mxfp4> packed(dim*outdim*experts/QK_MXFP4);
    for(size_t b=0;b<packed.size();++b){packed[b].e=123+b%3;for(int j=0;j<QK_MXFP4/2;++j)packed[b].qs[j]=uint8_t((b*17+j*7)%256);}
    std::vector<float> decoded(dim*outdim*experts);dequantize_row_mxfp4(packed.data(),decoded.data(),decoded.size());
    ggml_backend_tensor_set(w,packed.data(),0,ggml_nbytes(w));ggml_backend_tensor_set(ref,decoded.data(),0,ggml_nbytes(ref));
    std::vector<float> input(dim*tokens);for(size_t i=0;i<input.size();++i)input[i]=std::sin(float(i)*.13f)*.1f;
    std::vector<int32_t> selected(routes*tokens);for(size_t i=0;i<selected.size();++i)selected[i]=i%experts;
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));ggml_backend_tensor_set(ids,selected.data(),0,ggml_nbytes(ids));
    std::vector<float> values(rank*vocab);for(size_t i=0;i<values.size();++i)values[i]=float(int(i%17)-8)*.03125f;
    std::vector<ggml_bf16_t> bf(values.size());ggml_fp32_to_bf16_row_ref(values.data(),bf.data(),values.size());
    for(auto*t:{markov,head})ggml_backend_tensor_set(t,bf.data(),0,ggml_nbytes(t));
    int32_t token=7;ggml_backend_tensor_set(seed,&token,0,sizeof(token));
    std::vector<float> zeros(vocab);ggml_backend_tensor_set(bias,zeros.data(),0,ggml_nbytes(bias));
    auto alloc=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));assert(ggml_gallocr_alloc_graph(alloc,graph));
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    std::vector<float>a(outdim*routes*tokens),r(a.size()),l(vocab);
    ggml_backend_tensor_get(actual,a.data(),0,a.size()*4);ggml_backend_tensor_get(reference,r.data(),0,r.size()*4);ggml_backend_tensor_get(logits,l.data(),0,l.size()*4);
    double error=0,energy=0;for(size_t i=0;i<a.size();++i){assert(std::isfinite(a[i]));error+=std::pow(double(a[i])-r[i],2);energy+=double(r[i])*r[i];}
    const double nmse=error/std::max(energy,1e-20);std::cout<<"MTP native MXFP4 MMID tokens="<<tokens<<" NMSE="<<nmse<<'\n';assert(nmse<2e-4);
    for(int row=0;row<vocab;++row){float expected=0;for(int j=0;j<rank;++j)expected+=values[row*rank+j]*values[token*rank+j];assert(std::isfinite(l[row])&&std::abs(l[row]-expected)<1e-6f);}
    ggml_gallocr_free(alloc);ggml_backend_buffer_free(buffer);ggml_free(ctx);
}
int main(){auto backend=ggml_backend_cuda_init(0);assert(backend);for(int q:{1,5})check(backend,q);ggml_backend_free(backend);}
