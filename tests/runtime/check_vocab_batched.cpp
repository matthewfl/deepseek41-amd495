#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ds41-vocab.h"
#include <cassert>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdio>
int main(){
 auto backend=ggml_backend_cuda_init(0);assert(backend);
 constexpr int D=5120,V=4096;
 for(int n=1;n<=5;++n)for(bool biased:{false,true})for(int k:{1024,4096}){
 auto ctx=ggml_init({8u<<20,nullptr,true});assert(ctx);
 auto w=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,D,V);
 auto packed=ggml_ds41_vocab_pack(ctx,w);
 auto queries=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,n);
 auto bias=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,V,n);
 auto bat=ggml_ds41_vocab_top1_bias(ctx,w,packed,queries,biased?bias:nullptr,k);
 auto graph=ggml_new_graph_custom(ctx,256,false);
 ggml_set_output(bat);ggml_build_forward_expand(graph,bat);
 std::vector<ggml_tensor*> serial;
 for(int z=0;z<n;++z){
 auto q=ggml_view_2d(ctx,queries,D,1,queries->nb[1],size_t(z)*queries->nb[1]);
 auto b=ggml_view_2d(ctx,bias,V,1,bias->nb[1],size_t(z)*bias->nb[1]);
 auto id=ggml_ds41_vocab_top1_bias(ctx,w,packed,q,biased?b:nullptr,k);
 ggml_set_output(id);ggml_build_forward_expand(graph,id);serial.push_back(id);
 }
 auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
 std::vector<ggml_bf16_t> hw(size_t(D)*V);unsigned rng=713;
 for(auto &x:hw){rng=rng*1664525u+1013904223u;x=ggml_fp32_to_bf16(float(int(rng>>16)-32768)/32768.f);}
 std::vector<float> hq(D*n),hb(V*n);
 for(size_t i=0;i<hq.size();++i)hq[i]=std::sin(float(i)*.073f)*float(i%9+1);
 for(size_t i=0;i<hb.size();++i)hb[i]=std::cos(float(i)*.019f)*.5f;
 ggml_backend_tensor_set(w,hw.data(),0,hw.size()*2);ggml_backend_tensor_set(queries,hq.data(),0,hq.size()*4);ggml_backend_tensor_set(bias,hb.data(),0,hb.size()*4);
 assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
 std::vector<int> actual(n);ggml_backend_tensor_get(bat,actual.data(),0,n*4);
 for(int z=0;z<n;++z){int expected=-1;ggml_backend_tensor_get(serial[z],&expected,0,4);assert(actual[z]==expected);}
 // Multi-query score planes remain bit-identical including optional FP32 bias.
 if(n==2||n==3){
  auto *storage=bat->view_src;const size_t base=size_t(n+n*1280+n*2)*4;
  for(int z=0;z<n;++z){std::vector<float>a(V),b(V);
   ggml_backend_tensor_get(storage,a.data(),base+size_t(z)*V*4,V*4);
   ggml_backend_tensor_get(serial[z]->view_src,b.data(),size_t(1+1280+2)*4,V*4);
   assert(!memcmp(a.data(),b.data(),V*4));
  }
 }
 ggml_backend_synchronize(backend);ggml_backend_buffer_free(buffer);ggml_free(ctx);
 printf("PASS q%d bias%d k%d IDs and scores\n",n,int(biased),k);
 }
 ggml_backend_free(backend);
}
