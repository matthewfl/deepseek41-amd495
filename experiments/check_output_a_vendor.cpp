// Existing ggml batched output-A: actual permuted group layout, Q8 vs vendor.
// Adapted from lab probe_dense_shapes_lt.cpp, no new GPU kernels.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
int main(int argc,char **argv){
 const int K=4096,M=1024,N=argc>1?std::atoi(argv[1]):8192;
 constexpr int G=8;
 if(N<512||N>8192||K<64||K>8192||K%64||M<1||M>32768)return 2;
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);setenv("GGML_CUDA_MMB_DENSE_Q8","1",1);setenv("GGML_CUDA_F16_LT","1",1);setenv("GGML_CUDA_DISABLE_GRAPHS_DEVICES","0",1);
 std::mt19937 rng(495);std::normal_distribution<float> normal(0,1);
 std::vector<float>w(size_t(K)*M*G),x(size_t(K)*N*G);
 for(size_t i=0;i<w.size();++i)w[i]=float(int((i*17+31)%257)-128)/8192.f;for(size_t i=0;i<x.size();++i)x[i]=float(int((i*29+43)%509)-254)/256.f;
 std::vector<unsigned char>packed(ggml_row_size(GGML_TYPE_Q8_0,K)*M*G);
 ggml_quantize_chunk(GGML_TYPE_Q8_0,w.data(),packed.data(),0,M*G,K,nullptr);
 auto traits=ggml_get_type_traits(GGML_TYPE_Q8_0);
 for(int r=0;r<M*G;++r)traits->to_float(packed.data()+size_t(r)*ggml_row_size(GGML_TYPE_Q8_0,K),w.data()+size_t(r)*K,K);
 auto be=ggml_backend_cuda_init(0);if(!be)return 3;
 auto ctx=ggml_init({4u<<20,nullptr,true});
 auto W=ggml_new_tensor_3d(ctx,GGML_TYPE_Q8_0,K,M,G);
 auto X=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,K,G,N);
 auto XP=ggml_permute(ctx,X,0,2,1,3); // actual output-A layout [K,N,G], token stride K*G
 auto WF=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,K,M,G);
 auto WB=ggml_new_tensor_3d(ctx,GGML_TYPE_BF16,K,M,G);
 auto dense=ggml_mul_mat(ctx,W,XP);
 auto staged=ggml_mul_mat(ctx,WF,ggml_cast(ctx,XP,GGML_TYPE_F16));
 auto lt=ggml_mul_mat(ctx,ggml_cast(ctx,ggml_cast(ctx,W,GGML_TYPE_F32),GGML_TYPE_F16),ggml_cast(ctx,XP,GGML_TYPE_F16));
 auto bf=ggml_mul_mat(ctx,WB,ggml_cast(ctx,XP,GGML_TYPE_BF16));
 auto blt=ggml_mul_mat(ctx,ggml_cast(ctx,ggml_cast(ctx,W,GGML_TYPE_F32),GGML_TYPE_BF16),ggml_cast(ctx,XP,GGML_TYPE_BF16));
 for(auto out:{staged,lt,bf,blt})ggml_mul_mat_set_prec(out,GGML_PREC_F32);
 auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);if(!buf)return 4;
 ggml_backend_tensor_set(W,packed.data(),0,packed.size());ggml_backend_tensor_set(X,x.data(),0,x.size()*4);
 std::vector<ggml_fp16_t> wf(w.size());for(size_t i=0;i<w.size();++i)wf[i]=ggml_fp32_to_fp16(w[i]);
 ggml_backend_tensor_set(WF,wf.data(),0,wf.size()*2);
 std::vector<ggml_bf16_t> wb(w.size());for(size_t i=0;i<w.size();++i)wb[i]=ggml_fp32_to_bf16(w[i]);ggml_backend_tensor_set(WB,wb.data(),0,wb.size()*2);
 int mode=0;
 for(auto out:{dense,staged,lt,bf,blt}){
  auto graph=ggml_new_graph_custom(ctx,32,false);ggml_build_forward_expand(graph,out);
  for(int i=0;i<2;++i)if(ggml_backend_graph_compute(be,graph)!=GGML_STATUS_SUCCESS)return 5;
  ggml_backend_synchronize(be);
  auto started=std::chrono::steady_clock::now();
  for(int i=0;i<5;++i)if(ggml_backend_graph_compute(be,graph)!=GGML_STATUS_SUCCESS)return 5;
  ggml_backend_synchronize(be);
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count()/5;
  std::vector<float>y(size_t(M)*N*G);ggml_backend_tensor_get(out,y.data(),0,y.size()*4);
  double err=0,power=0;
  for(int j=0;j<128;++j){int row=(j*31)%M,col=(j*61)%N,g=j%G;double ref=0;
   for(int k=0;k<K;++k)ref+=double(w[(size_t(g)*M+row)*K+k])*x[(size_t(col)*G+g)*K+k];
   double d=y[(size_t(g)*N+col)*M+row]-ref;err+=d*d;power+=ref*ref;
  }
  for(float v:y)if(!std::isfinite(v))return 6;
  std::printf("mode=%s K=%d M=%d N=%d groups=%d mean_ms=%.6f cpu_nmse=%.12g\n",mode==4?"percall-dequant-BF16-vendor":mode==3?"prestaged-BF16-vendor":mode==2?"percall-dequant-F16-vendor":mode==1?"prestaged-F16-vendor":"batched-Q8-MMQ",K,M,N,G,ms,err/power);std::fflush(stdout);
  if(!std::isfinite(err/power)||err/power>5e-4)return 7;
  ++mode;
 }
 ggml_backend_buffer_free(buf);ggml_free(ctx);ggml_backend_free(be);
}
