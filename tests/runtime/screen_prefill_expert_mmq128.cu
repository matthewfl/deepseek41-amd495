// Diagnostic only: existing resource-admitted integer MMQ at8192 tokens/384 experts.
// Compile while serving; execute only after explicit GPU-window coordination.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_batched_mixed_ffn.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmid.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include "ggml-cuda/mmb.cuh"
#include "ggml-ds41-bulk.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#define CK(call) do { auto error=(call); if(error!=hipSuccess) { fprintf(stderr,"line%d %s\n",__LINE__,hipGetErrorString(error)); std::abort(); } } while(0)
constexpr int D=5120,H=2304,Q=8192,R=6,N=Q*R,E=384;
template<class T> T *allocate(size_t n) { T *p; CK(hipMalloc(&p,n*sizeof(T))); return p; }
template<class T> T *upload(const std::vector<T> &v) { auto *p=allocate<T>(v.size()); CK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice)); return p; }
struct Metrics { double nmse,maxabs,maxrel; };
static Metrics compare(const std::vector<float>&a,const std::vector<float>&b) {
 assert(a.size()==b.size()); double error=0,energy=0,maxabs=0,maxref=0;
 for(size_t i=0;i<a.size();++i) { assert(std::isfinite(a[i])&&std::isfinite(b[i])); double d=double(a[i])-b[i];error+=d*d;energy+=double(b[i])*b[i];maxabs=std::max(maxabs,std::abs(d));maxref=std::max(maxref,std::abs(double(b[i]))); }
 return {error/std::max(energy,1e-30),maxabs,maxabs/std::max(maxref,1e-30)};
}
static void report(const char *name, Metrics m) { printf("CHECK %s NMSE=%.9g maxabs=%.9g maxabs_over_maxref=%.9g\n",name,m.nmse,m.maxabs,m.maxrel); fflush(stdout); }
__global__ void activate(const float *g,const float *u,float *hidden) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<N*H) hidden[i]=ggml_cuda_op_swiglu_ds4_single(g[i],u[i],10.f);
}
__global__ void combine(const float *routed,const float *routing,float *out,bool already_weighted) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=Q*D)return; int t=i/D,d=i%D; float sum=0;
 for(int r=0;r<R;++r) { int row=t*R+r; if(routing[row]!=0)sum+=routed[row*D+d]*(already_weighted?1.f:routing[row]); }
 out[i]=sum;
}
template<class F> static double timed(hipStream_t stream,F fn) {
 hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));fn();CK(hipStreamSynchronize(stream));
 std::vector<float> samples;
 for(int rep=0;rep<5;++rep){CK(hipEventRecord(a,stream));fn();CK(hipEventRecord(b,stream));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));samples.push_back(ms);}
 std::sort(samples.begin(),samples.end());CK(hipEventDestroy(a));CK(hipEventDestroy(b));return samples[2];
}
static std::vector<float> read(const float*p,size_t n) {std::vector<float>v(n);CK(hipMemcpy(v.data(),p,n*sizeof(float),hipMemcpyDeviceToHost));return v;}


int main() {
 auto backend=ggml_backend_cuda_init(0);assert(backend);
 auto &ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);auto stream=ctx.stream();
 std::mt19937 rng(14071);std::uniform_real_distribution<float> dist(-1,1);
 std::vector<uint64_t> pointers(6*E,0);
 for(int p=0;p<3;++p)for(int e=0;e<E;++e){
  const int stride=p==2?84:66;std::vector<uint8_t> bytes(size_t(D)*H/256*stride);
  for(auto &v:bytes)v=uint8_t(rng());
  auto scale=ggml_fp32_to_fp16(.0005f+e*.0000005f+p*.00001f),minimum=ggml_fp32_to_fp16(.0002f+e*.0000002f);
  for(size_t at=0;at<bytes.size();at+=stride){memcpy(bytes.data()+at+(p==2?80:0),&scale,2);if(p==2)memcpy(bytes.data()+at+82,&minimum,2);}
  pointers[p*E+e]=uint64_t(upload(bytes));
 }
 std::vector<float> input(size_t(Q)*D),routing(N),zero(size_t(Q)*D,0.f);
 for(auto &v:input)v=dist(rng);
 for(int t=0;t<Q;++t)for(int r=0;r<R;++r)routing[t*R+r]=(r==5&&t%7==0)?0.f:float(r+1)/21;
 auto *dx=upload(input),*dr=upload(routing);auto *dp=upload(pointers);auto *df=upload(std::vector<uint8_t>(E,16));auto *di=allocate<int>(N);
 auto *srcmap=allocate<int>(N+128),*dstmap=allocate<int>(N+128),*bounds=allocate<int>(E+1);
 CK(hipMemset(srcmap,0,(N+128)*4));CK(hipMemset(dstmap,0,(N+128)*4));
 auto *qx=allocate<block_q8_1_mmq>(size_t(N)*D/128+128),*qh=allocate<block_q8_1_mmq>(size_t(N)*H/128+128);
 auto *gate=allocate<float>(size_t(N)*H),*up=allocate<float>(size_t(N)*H),*hidden=allocate<float>(size_t(N)*H),*down=allocate<float>(size_t(N)*D),*candidate_out=allocate<float>(size_t(Q)*D);
 auto *gc=ggml_init({32<<20,nullptr,true});assert(gc);
 auto *x=ggml_new_tensor_2d(gc,GGML_TYPE_F32,D,Q),*ids=ggml_new_tensor_2d(gc,GGML_TYPE_I32,R,Q),*routing_t=ggml_new_tensor_2d(gc,GGML_TYPE_F32,R,Q),*ptr=ggml_new_tensor_2d(gc,GGML_TYPE_I64,E,6),*fmt=ggml_new_tensor_1d(gc,GGML_TYPE_I8,E),*shared=ggml_new_tensor_2d(gc,GGML_TYPE_F32,D,Q);
 x->data=dx;ids->data=di;routing_t->data=dr;ptr->data=dp;fmt->data=df;shared->data=upload(zero);
 auto *op=ggml_ds41_bulk_ffn(gc,x,ids,routing_t,ptr,fmt,shared,H,10.f);
 op->data=allocate<float>(size_t(Q)*D);op->src[5]->data=allocate<uint8_t>(ggml_nbytes(op->src[5]));
 const auto &dev=ggml_cuda_info().devices[0];printf("MMQ_RESOURCE IQ2_x128_LDS=%zu Q2_x128_LDS=%zu limit=%zu mmq_y=%d\n",mmq_get_nbytes_shared<GGML_TYPE_IQ2_XXS>(128,get_mmq_y_host(dev.cc),dev.cc,dev.warp_size,mmq_get_nwarps_host(dev.cc,dev.warp_size)),mmq_get_nbytes_shared<GGML_TYPE_Q2_K>(128,get_mmq_y_host(dev.cc),dev.cc,dev.warp_size,mmq_get_nwarps_host(dev.cc,dev.warp_size)),dev.smpbo,get_mmq_y_host(dev.cc));fflush(stdout);
 auto grouping=[&]{ggml_cuda_launch_mm_ids_helper(di,srcmap,dstmap,bounds,E,Q,R,1,R,1,stream);};
 auto quant_input=[&]{quantize_mmq_q8_1_cuda(dx,srcmap,qx,GGML_TYPE_IQ2_XXS,D,D,0,0,D,N,1,1,stream);};
 auto quant_hidden=[&]{quantize_mmq_q8_1_cuda(hidden,dstmap,qh,GGML_TYPE_Q2_K,H,H,0,0,H,N,1,1,stream);};
 int max_count=0;
 auto project=[&](int p){const int K=p==2?H:D,M=p==2?D:H;
  mmq_args args{};args.x=reinterpret_cast<const char*>(pointers[p*E]);args.type_x=p==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
  args.y=reinterpret_cast<const int*>(p==2?qh:qx);args.ids_dst=dstmap;args.expert_bounds=bounds;args.dst=p==0?gate:p==1?up:down;
  args.ncols_x=K;args.nrows_x=M;args.ncols_dst=N;args.stride_row_x=K/256;args.ncols_y=N;args.nrows_dst=M;
  args.nchannels_x=E;args.nchannels_y=E;args.nsamples_x=1;args.nsamples_y=1;args.ncols_max=max_count;args.use_stream_k=false;
  args.expert_pointers=reinterpret_cast<const char *const*>(dp+p*E);
  if(p==2)mul_mat_q_case<GGML_TYPE_Q2_K>(ctx,args,stream);else mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx,args,stream);
 };
 auto activation=[&]{activate<<<(N*H+255)/256,256,0,stream>>>(gate,up,hidden);};
 auto combination=[&]{combine<<<(Q*D+255)/256,256,0,stream>>>(down,dr,candidate_out,false);};
 auto candidate=[&]{grouping();CK(hipGetLastError());quant_input();CK(hipGetLastError());project(0);CK(hipGetLastError());project(1);CK(hipGetLastError());activation();CK(hipGetLastError());quant_hidden();CK(hipGetLastError());project(2);CK(hipGetLastError());combination();CK(hipGetLastError());};
 auto baseline=[&]{ggml_cuda_op_ds41_bulk_ffn(ctx,op);};
 printf("ALLOC baseline_scratch=%zu candidate_quant=%zu candidate_projection_buffers=%zu weight_bytes=%zu policy=BF16_vs_Q8_changed\n",ggml_nbytes(op->src[5]),(size_t(N)*(D+H)/128+256)*sizeof(block_q8_1_mmq),size_t(N)*(3*H+D)*4,size_t(E)*9953280);fflush(stdout);
 for(int scenario=0;scenario<2;++scenario){
  std::vector<int> selected(N),counts(E);
  for(int t=0;t<Q;++t)for(int r=0;r<R;++r){int s=t/2048,local=t%2048;int e=scenario==0?(local*R+r+s*17)%E:r<4?(local*4+r+s*17)%96:96+(local*2+r-4+s*41)%288;selected[t*R+r]=e;++counts[e];}
  max_count=*std::max_element(counts.begin(),counts.end());CK(hipMemcpyAsync(di,selected.data(),N*4,hipMemcpyHostToDevice,stream));
  baseline();candidate();CK(hipStreamSynchronize(stream));
  auto ref=read(static_cast<float*>(op->data),size_t(Q)*D),got=read(candidate_out,size_t(Q)*D);report(scenario?"hot_skew_Q8_vs_BF16":"uniform_Q8_vs_BF16",compare(got,ref));
  std::vector<int> actual(E+1);CK(hipMemcpy(actual.data(),bounds,(E+1)*4,hipMemcpyDeviceToHost));for(int e=0;e<E;++e)assert(actual[e+1]-actual[e]==counts[e]);
  printf("TOTAL scenario=%d min_routes=%d max_routes=%d BF16_bulk_ms=%.6f existing_MMQ_ms=%.6f\n",scenario,*std::min_element(counts.begin(),counts.end()),max_count,timed(stream,baseline),timed(stream,candidate));fflush(stdout);
  candidate();CK(hipStreamSynchronize(stream));
  printf("MMQ_COMPONENT scenario=%d group=%.6f input_Q8=%.6f gate=%.6f up=%.6f activation=%.6f hidden_Q8=%.6f down=%.6f combine=%.6f\n",scenario,timed(stream,grouping),timed(stream,quant_input),timed(stream,[&]{project(0);}),timed(stream,[&]{project(1);}),timed(stream,activation),timed(stream,quant_hidden),timed(stream,[&]{project(2);}),timed(stream,combination));fflush(stdout);
 }
}
