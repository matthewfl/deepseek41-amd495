// Diagnostic only: one fixed MMQ16 candidate, 24 compact experts x3 routes.
// Compile while serving; execute only after explicit GPU-window coordination.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_batched_mixed_ffn.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmid.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#define CK(call) do { auto error=(call); if(error!=hipSuccess) { fprintf(stderr,"line%d %s\n",__LINE__,hipGetErrorString(error)); std::abort(); } } while(0)
constexpr int D=5120,H=2304,Q=12,R=6,N=Q*R,E=24;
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
 setenv("GGML_CUDA_DISABLE_GRAPHS","1",1);
 auto backend=ggml_backend_cuda_init(0);assert(backend);ggml_backend_cuda_set_graphs_disabled_override(true);
 auto &ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);auto stream=ctx.stream();
 std::mt19937 rng(14071);std::uniform_real_distribution<float> dist(-1,1);
 std::vector<std::vector<unsigned char>> host(3*E);std::vector<uint64_t> pointers(6*E,0);std::vector<void*> owned;
 for(int p=0;p<3;++p)for(int e=0;e<E;++e) {
  const int stride=p==2?84:66;auto &bytes=host[p*E+e];bytes.resize(size_t(D)*H/256*stride);
  for(auto &x:bytes)x=uint8_t(rng());
  const auto scale=__float2half(.002f);
  for(size_t offset=0;offset<bytes.size();offset+=stride){memcpy(bytes.data()+offset+(p==2?80:0),&scale,2);if(p==2)memcpy(bytes.data()+offset+82,&scale,2);}
  auto *device=upload(bytes);pointers[p*E+e]=uint64_t(device);owned.push_back(device);
 }
 std::vector<int> ids(N);std::vector<float> input(N*D),routing(N);
 for(int t=0;t<Q;++t) { for(int d=0;d<D;++d)input[t*R*D+d]=dist(rng);for(int r=0;r<R;++r){ids[t*R+r]=(t/3)*R+r;routing[t*R+r]=r==0&&t%3==1?0.f:float(r+1)/21; if(r)std::copy_n(input.data()+t*R*D,D,input.data()+(t*R+r)*D);} }
 std::vector<uint8_t> formats(E,16);auto *dp=upload(pointers);auto *df=upload(formats);auto *di=upload(ids);auto *dx=upload(input),*dr=upload(routing);
 auto *baseline_routes=allocate<float>(N*D),*baseline_out=allocate<float>(Q*D),*candidate_out=allocate<float>(Q*D);
 auto *workspace=allocate<uint8_t>(ds41_mixed::wide_workspace_bytes(D,H,N));auto ws=ds41_mixed::wide_workspace_from_buffer(workspace,D,H,N);
 // Extra guard rows cover existing MMQ's masked full16-column tail loads.
 auto *srcmap=allocate<int>(N+16),*dstmap=allocate<int>(N+16),*bounds=allocate<int>(E+1);
 CK(hipMemset(srcmap,0,(N+16)*4));CK(hipMemset(dstmap,0,(N+16)*4));
 auto *qx=allocate<block_q8_1_mmq>(N*D/128+16),*qh=allocate<block_q8_1_mmq>(N*H/128+16);
 CK(hipMemset(qx,0,(N*D/128+16)*sizeof(*qx)));CK(hipMemset(qh,0,(N*H/128+16)*sizeof(*qh)));
 auto *gate=allocate<float>(N*H),*up=allocate<float>(N*H),*hidden=allocate<float>(N*H),*down=allocate<float>(N*D);
 auto grouping=[&]{ggml_cuda_launch_mm_ids_helper(di,srcmap,dstmap,bounds,E,Q,R,R,R,R,stream);};
 auto quant_input=[&]{quantize_mmq_q8_1_cuda(dx,srcmap,qx,GGML_TYPE_IQ2_XXS,D,D,0,0,D,N,1,1,stream);};
 auto quant_hidden=[&]{quantize_mmq_q8_1_cuda(hidden,dstmap,qh,GGML_TYPE_Q2_K,H,H,0,0,H,N,1,1,stream);};
 auto project=[&](int p){const int K=p==2?H:D,M=p==2?D:H;
  mmq_args args{};args.x=reinterpret_cast<const char*>(pointers[p*E]);args.type_x=p==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
  args.y=reinterpret_cast<const int*>(p==2?qh:qx);args.ids_dst=dstmap;args.expert_bounds=bounds;args.dst=p==0?gate:p==1?up:down;
  args.ncols_x=K;args.nrows_x=M;args.ncols_dst=N;args.stride_row_x=K/256;args.ncols_y=N;args.nrows_dst=M;
  args.nchannels_x=E;args.nchannels_y=E;args.nsamples_x=1;args.nsamples_y=1;args.ncols_max=3;args.use_stream_k=false;
  args.expert_pointers=reinterpret_cast<const char *const*>(dp+p*E);
  if(p==2)launch_mul_mat_q<GGML_TYPE_Q2_K,16>(ctx,args,stream);else launch_mul_mat_q<GGML_TYPE_IQ2_XXS,16>(ctx,args,stream);
 };
 auto candidate=[&]{grouping();quant_input();project(0);project(1);activate<<<(N*H+255)/256,256,0,stream>>>(gate,up,hidden);quant_hidden();project(2);combine<<<(Q*D+255)/256,256,0,stream>>>(down,dr,candidate_out,false);CK(hipGetLastError());};
 auto baseline=[&]{CK(ds41_mixed::launch_batched_wide(dp,df,di,dx,dr,baseline_routes,ws,D,H,N,E,D,10,stream));combine<<<(Q*D+255)/256,256,0,stream>>>(baseline_routes,dr,baseline_out,true);};
 baseline();candidate();CK(hipStreamSynchronize(stream));
 std::vector<int> actual_bounds(E+1),actual_src(N),actual_dst(N);
 CK(hipMemcpy(actual_bounds.data(),bounds,(E+1)*4,hipMemcpyDeviceToHost));CK(hipMemcpy(actual_src.data(),srcmap,N*4,hipMemcpyDeviceToHost));CK(hipMemcpy(actual_dst.data(),dstmap,N*4,hipMemcpyDeviceToHost));
 for(int e=0;e<=E;++e)assert(actual_bounds[e]==3*e);
 for(int e=0;e<E;++e){unsigned seen=0;for(int local=0;local<3;++local){const int route=actual_dst[e*3+local];assert(route>=0&&route<N&&actual_src[e*3+local]==route&&ids[route]==e);seen|=1u<<((route/R)%3);}assert(seen==7);}
 auto base=read(baseline_out,Q*D),got=read(candidate_out,Q*D);auto error=compare(got,base);report("MMQ16_vs_current_full_token_outputs",error);assert(error.nmse<.03);
 // Independent production q1 launch verifies the exact baseline route pipeline.
 for(int t=0;t<Q;++t)CK(ds41_mixed::launch(dp,df,di+t*R,dx+t*R*D,dr+t*R,down+t*R*D,ws,D,H,R,E,D,10,stream));
 CK(hipStreamSynchronize(stream));auto q1=read(down,N*D),wide=read(baseline_routes,N*D);assert(!memcmp(q1.data(),wide.data(),wide.size()*4));
 candidate();CK(hipStreamSynchronize(stream));auto candidate_routes=read(down,N*D);
 // Independent CPU FP64 oracle: all hidden channels, all six experts, one
 // query from each of four streams;17 down coordinates per query. CPU ggml
 // dequantizers are separate from both device loaders; no Q8 activation edge.
 std::vector<float> cpu_actual,cpu_baseline,cpu_oracle;std::vector<float> grow(D),urow(D),drow(H);std::vector<double> cpu_hidden(H);
 const auto oracle_start=std::chrono::steady_clock::now();
 for(int t:{0,3,6,9}) {std::vector<double> token(17,0);
  for(int r=0;r<R;++r) {const int row=t*R+r,e=ids[row];
   for(int h=0;h<H;++h){dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(host[e].data()+size_t(h)*D/256*66),grow.data(),D);dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(host[E+e].data()+size_t(h)*D/256*66),urow.data(),D);double g=0,u=0;for(int d=0;d<D;++d){g+=double(grow[d])*input[row*D+d];u+=double(urow[d])*input[row*D+d];}g=std::min(g,10.);u=std::clamp(u,-10.,10.);cpu_hidden[h]=g/(1+std::exp(-g))*u;}
   for(int sample=0;sample<17;++sample){int d=sample*(D-1)/16;dequantize_row_q2_K(reinterpret_cast<const block_q2_K*>(host[2*E+e].data()+size_t(d)*H/256*84),drow.data(),H);double sum=0;for(int h=0;h<H;++h)sum+=double(drow[h])*cpu_hidden[h];token[sample]+=sum*routing[row];}
  }
  for(int sample=0;sample<17;++sample){int d=sample*(D-1)/16;cpu_actual.push_back(got[t*D+d]);cpu_baseline.push_back(base[t*D+d]);cpu_oracle.push_back(float(token[sample]));}
 }
 auto oracle_error=compare(cpu_actual,cpu_oracle),base_oracle_error=compare(cpu_baseline,cpu_oracle);report("MMQ16_vs_CPU_FP64_unquantized_sample",oracle_error);report("current_vs_CPU_FP64_unquantized_sample",base_oracle_error);assert(oracle_error.nmse<.05&&base_oracle_error.nmse<.05);
 printf("ORACLE cpu_seconds=%.3f queries=4 routes=24 hidden_full=2304 sampled_output=17\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-oracle_start).count());
 std::vector<double> total[2];
 for(int rep=0;rep<5;++rep)for(int j=0;j<2;++j){int mode=(rep+j)%2;total[mode].push_back(mode?timed(stream,candidate):timed(stream,baseline));}
 for(auto &times:total)std::sort(times.begin(),times.end());printf("TOTAL current_ms=%.6f MMQ16_ms=%.6f speedup=%.3f topology=24experts_x3 streams=4 width=3 payload_MB=%.3f\n",total[0][2],total[1][2],total[0][2]/total[1][2],double(E)*D*H/256*(66*2+84)/1e6);
 candidate();
 const std::array<double,8> ct{timed(stream,grouping),timed(stream,quant_input),timed(stream,[&]{project(0);}),timed(stream,[&]{project(1);}),timed(stream,[&]{activate<<<(N*H+255)/256,256,0,stream>>>(gate,up,hidden);}),timed(stream,quant_hidden),timed(stream,[&]{project(2);}),timed(stream,[&]{combine<<<(Q*D+255)/256,256,0,stream>>>(down,dr,candidate_out,false);})};
 printf("MMQ_COMPONENT grouping=%.6f quant_input=%.6f gate=%.6f up=%.6f activation=%.6f quant_hidden=%.6f down=%.6f combine=%.6f\n",ct[0],ct[1],ct[2],ct[3],ct[4],ct[5],ct[6],ct[7]);
 auto bquant=[&]{ds41_iq1::quantize_rows<<<dim3((D+127)/128,N),128,0,stream>>>(dx,(block_q8_1*)ws.q8_input,D,N,D);};
 auto bgu=[&]{ds41_mixed::compact_gate_up<<<dim3((H+3)/4,N),128,0,stream>>>(dp,df,di,(block_q8_1*)ws.q8_input,ws.hidden,D,H,N,N,E,10);};
 auto bhidden=[&]{ds41_iq1::quantize_rows<<<dim3((H+127)/128,N),128,0,stream>>>(ws.hidden,(block_q8_1*)ws.q8_hidden,H,N,H);};
 auto bdown=[&]{ds41_iq1::route_q2_k_four_rows<16><<<dim3((D+15)/16,N),128,0,stream>>>(dp+2*E,df,di,(block_q8_1*)ws.q8_hidden,baseline_routes,H,D,N,N,E,D,dr);};
 baseline();
 const std::array<double,5> bt{timed(stream,bquant),timed(stream,bgu),timed(stream,bhidden),timed(stream,bdown),timed(stream,[&]{combine<<<(Q*D+255)/256,256,0,stream>>>(baseline_routes,dr,baseline_out,true);})};
 printf("CURRENT_COMPONENT quant_input=%.6f fused_GU_activation=%.6f quant_hidden=%.6f down=%.6f combine=%.6f native_compat_overhead_in_TOTAL=1\n",bt[0],bt[1],bt[2],bt[3],bt[4]);
 // Separate fallback screen: four independently owned native experts; the
 // compact candidate does not change this branch or conflate its timings.
 std::vector<uint64_t> np(6*4);std::vector<uint8_t> nf(4,4);std::vector<int> ni(N);
 for(int e=0;e<4;++e)for(int p=0;p<6;++p){std::vector<uint8_t> bytes(p<3?size_t(D)*H/2:size_t(D)*H/32);for(auto &v:bytes)v=p<3?uint8_t(rng()):121;auto *dev=upload(bytes);np[p*4+e]=uint64_t(dev);owned.push_back(dev);}
 for(int t=0;t<Q;++t)for(int r=0;r<R;++r)ni[t*R+r]=t/3;
 auto *ndp=upload(np);auto *ndf=upload(nf);auto *ndi=upload(ni);
 auto native_fallback=[&]{CK(ds41_mixed::launch_batched_wide(ndp,ndf,ndi,dx,dr,baseline_routes,ws,D,H,N,4,D,10,stream));};
 native_fallback();CK(hipStreamSynchronize(stream));auto native_ref=read(baseline_routes,N*D);
 for(int t=0;t<Q;++t)CK(ds41_mixed::launch(ndp,ndf,ndi+t*R,dx+t*R*D,dr+t*R,down+t*R*D,ws,D,H,R,4,D,10,stream));
 CK(hipStreamSynchronize(stream));auto native_q1=read(down,N*D);assert(!memcmp(native_ref.data(),native_q1.data(),native_ref.size()*4));for(float v:native_ref)assert(std::isfinite(v));
 printf("NATIVE_FALLBACK existing_path_ms=%.6f experts=4 routes=72 bitexact_q1=1 candidate_compact_only=1\n",timed(stream,native_fallback));fflush(stdout);
 ggml_backend_free(backend);
}
