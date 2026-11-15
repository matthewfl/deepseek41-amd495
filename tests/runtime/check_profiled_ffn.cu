// Small random-weight qualification; no model loading or source I/O.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_profiled_ffn.cuh"
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_grouped_ffn.cuh"
#include "ggml-quants.h"
#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#define CK(x) do { auto e=(x);if(e!=hipSuccess){fprintf(stderr,"line %d: %s\n",__LINE__,hipGetErrorString(e));abort();} } while(0)
template<class T>T *upload(const std::vector<T>&v){T*p;CK(hipMalloc(&p,v.size()*sizeof(T)));CK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
template<class T>T *alloc(size_t n){T*p;CK(hipMalloc(&p,n*sizeof(T)));return p;}
static void run(int tokens,bool shared,int first_profile=0) {
 constexpr int D=512,H=256,E=4,B=3*E,R=6;
 const int routes=R*tokens,inputs=shared?1:routes;
 std::mt19937 rng(495+tokens);std::normal_distribution<float>random(0.f,.1f);
 std::vector<uint8_t>formats(B,16);formats[0]=4;formats[2]=1;formats[2*E+3]=4;formats[E]=formats[E+2]=1;
 std::vector<uint64_t>pointers(6*B);std::vector<void*>owned;
 for(int e=0;e<B;++e)for(int p=0;p<(formats[e]==4?6:3);++p) {
  const int cols=p%3==2?H:D, rows=p%3==2?D:H;
  std::vector<uint8_t>packed;
  if(formats[e]==4) {
   packed.resize(size_t(rows)*cols/(p>=3?32:2));
   for(auto &x:packed)x=p>=3?121:uint8_t(rng());
  } else {
   auto type=formats[e]==1?GGML_TYPE_IQ1_S:p==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
   std::vector<float>w(size_t(rows)*cols),importance(cols,1.f);for(auto &x:w)x=random(rng);
   packed.resize(size_t(rows)*ggml_row_size(type,cols));
   assert(ggml_quantize_chunk(type,w.data(),packed.data(),0,rows,cols,importance.data())==packed.size());
  }
  auto *device=upload(packed);owned.push_back(device);pointers[p*B+e]=uint64_t(device);
 }
 // Full expert1 aliases its compact version. Full expert3 retains its own
 // compact payload while fast1/fast2 fall back to a ready native version.
 for(int p=0;p<6;++p)pointers[p*B+1]=pointers[p*B+2*E+1];
 std::vector<ds41_sample_row>rows(tokens);for(int t=0;t<tokens;++t)rows[t]={99,uint64_t(65536+t),7,1,uint64_t((t+first_profile)%3)};
 std::vector<int32_t>ids(routes),expected_ids(routes);
 std::vector<float>x(size_t(inputs)*D),routing(routes);for(auto &v:x)v=random(rng);
 for(int r=0;r<routes;++r) {
  ids[r]=(r+r/R)%E;routing[r]=r%7==0?0.f:.25f;
  int profile=int(rows[r/R].serving_profile),e=ids[r];
  int bank=profile==1?(formats[E+e]==1?1:2):profile;
  if(profile==0&&e==1)bank=2;
  expected_ids[r]=bank*E+e;
 }
 auto*dp=upload(pointers);auto*df=upload(formats);auto*di=upload(ids);auto*controls=upload(rows);
 auto*dx=upload(x);auto*dr=upload(routing);auto*selected=alloc<int32_t>(routes);
 auto*out=alloc<float>(size_t(routes)*D);auto*ref=alloc<float>(size_t(routes)*D);
 auto*expected=upload(expected_ids);
 const size_t bytes=ds41_mixed::wide_workspace_bytes(D,H,routes);
 auto*scratch=alloc<uint8_t>(bytes+256);auto w=ds41_mixed::wide_workspace_from_buffer(scratch,D,H,routes);
 CK(hipMemset(scratch+bytes,0x5a,256));
 for(int r=0;r<routes;++r) {
  auto *input=dx+(shared?0:r*D);
  if(formats[expected_ids[r]]==1)
   CK(ds41_compact_tier::launch(dp,df,expected+r,input,dr+r,ref+r*D,w,D,H,1,1,B,D,10.f,0,true));
  else CK(ds41_mixed::launch(dp,df,expected+r,input,dr+r,ref+r*D,w,D,H,1,B,D,10.f,0));
 }
 CK(ds41_profiled::launch(dp,df,di,controls,selected,dx,dr,out,w,D,H,E,R,tokens,inputs,D,10.f,0));
 std::vector<int32_t>got_ids(routes);CK(hipMemcpy(got_ids.data(),selected,routes*4,hipMemcpyDeviceToHost));assert(got_ids==expected_ids);
 std::vector<float>a(size_t(routes)*D),b(a.size());CK(hipMemcpy(a.data(),out,a.size()*4,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),ref,b.size()*4,hipMemcpyDeviceToHost));
 double error=0,energy=0;for(size_t i=0;i<a.size();++i){assert(std::isfinite(a[i])&&std::isfinite(b[i]));double d=double(a[i])-b[i];error+=d*d;energy+=double(b[i])*b[i];}
 double nmse=error/std::max(energy,1e-30);assert(nmse<1e-10);
 // The ordinary FULL entrypoints consume the same published descriptors,
 // including IQ1 active versions. Compare against the independent per-route
 // compact/native references above, rather than comparing new kernels alone.
 auto compare_full=[&] {
  CK(hipMemcpy(a.data(),out,a.size()*4,hipMemcpyDeviceToHost));
  double error=0,energy=0;
  for(size_t i=0;i<a.size();++i){assert(std::isfinite(a[i]));double d=double(a[i])-b[i];error+=d*d;energy+=double(b[i])*b[i];}
  assert(error/std::max(energy,1e-30)<1e-10);
 };
 if(shared) {
  CK(ds41_mixed::launch(dp,df,expected,dx,dr,out,w,D,H,routes,B,D,10.f,0));
  compare_full();
 } else {
  CK(ds41_mixed::launch_batched_wide(dp,df,expected,dx,dr,out,w,D,H,routes,B,D,10.f,0));
  compare_full();
  if(routes<=32) {
   CK(ds41_mixed::launch_batched(dp,df,expected,dx,dr,out,w,D,H,routes,B,D,10.f,0));
   compare_full();
  }
  auto *groups=alloc<ds41_grouped_ffn::Triple>(routes/2);
  auto *fallback=alloc<int>(routes);
  CK(ds41_grouped_ffn::launch(dp,df,expected,dx,dr,out,w,groups,fallback,D,H,routes,B,10.f,0));
  compare_full();
  CK(hipFree(groups));CK(hipFree(fallback));
 }
 // Invalid profile and padded rows cannot select an expert or silently run full.
 rows[0].serving_profile=3;CK(hipMemcpy(controls,rows.data(),rows.size()*sizeof(ds41_sample_row),hipMemcpyHostToDevice));
 ds41_profiled::select_routes<<<1,128>>>(dp,df,di,controls,selected,E,R,tokens);CK(hipGetLastError());
 CK(hipMemcpy(got_ids.data(),selected,routes*4,hipMemcpyDeviceToHost));for(int r=0;r<R;++r)assert(got_ids[r]==-1);
 rows[0].serving_profile=0;rows[0].valid=0;CK(hipMemcpy(controls,rows.data(),rows.size()*sizeof(ds41_sample_row),hipMemcpyHostToDevice));
 ds41_profiled::select_routes<<<1,128>>>(dp,df,di,controls,selected,E,R,tokens);CK(hipGetLastError());
 CK(hipMemcpy(got_ids.data(),selected,routes*4,hipMemcpyDeviceToHost));for(int r=0;r<R;++r)assert(got_ids[r]==-1);
 if(tokens<=5) {
  auto backend=ggml_backend_cuda_init(0);assert(backend);
  auto ctx=ggml_init({128*ggml_tensor_overhead()+ggml_graph_overhead(),nullptr,true});assert(ctx);
  auto *input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,tokens);
  auto *route_ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,R,tokens);
  auto *route_weights=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,R,tokens);
  auto *banks=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,B,6);
  auto *codecs=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,B);
  auto *identity=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,GGML_DS41_SAMPLE_ROW_WORDS,tokens);
  auto *journal=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,2*E);
  auto *shared_out=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,tokens);
  auto *op=ggml_ds41_profiled_ffn(ctx,input,route_ids,route_weights,banks,codecs,
      shared_out,H,10.f,E,journal,identity,nullptr,0,0);
  auto *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,op);
  auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
  std::vector<float>token_input(D*tokens),shared_values(D*tokens,.01f);
  for(int t=0;t<tokens;++t)std::copy_n(x.data()+(shared?0:t*R*D),D,token_input.data()+t*D);
  // The graph expands each token to its six expert routes. Keep the independent
  // reference inputs identical within each token, as actual model routing does.
  auto reference_input=x;
  if(!shared)for(int t=0;t<tokens;++t)for(int r=1;r<R;++r)
      std::copy_n(reference_input.data()+t*R*D,D,reference_input.data()+(t*R+r)*D);
  CK(hipMemcpy(dx,reference_input.data(),reference_input.size()*4,hipMemcpyHostToDevice));
  for(int r=0;r<routes;++r) {
   auto *v=dx+(shared?0:r*D);
   if(formats[expected_ids[r]]==1)CK(ds41_compact_tier::launch(dp,df,expected+r,v,dr+r,ref+r*D,w,D,H,1,1,B,D,10.f,0,true));
   else CK(ds41_mixed::launch(dp,df,expected+r,v,dr+r,ref+r*D,w,D,H,1,B,D,10.f,0));
  }
  CK(hipMemcpy(b.data(),ref,b.size()*4,hipMemcpyDeviceToHost));
  // Restore genuine profiles after the invalid-control probes above.
  for(int t=0;t<tokens;++t)rows[t]={99,uint64_t(65536+t),7,1,uint64_t((t+first_profile)%3)};
  std::vector<uint64_t>zero(2*E),expected_counts(2*E),actual_counts(2*E);
  ggml_backend_tensor_set(input,token_input.data(),0,token_input.size()*4);
  ggml_backend_tensor_set(route_ids,ids.data(),0,ids.size()*4);
  ggml_backend_tensor_set(route_weights,routing.data(),0,routing.size()*4);
  ggml_backend_tensor_set(banks,pointers.data(),0,pointers.size()*8);
  ggml_backend_tensor_set(codecs,formats.data(),0,formats.size());
  ggml_backend_tensor_set(identity,rows.data(),0,rows.size()*sizeof(ds41_sample_row));
  ggml_backend_tensor_set(journal,zero.data(),0,zero.size()*8);
  ggml_backend_tensor_set(shared_out,shared_values.data(),0,shared_values.size()*4);
  assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
  std::vector<float>result(D*tokens);ggml_backend_tensor_get(op,result.data(),0,result.size()*4);
  for(int t=0;t<tokens;++t)for(int i=0;i<D;++i) {
   float value=0;for(int r=0;r<R;++r)if(routing[t*R+r]!=0.f)value+=b[(t*R+r)*D+i];
   value+=.01f;assert(std::isfinite(result[t*D+i]));
   assert(std::abs(double(value)-result[t*D+i])<1e-6);
  }
  for(int t=0;t<tokens;++t)if(rows[t].serving_profile==0)
   for(int r=0;r<R;++r)if(routing[t*R+r]!=0.f){int e=ids[t*R+r];++expected_counts[e];if(formats[e]==4)++expected_counts[E+e];}
  ggml_backend_tensor_get(journal,actual_counts.data(),0,actual_counts.size()*8);assert(actual_counts==expected_counts);
  ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
 }
 std::vector<uint8_t>guard(256);CK(hipMemcpy(guard.data(),scratch+bytes,256,hipMemcpyDeviceToHost));for(auto v:guard)assert(v==0x5a);
 assert(ds41_profiled::launch(dp,df,di,controls,selected,dx,dr,out,w,D,H,E,2147483647,tokens,inputs,D,10.f,0)==hipErrorInvalidValue);
 printf("PASS profiled FFN tokens=%d shared=%d formats=FP4/IQ1/IQ2 fallback=1 native-fallback=1 pointer-sharing=1 invalid-controls=1 guarded=1 nmse=%.9g\n",tokens,shared,nmse);
 for(void*p:owned)CK(hipFree(p));
 for(void*p:{(void*)dp,(void*)df,(void*)di,(void*)controls,(void*)dx,(void*)dr,(void*)selected,(void*)out,(void*)ref,(void*)expected,(void*)scratch})CK(hipFree(p));
}
int main(){ggml_quantize_init(GGML_TYPE_IQ1_S);ggml_quantize_init(GGML_TYPE_IQ2_XXS);for(int profile=0;profile<3;++profile)run(1,true,profile);for(int tokens:{1,3,5,8,12})run(tokens,false);}
