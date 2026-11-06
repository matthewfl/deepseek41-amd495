// Model-free actualGGML/operator/provider/replay qualification; no serving claim.
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda-workspace.h"
#include "ggml-cuda-eager-replay.h"
#include "ggml-ds41-prefill-two-pass.h"
#include "ggml-cuda/ds4-causal.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <vector>
#include <string>
#include <chrono>
#include <numeric>
using namespace luce::common;
#ifndef DS41_TWO_PASS_TOKENS
#define DS41_TWO_PASS_TOKENS 1024
#endif
#ifndef DS41_TWO_PASS_FORWARD_ROPE
#define DS41_TWO_PASS_FORWARD_ROPE 1
#endif
constexpr bool FORWARD_ROPE=DS41_TWO_PASS_FORWARD_ROPE;
constexpr int D=512,H=64,T=DS41_TWO_PASS_TOKENS,KEEP=512,START=131072-T,RATIO=2,COMP=(START+T)/RATIO;
float random_value(size_t i,unsigned seed){uint32_t x=uint32_t(i)+seed*0x9e3779b9u;x^=x>>16;x*=0x7feb352du;x^=x>>15;return (float(x&65535)/65535.f-.5f)*.5f;}
void coefficients(int pair,int position,float &c,float&s){
 const float base=std::pow(10000.f,-2.f/64.f);double theta=pair?double(position)*std::pow(double(base),pair):double(position);
 constexpr double tau=6.2831853071795864769;theta-=tau*std::floor(theta/tau);c=std::cos(float(theta));s=std::sin(float(theta));
}
struct Owner {
 ggml_backend_t backend;ggml_context*ctx;ggml_backend_buffer_t buffer=nullptr;
 ggml_tensor *input,*q,*kv,*top,*sinks,*out;ggml_cgraph*graph;
 int raw;
 Owner(ggml_backend_t b,bool token_major,int prior):backend(b),raw(T+prior){
  ctx=ggml_init({64*ggml_tensor_overhead()+ggml_graph_overhead_custom(64,false),nullptr,true});assert(ctx);
  input=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,D,token_major?H:T,token_major?T:H);
  q=token_major?ggml_permute(ctx,input,0,2,1,3):input;
  kv=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,D,raw+COMP,1);
  top=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,KEEP,T);sinks=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,H);
  out=ggml_flash_attn_ext(ctx,q,kv,kv,nullptr,1.f/std::sqrt(float(D)),0,0);ggml_flash_attn_ext_add_sinks(out,sinks);
  ggml_flash_attn_ext_set_prec(out,GGML_PREC_F32);
  ggml_flash_attn_ext_set_ds4_sparse(out,raw,128,-KEEP,32);ggml_flash_attn_ext_set_ds4_indexer_topk(out,top);
  ggml_flash_attn_ext_set_ds4_inverse_rope(out,START,10000,1,0,1,32,1,4096,FORWARD_ROPE);
  ggml_flash_attn_ext_set_ds4_causal_ratio(out,RATIO);
  assert(ggml_ds41_prefill_two_pass_eligible(out));assert(ggml_backend_supports_op(backend,out));
  graph=ggml_new_graph_custom(ctx,64,false);ggml_build_forward_expand(graph,out);
  buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
 }
 ~Owner(){ggml_backend_synchronize(backend);ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(ctx),ggml_get_mem_size(ctx));ggml_backend_buffer_free(buffer);ggml_free(ctx);}
};
void oracle(const Owner&o,const std::vector<float>&q,const std::vector<half>&kv,const std::vector<int>&top,const std::vector<float>&sink,const std::vector<float>&out){
 double err=0,power=0,mx=0;
 for(int sample=0;sample<32;sample++){
  int t=sample*31%T,h=sample*13%H,dim=sample*37%D;
  auto vis=ds4_causal_visibility(t,T,o.raw,COMP,128,START,RATIO);std::vector<int>rows;
  for(int r=vis.raw_first;r<=vis.raw_last;r++)rows.push_back(r);
  for(int j=0;j<KEEP;j++){int r=top[t*KEEP+j];if(r>=0&&o.raw+r<=vis.comp_last)rows.push_back(o.raw+r);}
  std::vector<float> query(D);for(int d=0;d<D;d+=2){float a=q[(size_t(h)*T+t)*D+d],b=q[(size_t(h)*T+t)*D+d+1];
   if(FORWARD_ROPE && d>=448){float c,s;coefficients((d-448)/2,START+t,c,s);float y=a*c-b*s;b=a*s+b*c;a=y;}
   query[d]=__half2float(__float2half_rn(a));query[d+1]=__half2float(__float2half_rn(b));}
  std::vector<double>score;double maxscore=sink[h];
  for(int r:rows){double dot=0;for(int d=0;d<D;d++)dot+=double(query[d])*__half2float(kv[size_t(r)*D+d]);dot*=1.f/std::sqrt(float(D));score.push_back(dot);maxscore=std::max(maxscore,dot);}
  double den=std::exp(double(sink[h])-maxscore),a=0,b=0;int d0=dim&~1;
  for(size_t j=0;j<rows.size();j++){double w=std::exp(score[j]-maxscore);den+=w;a+=w*__half2float(kv[size_t(rows[j])*D+d0]);b+=w*__half2float(kv[size_t(rows[j])*D+d0+1]);}a/=den;b/=den;
  if(dim>=448){float c,s;coefficients((d0-448)/2,-START-t,c,s);double y=a*c-b*s;b=a*s+b*c;a=y;}
  double exact=(dim&1)?b:a,delta=double(out[(size_t(t)*H+h)*D+dim])-exact;err+=delta*delta;power+=exact*exact;mx=std::max(mx,std::abs(delta));
 }
 printf("ORACLE prior=%d NMSE=%.9g maxabs=%.9g n=32\n",o.raw-T,err/power,mx);assert(err/power<1e-4&&mx<1e-3);
}
int main(int argc,char**argv){
 std::setvbuf(stdout,nullptr,_IONBF,0);
 assert(argc==2&&std::string(argv[1])=="--run");
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);unsetenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
 setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);setenv("GGML_CUDA_MLA_STREAM_WMMA","1",1);setenv("GGML_CUDA_EAGER_REPLAY","0",1);
 auto backend=ggml_backend_cuda_init(0);assert(backend);ggml_backend_cuda_set_graphs_disabled_override(true);
 auto metadata=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(metadata,size_t(2)<<30);
 auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,64u<<20,metadata,256u<<20);
 assert(ggml_backend_cuda_set_workspace_provider(backend,provider));bank->set_coverage(MandatoryWorkspaceBank::Required);
 using Counter=size_t(*)();auto fused_launches=reinterpret_cast<Counter>(dlsym(RTLD_DEFAULT,"ggml_backend_cuda_get_mla_prefill_fused64_launch_count"));assert(fused_launches);auto launches=reinterpret_cast<Counter>(dlsym(RTLD_DEFAULT,"ggml_backend_cuda_get_mla_prefill_two_pass_launch_count"));assert(launches);
 for(int prior:{128,0}){
  std::vector<float> layout_reference;
  for(bool token_major:{false,true}){
   auto owner=std::make_shared<Owner>(backend,token_major,prior);
   ggml_cuda_graph_pool_estimate estimate;assert(ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0),owner->graph,&estimate));
   assert(estimate.complete&&estimate.largest_request==ggml_ds41_prefill_two_pass_layout(T).bytes);
   auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,(estimate.total_charge+4095)/4096*4096);
   assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
   std::vector<half>kv(size_t(owner->raw+COMP)*D);for(size_t i=0;i<kv.size();i++)kv[i]=__float2half_rn(random_value(i,2));
   std::vector<float>sink(H);for(int h=0;h<H;h++)sink[h]=h%8?random_value(h,3)*2:8.f;
   ggml_backend_tensor_set(owner->kv,kv.data(),0,kv.size()*2);ggml_backend_tensor_set(owner->sinks,sink.data(),0,sink.size()*4);
   std::vector<float>canonical(size_t(H)*T*D),physical(canonical.size()),expected(canonical.size()),actual(canonical.size());std::vector<int>top(size_t(T)*KEEP);
   auto upload=[&](int round){
    for(size_t i=0;i<canonical.size();i++)canonical[i]=random_value(i,1+round);
    if(token_major){for(int t=0;t<T;t++)for(int h=0;h<H;h++)std::copy_n(canonical.data()+(size_t(h)*T+t)*D,D,physical.data()+(size_t(t)*H+h)*D);}else physical=canonical;
    static const int sizes[8]={0,1,7,16,31,127,511,512};
    for(int t=0;t<T;t++){const int visible=(START+t+1)/RATIO;int step=visible/KEEP+1;while(std::gcd(step,visible)!=1)++step;for(int j=0;j<KEEP;j++)top[t*KEEP+j]=(round&&j>=sizes[t%8])?-1:(j*step+t*37)%visible;}
    ggml_backend_tensor_set(owner->input,physical.data(),0,physical.size()*4);ggml_backend_tensor_set(owner->top,top.data(),0,top.size()*4);
   };
   std::vector<std::vector<float>> references;
   for(int round=0;round<3;round++){
    upload(round);setenv("GGML_CUDA_EAGER_REPLAY","0",1);setenv("GGML_CUDA_DS41_PREFILL_FUSED64","0",1);size_t count=launches();
    assert(ggml_backend_graph_compute(backend,owner->graph)==GGML_STATUS_SUCCESS);assert(launches()==count+1);
    ggml_backend_tensor_get(owner->out,expected.data(),0,expected.size()*4);
    setenv("GGML_CUDA_DS41_PREFILL_FUSED64","1",1);count=fused_launches();assert(ggml_backend_graph_compute(backend,owner->graph)==GGML_STATUS_SUCCESS);assert(fused_launches()==count+1);ggml_backend_tensor_get(owner->out,actual.data(),0,actual.size()*4);
    if(const char*dump=std::getenv("DS41_FUSED64_OUTPUT_DUMP")){char name[4096];std::snprintf(name,sizeof(name),"%s-p%d-t%d-r%d.bin",dump,prior,int(token_major),round);FILE*f=std::fopen(name,"wb");assert(f);assert(std::fwrite(actual.data(),4,actual.size(),f)==actual.size());assert(std::fclose(f)==0);}
    double e=0,power=0,maxabs=0;for(size_t j=0;j<actual.size();j++){assert(std::isfinite(actual[j]));double d=actual[j]-expected[j];e+=d*d;power+=double(expected[j])*expected[j];maxabs=std::max(maxabs,std::abs(d));}printf("FULL_BACKEND prior%d tokenmajor%d round%d T%d NMSE%.12g maxabs%.12g fused_dispatch1 pack_postRoPE_included1\n",prior,int(token_major),round,T,e/std::max(power,1e-30),maxabs);assert(e/std::max(power,1e-30)<1e-5&&maxabs<1e-3);references.push_back(actual);
   }
   if(prior==128&&!token_major){
    upload(0); // Timing uses full512 selections, not the preceding partial round.
    auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));hipEvent_t a,b;assert(hipEventCreate(&a)==hipSuccess&&hipEventCreate(&b)==hipSuccess);
    for(int rep=0;rep<4;rep++)for(int j=0;j<2;j++){int mode=(rep%2)?1-j:j;setenv("GGML_CUDA_DS41_PREFILL_FUSED64",mode?"1":"0",1);ggml_backend_synchronize(backend);auto start=std::chrono::steady_clock::now();assert(hipEventRecord(a,stream)==hipSuccess);for(int k=0;k<5;k++)assert(ggml_backend_graph_compute(backend,owner->graph)==GGML_STATUS_SUCCESS);assert(hipEventRecord(b,stream)==hipSuccess&&hipEventSynchronize(b)==hipSuccess);double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/5;float ms;assert(hipEventElapsedTime(&ms,a,b)==hipSuccess);printf("TIMING T%d rep%d fused%d HIP_ms%.9g CPU_ms%.9g full_attention_pack_postRoPE_included1\n",T,rep,mode,ms/5,wall);}
    assert(hipEventDestroy(a)==hipSuccess&&hipEventDestroy(b)==hipSuccess);
   }
   setenv("GGML_CUDA_DS41_PREFILL_FUSED64","1",1);
   ggml_cuda_eager_replay_stats before{},after{};assert(ggml_backend_cuda_eager_replay_get_stats(backend,&before));
   setenv("GGML_CUDA_EAGER_REPLAY","1",1);
   for(int iteration=0;iteration<4;iteration++){
    const int round=std::min(iteration,2);upload(round);assert(ggml_backend_cuda_eager_replay_begin(backend,owner->graph,std::static_pointer_cast<const void>(owner)));
    assert(ggml_backend_graph_compute(backend,owner->graph)==GGML_STATUS_SUCCESS);ggml_backend_cuda_eager_replay_end(backend);
    ggml_backend_tensor_get(owner->out,actual.data(),0,actual.size()*4);assert(actual==references[round]);for(float v:actual)assert(std::isfinite(v));
   }
   assert(ggml_backend_cuda_eager_replay_get_stats(backend,&after));printf("REPLAY_DIAGNOSTIC captures=%llu replays=%llu fallbacks=%llu last=%s\n",(unsigned long long)(after.captures-before.captures),(unsigned long long)(after.replays-before.replays),(unsigned long long)(after.fallbacks-before.fallbacks),after.last_fallback);assert(after.captures>before.captures&&after.replays>=before.replays+2&&after.fallbacks==before.fallbacks);
   oracle(*owner,canonical,kv,top,sink,actual);
   if(token_major)assert(actual==layout_reference);else layout_reference=actual;
   ggml_cuda_eager_pool_stats pool{};assert(ggml_backend_cuda_get_eager_pool_stats(backend,&pool));assert(pool.peak_charge<=budget->bytes());
   printf("PASS token_major=%d prior=%d largest=%zu pool=%zu peak=%zu captures=%llu replays=%llu fallbacks=%llu actual_fused64=1 full_output_replay_and_Qlayouts_exact=1\n",int(token_major),prior,estimate.largest_request,estimate.total_charge,pool.peak_charge,(unsigned long long)(after.captures-before.captures),(unsigned long long)(after.replays-before.replays),(unsigned long long)(after.fallbacks-before.fallbacks));fflush(stdout);
   ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(owner->ctx),ggml_get_mem_size(owner->ctx));owner.reset();
   assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));
  }
 }
 ggml_backend_free(backend);assert(ggml_backend_cuda_clear_workspace_provider(0,provider));puts("PASS optin fused64 actualGGML provider/capture/strides/partial-selection/FP64 qualification");
}
