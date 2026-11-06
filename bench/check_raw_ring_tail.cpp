// Actual GGML graph-only raw-tail publication control, no model/serving claim.
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda-workspace.h"
#include "ggml-cuda-eager-replay.h"
#include "deepseek4/raw_ring_tail_graph.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
using namespace luce::common;
constexpr int D=512,C=128;
struct Owner {
 ggml_backend_t backend;ggml_context*ctx;ggml_backend_buffer_t buffer;ggml_tensor *srcbase,*src,*ringbase,*ring,*snapshot;ggml_cgraph*graph;int rows,pad;
 Owner(ggml_backend_t b,int n,int64_t pos,int padding,bool spans):backend(b),rows(n),pad(padding){
  ctx=ggml_init({2u<<20,nullptr,true});assert(ctx);srcbase=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D+pad,n);src=ggml_view_2d(ctx,srcbase,D,n,srcbase->nb[1],0);
  ringbase=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,D+pad,C+2);ring=ggml_view_2d(ctx,ringbase,D,C,ringbase->nb[1],ringbase->nb[1]);
  graph=ggml_new_graph_custom(ctx,2048,false);snapshot=ggml_cont(ctx,ring);ggml_set_output(snapshot);ggml_build_forward_expand(graph,snapshot);
  if(spans)assert(ds41_build_raw_ring_tail_spans(ctx,graph,src,ring,pos,n,C));
  else for(int i=std::max(0,n-C);i<n;i++){
   auto*s=ggml_view_2d(ctx,src,D,1,src->nb[1],size_t(i)*src->nb[1]);auto*d=ggml_view_2d(ctx,ring,D,1,ring->nb[1],size_t((pos+i)%C)*ring->nb[1]);
   ggml_build_forward_expand(graph,ggml_cpy(ctx,ggml_cast(ctx,s,GGML_TYPE_F16),d));}
  buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
 }
 ~Owner(){ggml_backend_synchronize(backend);ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(ctx),ggml_get_mem_size(ctx));ggml_backend_buffer_free(buffer);ggml_free(ctx);}
};
float value(size_t i){uint32_t x=uint32_t(i)*1664525+1013904223;x^=x>>13;return (int(x%200001)-100000)*0.000013f;}
int main(){setvbuf(stdout,nullptr,_IONBF,0);setenv("LUCE_HIP_NO_AUTO_UMA","1",1);unsetenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);setenv("GGML_CUDA_EAGER_REPLAY","0",1);
 auto backend=ggml_backend_cuda_init(0);assert(backend);ggml_backend_cuda_set_graphs_disabled_override(true);auto metadata=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(metadata,512u<<20);auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,64u<<20,metadata,256u<<20);assert(ggml_backend_cuda_set_workspace_provider(backend,provider));bank->set_coverage(MandatoryWorkspaceBank::Required);
 for(int n:{1,6,64,127,128,129,2048,4096})for(int pos:{0,1,63,127})for(int pad:{0,16}){
  std::vector<float>source(size_t(D+pad)*n);for(size_t i=0;i<source.size();i++)source[i]=value(i);source[0]=-0.f;source[1]=0.0000000298023223876953125f;source[2]=1.00048828125f;
  std::vector<half>initial(size_t(D+pad)*(C+2)),expected;for(size_t i=0;i<initial.size();i++)initial[i]=__float2half_rn(value(i+99));expected=initial;
  for(int i=std::max(0,n-C);i<n;i++)for(int d=0;d<D;d++)expected[size_t((pos+i)%C+1)*(D+pad)+d]=__float2half_rn(source[size_t(i)*(D+pad)+d]);
  std::shared_ptr<Owner>owners[2];
  for(int arm=0;arm<2;arm++){
   auto o=std::make_shared<Owner>(backend,n,pos,pad,arm);owners[arm]=o;ggml_cuda_graph_pool_estimate estimate;assert(ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0),o->graph,&estimate)&&estimate.complete);auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,std::max<size_t>(4096,(estimate.total_charge+4095)/4096*4096));assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
   auto upload=[&](){ggml_backend_tensor_set(o->srcbase,source.data(),0,source.size()*4);ggml_backend_tensor_set(o->ringbase,initial.data(),0,initial.size()*2);};
   auto check=[&](){std::vector<half>actual(initial.size()),snap(D*C);ggml_backend_tensor_get(o->ringbase,actual.data(),0,actual.size()*2);ggml_backend_tensor_get(o->snapshot,snap.data(),0,snap.size()*2);assert(!memcmp(actual.data(),expected.data(),actual.size()*2));for(int r=0;r<C;r++)assert(!memcmp(snap.data()+r*D,initial.data()+size_t(r+1)*(D+pad),D*2));};
   upload();assert(ggml_backend_graph_compute(backend,o->graph)==GGML_STATUS_SUCCESS);check();
   if(n==2048&&pos==1&&pad==0){ggml_cuda_eager_replay_stats before{},after{};assert(ggml_backend_cuda_eager_replay_get_stats(backend,&before));setenv("GGML_CUDA_EAGER_REPLAY","1",1);for(int k=0;k<4;k++){upload();if(!ggml_backend_cuda_eager_replay_begin(backend,o->graph,std::static_pointer_cast<const void>(o))){ggml_cuda_eager_replay_stats fail{};ggml_backend_cuda_eager_replay_get_stats(backend,&fail);printf("BEGIN_FAILURE %s\n",fail.last_fallback);assert(false);}assert(ggml_backend_graph_compute(backend,o->graph)==GGML_STATUS_SUCCESS);ggml_backend_cuda_eager_replay_end(backend);check();}assert(ggml_backend_cuda_eager_replay_get_stats(backend,&after));printf("REPLAY arm%d captures%llu replays%llu fallbacks%llu last%s\n",arm,(unsigned long long)(after.captures-before.captures),(unsigned long long)(after.replays-before.replays),(unsigned long long)(after.fallbacks-before.fallbacks),after.last_fallback);assert(after.captures>before.captures&&after.replays>=before.replays+2&&after.fallbacks==before.fallbacks);setenv("GGML_CUDA_EAGER_REPLAY","0",1);}
   printf("PASS n%d pos%d pad%d arm%d nodes%d largest%zu pool%zu fullring_snapshot_canaries_RNE_exact\n",n,pos,pad,arm,o->graph->n_nodes,estimate.largest_request,estimate.total_charge);
   ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(o->ctx),ggml_get_mem_size(o->ctx));assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));
  }
  if(n==2048&&pos==1&&pad==0){auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));hipEvent_t a,b;assert(hipEventCreate(&a)==hipSuccess&&hipEventCreate(&b)==hipSuccess);for(int rep=0;rep<4;rep++)for(int j=0;j<2;j++){int arm=rep%2?1-j:j;auto o=owners[arm];ggml_cuda_graph_pool_estimate est;assert(ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0),o->graph,&est));auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,std::max<size_t>(4096,(est.total_charge+4095)/4096*4096));assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));ggml_backend_synchronize(backend);auto start=std::chrono::steady_clock::now();assert(hipEventRecord(a,stream)==hipSuccess);for(int k=0;k<20;k++)assert(ggml_backend_graph_compute(backend,o->graph)==GGML_STATUS_SUCCESS);assert(hipEventRecord(b,stream)==hipSuccess&&hipEventSynchronize(b)==hipSuccess);float ms;assert(hipEventElapsedTime(&ms,a,b)==hipSuccess);printf("TIME rep%d arm%d GPU_ms%.9g CPU_ms%.9g fullsnapshot_and_ringcommit\n",rep,arm,ms/20,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/20);assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));}assert(hipEventDestroy(a)==hipSuccess);assert(hipEventDestroy(b)==hipSuccess);}
 }
 ggml_backend_free(backend);assert(ggml_backend_cuda_clear_workspace_provider(0,provider));puts("PASS raw ring spans actualGGML");
}
