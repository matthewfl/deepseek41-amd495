// Diagnostic only: current-cache replay churn cost; no model payloads.
#include "common.cuh"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda-eager-replay.h"
#include <nlohmann/json.hpp>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>
#include <array>
#include <iostream>
using namespace luce::common;
using Clock=std::chrono::steady_clock;
struct Graph {
 ggml_backend_t b;ggml_context*c;ggml_cgraph*g;ggml_tensor*x,*out;ggml_backend_buffer_t buffer;
 Graph(ggml_backend_t backend):b(backend){
  constexpr int nodes=7000;size_t bytes=(nodes+8)*ggml_tensor_overhead()+ggml_graph_overhead_custom(8192,false)+(1u<<20);
  c=ggml_init({bytes,nullptr,true});assert(c);g=ggml_new_graph_custom(c,8192,false);
  x=ggml_new_tensor_1d(c,GGML_TYPE_F32,256);out=x;ggml_set_name(x,"production_shape_input");
  for(int i=0;i<nodes;++i){out=ggml_scale(c,out,i%2?1.f:1.000001f);ggml_format_name(out,"layer_scale_%04d",i);}
  ggml_set_output(out);ggml_build_forward_expand(g,out);assert(ggml_graph_n_nodes(g)==nodes);
  buffer=ggml_backend_alloc_ctx_tensors_from_buft(c,ggml_backend_get_default_buffer_type(b));assert(buffer);
 }
 void upload(int seed){std::array<float,256>v;for(int i=0;i<256;++i)v[i]=float((i*13+seed*17)%127-63)*.015625f;ggml_backend_tensor_set(x,v.data(),0,sizeof(v));}
 std::vector<float> read(){std::vector<float>v(256);ggml_backend_tensor_get(out,v.data(),0,v.size()*4);return v;}
 void invalidate(){ggml_backend_cuda_graph_invalidate_range(b,ggml_get_mem_buffer(c),ggml_get_mem_size(c));}
 ~Graph(){invalidate();ggml_backend_buffer_free(buffer);ggml_free(c);}
};
int main(){
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
 auto b=ggml_backend_cuda_init(0);assert(b);auto metadata=PinnedOwnerPool::create();
 auto bank=MandatoryWorkspaceBank::create_pinned(metadata,512u<<20);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata,bank,128u<<20,metadata,256u<<20);
 assert(ggml_backend_cuda_set_workspace_provider(b,provider));
 auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,8u<<20);assert(ggml_backend_cuda_set_eager_pool_budget(b,budget));
 {
  Graph a(b),bb(b),c(b),d(b);Graph*graphs[]{&a,&bb,&c,&d};auto proof=std::make_shared<const int>(31);
  auto stats=[&]{ggml_cuda_eager_replay_stats s{};assert(ggml_backend_cuda_eager_replay_get_stats(b,&s));return s;};
  auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(b));hipEvent_t start,stop;assert(hipEventCreate(&start)==hipSuccess);assert(hipEventCreate(&stop)==hipSuccess);
  auto ms=[](auto x,auto y){return std::chrono::duration<double,std::milli>(y-x).count();};
  std::vector<std::vector<float>>oracle;setenv("GGML_CUDA_EAGER_REPLAY","0",1);
  for(int i=0;i<8;++i){a.upload(i);assert(ggml_backend_graph_compute(b,a.g)==GGML_STATUS_SUCCESS);oracle.push_back(a.read());}
  assert(oracle[0]!=oracle[1]);
  auto compute=[&](Graph&g,int seed,const char*mode,bool requested,bool emit){
   g.upload(seed);auto before=stats();auto begin=Clock::now();if(requested)assert(ggml_backend_cuda_eager_replay_begin(b,g.g,proof));auto admitted=Clock::now();
   assert(hipEventRecord(start,stream)==hipSuccess);auto substart=Clock::now();assert(ggml_backend_graph_compute_async(b,g.g)==GGML_STATUS_SUCCESS);auto submitted=Clock::now();
   assert(hipEventRecord(stop,stream)==hipSuccess);ggml_backend_synchronize(b);if(requested)ggml_backend_cuda_eager_replay_end(b);auto end=Clock::now();
   float gpu=0;assert(hipEventElapsedTime(&gpu,start,stop)==hipSuccess);auto after=stats();assert(g.read()==oracle.at(seed));
   const auto warm=after.warmups-before.warmups,capture=after.captures-before.captures,replay=after.replays-before.replays;
   assert(!requested||warm+capture+replay==1);assert(after.fallbacks==before.fallbacks);
   if(emit)std::cout<<nlohmann::json{{"mode",mode},{"seed",seed},{"scope_ms",ms(begin,admitted)},{"submit_ms",ms(substart,submitted)},{"wall_ms",ms(begin,end)},{"event_span_ms",gpu},{"warmups",warm},{"captures",capture},{"replays",replay},{"evictions",after.evictions-before.evictions}}<<std::endl;
  };
  for(int i=0;i<8;++i)compute(a,i,"eager",false,true);
  setenv("GGML_CUDA_EAGER_REPLAY","1",1);
  for(int i=0;i<8;++i){a.invalidate();compute(a,i,"warm",true,true);compute(a,i,"capture",true,true);compute(a,i,"replay",true,true);}
  a.invalidate();for(int i=0;i<16;++i)compute(*graphs[i%4],i%8,"four_way_alternation",true,true);
  a.invalidate();for(int repeat=0;repeat<2;++repeat)for(auto*g:graphs){compute(*g,repeat,"four_way_pairs",true,true);compute(*g,repeat,"four_way_pairs",true,true);}
  assert(hipEventDestroy(start)==hipSuccess);assert(hipEventDestroy(stop)==hipSuccess);
 }
 assert(ggml_backend_cuda_set_eager_pool_budget(b,nullptr));assert(ggml_backend_cuda_set_workspace_provider(b,nullptr));budget.reset();provider.reset();bank.reset();ggml_backend_free(b);
}
