// Model-free maintained HIP graph replay oracle. No checkpoint/model weights.
#include "common.cuh"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda-eager-replay.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <cassert>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>
using namespace luce::common;
namespace {
constexpr size_t MiB=1u<<20;
struct Graph {
 ggml_backend_t backend=nullptr;
 ggml_context *context=nullptr;
 ggml_backend_buffer_t buffer=nullptr;
 ggml_tensor *weight=nullptr,*input=nullptr,*output=nullptr;
 ggml_cgraph *graph=nullptr;
 int q;
 Graph(ggml_backend_t backend,int width):backend(backend),q(width) {
  context=ggml_init({1u<<20,nullptr,true});assert(context);
  weight=ggml_new_tensor_2d(context,GGML_TYPE_MXFP8,256,128);
  input=ggml_new_tensor_2d(context,GGML_TYPE_F32,256,q);
  auto product=ggml_mul_mat(context,weight,input);
  output=ggml_scale(context,product,2.f);ggml_set_output(output);
  graph=ggml_new_graph(context);ggml_build_forward_expand(graph,output);
  buffer=ggml_backend_alloc_ctx_tensors_from_buft(context,ggml_backend_get_default_buffer_type(backend));assert(buffer);
  std::vector<float> w(256*128);
  for(size_t i=0;i<w.size();++i)w[i]=float(int(i%23)-11)*.03125f;
  std::vector<char> encoded(ggml_nbytes(weight));
  assert(ggml_quantize_chunk(weight->type,w.data(),encoded.data(),0,128,256,nullptr)==encoded.size());
  ggml_backend_tensor_set(weight,encoded.data(),0,encoded.size());
 }
 void upload(int round) {
  std::vector<float> x(256*q);
  for(size_t i=0;i<x.size();++i)x[i]=float(int((i*7+round*31)%113)-56)*.015625f;
  ggml_backend_tensor_set(input,x.data(),0,x.size()*sizeof(float));
 }
 std::vector<float> read(ggml_backend_t backend) {
  ggml_backend_synchronize(backend);std::vector<float> values(128*q);
  ggml_backend_tensor_get(output,values.data(),0,values.size()*sizeof(float));
  for(float v:values)assert(std::isfinite(v));return values;
 }
 void invalidate(ggml_backend_t backend){ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(context),ggml_get_mem_size(context));}
 ~Graph(){invalidate(backend);ggml_backend_buffer_free(buffer);ggml_free(context);}
};
// Match the failed normal graph's node count and occupied metadata budget,
// without model payloads. The old ~4.9MB duplicate signature cannot fit here.
void check_large_signatures(ggml_backend_t backend,const std::shared_ptr<PinnedOwnerPool> &metadata) {
 constexpr int nodes=7000,width=256;
 constexpr size_t target_held=11895392; // actual failed normal-run held bytes
 const size_t prior=metadata->upstream_used();assert(prior<target_held);
 const size_t hold_bytes=target_held-prior;
 struct Hold {
  std::pmr::memory_resource *resource;size_t bytes;void *p;
  Hold(std::pmr::memory_resource *r,size_t n):resource(r),bytes(n),p(r->allocate(n,16)){}
  ~Hold(){resource->deallocate(p,bytes,16);}
 } hold(metadata->resource(),hold_bytes);
 const size_t held=metadata->upstream_used();assert(held>=target_held && held<target_held+4096);
 struct Large {
  ggml_backend_t backend;ggml_context *c;ggml_cgraph *g;ggml_tensor *x,*out;ggml_backend_buffer_t buffer;
  explicit Large(ggml_backend_t b):backend(b){
   const size_t bytes=(nodes+8)*ggml_tensor_overhead()+ggml_graph_overhead_custom(8192,false)+(1u<<20);
   c=ggml_init({bytes,nullptr,true});assert(c);g=ggml_new_graph_custom(c,8192,false);
   x=ggml_new_tensor_1d(c,GGML_TYPE_F32,width);out=x;ggml_set_name(x,"production_shape_input");
   for(int i=0;i<nodes;++i){out=ggml_scale(c,out,i%2?1.f:1.000001f);ggml_format_name(out,"layer_scale_%04d",i);}
   ggml_set_output(out);ggml_build_forward_expand(g,out);assert(ggml_graph_n_nodes(g)==nodes);
   buffer=ggml_backend_alloc_ctx_tensors_from_buft(c,ggml_backend_get_default_buffer_type(b));assert(buffer);
  }
  void upload(int seed){std::vector<float> v(width);for(int i=0;i<width;++i)v[i]=float((i*13+seed*17)%127-63)*.015625f;ggml_backend_tensor_set(x,v.data(),0,v.size()*4);}
  std::vector<float> read(){std::vector<float> v(width);ggml_backend_tensor_get(out,v.data(),0,v.size()*4);for(float f:v)assert(std::isfinite(f));return v;}
  ~Large(){ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(c),ggml_get_mem_size(c));ggml_backend_buffer_free(buffer);ggml_free(c);}
 } a(backend),b(backend),c(backend),d(backend);
 Large *graphs[]{&a,&b,&c,&d};auto proof=std::make_shared<const int>(31);
 auto stats=[&](){ggml_cuda_eager_replay_stats v{};assert(ggml_backend_cuda_eager_replay_get_stats(backend,&v));return v;};
 std::vector<std::vector<float>> oracle[4];setenv("GGML_CUDA_EAGER_REPLAY","0",1);
 for(int which=0;which<4;++which)for(int round=0;round<4;++round){auto &g=*graphs[which];g.upload(round+11*which);assert(ggml_backend_graph_compute(backend,g.g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);oracle[which].push_back(g.read());}
 assert(oracle[0][0]!=oracle[0][1]);setenv("GGML_CUDA_EAGER_REPLAY","1",1);auto before=stats();ggml_cuda_eager_replay_stats filled{};
 for(int round=0;round<4;++round)for(int which=0;which<4;++which){
  auto &g=*graphs[which];g.upload(round+11*which);auto prior_stats=stats();
  assert(ggml_backend_cuda_eager_replay_begin(backend,g.g,proof));assert(ggml_backend_graph_compute(backend,g.g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);ggml_backend_cuda_eager_replay_end(backend);
  auto out=g.read();assert(!std::memcmp(out.data(),oracle[which][round].data(),out.size()*4));
  if(round>=2)assert(stats().replays==prior_stats.replays+1);
  if(round==1 && which==3)filled=stats();
 }
 auto after=stats();assert(filled.captures==before.captures+4 && filled.warmups==before.warmups+4);
 assert(after.captures==filled.captures && after.warmups==filled.warmups && after.evictions==filled.evictions && after.key_misses==filled.key_misses);
 assert(metadata->upstream_used()<=metadata->capacity());
 assert(after.live_execs_current==4 && after.hip_nodes_current<=32768);
 assert(after.signature_capacity_current<=(size_t(8)<<20));
 printf("PASS four large replay resources HIP_nodes_current=%llu per_graph_max=%llu signature_capacity=%llu metadata_used=%zu\n",
     (unsigned long long)after.hip_nodes_current,(unsigned long long)after.hip_nodes_max,
     (unsigned long long)after.signature_capacity_current,metadata->upstream_used());
 // Optional diagnosis only, after all admission/numerical/lifetime assertions.
 // The public graph_compute is synchronous; split its async submit and fence
 // explicitly here while retaining the resident proof until that fence.
 if(std::getenv("DS41_EAGER_REPLAY_TIMING")) {
  using Clock=std::chrono::steady_clock;constexpr int iterations=8;
  hipEvent_t start,stop;assert(hipEventCreate(&start)==hipSuccess);assert(hipEventCreate(&stop)==hipSuccess);
  auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
  auto ms=[](Clock::time_point x,Clock::time_point y){return std::chrono::duration<double,std::milli>(y-x).count();};
  for(bool replay:{false,true}) {
   setenv("GGML_CUDA_EAGER_REPLAY",replay?"1":"0",1);
   // Materialization/capture is excluded. Inputs and event objects are already
   // allocated; this is a single steady graph, not model throughput prediction.
   for(int warm=0;warm<3;++warm){if(replay)assert(ggml_backend_cuda_eager_replay_begin(backend,a.g,proof));assert(ggml_backend_graph_compute(backend,a.g)==GGML_STATUS_SUCCESS);if(replay)ggml_backend_cuda_eager_replay_end(backend);}
   std::vector<double> full,submit,scope,gpu;for(auto *v:{&full,&submit,&scope,&gpu})v->reserve(iterations);
   auto prior_stats=stats();
   for(int i=0;i<iterations;++i){
    const auto begin=Clock::now();if(replay)assert(ggml_backend_cuda_eager_replay_begin(backend,a.g,proof));const auto admitted=Clock::now();
    assert(hipEventRecord(start,stream)==hipSuccess);
    const auto submit_begin=Clock::now();assert(ggml_backend_graph_compute_async(backend,a.g)==GGML_STATUS_SUCCESS);const auto submitted=Clock::now();
    assert(hipEventRecord(stop,stream)==hipSuccess);ggml_backend_synchronize(backend);
    if(replay)ggml_backend_cuda_eager_replay_end(backend);const auto finished=Clock::now();
    float elapsed=0;assert(hipEventElapsedTime(&elapsed,start,stop)==hipSuccess);
    scope.push_back(ms(begin,admitted));submit.push_back(ms(submit_begin,submitted));full.push_back(ms(begin,finished));gpu.push_back(elapsed);
   }
   if(replay)assert(stats().replays==prior_stats.replays+iterations);
   for(auto *v:{&full,&submit,&scope,&gpu})std::sort(v->begin(),v->end());
   printf("DIAGNOSTIC synthetic7000 mode=%s iterations=%d median_scope_ms=%.6f median_host_submit_wall_ms=%.6f median_full_sync_wall_ms=%.6f median_stream_event_span_ms=%.6f\n",replay?"replay":"eager",iterations,scope[iterations/2],submit[iterations/2],full[iterations/2],gpu[iterations/2]);
  }
  assert(hipEventDestroy(start)==hipSuccess);assert(hipEventDestroy(stop)==hipSuccess);
 }
 auto resource_stats=stats();
 assert(resource_stats.live_execs_current==4 && resource_stats.hip_nodes_current<=32768);
 printf("RESOURCE replay HIP_nodes_last=%llu current=%llu peak=%llu live_execs=%llu signature_bytes=%llu signature_capacity=%llu\n",
   (unsigned long long)resource_stats.hip_nodes_last,(unsigned long long)resource_stats.hip_nodes_current,
   (unsigned long long)resource_stats.hip_nodes_peak,(unsigned long long)resource_stats.live_execs_current,
   (unsigned long long)resource_stats.signature_bytes_current,(unsigned long long)resource_stats.signature_capacity_current);
 printf("PASS four production-scale graphs nodes=%d each held_metadata=%zu active_metadata=%zu capacity=%zu eight exact replays without churn\n",nodes,held,metadata->upstream_used(),metadata->capacity());
}

// Keep payload construction local and small; the maintained adaptive FFN
// oracle uses the same official geometry and exact encoded block conventions.
void check_dynamic_roster(ggml_backend_t backend) {
 constexpr int D=5120,H=2304,E=6,R=6;
 struct Payloads {
  std::vector<void*> owned;std::vector<uint64_t> compact=std::vector<uint64_t>(6*E),native=compact;
  Payloads(){
   std::mt19937 rng(495);
   auto upload=[&](std::vector<unsigned char> &v){void *p=nullptr;assert(hipMalloc(&p,v.size())==hipSuccess);assert(hipMemcpy(p,v.data(),v.size(),hipMemcpyHostToDevice)==hipSuccess);owned.push_back(p);return uint64_t(reinterpret_cast<uintptr_t>(p));};
   for(int e=0;e<E;++e)for(int m=0;m<3;++m){
    std::vector<unsigned char> bytes(size_t(D)*H/2),scales(size_t(D)*H/32,121);
    for(auto &v:bytes)v=static_cast<unsigned char>(rng());
    native[m*E+e]=upload(bytes);native[(m+3)*E+e]=upload(scales);
    const auto type=m==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
    bytes.resize(ggml_row_size(type,m==2?H:D)*(m==2?D:H));
    for(auto &v:bytes)v=static_cast<unsigned char>(rng());
    const auto scale=ggml_fp32_to_fp16(.002f);const size_t block=ggml_type_size(type);
    for(size_t at=0;at<bytes.size();at+=block){std::memcpy(bytes.data()+at+(m==2?block-4:0),&scale,2);if(m==2)std::memcpy(bytes.data()+at+block-2,&scale,2);}
    compact[m*E+e]=upload(bytes);
   }
  }
  ~Payloads(){for(void *p:owned)assert(hipFree(p)==hipSuccess);}
 } payloads;
 auto stat=[&](){ggml_cuda_eager_replay_stats v{};assert(ggml_backend_cuda_eager_replay_get_stats(backend,&v));return v;};
 auto proof=std::make_shared<const int>(29);
 for(int q:{1,2,3,4,5}){
  auto c=ggml_init({1u<<20,nullptr,true});assert(c);
  auto x=ggml_new_tensor_2d(c,GGML_TYPE_F32,D,q),ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,R,q);
  auto weights=ggml_new_tensor_2d(c,GGML_TYPE_F32,R,q),shared=ggml_new_tensor_2d(c,GGML_TYPE_F32,D,q);
  auto pointers=ggml_new_tensor_2d(c,GGML_TYPE_I64,E,6),formats=ggml_new_tensor_1d(c,GGML_TYPE_I8,E);
  auto out=ggml_ds41_adaptive_ffn(c,x,ids,weights,pointers,formats,shared,H,10.f);
  const size_t journal_words=2*E+sizeof(ds41_sample_tail)/8;
  auto journal=ggml_new_tensor_1d(c,GGML_TYPE_I64,journal_words);ggml_ds41_adaptive_ffn_set_journal(out,journal);
  auto g=ggml_new_graph(c);ggml_build_forward_expand(g,out);
  auto buffer=ggml_backend_alloc_ctx_tensors_from_buft(c,ggml_backend_get_default_buffer_type(backend));assert(buffer);
  std::vector<float> input(D*q),zero(input.size()),routes(R*q);std::vector<int32_t> selected(R*q);
  for(size_t i=0;i<input.size();++i)input[i]=float(int(i%71)-35)*.001f;
  for(int i=0;i<R*q;++i){selected[i]=i%E;routes[i]=(i%R+1)/21.f;}
  ggml_backend_tensor_set(x,input.data(),0,input.size()*4);ggml_backend_tensor_set(shared,zero.data(),0,zero.size()*4);
  ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);ggml_backend_tensor_set(weights,routes.data(),0,routes.size()*4);
  auto state=[&](bool native){std::vector<uint8_t> format(E,native?4:16);const auto &p=native?payloads.native:payloads.compact;ggml_backend_tensor_set(pointers,p.data(),0,p.size()*8);ggml_backend_tensor_set(formats,format.data(),0,format.size());ggml_backend_tensor_memset(journal,0,0,journal_words*8);};
  auto read=[&](){std::vector<float> v(input.size());ggml_backend_tensor_get(out,v.data(),0,v.size()*4);for(float f:v)assert(std::isfinite(f));return v;};
  auto counts=[&](){std::vector<uint64_t> v(journal_words);ggml_backend_tensor_get(journal,v.data(),0,v.size()*8);return v;};
  std::vector<std::vector<float>> reference;std::vector<std::vector<uint64_t>> reference_journal;
  setenv("GGML_CUDA_EAGER_REPLAY","0",1);
  for(bool native:{false,true}){state(native);assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);reference.push_back(read());reference_journal.push_back(counts());}
  assert(reference[0]!=reference[1]);setenv("GGML_CUDA_EAGER_REPLAY","1",1);
  auto before=stat();
  for(int round=0;round<7;++round){
   // Warm/capture compact, then alternate promotion/demotion during actual
   // replays. Addresses, tensor metadata and graph nodes remain unchanged.
   bool native=round>=2 && round%2==0;state(native);
   auto prior=stat();assert(ggml_backend_cuda_eager_replay_begin(backend,g,proof));
   assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);ggml_backend_cuda_eager_replay_end(backend);
   auto actual=read();assert(!std::memcmp(actual.data(),reference[native].data(),actual.size()*4));assert(counts()==reference_journal[native]);
   if(round>=2)assert(stat().replays>prior.replays);
  }
  auto after=stat();assert(after.captures>before.captures && after.replays>=before.replays+5);
  ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(c),ggml_get_mem_size(c));
  ggml_backend_buffer_free(buffer);ggml_free(c);
  printf("PASS adaptive FFN replay q%d compact/native roster promotion/demotion bitexact output and journals, actual replay per transition\n",q);
 }
}

}
int main() {
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);
 setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
 auto backend=ggml_backend_cuda_init(0);assert(backend);
 auto metadata=PinnedOwnerPool::create();
 auto bank=MandatoryWorkspaceBank::create_pinned(metadata,512*MiB);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata,bank,128*MiB,metadata,256*MiB);
 assert(ggml_backend_cuda_set_workspace_provider(backend,provider));
 auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,8*MiB);
 assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
 // All fixture weights have independent live GPU buffer owners. This token
 // stands for that trivial resident proof; production uses the typed registry
 // proof. Opaque tokens do not authenticate arbitrary provider implementations.
 auto proof=std::make_shared<const int>(17);
 auto stats=[&](){ggml_cuda_eager_replay_stats s{};assert(ggml_backend_cuda_eager_replay_get_stats(backend,&s));return s;};
 auto compute=[&](Graph &g,bool requested){
  bool active=false;
  if(requested)active=ggml_backend_cuda_eager_replay_begin(backend,g.graph,proof);
  assert(ggml_backend_graph_compute(backend,g.graph)==GGML_STATUS_SUCCESS);
  ggml_backend_synchronize(backend);
  if(requested)ggml_backend_cuda_eager_replay_end(backend);
  return active;
 };
 for(int q:{1,2,3,4,5}) {
  Graph g(backend,q);std::vector<std::vector<float>> reference;
  setenv("GGML_CUDA_EAGER_REPLAY","0",1);
  for(int round=0;round<5;++round){g.upload(round);compute(g,false);reference.push_back(g.read(backend));}
  float scale=3.f;std::memcpy(g.output->op_params,&scale,sizeof(scale));
  g.upload(7);compute(g,false);auto changed=g.read(backend);
  scale=2.f;std::memcpy(g.output->op_params,&scale,sizeof(scale));
  assert(reference[0]!=reference[1]); // dynamic uploads must change the result
  auto before=stats();setenv("GGML_CUDA_EAGER_REPLAY","1",1);
  for(int round=0;round<5;++round) {
   g.upload(round);assert(compute(g,true));auto output=g.read(backend);
   assert(output.size()==reference[round].size());
   assert(!std::memcmp(output.data(),reference[round].data(),output.size()*sizeof(float)));
  }
  auto after=stats();assert(after.warmups>before.warmups);
  assert(after.captures>before.captures && after.replays>before.replays);
  // A real numerical op constant changes the signature, even with unchanged
  // tensor addresses/shapes. Compare its new capture against eager execution.
  scale=3.f;std::memcpy(g.output->op_params,&scale,sizeof(scale));
  g.upload(7);auto old=stats();
  for(int repeat=0;repeat<3;++repeat){assert(compute(g,true));auto out=g.read(backend);assert(!std::memcmp(out.data(),changed.data(),out.size()*sizeof(float)));}
  auto next=stats();assert(next.key_misses>old.key_misses && next.captures>old.captures);
  // The MXFP8 arithmetic is unchanged by MMVQ policy, but replay signatures
  // must still track the calling thread's dispatch override. No intervening
  // eager compute/invalidation may hide a missing TLS signature component.
  const int original_mmvq=ggml_backend_cuda_set_mmvq_max_ncols_override(1);
  if(original_mmvq==1)ggml_backend_cuda_set_mmvq_max_ncols_override(2);
  old=stats();
  for(int repeat=0;repeat<3;++repeat){assert(compute(g,true));auto out=g.read(backend);assert(!std::memcmp(out.data(),changed.data(),out.size()*sizeof(float)));}
  next=stats();assert(next.key_misses>old.key_misses && next.warmups>old.warmups && next.captures>old.captures && next.replays>old.replays);
  ggml_backend_cuda_set_mmvq_max_ncols_override(original_mmvq);old=stats();
  for(int repeat=0;repeat<3;++repeat){assert(compute(g,true));auto out=g.read(backend);assert(!std::memcmp(out.data(),changed.data(),out.size()*sizeof(float)));}
  next=stats();assert(next.key_misses==old.key_misses && next.captures==old.captures && next.replays>=old.replays+3);
  old=stats();ggml_backend_cuda_graph_invalidate_range(backend,g.weight->data,ggml_nbytes(g.weight));
  assert(stats().evictions>old.evictions);
  for(int repeat=0;repeat<3;++repeat)assert(compute(g,true));
  // Explicit graph ownership invalidation must evict before the context and
  // tensor buffers disappear, preventing stale executable/address reuse.
  old=stats();g.invalidate(backend);next=stats();assert(next.evictions>old.evictions);
  for(int repeat=0;repeat<3;++repeat)assert(compute(g,true));
  old=stats();g.invalidate(backend);assert(stats().evictions>old.evictions);
  printf("PASS eager replay q%d dynamic uploads bitexact, actual capture/replay, op constant miss and graph-owner invalidation\n",q);
 }
 {
  Graph g(backend,3);g.upload(2);
  auto transient_proof=std::make_shared<const int>(23);std::weak_ptr<const int> weak=transient_proof;
  assert(ggml_backend_cuda_eager_replay_begin(backend,g.graph,transient_proof));
  transient_proof.reset();assert(!weak.expired());
  assert(ggml_backend_graph_compute(backend,g.graph)==GGML_STATUS_SUCCESS);
  ggml_backend_synchronize(backend);ggml_backend_cuda_eager_replay_end(backend);assert(weak.expired());
  auto before=stats();
  assert(!ggml_backend_cuda_eager_replay_begin(backend,g.graph,{}));
  assert(ggml_backend_graph_compute(backend,g.graph)==GGML_STATUS_SUCCESS);
  ggml_backend_synchronize(backend);ggml_backend_cuda_eager_replay_end(backend);
  auto after=stats();assert(after.fallbacks>before.fallbacks && after.captures==before.captures);
  // Missing bounded arena admission cannot silently capture from the legacy
  // pool. The eager fallback remains executable and numerically unchanged.
  auto expected=g.read(backend);assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));
  before=stats();assert(!ggml_backend_cuda_eager_replay_begin(backend,g.graph,proof));
  assert(ggml_backend_graph_compute(backend,g.graph)==GGML_STATUS_SUCCESS);
  ggml_backend_synchronize(backend);ggml_backend_cuda_eager_replay_end(backend);
  auto out=g.read(backend);assert(!std::memcmp(out.data(),expected.data(),out.size()*sizeof(float)));
  after=stats();assert(after.fallbacks>before.fallbacks && after.captures==before.captures);
  assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));g.invalidate(backend);
 }
 // Mixed q2/q3 verification rotates four independent graph owners.
 // Distinct contexts/tensors must keep four resident executable/signature slots.
 {
  Graph a(backend,2),b(backend,3),c(backend,2),d(backend,3);Graph *graphs[]{&a,&b,&c,&d};
  std::vector<std::vector<float>> oracle[4];
  setenv("GGML_CUDA_EAGER_REPLAY","0",1);
  for(int which=0;which<4;++which)for(int round=0;round<6;++round){
   graphs[which]->upload(round+which*13);compute(*graphs[which],false);oracle[which].push_back(graphs[which]->read(backend));
  }
  assert(oracle[0][0]!=oracle[1][0]);setenv("GGML_CUDA_EAGER_REPLAY","1",1);
  auto before=stats();
  for(int round=0;round<2;++round)for(int which=0;which<4;++which){
   auto &g=*graphs[which];g.upload(round+which*13);assert(compute(g,true));auto out=g.read(backend);
   assert(!std::memcmp(out.data(),oracle[which][round].data(),out.size()*sizeof(float)));
  }
  auto filled=stats();assert(filled.warmups==before.warmups+4 && filled.captures==before.captures+4);
  for(int round=2;round<6;++round)for(int which=0;which<4;++which){
   auto &g=*graphs[which];g.upload(round+which*13);auto prior=stats();assert(compute(g,true));auto out=g.read(backend);
   assert(!std::memcmp(out.data(),oracle[which][round].data(),out.size()*sizeof(float)));
   assert(stats().replays==prior.replays+1);
  }
  auto after=stats();assert(after.captures==filled.captures && after.warmups==filled.warmups && after.evictions==filled.evictions && after.key_misses==filled.key_misses);
  puts("PASS four independent graph owners alternating inputs: four captures, sixteen exact replays, no cache churn");
  assert(after.live_execs_current==4 && after.live_execs_peak==4);
  assert(after.hip_nodes_current>0 && after.hip_nodes_current<=32768);
  assert(after.hip_nodes_peak>=after.hip_nodes_current && after.hip_nodes_last>0);
  assert(after.signature_bytes_current>0 && after.signature_bytes_current<=after.signature_capacity_current);
  assert(after.signature_capacity_peak<=(size_t(8)<<20));
  Graph fifth(backend,3);fifth.upload(17);
  auto prior=stats();assert(compute(fifth,true));auto warmed=stats();
  assert(warmed.evicted_signatures_lru==prior.evicted_signatures_lru+1);
  assert(warmed.evicted_execs_lru==prior.evicted_execs_lru+1);
  assert(compute(fifth,true));fifth.read(backend);auto captured=stats();
  assert(captured.live_execs_current==4 && captured.hip_nodes_current>0);
  assert(captured.signature_bytes_peak>=captured.signature_bytes_current);
  a.invalidate(backend);auto cleared=stats();
  assert(cleared.evicted_signatures_range==captured.evicted_signatures_range+4);
  assert(cleared.evicted_execs_range==captured.evicted_execs_range+4);
  assert(cleared.live_execs_current==0 && cleared.hip_nodes_current==0);
  assert(cleared.signature_bytes_current==0 && cleared.signature_capacity_current==0);
  assert(cleared.hip_nodes_peak==captured.hip_nodes_peak);
  // Arena retirement must evict all four executable owners before backing free.
  for(int repeat=0;repeat<2;++repeat)for(auto *g:graphs){g->upload(3);assert(compute(*g,true));}
  const auto resident=stats();assert(resident.live_execs_current==4);
  assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));
  const auto retired=stats();assert(retired.live_execs_current==0 && retired.hip_nodes_current==0);
  assert(retired.evicted_execs_arena==resident.evicted_execs_arena+4);
  assert(retired.signature_capacity_current==0);
  assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
  printf("PASS replay allocation stats HIP_nodes_last=%llu peak=%llu signature_bytes_peak=%llu signature_capacity_peak=%llu LRU/range distinguish signatures and execs\n",
      (unsigned long long)cleared.hip_nodes_last,(unsigned long long)cleared.hip_nodes_peak,
      (unsigned long long)cleared.signature_bytes_peak,(unsigned long long)cleared.signature_capacity_peak);

 }
 check_large_signatures(backend,metadata);
 check_dynamic_roster(backend);
 assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));
 ggml_backend_free(backend);assert(ggml_backend_cuda_clear_workspace_provider(0,provider));
 provider->context_destroyed();assert(!bank->snapshot().used);
 puts("PASS null resident proof, denied arena fallback and clean teardown");
}
