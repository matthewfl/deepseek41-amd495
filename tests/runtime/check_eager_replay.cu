// Model-free maintained HIP graph replay oracle. No checkpoint/model weights.
#include "common.cuh"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda-eager-replay.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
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
}
int main() {
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);
 setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
 auto backend=ggml_backend_cuda_init(0);assert(backend);
 auto metadata=PinnedOwnerPool::create();
 auto bank=MandatoryWorkspaceBank::create_pinned(metadata,128*MiB);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata,bank,64*MiB,metadata);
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
 for(int q:{2,3,5}) {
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
 assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));
 ggml_backend_free(backend);assert(ggml_backend_cuda_clear_workspace_provider(0,provider));
 provider->context_destroyed();assert(!bank->snapshot().used);
 puts("PASS null resident proof, denied arena fallback and clean teardown");
}
