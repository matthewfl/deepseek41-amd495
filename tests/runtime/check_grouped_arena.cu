// Exact grouped output-A geometry, no model payload. An outer packed matrix
// survives eight serial GEMMs, whose nested scratch must reuse its retired tail.
#include "common.cuh"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-backend-impl.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace luce::common;
int main() {
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);
 constexpr size_t MiB=1u<<20,cap=467173376;
 constexpr int K=4096,N=1024,C=4096,G=8;
 auto backend=ggml_backend_cuda_init(0);assert(backend);
 auto metadata=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(metadata,2048*MiB);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata,bank,MiB,metadata);
 assert(ggml_backend_cuda_set_workspace_provider(backend,provider));
 auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,cap);
 assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
 auto &ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);
 auto gc=ggml_init({1u<<20,nullptr,true});assert(gc);
 auto w=ggml_new_tensor_3d(gc,GGML_TYPE_MXFP8,K,N,G);
 auto storage=ggml_new_tensor_3d(gc,GGML_TYPE_F32,K,G,C);
 auto x=ggml_permute(gc,storage,0,2,1,3);assert(!ggml_is_contiguous(x));
 auto out=ggml_mul_mat(gc,w,x);auto graph=ggml_new_graph(gc);ggml_build_forward_expand(graph,out);
 ggml_cuda_graph_pool_estimate bound{};assert(ggml_backend_cuda_size_graph_pool(ggml_backend_get_default_buffer_type(backend),graph,&bound));
 assert(!bound.retained_charge && bound.total_charge<=cap);
 auto buf=ggml_backend_alloc_ctx_tensors_from_buft(gc,ggml_backend_get_default_buffer_type(backend));assert(buf);
 std::vector<float> weights(size_t(K)*N*G,1.f);std::vector<char> quantized(ggml_nbytes(w));
 assert(ggml_quantize_chunk(GGML_TYPE_MXFP8,weights.data(),quantized.data(),0,N*G,K,nullptr)==quantized.size());
 ggml_backend_tensor_set(w,quantized.data(),0,quantized.size());
 std::vector<float> row(K);ggml_get_type_traits(GGML_TYPE_MXFP8)->to_float(quantized.data(),row.data(),K);
 double sum=0;for(float f:row)sum+=f;
 std::vector<float>().swap(weights);std::vector<char>().swap(quantized);
 std::vector<float> input(size_t(K)*G*C);
 for(int c=0;c<C;c++)for(int g=0;g<G;g++)std::fill_n(input.data()+(size_t(c)*G+g)*K,K,float(g+1)*.125f);
 ggml_backend_tensor_set(storage,input.data(),0,input.size()*4);std::vector<float>().swap(input);
 std::vector<float> reference;
 for(int mode:{0,1,1,0}) {
  setenv("GGML_CUDA_EAGER_POOL_ARENA",mode?"1":"0",1);
  assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);
  assert(ggml_cuda_pool_eager_arena_active(ctx.pool())==bool(mode));
  std::vector<float> actual(size_t(N)*C*G);ggml_backend_tensor_get(out,actual.data(),0,actual.size()*4);
  for(int g=0;g<G;g++)for(int c:{0,C/2,C-1})for(int n:{0,N/2,N-1})assert(std::abs(actual[(size_t(g)*C+c)*N+n]-sum*(g+1)*.125)<.01);
  if(reference.empty())reference=actual;else assert(reference==actual);
  ggml_cuda_eager_pool_stats stats{};assert(ggml_backend_cuda_get_eager_pool_stats(backend,&stats));
  assert(stats.physical_charge<=cap && !stats.active_charge);if(mode)assert(stats.physical_charge==cap);
 }
 ggml_backend_cuda_trim_pool(backend);ggml_backend_buffer_free(buf);ggml_free(gc);
 assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));ggml_backend_free(backend);
 assert(ggml_backend_cuda_clear_workspace_provider(0,provider));provider->context_destroyed();assert(!bank->snapshot().used);
 printf("PASS grouped MXFP8 K%d N%d C%d G%d permuted input exact OFF/ON/ON/OFF T=%zu cap=%zu\n",K,N,C,G,bound.transient_charge,cap);
}
