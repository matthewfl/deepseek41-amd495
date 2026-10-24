// Model-free mechanics oracle: original gallocr, actual Engram apply and rollback.
#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/deepseek4_paged_mtp.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-cuda.h"
#include "ggml-cuda-eager-replay.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <thread>
#include "deepseek4/paged_engram_graph_split.h"
using namespace luce::common;
namespace {
struct Fixture {
 static constexpr int D=256,HC=4,K=256;
 ggml_backend_t b;int q;ggml_context *inputs,*ctx;ggml_backend_buffer_t buffer;ggml_gallocr_t allocator;
 ggml_tensor *x,*keys,*output,*projection;ggml_cgraph*g;DeepSeek4PagedCache cache;DeepSeek4Layer layer{};
 Fixture(ggml_backend_t backend,int width):b(backend),q(width){
  inputs=ggml_init({1u<<20,nullptr,true});ctx=ggml_init({2u<<20,nullptr,true});assert(inputs&&ctx);
  x=ggml_new_tensor_2d(inputs,GGML_TYPE_F32,D*HC,q);keys=ggml_new_tensor_2d(inputs,GGML_TYPE_F32,K,q);ggml_set_input(x);ggml_set_input(keys);
  ggml_set_name(x,"target_hc_input");ggml_set_name(keys,"engram_keys");
  projection=ggml_new_tensor_2d(inputs,GGML_TYPE_Q4_K,D*HC,D*HC);
  layer.engram_wkv=ggml_new_tensor_2d(inputs,GGML_TYPE_MXFP8,K,D*(HC+1));
  layer.engram_q=ggml_new_tensor_2d(inputs,GGML_TYPE_F32,D,HC);layer.engram_k=ggml_new_tensor_2d(inputs,GGML_TYPE_F32,D,HC);
  cache.plan.slots=2;cache.plan.physical_blocks=2;cache.plan.max_ctx=128;cache.engram_tokens.resize(2);cache.layers.resize(1);
  cache.layers[0].ratio=4;
  cache.layers[0].raw_kv=ggml_new_tensor_3d(inputs,GGML_TYPE_F16,D,128,2);
  cache.layers[0].attn_compressor.state_kv=ggml_new_tensor_3d(inputs,GGML_TYPE_F32,D*HC,8,2);
  buffer=ggml_backend_alloc_ctx_tensors(inputs,b);assert(buffer);ggml_backend_buffer_clear(buffer,0);
  auto fill=[&](ggml_tensor*t,float factor){std::vector<float>v(ggml_nelements(t));for(size_t i=0;i<v.size();++i)v[i]=std::sin(float(i)*.171f)*factor;
   if(t->type==GGML_TYPE_F32)ggml_backend_tensor_set(t,v.data(),0,v.size()*4);
   else if(t->type==GGML_TYPE_F16){std::vector<ggml_fp16_t>h(v.size());for(size_t i=0;i<v.size();++i)h[i]=ggml_fp32_to_fp16(v[i]);ggml_backend_tensor_set(t,h.data(),0,h.size()*2);}
   else{std::vector<char>encoded(ggml_nbytes(t));assert(ggml_quantize_chunk(t->type,v.data(),encoded.data(),0,t->ne[1],t->ne[0],nullptr)==encoded.size());ggml_backend_tensor_set(t,encoded.data(),0,encoded.size());}};
  fill(projection,.005f);fill(layer.engram_wkv,.01f);fill(layer.engram_q,.1f);fill(layer.engram_k,.1f);
  auto *cur=x;for(int i=0;i<4;++i){cur=ggml_mul_mat(ctx,projection,cur);cur=ggml_scale(ctx,cur,.9f);}
  auto *rolling=ggml_view_2d(ctx,cache.layers[0].attn_compressor.state_kv,D*HC,q,(D*HC)*4,0);
  cur=ggml_cpy(ctx,cur,rolling);ggml_set_name(cur,"prefix_state_write");
  auto *raw=ggml_view_2d(ctx,cache.layers[0].raw_kv,D,q,D*2,0);
  auto *raw_write=ggml_cpy(ctx,ggml_view_2d(ctx,cur,D,q,cur->nb[1],0),raw);
  g=ggml_new_graph_custom(ctx,2048,false);ggml_build_forward_expand(g,raw_write);
  output=deepseek4_build_engram_apply(ctx,ggml_reshape_3d(ctx,cur,D,HC,q),keys,layer,D,HC,1e-6f);
  assert(output);ggml_set_output(output);ggml_build_forward_expand(g,output);
  allocator=ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));assert(ggml_gallocr_alloc_graph(allocator,g));
 }
 void upload_keys(int seed){std::vector<float>v(K*q);for(size_t i=0;i<v.size();++i)v[i]=float(int((i+seed*11)%17)-8)*.025f;ggml_backend_tensor_set(keys,v.data(),0,v.size()*4);}
 void upload(int seed,bool include_keys){std::vector<float>v(D*HC*q);for(size_t i=0;i<v.size();++i)v[i]=float(int((i+seed*7)%31)-15)*.01f;ggml_backend_tensor_set(x,v.data(),0,v.size()*4);if(include_keys)upload_keys(seed);}
 std::vector<float>read(){std::vector<float>v(D*HC*q);ggml_backend_tensor_get(output,v.data(),0,v.size()*4);for(float f:v)assert(std::isfinite(f));return v;}
 ~Fixture(){ggml_backend_cuda_graph_invalidate_range(b,ggml_get_mem_buffer(ctx),ggml_get_mem_size(ctx));ggml_gallocr_free(allocator);ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_free(inputs);}
};
}
int main(){
 static_assert(paged_engram_split_owned_round(true,true,true,true,true,true,2));
 static_assert(paged_engram_split_owned_round(true,true,true,true,true,true,5));
 static_assert(!paged_engram_split_owned_round(false,true,true,true,true,true,3));
 static_assert(!paged_engram_split_owned_round(true,false,true,true,true,true,3));
 static_assert(!paged_engram_split_owned_round(true,true,false,true,true,true,3));
 static_assert(!paged_engram_split_owned_round(true,true,true,false,true,true,3));
 static_assert(!paged_engram_split_owned_round(true,true,true,true,false,true,3));
 static_assert(!paged_engram_split_owned_round(true,true,true,true,true,false,3));
 static_assert(!paged_engram_split_owned_round(true,true,true,true,true,true,1));
 static_assert(!paged_engram_split_owned_round(true,true,true,true,true,true,6));

 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
 auto b=ggml_backend_cuda_init(0);assert(b);auto metadata=PinnedOwnerPool::create();
 auto bank=MandatoryWorkspaceBank::create_pinned(metadata,size_t(512)<<20);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata,bank,size_t(128)<<20,metadata,size_t(256)<<20);
 assert(ggml_backend_cuda_set_workspace_provider(b,provider));auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,size_t(8)<<20);assert(ggml_backend_cuda_set_eager_pool_budget(b,budget));
 for(int q:{1,2,3,4,5}){
  Fixture f(b,q);const int cut=paged_engram_prefix_cut(f.g,f.keys);assert(cut>0&&cut<ggml_graph_n_nodes(f.g));
  assert(paged_engram_prefix_cut(f.g,nullptr)==0);
  assert(paged_engram_prefix_cut(f.g,f.output)==0);
  auto prefix=ggml_graph_view(f.g,0,cut),suffix=ggml_graph_view(f.g,cut,ggml_graph_n_nodes(f.g));
  assert(prefix.nodes==f.g->nodes&&suffix.nodes==f.g->nodes+cut);
  ggml_cuda_graph_pool_estimate pre{},post{};auto buft=ggml_backend_get_default_buffer_type(b);
  const bool pre_ok=ggml_backend_cuda_size_graph_pool(buft,&prefix,&pre),post_ok=ggml_backend_cuda_size_graph_pool(buft,&suffix,&post);
  fprintf(stderr,"slice admission q=%d prefix=%d reason=%s suffix=%d reason=%s\n",q,int(pre_ok),pre.reason?pre.reason:"none",int(post_ok),post.reason?post.reason:"none");assert(pre_ok&&post_ok);
  assert(pre.transient_charge+pre.retained_charge<=budget->bytes()&&post.transient_charge+post.retained_charge<=budget->bytes());
  const size_t state_bytes=deepseek4_paged_prefix_state_bytes(f.cache);std::vector<unsigned char>initial(state_bytes),restored(state_bytes);
  deepseek4_paged_prefix_save(f.cache,0,initial.data(),initial.size());
  std::vector<std::vector<float>>oracle;setenv("GGML_CUDA_EAGER_REPLAY","0",1);
  for(int seed=0;seed<4;++seed){deepseek4_paged_prefix_restore(f.cache,0,initial.data(),initial.size());f.upload(seed,true);assert(ggml_backend_graph_compute(b,f.g)==GGML_STATUS_SUCCESS);oracle.push_back(f.read());}
  auto *original_output=f.output->data;setenv("GGML_CUDA_EAGER_REPLAY","1",1);ggml_cuda_eager_replay_stats before{};assert(ggml_backend_cuda_eager_replay_get_stats(b,&before));
  hipEvent_t prefix_start,prefix_stop;assert(hipEventCreate(&prefix_start)==hipSuccess);assert(hipEventCreate(&prefix_stop)==hipSuccess);
  auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(b));
  for(int seed=0;seed<4;++seed){
   deepseek4_paged_prefix_restore(f.cache,0,initial.data(),initial.size());f.upload(seed,false);
   auto proof=std::make_shared<const int>(seed);std::weak_ptr<const int>weak=proof;
   {auto scope=proof;proof.reset();
    // The fixture reader is deterministic delayed I/O, not a disk benchmark.
    auto reader=std::async(std::launch::async,[]{std::this_thread::sleep_for(std::chrono::milliseconds(3));return true;});
    auto begin=std::chrono::steady_clock::now();assert(hipEventRecord(prefix_start,stream)==hipSuccess);assert(ggml_backend_graph_compute_async(b,&prefix)==GGML_STATUS_SUCCESS);assert(hipEventRecord(prefix_stop,stream)==hipSuccess);auto submitted=std::chrono::steady_clock::now();
    assert(reader.get());assert(!weak.expired());f.upload_keys(seed);
    assert(ggml_backend_cuda_eager_replay_begin(b,&suffix,scope));assert(ggml_backend_graph_compute(b,&suffix)==GGML_STATUS_SUCCESS);ggml_backend_cuda_eager_replay_end(b);
    assert(f.read()==oracle[seed]&&f.output->data==original_output);
    auto finish=std::chrono::steady_clock::now();float prefix_ms=0;assert(hipEventElapsedTime(&prefix_ms,prefix_start,prefix_stop)==hipSuccess);if(seed==3)printf("DIAGNOSTIC split q=%d prefix_nodes=%d total_nodes=%d prefix_submit_ms=%.6f prefix_stream_span_ms=%.6f delayed_split_wall_ms=%.6f Tpre=%zu Mpre=%zu Tpost=%zu Mpost=%zu\n",q,cut,ggml_graph_n_nodes(f.g),std::chrono::duration<double,std::milli>(submitted-begin).count(),double(prefix_ms),std::chrono::duration<double,std::milli>(finish-begin).count(),pre.transient_charge,pre.retained_charge,post.transient_charge,post.retained_charge);
   }assert(weak.expired());
  }
  assert(hipEventDestroy(prefix_start)==hipSuccess);assert(hipEventDestroy(prefix_stop)==hipSuccess);
  ggml_cuda_eager_replay_stats after{};assert(ggml_backend_cuda_eager_replay_get_stats(b,&after));assert(after.captures>before.captures&&after.replays>=before.replays+2);
  // Actual rollback helper, after prefix mutation and a failed reader. No retry
  // of the whole graph is allowed after mutation.
  deepseek4_paged_prefix_restore(f.cache,0,initial.data(),initial.size());DeepSeek4PagedMtpRollback rollback;std::vector<unsigned char>storage(rollback.required_bytes(f.cache,q));const int32_t blocks[]{0};rollback.save(f.cache,0,0,q,blocks,1,storage.data(),storage.size());
  f.upload(9,false);auto proof=std::make_shared<const int>(9);std::weak_ptr<const int>weak=proof;
  {auto scope=proof;proof.reset();auto reader=std::async(std::launch::async,[]{std::this_thread::sleep_for(std::chrono::milliseconds(1));return false;});assert(ggml_backend_graph_compute_async(b,&prefix)==GGML_STATUS_SUCCESS);assert(!reader.get());assert(!weak.expired());ggml_backend_synchronize(b);rollback.restore(f.cache);ggml_backend_synchronize(b);}assert(weak.expired());
  deepseek4_paged_prefix_save(f.cache,0,restored.data(),restored.size());assert(restored==initial);
  ggml_cuda_eager_pool_stats pool{};assert(ggml_backend_cuda_get_eager_pool_stats(b,&pool));assert(!pool.active_charge);
  printf("PASS split q%d original gallocr bitexact, changed inputs, actual suffix replay, resident lifetime and failed-I/O paged rollback\n",q);
 }
 assert(ggml_backend_cuda_set_eager_pool_budget(b,nullptr));ggml_backend_free(b);assert(ggml_backend_cuda_clear_workspace_provider(0,provider));provider->context_destroyed();assert(!bank->snapshot().used);
}
