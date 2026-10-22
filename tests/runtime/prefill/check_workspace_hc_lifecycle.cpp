#ifdef NDEBUG
#error assertions required
#endif
#include "deepseek4/deepseek4_graph.cpp"
#include "common/mandatory_workspace_cuda_provider.h"
#include "workspace-provider.h"
#include <cassert>
#include <condition_variable>
#include <mutex>
#include <thread>
using namespace luce::common;
int main(){
 auto pool=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(pool,1u<<20);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,4096,pool);ggml_cuda_workspace_binding binding;assert(binding.set(provider));
 DeepSeek4Weights w;w.n_layer=1;w.n_embd=32;w.n_hc=4;w.layers.resize(1);w.ctx=ggml_init({4096,nullptr,true});assert(w.ctx);
 auto model=std::make_shared<DeepSeek4SharedHcMirrors>(&w);HcWeightsCpu value;float f[1024]{};
 value.scale_data={f,1024,binding.reserve(4096,ggml_cuda_workspace_kind::HostPhysical),pool};value.loaded=true;
 model->cpu.emplace(std::vector<uint64_t>{1},value);std::atomic_store(&w.shared_hc_mirrors,model);model.reset();
 DeepSeek4Cache cache;cache.layer_range_cache=new DeepSeek4LayerRangeCache();cache.layer_range_cache->hc_layer_weights.resize(1);cache.layer_range_cache->hc_layer_weights[0].attn=value;value={};
 assert(bank->snapshot().physical==4096);free_deepseek4_cache(cache);assert(!cache.layer_range_cache&&bank->snapshot().physical==4096);
 // These are the actual ordered runtime/model release calls in free_weights.
 deepseek4_release_runtime_graphs(w);std::atomic_store(&w.shared_hc_mirrors,std::shared_ptr<DeepSeek4SharedHcMirrors>{});assert(bank->snapshot().physical==0);
 auto workspaces=pinned_shared_owner<GraphWorkspaceStore>(pool,pool,&w,w.ctx,luce::deepseek4::next_cache_allocation_generation());std::atomic_store(&w.graph_workspaces,workspaces);cache.graph_workspaces=workspaces;cache.allocation_generation=1;
 std::mutex mutex;std::condition_variable cv;bool created=false,leave=false;Ds4LayerMajorWorkspace*raw=nullptr;
 std::thread thread_a([&]{{auto operation=workspaces->acquire(&w,w.ctx,ds4_make_model_workspace,ds4_retire_model_workspace);raw=static_cast<Ds4LayerMajorWorkspace*>(operation.get());raw->meta.assign(4096,0x6b);raw->meta_owner=w.ctx;auto&graph=raw->graphs[0];graph.owner_ctx=w.ctx;graph.cache_identity={&cache,1};graph.layers.resize(1);auto&layer=graph.layers[0];layer.meta_buffer=std::malloc(4096);assert(layer.meta_buffer);layer.meta_size=4096;layer.ctx=ggml_init({4096,layer.meta_buffer,true});assert(layer.ctx);}
 {std::lock_guard<std::mutex>lock(mutex);created=true;}cv.notify_all();std::unique_lock<std::mutex>lock(mutex);cv.wait(lock,[&]{return leave;});});
 {std::unique_lock<std::mutex>lock(mutex);cv.wait(lock,[&]{return created;});}
 std::thread thread_b([&]{free_deepseek4_cache(cache);assert(raw->graphs[0].layers.empty()&&raw->meta.size()==4096);deepseek4_release_runtime_graphs(w);assert(!std::atomic_load(&w.graph_workspaces)&&workspaces->closed());});thread_b.join();
 {std::lock_guard<std::mutex>lock(mutex);leave=true;}cv.notify_all();thread_a.join();
 // The native paged serving path owns another LayerRangeCache, not the
 // ordinary TLS workspace. Exercise its complete destructor boundary with
 // both HC mirrors and retained upload metadata still live.
 DeepSeek4PagedCache paged;
 auto *gathered=new Ds4PagedGatheredRuntime;
 paged.gathered_runtime=gathered;
 HcWeightsCpu gathered_hc;
 gathered_hc.scale_data={f,1024,binding.reserve(4096,ggml_cuda_workspace_kind::HostPhysical),pool};
 gathered_hc.loaded=true;
 gathered->model.hc_layer_weights.resize(1);
 gathered->model.hc_layer_weights[0].attn=std::move(gathered_hc);
 auto &extra=gathered->model.fused_verify_graph_cache.extra[0];
 extra.pinned_upload_owner=PinnedGraphMetadata::create(pool,4096,binding.reserve(4096,ggml_cuda_workspace_kind::HostGraphBuffer));
 std::weak_ptr<void>upload=extra.pinned_upload_owner;
 assert(bank->snapshot().physical==8192&&!binding.clear_if(provider));
 std::thread teardown([&]{deepseek4_release_paged_gathered_runtime(paged);});teardown.join();
 assert(!paged.gathered_runtime&&upload.expired()&&bank->snapshot().physical==0&&binding.outstanding()==0);
 assert(binding.set(nullptr));provider->context_destroyed();assert(bank->snapshot().used==0);ggml_free(w.ctx);w.ctx=nullptr;
 std::puts("PASS actual per-cache HCcopy reset then model shared mirror retirement refunds physical ticket; threadAcreate/threadBcache+modelteardown beforeAexit; gathered runtime HC/upload cross-thread destruction refunds; CPU/noHIPcontext");
}
