#include "deepseek4/adaptive_mixed_registry.h"
#include <cassert>
#include <cstdio>
#include "deepseek4/expert_foreground_activity.h"
using namespace luce::common;
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
template<class F>void await(F fn){auto end=std::chrono::steady_clock::now()+std::chrono::seconds(5);while(!fn()){assert(std::chrono::steady_clock::now()<end);std::this_thread::sleep_for(std::chrono::milliseconds(5));}}
int main(){assert(hipSetDevice(0)==hipSuccess);auto pool=PinnedOwnerPool::create(8<<20);auto arena=std::make_shared<VmmExpertArena>(0,8,2,std::array<size_t,3>{3041280,3041280,3870720},true,pool);PinnedExpertBudget budget(arena->group_bytes()*4);auto load=[&](int,size_t group){assert(hipSetDevice(0)==hipSuccess);return arena->load(budget,group,[](size_t,void*p,size_t n){assert(hipMemset(p,42,n)==hipSuccess);});};auto catalog=VmmBaselineCatalog::create_pinned(pool,load);for(size_t g=0;g<4;++g)catalog->adopt(0,g,load(0,g));catalog->start();
 uint64_t*pointers;uint8_t*formats;assert(hipMalloc(&pointers,6*8*8)==hipSuccess);assert(hipMalloc(&formats,8)==hipSuccess);std::vector<uintptr_t> baseline(6*8);for(int j=0;j<3;++j)for(int e=0;e<8;++e)baseline[j*8+e]=(uintptr_t)arena->projection_base(j)+size_t(e)*std::array<size_t,3>{3041280,3041280,3870720}[j];
 {auto registry_owner=std::make_shared<Registry>(256,256,8,32<<20,[](int,int,auto &optional_budget) {
     return PinnedExpertStorage::allocate_and_fill(optional_budget,
         std::array<size_t,6>{32768,32768,32768,2048,2048,2048},
         [](size_t,void *p,size_t n){memset(p,7,n);});
 },0,false,true);auto &registry=*registry_owner;registry.bind_layer(0,pointers,formats,baseline);registry.bind_baseline_catalog(catalog);registry.require_baseline_ready();auto incumbent=registry.incumbent_snapshot(0,0);assert(incumbent.owner);

 // Publish an optional overlay before making baseline coverage partial.
 hipStream_t stream; assert(hipStreamCreate(&stream)==hipSuccess);
 registry.before_graph(stream); registry.after_graph(stream);
 registry.request_upgrade(0,2);
 await([&]{registry.before_graph(stream); registry.after_graph(stream);
     assert(hipStreamSynchronize(stream)==hipSuccess);
     return registry.stats().hot_versions==1;});
 const auto optional_bytes=registry.stats().hot_bytes;
 assert(optional_bytes>0);
 catalog->request_severe_reclaim(arena->group_bytes());
 await([&]{return !registry.baseline_ready();});
 registry.notify_pressure({true,true,optional_bytes,PressureReason::severe});
 // No graph/request boundary is allowed here. Idle owner ticks alone must
 // demote, observe completion events, and release real physical storage.
 await([&]{
     {luce::deepseek4::maintenance::ForegroundActivity owner(
          registry.maintenance_state(), []{});
      assert(registry.pump_owner_idle(stream));}
     return registry.stats().hot_bytes==0;
 });
 printf("partial baseline idle reclamation: optional physical %zu -> 0 bytes\n", optional_bytes);
 assert(registry.stats().hot_versions==0);
 assert(!registry.baseline_ready());
 registry.notify_pressure({false,false,0,PressureReason::recovery});
 await([&]{return registry.baseline_ready();});
 assert(hipStreamDestroy(stream)==hipSuccess);
 auto idle=registry.maintenance_state();idle->foreground=1;registry.notify_pressure({true,true,3*arena->group_bytes(),PressureReason::severe});assert(registry.severe_request_cancel()&&!registry.baseline_ready());bool refused=false;try{registry.require_baseline_ready();}catch(const Registry::CapacityDeferred&){refused=true;}assert(refused);std::this_thread::sleep_for(std::chrono::milliseconds(250));assert(budget.stats()[0]==arena->group_bytes()*4);
 idle->foreground=0;idle->generation++;registry.wake_maintenance();await([&]{return catalog->poll_status().missing_groups==3;});assert(catalog->group_lease(0,0));assert(budget.stats()[0]==arena->group_bytes());registry.notify_pressure({false,false,0,PressureReason::recovery});await([&]{return registry.baseline_ready()&&!registry.severe_request_cancel();});registry.require_baseline_ready();assert(budget.stats()[0]==arena->group_bytes()*4);
 }assert(hipFree(pointers)==hipSuccess);assert(hipFree(formats)==hipSuccess);puts("registry coverage foreground-drain, cancel, fail-closed admission, leased-group retention and async recovery PASS");}
