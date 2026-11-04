// Tiny real owner publication/retention test. No model or FFN kernel execution.
#include "deepseek4/adaptive_mixed_registry.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <mutex>
using namespace luce::common;
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
#define HIP_CHECK(x) do {const auto code=(x);if(code!=hipSuccess){std::fprintf(stderr,"HIP %s\n",hipGetErrorString(code));std::abort();}}while(0)
template<class F>void await(F predicate){const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(5);while(!predicate()){assert(std::chrono::steady_clock::now()<end);std::this_thread::sleep_for(std::chrono::milliseconds(5));}}
int main(int argc,char **argv){
 if(argc!=2||std::strcmp(argv[1],"--run")){std::fprintf(stderr,"Explicit --run and GPU release required\n");return 2;}
 setvbuf(stdout,nullptr,_IONBF,0);constexpr int E=6,D=256,H=256;HIP_CHECK(hipSetDevice(0));hipStream_t stream;HIP_CHECK(hipStreamCreate(&stream));
 uint64_t *pointers=nullptr;uint8_t *formats=nullptr;HIP_CHECK(hipMalloc(&pointers,6*E*8));HIP_CHECK(hipMalloc(&formats,E));
 std::vector<void*>baseline_owners;std::vector<uintptr_t>baseline(6*E);std::vector<uint8_t>initial_formats(E,16);
 for(int projection=0;projection<3;++projection){const size_t bytes=size_t(D)*H*(projection<2?66:84)/256;
  void *data=nullptr;HIP_CHECK(hipMalloc(&data,E*bytes));HIP_CHECK(hipMemset(data,0,E*bytes));baseline_owners.push_back(data);
  for(int expert=0;expert<E;++expert)baseline[projection*E+expert]=reinterpret_cast<uintptr_t>(data)+size_t(expert)*bytes;
 }
 HIP_CHECK(hipMemcpy(pointers,baseline.data(),baseline.size()*8,hipMemcpyHostToDevice));HIP_CHECK(hipMemcpy(formats,initial_formats.data(),E,hipMemcpyHostToDevice));
 std::weak_ptr<PinnedExpertStorage> loaded;std::mutex loaded_mutex;
 auto registry=Registry::create_pinned(D,H,E,1u<<20,[&](int,int,auto &budget){
  auto storage=PinnedExpertStorage::allocate_and_fill(budget,std::array<size_t,6>{32768,32768,32768,2048,2048,2048},
      [](size_t component,void *data,size_t bytes){std::memset(data,component<3?0x23:116,bytes);});
  {std::lock_guard<std::mutex> lock(loaded_mutex);loaded=storage;}return storage;
 },0,false,true);
 registry->bind_layer(0,pointers,formats,baseline);
 registry->bind_prefill_publication(0,[](void*,uint64_t,hipStream_t){return true;});
 registry->maintenance_state()->foreground=1;
 auto pump=[&]{registry->before_graph(stream);registry->after_graph(stream);HIP_CHECK(hipStreamSynchronize(stream));};
 pump();auto initial=registry->active_prefill_layer_snapshot(0,stream);assert(initial.epoch==0);initial.lease.reset();
 puts("STAGE native publication");registry->request_upgrade(0,2);await([&]{pump();return registry->stats().hot_versions==1;});
 auto active=registry->active_prefill_layer_snapshot(0,stream);
 auto preferred=registry->prefill_layer_snapshot(0,stream);
 assert(active.lease&&active.epoch>0&&preferred.epoch==0);
 std::vector<uint64_t>published(6*E);std::vector<uint8_t>actual_formats(E);
 HIP_CHECK(hipMemcpy(published.data(),pointers,published.size()*8,hipMemcpyDeviceToHost));HIP_CHECK(hipMemcpy(actual_formats.data(),formats,E,hipMemcpyDeviceToHost));
 assert(actual_formats[2]==4);for(int expert=0;expert<E;++expert)if(expert!=2)assert(actual_formats[expert]==16);
 {std::shared_ptr<PinnedExpertStorage> owner;{std::lock_guard<std::mutex> lock(loaded_mutex);owner=loaded.lock();}assert(owner);
  for(int component=0;component<6;++component)assert(published[component*E+2]==reinterpret_cast<uintptr_t>(owner->projection(component)));
 }
 const auto native_physical=registry->stats().optional_physical_bytes;assert(native_physical>0);
 puts("STAGE native demotion with historical lease");registry->request_demotion(0,2);await([&]{pump();return registry->stats().hot_versions==0&&registry->stats().retired==0;});
 auto later=registry->active_prefill_layer_snapshot(0,stream);assert(later.epoch>active.epoch);
 {std::lock_guard<std::mutex> lock(loaded_mutex);assert(!loaded.expired());}
 assert(registry->stats().optional_physical_bytes==native_physical);
 puts("STAGE historical lease release/refund");active.lease.reset();await([&]{pump();std::lock_guard<std::mutex> lock(loaded_mutex);return loaded.expired();});
 assert(registry->stats().optional_physical_bytes==0);
 preferred.lease.reset();later.lease.reset();registry->maintenance_state()->foreground=0;registry.reset();
 HIP_CHECK(hipStreamDestroy(stream));HIP_CHECK(hipFree(pointers));HIP_CHECK(hipFree(formats));for(auto *data:baseline_owners)HIP_CHECK(hipFree(data));
 puts("PASS active4/16 snapshot all6addresses activeepoch vs preferred0; historical native owner retained acrossdemotion thenrefunded");
}
