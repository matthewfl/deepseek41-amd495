// Small actual HIP compatibility test; no model payload or serving process.
#include "common/process_memory_pin.h"
#include "common/vmm_expert_arena.h"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace luce::common;
int main(){
 pin_process_memory();assert(hipSetDevice(0)==hipSuccess);
 void *host=nullptr,*device=nullptr;
 assert(hipHostMalloc(&host,2u<<20,hipHostMallocMapped|hipHostMallocNonCoherent)==hipSuccess);
 assert(hipHostGetDevicePointer(&device,host,0)==hipSuccess);
 assert(hipMemset(device,0x5a,2u<<20)==hipSuccess);assert(hipDeviceSynchronize()==hipSuccess);
 for(size_t i=0;i<(2u<<20);++i)assert(((unsigned char*)host)[i]==0x5a);
 assert(hipHostFree(host)==hipSuccess);
 auto pool=PinnedOwnerPool::create(2u<<20);
 auto arena=std::make_shared<VmmExpertArena>(0,4,1,std::array<size_t,3>{2u<<20,2u<<20,2u<<20},true,pool,std::array<size_t,3>{256,256,256});
 PinnedExpertBudget budget(arena->group_bytes());
 for(int repeat=0;repeat<2;++repeat){
  auto group=arena->load(budget,1,[](size_t,void *p,size_t bytes){assert(hipMemset(p,0x2a,bytes)==hipSuccess);});
  assert(group->resident());assert(hipDeviceSynchronize()==hipSuccess);
  std::vector<unsigned char> actual(2u<<20);assert(hipMemcpy(actual.data(),group->projection(0),actual.size(),hipMemcpyDeviceToHost)==hipSuccess);
  for(auto value:actual)assert(value==0x2a);
  group.reset();assert(budget.stats()[0]==0);assert(arena->healthy());
 }
 arena.reset();pool.reset();puts("process ONFAULT HIP noncoherent/VMM load-retire-reload PASS");
}
