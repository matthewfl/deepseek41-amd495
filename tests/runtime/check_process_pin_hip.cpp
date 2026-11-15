// Small actual HIP compatibility test; no model payload or serving process.
#include "common/process_memory_pin.h"
#include <hip/hip_runtime.h>
// Deterministic driver-error injection around the actual arena teardown. No
// allocation/map/free is mocked; only a reloadable reserve request is denied.
static bool reject_retirement_reserve=false;
static unsigned rejected_reserves=0;
template<class... Args> static hipError_t checked_address_reserve(Args... args) {
 if(reject_retirement_reserve){++rejected_reserves;return hipErrorOutOfMemory;}
 return hipMemAddressReserve(args...);
}
#define hipMemAddressReserve checked_address_reserve
#include "common/vmm_expert_arena.h"
#undef hipMemAddressReserve
#include <cassert>
#include <cstdio>
#include <vector>
using namespace luce::common;
// Old production has no permanent-retirement operation. Keeping this fallback
// lets the same regression demonstrate its unsafe re-reservation (RED).
template<class T> static auto mark_covered(T &g,int)->decltype(g.retire_covered_original(),void()){g.retire_covered_original();}
template<class T> static void mark_covered(T &,long){}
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
 // Permanent coverage keeps the live reader's original allocation until its
 // last owner disappears, then frees VA without ANY best-effort re-reserve.
 auto covered=arena->load(budget,1,[](size_t,void *p,size_t bytes){assert(hipMemset(p,0x2a,bytes)==hipSuccess);});
 auto reader=covered;mark_covered(*covered,0);
 reject_retirement_reserve=true;covered.reset();
 assert(budget.stats()[0]==arena->group_bytes());
 reader.reset();
 assert(rejected_reserves==0 && budget.stats()[0]==0 && arena->healthy());
 bool denied=false;
 try{(void)arena->load(budget,1,[](size_t,void*,size_t){});}catch(const std::runtime_error &){denied=true;}
 assert(denied && rejected_reserves==0 && budget.stats()[0]==0);
 reject_retirement_reserve=false;
 // Reloadable pressure retirement still fails closed if exact VA restoration
 // cannot be guaranteed, and does not publish physical budget credit.
 auto reusable=arena->load(budget,2,[](size_t,void *p,size_t bytes){assert(hipMemset(p,0x2a,bytes)==hipSuccess);});
 reject_retirement_reserve=true;reusable.reset();
 assert(rejected_reserves==3 && !arena->healthy() && budget.stats()[0]==arena->group_bytes());
 reject_retirement_reserve=false;
 arena.reset();pool.reset();puts("process ONFAULT HIP/VMM reloadable and covered permanent retirement PASS");
}
