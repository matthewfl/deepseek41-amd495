#include <hip/hip_runtime.h>
#include <array>
#include <map>
#include <vector>
#include <cstdio>
#include <stdexcept>
static std::map<void*,size_t> tracked;
static std::vector<std::pair<void*,size_t>> stolen;
static int inject=0,calls=0;
static hipError_t reserve(void**p,size_t n,size_t a,void*w,unsigned long long f){auto s=hipMemAddressReserve(p,n,a,w,f);if(s==hipSuccess)tracked.emplace(*p,n);return s;}
static hipError_t release(void*p,size_t n){auto s=hipMemAddressFree(p,n);if(s==hipSuccess){if(tracked.erase(p)!=1)std::terminate();}return s;}
static void steal(const std::array<void*,3>&base,const std::array<size_t,3>&){calls++;if(inject==2||((inject==1||inject==3)&&calls==1)){void*p=nullptr;void*w=static_cast<char*>(base[1])+(inject==3?384*size_t(3041280):95*size_t(6082560)); if(reserve(&p,4096,0,w,0)!=hipSuccess||p!=w)throw std::runtime_error("failed deterministic steal");stolen.emplace_back(p,4096);}}
#define hipMemAddressReserve reserve
#define hipMemAddressFree release
#define DS41_VMM_CONSTRUCTOR_TEST_HOOK steal
#include "vmm_expert_arena.h"
#undef hipMemAddressReserve
#undef hipMemAddressFree
int main()try{if(hipSetDevice(0)!=hipSuccess)return 1;using luce::common::VmmExpertArena;const std::array<size_t,3> bytes={3041280,3041280,3870720};
 for(int mode:{0,1,2,3,4}){inject=mode;calls=0;bool failed=false;try{VmmExpertArena arena(0,384,2,bytes,mode!=4,{},mode>=3?std::array<size_t,3>{1,1,1}:std::array<size_t,3>{});if(mode==2)throw std::runtime_error("exhaustion unexpectedly succeeded");}catch(const std::exception&e){if(mode!=2)throw;failed=true;std::printf("EXPECTED %s\n",e.what());}for(auto[p,n]:stolen)if(release(p,n)!=hipSuccess)throw std::runtime_error("steal cleanup failed");stolen.clear();if(!tracked.empty()||calls!=(mode==4?0:mode==0?1:mode==2?8:2)||failed!=(mode==2))throw std::runtime_error("leak or retry count mismatch");std::printf("CASE mode=%d attempts=%d live_reservations=%zu PASS\n",mode,calls,tracked.size());}
 inject=0;calls=0;{std::vector<std::unique_ptr<VmmExpertArena>> all;for(int l=0;l<40;l++)all.emplace_back(new VmmExpertArena(0,384,2,bytes));if(tracked.size()!=23040)throw std::runtime_error("modelreservation count");}if(!tracked.empty())throw std::runtime_error("modeldestructorleak");std::puts("PASS actual_constructor layers40 model_weight_bytes0 guard_maps_tested all_reservations_released");return 0;
}catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
