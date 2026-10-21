#include "deepseek4/adaptive_prefill_policy.h"
#include "deepseek4/prefill_residual_policy.h"
#include <cassert>
#include <cstdio>
#include <cstdint>
using namespace luce::common;
int main(){
 using luce::deepseek4::attempt_prefill_device_residual;
 constexpr size_t GiB=size_t(1)<<30;
 // A warm64K request can retain prior arenas and expose almost no native
 // headroom. Its admitted residual must still reach the mapped allocator.
 assert(attempt_prefill_device_residual(true,true,0,5*GiB,0));
 assert(attempt_prefill_device_residual(true,false,0,5*GiB,GiB));
 assert(attempt_prefill_device_residual(true,true,0,SIZE_MAX,0));
 assert(!attempt_prefill_device_residual(true,true,-1,5*GiB,8*GiB));
 assert(!attempt_prefill_device_residual(false,true,0,5*GiB,6*GiB));
 assert(attempt_prefill_device_residual(false,true,0,5*GiB,8*GiB));
 assert(!attempt_prefill_device_residual(false,false,0,5*GiB,8*GiB));
 assert(!attempt_prefill_device_residual(false,true,0,SIZE_MAX,SIZE_MAX));
AdaptivePrefillProfile p{true,true,true,true,true};assert(!ds41_stager_profile_error(p));
 p.gpu_hc=false;assert(ds41_stager_profile_error(p));p.gpu_hc=true;p.device_residual=false;assert(ds41_stager_profile_error(p));
 p.device_residual=true;p.dense=false;assert(ds41_stager_profile_error(p));p.dense=true;p.hybrid=true;assert(ds41_stager_profile_error(p));
 puts("PASS profileguard BEFOREallocation: validqualifiedflags accepted; CPUHC/devicehandoff mismatch andunsupportedprofile failclosed");}
