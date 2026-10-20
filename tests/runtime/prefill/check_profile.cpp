#include "deepseek4/adaptive_prefill_policy.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main(){AdaptivePrefillProfile p{true,true,true,true,true};assert(!ds41_stager_profile_error(p));
 p.gpu_hc=false;assert(ds41_stager_profile_error(p));p.gpu_hc=true;p.device_residual=false;assert(ds41_stager_profile_error(p));
 p.device_residual=true;p.dense=false;assert(ds41_stager_profile_error(p));p.dense=true;p.hybrid=true;assert(ds41_stager_profile_error(p));
 puts("PASS profileguard BEFOREallocation: validqualifiedflags accepted; CPUHC/devicehandoff mismatch andunsupportedprofile failclosed");}
