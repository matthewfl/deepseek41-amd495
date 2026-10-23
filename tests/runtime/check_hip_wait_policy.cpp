#include "common/hip_wait_policy.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main(){
 assert(parse_private_hip_wait_policy(nullptr)==PrivateHipWaitPolicy::unchanged);
 assert(parse_private_hip_wait_policy("")==PrivateHipWaitPolicy::unchanged);
 assert(parse_private_hip_wait_policy("0")==PrivateHipWaitPolicy::unchanged);
 assert(parse_private_hip_wait_policy("1")==PrivateHipWaitPolicy::blocking);
 bool bad=false;try{parse_private_hip_wait_policy("yield");}catch(const std::invalid_argument&){bad=true;}assert(bad);
 for(bool hip:{false,true})for(bool multi:{false,true})for(int device:{-1,0,3}){
  bool valid=true;try{validate_private_hip_wait_placement(hip,multi,device);}catch(const std::invalid_argument&){valid=false;}
  assert(valid==(hip&&!multi&&device>=0));
 }
 for(unsigned flags:{0u,1u,2u,4u,0x18u,0x1bu}){
  auto desired=private_hip_wait_flags(flags,7,4);assert((desired&7)==4);assert((desired&~7u)==(flags&~7u));
  verify_private_hip_wait_flags(flags,desired,7,4);
  bad=false;try{verify_private_hip_wait_flags(flags,desired^1,7,4);}catch(const std::runtime_error&){bad=true;}assert(bad);
  bad=false;try{verify_private_hip_wait_flags(flags,desired^0x10,7,4);}catch(const std::runtime_error&){bad=true;}assert(bad);
 }
 unsetenv("LUCE_DS41_HIP_BLOCKING_WAIT");configure_private_hip_wait_policy(false,true,-1); // disabled must make no API call/placement rejection
 puts("HIP wait policy CPU parse/placement/preservedflags/verification PASS");
}
