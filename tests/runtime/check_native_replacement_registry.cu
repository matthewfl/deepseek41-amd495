// Public-registry integration: real worker allocation, owner publication,
// journal scoring, GPU event retirement and final shared-owner refund.
#include "deepseek4/adaptive_mixed_registry.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cmath>
#include <mutex>
#include <thread>
#include <unistd.h>
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
using Storage=luce::common::PinnedExpertStorage;
using Budget=luce::common::PinnedExpertBudget;
static void ok(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void scenario(int cancel_stage,bool normalized){
 constexpr int experts=2;
 const std::array<size_t,6> sizes{32768,32768,32768,2048,2048,2048};
 const size_t ceiling=Storage::charged_size(sizes);
 hipStream_t stream=nullptr;ok(hipStreamCreate(&stream));
 uint64_t *table=nullptr,*journal=nullptr;uint8_t *formats=nullptr,*baseline=nullptr;
 ok(hipMalloc(&table,6*experts*sizeof(uint64_t)));ok(hipMalloc(&formats,experts));
 ok(hipMalloc(&journal,2*experts*sizeof(uint64_t)));ok(hipMemset(journal,0,2*experts*sizeof(uint64_t)));
 ok(hipMalloc(&baseline,1));ok(hipMemset(baseline,17,1));
 std::vector<uintptr_t> pointers(6*experts,0);for(int j=0;j<3;++j)for(int e=0;e<experts;++e)pointers[j*experts+e]=uintptr_t(baseline);
 ok(hipMemcpy(table,pointers.data(),pointers.size()*sizeof(uintptr_t),hipMemcpyHostToDevice));ok(hipMemset(formats,16,experts));
 std::mutex held_mutex;std::shared_ptr<Storage> held;
 std::atomic<int> loads{0};std::atomic<bool> entered{false},allow{false};
 {
  Registry registry(256,256,experts,ceiling,[&](int,int e,Budget &budget){
   ++loads;
   auto value=Storage::allocate_and_fill(budget,sizes,[&](size_t j,void*p,size_t n){std::memset(p,31+e+j,n);});
   if(e==0){std::lock_guard<std::mutex> lock(held_mutex);held=value;}
   if(e==1&&cancel_stage==2){entered=true;while(!allow.load())std::this_thread::yield();}
   return value;
  },0,false,true);
  registry.bind_layer(0,table,formats,pointers);registry.bind_journal(journal,1);
  auto check_banks=[&] {
   const auto view=registry.profile_descriptor_view(0);
   assert(view.logical_experts==experts && view.descriptor_experts==3*experts);
   std::array<uint64_t,18*experts> banks{};
   std::array<uint64_t,6*experts> full{};
   std::array<uint8_t,3*experts> codecs{};
   std::array<uint8_t,experts> full_codecs{};
   ok(hipMemcpy(banks.data(),view.pointers,sizeof(banks),hipMemcpyDeviceToHost));
   ok(hipMemcpy(codecs.data(),view.formats,sizeof(codecs),hipMemcpyDeviceToHost));
   ok(hipMemcpy(full.data(),table,sizeof(full),hipMemcpyDeviceToHost));
   ok(hipMemcpy(full_codecs.data(),formats,sizeof(full_codecs),hipMemcpyDeviceToHost));
   for(int e=0;e<experts;++e) {
    assert(codecs[e]==full_codecs[e]);
    for(int j=0;j<6;++j)assert(banks[j*3*experts+e]==full[j*experts+e]);
    // Native promotions and pressure demotions leave compact request banks
    // on the resident preferred payload, never on another request's FP4.
    for(int bank=1;bank<3;++bank) {
     assert(codecs[bank*experts+e]==16);
     for(int j=0;j<6;++j)assert(banks[j*3*experts+bank*experts+e]==pointers[j*experts+e]);
    }
   }
  };
  check_banks();
  auto tick=[&]{registry.before_graph(stream);registry.after_graph(stream);ok(hipStreamSynchronize(stream));assert(registry.candidate_budget().stats()[0]<=ceiling);check_banks();};
  auto wait=[&](auto pred){for(int i=0;i<1500&&!pred();++i){tick();std::this_thread::sleep_for(std::chrono::milliseconds(1));}assert(pred());};
  auto format=[&](int e){uint8_t f=0;ok(hipMemcpy(&f,formats+e,1,hipMemcpyDeviceToHost));return f;};
  tick();registry.request_upgrade(0,0);wait([&]{return format(0)==4;});
  assert(loads==1&&registry.candidate_budget().physical_bytes()==ceiling);
  const auto victim_version=registry.incumbent_snapshot(0,0).version;
  auto sample=luce::common::LinuxPressureProbe{}.sample();assert(sample.process_swap==0);
  luce::common::LinuxPressureDecision reserve;reserve.pause_promotions=true;reserve.reserve_only=true;reserve.reason=luce::common::PressureReason::moderate;reserve.optional_headroom=0;
  registry.notify_pressure(reserve,&sample);
  // Actual public journal evidence makes expert1 outrank the unused victim.
  uint64_t counts[4]{250,750,0,0};ok(hipMemcpy(journal,counts,sizeof(counts),hipMemcpyHostToDevice));
  wait([&]{return registry.stats().native_replacement.demotions==1;});
  // Read actual public policy evidence AFTER GPU journal consumption, not the
  // standalone helper. Both layers of behavior use the same real registry path.
  const auto frequency=[&](int e){const auto policy=registry.expert_rollback_info(0,e).promotion_policy;assert(policy);return policy->frequency;};
  assert(std::abs(frequency(0)-(normalized?.25:250.0))<1e-12);
  assert(std::abs(frequency(1)-(normalized?.75:750.0))<1e-12);
  for(int i=0;i<32;++i)tick();
  // Empty readbacks preserve the normalized cohort; the legacy path continues
  // its existing .8 decay. This also proves the registry captured the knob.
  if(normalized){assert(frequency(0)==.25&&frequency(1)==.75);}
  else {assert(frequency(0)>0&&frequency(0)<250&&frequency(1)>0&&frequency(1)<750);}
  assert(format(0)==16&&format(1)==16&&loads==1);
  assert(registry.stats().native_replacement.refunds==0);
  assert(registry.incumbent_snapshot(0,0).version==victim_version); // no false version-based refund
  assert(registry.candidate_budget().physical_bytes()==ceiling); // held owner still charged
  if(cancel_stage==1){auto severe=reserve;severe.severe=true;severe.reserve_only=false;severe.reason=luce::common::PressureReason::severe;registry.notify_pressure(severe,&sample);}
  {std::lock_guard<std::mutex> lock(held_mutex);held.reset();}
  if(cancel_stage==1){for(int i=0;i<64;++i)tick();assert(loads==1&&format(1)==16);assert(registry.stats().native_replacement.cancellations>0);}
  else if(cancel_stage==2){
   wait([&]{return entered.load();});
   auto severe=reserve;severe.severe=true;severe.reserve_only=false;severe.reason=luce::common::PressureReason::severe;registry.notify_pressure(severe,&sample);allow=true;
   wait([&]{return registry.candidate_budget().physical_bytes()==0;});
   assert(loads==2&&format(1)==16&&registry.stats().native_replacement.publications==0);
  }else{
   wait([&]{return registry.stats().native_replacement.publications==1;});
   assert(loads==2&&format(1)==4&&format(0)==16);
   assert(registry.candidate_budget().physical_bytes()==ceiling);
   for(int i=0;i<32;++i)tick();assert(loads==2);
   auto s=registry.stats().native_replacement;assert(s.intents==1&&s.demotions==1&&s.refunds==1&&s.loads==1&&s.publications==1);
  }
  std::printf("PASS native replacement public registry normalized=%d cancel_stage=%d loads=%d ceiling=%zu\n",int(normalized),cancel_stage,loads.load(),ceiling);
 }
 ok(hipFree(baseline));ok(hipFree(journal));ok(hipFree(table));ok(hipFree(formats));ok(hipStreamDestroy(stream));
}
int main(){
 alarm(30);setenv("LUCE_DS41_RESERVE_NATIVE_REPLACEMENT","1",1);
 // Each mode owns separate complete registry lifetimes. Never mutate policy
 // environment while a registry or its worker remains alive.
 for(bool normalized:{false,true}){
  setenv("LUCE_DS41_NORMALIZE_ROUTE_FREQUENCY",normalized?"1":"0",1);
  for(int c=0;c<3;++c)scenario(c,normalized);
 }
}
