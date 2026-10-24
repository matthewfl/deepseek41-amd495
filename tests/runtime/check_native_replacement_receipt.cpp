#include "common/native_replacement_receipt.h"
#include "common/reserve_only_replacement.h"
#include "common/native_payload_admission.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
struct Victim {std::shared_ptr<std::atomic<bool>>f;uint64_t &physical;bool free_ok=true;Victim(std::shared_ptr<std::atomic<bool>> fence,uint64_t &p,bool ok=true):f(std::move(fence)),physical(p),free_ok(ok){}~Victim(){if(free_ok){physical-=20;f->store(true,std::memory_order_release);}}};
int main(){
 LinuxPressureDecision reserve{true,false,0,PressureReason::moderate,0,true};
 ReserveOnlyReplacement episode;episode.observe(100,reserve);auto generation=episode.generation();assert(episode.active());
 NativeReplacementReceipt r;uint64_t physical=100;
 auto fence=std::make_shared<std::atomic<bool>>(false);
 auto victim=std::make_shared<Victim>(fence,physical);
 auto external=victim;
 assert(r.begin(generation,100,20,fence));auto id=r.id();
 assert(!r.claim(generation,80,0,20,true,true,false));
 assert(r.demoted(id,true,true));assert(!r.demoted(id,true,true));victim.reset();
 // Unrelated free and owner/event retirement are not the victim refund.
 physical-=20;assert(!r.claim(generation,physical,0,20,true,true,false));physical+=20;
 assert(!r.claim(generation,physical,0,20,true,true,false));external.reset();assert(physical==80);
 assert(!r.claim(generation,physical,1,20,true,true,false));
 assert(!r.claim(generation,physical,0,21,true,true,false));
 assert(!r.claim(generation,physical,0,20,false,true,false));
 assert(!r.claim(generation,physical,0,20,true,false,false));
 assert(!r.claim(generation,physical,0,20,true,true,true));
 assert(r.claim(generation,physical,0,20,true,true,false));assert(!r.claim(generation,physical,0,20,true,true,false));
 physical+=20;assert(r.loaded(id,generation,physical,true,true,false));assert(r.ready(id,generation,physical,true,true,false));
 assert(!r.ready(id,generation,physical,false,true,false));assert(!r.ready(id,generation,physical,true,false,false));assert(!r.ready(id,generation,physical,true,true,true));
 episode.reset();episode.observe(100,reserve);assert(episode.generation()!=generation);assert(!r.ready(id,episode.generation(),physical,true,true,false));
 r.cancel();assert(!r.ready(id,generation,physical,true,true,false));
 // The request was queued under a receipt, then the episode ended quiet before
 // dequeue. This is the real worker admission helper, not a model of its logic.
 // Ample new headroom must not reinterpret that old request as growth.
 const uint64_t queued_receipt=id;
 assert(!native_request_payload_limit(queued_receipt,false,false,false,1000,0,1000,100));
 assert(native_request_payload_limit(0,false,false,false,1000,0,1000,100)==1000);
 assert(native_request_payload_limit(queued_receipt,true,true,false,1000,80,0,100)==100);
 assert(!native_request_payload_limit(queued_receipt,true,true,true,1000,80,0,100));
 // Cancellation before refund cannot leak credit to a new episode/target.
 assert(r.begin(episode.generation(),100,20,fence));auto next=r.id();assert(next!=id);r.cancel();assert(!r.loaded(next,episode.generation(),100,true,true,false));
 // Failure to physically free never signals credit.
 physical=100;auto failed=std::make_shared<std::atomic<bool>>(false);{Victim v{failed,physical,false};}assert(!failed->load());
 assert(r.begin(episode.generation(),100,20,failed));assert(r.demoted(r.id(),true,true));assert(!r.claim(episode.generation(),80,0,20,true,true,false));r.cancel();
 assert(r.stats().intents==3 && r.stats().demotions==2 && r.stats().refunds==1 && r.stats().loads==1 && r.stats().publications==0 && r.stats().cancellations==3);
 assert(r.begin(episode.generation(),100,20,fence));auto success=r.id();assert(r.demoted(success,true,true));assert(r.claim(episode.generation(),80,0,20,true,true,false));assert(r.loaded(success,episode.generation(),100,true,true,false));assert(r.published(success));assert(!r.published(success));assert(r.stats().publications==1 && !r.id());
 assert(r.begin(episode.generation(),100,20,fence));assert(!r.demoted(r.id(),false,true));assert(!r.id());
 LinuxPressureSample sample{};sample.available=sample.cgroup_headroom=100;sample.process_swap=0;
 assert(native_replacement_sample_allowed(sample,sample,80));auto prior=sample;sample.cgroup_high_events++;assert(!native_replacement_sample_allowed(sample,prior,80));sample=prior;sample.process_swap=1;assert(!native_replacement_sample_allowed(sample,prior,80));sample=prior;sample.available=79;assert(!native_replacement_sample_allowed(sample,prior,80));
 puts("PASS victim-bound single-use native receipt, delayed/failure retirement, pending capacity, stale READY/episode, compact priority and pressure");
}
