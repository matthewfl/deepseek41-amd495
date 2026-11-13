#include "common/baseline_catalog.h"
#include "common/resident_published_roster.h"
#include "common/linux_memory_pressure.h"
#include <cassert>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <vector>
using namespace luce::common;
struct Group {
    std::shared_ptr<std::atomic<bool>> healthy=std::make_shared<std::atomic<bool>>(true);
    bool resident() const { return healthy->load(); }
    size_t charged_bytes() const { return 4096; }
    auto health_probe() const { return healthy; }
};
using Catalog=BaselineCatalog<Group>;
template<class F>void await(F f){auto end=std::chrono::steady_clock::now()+std::chrono::seconds(2);while(!f()){assert(std::chrono::steady_clock::now()<end);std::this_thread::yield();}}
int main(){
 // The same published-owner collector used by the registry does not freeze
 // publication: a new boundary can replace the active version while a previous
 // invocation retains its exact owners/epoch until completion.
 auto versions_pool=PinnedOwnerPool::create(1<<20);
 struct Version { std::shared_ptr<int> storage; };
 std::vector<Version> active{{std::make_shared<int>(1)},{}};
 std::weak_ptr<int> old=active[0].storage;
 auto invocation=pinned_shared_owner<ResidentPublishedRoster>(versions_pool,versions_pool->resource());
 assert(invocation->add_layer(2,7,reinterpret_cast<void*>(16),reinterpret_cast<void*>(32),active,[]{return false;}));
 active[0].storage=std::make_shared<int>(2);
 assert(!old.expired()&&invocation->epochs[0].epoch==7);
 auto next=pinned_shared_owner<ResidentPublishedRoster>(versions_pool,versions_pool->resource());
 assert(next->add_layer(2,8,reinterpret_cast<void*>(16),reinterpret_cast<void*>(32),active,[]{return false;}));
 assert(next->epochs[0].epoch==8&&next->owned[0]!=invocation->owned[0]);
 invocation.reset();assert(old.expired());next.reset();
 const auto before=active[0].storage.use_count();
 {ResidentPublishedRoster partial(versions_pool->resource());int count=0;assert(!partial.add_layer(2,9,nullptr,nullptr,active,[&]{return ++count==3;}));}
 assert(active[0].storage.use_count()==before);
 { // A compact fallback can differ from the active full-model version.
  std::vector<Version> full{{std::make_shared<int>(4)},{std::make_shared<int>(5)}};
  std::vector<Version> compact{{std::make_shared<int>(2)},full[1]};
  std::weak_ptr<int> retained=compact[0].storage;
  auto lease=pinned_shared_owner<ResidentPublishedRoster>(versions_pool,versions_pool->resource());
  assert(lease->add_layer(1,3,nullptr,nullptr,full,[]{return false;}));
  assert(lease->retain_alternates(full,compact,[]{return false;}));
  assert(lease->owned.size()==3); // shared second payload is not duplicated
  compact[0].storage.reset();full.clear();compact.clear();
  assert(!retained.expired());lease.reset();assert(retained.expired());
  std::vector<Version> empty;
  ResidentPublishedRoster denied(versions_pool->resource());
  std::vector<Version> one{{std::make_shared<int>(1)}};
  assert(!denied.retain_alternates(one,empty,[]{return false;}));
  assert(!denied.retain_alternates(one,one,[]{return true;}));
 }
 std::atomic<int>loads{0};auto loader=[&](int,size_t){++loads;return std::make_shared<Group>();};
 auto pool=PinnedOwnerPool::create(1<<20);auto catalog=Catalog::create_pinned(pool,loader);
 std::weak_ptr<Group>first,second;
 {auto a=std::make_shared<Group>(),b=std::make_shared<Group>();first=a;second=b;catalog->adopt(0,0,std::move(a));catalog->adopt(0,1,std::move(b));}catalog->start();
 std::shared_ptr<const Catalog::ResidentSnapshot> proof;
 await([&]{proof=catalog->try_resident_snapshot({},[](int layer,size_t group){return layer==0&&group<2;});return bool(proof);});
 assert(proof&&proof->groups.size()==2&&proof->generation==0&&proof->resident_bytes==8192);
 assert(pool->contains(proof.get())&&pool->contains(proof->groups.data(),proof->groups.capacity()*sizeof(std::shared_ptr<Group>)));
 assert(first.use_count()==2&&second.use_count()==2&&loads==0);
 // The production registry uses this exact admitted-work pressure predicate.
 // A proof under reserve-only hysteresis pins resident groups without IO or
 // policy mutation; actual/severe/unavailable pressure still denies it.
 for(bool pause:{false,true})for(bool reserve:{false,true})for(bool severe:{false,true}) {
  LinuxPressureDecision decision;decision.pause_promotions=pause;decision.reserve_only=reserve;decision.severe=severe;
  const bool admitted=!blocks_admitted_maintenance(decision);
  auto extra=admitted?catalog->try_resident_snapshot():std::shared_ptr<const Catalog::ResidentSnapshot>{};
  assert(bool(extra)==(!severe&&(!pause||reserve)));
  assert(first.use_count()==(extra?3:2)&&second.use_count()==(extra?3:2)&&loads==0);
 }
 LinuxPressureDecision unknown;assert(blocks_admitted_maintenance(unknown));
 LinuxPressureDecision reserve_only;reserve_only.pause_promotions=true;reserve_only.reserve_only=true;
 assert(!blocks_admitted_maintenance(reserve_only));
 assert(!catalog->try_resident_snapshot([]{return true;})); // cancellation remains authoritative
 int visits=0;assert(!catalog->try_resident_snapshot([&]{return ++visits==3;}));
 assert(first.use_count()==2&&second.use_count()==2); // partial-copy cancellation unwinds
 assert(!catalog->try_resident_snapshot([]{return true;}));
 assert(!catalog->try_resident_snapshot({},[](int,size_t){throw std::runtime_error("invalid coverage");return true;}));
 assert(!catalog->try_resident_snapshot({},[](int,size_t){return false;}));
 assert(first.use_count()==2&&second.use_count()==2&&loads==0);
 // Health failure after initial readiness cannot produce a stale positive proof.
 proof->groups[1]->healthy->store(false);assert(!catalog->try_resident_snapshot());proof->groups[1]->healthy->store(true);
 catalog->request_severe_reclaim(8192);assert(!catalog->try_resident_snapshot());
 assert(catalog->grant_reclaim_after_drain());
 await([&]{return catalog->poll_status().ready;});
 assert(catalog->poll_status().missing_groups==0&&!first.expired()&&!second.expired());
 proof.reset();assert(first.use_count()==1&&second.use_count()==1);
 catalog->request_severe_reclaim(8192);assert(catalog->grant_reclaim_after_drain());
 // Missing count is published before the worker drops its local Group
 // owner (HIP unmap/free happens outside the mutex). Wait for retirement,
 // rather than treating logical eviction as physical destruction completion.
 await([&]{return catalog->poll_status().missing_groups==2 && first.expired() && second.expired();});
 assert(first.expired()&&second.expired()&&!catalog->try_resident_snapshot()&&loads==0);
 catalog->shutdown();assert(!catalog->try_resident_snapshot());
 // Missing startup coverage does not trigger a load or wait to obtain a proof.
 auto missing=Catalog::create_pinned(pool,loader);missing->adopt_missing(0,0,4096);missing->start();assert(!missing->try_resident_snapshot()&&loads==0);missing->shutdown();
 // Exhaust the actual pinned metadata upstream so the large snapshot vector
 // cannot allocate; failed acquisition retains no group owners.
 auto small=PinnedOwnerPool::create(1<<20);auto full=Catalog::create_pinned(small,loader);
 std::vector<std::weak_ptr<Group>>weak;
 for(size_t i=0;i<300;++i){auto g=std::make_shared<Group>();weak.push_back(g);full->adopt(0,i,std::move(g));}full->start();
 std::vector<void*>held;try{for(;;)held.push_back(small->resource()->allocate(8192,16));}catch(const std::bad_alloc&){}
 std::vector<void*>tail;try{for(;;)tail.push_back(small->resource()->allocate(4097,16));}catch(const std::bad_alloc&){}
 assert(!full->try_resident_snapshot());for(const auto&w:weak)assert(w.use_count()==1);
 for(void*p:held)small->resource()->deallocate(p,8192,16);
 for(void*p:tail)small->resource()->deallocate(p,4097,16);
 std::shared_ptr<const Catalog::ResidentSnapshot> retained;
 await([&]{retained=full->try_resident_snapshot();return bool(retained);});
 full->shutdown();for(const auto&w:weak)assert(!w.expired());
 retained.reset();for(const auto&w:weak)assert(w.expired());assert(loads==0);
 puts("PASS resident graph ownership, health, pressure/drain, cancellation, missing, shutdown and pinned metadata denial");
}
