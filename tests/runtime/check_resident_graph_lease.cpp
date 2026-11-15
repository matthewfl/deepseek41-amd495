#include "common/baseline_catalog.h"
#include "common/resident_published_roster.h"
#include "common/linux_memory_pressure.h"
#include <cassert>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <vector>
#include <array>
#include <future>
using namespace luce::common;
struct Group {
    std::shared_ptr<std::atomic<bool>> healthy=std::make_shared<std::atomic<bool>>(true);
    bool resident() const { return healthy->load(); }
    size_t charged_bytes() const { return 4096; }
    auto health_probe() const { return healthy; }
};
using Catalog=BaselineCatalog<Group>;
template<class F>void await(F f){auto end=std::chrono::steady_clock::now()+std::chrono::seconds(2);while(!f()){assert(std::chrono::steady_clock::now()<end);std::this_thread::yield();}}
static void replacement_coverage_lifecycle() {
 struct Physical {
  std::atomic<int> originals{0}, payloads{0};
  std::atomic<bool> original_freed_foreground{false}, payload_freed_foreground{false};
  const std::thread::id foreground = std::this_thread::get_id();
 };
 struct Original {
  std::shared_ptr<Physical> physical;
  std::shared_ptr<std::atomic<bool>> health = std::make_shared<std::atomic<bool>>(true);
  explicit Original(std::shared_ptr<Physical> p):physical(std::move(p)){++physical->originals;}
  ~Original(){if(std::this_thread::get_id()==physical->foreground)physical->original_freed_foreground=true;--physical->originals;}
  bool resident() const{return true;}
  size_t charged_bytes() const{return 64;}
  auto health_probe() const{return health;}
 };
 struct Payload {
  std::shared_ptr<Physical> physical;
  explicit Payload(std::shared_ptr<Physical> p):physical(std::move(p)){++physical->payloads;}
  ~Payload(){if(std::this_thread::get_id()==physical->foreground)physical->payload_freed_foreground=true;--physical->payloads;}
 };
 struct Coverage {std::array<std::shared_ptr<Payload>,2> experts;};
 using CoveredCatalog=BaselineCatalog<Original>;
 auto pool=PinnedOwnerPool::create(1<<20);
 auto physical=std::make_shared<Physical>();
 std::atomic<int> loads{0};
 auto catalog=CoveredCatalog::create_pinned(pool,[&](int,size_t){++loads;return std::make_shared<Original>(physical);});
 auto first=std::make_shared<Original>(physical),second=std::make_shared<Original>(physical);
 std::weak_ptr<Original> old_first=first,old_second=second;
 catalog->adopt(0,0,std::move(first));catalog->adopt(0,1,std::move(second));catalog->start();
 auto replacement=[&]{
  auto result=pinned_shared_owner<Coverage>(pool);
  for(auto &expert:result->experts)expert=std::make_shared<Payload>(physical);
  return result;
 };
 auto original_lease=catalog->acquire_groups({{0,0}});
 std::shared_ptr<const CoveredCatalog::ResidentSnapshot> old_proof;
 await([&]{old_proof=catalog->try_resident_snapshot();return bool(old_proof);});
 auto low=replacement();std::weak_ptr<const void> low_weak=low;
 assert(catalog->set_group_replacement(0,0,low));low.reset();
 assert(!catalog->group_lease(0,0)&&!catalog->has_missing_groups());
 auto covered_lease=catalog->acquire_coverage_groups({{0,0},{0,1},{0,0}});
 assert(covered_lease[0]==covered_lease[2]&&covered_lease[0]!=covered_lease[1]);
 bool canonical_denied=false;
 try{catalog->acquire_groups({{0,0}});}catch(const std::logic_error &){canonical_denied=true;}
 assert(canonical_denied&&loads==0);
 std::shared_ptr<const CoveredCatalog::ResidentSnapshot> proof;
 await([&]{proof=catalog->try_resident_snapshot();return bool(proof);});
 assert(proof->groups.size()==1&&proof->replacements.size()==1&&proof->resident_bytes==128);
 assert(pool->contains(proof->replacements.data(),proof->replacements.capacity()*sizeof(std::shared_ptr<const void>)));
 assert(catalog->poll_status().replacement_pending_bytes==64&&!old_first.expired());
 original_lease.clear();old_proof.reset();
 await([&]{return old_first.expired()&&catalog->poll_status().resident_bytes==64;});
 assert(!physical->original_freed_foreground&&loads==0&&!catalog->has_missing_groups());
 assert(catalog->set_group_replacement(0,1,replacement()));
 // The mixed proof/coverage leases still protect the second original.
 assert(!old_second.expired());proof.reset();covered_lease[1].reset();
 await([&]{return old_second.expired()&&catalog->poll_status().resident_bytes==0;});
 auto status=catalog->poll_status();
 assert(status.covered_groups==2&&status.replacement_reclaimed_bytes==128&&status.reclaimed_bytes==0);
 assert(status.replacement_pending_bytes==0&&status.missing_groups==0);
 catalog->request_severe_reclaim(128);assert(catalog->grant_reclaim_after_drain());
 await([&]{return catalog->ready();});
 catalog->set_recovery_allowed(true);catalog->recover_with_headroom(1024);
 await([&]{proof=catalog->try_resident_snapshot();return bool(proof);});
 assert(proof->groups.empty()&&proof->replacements.size()==2&&proof->resident_bytes==0&&loads==0);
 auto high=replacement();
 assert(catalog->set_group_replacement(0,0,high));high.reset();
 assert(!low_weak.expired()&&catalog->poll_status().pending_replacement_tokens==1);
 proof.reset();covered_lease.clear();
 await([&]{return low_weak.expired()&&catalog->poll_status().retired_replacement_tokens==1;});
 assert(!physical->payload_freed_foreground&&physical->payloads==4);
 // Old invocation versions bound the queue. Publication does not allocate or
 // drop an old token inline when the admitted retirement capacity is full.
 std::vector<std::shared_ptr<const void>> held;
 auto current=catalog->acquire_coverage_groups({{0,0}});held.push_back(current[0]);current.clear();
 for(int i=0;i<4;++i){auto next=replacement();assert(catalog->set_group_replacement(0,0,next));held.push_back(std::move(next));}
 assert(catalog->poll_status().pending_replacement_tokens==4);
 auto deferred=replacement();
 assert(!catalog->set_group_replacement(0,0,deferred));
 auto retained=catalog->acquire_coverage_groups({{0,0}});assert(retained[0]==held.back());retained.clear();
 held.clear();
 await([&]{return catalog->poll_status().pending_replacement_tokens==0;});
 assert(catalog->set_group_replacement(0,0,deferred));deferred.reset();
 await([&]{return catalog->poll_status().pending_replacement_tokens==0;});
 assert(!physical->original_freed_foreground&&!physical->payload_freed_foreground&&loads==0);
 catalog->shutdown();assert(physical->originals==0&&physical->payloads==0);
 // A shared token covering several groups must have only one retirement
 // hold; multiple holds in the queue would otherwise pin each other forever.
 auto shared=CoveredCatalog::create_pinned(pool,[&](int,size_t){++loads;return std::make_shared<Original>(physical);});
 shared->adopt_missing(0,0,64);shared->adopt_missing(0,1,64);shared->start();
 auto shared_token=replacement();std::weak_ptr<const void> shared_weak=shared_token;
 assert(shared->set_group_replacement(0,0,shared_token));
 assert(shared->set_group_replacement(0,1,shared_token));shared_token.reset();
 assert(shared->set_group_replacement(0,0,replacement()));
 assert(!shared_weak.expired()&&shared->poll_status().pending_replacement_tokens==1);
 assert(shared->set_group_replacement(0,1,replacement()));
 await([&]{const auto state=shared->poll_status();return shared_weak.expired()&&state.pending_replacement_tokens==0&&state.retired_replacement_tokens==1;});
 assert(shared->poll_status().retired_replacement_tokens==1&&loads==0);shared->shutdown();
 // Missing source groups become ready without opening the canonical loader.
 auto missing=CoveredCatalog::create_pinned(pool,[&](int,size_t){++loads;return std::make_shared<Original>(physical);});
 missing->adopt_missing(0,0,64);missing->start();
 assert(missing->set_group_replacement(0,0,replacement()));
 assert(missing->ready()&&!missing->has_missing_groups()&&loads==0);
 auto missing_proof=missing->try_resident_snapshot();
 assert(missing_proof&&missing_proof->groups.empty()&&missing_proof->replacements.size()==1);
 missing_proof.reset();missing->shutdown();
 // A room-constrained demand already waiting on a leased original must
 // reconsider its retirement after that original receives replacement coverage.
 auto constrained=CoveredCatalog::create_pinned(pool,[&](int,size_t){++loads;return std::make_shared<Original>(physical);});
 constrained->set_resident_limit(64);constrained->adopt(0,0,std::make_shared<Original>(physical));
 constrained->adopt_missing(0,1,64);constrained->start();
 auto protected_original=constrained->acquire_groups({{0,0}});
 auto needs_room=std::async(std::launch::async,[&]{return constrained->acquire_groups({{0,1}});});
 await([&]{return constrained->poll_status().demand_wait_count==1;});
 assert(constrained->set_group_replacement(0,0,replacement()));protected_original.clear();
 assert(needs_room.wait_for(std::chrono::seconds(2))==std::future_status::ready);
 auto room_lease=needs_room.get();
 assert(constrained->poll_status().missing_groups==0&&constrained->poll_status().resident_bytes==64);
 assert(constrained->poll_status().replacement_reclaimed_bytes==64&&constrained->poll_status().reclaimed_bytes==0);
 room_lease.clear();constrained->shutdown();assert(loads==1);loads=0;
 // Publication can supersede an in-flight load without duplicating missing
 // accounting or causing a second loader request for the covered original.
 std::promise<void> entered,release;auto released=release.get_future();
 auto racing=CoveredCatalog::create_pinned(pool,[&](int,size_t){++loads;entered.set_value();released.wait();return std::make_shared<Original>(physical);});
 racing->adopt_missing(0,0,64);racing->start();
 auto waiter=std::async(std::launch::async,[&]{return racing->acquire_coverage_groups({{0,0}});});
 entered.get_future().wait();assert(racing->set_group_replacement(0,0,replacement()));
 assert(waiter.wait_for(std::chrono::seconds(2))==std::future_status::ready);
 auto race_lease=waiter.get();assert(racing->ready()&&!racing->has_missing_groups());
 release.set_value();
 await([&]{return racing->poll_status().replacement_reclaimed_bytes==64;});
 assert(racing->poll_status().resident_bytes==0&&racing->poll_status().missing_groups==0&&loads==1);
 race_lease.clear();racing->shutdown();
 std::promise<void> failure_entered,failure_release;auto failure_released=failure_release.get_future();
 auto failed_load=CoveredCatalog::create_pinned(pool,[&](int,size_t)->std::shared_ptr<Original>{
  ++loads;failure_entered.set_value();failure_released.wait();throw std::runtime_error("superseded source failure");
 });
 failed_load->adopt_missing(0,0,64);failed_load->start();
 auto canonical_waiter=std::async(std::launch::async,[&]{
  try{failed_load->acquire_groups({{0,0}});}catch(const std::logic_error &){return true;}return false;
 });
 failure_entered.get_future().wait();assert(failed_load->set_group_replacement(0,0,replacement()));
 assert(canonical_waiter.wait_for(std::chrono::seconds(2))==std::future_status::ready&&canonical_waiter.get());
 failure_release.set_value();
 assert(failed_load->ready()&&!failed_load->has_missing_groups());
 failed_load->shutdown();assert(loads==2);
 auto failed_free=CoveredCatalog::create_pinned(pool,[&](int,size_t){++loads;return std::make_shared<Original>(physical);});
 auto unhealthy=std::make_shared<Original>(physical);auto health=unhealthy->health;
 failed_free->adopt(0,0,std::move(unhealthy));failed_free->start();
 health->store(false);assert(failed_free->set_group_replacement(0,0,replacement()));
 await([&]{return failed_free->poll_status().reason==CoveredCatalog::Reason::source_failure;});
 const auto failed_status=failed_free->poll_status();
 assert(!failed_status.ready&&failed_status.resident_bytes==64&&failed_status.replacement_reclaimed_bytes==0);
 failed_free->shutdown();
 puts("PASS replacement coverage, worker-only original/tier retirement, bounded publication and in-flight demand supersession");
}
int main(){
 replacement_coverage_lifecycle();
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
