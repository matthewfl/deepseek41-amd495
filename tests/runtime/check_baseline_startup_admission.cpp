#include "baseline_residency_policy.h"
#include "baseline_catalog.h"
#include "baseline_growth_admission.h"
#include "cold_transition_admission.h"
#include "expert_demand_queue.h"
#include "deepseek4/mtp_memory_admission.h"
#include <array>
#include <cassert>
#include <iostream>
#include <future>
#include <atomic>
#include <memory_resource>
#include <vector>
struct FakeGroup {
  std::shared_ptr<std::atomic<int>> physical;
  std::shared_ptr<std::atomic<bool>> health = std::make_shared<std::atomic<bool>>(true);
  explicit FakeGroup(std::shared_ptr<std::atomic<int>> count) : physical(std::move(count)) {
    assert(++*physical <= 2);
  }
  ~FakeGroup() {
    --*physical;
  }
  bool resident() const {
    return true;
  }
  size_t charged_bytes() const {
    return 1024;
  }
  auto health_probe() const {
    return health;
  }
};
static void catalog_lifecycle() {
  using namespace luce::common;
  using Catalog = BaselineCatalog<FakeGroup>;
  auto physical = std::make_shared<std::atomic<int>>(0);
  auto pool = PinnedOwnerPool::create(1u << 20);
  const auto main_thread = std::this_thread::get_id();
  std::atomic<int> loads = 0;
  auto catalog = Catalog::create_pinned(pool, [&](int, size_t) {
    assert(std::this_thread::get_id() != main_thread);
    ++loads;
    return std::make_shared<FakeGroup>(physical);
  });
  catalog->set_resident_limit(2048);
  catalog->adopt(0, 0, std::make_shared<FakeGroup>(physical));
  catalog->adopt(0, 1, std::make_shared<FakeGroup>(physical));
  catalog->adopt_missing(0, 2, 1024);
  catalog->start();
  assert(catalog->has_missing_groups() && !catalog->ready());
  auto first = catalog->acquire_groups({{0, 0}});
  auto second = catalog->acquire_groups({{0, 2}});
  assert(loads == 1 && *physical == 2); // Group0 lease protected; group1 replaced.
  auto pending = std::async(std::launch::async, [&] { return catalog->acquire_groups({{0, 1}}); });
  assert(pending.wait_for(std::chrono::milliseconds(60)) == std::future_status::timeout);
  first.clear();
  assert(pending.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
  auto restored = pending.get();
  assert(loads == 2 && *physical == 2);
  bool denied = false;
  try {
    catalog->acquire_groups({{0, 0}, {0, 1}, {0, 2}});
  } catch (const std::runtime_error &) {
    denied = true;
  }
  assert(denied);
  restored.clear();
  second.clear();
  catalog->shutdown();
  catalog.reset();
  assert(*physical == 0);
}
static void catalog_host_recovery() {
  using namespace luce::common;
  using Catalog = BaselineCatalog<FakeGroup>;
  auto physical = std::make_shared<std::atomic<int>>(0);
  auto pool = PinnedOwnerPool::create(1u << 20);
  auto headroom = std::make_shared<std::atomic<uint64_t>>(0);
  const std::weak_ptr<std::atomic<uint64_t>> weak_headroom = headroom;
  auto catalog = Catalog::create_pinned(
      pool, [&](int, size_t) { return std::make_shared<FakeGroup>(physical); });
  catalog->set_resident_limit(1024);
  catalog->set_growth_probe([weak_headroom] {
    const auto owner = weak_headroom.lock();
    return owner ? owner->load() : 0;
  });
  catalog->adopt(0, 0, std::make_shared<FakeGroup>(physical));
  catalog->adopt_missing(0, 1, 1024);
  catalog->start();
  // A stale quiet sample cannot allocate past the fresh physical admission.
  catalog->recover_with_headroom(1024);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  assert(*physical == 1);
  *headroom = 1024;
  catalog->recover_with_headroom(1024);
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!catalog->ready() && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  assert(catalog->ready() && *physical == 2 && !catalog->has_missing_groups());
  headroom.reset(); // The catalog may outlive its telemetry/registry owner.
  catalog->request_severe_reclaim(1024);
  const auto grant = catalog->grant_reclaim_after_drain();
  assert(grant && grant->requested_bytes == 1024);
  while (*physical != 1 && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  assert(*physical == 1);
  assert(catalog->poll_status().reclaimed_bytes > grant->reclaimed_before);
  assert(!catalog->grant_reclaim_after_drain());
  catalog->recover_with_headroom(1024);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  assert(*physical == 1);
  catalog->shutdown();
  catalog.reset();
  assert(*physical == 0);
}
static void mtp_materialization_handoff() {
  using namespace luce::common;
  // This fixture uses the actual worker and owner destruction, not requested
  // reclaim bytes, as the physical source for a new admission sample.
  struct Group {
    std::shared_ptr<std::atomic<int>> physical;
    std::shared_ptr<std::atomic<bool>> health = std::make_shared<std::atomic<bool>>(true);
    explicit Group(std::shared_ptr<std::atomic<int>> count) : physical(std::move(count)) { ++*physical; }
    ~Group() { --*physical; }
    bool resident() const { return true; }
    size_t charged_bytes() const { return 1024; }
    auto health_probe() const { return health; }
  };
  using MtpCatalog = BaselineCatalog<Group>;
  using Outcome = MtpCatalog::MaterializationReclaim::Outcome;
  auto physical = std::make_shared<std::atomic<int>>(0);
  auto pool = PinnedOwnerPool::create(1u << 20);
  auto catalog = MtpCatalog::create_pinned(pool, [&](int, size_t) {
    return std::make_shared<Group>(physical);
  });
  for (int layer = 0; layer < 3; ++layer)
    for (size_t group = 0; group < 2; ++group)
      catalog->adopt(layer, group, std::make_shared<Group>(physical));
  catalog->start();
  auto deficit = [&] {
    const uint64_t available = (12 + 6 - physical->load()) * 1024;
    return luce::deepseek4::mtp_materialization_deficit(available, 4096, 8192, 4096);
  };
  assert(deficit() == 4096);
  auto held = catalog->acquire_groups({{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 0}});
  const auto leased = catalog->reclaim_for_materialization(deficit(), std::chrono::seconds(1));
  assert(leased.outcome == Outcome::insufficient && leased.reclaimed == 0);
  assert(*physical == 6 && deficit() == 4096);
  held.clear();
  const auto minimum = catalog->reclaim_for_materialization(5120, std::chrono::seconds(1));
  assert(minimum.outcome == Outcome::insufficient && minimum.minimum == 2048);
  assert(*physical == 6);
  const auto retired = catalog->reclaim_for_materialization(deficit(), std::chrono::seconds(1));
  assert(retired.outcome == Outcome::completed && retired.reclaimed == 4096);
  assert(retired.minimum == 2048 && *physical == 2 && deficit() == 0);
  const auto guard = catalog->reclaim_for_materialization(1, std::chrono::seconds(1));
  assert(guard.outcome == Outcome::insufficient && *physical == 2);
  // The request-specific runnable floor does not suppress actual kernel/host
  // pressure reclamation. That existing path can still unload more groups.
  catalog->request_severe_reclaim(1024);
  catalog->grant_reclaim_after_drain();
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (*physical == 2 && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  assert(*physical == 1);
  catalog->shutdown();
  catalog.reset();
  assert(*physical == 0);
}

static void independent_accounting_lifetime() {
  using luce::common::BaselineGrowthAdmission;
  struct Owner {
    std::shared_ptr<BaselineGrowthAdmission> accounting = std::make_shared<BaselineGrowthAdmission>();
    std::thread::id *destruction_thread;
    ~Owner() { *destruction_thread = std::this_thread::get_id(); }
  };
  std::thread::id destruction_thread;
  auto owner = std::make_shared<Owner>();
  owner->destruction_thread = &destruction_thread;
  const std::weak_ptr<Owner> weak_owner = owner;
  const auto accounting = owner->accounting;
  std::promise<void> entered, finish;
  auto permit = finish.get_future();
  auto probe = std::async(std::launch::async, [accounting, &entered, &permit] {
    entered.set_value();
    permit.wait();
    return accounting->unallocated_workspace();
  });
  entered.get_future().wait();
  owner.reset();
  assert(weak_owner.expired());
  assert(destruction_thread == std::this_thread::get_id());
  finish.set_value();
  assert(probe.get() == (16ull << 30));
}
static void cold_transition_reservation() {
  using namespace luce::common;
  const uint64_t quota=cold_pair_transition_reserve(18,7,3);
  assert(quota==35); // First output remains while source/output/scratch prepare its sibling.
  const auto admitted=admit_baseline_execution_startup(165,10+quota,100,20,20,20);
  assert(!admitted.baseline.partial&&admitted.baseline.resident_limit==100);
  assert(admit_baseline_execution_startup(164,10+quota,100,20,20,20).baseline.partial);
  bool overflow=false;
  try{(void)cold_pair_transition_reserve(UINT64_MAX,1,1);}catch(const std::overflow_error &){overflow=true;}
  assert(overflow);
  ColdTransitionAdmission permission;permission.configure(quota);
  permission.observe(1,true,true,1000,0,0,0);
  assert(permission.allowed()&&permission.payload_limit(1000)==quota&&permission.total_ceiling()==1035);
  // Neither requested reclaim nor a source/scratch temporary increases the
  // permission. Failed physical release leaves canonical ledger unchanged.
  permission.observe(1,true,false,1000,35,7,0);
  assert(permission.payload_limit(1000)==35);
  permission.observe(2,true,false,1000,35,7,0);
  assert(permission.total_ceiling()==1035&&permission.payload_limit(1000)==35);
  // A quiet->paused episode while the first sibling still coexists with its
  // original must subtract that materialized part of the reserved quota.
  permission.observe(2,true,true,1000,7,7,0);
  assert(permission.total_ceiling()==1035&&permission.payload_limit(1000)==35);
  // Only the post-destructor canonical charge falling by100 transfers credit.
  permission.observe(2,true,true,900,14,14,100);
  assert(permission.payload_limit(900)==135);
  permission.observe(2,true,true,900,14,14,100);
  assert(permission.payload_limit(900)==135); // Credit does not accumulate per poll.
  permission.observe(3,true,false,900,49,14,100);
  assert(permission.total_ceiling()==1035); // Source/scratch cannot ratchet a new episode.
  permission.observe(3,true,true,900,14,14,100);
  assert(permission.total_ceiling()==949&&permission.payload_limit(900)==49);
  permission.observe(3,false,false,900,49,14,100); // Severe/unavailable pressure cancels immediately.
  assert(!permission.allowed()&&permission.payload_limit(900)==0);
  permission.observe(4,true,false,900,49,14,100);
  assert(permission.allowed()&&permission.total_ceiling()==949);
  permission.observe(4,true,true,900,14,14,100);
  assert(permission.total_ceiling()==949); // No quota/reclaim double count across episodes.
  BaselineGrowthAdmission accounting;
  accounting.future_mtp=11;accounting.future_optional=13;accounting.future_transition=quota;
  assert(accounting.future_reserve()==59);
  accounting.finish_owner_reservation(true,false);assert(accounting.future_reserve()==46);
  accounting.finish_owner_reservation(false,false);assert(accounting.future_reserve()==quota);
}
static void workspace_forecast_ledger() {
  using namespace luce::common;
  BaselineGrowthAdmission ledger;
  ledger.future_mtp=11;ledger.future_optional=13;ledger.future_transition=17;
  const uint64_t limit=BaselineGrowthAdmission::workspace_forecast_max_bytes;
  const auto tranche=BaselineGrowthAdmission::workspace_forecast_tranche_capacity;
  assert(tranche(100,99)==100 && tranche(100,100)==100);
  assert(tranche(100,101)==101 && tranche(100,100+limit)==100+limit);
  const uint64_t final=100+2*limit+7;
  uint64_t capacity=100;
  auto tranche_pool=PinnedOwnerPool::create(1u<<20);
  auto tranche_bank=MandatoryWorkspaceBank::create_pinned(tranche_pool,capacity);
  for(int part=0;part<3;++part) {
    const auto next=tranche(capacity,final);
    ledger.future_workspace=next-capacity;
    assert(ledger.future_workspace<=limit);
    assert(!ledger.workspace_forecast_funded(capacity,next,1));
    assert(tranche_bank->snapshot().capacity==capacity);
    assert(ledger.workspace_forecast_funded(capacity,next,0));
    assert(tranche_bank->resize_after_admission(next,ledger.future_workspace));
    if(part<2)assert(next<final); // No complete shape fits an unfinished tranche.
    capacity=tranche_bank->snapshot().capacity;ledger.future_workspace=0;
  }
  assert(capacity==final);
  assert(tranche(UINT64_MAX-3,UINT64_MAX)==UINT64_MAX);
  assert(tranche(0,UINT64_MAX)==limit);
  ledger.future_workspace=200;
  assert(ledger.future_reserve()==241);
  assert(ledger.workspace_forecast_reclaim(500,200)==200);
  assert(ledger.workspace_forecast_reclaim(100,200)==100);
  assert(ledger.workspace_forecast_reclaim(500,UINT64_MAX)==0);
  assert(ledger.workspace_forecast_reclaim(500,0)==0);
  // Pending demotions and retained graph owners leave the same physical
  // deficit: neither logical queue progress nor repeated polls can fund it.
  for(int poll=0;poll<100;++poll)
    assert(!ledger.workspace_forecast_funded(1000,1200,200));
  assert(!ledger.workspace_forecast_funded(1000,1200,1));
  assert(ledger.workspace_forecast_funded(1000,1200,0));
  assert(!ledger.workspace_forecast_funded(1000,1201,0));
  assert(!ledger.workspace_forecast_funded(1000,999,0));
  // A superseded request cannot spend its previous target's reservation.
  ledger.future_workspace=300;
  assert(!ledger.workspace_forecast_funded(1000,1200,0));
  assert(ledger.workspace_forecast_funded(1000,1300,0));
  auto pool=PinnedOwnerPool::create(1u<<20);
  auto bank=MandatoryWorkspaceBank::create_pinned(pool,1000);
  ledger.bind_bank(bank);
  // Transfer increases the bank before clearing the independent promise.
  // Thus the aggregate reservation never drops below the funded target.
  assert(bank->resize_after_admission(1300,300));
  assert(bank->snapshot().capacity+ledger.future_reserve()>=1341);
  ledger.future_workspace=0;
  assert(bank->snapshot().capacity+ledger.future_reserve()==1341);
  ledger.future_workspace=23;
  ledger.finish_owner_reservation(true,false);
  assert(ledger.future_workspace==23 && ledger.future_mtp==11 && ledger.future_transition==17);
  ledger.future_workspace=0;
  // Forecast cancellation changes no bank geometry and grants no fake credit.
  ledger.future_workspace=400;ledger.future_workspace=0;
  assert(bank->snapshot().capacity==1300 && ledger.future_reserve()==28);
  ledger.future_workspace=UINT64_MAX;
  assert(ledger.future_reserve()==UINT64_MAX);
}
int main() {
  workspace_forecast_ledger();
  cold_transition_reservation();
  independent_accounting_lifetime();
  mtp_materialization_handoff();
  catalog_lifecycle();
  catalog_host_recovery();
  using namespace luce::common;
  constexpr uint64_t GiB = 1ull << 30, mandatory = 40 * GiB, full = 140 * GiB, layer = 4 * GiB;
  // A larger preferred cache must not force experts to disk when the actual
  // working floor and complete baseline fit alongside the unchanged host guard.
  auto fit = admit_baseline_execution_startup(192 * GiB, mandatory, full, layer,
                                             10 * GiB, 16 * GiB);
  assert(fit.execution_capacity == 12 * GiB && !fit.baseline.partial);
  assert(fit.baseline.resident_limit == full);
  auto spacious = admit_baseline_execution_startup(200 * GiB, mandatory, full, layer,
                                                  10 * GiB, 16 * GiB);
  assert(spacious.execution_capacity == 16 * GiB && !spacious.baseline.partial);
  auto tight = admit_baseline_execution_startup(120 * GiB, mandatory, full, layer,
                                               10 * GiB, 16 * GiB);
  assert(tight.execution_capacity == 10 * GiB && tight.baseline.partial);
  assert(tight.baseline.resident_limit == 70 * GiB);
  // Exhaust the boundary budgets with small exact values. Fixed mandatory
  // owners never fund a cache or expert allocation, including partial fallback.
  for (uint64_t available = 0; available <= 40; ++available) {
    bool rejected = false;
    try {
      const auto plan = admit_baseline_execution_startup(available, 7, 20, 3, 5, 10);
      assert(available >= 15);
      assert(plan.execution_capacity >= 5 && plan.execution_capacity <= 10);
      assert(plan.baseline.resident_limit >= 3 && plan.baseline.resident_limit <= 20);
      assert(7 + plan.execution_capacity + plan.baseline.resident_limit <= available);
      assert(plan.baseline.partial == (plan.baseline.resident_limit < 20));
      if (plan.baseline.partial)
        assert(plan.execution_capacity == 5);
      if (available >= 32)
        assert(!plan.baseline.partial);
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    assert(rejected == (available < 15));
  }
  const auto huge = admit_baseline_execution_startup(UINT64_MAX, UINT64_MAX - 10,
                                                     6, 1, 2, UINT64_MAX);
  assert(huge.execution_capacity == 4 && huge.baseline.resident_limit == 6);
  for (const auto args : {std::array<uint64_t, 6>{100, 1, 20, 3, 6, 5},
                          {100, 1, 20, 21, 5, 10},
                          {UINT64_MAX, UINT64_MAX - 1, 2, 1, 2, 2}}) {
    bool failed = false;
    try {
      (void)admit_baseline_execution_startup(args[0], args[1], args[2], args[3], args[4],
                                             args[5]);
    } catch (const std::runtime_error &) {
      failed = true;
    }
    assert(failed);
  }
  auto all = admit_baseline_startup(192 * GiB, mandatory, full, layer);
  assert(!all.partial && all.resident_limit == full);
  auto partial = admit_baseline_startup(120 * GiB, mandatory, full, layer);
  assert(partial.partial && partial.resident_limit == 80 * GiB);
  assert(partial.resident_limit + mandatory == 120 * GiB);
  for (auto available : std::array<uint64_t, 3>{39 * GiB, 40 * GiB, 43 * GiB}) {
    bool failed = false;
    try {
      admit_baseline_startup(available, mandatory, full, layer);
    } catch (...) {
      failed = true;
    }
    assert(failed);
  }
  // Synthetic same-policy demand lifecycle: two resident groups, missing third.
  // The requested resident and live GPU lease cannot be victims. Once that
  // lease retires, replacement occurs within the original admitted footprint.
  std::array<BaselineVictim, 3> entries{
      {{0, 1, 2, true, false, true}, {1, 10, 3, true, true, false}, {2, 0, 0, false, true, false}}};
  assert(!baseline_victim_eligible(entries[0]) && !baseline_victim_eligible(entries[1]) &&
         !baseline_victim_eligible(entries[2]));
  entries[0].leased = false;
  assert(baseline_victim_eligible(entries[0]));
  std::pmr::monotonic_buffer_resource memory;
  ExpertDemandQueue q(&memory);
  q.initialize(entries.size());
  q.request(2);
  assert(q.next([&](size_t i) { return !entries[i].resident; }) == 2);
  size_t bytes = 2 * layer, limit = 2 * layer;
  entries[0].resident = false;
  bytes -= layer;
  entries[2].resident = true;
  bytes += layer;
  assert(bytes == limit);
  q.release(2);
  assert(q.next([&](size_t i) { return !entries[i].resident; }) == entries.size());
  BaselineVictim cold{0, 1, 2, true, false, false}, hot{1, 2, 1, true, false, false};
  assert(baseline_victim_before(cold, hot));
  std::cout << "PASS mandatory guards, partial compact coverage and lease-safe bounded demand "
               "replacement policy\n";
}
