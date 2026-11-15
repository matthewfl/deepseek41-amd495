// Physical baseline ownership/control. The inference owner pauses admission and
// grants a drain only AFTER all previously submitted GPU work completes. This
// worker never runs on the inference thread. Missing startup/pressure groups load
// on demand, with invocation leases protecting every submitted GPU reader.
#pragma once
#include "pinned_owner_pool.h"
#include "pinned_shared_owner.h"
#include "expert_demand_queue.h"
#include "baseline_residency_policy.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <vector>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <map>
#include <optional>
#include <thread>
#include <type_traits>
namespace luce::common {
template<class GroupType>
class BaselineCatalog
    : public std::enable_shared_from_this<BaselineCatalog<GroupType>> {
public:
  using Group = GroupType;
  using Loader = std::function<std::shared_ptr<Group>(int, size_t)>;
  enum class Reason {
    ready,
    pressure_drain,
    pressure_reclaimed,
    reloading,
    source_failure,
    metadata_failure,
    stopped
  };
  struct Status {
    bool ready = false;
    Reason reason = Reason::stopped;
    size_t missing_groups = 0, total_groups = 0;
    uint64_t generation = 0, reclaimed_bytes = 0, reloaded_bytes = 0;
    // Counts invocations that actually wait for missing groups, including
    // cancelled waits. Loaded counters classify work selected by demand;
    // background loads already in flight can satisfy a wait without these.
    uint64_t demand_wait_count = 0, demand_wait_ns = 0;
    uint64_t demand_loaded_groups = 0, demand_loaded_bytes = 0;
    size_t resident_bytes = 0, covered_groups = 0;
    size_t replacement_pending_bytes = 0, pending_replacement_tokens = 0;
    uint64_t replacement_reclaimed_bytes = 0, retired_replacement_tokens = 0;
  };

private:
  struct Entry {
    int layer;
    size_t group;
    double frequency = 0;
    uint64_t last = 0;
    std::shared_ptr<Group> owner;
    size_t bytes = 0;
    // Complete, ready descriptor coverage for this group. The original stays
    // owned here only until invocation leases have drained on the worker.
    std::shared_ptr<const void> replacement;
  };
  std::shared_ptr<PinnedOwnerPool> pool_;
  std::pmr::vector<Entry> entries_;
  std::pmr::vector<std::shared_ptr<const void>> retired_replacements_;
  std::pmr::map<std::pair<int, size_t>, size_t> index_;
  Loader loader_;
  ExpertDemandQueue demands_;
  mutable std::mutex mutex_;
  std::mutex demand_gate_;
  size_t resident_limit_ = SIZE_MAX, resident_bytes_ = 0, total_bytes_ = 0;
  uint64_t demand_epoch_ = 0;
  std::function<uint64_t()> growth_probe_;
  std::mutex shutdown_mutex_;
  bool shutdown_done_ = false;
  std::condition_variable wake_;
  std::thread worker_;
  Status status_;
  std::atomic<bool> missing_{false};
  size_t requested_ = 0, requested_floor_ = 0;
  bool drained_ = false, recovery_ = false, stop_ = false, fatal_ = false;
  size_t next_demand_locked() const {
    return demands_.next([&](size_t i) { return !entries_[i].owner && !entries_[i].replacement; });
  }
  bool replacement_retirement_pending_locked() const {
    return !retired_replacements_.empty() ||
        std::any_of(entries_.begin(), entries_.end(), [](const auto &entry) {
          return entry.replacement && entry.owner;
        });
  }
  template<class T> static auto mark_covered_original(T &group, int)
      -> decltype(group.retire_covered_original(), void()) {
    group.retire_covered_original();
  }
  template<class T> static void mark_covered_original(T &, long) {}
  // Polling is bounded; leases may disappear without a catalog callback.
  // Retain the final catalog reference until the worker can release it, so
  // dropping an invocation proof never tears down physical payloads inline.
  void retire_replaced_owners() {
    for (size_t i = 0; i < entries_.size(); ++i) {
      std::shared_ptr<Group> original;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        auto &entry = entries_[i];
        if (stop_ || fatal_) return;
        if (entry.replacement && entry.owner && entry.owner.use_count() == 1)
          original = std::move(entry.owner);
      }
      if (!original) continue;
      // Coverage is monotone: every future demand uses the replacement token,
      // and use_count==1 above proves all original GPU readers have drained.
      // Reusable pressure evictions deliberately retain their VA contract.
      mark_covered_original(*original, 0);
      const size_t bytes = original->charged_bytes();
      auto health = original->health_probe();
      original.reset(); // Physical retirement belongs to this worker only.
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!health->load()) {
          // A failed driver unmap/free is not transferable physical headroom.
          // Keep its ledger charge and fail closed even though the owner died.
          fatal_ = true;
          status_.ready = false;
          status_.reason = Reason::source_failure;
        } else {
          resident_bytes_ -= bytes;
          status_.replacement_pending_bytes -= bytes;
          status_.replacement_reclaimed_bytes += bytes;
          ++status_.generation;
        }
        wake_.notify_all();
      }
    }
    size_t token_limit = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      token_limit = retired_replacements_.size();
    }
    // New publications may append concurrently. Bound each pass to its initial
    // queue length so retirement cannot starve a pending canonical load.
    for (size_t visited = 0, i = 0; visited < token_limit; ++visited) {
      std::shared_ptr<const void> retired;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_ || fatal_ || i >= retired_replacements_.size()) break;
        if (retired_replacements_[i].use_count() != 1) { ++i; continue; }
        retired = std::move(retired_replacements_[i]);
        if (i + 1 != retired_replacements_.size())
          retired_replacements_[i] = std::move(retired_replacements_.back());
        retired_replacements_.pop_back();
      }
      retired.reset(); // Superseded tiers also retire off the foreground.
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++status_.retired_replacement_tokens;
        wake_.notify_all();
      }
    }
  }
  void run() {
    for (;;) {
      size_t target = 0, resident_floor = 0;
      bool reclaim = false;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto work = [&] {
          return stop_ || fatal_ || (requested_ && drained_) ||
                 (recovery_ && status_.missing_groups) ||
                 next_demand_locked() != entries_.size() ||
                 replacement_retirement_pending_locked();
        };
        // Coverage publication wakes promptly. Retained invocation leases
        // require a timed retry rather than a busy loop on pending work.
        if (replacement_retirement_pending_locked())
          wake_.wait_for(lock, std::chrono::milliseconds(25), [&] {
            return stop_ || fatal_ || (requested_ && drained_) ||
                (recovery_ && status_.missing_groups) ||
                next_demand_locked() != entries_.size();
          });
        else wake_.wait(lock, work);
        if (stop_ || fatal_)
          return;
        reclaim = requested_ && drained_;
        target = requested_;
        resident_floor = requested_floor_;
        requested_ = 0;
        requested_floor_ = 0;
      }
      retire_replaced_owners();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_ || fatal_) return;
      }
      if (reclaim) {
        std::pmr::vector<size_t> order(pool_->resource());
        {
          std::lock_guard<std::mutex> lock(mutex_);
          for (size_t i = 0; i < entries_.size(); i++)
            if (entries_[i].owner && !entries_[i].replacement)
              order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
          return entries_[a].frequency < entries_[b].frequency ||
                 (entries_[a].frequency == entries_[b].frequency &&
                  entries_[a].last < entries_[b].last);
        });
        size_t selected = 0;
        for (size_t i : order) {
          std::shared_ptr<Group> owner;
          {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_)
              return;
            if (!entries_[i].owner || entries_[i].replacement || demands_.requested(i) ||
                entries_[i].owner.use_count() != 1 ||
                entries_[i].bytes > resident_bytes_ - std::min(resident_bytes_, resident_floor))
              continue;
            owner = std::move(entries_[i].owner);
            ++status_.missing_groups;
            missing_.store(true, std::memory_order_release);
            status_.ready = false;
          }
          const size_t bytes = owner->charged_bytes();
          {std::lock_guard<std::mutex> lock(mutex_);resident_bytes_-=bytes;}
          auto health = owner->health_probe();
          owner.reset(); // HIP frees outside lock, on worker only.
          {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!health->load()) {
              fatal_ = true;
              status_.reason = Reason::source_failure;
              recovery_ = false;
              return;
            }
            status_.reclaimed_bytes += bytes;
            ++status_.generation;
          }
          selected += bytes;
          if (selected >= target)
            break;
        }
        {
          std::lock_guard<std::mutex> lock(mutex_);
          drained_ = false;
          status_.reason = Reason::pressure_reclaimed;
          wake_.notify_all();
        }
      }
      for (;;) {
        size_t i = 0;
        int layer = 0;
        size_t group = 0;
        bool demanded_load = false;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (stop_)
            return;
          i = next_demand_locked();
          demanded_load = i != entries_.size();
          if (i == entries_.size() && recovery_) {
            i = 0;
            while (i < entries_.size() &&
                   (entries_[i].owner || entries_[i].replacement ||
                    entries_[i].bytes > resident_limit_ - resident_bytes_))
              ++i;
            if (i == entries_.size())
              recovery_ = false;
          }
          if (i == entries_.size())
            break;
          layer = entries_[i].layer;
          group = entries_[i].group;
          status_.reason = Reason::reloading;
        }
        // Only the catalog worker replaces physical groups. Invocation leases
        // and pending demands protect users; never unmap a live GPU reader.
        bool room = false;
        bool postpone = false;
        while (!room) {
          // A demanded load can wait here while publication supersedes a
          // different group's last physical original. Service those retirements
          // too; excluding covered groups as pressure victims must not strand
          // the room that their drained original can now release.
          retire_replaced_owners();
          const uint64_t physical_headroom = growth_probe_ ? growth_probe_() : UINT64_MAX;
          std::shared_ptr<Group> retired;
          {
            std::unique_lock<std::mutex> lock(mutex_);
            if (stop_ || fatal_)
              return;
            if (entries_[i].replacement) { postpone = true; break; }
            const uint64_t growth =
                std::min<uint64_t>(physical_headroom, resident_limit_ - resident_bytes_);
            room = entries_[i].bytes <= growth;
            if (room)
              break;
            if (!demands_.requested(i)) {
              recovery_ = false;
              postpone = true;
              break;
            }
            size_t victim = entries_.size();
            BaselineVictim best;
            for (size_t j = 0; j < entries_.size(); ++j) {
              const auto &e = entries_[j];
              BaselineVictim candidate{j,
                                       e.frequency,
                                       e.last,
                                       bool(e.owner) && !e.replacement,
                                       demands_.requested(j),
                                       e.owner && e.owner.use_count() != 1};
              if (baseline_victim_eligible(candidate) &&
                  (victim == entries_.size() || baseline_victim_before(candidate, best))) {
                victim = j;
                best = candidate;
              }
            }
            if (victim == entries_.size()) {
              wake_.wait_for(lock, std::chrono::milliseconds(25));
              continue;
            }
            retired = std::move(entries_[victim].owner);
            resident_bytes_ -= retired->charged_bytes();
            status_.reclaimed_bytes += retired->charged_bytes();
            ++status_.missing_groups;
            missing_.store(true, std::memory_order_release);
            status_.ready = false;
          }
          auto health = retired->health_probe();
          retired.reset();
          if (!health->load()) {
            std::lock_guard<std::mutex> lock(mutex_);
            fatal_ = true;
            status_.reason = Reason::source_failure;
            wake_.notify_all();
            return;
          }
        }
        if (postpone)
          break;
        std::shared_ptr<Group> owner;
        try {
          owner = loader_(layer, group);
          if (!owner || !owner->resident() || owner->charged_bytes() != entries_[i].bytes)
            throw std::runtime_error("baseline reload not resident");
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex_);
          // A ready replacement can supersede an already-running source
          // load; its failure no longer removes execution coverage.
          if (entries_[i].replacement) { wake_.notify_all(); continue; }
          status_.reason = Reason::source_failure;
          recovery_ = false;
          fatal_ = true;
          wake_.notify_all();
          break;
        }
        {
          std::lock_guard<std::mutex> lock(mutex_);
          resident_bytes_ += owner->charged_bytes();
          entries_[i].owner = std::move(owner);
          if (!entries_[i].replacement) --status_.missing_groups;
          else status_.replacement_pending_bytes += entries_[i].owner->charged_bytes();
          missing_.store(status_.missing_groups != 0, std::memory_order_release);
          status_.reloaded_bytes += entries_[i].owner->charged_bytes();
          if (demanded_load) {
            ++status_.demand_loaded_groups;
            status_.demand_loaded_bytes += entries_[i].owner->charged_bytes();
          }
          ++status_.generation;
          wake_.notify_all();
        }
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!status_.missing_groups && !requested_) {
          status_.ready = true;
          status_.reason = Reason::ready;
        }
      }
    }
  }

public:
  static std::shared_ptr<BaselineCatalog>
  create_pinned(std::shared_ptr<PinnedOwnerPool> pool, Loader loader) {
    if (!pool)
      throw std::invalid_argument("baseline catalog requires pinned pool");
    auto *r = pool->resource();
    void *memory =
        r->allocate(sizeof(BaselineCatalog), alignof(BaselineCatalog));
    BaselineCatalog *object = nullptr;
    try {
      object = new (memory) BaselineCatalog(pool, std::move(loader));
    } catch (...) {
      r->deallocate(memory, sizeof(BaselineCatalog),
                    alignof(BaselineCatalog));
      throw;
    }
    return std::shared_ptr<BaselineCatalog>(
        object, [pool](BaselineCatalog *p) {
          p->~BaselineCatalog();
          pool->resource()->deallocate(p, sizeof(BaselineCatalog),
                                       alignof(BaselineCatalog));
        });
  }
  // Construct before serving. The supplied bounded pool is admitted/locked
  // separately from physical baseline and hot weight budgets. No heap fallback.
  BaselineCatalog(std::shared_ptr<PinnedOwnerPool> pool, Loader loader)
      : pool_(std::move(pool)),
        entries_(pool_ ? pool_->resource() : std::pmr::null_memory_resource()),
        retired_replacements_(pool_ ? pool_->resource() : std::pmr::null_memory_resource()),
        index_(pool_ ? pool_->resource() : std::pmr::null_memory_resource()),
        loader_(std::move(loader)), demands_(pool_ ? pool_->resource() : std::pmr::null_memory_resource()) {
    if (!pool_ || !loader_)
      throw std::invalid_argument(
          "baseline catalog requires pinned pool and loader");
  }
  ~BaselineCatalog() { shutdown(); }
  // Control-thread only, after model foreground admission is stopped and GPU
  // work drained. Idempotent even while external observers retain the catalog.
  // Release payloads/FD/staging now rather than waiting for its final observer.
  void shutdown() {
    std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex_);
    if (shutdown_done_)
      return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      status_.ready = false;
      status_.reason = Reason::stopped;
    }
    wake_.notify_all();
    if (worker_.joinable())
      worker_.join();
    std::pmr::vector<Entry> retired(pool_->resource());
    std::pmr::vector<std::shared_ptr<const void>> replacements(pool_->resource());
    Loader loader;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      retired.swap(entries_);
      replacements.swap(retired_replacements_);
      index_.clear();
      loader = std::move(loader_);
      status_.missing_groups = status_.total_groups;
    }
    // Local destructors may unregister/unmap/free HIP storage. No catalog
    // mutex is held and no worker can still enter the loader.
    shutdown_done_ = true;
  }
  // Probe is installed once before execution ownership starts. It returns
  // spendable NEW physical bytes after current host/cgroup/execution guards.
  void set_growth_probe(std::function<uint64_t()> probe) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (growth_probe_)
      throw std::logic_error("baseline growth probe already bound");
    growth_probe_ = std::move(probe);
  }
  void recover_with_headroom(uint64_t headroom) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || fatal_ || headroom == UINT64_MAX)
      return;
    constexpr uint64_t runway = 1ull << 30;
    const uint64_t growth = std::min(runway, headroom);
    const size_t target =
        resident_bytes_ + size_t(std::min<uint64_t>(growth, total_bytes_ - resident_bytes_));
    resident_limit_ = std::max(resident_limit_, target);
    recovery_ = resident_limit_ > resident_bytes_ && status_.missing_groups;
    wake_.notify_all();
  }
  void set_resident_limit(size_t bytes) {
    if (worker_.joinable() || !bytes || bytes < resident_bytes_)
      throw std::invalid_argument("baseline resident limit");
    resident_limit_ = bytes;
  }
  // Missing groups retain canonical source geometry and load on demand.
  void adopt_missing(int layer, size_t group, size_t bytes) {
    if (stop_ || worker_.joinable() || !bytes || bytes > resident_limit_ ||
        index_.count({layer, group}))
      throw std::invalid_argument("invalid missing baseline adoption");
    const size_t i = entries_.size();
    entries_.push_back({layer, group, 0, 0, {}, bytes});
    try {
      index_.emplace(std::make_pair(layer, group), i);
      total_bytes_ += bytes;
    } catch (...) {
      entries_.pop_back();
      throw;
    }
  }
  // Startup-only adoption; ownership remains bounded by the admitted limit.
  void adopt(int layer, size_t group, std::shared_ptr<Group> owner) {
    if (stop_ || worker_.joinable() || !owner || !owner->resident())
      throw std::invalid_argument("invalid baseline adoption");
    if (index_.count({layer, group}))
      throw std::invalid_argument("duplicate baseline group");
    const size_t i = entries_.size();
    const size_t bytes = owner->charged_bytes();
    if (bytes > resident_limit_ - resident_bytes_)
      throw std::invalid_argument("baseline startup exceeds admitted capacity");
    entries_.push_back({layer, group, 0, 0, std::move(owner), bytes});
    try {
      index_.emplace(std::make_pair(layer, group), i);
      resident_bytes_ += bytes;
      total_bytes_ += bytes;
    } catch (...) {
      entries_.pop_back();
      throw;
    }
  }
  void start() {
    if (stop_ || worker_.joinable() || entries_.empty())
      throw std::invalid_argument("baseline catalog startup");
    // Reserve a bounded superseded-token queue before publication can begin.
    // Two full roster updates may wait on old invocation leases without any
    // allocation on the descriptor-publication path.
    retired_replacements_.reserve(entries_.size() * 2);
    demands_.initialize(entries_.size());
    status_.total_groups = entries_.size();
    status_.missing_groups = 0;
    for (const auto &e : entries_)
      if (!e.owner && !e.replacement)
        ++status_.missing_groups;
    missing_.store(status_.missing_groups != 0, std::memory_order_release);
    status_.ready = !status_.missing_groups;
    status_.reason = status_.ready ? Reason::ready : Reason::pressure_reclaimed;
    worker_ = std::thread([this] {
      try {
        run();
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        fatal_ = true;
        status_.ready = false;
        status_.reason = Reason::metadata_failure;
        wake_.notify_all();
      }
    });
  }
  // Proof only: no loading, waiting, drain grant or residency-policy mutation.
  // Keep this object alive through GPU completion. The caller callbacks must
  // be nonblocking and must not reenter the catalog. Allocation is charged to
  // the existing locked metadata pool, including the shared control block.
  struct ResidentSnapshot {
    uint64_t generation = 0;
    size_t resident_bytes = 0;
    std::pmr::vector<std::shared_ptr<Group>> groups;
    std::pmr::vector<std::shared_ptr<const void>> replacements;
    explicit ResidentSnapshot(std::pmr::memory_resource *memory)
        : groups(memory), replacements(memory) {}
    size_t metadata_payload_bytes() const noexcept {
      return sizeof(*this) + groups.capacity() * sizeof(std::shared_ptr<Group>) +
          replacements.capacity() * sizeof(std::shared_ptr<const void>);
    }
  };
  std::shared_ptr<const ResidentSnapshot> try_resident_snapshot(
      const std::function<bool()> &cancelled = {},
      const std::function<bool(int,size_t)> &accepts_group = {}) const noexcept {
    try {
      if (cancelled && cancelled()) return {};
      std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
      if (!lock || stop_ || fatal_ || requested_ || drained_ || !worker_.joinable() ||
          !status_.ready || status_.reason != Reason::ready || status_.missing_groups ||
          entries_.empty()) return {};
      auto result = pinned_shared_owner<ResidentSnapshot>(pool_, pool_->resource());
      result->groups.reserve(entries_.size() - status_.covered_groups);
      result->replacements.reserve(status_.covered_groups);
      for (const auto &entry : entries_) {
        if ((cancelled && cancelled()) ||
            (accepts_group && !accepts_group(entry.layer,entry.group))) return {};
        if (entry.replacement) result->replacements.emplace_back(entry.replacement);
        else {
          if (!entry.owner || !entry.owner->resident()) return {};
          result->groups.emplace_back(entry.owner);
        }
      }
      if (cancelled && cancelled()) return {};
      result->generation = status_.generation;
      result->resident_bytes = resident_bytes_;
      return result;
    } catch (...) { return {}; } // Optional proof failure always falls back eagerly.
  }
  bool ready() const { return poll_status().ready; }
  bool has_missing_groups() const noexcept { return missing_.load(std::memory_order_acquire); }
  std::shared_ptr<void> snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_.ready ? this->shared_from_this() : std::shared_ptr<void>{};
  }
  Status poll_status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto result = status_;
    result.resident_bytes = resident_bytes_;
    result.pending_replacement_tokens = retired_replacements_.size();
    return result;
  }
  // Publication proof: the caller has fenced/ordered ready descriptor updates
  // for EVERY expert in this group and the token retains their current payload
  // owners. False means bounded retirement space is busy: retain the new owners
  // and retry; the previous catalog coverage remains intact. No allocation or
  // physical destruction occurs here.
  bool set_group_replacement(int layer, size_t group, std::shared_ptr<const void> ready_coverage) {
    if (!ready_coverage) throw std::invalid_argument("empty baseline replacement coverage");
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || fatal_ || !worker_.joinable())
      throw std::logic_error("baseline replacement catalog is not serving");
    const auto it = index_.find({layer, group});
    if (it == index_.end()) throw std::out_of_range("unknown baseline replacement group");
    auto &entry = entries_[it->second];
    const auto same_owner = [](const auto &a, const auto &b) {
      return !a.owner_before(b) && !b.owner_before(a);
    };
    if (entry.replacement && same_owner(entry.replacement, ready_coverage)) return true;
    // A token may cover several groups. Retain its control block once in the
    // retirement queue; duplicate queue references would pin each other forever.
    const bool already_retired = entry.replacement &&
        std::any_of(retired_replacements_.begin(), retired_replacements_.end(),
            [&](const auto &token) { return same_owner(token, entry.replacement); });
    if (entry.replacement && !already_retired &&
        retired_replacements_.size() == retired_replacements_.capacity()) return false;
    if (entry.replacement) {
      if (!already_retired) retired_replacements_.push_back(std::move(entry.replacement));
      else entry.replacement.reset(); // The queue still owns the old payload.
    } else {
      ++status_.covered_groups;
      if (entry.owner) status_.replacement_pending_bytes += entry.bytes;
      else --status_.missing_groups;
    }
    entry.replacement = std::move(ready_coverage);
    ++status_.generation;
    missing_.store(status_.missing_groups != 0, std::memory_order_release);
    if (!status_.missing_groups && !requested_ && !drained_) {
      status_.ready = true;
      status_.reason = Reason::ready;
    }
    wake_.notify_all();
    return true;
  }
  std::shared_ptr<Group> group_lease(int layer, size_t group) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_)
      return {};
    const auto it = index_.find({layer, group});
    return it == index_.end() || entries_[it->second].replacement
        ? std::shared_ptr<Group>{} : entries_[it->second].owner;
  }
  // Exceptional route-miss path only. Normal resident kernels never call this.
  // Loading stays on the catalog worker even when quiet recovery is paused.
  // Returned leases must outlive all GPU reads (retain through stream/event
  // completion); their shared ownership also prevents pressure eviction.
  // The caller must NOT hold a GPU drain gate while waiting for pressure_drain.
private:
  template<bool Coverage>
  auto acquire_group_owners(const std::vector<std::pair<int, size_t>> &groups,
      const std::function<bool()> &cancelled)
      -> std::vector<std::conditional_t<Coverage, std::shared_ptr<const void>, std::shared_ptr<Group>>> {
    if (groups.empty() || groups.size() > 4096)
      throw std::invalid_argument("invalid bounded expert demand");
    std::unique_lock<std::mutex> demand_gate(demand_gate_);
    std::vector<size_t> indices;
    indices.reserve(groups.size());
    std::vector<std::conditional_t<Coverage, std::shared_ptr<const void>, std::shared_ptr<Group>>>
        result(groups.size());
    std::unique_lock<std::mutex> lock(mutex_);
    if (!worker_.joinable() || stop_)
      throw std::runtime_error("expert catalog is not serving");
    for (const auto &group : groups) {
      const auto it = index_.find(group);
      if (it == index_.end())
        throw std::out_of_range("unknown expert group demand");
      if (!Coverage && entries_[it->second].replacement)
        throw std::logic_error("canonical baseline demand is covered by replacement");
      indices.push_back(it->second);
    }
    size_t working_set = 0;
    for (size_t j = 0; j < indices.size(); ++j)
      if (std::find(indices.begin(), indices.begin() + j, indices[j]) == indices.begin() + j) {
        const size_t bytes = entries_[indices[j]].replacement ? 0 : entries_[indices[j]].bytes;
        if (bytes > resident_limit_ - working_set)
          throw std::runtime_error(
              "expert invocation working set exceeds admitted baseline capacity");
        working_set += bytes;
      }
    size_t admitted = 0;
    bool waited = false;
    std::chrono::steady_clock::time_point wait_started;
    const auto finish_wait = [&] {
      if (waited) {
        status_.demand_wait_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - wait_started).count());
        waited = false;
      }
    };
    try {
      for (size_t i : indices) {
        demands_.request(i);
        ++admitted;
      }
      wake_.notify_all();
      for (;;) {
        if (stop_ || fatal_)
          throw std::runtime_error("expert catalog stopped or source failed");
        // Cancellation may inspect request atomics, never catalog methods.
        if (cancelled && cancelled())
          throw std::runtime_error("expert demand cancelled");
        bool complete = true;
        for (size_t i = 0; i < indices.size(); ++i) {
          const auto &entry = entries_[indices[i]];
          if constexpr (Coverage)
            result[i] = entry.replacement ? entry.replacement : std::shared_ptr<const void>(entry.owner);
          else {
            if (entry.replacement)
              throw std::logic_error("canonical baseline demand became covered by replacement");
            result[i] = entry.owner;
          }
          complete = complete && bool(result[i]);
        }
        if (complete)
          break;
        if (!waited) {
          waited = true;
          wait_started = std::chrono::steady_clock::now();
          ++status_.demand_wait_count;
        }
        wake_.wait_for(lock, std::chrono::milliseconds(25));
      }
      finish_wait();
    } catch (...) {
      finish_wait();
      for (size_t i = 0; i < admitted; ++i)
        demands_.release(indices[i]);
      wake_.notify_all();
      throw;
    }
    const uint64_t epoch = ++demand_epoch_;
    for (size_t i : indices) {
      entries_[i].frequency += 1;
      entries_[i].last = epoch;
      demands_.release(i);
    }
    return result;
  }
public:
  std::vector<std::shared_ptr<Group>> acquire_groups(
      const std::vector<std::pair<int, size_t>> &groups,
      const std::function<bool()> &cancelled = {}) {
    return acquire_group_owners<false>(groups, cancelled);
  }
  std::vector<std::shared_ptr<const void>> acquire_coverage_groups(
      const std::vector<std::pair<int, size_t>> &groups,
      const std::function<bool()> &cancelled = {}) {
    return acquire_group_owners<true>(groups, cancelled);
  }
  // Batch at a pressure boundary, not a whole-roster loop per decode token.
  // Caller must finish this snapshot BEFORE granting the quiescent drain.
  bool try_set_group_priority(int layer, size_t group, double frequency,
                              uint64_t last) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || drained_)
      return false;
    if (!std::isfinite(frequency) || frequency < 0)
      throw std::invalid_argument("invalid baseline priority");
    const auto it = index_.find({layer, group});
    if (it == index_.end())
      throw std::out_of_range("baseline priority group");
    auto &e = entries_[it->second];
    e.frequency = frequency;
    e.last = last;
    return true;
  }
  void set_group_priority(int layer, size_t group, double frequency,
                          uint64_t last) {
    if (!try_set_group_priority(layer, group, frequency, last))
      throw std::logic_error("cannot mutate reclaim ranking after drain");
  }
  // Control-plane only: the caller has fenced all GPU readers and holds
  // exclusive inference admission. Reuse the worker's physical retirement;
  // never claim requested bytes as free memory. Keep one whole layer runnable.
  struct MaterializationReclaim {
    enum class Outcome { completed, busy, insufficient, timeout, source_failure };
    Outcome outcome = Outcome::busy;
    size_t requested = 0, reclaimed = 0, resident = 0, minimum = 0, eligible = 0;
  };
  MaterializationReclaim reclaim_for_materialization(size_t bytes, std::chrono::milliseconds timeout) {
    MaterializationReclaim result;
    result.requested = bytes;
    if (!bytes) {
      result.outcome = MaterializationReclaim::Outcome::completed;
      return result;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    if (stop_ || fatal_ || !worker_.joinable() || requested_ || drained_)
      return result;
    std::pmr::map<int, size_t> layer_bytes(pool_->resource());
    for (const auto &entry : entries_)
      if (!entry.replacement) layer_bytes[entry.layer] += entry.bytes;
    size_t minimum = 0;
    for (const auto &entry : layer_bytes)
      minimum = std::max(minimum, entry.second);
    std::pmr::vector<size_t> order(pool_->resource());
    for (size_t i = 0; i < entries_.size(); ++i)
      if (entries_[i].owner && !entries_[i].replacement &&
          entries_[i].owner.use_count() == 1 && !demands_.requested(i))
        order.push_back(i);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return entries_[a].frequency < entries_[b].frequency ||
             (entries_[a].frequency == entries_[b].frequency && entries_[a].last < entries_[b].last);
    });
    size_t selected = 0;
    for (size_t i : order) {
      if (entries_[i].bytes > resident_bytes_ - std::min(resident_bytes_, minimum + selected))
        continue;
      selected += entries_[i].bytes;
      if (selected >= bytes)
        break;
    }
    result.resident = resident_bytes_;
    result.minimum = minimum;
    result.eligible = selected;
    if (selected < bytes) {
      result.outcome = MaterializationReclaim::Outcome::insufficient;
      return result;
    }
    const auto before = status_.reclaimed_bytes;
    requested_ = selected;
    requested_floor_ = minimum;
    drained_ = true; // Explicit control-owner GPU fence precedes this call.
    recovery_ = false;
    status_.ready = false;
    status_.reason = Reason::pressure_drain;
    wake_.notify_all();
    const bool finished = wake_.wait_for(lock, timeout, [&] {
      return stop_ || fatal_ || (status_.reclaimed_bytes >= before + selected && !drained_) ||
             (!drained_ && !requested_ && status_.reason == Reason::pressure_reclaimed);
    });
    result.reclaimed = size_t(status_.reclaimed_bytes - before);
    result.outcome = stop_ || fatal_ ? MaterializationReclaim::Outcome::source_failure
        : finished && result.reclaimed >= selected ? MaterializationReclaim::Outcome::completed
                                                  : MaterializationReclaim::Outcome::timeout;
    return result;
  }
  void request_severe_reclaim(size_t bytes) {
    if (!bytes)
      return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_)
        return;
      requested_ = std::max(requested_, bytes);
      requested_floor_ = 0; // Actual host pressure supersedes a control-plane fitting floor.
      status_.ready = false;
      status_.reason = Reason::pressure_drain;
      recovery_ = false;
    }
    wake_.notify_all();
  }
  // This is an explicit synchronization proof supplied by the inference owner,
  // never an inference-thread wait. Existing GPU uses and graph captures must
  // not access unmapped baseline pages after this call.
  struct ReclaimGrant {
    uint64_t reclaimed_before = 0;
    size_t requested_bytes = 0;
  };
  std::optional<ReclaimGrant> grant_reclaim_after_drain() {
    ReclaimGrant grant;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_ || !requested_ || drained_)
        return {};
      grant = {status_.reclaimed_bytes, requested_};
      drained_ = true;
    }
    wake_.notify_all();
    return grant;
  }
  void set_recovery_allowed(bool quiet) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      recovery_ = quiet && !fatal_ && !stop_;
      if (recovery_ && !status_.missing_groups && !requested_ && !drained_) {
        status_.ready = true;
        status_.reason = Reason::ready;
      }
    }
    wake_.notify_all();
  }
};
} // namespace luce::common
