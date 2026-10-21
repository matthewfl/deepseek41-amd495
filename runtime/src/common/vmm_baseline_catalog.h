// Physical baseline ownership/control. The inference owner pauses admission and
// grants a drain only AFTER all previously submitted GPU work completes. This
// worker never runs on the inference thread. Baselines are complete normally;
// severe pressure explicitly degrades readiness until background reload ends.
#pragma once
#include "vmm_expert_arena.h"
#include "expert_demand_queue.h"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <map>
#include <thread>
namespace luce::common {
class VmmBaselineCatalog
    : public std::enable_shared_from_this<VmmBaselineCatalog> {
public:
  using Group = VmmExpertArena::Group;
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
  };

private:
  struct Entry {
    int layer;
    size_t group;
    double frequency = 0;
    uint64_t last = 0;
    std::shared_ptr<Group> owner;
  };
  std::shared_ptr<PinnedOwnerPool> pool_;
  std::pmr::vector<Entry> entries_;
  std::pmr::map<std::pair<int, size_t>, size_t> index_;
  Loader loader_;
  ExpertDemandQueue demands_;
  mutable std::mutex mutex_;
  std::mutex shutdown_mutex_;
  bool shutdown_done_ = false;
  std::condition_variable wake_;
  std::thread worker_;
  Status status_;
  std::atomic<bool> missing_{false};
  size_t requested_ = 0;
  bool drained_ = false, recovery_ = false, stop_ = false, fatal_ = false;
  size_t next_demand_locked() const {
    return demands_.next([&](size_t i) { return !entries_[i].owner; });
  }
  void run() {
    for (;;) {
      size_t target = 0;
      bool reclaim = false;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] {
          return stop_ || fatal_ || (requested_ && drained_) ||
                 (recovery_ && status_.missing_groups) ||
                 next_demand_locked() != entries_.size();
        });
        if (stop_ || fatal_)
          return;
        reclaim = requested_ && drained_;
        target = requested_;
        requested_ = 0;
      }
      if (reclaim) {
        std::pmr::vector<size_t> order(pool_->resource());
        {
          std::lock_guard<std::mutex> lock(mutex_);
          for (size_t i = 0; i < entries_.size(); i++)
            if (entries_[i].owner)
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
            if (!entries_[i].owner || demands_.requested(i) ||
                entries_[i].owner.use_count() != 1)
              continue;
            owner = std::move(entries_[i].owner);
            ++status_.missing_groups;
            missing_.store(true, std::memory_order_release);
            status_.ready = false;
          }
          const size_t bytes = owner->charged_bytes();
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
        }
      }
      for (;;) {
        size_t i = 0;
        int layer = 0;
        size_t group = 0;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (stop_)
            return;
          i = next_demand_locked();
          if (i == entries_.size() && recovery_) {
            i = 0;
            while (i < entries_.size() && entries_[i].owner)
              ++i;
          }
          if (i == entries_.size())
            break;
          layer = entries_[i].layer;
          group = entries_[i].group;
          status_.reason = Reason::reloading;
        }
        std::shared_ptr<Group> owner;
        try {
          owner = loader_(layer, group);
          if (!owner || !owner->resident())
            throw std::runtime_error("baseline reload not resident");
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex_);
          status_.reason = Reason::source_failure;
          recovery_ = false;
          fatal_ = true;
          wake_.notify_all();
          break;
        }
        {
          std::lock_guard<std::mutex> lock(mutex_);
          entries_[i].owner = std::move(owner);
          --status_.missing_groups;
          missing_.store(status_.missing_groups != 0, std::memory_order_release);
          status_.reloaded_bytes += entries_[i].owner->charged_bytes();
          ++status_.generation;
          wake_.notify_all();
        }
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (recovery_ && !status_.missing_groups && !requested_) {
          status_.ready = true;
          status_.reason = Reason::ready;
        }
      }
    }
  }

public:
  static std::shared_ptr<VmmBaselineCatalog>
  create_pinned(std::shared_ptr<PinnedOwnerPool> pool, Loader loader) {
    if (!pool)
      throw std::invalid_argument("baseline catalog requires pinned pool");
    auto *r = pool->resource();
    void *memory =
        r->allocate(sizeof(VmmBaselineCatalog), alignof(VmmBaselineCatalog));
    VmmBaselineCatalog *object = nullptr;
    try {
      object = new (memory) VmmBaselineCatalog(pool, std::move(loader));
    } catch (...) {
      r->deallocate(memory, sizeof(VmmBaselineCatalog),
                    alignof(VmmBaselineCatalog));
      throw;
    }
    return std::shared_ptr<VmmBaselineCatalog>(
        object, [pool](VmmBaselineCatalog *p) {
          p->~VmmBaselineCatalog();
          pool->resource()->deallocate(p, sizeof(VmmBaselineCatalog),
                                       alignof(VmmBaselineCatalog));
        });
  }
  // Construct before serving. The supplied bounded pool is admitted/locked
  // separately from physical baseline and hot weight budgets. No heap fallback.
  VmmBaselineCatalog(std::shared_ptr<PinnedOwnerPool> pool, Loader loader)
      : pool_(std::move(pool)),
        entries_(pool_ ? pool_->resource() : std::pmr::null_memory_resource()),
        index_(pool_ ? pool_->resource() : std::pmr::null_memory_resource()),
        loader_(std::move(loader)), demands_(pool_ ? pool_->resource() : std::pmr::null_memory_resource()) {
    if (!pool_ || !loader_)
      throw std::invalid_argument(
          "baseline catalog requires pinned pool and loader");
  }
  ~VmmBaselineCatalog() { shutdown(); }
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
    Loader loader;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      retired.swap(entries_);
      index_.clear();
      loader = std::move(loader_);
      status_.missing_groups = status_.total_groups;
    }
    // Local destructors may unregister/unmap/free HIP storage. No catalog
    // mutex is held and no worker can still enter the loader.
    shutdown_done_ = true;
  }
  // Startup-only adoption. Every original expert must have a resident owner.
  void adopt(int layer, size_t group, std::shared_ptr<Group> owner) {
    if (stop_ || worker_.joinable() || !owner || !owner->resident())
      throw std::invalid_argument("invalid baseline adoption");
    if (index_.count({layer, group}))
      throw std::invalid_argument("duplicate baseline group");
    const size_t i = entries_.size();
    entries_.push_back({layer, group, 0, 0, std::move(owner)});
    try {
      index_.emplace(std::make_pair(layer, group), i);
    } catch (...) {
      entries_.pop_back();
      throw;
    }
  }
  void start() {
    if (stop_ || worker_.joinable() || entries_.empty())
      throw std::invalid_argument("baseline catalog startup");
    demands_.initialize(entries_.size());
    status_.total_groups = entries_.size();
    status_.ready = true;
    status_.reason = Reason::ready;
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
  bool ready() const { return poll_status().ready; }
  bool has_missing_groups() const noexcept { return missing_.load(std::memory_order_acquire); }
  std::shared_ptr<void> snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_.ready ? shared_from_this() : std::shared_ptr<void>{};
  }
  Status poll_status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_;
  }
  std::shared_ptr<Group> group_lease(int layer, size_t group) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_)
      return {};
    const auto it = index_.find({layer, group});
    return it == index_.end() ? std::shared_ptr<Group>{}
                              : entries_[it->second].owner;
  }
  // Exceptional route-miss path only. Normal resident kernels never call this.
  // Loading stays on the catalog worker even when quiet recovery is paused.
  // Returned leases must outlive all GPU reads (retain through stream/event
  // completion); their shared ownership also prevents pressure eviction.
  // The caller must NOT hold a GPU drain gate while waiting for pressure_drain.
  std::vector<std::shared_ptr<Group>> acquire_groups(
      const std::vector<std::pair<int, size_t>> &groups,
      const std::function<bool()> &cancelled = {}) {
    if (groups.empty() || groups.size() > 4096)
      throw std::invalid_argument("invalid bounded expert demand");
    std::vector<size_t> indices;
    indices.reserve(groups.size());
    std::vector<std::shared_ptr<Group>> result(groups.size());
    std::unique_lock<std::mutex> lock(mutex_);
    if (!worker_.joinable() || stop_)
      throw std::runtime_error("expert catalog is not serving");
    for (const auto &group : groups) {
      const auto it = index_.find(group);
      if (it == index_.end())
        throw std::out_of_range("unknown expert group demand");
      indices.push_back(it->second);
    }
    size_t admitted = 0;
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
          result[i] = entries_[indices[i]].owner;
          complete = complete && bool(result[i]);
        }
        if (complete)
          break;
        wake_.wait_for(lock, std::chrono::milliseconds(25));
      }
    } catch (...) {
      for (size_t i = 0; i < admitted; ++i)
        demands_.release(indices[i]);
      wake_.notify_all();
      throw;
    }
    for (size_t i : indices)
      demands_.release(i);
    return result;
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
  void request_severe_reclaim(size_t bytes) {
    if (!bytes)
      return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_)
        return;
      requested_ = std::max(requested_, bytes);
      status_.ready = false;
      status_.reason = Reason::pressure_drain;
      recovery_ = false;
    }
    wake_.notify_all();
  }
  // This is an explicit synchronization proof supplied by the inference owner,
  // never an inference-thread wait. Existing GPU uses and graph captures must
  // not access unmapped baseline pages after this call.
  void grant_reclaim_after_drain() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_ || !requested_)
        return;
      drained_ = true;
    }
    wake_.notify_all();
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
