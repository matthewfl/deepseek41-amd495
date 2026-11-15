#pragma once
#include "linux_memory_pressure.h"
#include "mandatory_workspace_bank.h"
#include <atomic>
#include <memory>

namespace luce::common {
// Independent accounting owner: a catalog probe must never retain the registry
// whose destructor stops and joins that catalog's worker.
struct BaselineGrowthAdmission {
  mutable std::mutex bank_mutex;
  std::shared_ptr<MandatoryWorkspaceBank> bank;
  void bind_bank(std::shared_ptr<MandatoryWorkspaceBank> value) {
    std::lock_guard<std::mutex> lock(bank_mutex);
    bank = std::move(value);
  }
  std::atomic<uint64_t> future_mtp{0};
  // On-demand model owners (currently vision), charged before allocation.
  std::atomic<uint64_t> future_optional{0};
  static constexpr uint64_t workspace_forecast_max_bytes=16ull<<30;
  // Each promise is bounded even when one complete proof needs several
  // admitted bank expansions. These tranches authorize no execution geometry.
  static uint64_t workspace_forecast_tranche_capacity(uint64_t current,uint64_t target) noexcept {
    return target<=current ? current : current+std::min(target-current,workspace_forecast_max_bytes);
  }
  // Request-owned future workspace, independent of draft and cold-pool overlap.
  std::atomic<uint64_t> future_workspace{0};
  // Permanently admitted overlap room for one whole-group cold migration.
  // Ordinary growth cannot borrow it, even while no encoder is running.
  std::atomic<uint64_t> future_transition{0};

  explicit BaselineGrowthAdmission(bool startup_mtp = false,uint64_t startup_bytes = 8ull << 30)
      : future_mtp(startup_mtp ? startup_bytes : 0) {}

  uint64_t future_reserve() const noexcept {
    const auto add=[](uint64_t a,uint64_t b){return b>UINT64_MAX-a?UINT64_MAX:a+b;};
    return add(add(future_mtp.load(),future_optional.load()),
               add(future_transition.load(),future_workspace.load()));
  }
  // Called only after the corresponding owner has drained allocation/free.
  // Optional owners never consume or cancel the independent draft promise.
  void finish_owner_reservation(bool optional_owner, bool resident_mtp) noexcept {
    if (optional_owner)
      future_optional.store(0);
    else if (!resident_mtp)
      future_mtp.store(0);
  }

  uint64_t unallocated_workspace() const {
    std::shared_ptr<MandatoryWorkspaceBank> current;
    {
      std::lock_guard<std::mutex> lock(bank_mutex);
      current = bank;
    }
    if (!current)
      return 16ull << 30;
    const auto snapshot = current->snapshot();
    return snapshot.capacity > snapshot.physical ? snapshot.capacity - snapshot.physical : 0;
  }

  struct PhysicalRoom { uint64_t headroom = 0, deficit = 0; };
  PhysicalRoom physical_room() const noexcept {
    try {
      const auto before = unallocated_workspace();
      const auto sample = LinuxPressureProbe{}.sample();
      const uint64_t available = std::min(sample.available, sample.cgroup_headroom);
      const uint64_t reserve = (8ull << 30) + future_reserve() +
                               std::max(before, unallocated_workspace());
      return available >= reserve ? PhysicalRoom{available-reserve,0} : PhysicalRoom{0,reserve-available};
    } catch (...) {
      return {0, UINT64_MAX}; // Missing telemetry freezes new allocation.
    }
  }
  uint64_t workspace_forecast_reclaim(uint64_t owned,uint64_t deficit) const noexcept {
    // Missing telemetry freezes new admission; it never orders mass eviction.
    return future_workspace.load() && deficit!=UINT64_MAX ? std::min(owned,deficit) : 0;
  }
  // A forecast is a promise, not physical credit. Callers obtain deficit
  // from a fresh sample including that promise and all current bank owners.
  bool workspace_forecast_funded(uint64_t current,uint64_t target,uint64_t deficit) const noexcept {
    return target>=current && target-current==future_workspace.load() && deficit==0;
  }
  uint64_t physical_headroom() const noexcept { return physical_room().headroom; }
};
} // namespace luce::common
