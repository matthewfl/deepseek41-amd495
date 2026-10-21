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

  explicit BaselineGrowthAdmission(bool startup_mtp = false,uint64_t startup_bytes = 8ull << 30)
      : future_mtp(startup_mtp ? startup_bytes : 0) {}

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

  uint64_t physical_headroom() const noexcept {
    try {
      const auto before = unallocated_workspace();
      const auto sample = LinuxPressureProbe{}.sample();
      const uint64_t available = std::min(sample.available, sample.cgroup_headroom);
      const uint64_t reserve = (8ull << 30) + future_mtp.load() +
                               std::max(before, unallocated_workspace());
      return available > reserve ? available - reserve : 0;
    } catch (...) {
      return 0; // Missing telemetry freezes new allocation.
    }
  }
};
} // namespace luce::common
