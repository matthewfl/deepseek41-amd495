#pragma once
#include "ds41/expert_store.hpp"
#include <functional>
#include <future>
#include <map>
#include <span>
#include <stop_token>

namespace ds41 {
struct RepresentationKey {
  ExpertId expert;
  std::string format;
  std::string quantizer_version;
  auto operator<=>(const RepresentationKey &) const = default;
};
class ExpertVersion {
public:
  ExpertVersion(RepresentationKey key, std::shared_ptr<const ExpertBlob> blob)
      : key_(std::move(key)), blob_(std::move(blob)) {}
  const RepresentationKey &key() const { return key_; }
  const ExpertBlob &blob() const { return *blob_; }

private:
  RepresentationKey key_;
  std::shared_ptr<const ExpertBlob> blob_;
};
using ExpertLease = std::shared_ptr<const ExpertVersion>;
struct ExpertSnapshot {
  std::uint64_t epoch{};
  std::map<ExpertId, ExpertLease> experts;
};
struct ExpertCacheStats {
  std::size_t budget_bytes{}, resident_bytes{}, reserved_bytes{},
      over_budget_bytes{};
  std::size_t resident_versions{}, pending_loads{};
  std::uint64_t epoch{}, hits{}, deduplicated{}, loader_calls{}, cancelled{},
      failed{}, evicted{};
};

// Payload-budgeted CPU cache core. GPU slabs/event lifetimes are integrated by
// a later device-storage adapter; a lease MUST survive all device uses.
class ExpertCache {
public:
  // Loader returns sole ownership of a freshly prepared immutable payload,
  // with capacity <= the reservation. Respect stop between bounded IO units.
  using Loader = std::function<std::shared_ptr<const ExpertBlob>(
      const RepresentationKey &, std::stop_token)>;
  ExpertCache(std::string source_identity, std::size_t budget_bytes,
              std::size_t workers, Loader loader);
  ~ExpertCache();
  ExpertCache(const ExpertCache &) = delete;
  ExpertCache &operator=(const ExpertCache &) = delete;
  std::shared_future<ExpertLease> request(RepresentationKey key,
                                          std::size_t reserved_bytes);
  ExpertLease find(const RepresentationKey &key);
  // Atomic publication only when ALL listed versions are resident/ready.
  // Completion of an asynchronous load alone never changes active precision.
  bool publish(std::span<const RepresentationKey> keys);
  ExpertSnapshot snapshot(std::span<const ExpertId> experts);
  // Administrative cancellation of this shared pending load, not per-client
  // cancellation. Foreground request ownership must be handled by scheduler.
  bool cancel(const RepresentationKey &key);
  void set_budget(std::size_t bytes);
  void trim();
  ExpertCacheStats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace ds41
