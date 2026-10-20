#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
namespace luce::common {
// Preallocation admission, not free-memory sampling. Context/buffer release
// refunds recorded bytes. Arena growth charges old+new until arena retirement.
struct SequenceQualityAllocationBudget {
  size_t limit = 0, host = 0, device = 0, rejected = 0, peak = 0;
  // Optional actual-private-quota bridge. Host capacity is admitted BEFORE
  // allocation; device backing is ticketed by its native physical owner.
  void *private_host_owner = nullptr;
  bool (*private_host_admit)(void *, size_t) noexcept = nullptr;

  enum class Failure { None, ByteLimit, DuplicateKey, TableFull, InvalidKey };
  Failure failure = Failure::None;
  const void *rejected_key = nullptr;
  const char *rejected_kind = "none", *conflicting_kind = "none";
  size_t conflicting_capacity = 0;
  bool failed = false;
  const char *failure_name() const noexcept {
    switch (failure) {
    case Failure::None:
      return "none";
    case Failure::ByteLimit:
      return "byte_limit";
    case Failure::DuplicateKey:
      return "duplicate_key";
    case Failure::TableFull:
      return "table_full";
    case Failure::InvalidKey:
      return "invalid_key";
    }
    return "unknown";
  }
  size_t entries_used() const noexcept {
    size_t n = 0;
    for (const auto &e : arenas)
      n += e.key != nullptr;
    return n;
  }
  bool reject(Failure why, size_t bytes, const void *key,
              const char *kind) noexcept {
    if (!failed) {
      failed = true;
      failure = why;
      rejected = bytes;
      rejected_key = key;
      rejected_kind = kind;
    }
    return false;
  }
  std::shared_ptr<void> graph_workspace;
  struct Entry {
    const void *key = nullptr;
    size_t capacity = 0, charge = 0;
    bool gpu = false;
    const char *kind = "unknown";
  };
  std::array<Entry, 512> arenas{};
  bool admit(size_t bytes, bool gpu = false,
             const char *kind = "untyped") noexcept {
    if (failed)
      return false;
    if (host > limit || device > limit - host || bytes > limit - host - device)
      return reject(Failure::ByteLimit, bytes, nullptr, kind);
    if (!gpu && private_host_admit &&
        !private_host_admit(private_host_owner, host + bytes))
      return reject(Failure::ByteLimit, bytes, nullptr, kind);
    (gpu ? device : host) += bytes;
    peak = std::max(peak, host + device);
    return true;
  }
  void refund_unowned(size_t bytes, bool gpu = false) noexcept {
    auto &counter = gpu ? device : host;
    if (bytes > counter) {
      reject(Failure::ByteLimit, bytes, nullptr, "unowned_refund_underflow");
      return;
    }
    counter -= bytes;
    if (!gpu && private_host_admit &&
        !private_host_admit(private_host_owner, host))
      reject(Failure::ByteLimit, 0, nullptr, "unowned_host_refund");
  }
  bool remember(const void *key, size_t bytes, bool gpu = false,
                const char *kind = "untyped") noexcept {
    if (failed)
      return false;
    if (!key)
      return reject(Failure::InvalidKey, bytes, key, kind);
    for (const auto &e : arenas)
      if (e.key == key) {
        conflicting_kind = e.kind;
        conflicting_capacity = e.capacity;
        return reject(Failure::DuplicateKey, bytes, key, kind);
      }
    for (auto &e : arenas)
      if (!e.key) {
        e = {key, bytes, bytes, gpu, kind};
        return true;
      }
    return reject(Failure::TableFull, bytes, key, kind);
  }
  void release(const void *key) noexcept {
    for (auto &e : arenas)
      if (e.key == key) {
        auto &counter = e.gpu ? device : host;
        counter -= e.charge;
        if (!e.gpu && private_host_admit &&
            !private_host_admit(private_host_owner, host))
          reject(Failure::ByteLimit, 0, key, "private_host_refund");
        e = {};
        return;
      }
  }
  bool grow(const void *key, size_t bytes, bool gpu = false,
            const char *kind = "host_vector") noexcept {
    if (failed)
      return false;
    if (!key)
      return reject(Failure::InvalidKey, bytes, key, kind);
    Entry *slot = nullptr;
    for (auto &e : arenas)
      if (e.key == key) {
        slot = &e;
        break;
      }
    if (!slot)
      for (auto &e : arenas)
        if (!e.key) {
          slot = &e;
          break;
        }
    if (!slot)
      return reject(Failure::TableFull, bytes, key, kind);
    if (bytes <= slot->capacity)
      return true;
    if (!admit(bytes, gpu, kind)) {
      rejected_key = key;
      return false;
    }
    *slot = {key, bytes, slot->charge + bytes, gpu, kind};
    return true;
  }
};
inline thread_local SequenceQualityAllocationBudget
    *sequence_quality_allocation = nullptr;
struct ScopedSequenceQualityAllocation {
  SequenceQualityAllocationBudget *previous;
  explicit ScopedSequenceQualityAllocation(SequenceQualityAllocationBudget &b)
      : previous(sequence_quality_allocation) {
    if (previous && previous != &b)
      throw std::logic_error("nested quality allocation scope");
    sequence_quality_allocation = &b;
  }
  ~ScopedSequenceQualityAllocation() { sequence_quality_allocation = previous; }
};
inline bool sequence_quality_host_capacity(const void *key,
                                           size_t bytes) noexcept {
  return !sequence_quality_allocation ||
         sequence_quality_allocation->grow(key, bytes);
}
} // namespace luce::common
