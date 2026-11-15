// Stable contiguous tensor addresses with independently releasable physical
// expert groups. Worker-only allocation/fill/release; published GPU users MUST
// retain Group leases until their completion event. Never unmap a live lease.
#pragma once
#include "pinned_expert_storage.h"
#include "pinned_owner_pool.h"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
namespace luce::common {
class VmmExpertArena {
  static void check(hipError_t e) {
    if (e != hipSuccess)
      throw std::runtime_error(hipGetErrorString(e));
  }
  struct State {
    std::array<void *, 3> base{};
    std::array<bool, 3> parent_owned{};
    std::array<size_t, 3> spans{}, per_expert{}, guard_bytes{};
    std::array<void *, 3> guard{};
    std::array<hipMemGenericAllocationHandle_t, 3> guard_handles{};
    std::array<bool, 3> guard_created{}, guard_mapped{}, guard_reserved{};
    size_t granularity = 0, experts = 0, group_experts = 0, groups = 0;
    int device = 0;
    bool segmented = false;
    std::pmr::vector<std::array<void *, 3>> reservations;
    std::atomic<bool> healthy{true};
    std::mutex mutex;
    std::pmr::vector<bool> live, permanently_retired;
    std::pmr::vector<uint64_t> generations;
    explicit State(std::pmr::memory_resource *r)
        : reservations(r), live(r), permanently_retired(r), generations(r) {}
    static bool log_retirement_failure() noexcept {
      static std::atomic<unsigned> count{0};
      auto value=count.load(std::memory_order_relaxed);
      while(value<8)
        if(count.compare_exchange_weak(value,value+1,std::memory_order_relaxed))return true;
      return false;
    }
    bool release_reservation(size_t group, size_t slot, bool reusable) noexcept {
      void *old = reservations[group][slot];
      const size_t n = per_expert[slot] * group_experts;
      const auto freed = hipMemAddressFree(old, n);
      if (freed != hipSuccess) {
        healthy = false;
        if(log_retirement_failure())std::fprintf(stderr, "VMM retirement address-free failure group=%zu projection=%zu bytes=%zu address=%p reusable=%d error=%s\n",
                     group, slot, n, old, int(reusable), hipGetErrorString(freed));
        return false;
      }
      reservations[group][slot] = nullptr;
      if (!reusable) return true;
      void *fresh = nullptr;
      const auto reserved = hipMemAddressReserve(&fresh, n, 0, old, 0);
      if (reserved != hipSuccess || fresh != old) {
        const auto cleanup = fresh ? hipMemAddressFree(fresh, n) : hipSuccess;
        healthy = false;
        if(log_retirement_failure())std::fprintf(stderr, "VMM retirement address-reserve failure group=%zu projection=%zu bytes=%zu wanted=%p actual=%p error=%s cleanup=%s\n",
                     group, slot, n, old, fresh, hipGetErrorString(reserved), hipGetErrorString(cleanup));
        return false;
      }
      reservations[group][slot] = fresh;
      return true;
    }
    ~State() {
      for (size_t i = 0; i < 3; i++) {
        if (guard_mapped[i])
          (void)hipMemUnmap(guard[i], guard_bytes[i]);
        if (guard_created[i])
          (void)hipMemRelease(guard_handles[i]);
        if (guard_reserved[i])
          (void)hipMemAddressFree(guard[i], guard_bytes[i]);
      }
      for (auto &r : reservations)
        for (size_t i = 0; i < 3; i++)
          if (r[i])
            (void)hipMemAddressFree(r[i], per_expert[i] * group_experts);
      for (size_t i = 0; i < 3; i++)
        if (parent_owned[i])
          (void)hipMemAddressFree(base[i], spans[i]);
    }
  };
  std::shared_ptr<State> state_;
  std::shared_ptr<PinnedOwnerPool> pool_;
  template <class T, class... Args>
  static std::shared_ptr<T>
  make_owner(const std::shared_ptr<PinnedOwnerPool> &pool, Args &&...args) {
    if (!pool)
      return std::shared_ptr<T>(new T(std::forward<Args>(args)...));
    auto *r = pool->resource();
    void *memory = r->allocate(sizeof(T), alignof(T));
    T *object = nullptr;
    try {
      object = new (memory) T(std::forward<Args>(args)...);
    } catch (...) {
      r->deallocate(memory, sizeof(T), alignof(T));
      throw;
    }
    return std::shared_ptr<T>(object, [pool](T *p) {
      p->~T();
      pool->resource()->deallocate(p, sizeof(T), alignof(T));
    });
  }
  static size_t multiply(size_t a, size_t b) {
    if (a && b > std::numeric_limits<size_t>::max() / a)
      throw std::overflow_error("VMM extent overflow");
    return a * b;
  }

public:
  class Group {
    friend class VmmExpertArena;
    std::shared_ptr<State> state_;
    std::shared_ptr<PinnedExpertBudget::State> budget_;
    bool marked_live_ = false, ready_ = false, covered_nonreloadable_ = false;
    uint64_t generation_ = 0;
    std::array<hipMemGenericAllocationHandle_t, 3> handles_{};
    std::array<void *, 3> pointers_{};
    size_t mapped_ = 0, charged_ = 0, index_ = 0;
    size_t created_ = 0;
    Group(std::shared_ptr<State> s, size_t i)
        : state_(std::move(s)), index_(i) {}

  public:
    ~Group() {
      bool released = true;
      int old = 0;
      (void)hipGetDevice(&old);
      (void)hipSetDevice(state_->device);
      for (size_t i = 0; i < mapped_; i++) {
        auto e = hipMemUnmap(pointers_[i],
                             state_->per_expert[i] * state_->group_experts);
        if (e != hipSuccess) {
          released = false;
          state_->healthy = false;
          fprintf(stderr, "VMM unmap failure slot%zu %s\n", i,
                  hipGetErrorString(e));
        }
      }
      for (size_t i = 0; i < created_; i++) {
        auto e = hipMemRelease(handles_[i]);
        if (e != hipSuccess) {
          released = false;
          state_->healthy = false;
          fprintf(stderr, "VMM release failure slot%zu %s\n", i,
                  hipGetErrorString(e));
        }
      }
      if (state_->segmented)
        for (size_t i = 0; i < mapped_; i++)
          released = state_->release_reservation(index_, i, !covered_nonreloadable_) && released;
      (void)hipSetDevice(old);
      if (marked_live_) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->live[index_] = false;
      }
      if (budget_ && released && (state_->segmented || mapped_ == 0)) {
        std::lock_guard<std::mutex> lock(budget_->mutex);
        budget_->used -= charged_;
      }
    }
    // Catalog worker only, after immutable complete replacement coverage and
    // the last original invocation owner have drained. Never reload this VA.
    void retire_covered_original() {
      std::lock_guard<std::mutex> lock(state_->mutex);
      state_->permanently_retired[index_] = true;
      covered_nonreloadable_ = true;
    }
    Group(const Group &) = delete;
    Group &operator=(const Group &) = delete;
    void *projection(size_t slot) const { return pointers_.at(slot); }
    size_t charged_bytes() const { return charged_; }
    size_t first_expert() const { return index_ * state_->group_experts; }
    size_t expert_count() const { return state_->group_experts; }
    size_t group_key() const { return index_; }
    std::shared_ptr<const std::atomic<bool>> health_probe() const {
      return {state_, &state_->healthy};
    }
    uint64_t generation() const { return generation_; }
    bool resident() const { return ready_ && state_->healthy.load(); }
    size_t expert_stride(size_t slot) const {
      return state_->per_expert.at(slot);
    }
  };
  // Group size must divide roster and align EVERY projection to device physical
  // granularity. IQ2_XXS gate/up need pairs on gfx1151; Q2_K down alone aligns.
  VmmExpertArena(int device, size_t experts, size_t group_experts,
                 std::array<size_t, 3> bytes, bool segmented = true,
                 std::shared_ptr<PinnedOwnerPool> pool = {},
                 std::array<size_t, 3> tail_padding = {})
      : state_(make_owner<State>(
            pool, pool ? pool->resource() : std::pmr::get_default_resource())),
        pool_(std::move(pool)) {
    auto &s = *state_;
    s.device = device;
    s.experts = experts;
    s.group_experts = group_experts;
    s.per_expert = bytes;
    if (!experts || !group_experts || experts % group_experts)
      throw std::invalid_argument("invalid VMM expert grouping");
    int current = 0;
    check(hipGetDevice(&current));
    if (current != device)
      throw std::invalid_argument(
          "VMM constructor requires selected owner device");
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = device;
    check(hipMemGetAllocationGranularity(&s.granularity, &p,
                                         hipMemAllocationGranularityMinimum));
    if (!s.granularity)
      throw std::runtime_error("invalid VMM allocation granularity");
    s.groups = experts / group_experts;
    s.live.resize(s.groups, false);
    s.permanently_retired.resize(s.groups, false);
    s.generations.resize(s.groups, 0);
    for (size_t i = 0; i < 3; i++) {
      if (!bytes[i] || multiply(bytes[i], group_experts) % s.granularity)
        throw std::invalid_argument("VMM group crosses physical granule");
      s.spans[i] = multiply(bytes[i], experts);
      if (tail_padding[i]) {
        if (tail_padding[i] > s.granularity)
          throw std::invalid_argument("VMM tail exceeds one guard granule");
        s.guard_bytes[i] = s.granularity;
        if (s.spans[i] > SIZE_MAX - s.granularity)
          throw std::overflow_error("VMM tail overflow");
        s.spans[i] += s.granularity;
      }
    }
    // Before publication there are no physical groups or external pointers.
    // A requested address is only a hint: another allocator can occupy the
    // gap after parent release. Retry the entire unpublished layout, never a
    // published Group/recycle address, and release every partial reservation.
    constexpr unsigned max_attempts = 8;
    bool reserved = false;
    for (unsigned attempt = 0; attempt < max_attempts && !reserved; ++attempt) {
      for (size_t i = 0; i < 3; ++i) {
        check(hipMemAddressReserve(&s.base[i], s.spans[i], 0, nullptr, 0));
        s.parent_owned[i] = true;
      }
      if (!segmented) { reserved = true; break; }
      s.segmented = true;
      s.reservations.resize(s.groups);
      for (size_t i = 0; i < 3; ++i) {
        check(hipMemAddressFree(s.base[i], s.spans[i]));
        s.parent_owned[i] = false;
      }
#if defined(DS41_VMM_CONSTRUCTOR_TEST_HOOK)
      DS41_VMM_CONSTRUCTOR_TEST_HOOK(s.base, s.spans);
#endif
      bool mismatch = false;
      for (size_t group = 0; group < s.groups && !mismatch; ++group)
        for (size_t i = 0; i < 3; ++i) {
          const size_t n = bytes[i] * group_experts;
          void *wanted = static_cast<char *>(s.base[i]) + group * n;
          void *actual = nullptr;
          check(hipMemAddressReserve(&actual, n, 0, wanted, 0));
          s.reservations[group][i] = actual;
          if (actual != wanted) {
            std::fprintf(stderr, "VMM unpublished reservation retry attempt=%u/%u group=%zu projection=%zu bytes=%zu wanted=%p actual=%p\n",
                         attempt + 1, max_attempts, group, i, n, wanted, actual);
            mismatch = true;
            break;
          }
        }
      for (size_t i = 0; i < 3 && !mismatch; ++i)
        if (s.guard_bytes[i]) {
          void *wanted = static_cast<char *>(s.base[i]) + bytes[i] * experts;
          check(hipMemAddressReserve(&s.guard[i], s.guard_bytes[i], 0, wanted, 0));
          s.guard_reserved[i] = true;
          if (s.guard[i] != wanted) {
            std::fprintf(stderr, "VMM unpublished tail retry attempt=%u/%u projection=%zu wanted=%p actual=%p\n",
                         attempt + 1, max_attempts, i, wanted, s.guard[i]);
            mismatch = true;
          }
        }
      if (!mismatch) { reserved = true; break; }
      for (auto &r : s.reservations)
        for (size_t i = 0; i < 3; ++i)
          if (r[i]) { check(hipMemAddressFree(r[i], bytes[i] * group_experts)); r[i] = nullptr; }
      for (size_t i = 0; i < 3; ++i)
        if (s.guard_reserved[i]) {
          check(hipMemAddressFree(s.guard[i], s.guard_bytes[i]));
          s.guard_reserved[i] = false; s.guard[i] = nullptr;
        }
    }
    if (!reserved)
      throw std::runtime_error("VMM unpublished adjacent reservation retries exhausted");
    for (size_t i = 0; i < 3; i++)
      if (s.guard_bytes[i]) {
        void *wanted = static_cast<char *>(s.base[i]) + bytes[i] * experts;
        if (!segmented)
          s.guard[i] = wanted;
        check(hipMemCreate(&s.guard_handles[i], s.guard_bytes[i], &p, 0));
        s.guard_created[i] = true;
        check(
            hipMemMap(s.guard[i], s.guard_bytes[i], 0, s.guard_handles[i], 0));
        s.guard_mapped[i] = true;
        hipMemAccessDesc access{};
        access.location = p.location;
        access.flags = hipMemAccessFlagsProtReadWrite;
        check(hipMemSetAccess(s.guard[i], s.guard_bytes[i], &access, 1));
        check(hipMemset(s.guard[i], 0, s.guard_bytes[i]));
      }
  }
  size_t guard_bytes() const {
    size_t n = 0;
    for (size_t b : state_->guard_bytes)
      n += b;
    return n;
  }
  void *projection_base(size_t slot) const { return state_->base.at(slot); }
  size_t granularity() const { return state_->granularity; }
  bool healthy() const { return state_->healthy.load(); }
  size_t group_count() const { return state_->groups; }
  size_t group_bytes() const {
    size_t n = 0;
    for (auto b : state_->per_expert) {
      auto x = multiply(b, state_->group_experts);
      if (x > std::numeric_limits<size_t>::max() - n)
        throw std::overflow_error("VMM group overflow");
      n += x;
    }
    return n;
  }
  // Caller serializes allocations of a particular group and guarantees no old
  // lease still maps that group. HIP rejects overlapping maps; no implicit
  // evict. Fill receives device addresses, exact original-format bytes, and
  // executes only on worker. It must finish all uploads before returning (or
  // throw).
  template <class Fill>
  std::shared_ptr<Group> load(PinnedExpertBudget &budget, size_t index,
                              Fill &&fill) {
    if (!healthy())
      throw std::runtime_error("VMM reservation poisoned; stop inference");
    if (index >= state_->groups)
      throw std::out_of_range("VMM expert group");
    int current = 0;
    check(hipGetDevice(&current));
    if (current != state_->device)
      throw std::invalid_argument("VMM load device mismatch");
    auto g = make_owner<Group>(pool_, state_, index);
    g->charged_ = group_bytes();
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      if (state_->permanently_retired[index])
        throw std::runtime_error("VMM original group permanently replaced; reload forbidden");
      if (state_->live[index])
        throw std::runtime_error("VMM group already leased");
      state_->live[index] = true;
      g->marked_live_ = true;
      g->generation_ = ++state_->generations[index];
    }
    {
      std::lock_guard<std::mutex> lock(budget.state_->mutex);
      if (budget.state_->used > budget.state_->limit ||
          g->charged_ > budget.state_->limit - budget.state_->used)
        throw std::runtime_error("VMM baseline physical budget exhausted");
      budget.state_->used += g->charged_;
      g->budget_ = budget.state_;
    }
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = state_->device;

    hipMemAccessDesc access{};
    access.location = p.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    for (size_t i = 0; i < 3; i++) {
      size_t bytes = state_->per_expert[i] * state_->group_experts;
      auto *ptr = static_cast<char *>(state_->base[i]) + index * bytes;
      g->pointers_[i] = ptr;
      check(hipMemCreate(&g->handles_[i], bytes, &p, 0));
      ++g->created_;
      check(hipMemMap(ptr, bytes, 0, g->handles_[i], 0));
      ++g->mapped_;
      check(hipMemSetAccess(ptr, bytes, &access, 1));
    }
    for (size_t i = 0; i < 3; i++)
      fill(i, g->pointers_[i], state_->per_expert[i] * state_->group_experts);
    g->ready_ = true;
    return g;
  }
};
} // namespace luce::common
