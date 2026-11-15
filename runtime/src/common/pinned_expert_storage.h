// Immutable per-expert HIP-visible storage. The caller owns routing/quality,
// background scheduling and pressure selection; no inference-path file reads.
#pragma once
#include <hip/hip_runtime.h>
#include "expert_payload_accounting.h"
#include "pinned_transition_pool.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <cstdint>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace luce::common {
struct PinnedExpertTiming {
    inline static std::atomic<uint64_t> allocation_ns{0}, lock_ns{0}, fill_ns{0}, unlock_ns{0},
        free_ns{0}, allocations{0}, frees{0};
    template <class F> static auto timed(std::atomic<uint64_t> &counter, F &&fn) -> decltype(fn()) {
        const auto start = std::chrono::steady_clock::now();
        struct Guard {
            std::atomic<uint64_t> &counter;
            std::chrono::steady_clock::time_point start;
            ~Guard() {
                counter.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - start)
                                               .count()),
                                  std::memory_order_relaxed);
            }
        } guard{counter, start};
        return fn();
    }
};
class PinnedExpertBudget {
public:
    struct AllocationAdmission {std::shared_ptr<void> guard;uint64_t max_used=UINT64_MAX;};
private:
    struct State : ExpertPayloadAccounting {
        std::mutex mutex;
        uint64_t successfully_freed=0;
        std::function<AllocationAdmission()> before_allocation;
        explicit State(size_t bytes) : ExpertPayloadAccounting(bytes) {}
    };
    std::shared_ptr<State> state_;
    std::shared_ptr<PinnedTransitionPool> transition_pool_;
    size_t transition_allocation_=0;
    friend class PinnedExpertStorage;
    friend class VmmExpertArena;

  public:
    struct CapacityDeferred : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    explicit PinnedExpertBudget(size_t bytes) : state_(std::make_shared<State>(bytes)) {}
    PinnedExpertBudget with_transition_pool(std::shared_ptr<PinnedTransitionPool> pool) const {
        if(!pool)throw std::invalid_argument("null transition pool");
        auto result=*this;result.transition_pool_=std::move(pool);result.transition_allocation_=0;return result;
    }
    void set_before_allocation(std::function<AllocationAdmission()> observer) {
        std::lock_guard<std::mutex> lock(state_->mutex);state_->before_allocation=std::move(observer);
    }
    uint64_t successfully_freed_bytes()const {
        std::lock_guard<std::mutex> lock(state_->mutex);return state_->successfully_freed;
    }
    void set_limit(size_t bytes) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->limit = bytes; // Existing immutable owners survive pressure.
    }
    bool close_if_empty() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->close_if_empty();
    }
    // Materialized PinnedExpertStorage payloads only. VMM baseline ownership
    // has its separate catalog ledger and does not fund compact replacement.
    size_t physical_bytes() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->physical;
    }
    std::array<size_t, 2> stats() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return {state_->used, state_->limit};
    }
};

struct PinnedExpertRange {
    std::string path;
    uint64_t offset = 0;
    size_t bytes = 0;
};

// One allocation contains projection payloads and associated scales/codebooks
// of ONE precision tier of ONE
// expert. Baseline and promotion have independent owners; leases are shared_ptr.
// load() is synchronous and belongs ONLY on an asynchronous background worker.
class PinnedExpertStorage {
    std::shared_ptr<PinnedExpertBudget::State> budget_;
    std::shared_ptr<PinnedTransitionPool::Lease> transition_lease_;
    void *host_ = nullptr;
    void *device_ = nullptr;
    size_t bytes_ = 0;
    int device_id_ = 0;
    bool locked_ = false, physical_charged_ = false;
    std::vector<size_t> offsets_, sizes_;
    std::mutex event_mutex_;
    std::vector<hipEvent_t> uses_;
    std::shared_ptr<std::atomic<bool>> retirement_fence_;
    static void check(hipError_t error) {
        if (error != hipSuccess)
            throw std::runtime_error(hipGetErrorString(error));
    }
    PinnedExpertStorage() = default;

  public:
    bool transition_pool_backed()const noexcept{return bool(transition_lease_);}
    PinnedExpertStorage(const PinnedExpertStorage &) = delete;
    PinnedExpertStorage &operator=(const PinnedExpertStorage &) = delete;
    ~PinnedExpertStorage() {
        int old = 0;
        (void)hipGetDevice(&old);
        (void)hipSetDevice(device_id_);
        for (auto event : uses_) {
            (void)hipEventSynchronize(event);
            (void)hipEventDestroy(event);
        }
        if (locked_)
            (void)PinnedExpertTiming::timed(PinnedExpertTiming::unlock_ns,
                                            [&] { return munlock(host_, bytes_); });
        if(transition_lease_) {transition_lease_.reset();(void)hipSetDevice(old);return;}
        bool physically_retired = true;
        if (host_) {
            physically_retired = PinnedExpertTiming::timed(PinnedExpertTiming::free_ns,
                                            [&] { return hipHostFree(host_); }) == hipSuccess;
            if (physically_retired)
                ++PinnedExpertTiming::frees;
        }
        (void)hipSetDevice(old);
        if (budget_ && physically_retired) {
            std::lock_guard<std::mutex> lock(budget_->mutex);
            budget_->retired(bytes_, physical_charged_);
            if(physical_charged_)budget_->successfully_freed+=std::min<uint64_t>(bytes_,UINT64_MAX-budget_->successfully_freed);
            if (retirement_fence_) retirement_fence_->store(true, std::memory_order_release);
        }
    }
    // Caller retains a strong storage owner while attaching. The observer owns
    // no storage and cannot shorten event/lease lifetime or authorize growth.
    std::shared_ptr<const std::atomic<bool>> observe_physical_retirement(std::shared_ptr<std::atomic<bool>> fence) {
        if (!fence) throw std::invalid_argument("missing retirement fence");
        std::lock_guard<std::mutex> lock(event_mutex_);
        if (!retirement_fence_) retirement_fence_ = std::move(fence);
        return retirement_fence_;
    }
    template <size_t N> static size_t charged_size(const std::array<size_t, N> &sizes) {
        static_assert(N >= 1 && N <= 16, "bounded expert storage components");
        size_t extent = 0;
        constexpr size_t max_expert = 256u << 20;
        for (size_t bytes : sizes) {
            extent = (extent + 255) / 256 * 256;
            if (!bytes || extent > max_expert || bytes > max_expert - extent)
                throw std::invalid_argument("invalid per-expert payload size");
            extent += bytes;
        }
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        return (extent + page - 1) / page * page;
    }
    template <size_t N, class Fill>
    static std::shared_ptr<PinnedExpertStorage>
    allocate_and_fill(PinnedExpertBudget &budget, const std::array<size_t, N> &sizes, Fill &&fill) {
        static_assert(N >= 1 && N <= 16, "bounded expert storage components");
        // Declare admission before result: on failure the physical allocation
        // and its receipt retire while the funding guard is still held.
        PinnedExpertBudget::AllocationAdmission admission;
        if(!budget.transition_pool_) {
            std::function<PinnedExpertBudget::AllocationAdmission()> observer;
            {std::lock_guard<std::mutex> lock(budget.state_->mutex);observer=budget.state_->before_allocation;}
            if(observer)admission=observer();
        }
        auto result = std::shared_ptr<PinnedExpertStorage>(new PinnedExpertStorage);
        result->offsets_.resize(N);
        result->sizes_.resize(N);
        size_t extent = 0;
        constexpr size_t max_expert = 256u << 20;
        for (size_t i = 0; i < N; ++i) {
            extent = (extent + 255) / 256 * 256;
            if (!sizes[i] || extent > max_expert || sizes[i] > max_expert - extent)
                throw std::invalid_argument("invalid per-expert payload size");
            result->offsets_[i] = extent;
            result->sizes_[i] = sizes[i];
            extent += sizes[i];
        }
        const size_t charged = charged_size(sizes);
        if(budget.transition_pool_) {
            if(budget.transition_allocation_>=3)throw std::logic_error("cold allocation scope exceeded source/scratch/output");
            const auto role=budget.transition_allocation_==0?PinnedTransitionPool::Role::source:
                budget.transition_allocation_==1?PinnedTransitionPool::Role::scratch:PinnedTransitionPool::Role::output;
            auto lease=budget.transition_pool_->borrow(role,charged);
            if(!lease)throw PinnedExpertBudget::CapacityDeferred("cold transition slot unavailable");
            ++budget.transition_allocation_;result->transition_lease_=std::move(lease);
            result->bytes_=charged;result->host_=result->device_=result->transition_lease_->data();
            check(hipGetDevice(&result->device_id_));
            for(size_t i=0;i<N;++i)fill(i,static_cast<char*>(result->host_)+result->offsets_[i],sizes[i]);
            return result;
        }
        {
            std::lock_guard<std::mutex> lock(budget.state_->mutex);
            if (budget.state_->used>admission.max_used || charged>admission.max_used-budget.state_->used ||
                !budget.state_->reserve(charged))
                throw PinnedExpertBudget::CapacityDeferred("per-expert pinned budget exhausted");
            result->budget_ = budget.state_;
            result->bytes_ = charged;
        }
        check(hipGetDevice(&result->device_id_));
        check(PinnedExpertTiming::timed(PinnedExpertTiming::allocation_ns, [&] {
            return hipHostMalloc(&result->host_, charged, hipHostMallocNonCoherent);
        }));
        {
            std::lock_guard<std::mutex> lock(result->budget_->mutex);
            result->budget_->materialized(charged);
            result->physical_charged_ = true;
        }
        ++PinnedExpertTiming::allocations;
        check(hipHostGetDevicePointer(&result->device_, result->host_, 0));
        if (result->device_ != result->host_)
            throw std::runtime_error("per-expert host/device address mismatch");
        if (PinnedExpertTiming::timed(PinnedExpertTiming::lock_ns,
                                      [&] { return mlock(result->host_, charged); }))
            throw std::runtime_error(std::string("per-expert mlock failed: ") + strerror(errno));
        result->locked_ = true;
        // Callback executes only after the complete bounded allocation is
        // locked. It must fill every byte or throw; no owner is published yet.
        // Validated source FDs remain caller-owned and are never reopened here.
        PinnedExpertTiming::timed(PinnedExpertTiming::fill_ns, [&] {
            for (size_t i = 0; i < N; ++i)
                fill(i, static_cast<char *>(result->host_) + result->offsets_[i], sizes[i]);
        });
        return result;
    }
    template <size_t N>
    static std::shared_ptr<PinnedExpertStorage>
    load(PinnedExpertBudget &budget, const std::array<PinnedExpertRange, N> &ranges) {
        std::array<size_t, N> sizes{};
        for (size_t i = 0; i < N; ++i)
            sizes[i] = ranges[i].bytes;
        return allocate_and_fill(budget, sizes, [&](size_t i, void *destination, size_t bytes) {
            const int fd = open(ranges[i].path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0)
                throw std::runtime_error("per-expert source open failed");
            size_t done = 0;
            try {
                if (ranges[i].offset > uint64_t(INT64_MAX) - bytes)
                    throw std::invalid_argument("per-expert source offset overflow");
                while (done < bytes) {
                    const ssize_t got = pread(fd, static_cast<char *>(destination) + done,
                                              bytes - done, off_t(ranges[i].offset + done));
                    if (got < 0 && errno == EINTR)
                        continue;
                    if (got <= 0)
                        throw std::runtime_error("per-expert source read failed");
                    done += size_t(got);
                }
            } catch (...) {
                close(fd);
                throw;
            }
            close(fd);
        });
    }
    const void *projection(size_t i) const {
        if (i >= offsets_.size())
            throw std::out_of_range("expert projection index");
        return static_cast<char *>(device_) + offsets_[i];
    }
    size_t charged_bytes() const { return bytes_; }
    size_t payload_bytes(size_t i) const { return sizes_.at(i); }
    // Record after submitting GPU operations. A graph/session lease must retain
    // this shared owner while future launches can still reference its pointer.
    void record_use(hipStream_t stream) {
        if (!stream)
            throw std::invalid_argument("explicit expert use stream required");
        hipEvent_t event = nullptr;
        const auto created = hipEventCreateWithFlags(&event, hipEventDisableTiming);
        if (created != hipSuccess) {
            (void)hipStreamSynchronize(stream);
            check(created);
        }
        const auto status = hipEventRecord(event, stream);
        if (status != hipSuccess) {
            (void)hipStreamSynchronize(stream);
            (void)hipEventDestroy(event);
            check(status);
        }
        std::lock_guard<std::mutex> lock(event_mutex_);
        for (auto it = uses_.begin(); it != uses_.end();) {
            if (hipEventQuery(*it) == hipSuccess) {
                (void)hipEventDestroy(*it);
                it = uses_.erase(it);
            } else {
                ++it;
            }
        }
        uses_.push_back(event);
    }
};
inline std::shared_ptr<PinnedTransitionPool> PinnedTransitionPool::create(Geometry geometry,int device) {
    Allocator allocator;
    allocator.allocate=[device](size_t bytes)->void* {
        int old=0;hipGetDevice(&old);hipSetDevice(device);void *host=nullptr;
        auto error=hipHostMalloc(&host,bytes,hipHostMallocNonCoherent);
        if(error==hipSuccess) {
            if(mlock(host,bytes)){hipHostFree(host);hipSetDevice(old);throw std::runtime_error("transition pool mlock failed");}
            std::memset(host,0,bytes);void *mapped=nullptr;
            error=hipHostGetDevicePointer(&mapped,host,0);
            if(error!=hipSuccess||mapped!=host){munlock(host,bytes);hipHostFree(host);hipSetDevice(old);throw std::runtime_error("transition pool host/device mapping mismatch");}
        }
        hipSetDevice(old);if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));return host;
    };
    allocator.free=[device](void *data,size_t bytes) {
        int old=0;hipGetDevice(&old);hipSetDevice(device);munlock(data,bytes);
        auto error=hipHostFree(data);hipSetDevice(old);
        if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
    };
    return create(geometry,std::move(allocator));
}
} // namespace luce::common
