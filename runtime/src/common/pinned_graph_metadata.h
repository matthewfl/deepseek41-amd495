#pragma once
#include "pinned_shared_owner.h"
#include "ggml-cuda-workspace.h"
#include <cstring>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#if defined(LUCE_BACKEND_HIP)
#include <hip/hip_runtime.h>
#endif
namespace luce::common {
// One isolated graph metadata mapping. Admission precedes mmap/mlock; the
// graph/capture owner must retire all users before dropping this payload.
class PinnedGraphMetadata {
    void *data_ = nullptr;
    size_t bytes_ = 0;
    std::unique_ptr<ggml_cuda_workspace_reservation> ticket_;
    bool materialized_ = false;
#if defined(LUCE_BACKEND_HIP)
    void *device_data_ = nullptr;
#endif

  public:
    PinnedGraphMetadata() = default;
    ~PinnedGraphMetadata() {
#if defined(LUCE_BACKEND_HIP)
        if (device_data_) (void)hipHostUnregister(data_);
#endif
        if (data_ && ::munmap(data_, bytes_) == 0 && ticket_ && materialized_)
            ticket_->retire_after_physical_free();
    }
    static std::shared_ptr<PinnedGraphMetadata>
    create(std::shared_ptr<PinnedOwnerPool> pool, size_t bytes,
           std::unique_ptr<ggml_cuda_workspace_reservation> ticket) {
        const size_t page = size_t(::sysconf(_SC_PAGESIZE));
        if (!pool || !ticket || !bytes || bytes > size_t(-1) - (page - 1))
            throw std::invalid_argument("pinned graph metadata admission");
        auto result = pinned_shared_owner<PinnedGraphMetadata>(pool);
        result->bytes_ = (bytes + page - 1) / page * page;
        result->ticket_ = std::move(ticket);
        result->data_ = ::mmap(nullptr, result->bytes_, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (result->data_ == MAP_FAILED) {
            result->data_ = nullptr;
            throw std::runtime_error("pinned graph metadata mmap");
        }
        if (::mlock(result->data_, result->bytes_))
            throw std::runtime_error("pinned graph metadata mlock");
        result->ticket_->mark_materialized_device(false);
        result->materialized_ = true;
        std::memset(result->data_, 0, result->bytes_);
        return result;
    }
#if defined(LUCE_BACKEND_HIP)
    // Serialized inference-owner operation. All graph users retain this owner
    // and fence before release, so registration lasts through the last GPU use.
    void *mapped_device_data() {
        if (device_data_) return device_data_;
        auto error = hipHostRegister(data_,bytes_,hipHostRegisterMapped);
        if (error != hipSuccess)
            throw std::runtime_error("pinned payload HIP registration failed");
        error = hipHostGetDevicePointer(&device_data_,data_,0);
        if (error != hipSuccess) {
            (void)hipHostUnregister(data_);
            device_data_ = nullptr;
            throw std::runtime_error("pinned payload HIP mapping failed");
        }
        return device_data_;
    }
#endif
    void *data() const noexcept { return data_; }
    size_t size() const noexcept { return bytes_; }
};
} // namespace luce::common
