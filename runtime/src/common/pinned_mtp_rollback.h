#pragma once
// One bounded CPU snapshot arena, physically locked for the drafter lifetime.
// Its complete payload and pinned owner pool must be charged to MTP upfront.
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "pinned_shared_owner.h"
#include <cstring>
#include <mutex>
#include <sys/mman.h>
namespace luce::common {
class PinnedMtpRollback : public std::enable_shared_from_this<PinnedMtpRollback> {
    void *data_ = nullptr;
    size_t bytes_ = 0;
    std::mutex mutex_;
    bool leased_ = false;
    std::shared_ptr<PinnedMtpRollback> active_owner_;
    ggml_backend_buffer_type buffer_type_{};
    static ggml_backend_buffer_t borrow(ggml_backend_buffer_type_t type, size_t bytes) {
        auto *self = static_cast<PinnedMtpRollback *>(type->context);
        std::lock_guard<std::mutex> lock(self->mutex_);
        if (self->leased_ || !bytes || bytes > self->bytes_)
            return nullptr;
        auto buffer = ggml_backend_cpu_buffer_from_ptr(self->data_, bytes);
        if (!buffer)
            return nullptr;
        self->active_owner_ = self->shared_from_this();
        self->leased_ = true;
        buffer->context = self;
        buffer->buft = &self->buffer_type_;
        buffer->iface.get_base = [](ggml_backend_buffer_t b) {
            return static_cast<PinnedMtpRollback *>(b->context)->data_;
        };
        buffer->iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
            std::memset(static_cast<PinnedMtpRollback *>(b->context)->data_, value, b->size);
        };
        buffer->iface.free_buffer = [](ggml_backend_buffer_t b) {
            auto *owner = static_cast<PinnedMtpRollback *>(b->context);
            std::shared_ptr<PinnedMtpRollback> keep;
            {
                std::lock_guard<std::mutex> lock(owner->mutex_);
                keep = std::move(owner->active_owner_);
                owner->leased_ = false;
            }
            // Last owner can unmap only after unlocking and actual GGML free.
        };
        return buffer;
    }

  public:
    explicit PinnedMtpRollback(size_t bytes) : bytes_(bytes) {
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || !bytes || bytes > (64u << 20) || bytes % size_t(page))
            throw std::invalid_argument("invalid bounded MTP rollback arena");
        data_ = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (data_ == MAP_FAILED) {
            data_ = nullptr;
            throw std::runtime_error("MTP rollback mmap failed");
        }
        if (mlock(data_, bytes)) {
            munmap(data_, bytes);
            data_ = nullptr;
            throw std::runtime_error("MTP rollback mlock failed");
        }
        buffer_type_ = *ggml_backend_cpu_buffer_type();
        buffer_type_.context = nullptr;
        buffer_type_.iface.get_name = [](ggml_backend_buffer_type_t) {
            return "LOCKED_MTP_ROLLBACK_CPU";
        };
        buffer_type_.iface.alloc_buffer = [](ggml_backend_buffer_type_t,
                                             size_t) -> ggml_backend_buffer_t { return nullptr; };
    }
    ~PinnedMtpRollback() {
        if (data_) {
            munlock(data_, bytes_);
            munmap(data_, bytes_);
        }
    }
    size_t capacity() const noexcept { return bytes_; }
    ggml_backend_buffer_t allocate_context(ggml_context *ctx) {
        if (!ctx)
            return nullptr;
        auto temporary = *ggml_backend_cpu_buffer_type();
        temporary.context = this;
        temporary.iface.alloc_buffer = borrow;
        return ggml_backend_alloc_ctx_tensors_from_buft(ctx, &temporary);
    }
};
} // namespace luce::common
