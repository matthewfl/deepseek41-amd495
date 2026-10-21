#pragma once
#include "pinned_graph_metadata.h"
#include <functional>
namespace luce::common {
// Request-local mutable numerical storage. Reserve physical bytes before
// construction; the fence runs before its page-owned mapping can be unmapped,
// including cancellation and exception exits. Never mlock overlapping malloc
// pages or count this payload a second time outside its physical provider.
class AdmittedHostPayload {
    std::function<void()> fence_;
    std::shared_ptr<PinnedGraphMetadata> owner_;

  public:
    static size_t page_charge(size_t bytes) {
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0 || !bytes || bytes > size_t(-1) - size_t(page - 1))
            throw std::invalid_argument("host payload size");
        return (bytes + size_t(page - 1)) / size_t(page) * size_t(page);
    }
    AdmittedHostPayload(const std::shared_ptr<PinnedOwnerPool> &pool, size_t bytes,
                        std::unique_ptr<ggml_cuda_workspace_reservation> ticket,
                        std::function<void()> fence)
        : fence_(std::move(fence)),
          owner_(PinnedGraphMetadata::create(pool, bytes, std::move(ticket))) {
        if (!fence_)
            throw std::invalid_argument("admitted inference payload requires completion fence");
    }
    AdmittedHostPayload(const AdmittedHostPayload &) = delete;
    ~AdmittedHostPayload() { release(); }
    void release() {
        if (owner_) {
            fence_();
            owner_.reset();
        }
    }
    void *data() const noexcept { return owner_ ? owner_->data() : nullptr; }
    std::shared_ptr<void> owner() const { return owner_; }
};
} // namespace luce::common
