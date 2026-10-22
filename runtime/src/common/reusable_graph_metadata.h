#pragma once
#include "pinned_graph_metadata.h"
#include "pinned_ggml_context.h"
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
#include "ggml-cuda.h"
#endif
namespace luce::common {
// One serial owner's physical mapping, lent to at most one GGML context.
// Context controls retain the mapping. Reuse retires native capture keys before
// overwriting tensor headers; growth frees the old ticket before reserving anew.
class ReusableGraphMetadata {
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<PinnedOwnerPool> pool_;
    std::shared_ptr<PinnedGraphMetadata> owner_;
    void require_idle() const {
        if (owner_ && owner_.use_count() != 1)
            throw std::logic_error("serial graph metadata still has a live context");
    }
    void retire() {
        if (!owner_) return;
        ggml_backend_synchronize(backend_);
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        if (ggml_backend_is_cuda(backend_))
            ggml_backend_cuda_graph_invalidate_range(backend_, owner_->data(), owner_->size());
#endif
    }
public:
    ReusableGraphMetadata() = default;
    ReusableGraphMetadata(const ReusableGraphMetadata &) = delete;
    ReusableGraphMetadata &operator=(const ReusableGraphMetadata &) = delete;
    // A caller-owned context can outlive this wrapper without losing its
    // physical owner: its pinned control retains the mapping. Explicit reset
    // and reuse still reject that situation rather than overwrite live nodes.
    ~ReusableGraphMetadata() { retire(); }
    void reset() {
        require_idle();
        retire();
        owner_.reset(); pool_.reset(); backend_ = nullptr;
    }
    size_t size() const noexcept { return owner_ ? owner_->size() : 0; }
    void *data() const noexcept { return owner_ ? owner_->data() : nullptr; }
    template<class Reserve>
    ggml_context *context(ggml_backend_t backend, std::shared_ptr<PinnedOwnerPool> pool,
                         size_t bytes, Reserve &&reserve) {
        if (!backend || !pool || !bytes)
            throw std::invalid_argument("serial graph metadata environment");
        require_idle();
        if (owner_ && (backend_ != backend || pool_ != pool || owner_->size() < bytes))
            reset();
        if (!owner_) {
            auto ticket = reserve(bytes);
            owner_ = PinnedGraphMetadata::create(pool, bytes, std::move(ticket));
            backend_ = backend; pool_ = std::move(pool);
        } else retire();
        return pinned_ggml_init({bytes, owner_->data(), true}, pool_, owner_);
    }
};
} // namespace luce::common
