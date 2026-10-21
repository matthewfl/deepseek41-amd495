// Journal transactions isolate rejected speculative observations without
// retaining a per-sequence or full-model expert precision/residency roster.
#include "adaptive_mixed_registry.h"

namespace luce::deepseek4 {
std::shared_ptr<void> AdaptiveMixedRegistry::acquire_transaction(
    hipStream_t stream, std::shared_ptr<void> backup_owner, void *backup, size_t bytes,
    TransactionPurpose purpose) {
    owner(stream);
    if (purpose == TransactionPurpose::inspection) require_baseline_ready();
    else require_execution_ready();
    if (owner_freeze_)
        throw std::logic_error("nested adaptive owner freeze");
    const size_t needed = owner_freeze_journal_bytes();
    if (!backup_owner || (needed && (!backup || bytes < needed)))
        throw std::invalid_argument("owner freeze requires admitted pinned journal backup");
    if (maintenance_state_->foreground.load() == 0)
        throw std::logic_error("owner freeze requires foreground admission lease");
    auto state = common::pinned_shared_owner<OwnerFreezeState>(owner_pool_, shared_from_this(),
                                                               std::move(backup_owner), backup,
                                                               needed, owner_pool_->resource());
    state->purpose = purpose;
    if (purpose == TransactionPurpose::inspection) {
        state->leases.reserve(layers_.size() * (size_t(experts_) / baseline_group_experts_ + 4));
        for (const auto &entry : layers_) {
            const auto &layer = *entry.second;
            for (size_t e = 0; e < size_t(experts_); ++e) {
                if (layer.active[e].storage)
                    state->leases.emplace_back(layer.active[e].storage);
                if (layer.preferred[e].storage &&
                    layer.preferred[e].storage != layer.active[e].storage)
                    state->leases.emplace_back(layer.preferred[e].storage);
            }
        }
        if (auto catalog = std::atomic_load(&baseline_catalog_))
            for (const auto &entry : layers_)
                for (size_t first = 0; first < size_t(experts_); first += baseline_group_experts_) {
                    auto lease = catalog->group_lease(entry.first, first / baseline_group_experts_);
                    if (!lease)
                        throw CapacityDeferred("owner freeze baseline coverage unavailable");
                    state->leases.emplace_back(std::move(lease));
                }
    }
    // Include all earlier journal writes. Keep any prior D2H sampling snapshot
    // and its CPU sequence untouched; the diagnostic execution is invisible.
    try {
        check(hipStreamSynchronize(stream));
        if (needed)
            check(hipMemcpyAsync(backup, journal_, needed, hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
    } catch (...) {
        failed_ = true;
        (void)hipStreamSynchronize(stream); // Keep backup owner alive through fence.
        throw;
    }
    owner_freeze_ = state.get();
    return std::static_pointer_cast<void>(state);
}

const ds41_sample_row *AdaptiveMixedRegistry::verification_rows(int64_t position,size_t count) {
    if (position<0 || count<1 || count>DS41_SAMPLE_MAX_ROWS || !maintenance_request_hash_)
        throw std::invalid_argument("invalid bounded verification observation rows");
    for (size_t i=0;i<count;++i)
        verification_rows_[i]={maintenance_request_hash_,uint64_t(position)+i,
                               std::max<uint64_t>(1,capture_generation_),1};
    return verification_rows_.data();
}

hipError_t AdaptiveMixedRegistry::refresh_journal_epochs(hipStream_t stream) noexcept {
    if (journal_stride_ <= size_t(2*experts_)) return hipSuccess;
    for (const auto &entry : layers_) {
        auto *tail = reinterpret_cast<ds41_sample_tail *>(
            static_cast<uint64_t *>(journal_)+size_t(entry.first)*journal_stride_+2*experts_);
        const auto error = hipMemcpyAsync(&tail->epoch, &entry.second->epoch,
            sizeof(uint64_t), hipMemcpyHostToDevice, stream);
        if (error != hipSuccess) return error;
    }
    return hipSuccess;
}
} // namespace luce::deepseek4
