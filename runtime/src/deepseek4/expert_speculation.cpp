// Journal transactions isolate rejected speculative observations without
// retaining a per-sequence or full-model expert precision/residency roster.
#include "adaptive_mixed_registry.h"
#include "paged_mtp_cohort_journal.h"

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
        for(const auto &fast:fast_versions_)
            state->leases.emplace_back(fast.second.version.storage);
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

namespace {
std::array<uint64_t,26> cohort_descriptor(const common::PagedMtpCohortRows &cohort) {
    static_assert(common::PagedMtpCohortRows::max_slots == 4);
    const auto canonical = common::PagedMtpCohortRows::make(
        cohort.sequences.data(), cohort.slots, UINT64_MAX);
    if (canonical.rows != cohort.rows)
        throw std::invalid_argument("invalid paged cohort row count");
    for (size_t row = 0; row < cohort.rows; ++row)
        if (cohort.row_slots[row] != canonical.row_slots[row] ||
            cohort.local_rows[row] != canonical.local_rows[row] ||
            std::memcmp(&cohort.identities[row], &canonical.identities[row], sizeof(ds41_sample_row)))
            throw std::invalid_argument("invalid paged cohort row identity");
    std::array<uint64_t,26> result{};
    result[0] = cohort.rows; result[1] = cohort.slots;
    for (size_t slot = 0; slot < cohort.slots; ++slot) {
        if (cohort.offsets[slot] != canonical.offsets[slot])
            throw std::invalid_argument("invalid paged cohort row offset");
        const auto &s = canonical.sequences[slot];
        const uint64_t values[]{uint64_t(s.slot),s.generation,s.request,s.position,s.width,uint64_t(s.serving_profile)};
        std::copy_n(values,6,result.begin()+2+slot*6);
    }
    return result;
}
}

std::shared_ptr<void> AdaptiveMixedRegistry::begin_paged_cohort(hipStream_t stream,
        const common::PagedMtpCohortRows &cohort, std::shared_ptr<void> backup_owner,
        void *backup, size_t backup_bytes) {
    owner(stream);
    require_execution_ready();
    if (!paged_journal_ || !paged_journal_mode_ || owner_freeze_ || !backup_owner || !backup ||
        !journal_ || journal_count_ > SIZE_MAX / sizeof(uint64_t) ||
        backup_bytes < journal_count_ * sizeof(uint64_t) ||
        !cohort.slots || cohort.slots > common::PagedMtpCohortRows::max_slots)
        throw std::invalid_argument("invalid admitted paged cohort transaction");
    const auto descriptor = cohort_descriptor(cohort);
    prepare_paged_journal_transaction(stream);
    auto lease = begin_speculation_transaction(stream, std::move(backup_owner), backup, backup_bytes);
    owner_freeze_->cohort_descriptor = descriptor;
    return lease;
}

bool AdaptiveMixedRegistry::validate_paged_cohort_execution(hipStream_t stream,
        const common::PagedMtpCohortRows &cohort, const std::shared_ptr<void> &active_transaction) {
    owner(stream);
    require_execution_ready();
    const auto *state = owner_freeze_;
    return state && active_transaction.get() == state &&
        state->purpose == TransactionPurpose::speculation && !state->keep_journal &&
        !state->invalid_forward && !state->q1_forwards && !state->batch_forwards &&
        !state->cohort_evaluated && state->cohort_descriptor == cohort_descriptor(cohort);
}

void AdaptiveMixedRegistry::after_paged_cohort_graph(hipStream_t stream,
        const common::PagedMtpCohortRows &cohort) {
    owner(stream);
    auto *state = owner_freeze_;
    if (!state || state->purpose != TransactionPurpose::speculation || state->keep_journal ||
        state->invalid_forward || state->q1_forwards || state->batch_forwards ||
        state->cohort_evaluated || state->cohort_descriptor != cohort_descriptor(cohort))
        throw std::logic_error("invalid joint paged graph completion");
    try { check(hipEventRecord(last_use_,stream)); }
    catch (...) { failed_ = true; (void)hipStreamSynchronize(stream); throw; }
    state->cohort_evaluated = true;
}

bool AdaptiveMixedRegistry::commit_paged_cohort_journal(hipStream_t stream,
        const common::PagedMtpCohortRows &cohort, const uint32_t *retained_prefixes,
        size_t prefix_count, const uint64_t *images, size_t image_bytes,
        uint64_t *merged, size_t merged_bytes, std::shared_ptr<void> arena_owner) {
    owner(stream);
    require_execution_ready();
    auto *state = owner_freeze_;
    if (!state || state->purpose != TransactionPurpose::speculation || state->keep_journal ||
        state->invalid_forward || state->q1_forwards || state->batch_forwards ||
        !state->cohort_evaluated || state->cohort_descriptor != cohort_descriptor(cohort) ||
        !paged_journal_mode_ || !journal_ || !arena_owner || layers_.empty() ||
        layers_.begin()->first != 0 || size_t(layers_.rbegin()->first) + 1 != layers_.size() ||
        journal_stride_ != 2 * size_t(experts_) + sizeof(ds41_sample_tail) / 8 ||
        journal_count_ != layers_.size() * journal_stride_ ||
        state->bytes != journal_count_ * sizeof(uint64_t))
        throw std::logic_error("invalid joint paged observation commit boundary");
    const auto mask = cohort.retained_mask(retained_prefixes, prefix_count);
    size_t accepted = 0;
    for(size_t row=0;row<cohort.rows;++row)
        accepted += mask[row] && cohort.identities[row].serving_profile==0;
    // The producer wrote mapped-host cumulative images. Retire every GPU
    // writer before the CPU reads those images or recycles merge scratch.
    check(hipStreamSynchronize(stream));
    common::merge_paged_mtp_cohort_journal(cohort, mask,
        static_cast<const uint64_t *>(state->backup), state->bytes,
        images, image_bytes, layers_.size(), size_t(experts_), merged, merged_bytes);
    // Zero retained full-profile rows leave the lease uncommitted; releasing
    // it restores the original journal without advancing full sampling.
    if (!accepted) return true;
    check(hipMemcpyAsync(journal_, merged, state->bytes, hipMemcpyHostToDevice, stream));
    check(hipStreamSynchronize(stream)); // arena_owner may retire after return.
    state->batch_forwards = accepted;
    return commit_owner_freeze_journal(stream, accepted);
}

const ds41_sample_row *AdaptiveMixedRegistry::verification_rows(int64_t position,size_t count,common::ServingProfile profile) {
    (void)common::serving_profile_desired_expert_bits(profile);
    if (position<0 || count<1 || count>DS41_SAMPLE_MAX_ROWS || !maintenance_request_hash_)
        throw std::invalid_argument("invalid bounded verification observation rows");
    for (size_t i=0;i<count;++i)
        verification_rows_[i]={maintenance_request_hash_,uint64_t(position)+i,
                               std::max<uint64_t>(1,capture_generation_),1,uint64_t(profile)};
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
