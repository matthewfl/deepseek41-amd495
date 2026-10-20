#pragma once
#include "common/mandatory_workspace_bank.h"
#include <cerrno>
#include <cstring>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>
namespace luce::common {
// Direct CPU payload owner for the ONE prefill stager (embeddings, carried
// coefficients, tentative journals). Native GGML device buffers are booked by
// their physical provider instead; never wrap them with this second ticket.
class AdaptivePrefillPinnedStorage {
    struct FactoryTag {};
    std::shared_ptr<MandatoryWorkspaceBank> bank_;
    MandatoryWorkspaceBank::Ticket ticket_;
    void *data_ = nullptr;
    size_t bytes_ = 0;

  public:
    AdaptivePrefillPinnedStorage(FactoryTag, std::shared_ptr<MandatoryWorkspaceBank> bank,
                                 MandatoryWorkspaceBank::Ticket ticket, size_t bytes)
        : bank_(std::move(bank)), ticket_(std::move(ticket)), bytes_(bytes) {
        data_ = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (data_ == MAP_FAILED) {
            data_ = nullptr;
            throw std::bad_alloc();
        }
        if (mlock(data_, bytes_) != 0) {
            munmap(data_, bytes_);
            data_ = nullptr;
            throw std::bad_alloc();
        }
        // Fault all admitted pages now, not during a later inference slice.
        std::memset(data_, 0, bytes_);
        ticket_.mark_materialized();
    }
    AdaptivePrefillPinnedStorage(const AdaptivePrefillPinnedStorage &) = delete;
    ~AdaptivePrefillPinnedStorage() {
        if (!data_)
            return;
        // Caller fences GPU copies BEFORE releasing the owner. mmap is CPU
        // storage only; this owner never introduces a hidden HIP synchronization.
        // munmap removes page locks atomically with the mapping; a failed
        // unmap must leave the orphan locked as well as charged.
        if (munmap(data_, bytes_) == 0)
            bank_->retire_after_physical_free(std::move(ticket_), false);
        else
            bank_->poison(); // ticket destruction retains orphan charge
    }
    static std::shared_ptr<AdaptivePrefillPinnedStorage>
    create(const std::shared_ptr<PinnedOwnerPool> &metadata,
           const std::shared_ptr<MandatoryWorkspaceBank> &bank,
           const MandatoryWorkspaceBank::Ticket &permit, size_t bytes) {
        if (!metadata || !bank || !bytes)
            throw std::invalid_argument("missing prefill storage admission");
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || bytes > std::numeric_limits<size_t>::max() - size_t(page - 1))
            throw std::bad_alloc();
        bytes = (bytes + size_t(page - 1)) / size_t(page) * size_t(page);
        auto ticket = bank->try_acquire_stager(permit, bytes);
        if (!ticket)
            throw std::runtime_error(
                "prefill pinned payload exceeds active mandatory workspace admission");
        return pinned_shared_owner<AdaptivePrefillPinnedStorage>(metadata, FactoryTag{}, bank,
                                                                 std::move(ticket), bytes);
    }
    void *data() const noexcept { return data_; }
    size_t charged_bytes() const noexcept { return bytes_; }
};
} // namespace luce::common
