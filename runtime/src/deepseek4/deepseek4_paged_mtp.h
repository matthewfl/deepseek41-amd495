#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include "deepseek4_paged_prefix_snapshots.h"

namespace luce::common {
struct DeepSeek4PagedCache;

// One serialized target round. The caller owns page reservation/COW and the
// admitted payload arena. Neither this descriptor nor its metadata owns KV.
// Restoring cancels the round. Retaining a prefix uses verified intermediate
// state images and restores only rejected compressed writes, without replay.
class DeepSeek4PagedMtpRollback {
public:
    DeepSeek4PagedMtpRollback() = default;
    DeepSeek4PagedMtpRollback(const DeepSeek4PagedMtpRollback &) = delete;
    DeepSeek4PagedMtpRollback & operator=(const DeepSeek4PagedMtpRollback &) = delete;
    // The round owner keeps cache, private-page lease and admitted arena alive
    // through restore and the final target backend fence. No implicit restore
    // occurs on destruction, and clear never releases the caller's arena.
    static size_t required_bytes(const DeepSeek4PagedCache & cache, uint32_t max_rows);
    void save(const DeepSeek4PagedCache & cache, uint32_t slot, int64_t position,
              uint32_t rows, const int32_t * private_blocks, size_t block_count,
              void * admitted_storage, size_t storage_bytes);
    void restore(DeepSeek4PagedCache & cache) const;
    DeepSeek4PagedPrefixSnapshots snapshots(const DeepSeek4PagedCache &cache,
        uint32_t max_rows, std::shared_ptr<void> owner) const;
    void retain_prefix(DeepSeek4PagedCache &cache, uint32_t retained,
                       const DeepSeek4PagedPrefixSnapshots &snapshots) const;
    void clear() noexcept;
private:
    struct Row { size_t layer; bool index; size_t offset; size_t bytes; size_t saved; uint32_t token; };
    const DeepSeek4PagedCache * cache_ = nullptr;
    uint32_t slot_ = 0;
    void * storage_ = nullptr;
    size_t state_bytes_ = 0;
    uint32_t count_ = 0;
    std::vector<Row> rows_;
};
inline size_t deepseek4_paged_mtp_rollback_bytes(
        const DeepSeek4PagedCache & cache, uint32_t max_rows) {
    return DeepSeek4PagedMtpRollback::required_bytes(cache, max_rows);
}
} // namespace luce::common
