#pragma once
#include "deepseek4_paged_target_features.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
struct ggml_context;
namespace luce::common {
struct DeepSeek4PagedCache;
class PagedKvPrefix;
class SeqSlotManager;
enum class PagedKvStatus : uint8_t;
// Borrowed views into an owned, validated host snapshot. The caller retains
// its context/buffer until materialization has copied every field.
struct DeepSeek4PrefixSnapshotView {
    uint32_t tokens = 0;
    const void *rolling_state = nullptr;
    size_t rolling_bytes = 0;
    const unsigned char *chunks = nullptr;
    size_t chunk_bytes = 0, chunk_count = 0;
    const float *features = nullptr;
    int64_t feature_first = 0;
    size_t feature_rows = 0, feature_columns = 0;
};
// Descriptor creation allocates no payload. The caller provides an admitted
// context and allocates its host buffer (pinned in production) before packing.
void define_deepseek4_prefix_snapshot(ggml_context *ctx,
    const DeepSeek4PagedCache &cache, uint32_t tokens,
    const DeepSeek4PagedTargetFeatures &features);
// Owner-thread memory copies only: no files or disk waits. Sources must be
// fenced and immutable through return; the packed host snapshot is independent.
void pack_deepseek4_prefix_snapshot(ggml_context *ctx,
    const DeepSeek4PagedCache &cache, const uint32_t *pages, size_t page_count,
    uint32_t tokens, const void *rolling_state, size_t rolling_bytes,
    const DeepSeek4PagedTargetFeatures &features);
// MTP requires the complete min(tokens, feature_window_rows) tail.
bool inspect_deepseek4_prefix_snapshot(ggml_context *ctx,
    const DeepSeek4PagedCache &cache, uint32_t tokens,
    size_t expected_feature_columns, size_t feature_window_rows,
    DeepSeek4PrefixSnapshotView &out, std::string &error);
// Restore into a fresh admitted slot using its existing prompt reservation.
// The returned view borrows ctx; clone its features before releasing transport.
// On copy failure the caller must retire the newly admitted slot.
DeepSeek4PrefixSnapshotView restore_deepseek4_prefix_snapshot_to_slot(
    ggml_context *ctx, DeepSeek4PagedCache &cache, SeqSlotManager &slots,
    int slot, uint32_t tokens, size_t expected_feature_columns,
    size_t feature_window_rows, std::vector<uint32_t> &block_table);
// Validate before reserving pages, then copy compressed chunks into a detached
// prefix. BlocksExhausted means queue/reclaim/grow, not an invalid checkpoint.
// Rolling state/features remain in the owned snapshot for later slot restore.
PagedKvStatus materialize_deepseek4_prefix_snapshot(ggml_context *ctx,
    DeepSeek4PagedCache &cache, uint32_t tokens,
    size_t expected_feature_columns, size_t feature_window_rows,
    PagedKvPrefix &prefix, std::string &error);
} // namespace luce::common
