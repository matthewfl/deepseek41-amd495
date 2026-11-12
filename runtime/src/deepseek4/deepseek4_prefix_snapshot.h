#pragma once
#include "deepseek4_paged_target_features.h"
#include <cstddef>
#include <cstdint>
#include <string>
struct ggml_context;
namespace luce::common {
struct DeepSeek4PagedCache;
class PagedKvPrefix;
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
bool inspect_deepseek4_prefix_snapshot(ggml_context *ctx,
    const DeepSeek4PagedCache &cache, uint32_t tokens,
    size_t expected_feature_columns, size_t maximum_feature_rows,
    DeepSeek4PrefixSnapshotView &out, std::string &error);
// Validate before reserving pages, then copy compressed chunks into a detached
// prefix. BlocksExhausted means queue/reclaim/grow, not an invalid checkpoint.
// Rolling state/features remain in the owned snapshot for later slot restore.
PagedKvStatus materialize_deepseek4_prefix_snapshot(ggml_context *ctx,
    DeepSeek4PagedCache &cache, uint32_t tokens,
    size_t expected_feature_columns, size_t maximum_feature_rows,
    PagedKvPrefix &prefix, std::string &error);
} // namespace luce::common
