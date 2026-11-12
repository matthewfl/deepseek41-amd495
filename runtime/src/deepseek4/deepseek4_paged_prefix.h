#pragma once
#include <cstddef>
#include <cstdint>
namespace luce::common {
struct DeepSeek4PagedCache;
// Raw-window and rolling state are bounded per slot, independent of context.
size_t deepseek4_paged_prefix_state_bytes(const DeepSeek4PagedCache &cache);
size_t deepseek4_paged_prefix_page_bytes(const DeepSeek4PagedCache &cache);
void deepseek4_paged_prefix_save(const DeepSeek4PagedCache &cache, uint32_t slot, void *state,
                                 size_t bytes);
void deepseek4_paged_prefix_restore(DeepSeek4PagedCache &cache, uint32_t slot, const void *state,
                                    size_t bytes);
// Canonical 512-token disk transport: plane-major chronological rows, with
// zero padding after the last completed compression group. A partial final
// chunk occupies the same byte size. `pages` maps this chunk's <=4 logical
// 128-token pages to physical IDs. Rolling state/features are separate.
// Caller fences producers and supplies private destination pages on restore.
// All arguments/planes are validated before any output mutation.
size_t deepseek4_paged_prefix_chunk_bytes(const DeepSeek4PagedCache &cache);
void deepseek4_paged_prefix_pack_chunk(const DeepSeek4PagedCache &cache,
    const uint32_t *pages, size_t page_count, uint32_t tokens, void *data, size_t bytes);
void deepseek4_paged_prefix_unpack_chunk(DeepSeek4PagedCache &cache,
    const uint32_t *pages, size_t page_count, uint32_t tokens, const void *data, size_t bytes);
// Copy one physical compressed/indexer page through caller-owned pinned
// scratch. Full immutable prefix pages are retained, never copied here.
void deepseek4_paged_prefix_copy_page(DeepSeek4PagedCache &cache, uint32_t source,
                                      uint32_t destination, void *scratch, size_t bytes);
} // namespace luce::common
