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
// Copy one physical compressed/indexer page through caller-owned pinned
// scratch. Full immutable prefix pages are retained, never copied here.
void deepseek4_paged_prefix_copy_page(DeepSeek4PagedCache &cache, uint32_t source,
                                      uint32_t destination, void *scratch, size_t bytes);
} // namespace luce::common
