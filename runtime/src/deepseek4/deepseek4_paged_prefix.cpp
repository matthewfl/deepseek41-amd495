#include "deepseek4_paged_prefix.h"
#include "deepseek4_internal.h"
#include "deepseek4_page_layout.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace luce::common {
namespace {
template <class Visit> void state_planes(const DeepSeek4PagedCache &cache, Visit visit) {
    for (const auto &layer : cache.layers)
        for (auto *plane :
             {layer.raw_kv, layer.attn_compressor.state_kv, layer.attn_compressor.state_score,
              layer.indexer_compressor.state_kv, layer.indexer_compressor.state_score})
            if (plane)
                visit(plane);
}
size_t add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("paged prefix state size");
    return a + b;
}
} // namespace
size_t deepseek4_paged_prefix_state_bytes(const DeepSeek4PagedCache &cache) {
    size_t bytes = sizeof(DeepSeek4EngramTokens);
    state_planes(cache, [&](const ggml_tensor *plane) { bytes = add(bytes, plane->nb[2]); });
    return bytes;
}
size_t deepseek4_paged_prefix_page_bytes(const DeepSeek4PagedCache &cache) {
    size_t bytes = 0;
    for (const auto &layer : cache.layers)
        if (layer.ratio)
            for (auto *plane : {layer.comp_kv, layer.index_comp_kv})
                if (plane)
                    bytes = std::max(bytes, size_t(DS4_PAGE_TOKENS / layer.ratio) * plane->nb[1]);
    return bytes;
}
void deepseek4_paged_prefix_save(const DeepSeek4PagedCache &cache, uint32_t slot, void *state,
                                 size_t bytes) {
    if (slot >= cache.plan.slots || slot >= cache.engram_tokens.size() || !state ||
        bytes < deepseek4_paged_prefix_state_bytes(cache))
        throw std::invalid_argument("paged prefix capture state bounds");
    auto *data = static_cast<unsigned char *>(state);
    std::memcpy(data, &cache.engram_tokens[slot], sizeof(DeepSeek4EngramTokens));
    data += sizeof(DeepSeek4EngramTokens);
    state_planes(cache, [&](const ggml_tensor *plane) {
        ggml_backend_tensor_get(plane, data, size_t(slot) * plane->nb[2], plane->nb[2]);
        data += plane->nb[2];
    });
}
void deepseek4_paged_prefix_restore(DeepSeek4PagedCache &cache, uint32_t slot, const void *state,
                                    size_t bytes) {
    if (slot >= cache.plan.slots || slot >= cache.engram_tokens.size() || !state ||
        bytes < deepseek4_paged_prefix_state_bytes(cache))
        throw std::invalid_argument("paged prefix restore state bounds");
    auto *data = static_cast<const unsigned char *>(state);
    std::memcpy(&cache.engram_tokens[slot], data, sizeof(DeepSeek4EngramTokens));
    data += sizeof(DeepSeek4EngramTokens);
    state_planes(cache, [&](ggml_tensor *plane) {
        ggml_backend_tensor_set(plane, data, size_t(slot) * plane->nb[2], plane->nb[2]);
        data += plane->nb[2];
    });
}
void deepseek4_paged_prefix_copy_page(DeepSeek4PagedCache &cache, uint32_t source,
                                      uint32_t destination, void *scratch, size_t bytes) {
    if (source >= cache.plan.physical_blocks || destination >= cache.plan.physical_blocks ||
        !scratch || bytes < deepseek4_paged_prefix_page_bytes(cache))
        throw std::invalid_argument("paged prefix partial page bounds");
    for (auto &layer : cache.layers)
        if (layer.ratio)
            for (auto *plane : {layer.comp_kv, layer.index_comp_kv})
                if (plane) {
                    const size_t page_bytes = size_t(DS4_PAGE_TOKENS / layer.ratio) * plane->nb[1];
                    ggml_backend_tensor_get(plane, scratch, size_t(source) * page_bytes,
                                            page_bytes);
                    ggml_backend_tensor_set(plane, scratch, size_t(destination) * page_bytes,
                                            page_bytes);
                }
}
} // namespace luce::common
