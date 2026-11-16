#pragma once
#include "ggml-alloc.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace luce::common {
inline constexpr size_t prefill_single_chunk_bytes = SIZE_MAX / 2;

// This is an allocation guard, not authority to execute another shape. Caller
// must first match its complete interval receipt and runtime policy, fence old
// borrowers, and bind every external tensor. No graph may change between this
// check and allocation. Use a fresh allocator with exactly max_chunk_bytes.
inline bool allocate_prefill_arena_checked(ggml_gallocr_t arena,
        ggml_backend_buffer_type_t buft, ggml_cgraph *graph,
        size_t max_chunk_bytes, size_t cap, size_t *required_out = nullptr) {
    if (!arena || !buft || !graph || !max_chunk_bytes || !cap)
        throw std::invalid_argument("invalid prefill arena guard");
    const size_t retained = ggml_gallocr_get_buffer_size(arena, 0);
    if (retained > cap) return false; // Never treat retained storage as credit.
    using Alloc = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;
    Alloc sizing(ggml_gallocr_new_with_max_chunk_size(buft, max_chunk_bytes),
                 ggml_gallocr_free);
    if (!sizing) throw std::bad_alloc();
    size_t required = 0;
    ggml_gallocr_reserve_n_size(sizing.get(), graph, nullptr, nullptr, &required);
    if (required_out) *required_out = required;
    if (required > cap) return false; // BEFORE any graph backing allocation.
    if (!ggml_gallocr_alloc_graph(arena, graph)) return false;
    // Backing may retain a previous fitting shape. Any contradiction is fatal
    // to this diagnostic receipt; caller must not compute this graph.
    if (ggml_gallocr_get_buffer_size(arena, 0) > cap ||
        (max_chunk_bytes == prefill_single_chunk_bytes &&
         ggml_gallocr_get_buffer_n_chunks(arena, 0) > 1))
        throw std::logic_error("prefill runtime allocation exceeds interval proof");
    return true;
}
} // namespace luce::common
