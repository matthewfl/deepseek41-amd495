#pragma once
#include <stddef.h>
#include <stdint.h>
// All offsets are 256-byte aligned, relative to the backing result tensor.
// The public result is its initial [final_k,tokens] I32 view.
struct ggml_ds41_indexer_layout {
    size_t approximate, sorted_scores, sorted_ids, arange;
    size_t exact_scores, exact_sorted_scores, exact_sorted_ids, allowed, temporary;
    size_t temporary_bytes, bytes;
};
static inline size_t ggml_ds41_indexer_align(size_t value) {
    return (value + 255u) & ~(size_t)255u;
}
static inline struct ggml_ds41_indexer_layout
ggml_ds41_indexer_layout_make(int rows, int heads, int tokens, int shortlist, int final_k) {
    struct ggml_ds41_indexer_layout result;
    size_t next = ggml_ds41_indexer_align((size_t)final_k * tokens * 4);
#define DS41_INDEXER_SLOT(field, count, element)                                                   \
    result.field = next;                                                                           \
    next = ggml_ds41_indexer_align(next + (size_t)(count) * (element))
    DS41_INDEXER_SLOT(approximate, (size_t)rows * tokens, 4);
    DS41_INDEXER_SLOT(sorted_scores, (size_t)rows * tokens, 4);
    DS41_INDEXER_SLOT(sorted_ids, (size_t)rows * tokens, 4);
    DS41_INDEXER_SLOT(arange, rows, 4);
    DS41_INDEXER_SLOT(exact_scores, (size_t)shortlist * tokens, 4);
    DS41_INDEXER_SLOT(exact_sorted_scores, (size_t)shortlist * tokens, 4);
    DS41_INDEXER_SLOT(exact_sorted_ids, (size_t)shortlist * tokens, 4);
    DS41_INDEXER_SLOT(allowed, (size_t)rows * tokens, 1);
    result.temporary_bytes = (size_t)rows * 64 + (1u << 20);
    const size_t query_bytes = (size_t)heads * 128 * tokens * sizeof(float);
    if (query_bytes > result.temporary_bytes)
        result.temporary_bytes = query_bytes;
    DS41_INDEXER_SLOT(temporary, result.temporary_bytes, 1);
#undef DS41_INDEXER_SLOT
    result.bytes = next;
    return result;
}
