#pragma once
#include "deepseek4_paged_cache.h"
#include <cstddef>
#include <stdexcept>
namespace luce::common {
inline size_t paged_mtp_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a)
        throw std::overflow_error("paged MTP memory sum");
    return a + b;
}
inline size_t paged_mtp_multiply(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b)
        throw std::overflow_error("paged MTP memory product");
    return a * b;
}
inline size_t paged_mtp_align(size_t n) { return paged_mtp_add(n, 63) / 64 * 64; }
inline size_t paged_mtp_snapshot_align(size_t n) { return paged_mtp_add(n, 127) / 128 * 128; }
// This is the same payload geometry the paged cache producer allocates: the
// slot's raw/compressor tensors, Engram tokens, then at most ceil(rows/ratio)
// overwritten compressed/index rows from each source layer.
inline size_t plan_paged_mtp_rollback(const DeepSeek4PagedCachePlan &cache,
                                      const std::vector<DeepSeek4LayerGeometry> &layers,
                                      size_t engram_bytes, size_t rows = 5) {
    if (!cache.slots || !rows || rows > 5 || layers.size() != cache.ratios.size() ||
        cache.raw_bytes % cache.slots || cache.state_bytes % cache.slots)
        throw std::invalid_argument("paged MTP rollback metadata geometry");
    size_t bytes = paged_mtp_add(engram_bytes, size_t(cache.raw_bytes / cache.slots));
    bytes = paged_mtp_add(bytes, size_t(cache.state_bytes / cache.slots));
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &layer = layers[i];
        if (layer.ratio != cache.ratios[i])
            throw std::invalid_argument("paged MTP cache/layer mismatch");
        if (!layer.has_comp)
            continue;
        if (!layer.ratio)
            throw std::invalid_argument("paged MTP source ratio");
        const size_t emitted = (rows + layer.ratio - 1) / layer.ratio;
        const size_t width =
            paged_mtp_add(size_t(layer.head_dim), layer.has_index ? size_t(layer.index_dim) : 0);
        bytes = paged_mtp_add(bytes, paged_mtp_multiply(paged_mtp_multiply(emitted, width), 2));
    }
    const size_t state = paged_mtp_add(engram_bytes,
        paged_mtp_add(size_t(cache.raw_bytes / cache.slots),
                      size_t(cache.state_bytes / cache.slots)));
    return paged_mtp_add(paged_mtp_snapshot_align(bytes),
        paged_mtp_multiply(rows - 1, paged_mtp_snapshot_align(state)));
}
inline size_t plan_paged_mtp_journal_images(size_t layers,size_t experts,size_t tail_bytes) {
    return paged_mtp_multiply(4,paged_mtp_multiply(layers,
        paged_mtp_add(paged_mtp_multiply(2*sizeof(uint64_t),experts),tail_bytes)));
}
struct PagedMtpTargetMemoryLayout {
    size_t rollback = 0, journals, embeddings, logits, features, tables, rows, total;
    PagedMtpTargetMemoryLayout(size_t rollback_bytes, size_t embedding, size_t vocabulary,
                               size_t capture, size_t table_stride, size_t row_control_bytes,
                               size_t journal_image_bytes = 0) {
        if (!embedding || !vocabulary || !capture || !table_stride || !row_control_bytes)
            throw std::invalid_argument("paged MTP target scratch geometry");
        journals = paged_mtp_snapshot_align(rollback_bytes);
        embeddings = paged_mtp_align(paged_mtp_add(journals,journal_image_bytes));
        logits = paged_mtp_align(
            paged_mtp_add(embeddings, paged_mtp_multiply(5 * sizeof(float), embedding)));
        features = paged_mtp_align(
            paged_mtp_add(logits, paged_mtp_multiply(5 * sizeof(float), vocabulary)));
        tables = paged_mtp_align(paged_mtp_add(
            features,
            paged_mtp_multiply(paged_mtp_multiply(5 * sizeof(float), embedding), capture)));
        rows = paged_mtp_align(
            paged_mtp_add(tables, paged_mtp_multiply(5 * sizeof(int32_t), table_stride)));
        total = paged_mtp_align(paged_mtp_add(rows, paged_mtp_multiply(5, row_control_bytes)));
    }
};
} // namespace luce::common
