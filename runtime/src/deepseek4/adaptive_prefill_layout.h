#pragma once
#include "deepseek4_internal.h"
#include "paged_target_feature_layout.h"
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-layout.h"
#include <array>
#include <stdexcept>
#include <pthread.h>

namespace luce::common {
inline constexpr size_t adaptive_prefill_reader_stack_size = size_t(1) << 20;
inline size_t adaptive_prefill_reader_stack_charge() {
    pthread_attr_t attributes;
    if (pthread_attr_init(&attributes) != 0)
        throw std::runtime_error("prefill reader stack geometry unavailable");
    size_t guard = 0;
    const int result = pthread_attr_getguardsize(&attributes, &guard);
    pthread_attr_destroy(&attributes);
    if (result != 0 || guard > SIZE_MAX - adaptive_prefill_reader_stack_size)
        throw std::runtime_error("prefill reader guard geometry unavailable");
    return adaptive_prefill_reader_stack_size + guard;
}
// Shared by the physical stager and its non-executing owner planner.
struct AdaptivePrefillChunkLayout {
    size_t journal_stride_words = 0;
    size_t embedding_bytes = 0, hc_bytes = 0, journal_bytes = 0;
    size_t epoch_bytes = 0, range_bytes = 0;
    size_t cpu_payload_bytes = 0, tensor_metadata_bytes = 0;
};
inline size_t prefill_owner_sum(size_t a, size_t b) {
    if (a > SIZE_MAX - b) throw std::overflow_error("prefill owner size overflow");
    return a + b;
}
inline AdaptivePrefillChunkLayout adaptive_prefill_chunk_layout(
        const DeepSeek4Weights &w, int rows) {
    if (rows < 6 || rows > 8192 || w.n_layer < 1 || w.n_layer > 128 ||
        w.n_embd != 5120 || w.n_hc != 4 || w.n_expert_used != 6 || w.n_expert < 1)
        throw std::invalid_argument("unsupported adaptive prefill owner geometry");
    AdaptivePrefillChunkLayout out;
    out.journal_stride_words = prefill_owner_sum(
        paged_feature_product(2, size_t(w.n_expert)), sizeof(ds41_sample_tail) / 8);
    out.embedding_bytes = paged_feature_product(size_t(rows), size_t(w.n_embd) * 4);
    out.hc_bytes = paged_feature_product(size_t(rows), 28 * 4);
    out.journal_bytes = paged_feature_product(
        paged_feature_product(size_t(w.n_layer), out.journal_stride_words), 8);
    out.epoch_bytes = paged_feature_product(size_t(w.n_layer), 8);
    out.range_bytes = paged_feature_product(size_t(w.n_layer), 16);
    for (size_t n : {out.embedding_bytes, out.hc_bytes, out.journal_bytes,
                     out.epoch_bytes, out.range_bytes, size_t(16)})
        out.cpu_payload_bytes = prefill_owner_sum(out.cpu_payload_bytes, n);
    out.tensor_metadata_bytes = prefill_owner_sum(
        paged_feature_product(size_t(w.n_layer + 12), ggml_tensor_overhead()), 4096);
    return out;
}
struct AdaptivePrefillChunkTensors {
    ggml_tensor *residual = nullptr, *journal = nullptr, *epochs = nullptr;
    ggml_tensor *ranges = nullptr, *status = nullptr, *initial_input = nullptr;
    ggml_tensor *initial_residual = nullptr;
    std::array<ggml_tensor *, 128> layer_journals{};
};
inline AdaptivePrefillChunkTensors define_adaptive_prefill_chunk_tensors(
        ggml_context *ctx, const DeepSeek4Weights &w, int rows,
        const AdaptivePrefillChunkLayout &layout) {
    if (!ctx || layout.journal_stride_words != adaptive_prefill_chunk_layout(w, rows).journal_stride_words)
        throw std::invalid_argument("invalid adaptive prefill tensor layout");
    AdaptivePrefillChunkTensors out;
    out.residual = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd * w.n_hc, rows);
    out.journal = ggml_new_tensor_1d(ctx, GGML_TYPE_I64,
        int64_t(layout.journal_stride_words) * w.n_layer);
    out.epochs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, w.n_layer);
    out.ranges = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, w.n_layer * 2);
    out.status = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    for (int layer = 0; layer < w.n_layer; ++layer)
        out.layer_journals[size_t(layer)] = ggml_view_1d(ctx, out.journal,
            layout.journal_stride_words, size_t(layer) * layout.journal_stride_words * 8);
    out.initial_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w.n_embd, 1, rows);
    out.initial_residual = ggml_reshape_3d(ctx, out.residual, w.n_embd, w.n_hc, rows);
    return out;
}
} // namespace luce::common
