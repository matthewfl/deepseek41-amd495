// Bounded 32/64K paged-history oracle and operator timings. No model weights.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
constexpr int dimension = 512, raw_rows = 128, heads = 64, index_heads = 32, keep = 512;
void checked(hipError_t result) { assert(result == hipSuccess); }
struct Context {
    ggml_context *value = ggml_init({4 << 20, nullptr, true});
    ~Context() { ggml_free(value); }
};
struct Buffer {
    ggml_backend_buffer_t value = nullptr;
    ~Buffer() { if (value) ggml_backend_buffer_free(value); }
};
struct Pipeline {
    Context context;
    ggml_cgraph *graph = nullptr;
    ggml_gallocr_t allocator = nullptr;
    ggml_tensor *scores = nullptr, *selected = nullptr, *output = nullptr;
    int gather_end = 0, score_end = 0, topk_end = 0;
    Pipeline(ggml_backend_t backend, ggml_tensor *q, ggml_tensor *iq,
             ggml_tensor *weights, ggml_tensor *raw, ggml_tensor *compressed,
             ggml_tensor *index, ggml_tensor *map, ggml_tensor *mask,
             ggml_tensor *index_mask, int position, bool mapped,
             ggml_tensor *emitted_comp = nullptr, ggml_tensor *emitted_index = nullptr,
             ggml_tensor *emitted_row = nullptr, ggml_tensor *sinks = nullptr) {
        auto *ctx = context.value;
        graph = ggml_new_graph_custom(ctx, 1024, false);
        if (emitted_row) {
            compressed = ggml_set_rows(ctx, compressed, emitted_comp, emitted_row);
            index = ggml_set_rows(ctx, index, emitted_index, emitted_row);
            ggml_build_forward_expand(graph, compressed);
            ggml_build_forward_expand(graph, index);
        }
        ggml_tensor *kv = raw, *keys = index;
        if (!mapped) {
            auto *gathered = ggml_get_rows(ctx, compressed, map);
            kv = ggml_concat(ctx, raw, gathered, 1);
            keys = ggml_cast(ctx, ggml_get_rows(ctx, index, map), GGML_TYPE_F16);
            ggml_build_forward_expand(graph, kv);
            ggml_build_forward_expand(graph, keys);
        }
        gather_end = ggml_graph_n_nodes(graph);
        scores = mapped
            ? ggml_ds4_indexer_score_tokenwise_mapped(ctx, iq, weights, index, map,
                                                       index_mask, position, 4)
            : ggml_ds4_indexer_score_tokenwise(ctx, iq, weights, keys, index_mask, 4);
        ggml_build_forward_expand(graph, scores);
        score_end = ggml_graph_n_nodes(graph);
        selected = ggml_top_k(ctx, scores, keep);
        ggml_build_forward_expand(graph, selected);
        topk_end = ggml_graph_n_nodes(graph);
        output = ggml_flash_attn_ext(ctx, q, kv, kv, mask, 1.f / std::sqrt(512.f), 0, 0);
        ggml_flash_attn_ext_set_prec(output, GGML_PREC_F32);
        if (sinks) ggml_flash_attn_ext_add_sinks(output, sinks);
        ggml_flash_attn_ext_set_ds4_inverse_rope(output, position, 10000.f, 1.f / 16.f,
                                               1.f, 1.f, 32.f, 1.f, 4096, true);
        ggml_flash_attn_ext_set_ds4_sparse(output, raw_rows, raw_rows, -keep, 32);
        ggml_flash_attn_ext_set_ds4_indexer_topk(output, selected);
        if (mapped) ggml_flash_attn_ext_set_ds4_paged_kv(output, compressed, map);
        ggml_set_output(scores);
        ggml_set_output(selected);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        assert(allocator && ggml_gallocr_alloc_graph(allocator, graph));
    }
    ~Pipeline() { if (allocator) ggml_gallocr_free(allocator); }
    void compute(ggml_backend_t backend) {
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    }
    double time(ggml_backend_t backend, int begin, int end) {
        if (begin == end) return 0;
        auto view = ggml_graph_view(graph, begin, end);
        const auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        hipEvent_t first, last;
        checked(hipEventCreate(&first)); checked(hipEventCreate(&last));
        checked(hipEventRecord(first, stream));
        for (int repeat = 0; repeat < 5; ++repeat)
            assert(ggml_backend_graph_compute(backend, &view) == GGML_STATUS_SUCCESS);
        checked(hipEventRecord(last, stream)); checked(hipEventSynchronize(last));
        float milliseconds = 0;
        checked(hipEventElapsedTime(&milliseconds, first, last));
        checked(hipEventDestroy(first)); checked(hipEventDestroy(last));
        return milliseconds / 5;
    }
    void timings(ggml_backend_t backend, const char *name, int context_tokens, bool emitted) {
        const int end = ggml_graph_n_nodes(graph);
        std::fprintf(stderr,
            "history context=%d emit=%d %s transport_ms=%.6f indexer_ms=%.6f topk_ms=%.6f attention_ms=%.6f whole_ms=%.6f arena=%zu\n",
            context_tokens, emitted, name, time(backend, 0, gather_end),
            time(backend, gather_end, score_end), time(backend, score_end, topk_end),
            time(backend, topk_end, end), time(backend, 0, end),
            ggml_gallocr_get_buffer_size(allocator, 0));
    }
};
template<class T> std::vector<T> read(ggml_tensor *tensor) {
    std::vector<T> result(size_t(ggml_nelements(tensor)));
    ggml_backend_tensor_get(tensor, result.data(), 0, result.size() * sizeof(T));
    return result;
}
void check_case(ggml_backend_t backend, int tokens, bool emitted, unsigned seed,
                float query_scale = 1.f) {
    setenv("GGML_CUDA_MLA_STREAM_TOPK", "0", 1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA", "0", 1);
    const int visible = tokens / 4 + int(emitted);
    const int logical = ((visible + 127) / 128) * 128 + 128; // masked bucket tail
    const int pages = (logical + 31) / 32 + 2; // compressed rows per128-token page
    const int physical = pages * 32;
    Context leaves;
    auto *ctx = leaves.value;
    auto *query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dimension, 1, heads);
    auto *iq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, index_heads, 1);
    auto *weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, index_heads, 1);
    auto *sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    auto *raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dimension, raw_rows);
    auto *compressed = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dimension, physical);
    auto *index = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, physical);
    auto *map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, logical);
    auto *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, raw_rows + logical, 1);
    auto *index_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, logical, 1);
    auto *emitted_comp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dimension, 1);
    auto *emitted_index = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    auto *emitted_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    Buffer buffer;
    buffer.value = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer.value);
    std::mt19937 random(seed + tokens + int(emitted));
    std::uniform_real_distribution<float> value(-.25f, .25f);
    for (auto *tensor : {query, iq, weights, sinks, raw, compressed, index}) {
        std::vector<float> values(size_t(ggml_nelements(tensor)));
        for (float &item : values) item = value(random) * (tensor == query ? query_scale : 1.f);
        if (tensor->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half(values.size());
            for (size_t i = 0; i < half.size(); ++i) half[i] = ggml_fp32_to_fp16(values[i]);
            ggml_backend_tensor_set(tensor, half.data(), 0, half.size() * sizeof(half[0]));
        } else ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
    }
    // The current transient row must not acquire an F16 rounding boundary.
    const float current = .123456789f;
    assert(current != ggml_fp16_to_fp32(ggml_fp32_to_fp16(current)));
    ggml_backend_tensor_set(raw, &current, size_t(raw_rows - 1) * dimension * sizeof(float), sizeof(float));
    std::vector<float> appended(dimension, .23456789f), appended_index(128, -.34567891f);
    ggml_backend_tensor_set(emitted_comp, appended.data(), 0, appended.size() * sizeof(float));
    ggml_backend_tensor_set(emitted_index, appended_index.data(), 0, appended_index.size() * sizeof(float));
    std::vector<int32_t> page_order(size_t(pages), 0), rows(size_t(logical), 0);
    std::iota(page_order.begin(), page_order.end(), 0);
    std::shuffle(page_order.begin(), page_order.end(), random);
    for (int i = 0; i < logical; ++i) rows[size_t(i)] = page_order[size_t(i / 32)] * 32 + i % 32;
    ggml_backend_tensor_set(map, rows.data(), 0, rows.size() * sizeof(rows[0]));
    std::vector<float> visibility(size_t(logical), -INFINITY);
    std::fill_n(visibility.begin(), visible, 0.f);
    ggml_backend_tensor_set(index_mask, visibility.data(), 0, visibility.size() * sizeof(float));
    std::vector<ggml_fp16_t> attention_mask(size_t(raw_rows + logical), ggml_fp32_to_fp16(0.f));
    for (int i = 0; i < raw_rows + logical; ++i)
        if (i < 3 || i >= raw_rows + visible) attention_mask[size_t(i)] = ggml_fp32_to_fp16(-INFINITY);
    ggml_backend_tensor_set(mask, attention_mask.data(), 0, attention_mask.size() * sizeof(attention_mask[0]));
    const int64_t physical_append = rows[size_t(visible - 1)];
    ggml_backend_tensor_set(emitted_row, &physical_append, 0, sizeof(physical_append));
    Pipeline old(backend, query, iq, weights, raw, compressed, index, map, mask, index_mask, tokens + int(emitted) * 4, false,
                 emitted ? emitted_comp : nullptr, emitted ? emitted_index : nullptr, emitted ? emitted_row : nullptr, sinks);
    Pipeline mapped(backend, query, iq, weights, raw, compressed, index, map, mask, index_mask, tokens + int(emitted) * 4, true,
                    emitted ? emitted_comp : nullptr, emitted ? emitted_index : nullptr, emitted ? emitted_row : nullptr, sinks);
    const size_t payload = ggml_backend_buffer_get_size(buffer.value) +
        ggml_gallocr_get_buffer_size(old.allocator, 0) +
        ggml_gallocr_get_buffer_size(mapped.allocator, 0);
    assert(payload < size_t(200) << 20);
    std::fprintf(stderr, "bounded fixture live_payload=%zu bytes\n", payload);
    old.compute(backend); mapped.compute(backend);
    if (emitted) {
        ggml_fp16_t stored;
        ggml_backend_tensor_get(compressed, &stored, size_t(physical_append) * dimension * sizeof(stored), sizeof(stored));
        assert(stored == ggml_fp32_to_fp16(appended[0]));
    }
    const auto old_topk = read<int32_t>(old.selected), new_topk = read<int32_t>(mapped.selected);
    assert(old_topk == new_topk);
    for (auto row : new_topk) assert(row >= 0 && row < visible); // IDs remain logical.
    const auto reference = read<float>(old.output), actual = read<float>(mapped.output);
    double error = 0, energy = 0, maximum = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        assert(std::isfinite(actual[i]));
        const double delta = double(actual[i]) - reference[i];
        error += delta * delta; energy += double(reference[i]) * reference[i];
        maximum = std::max(maximum, std::abs(delta));
    }
    const double nmse = error / std::max(energy, 1e-30);
    std::fprintf(stderr, "oracle context=%d emit=%d logical=%d physical=%d topk=exact attention_nmse=%.12g maxabs=%.12g\n",
                 tokens, emitted, logical, physical, nmse, maximum);
    assert(nmse <= 1e-12 && maximum <= 2e-6);
    if (seed == 495 && query_scale == 1.f) {
        old.timings(backend, "gathered", tokens, emitted);
        mapped.timings(backend, "mapped", tokens, emitted);
    }
    // Production numerical policy: F16 Q/K/V/P, F32 accumulation/output.
    // Compare against the same F32 scalar query/raw-ring contract, including
    // nonrepresentable current values, per-head sinks, masks and both RoPEs.
    setenv("GGML_CUDA_MLA_STREAM_TOPK", "1", 1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA", "1", 1);
    const size_t launches = ggml_backend_cuda_get_mla_stream_topk_launch_count();
    mapped.compute(backend);
    assert(ggml_backend_cuda_get_mla_stream_topk_launch_count() > launches);
    assert(read<int32_t>(mapped.selected) == old_topk);
    const auto approximate = read<float>(mapped.output);
    double wmma_error = 0, wmma_maximum = 0, reference_peak = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        assert(std::isfinite(approximate[i]));
        const double delta = double(approximate[i]) - reference[i];
        wmma_error += delta * delta;
        wmma_maximum = std::max(wmma_maximum, std::abs(delta));
        reference_peak = std::max(reference_peak, std::abs(double(reference[i])));
    }
    const double wmma_nmse = wmma_error / std::max(energy, 1e-30);
    const bool stressed = query_scale > 1.f;
    const double nmse_limit = stressed ? 2e-5 : 2e-7;
    const double absolute_limit = stressed ? .01 * reference_peak + 1e-5
                                         : std::max(5e-5, .002 * reference_peak);
    std::fprintf(stderr,
        "wmma context=%d emit=%d seed=%u qscale=%.1f topk=exact dispatched=1 nmse=%.12g maxabs=%.12g peak=%.12g limits=%.12g/%.12g attention_pipeline_ms=%.6f\n",
        tokens, emitted, seed, query_scale, wmma_nmse, wmma_maximum, reference_peak,
        nmse_limit, absolute_limit, mapped.time(backend, 0, ggml_graph_n_nodes(mapped.graph)));
    assert(wmma_nmse <= nmse_limit && wmma_maximum <= absolute_limit);
    // Restore the exact scalar control for malformed-index checks below.
    setenv("GGML_CUDA_MLA_STREAM_TOPK", "0", 1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA", "0", 1);
    // Invalid IDs may occur only in invisible padding. Exercise the scorer's
    // checked-load rule separately: the old get_rows baseline cannot safely
    // dereference malformed IDs. Unmask these entries for the indexer so the
    // bounds check, rather than its visibility mask, must suppress them.
    rows[size_t(logical - 2)] = -1;
    rows[size_t(logical - 1)] = physical;
    visibility[size_t(logical - 2)] = visibility[size_t(logical - 1)] = 0;
    ggml_backend_tensor_set(map, rows.data(), 0, rows.size() * sizeof(rows[0]));
    ggml_backend_tensor_set(index_mask, visibility.data(), 0, visibility.size() * sizeof(float));
    mapped.compute(backend);
    const auto guarded_scores = read<float>(mapped.scores);
    assert(guarded_scores[size_t(logical - 2)] <= -1e20f);
    assert(guarded_scores[size_t(logical - 1)] <= -1e20f);
    assert(read<int32_t>(mapped.selected) == old_topk);
    assert(read<float>(mapped.output) == actual);
    std::fprintf(stderr, "PASS invalid physical index rows suppressed; logical topk/attention unchanged\n");
}
} // namespace
int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    for (int tokens : {32768, 65536})
        for (bool emitted : {false, true})
            for (unsigned seed : {495u, 733u})
                for (float query_scale : {1.f, 8.f, 64.f, 512.f})
                    check_case(backend, tokens, emitted, seed, query_scale);
    ggml_backend_synchronize(backend);
    ggml_backend_free(backend);
}
