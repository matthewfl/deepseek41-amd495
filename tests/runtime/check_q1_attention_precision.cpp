// Diagnostic only: existing q1 attention precision/dispatch variants.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
namespace {
constexpr int width = 512, heads = 64, raw_count = 128, selected_count = 512;
struct Graph {
    ggml_context *ctx = ggml_init({1 << 20, nullptr, true});
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_gallocr_t alloc = nullptr;
    ggml_tensor *output = nullptr;
    int attention_begin = 0;
    Graph(ggml_backend_t backend, ggml_tensor *q, ggml_tensor *raw, ggml_tensor *comp,
          ggml_tensor *ids, ggml_tensor *compact_ids, ggml_tensor *full_mask,
          ggml_tensor *compact_mask, ggml_tensor *sinks, int variant,
          int compressed_count, int position, ggml_tensor *emitted = nullptr,
          ggml_tensor *emitted_row = nullptr) {
        if (emitted_row) {
            comp = ggml_set_rows(ctx, comp, emitted, emitted_row);
            ggml_build_forward_expand(graph, comp);
        }
        ggml_tensor *kv = raw, *mask = full_mask, *selection = ids;
        ggml_tensor *segment = nullptr, *tail = nullptr;
        if (variant == 0) {
            kv = ggml_concat(ctx, raw, ggml_cast(ctx, comp, GGML_TYPE_F32), 1);
        } else if (variant == 1) {
            kv = ggml_cast(ctx, raw, GGML_TYPE_F16);
            segment = ggml_view_2d(ctx, comp, width, compressed_count - 1, comp->nb[1], 0);
            tail = ggml_view_2d(ctx, comp, width, 1, comp->nb[1], (compressed_count - 1) * comp->nb[1]);
        } else {
            auto *chosen = ggml_get_rows(ctx, comp, ids);
            if (variant != 4) chosen = ggml_cast(ctx, chosen, GGML_TYPE_F16);
            kv = ggml_concat(ctx, variant == 4 ? raw : ggml_cast(ctx, raw, GGML_TYPE_F16), chosen, 1);
            mask = compact_mask;
            selection = compact_ids;
        }
        ggml_build_forward_expand(graph, kv);
        attention_begin = ggml_graph_n_nodes(graph);
        output = ggml_flash_attn_ext(ctx, q, kv, kv, mask, 1.f / std::sqrt(512.f), 0, 0);
        ggml_flash_attn_ext_set_prec(output, GGML_PREC_F32);
        ggml_flash_attn_ext_set_ds4_sparse(output, raw_count, raw_count, -selected_count, 32);
        ggml_flash_attn_ext_set_ds4_indexer_topk(output, selection);
        if (segment) ggml_flash_attn_ext_set_ds4_kv_segments(output, segment, tail);
        ggml_flash_attn_ext_add_sinks(output, sinks);
        ggml_flash_attn_ext_set_ds4_inverse_rope(output, position, 10000.f, 1.f / 16.f,
                                               1.f, 1.f, 32.f, 1.f, 4096, true);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        assert(alloc && ggml_gallocr_alloc_graph(alloc, graph));
    }
    ~Graph() { ggml_gallocr_free(alloc); ggml_free(ctx); }
    void run(ggml_backend_t backend) {
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    }
    double milliseconds(ggml_backend_t backend, int begin, int end) {
        if (begin == end) return 0;
        auto view = ggml_graph_view(graph, begin, end);
        hipEvent_t start, finish;
        assert(hipEventCreate(&start) == hipSuccess && hipEventCreate(&finish) == hipSuccess);
        auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        assert(hipEventRecord(start, stream) == hipSuccess);
        for (int i = 0; i < 10; ++i)
            assert(ggml_backend_graph_compute(backend, &view) == GGML_STATUS_SUCCESS);
        assert(hipEventRecord(finish, stream) == hipSuccess);
        assert(hipEventSynchronize(finish) == hipSuccess);
        float elapsed = 0;
        assert(hipEventElapsedTime(&elapsed, start, finish) == hipSuccess);
        assert(hipEventDestroy(start) == hipSuccess);
        assert(hipEventDestroy(finish) == hipSuccess);
        return elapsed / 10;
    }
    std::vector<float> read() {
        std::vector<float> values(size_t(ggml_nelements(output)));
        ggml_backend_tensor_get(output, values.data(), 0, values.size() * sizeof(float));
        return values;
    }
};
void report(const char *name, const std::vector<float> &reference, const std::vector<float> &actual) {
    double energy = 0, error = 0, maximum = 0, peak = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        assert(std::isfinite(actual[i]));
        const double difference = double(actual[i]) - reference[i];
        energy += double(reference[i]) * reference[i]; error += difference * difference;
        maximum = std::max(maximum, std::abs(difference)); peak = std::max(peak, std::abs(double(reference[i])));
    }
    std::fprintf(stderr, "precision %s nmse=%.12g relative_rms=%.12g maxabs=%.12g reference_peak=%.12g\n",
                 name, error / std::max(energy, 1e-30), std::sqrt(error / std::max(energy, 1e-30)), maximum, peak);
}
}
void check_case(ggml_backend_t backend, int position, bool append, unsigned seed) {
    const int compressed_count = position / 4 + int(append);
    std::fprintf(stderr, "CASE context=%d append=%d seed=%u\n", position, append, seed);
    auto ctx = ggml_init({1 << 20, nullptr, true}); assert(ctx);
    auto *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, heads);
    auto *raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, raw_count);
    auto *comp = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, compressed_count);
    auto *sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    auto *ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, selected_count);
    auto *compact_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, selected_count);
    auto *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, raw_count + compressed_count, 1);
    auto *compact_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, raw_count + selected_count, 1);
    auto *emitted = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto *emitted_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend); assert(buffer);
    std::vector<float> emitted_values(width, .23456789f);
    const int64_t final_row = compressed_count - 1;
    ggml_backend_tensor_set(emitted, emitted_values.data(), 0, emitted_values.size() * 4);
    ggml_backend_tensor_set(emitted_row, &final_row, 0, sizeof(final_row));
    std::mt19937 random(seed);
    std::normal_distribution<float> value(0.f, .25f);
    for (auto *tensor : {q, raw, comp, sinks}) {
        std::vector<float> values(size_t(ggml_nelements(tensor)));
        for (auto &item : values) item = value(random);
        if (tensor->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half(values.size());
            for (size_t i = 0; i < values.size(); ++i) half[i] = ggml_fp32_to_fp16(values[i]);
            ggml_backend_tensor_set(tensor, half.data(), 0, half.size() * 2);
        } else ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * 4);
    }
    std::vector<int32_t> selection(selected_count), compact_selection(selected_count);
    for (int i = 0; i < selected_count; ++i) { selection[size_t(i)] = int(int64_t(i) * (compressed_count - 1) / (selected_count - 1)); compact_selection[size_t(i)] = i; }
    ggml_backend_tensor_set(ids, selection.data(), 0, selection.size() * 4);
    ggml_backend_tensor_set(compact_ids, compact_selection.data(), 0, compact_selection.size() * 4);
    std::vector<ggml_fp16_t> full(size_t(raw_count + compressed_count), ggml_fp32_to_fp16(0.f));
    for (int i = 0; i < raw_count + compressed_count; ++i)
        if (i < 3 || i % 17 == 0) full[size_t(i)] = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> small(size_t(raw_count + selected_count));
    std::copy_n(full.begin(), raw_count, small.begin());
    for (int i = 0; i < selected_count; ++i) small[size_t(raw_count + i)] = full[size_t(raw_count + selection[size_t(i)])];
    ggml_backend_tensor_set(mask, full.data(), 0, full.size() * 2);
    ggml_backend_tensor_set(compact_mask, small.data(), 0, small.size() * 2);
    std::vector<float> reference;
    {
        Graph baseline(backend, q, raw, comp, ids, compact_ids, mask, compact_mask, sinks, 0, compressed_count, position,
                       append ? emitted : nullptr, append ? emitted_row : nullptr);
        setenv("GGML_CUDA_MLA_STREAM_TOPK", "0", 1);
        baseline.run(backend); reference = baseline.read();
        std::fprintf(stderr, "timing F32_scalar attention_ms=%.6f staging_ms=%.6f\n",
            baseline.milliseconds(backend, baseline.attention_begin, ggml_graph_n_nodes(baseline.graph)),
            baseline.milliseconds(backend, 0, baseline.attention_begin));
    }
    std::vector<float> rounded_reference;
    for (int variant : {1, 2, 4, 3}) {
        Graph diagnostic(backend, q, raw, comp, ids, compact_ids, mask, compact_mask, sinks, variant, compressed_count, position,
                         append ? emitted : nullptr, append ? emitted_row : nullptr);
        setenv("GGML_CUDA_MLA_STREAM_TOPK", variant == 3 ? "1" : "0", 1);
        setenv("GGML_CUDA_MLA_STREAM_WMMA", "1", 1);
        const size_t before = ggml_backend_cuda_get_mla_stream_topk_launch_count();
        diagnostic.run(backend);
        const auto actual = diagnostic.read();
        const char *name = variant == 1 ? "F16_segmented_current_rounded"
            : variant == 2 ? "F16_selected640_scalar"
            : variant == 4 ? "F32_selected640_scalar" : "F16_selected640_WMMA_requested";
        const size_t launches = ggml_backend_cuda_get_mla_stream_topk_launch_count() - before;
        report(name, reference, actual);
        if (variant == 1) rounded_reference = actual;
        if (variant == 2) assert(actual == rounded_reference);
        if (variant == 4) assert(actual == reference);
        std::fprintf(stderr, "timing %s attention_ms=%.6f staging_ms=%.6f stream_launches=%zu\n", name,
            diagnostic.milliseconds(backend, diagnostic.attention_begin, ggml_graph_n_nodes(diagnostic.graph)),
            diagnostic.milliseconds(backend, 0, diagnostic.attention_begin),
            launches);
    }
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
}
int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    auto backend = ggml_backend_cuda_init(0); assert(backend);
    for (int position : {32768, 65536})
        for (bool append : {false, true})
            for (unsigned seed : {495u, 733u}) check_case(backend, position, append, seed);
    ggml_backend_free(backend);
}
