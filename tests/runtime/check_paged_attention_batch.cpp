#include "deepseek4/paged_attention_mask.h"
// Existing mapped WMMA: consecutive query batching, without model weights.
// Each control contains all q attention nodes in one backend graph compute.
// Event timings are warm ten-iteration means, including staged raw-row assembly;
// they do not model cross-layer cold-L2 behavior or predict full-model throughput.
// The union preserves absolute query RoPE positions and masks future rows. Raw
// keys are already position-encoded; their position is not inferred from shape.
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
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr int dim = 512, heads = 64, window = 128, keep = 512;
constexpr double maximum_nmse = 1e-6, maximum_absolute_error = 1e-5;
void checked(hipError_t status) { assert(status == hipSuccess); }
struct Context {
    ggml_context *ctx = ggml_init({4 << 20, nullptr, true});
    ~Context() { ggml_free(ctx); }
};
struct Buffer {
    ggml_backend_buffer_t value = nullptr;
    ~Buffer() { if (value) ggml_backend_buffer_free(value); }
};
template<class T> void write(ggml_tensor *tensor, const std::vector<T> &data) {
    assert(ggml_nbytes(tensor) == data.size() * sizeof(T));
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size() * sizeof(T));
}
float random_value(size_t index, unsigned seed) {
    uint32_t x = uint32_t(index) + seed * 0x9e3779b9u;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    return (float(x & 65535u) / 65535.f - .5f) * .4f;
}
struct Inputs {
    Context context;
    Buffer buffer;
    int q, position, ratio, logical, union_rows;
    ggml_tensor *query, *raw_bank, *current, *compressed, *map, *selected, *mask, *sinks;
    ggml_tensor *union_indices, *union_current_rows, *cropped_current_row;
    std::vector<ggml_tensor *> cropped_indices, cropped_masks;
    std::vector<float> current_values;
    std::vector<int32_t> physical_map;
    Inputs(ggml_backend_t backend, int width, int tokens, int compression, int overlap,
           unsigned seed, float scale)
        : q(width), position(tokens + (seed % 2 ? compression - 1 : 0)), ratio(compression),
          logical((position + q) / ratio + 4), union_rows(window - 1 + q) {
        auto *ctx = context.ctx;
        const int page_rows = 128 / ratio;
        const int pages = (logical + page_rows - 1) / page_rows + 1;
        query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, q, heads);
        raw_bank = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dim, union_rows);
        current = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, q);
        compressed = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dim, pages * page_rows);
        map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, logical);
        selected = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, keep, q);
        mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, union_rows + logical, q);
        sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
        union_indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, union_rows);
        union_current_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, q);
        cropped_current_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        for (int t = 0; t < q; ++t) {
            cropped_indices.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, window));
            cropped_masks.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F16,
                window + (position + t + 1) / ratio, 1));
        }
        buffer.value = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buffer.value);
        std::vector<float> queries(size_t(dim) * q * heads), sink_values(heads);
        for (size_t i = 0; i < queries.size(); ++i) queries[i] = random_value(i, seed + 1) * scale;
        for (int h = 0; h < heads; ++h) sink_values[size_t(h)] = random_value(h, seed + 2) * 8;
        current_values.resize(size_t(dim) * q);
        for (size_t i = 0; i < current_values.size(); ++i) current_values[i] = random_value(i, seed + 3);
        std::vector<ggml_fp16_t> raw(size_t(dim) * union_rows), cache(size_t(dim) * pages * page_rows);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = ggml_fp32_to_fp16(random_value(i, seed + 4));
        for (int t = 0; t < q; ++t)
            for (int d = 0; d < dim; ++d)
                raw[size_t(window - 1 + t) * dim + d] = ggml_fp32_to_fp16(current_values[size_t(t) * dim + d]);
        for (size_t i = 0; i < cache.size(); ++i) cache[i] = ggml_fp32_to_fp16(random_value(i, seed + 5));
        std::vector<int> page_order(size_t(pages), 0);
        std::iota(page_order.begin(), page_order.end(), 0);
        std::mt19937 rng(seed + 6); std::shuffle(page_order.begin(), page_order.end(), rng);
        physical_map.resize(size_t(logical));
        for (int i = 0; i < logical; ++i) physical_map[size_t(i)] = page_order[size_t(i / page_rows)] * page_rows + i % page_rows;
        std::vector<int32_t> choices(size_t(keep) * q), indices(size_t(union_rows), 0);
        std::iota(indices.begin(), indices.end(), 0);
        std::vector<int64_t> current_rows(size_t(q), 0);
        const int common = keep * overlap / 100;
        for (int t = 0; t < q; ++t) {
            const int visible = (position + t + 1) / ratio;
            current_rows[size_t(t)] = window - 1 + t;
            for (int k = 0; k < keep; ++k)
                choices[size_t(t) * keep + k] = k < common ? k : common + t * keep + k;
            // Select every potentially just-emitted row across q<=5, then
            // explicitly select permanently future map padding as well.
            for (int j = 0; j < 4; ++j)
                choices[size_t(t) * keep + keep - 3 - j] = (position + q) / ratio - 1 - j;
            choices[size_t(t) * keep + keep - 2] = logical - 2;
            choices[size_t(t) * keep + keep - 1] = logical - 1;
            std::shuffle(choices.begin() + size_t(t) * keep, choices.begin() + size_t(t + 1) * keep, rng);
            std::vector<int32_t> crop_indices(window);
            std::iota(crop_indices.begin(), crop_indices.end(), t);
            write(cropped_indices[size_t(t)], crop_indices);
            std::vector<ggml_fp16_t> crop_mask(size_t(window + visible), ggml_fp32_to_fp16(0));
            write(cropped_masks[size_t(t)], crop_mask);
        }
        std::vector<ggml_fp16_t> masks(size_t(union_rows + logical) * q, ggml_fp32_to_fp16(-INFINITY));
        for (int t = 0; t < q; ++t) {
            const size_t start = size_t(t) * (union_rows + logical);
            for (int i = t; i < t + window; ++i) masks[start + i] = ggml_fp32_to_fp16(0);
            for (int i = 0; i < (position + t + 1) / ratio; ++i)
                masks[start + union_rows + i] = ggml_fp32_to_fp16(0);
        }
        write(query, queries); write(raw_bank, raw); write(current, current_values);
        write(compressed, cache); write(map, physical_map); write(selected, choices);
        write(mask, masks); write(sinks, sink_values); write(union_indices, indices);
        write(union_current_rows, current_rows); write(cropped_current_row, std::vector<int64_t>{window - 1});
    }
};
struct Pipeline {
    Context context;
    ggml_cgraph *graph;
    ggml_gallocr_t allocator;
    std::vector<ggml_tensor *> outputs;
    int assembly_end;
    ggml_tensor *assembled_mask=nullptr,*reference_mask=nullptr;
    Pipeline(ggml_backend_t backend, Inputs &in, bool batch, bool cropped, bool rope = true, bool legacy_mask = false) {
        auto *ctx = context.ctx;
        graph = ggml_new_graph_custom(ctx, 1024, false);
        std::vector<ggml_tensor *> raw;
        if (cropped) {
            for (int t = 0; t < in.q; ++t) {
                auto *one = ggml_view_2d(ctx, in.current, dim, 1, in.current->nb[1], size_t(t) * in.current->nb[1]);
                auto *staged = ggml_set_rows(ctx, ggml_get_rows(ctx, in.raw_bank, in.cropped_indices[size_t(t)]), one, in.cropped_current_row);
                raw.push_back(staged); ggml_build_forward_expand(graph, staged);
            }
        } else {
            auto *staged = ggml_set_rows(ctx, ggml_get_rows(ctx, in.raw_bank, in.union_indices), in.current, in.union_current_rows);
            raw.push_back(staged); ggml_build_forward_expand(graph, staged);
        }
        assembly_end = ggml_graph_n_nodes(graph);
        if(batch) {
            auto *scalar=ggml_cont(ctx,ggml_view_1d(ctx,in.query,1,0));
            scalar=ggml_scale_bias(ctx,scalar,0.f,-INFINITY);
            assembled_mask=luce::common::paged_attention_consecutive_mask(ctx,in.cropped_masks,window,in.logical,scalar);
            if(legacy_mask) {
                ggml_tensor *joined=nullptr;
                const auto hidden=[&](int64_t rows) {
                    return ggml_repeat(ctx,scalar,ggml_new_tensor_2d(ctx,GGML_TYPE_F32,rows,1));
                };
                for(int t=0;t<in.q;++t) {
                    auto *mask=ggml_cast(ctx,in.cropped_masks[size_t(t)],GGML_TYPE_F32);
                    auto *raw=ggml_view_2d(ctx,mask,window,1,mask->nb[1],0);
                    if(t)raw=ggml_concat(ctx,hidden(t),raw,0);
                    if(t+1<in.q)raw=ggml_concat(ctx,raw,hidden(in.q-t-1),0);
                    const int64_t present=mask->ne[0]-window;
                    auto *comp=ggml_view_2d(ctx,mask,present,1,mask->nb[1],window*sizeof(float));
                    if(present<in.logical)comp=ggml_concat(ctx,comp,hidden(in.logical-present),0);
                    mask=ggml_concat(ctx,raw,comp,0);
                    joined=joined?ggml_concat(ctx,joined,mask,1):mask;
                }
                assembled_mask=ggml_cast(ctx,joined,GGML_TYPE_F16);
            }
            reference_mask=in.mask;
            ggml_set_output(assembled_mask);
        }
        for (int t = 0; t < (batch ? 1 : in.q); ++t) {
            const int count = batch ? in.q : 1;
            auto *q = batch ? in.query : ggml_view_3d(ctx, in.query, dim, 1, heads,
                in.query->nb[1], in.query->nb[2], size_t(t) * in.query->nb[1]);
            auto *kv = cropped ? raw[size_t(t)] : raw[0];
            auto *map = cropped ? ggml_view_1d(ctx, in.map, (in.position + t + 1) / in.ratio, 0) : in.map;
            auto *mask = cropped ? in.cropped_masks[size_t(t)] : batch ? assembled_mask
                : ggml_view_2d(ctx, in.mask, in.union_rows + in.logical, 1, in.mask->nb[1], size_t(t) * in.mask->nb[1]);
            auto *topk = batch ? in.selected : ggml_view_2d(ctx, in.selected, keep, 1,
                in.selected->nb[1], size_t(t) * in.selected->nb[1]);
            auto *out = ggml_flash_attn_ext(ctx, q, kv, kv, mask, 1.f / std::sqrt(float(dim)), 0, 0);
            ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
            ggml_flash_attn_ext_add_sinks(out, in.sinks);
            if (rope) ggml_flash_attn_ext_set_ds4_inverse_rope(out, in.position + t, 10000.f, 1.f / 16.f,
                1.f, 1.f, 32.f, 1.f, 4096, true);
            ggml_flash_attn_ext_set_ds4_sparse(out, cropped ? window : in.union_rows, window, -keep, 32);
            ggml_flash_attn_ext_set_ds4_indexer_topk(out, topk);
            ggml_flash_attn_ext_set_ds4_paged_kv(out, in.compressed, map);
            ggml_set_output(out); ggml_build_forward_expand(graph, out); outputs.push_back(out);
            assert(out->ne[2] == count);
        }
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        assert(allocator && ggml_gallocr_alloc_graph(allocator, graph));
    }
    ~Pipeline() { ggml_gallocr_free(allocator); }
    std::vector<float> compute(ggml_backend_t backend) {
        const auto before = ggml_backend_cuda_get_mla_stream_topk_launch_count();
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        assert(ggml_backend_cuda_get_mla_stream_topk_launch_count() == before + outputs.size());
        if(assembled_mask) {
            std::vector<ggml_fp16_t> actual(ggml_nelements(assembled_mask)),gold(actual.size());
            ggml_backend_tensor_get(assembled_mask,actual.data(),0,ggml_nbytes(assembled_mask));
            ggml_backend_tensor_get(reference_mask,gold.data(),0,ggml_nbytes(reference_mask));
            assert(actual==gold);
        }
        std::vector<float> result;
        for (auto *out : outputs) {
            const size_t offset = result.size(); result.resize(offset + ggml_nelements(out));
            ggml_backend_tensor_get(out, result.data() + offset, 0, ggml_nbytes(out));
        }
        return result;
    }
    struct Timing { double event_ms, wall_ms; };
    Timing scheduling_time(ggml_backend_t backend, int iterations) {
        // Stream events measure the entire graph interval, including gaps in
        // host submission. They are not summed isolated kernel durations.
        const auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        hipEvent_t first, last; checked(hipEventCreate(&first)); checked(hipEventCreate(&last));
        checked(hipStreamSynchronize(stream));
        const auto started = std::chrono::steady_clock::now();
        checked(hipEventRecord(first, stream));
        for (int i = 0; i < iterations; ++i)
            assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        checked(hipEventRecord(last, stream)); checked(hipEventSynchronize(last));
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count() / iterations;
        float ms = 0; checked(hipEventElapsedTime(&ms, first, last));
        checked(hipEventDestroy(first)); checked(hipEventDestroy(last));
        return {double(ms) / iterations, wall_ms};
    }
    double time(ggml_backend_t backend, bool assembly_only) {
        auto view = ggml_graph_view(graph, 0, assembly_only ? assembly_end : ggml_graph_n_nodes(graph));
        const auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        hipEvent_t first, last; checked(hipEventCreate(&first)); checked(hipEventCreate(&last));
        checked(hipEventRecord(first, stream));
        for (int i = 0; i < 10; ++i) assert(ggml_backend_graph_compute(backend, &view) == GGML_STATUS_SUCCESS);
        checked(hipEventRecord(last, stream)); checked(hipEventSynchronize(last));
        float ms = 0; checked(hipEventElapsedTime(&ms, first, last));
        checked(hipEventDestroy(first)); checked(hipEventDestroy(last)); return ms / 10;
    }
};
void compare(const std::vector<float> &gold, const std::vector<float> &actual, bool exact,
             double &worst_nmse, double &worst_absolute) {
    assert(gold.size() == actual.size());
    double error = 0, norm = 0, absolute = 0;
    for (size_t i = 0; i < gold.size(); ++i) {
        assert(std::isfinite(gold[i]) && std::isfinite(actual[i]));
        const double difference = double(gold[i]) - actual[i];
        error += difference * difference; norm += double(gold[i]) * gold[i];
        absolute = std::max(absolute, std::abs(difference));
        if (exact) assert(gold[i] == actual[i]);
    }
    const double nmse = error / std::max(norm, 1e-30);
    worst_nmse = std::max(worst_nmse, nmse); worst_absolute = std::max(worst_absolute, absolute);
    assert(nmse <= maximum_nmse && absolute <= maximum_absolute_error);
}
void run(ggml_backend_t backend, int q, int tokens, int ratio, int overlap, unsigned seed, int paged_groups) {
    const float scale = seed ? 512.f : 1.f;
    Inputs in(backend, q, tokens, ratio, overlap, seed, scale);
    // Begin immediately before an emission on the odd seed. q5/ratio4 must
    // span two compressed emissions, with a 132-row raw union.
    if (q == 5 && ratio == 4 && seed % 2) {
        assert((in.position + q) / ratio - in.position / ratio == 2);
        assert(in.union_rows == 132);
    }
    Pipeline original(backend, in, false, true), same(backend, in, false, false), batch(backend, in, true, false);
    // Scheduling screens retain HEAD2 as the serial reference. Split-KV
    // lifecycle checks use HEAD1 for both serial and batched candidate paths.
    const char * reference_groups = std::getenv("DS41_ATTENTION_SPLIT_VALIDATION") ? "1" : "2";
    setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS", reference_groups, 1);
    const auto gold = original.compute(backend), same_output = same.compute(backend);
    const auto candidate_groups = std::to_string(paged_groups);
    setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS", candidate_groups.c_str(), 1);
    const auto output = batch.compute(backend);
    double nmse = 0, absolute = 0;
    compare(same_output, output, true, nmse, absolute);
    compare(gold, output, false, nmse, absolute);
    // Poison selected-but-masked future compressed rows and the last raw row.
    // Earlier outputs must not observe either future value source.
    std::vector<ggml_fp16_t> poison(dim, ggml_fp32_to_fp16(32.f));
    for (int logical = in.logical - 2; logical < in.logical; ++logical)
        ggml_backend_tensor_set(in.compressed, poison.data(), size_t(in.physical_map[size_t(logical)]) * dim * 2, dim * 2);
    const auto no_future = batch.compute(backend);
    compare(output, no_future, true, nmse, absolute);
    // Poison each compressed row emitted after the first query, rather than
    // only permanently masked map padding. Earlier query columns must retain
    // their original output even when the row is visible to a later query.
    const size_t output_column = size_t(dim) * heads;
    for (int logical = (in.position + 1) / ratio; logical < (in.position + q) / ratio; ++logical) {
        const size_t offset = size_t(in.physical_map[size_t(logical)]) * dim * sizeof(ggml_fp16_t);
        std::vector<ggml_fp16_t> saved(dim);
        ggml_backend_tensor_get(in.compressed, saved.data(), offset, saved.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(in.compressed, poison.data(), offset, poison.size() * sizeof(ggml_fp16_t));
        const auto no_compressed_future = batch.compute(backend);
        int earlier_queries = 0;
        while (earlier_queries < q && (in.position + earlier_queries + 1) / ratio <= logical)
            ++earlier_queries;
        assert(earlier_queries > 0 && earlier_queries < q);
        assert(std::equal(output.begin(), output.begin() + size_t(earlier_queries) * output_column,
                          no_compressed_future.begin()));
        ggml_backend_tensor_set(in.compressed, saved.data(), offset, saved.size() * sizeof(ggml_fp16_t));
    }
    // Every later raw query is a future source for all preceding columns.
    // q4/q5 exercise the interior boundaries as well as the final union row.
    std::vector<float> future(dim, 32.f);
    for (int t = 1; t < q; ++t) {
        ggml_backend_tensor_set(in.current, future.data(), size_t(t) * dim * sizeof(float), dim * sizeof(float));
        const auto no_raw_future = batch.compute(backend);
        assert(std::equal(output.begin(), output.begin() + size_t(t) * output_column, no_raw_future.begin()));
        ggml_backend_tensor_set(in.current, in.current_values.data() + size_t(t) * dim,
                               size_t(t) * dim * sizeof(float), dim * sizeof(float));
    }
    setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS", reference_groups, 1);
    const double original_ms = original.time(backend, false), same_ms = same.time(backend, false);
    setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS", candidate_groups.c_str(), 1);
    const double batch_ms = batch.time(backend, false), assembly_ms = batch.time(backend, true);
    const double original_assembly_ms = original.time(backend, true);
    std::printf("batch q=%d context=%d position=%d ratio=%d overlap=%d seed=%u scale=%.0f paged_groups=%d global_groups=2 nmse=%.9g maxabs=%.9g "
        "cropped_complete_ms=%.6f union_serial_complete_ms=%.6f batch_complete_ms=%.6f "
        "cropped_assembly_ms=%.6f batch_assembly_ms=%.6f speedup=%.3f\n", q, tokens, in.position, ratio, overlap, seed, scale, paged_groups, nmse,
        absolute, original_ms, same_ms, batch_ms, original_assembly_ms, assembly_ms, original_ms / batch_ms);
}
void scheduling_sweep(ggml_backend_t backend, bool waves8 = false) {
    for (int q : {2, 3, 4, 5}) for (int ratio : {1, 2, 4})
        for (int overlap : {0, 50, 100}) for (unsigned seed : {0u, 1u}) {
            Inputs in(backend, q, 65536, ratio, overlap, seed, seed ? 512.f : 1.f);
            Pipeline batch(backend, in, true, false);
            setenv("GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS", "2", 1);
            setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS", "2", 1);
            setenv("GGML_CUDA_MLA_STREAM_WMMA_WAVES", "16", 1);
            const auto reference = batch.compute(backend);
            // Reverse order for the high-scale seed to reduce monotonic
            // clock/thermal bias. Every group retains the 16-wave reduction.
            const std::vector<int> groups = seed ? std::vector<int>{4, 2, 1}
                                                 : std::vector<int>{1, 2, 4};
            for (int group : groups) {
                const auto value = std::to_string(group);
                setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS", value.c_str(), 1);
                setenv("GGML_CUDA_MLA_STREAM_WMMA_WAVES", waves8 ? "8" : "16", 1);
                const auto actual = batch.compute(backend);
                double nmse = 0, absolute = 0;
                if (!waves8) compare(reference, actual, true, nmse, absolute);
                else {
                    double error = 0, norm = 0;
                    for (size_t i = 0; i < actual.size(); ++i) {
                        assert(std::isfinite(actual[i]) && std::isfinite(reference[i]));
                        const double difference = double(actual[i]) - reference[i];
                        error += difference * difference;
                        norm += double(reference[i]) * reference[i];
                        absolute = std::max(absolute, std::abs(difference));
                    }
                    nmse = error / std::max(norm, 1e-30);
                }
                double isolation_nmse = 0, isolation_absolute = 0;
                std::vector<ggml_fp16_t> poison(dim, ggml_fp32_to_fp16(32.f));
                for (int logical = in.logical - 2; logical < in.logical; ++logical)
                    ggml_backend_tensor_set(in.compressed, poison.data(),
                        size_t(in.physical_map[size_t(logical)]) * dim * 2, dim * 2);
                compare(actual, batch.compute(backend), true, isolation_nmse, isolation_absolute);
                std::vector<float> future(dim, 32.f);
                ggml_backend_tensor_set(in.current, future.data(), size_t(q - 1) * dim * 4, dim * 4);
                const auto no_raw_future = batch.compute(backend);
                assert(std::equal(actual.begin(), actual.begin() + size_t(q - 1) * dim * heads,
                    no_raw_future.begin()));
                write(in.current, in.current_values);
                compare(actual, batch.compute(backend), true, isolation_nmse, isolation_absolute);
                for (int sample = 0; sample < 3; ++sample) {
                    const auto timing = batch.scheduling_time(backend, 10);
                    std::printf("schedule q=%d context=65536 ratio=%d overlap=%d seed=%u scale=%.0f "
                        "groups=%d global_groups=2 scope=paged waves=%d sample=%d iterations=10 exact=%d nmse=%.9g maxabs=%.9g "
                        "graph_event_ms=%.6f graph_wall_ms=%.6f\n", q, ratio, overlap, seed,
                        seed ? 512.f : 1.f, group, waves8 ? 8 : 16, sample, absolute == 0, nmse, absolute,
                        timing.event_ms, timing.wall_ms);
                }
            }
        }
    setenv("GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS", "2", 1);
    setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS", "2", 1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA_WAVES", "16", 1);
    if (!waves8) std::puts("PASS existing WMMA scheduling groups1/2/4 waves16: exact baseline output, warm graph timings");
    else std::puts("PASS existing WMMA waves8 diagnostic: finite baseline comparison, exact future isolation, warm graph timings; no quality approval");
}
} // namespace
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setenv("GGML_CUDA_MLA_STREAM_TOPK", "1", 1); setenv("GGML_CUDA_MLA_STREAM_WMMA", "1", 1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS", "2", 1); setenv("GGML_CUDA_MLA_STREAM_WMMA_WAVES", "16", 1);
    const char * split_fixture = std::getenv("DS41_ATTENTION_SPLIT_VALIDATION");
    if (split_fixture) {
        assert(std::string(split_fixture) == "4" || std::string(split_fixture) == "5");
        assert(!std::getenv("DS41_ATTENTION_SCHEDULING_SWEEP"));
        setenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS", split_fixture, 1);
    }
    const char * requested = std::getenv("DS41_ATTENTION_PAGED_HEAD_GROUPS");
    const int paged_groups = split_fixture ? 1 : !requested ? 2 : std::strcmp(requested, "1") == 0 ? 1
        : std::strcmp(requested, "2") == 0 ? 2 : std::strcmp(requested, "4") == 0 ? 4 : 0;
    assert(paged_groups != 0);
    setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS", "2", 1);
    auto *backend = ggml_backend_cuda_init(0); assert(backend);
    if(std::getenv("DS41_F16_MASK_SCREEN")) {
        for(int q:{2,3})for(int ratio:{1,2}) {
            Inputs in(backend,q,65536,ratio,50,0,1.f);
            Pipeline old(backend,in,true,false,true,true),current(backend,in,true,false);
            const auto a=old.compute(backend),b=current.compute(backend);
            assert(a==b);
            for(int i=0;i<3;++i){old.compute(backend);current.compute(backend);}
            const auto x=old.scheduling_time(backend,100),y=current.scheduling_time(backend,100);
            std::printf("mask-screen q=%d ratio=%d old_event_ms=%.6f new_event_ms=%.6f old_wall_ms=%.6f new_wall_ms=%.6f exact=1\n",q,ratio,x.event_ms,y.event_ms,x.wall_ms,y.wall_ms);
        }
        ggml_backend_free(backend);return 0;
    }
    const bool sweep = std::getenv("DS41_ATTENTION_SCHEDULING_SWEEP") != nullptr;
    if (sweep) scheduling_sweep(backend, std::getenv("DS41_ATTENTION_WAVES8_SWEEP") != nullptr);
    else for (int tokens : {32768, 65536}) for (int q : {2, 3, 4, 5}) for (int ratio : {1, 2, 4})
        for (int overlap : {0, 50, 100}) for (unsigned seed : {0u, 1u}) run(backend, q, tokens, ratio, overlap, seed, paged_groups);
    ggml_backend_free(backend);
    if (!sweep) std::puts("PASS q2/q3/q4/q5 existing WMMA batch: exact union reference, bounded cropped reference, future isolation");
    return 0;
}
