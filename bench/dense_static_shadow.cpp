// Existing kernels only: immutable MXFP8 vs exact BF16 weights, F32 inputs.
#include "ggml.h"
#include "gguf.h"
#include "ggml-quants.h"
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <hip/hip_runtime.h>
static void check(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
struct Graph {
    ggml_backend_t backend;
    ggml_context *ctx;
    ggml_backend_buffer_t buffer;
    ggml_gallocr_t alloc;
    ggml_cgraph *graph;
    ggml_tensor *input, *output;
    Graph(ggml_backend_t b, ggml_tensor *weight, int k, int m, int q, bool qat = false)
        : backend(b) {
        ctx = ggml_init(
            {128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true});
        check(ctx, "graph metadata");
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, q);
        ggml_set_input(input);
        output = qat ? ggml_ds41_dspark_fp8_qat(ctx, input) : ggml_mul_mat(ctx, weight, input);
        ggml_set_output(output);
        graph = ggml_new_graph_custom(ctx, 128, false);
        ggml_build_forward_expand(graph, output);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, b);
        check(buffer, "input/output buffer");
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
        check(ggml_gallocr_alloc_graph(alloc, graph), "graph allocation");
    }
    void run() {
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute");
    }
    ~Graph() {
        ggml_gallocr_free(alloc);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
};
int ds41_dense_static_shadow(int argc, char **argv) {
    try {
        check(argc == 3, "usage: dense-static-shadow MODEL.gguf TENSOR");
        ggml_context *headers = nullptr;
        auto *file = gguf_init_from_file(argv[1], {true, &headers});
        check(file && headers, "GGUF metadata");
        auto *source = ggml_get_tensor(headers, argv[2]);
        check(source && source->type == GGML_TYPE_MXFP8 && ggml_n_dims(source) == 2,
              "native 2D matrix required");
        const int k = source->ne[0], m = source->ne[1];
        check(k % 256 == 0 && int64_t(k) * m <= 12 * 1024 * 1024, "small bounded shape required");
        std::vector<unsigned char> packed(ggml_nbytes(source));
        std::ifstream stream(argv[1], std::ios::binary);
        stream.seekg(gguf_get_data_offset(file) +
                     gguf_get_tensor_offset(file, gguf_find_tensor(file, argv[2])));
        check(bool(stream.read(reinterpret_cast<char *>(packed.data()), packed.size())),
              "weight read");
        gguf_free(file);
        ggml_free(headers);
        std::vector<float> decoded(size_t(k) * m);
        std::vector<ggml_bf16_t> shadow(decoded.size());
        const auto conversion_begin = std::chrono::steady_clock::now();
        for (int row = 0; row < m; ++row)
            dequantize_row_mxfp8(
                reinterpret_cast<const block_mxfp8 *>(
                    packed.data() + size_t(row) * ggml_row_size(GGML_TYPE_MXFP8, k)),
                decoded.data() + size_t(row) * k, k);
        for (size_t i = 0; i < decoded.size(); ++i) {
            shadow[i] = ggml_fp32_to_bf16(decoded[i]);
            check(std::isfinite(decoded[i]) && ggml_bf16_to_fp32(shadow[i]) == decoded[i],
                  "BF16 shadow is not exact");
        }
        const double conversion_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - conversion_begin)
                                         .count();
        auto backend = ggml_backend_cuda_init(0);
        check(backend, "HIP backend");
        ggml_backend_cuda_set_mmvq_batch_invariant(true);
        auto *wc = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
        check(wc, "weight metadata");
        auto *native = ggml_new_tensor_2d(wc, GGML_TYPE_MXFP8, k, m),
             *bf16 = ggml_new_tensor_2d(wc, GGML_TYPE_BF16, k, m);
        auto wb = ggml_backend_alloc_ctx_tensors(wc, backend);
        check(wb, "weight owner");
        const auto upload_begin = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(native, packed.data(), 0, packed.size());
        ggml_backend_tensor_set(bf16, shadow.data(), 0, shadow.size() * 2);
        const double upload_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - upload_begin)
                                     .count();
        // Existing SCALE kernel streams 128MiB (64MiB input+output), exceeding
        // reported32MiB GPU L3. This is cache pressure, not a guaranteed flush.
        auto *fc = ggml_init(
            {16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true});
        auto *fi = ggml_new_tensor_1d(fc, GGML_TYPE_F32, 16 * 1024 * 1024);
        auto *fo = ggml_scale(fc, fi, 1.00001f);
        auto *fg = ggml_new_graph_custom(fc, 16, false);
        ggml_build_forward_expand(fg, fo);
        auto fb = ggml_backend_alloc_ctx_tensors(fc, backend);
        check(fb, "cache-pressure owner");
        ggml_backend_buffer_clear(fb, 0);
        auto fa = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        check(ggml_gallocr_alloc_graph(fa, fg), "cache-pressure allocation");
        for (int q : {2, 3}) {
            Graph graphs[2] = {{backend, native, k, m, q}, {backend, bf16, k, m, q}};
            std::vector<float> x(size_t(k) * q);
            for (size_t i = 0; i < x.size(); ++i)
                x[i] = .117231f * std::sin(float(i) * .017313f) +
                       .0031729f * std::cos(float(i) * .09171f);
            size_t non_bf16 = 0;
            for (float v : x)
                non_bf16 += ggml_bf16_to_fp32(ggml_fp32_to_bf16(v)) != v;
            check(non_bf16 > x.size() / 2, "input must exercise arbitrary F32");
            for (int qat : {0, 1}) {
                auto values = x;
                if (qat) {
                    Graph quant(backend, nullptr, k, m, q, true);
                    ggml_backend_tensor_set(quant.input, x.data(), 0, x.size() * 4);
                    quant.run();
                    ggml_backend_tensor_get(quant.output, values.data(), 0, values.size() * 4);
                }
                std::vector<float> outputs[2];
                for (int type = 0; type < 2; ++type) {
                    ggml_backend_tensor_set(graphs[type].input, values.data(), 0,
                                            values.size() * 4);
                    graphs[type].run();
                    outputs[type].resize(size_t(m) * q);
                    ggml_backend_tensor_get(graphs[type].output, outputs[type].data(), 0,
                                            outputs[type].size() * 4);
                }
                for (const auto &out : outputs)
                    for (float v : out)
                        check(std::isfinite(v), "nonfinite matmul output");
                double error[2]{}, energy = 0, maxabs[2]{};
                for (int col = 0; col < q; ++col)
                    for (int sample = 0; sample < 32; ++sample) {
                        const int row = int(int64_t(sample) * m / 32);
                        double reference = 0;
                        for (int j = 0; j < k; ++j)
                            reference +=
                                double(decoded[size_t(row) * k + j]) * values[size_t(col) * k + j];
                        energy += reference * reference;
                        for (int type = 0; type < 2; ++type) {
                            const double d = outputs[type][size_t(col) * m + row] - reference;
                            error[type] += d * d;
                            maxabs[type] = std::max(maxabs[type], std::abs(d));
                        }
                    }
                for (int type = 0; type < 2; ++type)
                    check(energy == 0 || error[type] / energy < 1e-10,
                          "independent F64 arithmetic mismatch");
                for (int pressure : {0, 1}) {
                    std::vector<double> times[2];
                    for (int warm = 0; warm < 3; ++warm)
                        for (auto &g : graphs)
                            g.run();
                    for (int repeat = 0; repeat < 12; ++repeat)
                        for (int type : {0, 1, 1, 0}) {
                            if (pressure)
                                check(ggml_backend_graph_compute(backend, fg) ==
                                          GGML_STATUS_SUCCESS,
                                      "cache-pressure compute");
                            const auto begin = std::chrono::steady_clock::now();
                            graphs[type].run();
                            times[type].push_back(std::chrono::duration<double, std::milli>(
                                                      std::chrono::steady_clock::now() - begin)
                                                      .count());
                        }
                    for (int type = 0; type < 2; ++type) {
                        double total = 0;
                        for (double v : times[type])
                            total += v;
                        std::sort(times[type].begin(), times[type].end());
                        std::printf("{\"tensor\":\"%s\",\"format\":\"%s\",\"q\":%d,\"input_qat\":%"
                                    "d,\"cache_pressure\":%d,\"mean_wall_ms\":%.9f,\"median_wall_"
                                    "ms\":%.9f,\"samples\":%zu,\"sample_f64_nmse\":%.12g,\"sample_"
                                    "f64_maxabs\":%.12g,\"native_bytes\":%zu,\"shadow_additional_"
                                    "bytes\":%zu,\"cpu_decode_cast_ms\":%.6f,\"combined_upload_"
                                    "ms\":%.6f,\"arbitrary_f32_values\":%zu}\n",
                                    argv[2], type ? "bf16_mmvf" : "native_mxfp8", q, qat, pressure,
                                    total / times[type].size(), times[type][times[type].size() / 2],
                                    times[type].size(), energy ? error[type] / energy : error[type],
                                    maxabs[type], packed.size(), shadow.size() * 2, conversion_ms,
                                    upload_ms, non_bf16);
                    }
                }
            }
        }
        ggml_gallocr_free(fa);
        ggml_backend_buffer_free(fb);
        ggml_free(fc);
        ggml_backend_buffer_free(wb);
        ggml_free(wc);
        ggml_backend_free(backend);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
