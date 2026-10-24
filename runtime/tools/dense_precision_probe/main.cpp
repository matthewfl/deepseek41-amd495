// Explicit diagnostic tool. No model execution, serving or automatic test run.
#include "ggml.h"
#include "gguf.h"
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
// ROCm defines __noinline__; parse standard C++ headers before those macros.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
static void need(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
int ds41_dense_static_shadow(int argc, char **argv);
int main(int argc, char **argv) {
    if(argc==4 && std::strcmp(argv[3],"--static-shadow")==0)
        return ds41_dense_static_shadow(3,argv);
    try {
        if (argc < 4 || argc > 6)
            throw std::invalid_argument("usage: ds41-dense-precision-probe MODEL.gguf TENSOR "
                                        "TOKENS [REPEATS=3] [GROUPS=1]");
        const int tokens = std::stoi(argv[3]), repeats = argc > 4 ? std::stoi(argv[4]) : 3,
                  groups = argc > 5 ? std::stoi(argv[5]) : 1;
        need(tokens > 0 && tokens <= 8192 && repeats > 0 && repeats <= 2000 && groups > 0 &&
                 groups <= 64,
             "invalid bounded probe geometry");
        ggml_context *header = nullptr;
        auto *file = gguf_init_from_file(argv[1], {true, &header});
        need(file && header, "GGUF metadata load failed");
        auto *source = ggml_get_tensor(header, argv[2]);
        need(source && source->type == GGML_TYPE_MXFP8 && ggml_n_dims(source) == 2,
             "select a native MXFP8 matrix");
        const int64_t k = source->ne[0], total_m = source->ne[1];
        need(total_m % groups == 0, "groups must divide output rows");
        const int64_t m = total_m / groups;
        const auto id = gguf_find_tensor(file, argv[2]);
        need(id >= 0, "tensor metadata missing");
        std::vector<uint8_t> packed(ggml_nbytes(source));
        std::ifstream input(argv[1], std::ios::binary);
        input.seekg(gguf_get_data_offset(file) + gguf_get_tensor_offset(file, id));
        input.read(reinterpret_cast<char *>(packed.data()), packed.size());
        need(bool(input), "selected tensor read failed");
        gguf_free(file);
        ggml_free(header);
        std::vector<float> weights(size_t(k) * total_m);
        for (int64_t row = 0; row < total_m; row++)
            dequantize_row_mxfp8(reinterpret_cast<const block_mxfp8 *>(
                                     packed.data() + row * ggml_row_size(GGML_TYPE_MXFP8, k)),
                                 weights.data() + row * k, k);
        std::vector<float> x(size_t(k) * tokens * groups);
        for (size_t i = 0; i < x.size(); i++)
            x[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(.1f * std::sin(float(i % 65536) * .013f)));
        auto *backend = ggml_backend_cuda_init(0);
        need(backend, "GPU backend init failed");
        std::vector<float> reference;
        for (const ggml_type type :
             {GGML_TYPE_MXFP8, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            auto *ctx =
                ggml_init({128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false),
                           nullptr, true});
            need(ctx, "graph metadata allocation failed");
            auto *w = ggml_new_tensor_3d(ctx, type, k, m, groups);
            // Retain checkpoint identity for explicitly armed backend diagnostics.
            ggml_set_name(w, argv[2]);
            auto *activation = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, tokens, groups);
            auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            need(buffer, "probe tensor allocation failed");
            std::vector<uint8_t> encoded(ggml_nbytes(w));
            if (type == GGML_TYPE_MXFP8)
                encoded = packed;
            else if (type == GGML_TYPE_Q8_0) {
                for (int64_t row = 0; row < total_m; row++)
                    quantize_row_q8_0_ref(weights.data() + row * k,
                                          reinterpret_cast<block_q8_0 *>(
                                              encoded.data() + row * ggml_row_size(type, k)),
                                          k);
            } else
                for (size_t i = 0; i < weights.size(); i++) {
                    if (type == GGML_TYPE_BF16) {
                        const auto value = ggml_fp32_to_bf16(weights[i]);
                        std::memcpy(encoded.data() + 2 * i, &value, 2);
                    } else {
                        const auto value = ggml_fp32_to_fp16(weights[i]);
                        need(std::isfinite(ggml_fp16_to_fp32(value)),
                             "F16 diagnostic cannot represent source weight");
                        std::memcpy(encoded.data() + 2 * i, &value, 2);
                    }
                }
            ggml_backend_tensor_set(w, encoded.data(), 0, encoded.size());
            ggml_backend_tensor_set(activation, x.data(), 0, x.size() * 4);
            auto *out = ggml_mul_mat(ctx, w, activation);
            auto *graph = ggml_new_graph_custom(ctx, 128, false);
            ggml_build_forward_expand(graph, out);
            auto allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            need(ggml_gallocr_alloc_graph(allocator, graph), "graph allocation failed");
            auto run = [&] {
                need(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
                     "GEMM failed");
                ggml_backend_synchronize(backend);
            };
            run();
            run();
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; i++)
                run();
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count() /
                repeats;
            // Bounded correctness sample: first/middle/last token, every group, all rows.
            std::vector<float> sample(size_t(m) * 3 * groups);
            for (int g = 0; g < groups; g++)
                for (int j = 0; j < 3; j++) {
                    const int column = j == 0 ? 0 : j == 1 ? tokens / 2 : tokens - 1;
                    ggml_backend_tensor_get(out, sample.data() + (size_t(g) * 3 + j) * m,
                                            (size_t(g) * tokens + column) * m * 4, m * 4);
                }
            if (reference.empty())
                reference = sample;
            double error = 0, signal = 0, maxabs = 0;
            for (size_t i = 0; i < sample.size(); i++) {
                need(std::isfinite(sample[i]), "nonfinite output");
                const double d = double(sample[i]) - reference[i];
                error += d * d;
                signal += double(reference[i]) * reference[i];
                maxabs = std::max(maxabs, std::abs(d));
            }
            printf("{\"tensor\":\"%s\",\"format\":\"%s\",\"k\":%lld,\"m_per_group\":%lld,"
                   "\"groups\":%d,\"tokens\":%d,\"mean_ms\":%.6f,\"effective_TFLOPs\":%.6f,"
                   "\"sample_NMSE\":%.12g,\"sample_maxabs\":%.12g}\n",
                   argv[2], ggml_type_name(type), (long long)k, (long long)m, groups, tokens, ms,
                   2. * k * total_m * tokens / (ms * 1e9), signal ? error / signal : error, maxabs);
            fflush(stdout);
            ggml_gallocr_free(allocator);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            ggml_backend_cuda_trim_pool(backend);
        }
        // Isolate BLAS output representation, with identical BF16 inputs and F32
        // accumulation. These timings exclude decoding, packing and final casting.
        auto hip_ok = [](hipError_t status) {
            need(status == hipSuccess, "raw BLAS HIP operation failed");
        };
        auto blas_ok = [](hipblasStatus_t status) {
            need(status == HIPBLAS_STATUS_SUCCESS, "raw BLAS call failed");
        };
        std::vector<ggml_bf16_t> bw(weights.size()), bx(x.size());
        for (size_t i = 0; i < bw.size(); i++)
            bw[i] = ggml_fp32_to_bf16(weights[i]);
        for (size_t i = 0; i < bx.size(); i++)
            bx[i] = ggml_fp32_to_bf16(x[i]);
        void *dw = nullptr, *dx = nullptr, *dy = nullptr;
        hip_ok(hipMalloc(&dw, bw.size() * 2));
        hip_ok(hipMalloc(&dx, bx.size() * 2));
        hip_ok(hipMalloc(&dy, size_t(m) * tokens * groups * 4));
        hip_ok(hipMemcpy(dw, bw.data(), bw.size() * 2, hipMemcpyHostToDevice));
        hip_ok(hipMemcpy(dx, bx.data(), bx.size() * 2, hipMemcpyHostToDevice));
        hipblasHandle_t handle;
        blas_ok(hipblasCreate(&handle));
        const auto stream = static_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        blas_ok(hipblasSetStream(handle, stream));
        for (const bool bf16_output : {false, true}) {
            auto run = [&] {
                const float alpha = 1, beta = 0;
                for (int g = 0; g < groups; g++)
                    blas_ok(hipblasGemmEx(
                        handle, HIPBLAS_OP_T, HIPBLAS_OP_N, int(m), tokens, int(k), &alpha,
                        static_cast<char *>(dw) + size_t(g) * k * m * 2, HIP_R_16BF, int(k),
                        static_cast<char *>(dx) + size_t(g) * k * tokens * 2, HIP_R_16BF, int(k),
                        &beta,
                        static_cast<char *>(dy) + size_t(g) * m * tokens * (bf16_output ? 2 : 4),
                        bf16_output ? HIP_R_16BF : HIP_R_32F, int(m), HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT));
                hip_ok(hipStreamSynchronize(stream));
            };
            run();
            run();
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; i++)
                run();
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count() /
                repeats;
            std::vector<float> sample(size_t(m) * 3 * groups);
            for (int g = 0; g < groups; g++)
                for (int j = 0; j < 3; j++) {
                    const int column = j == 0 ? 0 : j == 1 ? tokens / 2 : tokens - 1;
                    const size_t offset = (size_t(g) * tokens + column) * m;
                    if (bf16_output) {
                        std::vector<ggml_bf16_t> raw(m);
                        hip_ok(hipMemcpy(raw.data(), static_cast<char *>(dy) + offset * 2, m * 2,
                                         hipMemcpyDeviceToHost));
                        for (int64_t i = 0; i < m; i++)
                            sample[(size_t(g) * 3 + j) * m + i] = ggml_bf16_to_fp32(raw[i]);
                    } else
                        hip_ok(hipMemcpy(sample.data() + (size_t(g) * 3 + j) * m,
                                         static_cast<char *>(dy) + offset * 4, m * 4,
                                         hipMemcpyDeviceToHost));
                }
            double error = 0, signal = 0, maxabs = 0;
            for (size_t i = 0; i < sample.size(); i++) {
                need(std::isfinite(sample[i]), "nonfinite raw BLAS output");
                double d = double(sample[i]) - reference[i];
                error += d * d;
                signal += double(reference[i]) * reference[i];
                maxabs = std::max(maxabs, std::abs(d));
            }
            printf("{\"tensor\":\"%s\",\"format\":\"raw_bf16_to_%s\",\"tokens\":%d,\"mean_ms\":%."
                   "6f,\"sample_NMSE\":%.12g,\"sample_maxabs\":%.12g}\n",
                   argv[2], bf16_output ? "bf16" : "f32", tokens, ms,
                   signal ? error / signal : error, maxabs);
            fflush(stdout);
        }
        blas_ok(hipblasDestroy(handle));
        hip_ok(hipFree(dy));
        hip_ok(hipFree(dx));
        hip_ok(hipFree(dw));
        ggml_backend_free(backend);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "probe: %s\n", e.what());
        return 1;
    }
}
