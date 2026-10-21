#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

// A wide ROCmFP4 tuning threshold must not select the eight-column Q8 kernel
// for a ragged final prefill band. No model weights or long context required.
static void check(ggml_backend_t backend, int columns) {
    constexpr int k = 256, rows = 128;
    ggml_init_params params{32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    auto *ctx = ggml_init(params);
    assert(ctx);
    auto *weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, rows);
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, columns);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::mt19937 random(237 + columns);
    std::uniform_real_distribution<float> uniform(-0.5f, 0.5f);
    std::vector<float> source(k * rows), decoded(k * rows), x(k * columns);
    for (auto &v : source) v = uniform(random);
    for (auto &v : x) v = uniform(random);
    std::vector<block_q8_0> packed(k * rows / QK8_0);
    quantize_row_q8_0_ref(source.data(), packed.data(), source.size());
    dequantize_row_q8_0(packed.data(), decoded.data(), decoded.size());
    ggml_backend_tensor_set(weight, packed.data(), 0, ggml_nbytes(weight));
    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
    auto *out = ggml_mul_mat(ctx, weight, input);
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(allocator, graph));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(rows * columns);
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    double error = 0, energy = 0;
    for (int c = 0; c < columns; ++c) {
        for (int r = 0; r < rows; ++r) {
            double expected = 0;
            for (int i = 0; i < k; ++i) expected += decoded[r * k + i] * x[c * k + i];
            const double difference = actual[c * rows + r] - expected;
            error += difference * difference;
            energy += expected * expected;
        }
    }
    const double nmse = error / energy;
    std::cout << "Q8_0 columns=" << columns << " NMSE=" << nmse << '\n';
    // Both MMVQ and MMQ quantize activations to Q8_1; the F32 oracle does not.
    assert(std::isfinite(nmse) && nmse < 1e-3);
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    std::cout << std::unitbuf;
    setenv("LUCE_MMVQ_MAX_NCOLS", "16", 1);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    for (int columns : {1, 7, 8, 9, 13, 14, 16, 17}) check(backend, columns);
    ggml_backend_cuda_set_mmvq_max_ncols_override(32);
    for (int columns : {9, 14, 17, 32}) check(backend, columns);
    ggml_backend_free(backend);
}
