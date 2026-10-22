// Synthetic production-path BF16 head probe. No checkpoint or model load.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
    const int k = argc > 1 ? std::atoi(argv[1]) : 5120;
    const int n = argc > 2 ? std::atoi(argv[2]) : 3;
    constexpr int m = 129280;
    if ((k != 256 && k != 5120) || n < 1 || n > 3) return 2;
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) return 3;
    auto ctx = ggml_init({1024 * 1024, nullptr, true});
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, m);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto y = ggml_mul_mat(ctx, w, x);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) return 4;
    std::vector<ggml_bf16_t> weights(size_t(k) * m);
    std::vector<float> inputs(k * n), output(m * n);
    uint32_t seed = 731;
    for (auto &v : weights) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        v.bits = uint16_t(0x3b00 | (seed & 0x83ff));
    }
    for (int i = 0; i < k * n; ++i) inputs[i] = std::sin(i * .731f) * .2f;
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size() * 2);
    ggml_backend_tensor_set(x, inputs.data(), 0, inputs.size() * 4);
    auto run = [&] {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) std::exit(5);
        ggml_backend_synchronize(backend);
    };
    for (int i = 0; i < 3; ++i) run();
    std::vector<double> times;
    for (int i = 0; i < 11; ++i) {
        auto begin = std::chrono::steady_clock::now();
        run();
        times.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count());
    }
    ggml_backend_tensor_get(y, output.data(), 0, output.size() * 4);
    double error = 0, norm = 0, max_error = 0;
    for (int col = 0; col < n; ++col) {
        for (int sample = 0; sample < 64; ++sample) {
            const int row = int((uint64_t(sample) * 15485863) % m);
            double expected = 0;
            for (int i = 0; i < k; ++i)
                expected += double(ggml_bf16_to_fp32(weights[size_t(row) * k + i])) * inputs[col * k + i];
            double delta = output[col * m + row] - expected;
            error += delta * delta;
            norm += expected * expected;
            max_error = std::max(max_error, std::abs(delta));
        }
    }
    const double nmse = error / std::max(norm, 1e-30);
    bool finite = std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); });
    std::sort(times.begin(), times.end());
    printf("{\"K\":%d,\"M\":%d,\"N\":%d,\"median_ms\":%.6f,\"min_ms\":%.6f,"
           "\"sampled_nmse_vs_f64\":%.9g,\"sampled_max_abs\":%.9g,\"finite\":%s}\n",
           k, m, n, times[5], times[0], nmse, max_error, finite ? "true" : "false");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return finite && nmse < 1e-9 && max_error < 1e-5 ? 0 : 6;
}
