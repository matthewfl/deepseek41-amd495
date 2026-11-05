// Model-free full-operator tile-policy probe. No persistent decoded weight cache.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ds41-bulk.h"
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
static float bf(float x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); }
int main(int argc, char **argv) {
    const int d = argc > 1 ? atoi(argv[1]) : 5120, h = argc > 2 ? atoi(argv[2]) : 2304,
              t = argc > 3 ? atoi(argv[3]) : 3072;
    const int e = argc > 4 ? atoi(argv[4]) : 384, repeats = argc > 5 ? atoi(argv[5]) : 21;
    const int r = 6;
    if (argc > 6 || e < 8 || e > 1024 || e % 4 || repeats < 3 || repeats > 100 ||
        !ggml_ds41_bulk_layout(d, h, r, t, e).bytes) {
        std::cerr << "usage: " << argv[0]
                  << " [dim5120 [inter2304 [tokens3072 [experts384 [repeats21]]]]]; experts must "
                     "be divisible by4\n";
        return 2;
    }
    const bool placement = std::getenv("DS41_BULK_PLACEMENT") != nullptr;
    if (placement) setenv("GGML_CUDA_DISABLE_GRAPHS_DEVICES", "0", 1);
    auto backend = ggml_backend_cuda_init(0);
    if (!backend)
        return 77;
    ggml_init_params params{64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false),
                            nullptr, true};
    auto ctx = ggml_init(params);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t);
    auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r, t);
    auto routing = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, t);
    auto shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t);
    auto ptr = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, e, 6);
    auto formats = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, e);
    auto out = ggml_ds41_bulk_ffn(ctx, x, ids, routing, ptr, formats, shared, h, 10.f);
    auto graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::mt19937 rng(495);
    std::vector<float> input(d * t), sv(d * t), rw(r * t, .2f);
    for (auto &v : input)
        v = (int(rng() % 2001) - 1000) * .0005f;
    std::vector<uint64_t> table(e * 6);
    std::vector<void *> allocations;
    std::vector<uint8_t> fmt(e, 16);
    std::vector<std::vector<unsigned char>> host(3);
    for (int p = 0; p < 3; ++p) {
        const auto type = p == 2 ? GGML_TYPE_Q2_K : GGML_TYPE_IQ2_XXS;
        host[p].resize(ggml_row_size(type, p == 2 ? h : d) * (p == 2 ? d : h));
        for (auto &v : host[p])
            v = uint8_t(rng());
        auto scale = ggml_fp32_to_fp16(.002f);
        auto block = ggml_type_size(type);
        for (size_t at = 0; at < host[p].size(); at += block) {
            memcpy(host[p].data() + at + (p == 2 ? block - 4 : 0), &scale, 2);
            if (p == 2)
                memcpy(host[p].data() + at + block - 2, &scale, 2);
        }
        // Separate resident addresses preserve the real per-expert memory footprint.
        for (int expert = 0; expert < e; ++expert) {
            void *mem = nullptr;
            assert(hipMalloc(&mem, host[p].size()) == hipSuccess);
            assert(hipMemcpy(mem, host[p].data(), host[p].size(), hipMemcpyHostToDevice) ==
                   hipSuccess);
            allocations.push_back(mem);
            table[p * e + expert] = uint64_t(mem);
        }
    }
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * 4);
    ggml_backend_tensor_set(shared, sv.data(), 0, sv.size() * 4);
    ggml_backend_tensor_set(ptr, table.data(), 0, table.size() * 8);
    ggml_backend_tensor_set(formats, fmt.data(), 0, fmt.size());
    std::vector<int32_t> selected(r * t);
    std::vector<float> actual(d * t), baseline(d * t);
    for (int distribution = 0; distribution < 4; ++distribution) {
        // Uniform full layer, moderate skew, half active, and two thirds active.
        for (int token = 0; token < t; ++token)
            for (int route = 0; route < r; ++route) {
                const int index = token * r + route;
                selected[index] = distribution == 3           ? index % (2 * e / 3)
                                  : distribution == 2         ? index % (e / 2)
                                  : distribution && index % 2 ? ((index / 2) % (e / 4))
                                                              : index % e;
                rw[index] = route == 5 ? 0.f : .2f;
            }
        std::vector<int> counts(e);
        for (int id : selected)
            ++counts[id];
        ggml_backend_tensor_set(ids, selected.data(), 0, selected.size() * 4);
        ggml_backend_tensor_set(routing, rw.data(), 0, rw.size() * 4);
        if (placement) {
            // Diagnostic only: all other tensor/weight addresses remain unchanged.
            // Disable capture above so a replay cannot retain the previous pointer.
            for (auto *tensor : {x, ids, routing, shared, ptr, formats, out}) {
                hipPointerAttribute_t attributes{};
                assert(hipPointerGetAttributes(&attributes, tensor->data) == hipSuccess);
                assert(attributes.type == hipMemoryTypeDevice);
            }
            auto *scratch = out->src[5];
            void *original = scratch->data, *native = nullptr, *host = nullptr, *mapped = nullptr;
            const size_t bytes = ggml_nbytes(scratch);
            assert(hipMalloc(&native, bytes) == hipSuccess);
            assert(hipHostMalloc(&host, bytes, hipHostMallocNonCoherent) == hipSuccess);
            assert(hipHostGetDevicePointer(&mapped, host, 0) == hipSuccess);
            assert(mapped == host);
            assert(mlock(host, bytes) == 0);
            std::vector<double> times[2];
            void *addresses[] = {native, mapped};
            for (int kind = 0; kind < 2; ++kind) {
                scratch->data = addresses[kind];
                for (int warm = 0; warm < 2; ++warm)
                    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(backend);
            }
            // Alternate order, exclude allocation and D2H from timings.
            for (int repeat = 0; repeat < repeats; ++repeat)
                for (int offset = 0; offset < 2; ++offset) {
                    const int kind = (repeat + offset) % 2;
                    scratch->data = addresses[kind];
                    const auto start = std::chrono::steady_clock::now();
                    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
                    ggml_backend_synchronize(backend);
                    times[kind].push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count());
                    ggml_backend_tensor_get(out, actual.data(), 0, actual.size()*sizeof(float));
                    if (repeat == 0 && offset == 0) baseline = actual;
                    assert(std::memcmp(actual.data(), baseline.data(), actual.size()*sizeof(float)) == 0);
                }
            scratch->data = original; // Restore borrowed tensor before either allocation retires.
            assert(hipFree(native) == hipSuccess);
            assert(munlock(host, bytes) == 0);
            assert(hipHostFree(host) == hipSuccess);
            for (int kind = 0; kind < 2; ++kind) {
                std::sort(times[kind].begin(), times[kind].end());
                std::cout << "placement=" << (kind ? "host_noncoherent" : "hipMalloc")
                          << " tokens=" << t << " distribution=" << distribution
                          << " scratch_bytes=" << bytes << " median_ms="
                          << times[kind][times[kind].size()/2] << " bitexact=1" << std::endl;
            }
            continue;
        }
        const int policies[] = {128, 64, 65, 96};
        std::vector<double> samples[4];
        for (int policy = 0; policy < 4; ++policy) {
            out->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM] = policies[policy];
            for (int n = 0; n < 2; ++n)
                assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
        }
        for (int repeat = 0; repeat < repeats; ++repeat)
            for (int offset = 0; offset < 4; ++offset) {
                const int policy = (repeat + offset) % 4;
                out->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM] = policies[policy];
                auto start = std::chrono::steady_clock::now();
                assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(backend);
                samples[policy].push_back(std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - start)
                                              .count());
            }
        for (int policy = 0; policy < 4; ++policy) {
            const int threshold = policies[policy];
            out->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM] = threshold;
            assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * 4);
            if (threshold == 128)
                baseline = actual;
            double error = 0, energy = 0, maxerror = 0;
            for (size_t i = 0; i < actual.size(); ++i) {
                assert(std::isfinite(actual[i]));
                error += pow(double(actual[i]) - baseline[i], 2);
                energy += double(baseline[i]) * baseline[i];
                maxerror = std::max(maxerror, std::abs(double(actual[i]) - baseline[i]));
            }
            assert(error / std::max(energy, 1e-20) < 1e-10);
            auto times = samples[policy];
            std::sort(times.begin(), times.end());
            int tiles = 0;
            for (int c : counts)
                tiles += (c + (c >= threshold ? 127 : 63)) / (c >= threshold ? 128 : 64);
            std::cout << "d=" << d << " h=" << h << " t=" << t << " e=" << e
                      << " distribution=" << distribution << " threshold=" << threshold
                      << " tiles=" << tiles << " median_ms=" << times[times.size() / 2]
                      << " min_ms=" << times.front() << " maxerror=" << maxerror << std::endl;
        }
        // Independent decoded CPU BF16 FFN, sampled first/middle/last token.
        const auto iq = ggml_get_type_traits(GGML_TYPE_IQ2_XXS)->to_float;
        const auto q2 = ggml_get_type_traits(GGML_TYPE_Q2_K)->to_float;
        std::vector<float> row(std::max(d, h)), hidden(h), decoded(h * d), gate(h * d), up(h * d);
        iq(host[0].data(), gate.data(), d * h);
        iq(host[1].data(), up.data(), d * h);
        q2(host[2].data(), decoded.data(), d * h);
        for (auto *matrix : {&gate, &up, &decoded})
            for (auto &v : *matrix)
                v = bf(v);
        double error = 0, energy = 0, peak = 0, maxerror = 0;
        for (int token : {0, t / 2, t - 1}) {
            for (int j = 0; j < h; ++j) {
                float a = 0, b = 0;
                for (int k = 0; k < d; ++k) {
                    const float v = bf(input[token * d + k]);
                    a += gate[j * d + k] * v;
                    b += up[j * d + k] * v;
                }
                a = std::min(a, 10.f);
                b = std::clamp(b, -10.f, 10.f);
                hidden[j] = bf((a / (1.f + std::exp(-a))) * b);
            }
            for (int j = 0; j < d; ++j) {
                float value = 0;
                for (int k = 0; k < h; ++k)
                    value += decoded[j * h + k] * hidden[k];
                float expected = 0;
                for (int route = 0; route < r; ++route)
                    expected += rw[token * r + route] * value;
                const double diff = double(actual[token * d + j]) - expected;
                error += diff * diff;
                energy += double(expected) * expected;
                peak = std::max(peak, std::abs(double(expected)));
                maxerror = std::max(maxerror, std::abs(diff));
            }
        }
        std::cout << "oracle distribution=" << distribution
                  << " NMSE=" << error / std::max(energy, 1e-20) << " maxerror=" << maxerror
                  << " peak=" << peak << std::endl;
        assert(error / std::max(energy, 1e-20) < 1e-5);
        assert(maxerror < .01 * peak);
    }
    for (void *p : allocations)
        assert(hipFree(p) == hipSuccess);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
