// Quantizer payload -> owned publication -> native kernel -> independent CPU FFN.
// This is a layout/arithmetic check, not an assessment of whole-model quality.
#include "deepseek4/adaptive_mixed_registry.h"
#include "deepseek4/expert_quantizer.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>

using luce::deepseek4::AdaptiveMixedRegistry;
using luce::common::PinnedExpertStorage;
namespace quant = luce::deepseek4::quantization;
constexpr int width = 256, experts = 3, routes = 3;
using Expert = std::array<quant::CompactProjection, 3>;
using Candidates = std::array<Expert, experts>;

static float bf16(float x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); }
static float fp16(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

static Candidates encode_candidates(bool refined) {
    Candidates result;
    std::mt19937 random(4951017);
    for (int expert = 0; expert < experts; ++expert) {
        for (int projection = 0; projection < 3; ++projection) {
            std::vector<uint8_t> weights(width * width / 2);
            std::vector<uint8_t> scales(width * width / 32);
            for (auto & v : weights) v = uint8_t(random());
            for (auto & v : scales) v = uint8_t(120 + random() % 3);
            std::vector<float> importance(width);
            for (int k = 0; k < width; ++k) {
                // A deterministic nonuniform observed second-moment distribution.
                importance[k] = refined ? .01f + float((k * 17 + expert) % 29) : 1.f;
            }
            quant::NativeProjection native{width, width, weights, scales};
            result[expert][projection] = quant::encode(native,
                projection == 2 ? GGML_TYPE_Q2_K : GGML_TYPE_IQ2_XXS,
                importance, [] { return true; });
        }
    }
    return result;
}

// Q8_1 GEMV uses 32-value block scales rounded to F16. The affine Q2_K
// correction also uses the F16 unquantized sum; that distinct correction is
// covered by the stated numerical error screen, not asserted bit-identical.
static void round_activation(std::vector<float> & x, bool bulk) {
    if (bulk) {
        for (float & v : x) v = bf16(v);
        return;
    }
    for (int block = 0; block < width; block += 32) {
        float maximum = 0;
        for (int k = 0; k < 32; ++k) maximum = std::max(maximum, std::abs(x[block + k]));
        const float scale = maximum / 127.f, stored_scale = fp16(scale);
        for (int k = 0; k < 32; ++k) {
            x[block + k] = maximum ? std::round(x[block + k] / scale) * stored_scale : 0;
        }
    }
}

static std::vector<float> cpu_reference(const Candidates & candidates,
        const std::vector<float> & input, const std::vector<float> & shared,
        const std::vector<int32_t> & ids, const std::vector<float> & routing,
        int tokens, bool bulk) {
    std::array<std::array<std::vector<float>, 3>, experts> matrices;
    for (int e = 0; e < experts; ++e) for (int p = 0; p < 3; ++p) {
        auto & matrix = matrices[e][p];
        matrix.resize(width * width);
        for (int row = 0; row < width; ++row)
            candidates[e][p].decode_row(row, {matrix.data() + row * width, width});
        if (bulk) for (float & v : matrix) v = bf16(v);
    }
    auto output = shared;
    for (int token = 0; token < tokens; ++token) {
        std::vector<float> x(input.begin() + token * width, input.begin() + (token + 1) * width);
        round_activation(x, bulk);
        for (int route = 0; route < routes; ++route) {
            const int slot = token * routes + route, e = ids[slot];
            if (!routing[slot]) continue;
            std::vector<float> hidden(width);
            for (int row = 0; row < width; ++row) {
                float gate = 0, up = 0;
                for (int k = 0; k < width; ++k) {
                    gate += matrices[e][0][row * width + k] * x[k];
                    up += matrices[e][1][row * width + k] * x[k];
                }
                gate = std::min(gate, 10.f);
                up = std::clamp(up, -10.f, 10.f);
                hidden[row] = (gate / (1.f + std::exp(-gate))) * up;
            }
            round_activation(hidden, bulk);
            for (int row = 0; row < width; ++row) {
                float down = 0;
                for (int k = 0; k < width; ++k) down += matrices[e][2][row * width + k] * hidden[k];
                output[token * width + row] += routing[slot] * down;
            }
        }
    }
    return output;
}

static void check(ggml_backend_t backend, const Candidates & initial, const Candidates & refined, int tokens) {
    const bool bulk = tokens > 1;
    ggml_init_params params{64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true};
    auto * ctx = ggml_init(params);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routes, tokens);
    auto * routing = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, routes, tokens);
    auto * shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    auto * pointers = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, experts, 6);
    auto * formats = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, experts);
    auto * output = bulk
        ? ggml_ds41_bulk_ffn(ctx, input, ids, routing, pointers, formats, shared, width, 10.f)
        : ggml_ds41_adaptive_ffn(ctx, input, ids, routing, pointers, formats, shared, width, 10.f);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::vector<float> inputs(width * tokens), shared_values(width * tokens), weights(routes * tokens);
    std::vector<int32_t> selected(routes * tokens);
    for (size_t i = 0; i < inputs.size(); ++i) {
        inputs[i] = .2f * std::sin(float(i) * .137f) + .07f * std::cos(float(i) * .031f);
        shared_values[i] = .001f * float(int(i % 7) - 3);
    }
    for (int t = 0; t < tokens; ++t) for (int r = 0; r < routes; ++r) {
        selected[t * routes + r] = (t + (r == 2 ? 0 : r)) % experts;
        weights[t * routes + r] = r == 2 ? 0.f : r == 0 ? .35f : .65f;
    }
    ggml_backend_tensor_set(input, inputs.data(), 0, inputs.size() * sizeof(float));
    ggml_backend_tensor_set(shared, shared_values.data(), 0, shared_values.size() * sizeof(float));
    ggml_backend_tensor_set(ids, selected.data(), 0, selected.size() * sizeof(int32_t));
    ggml_backend_tensor_set(routing, weights.data(), 0, weights.size() * sizeof(float));
    hipStream_t stream;
    assert(hipStreamCreate(&stream) == hipSuccess);
    {
        AdaptiveMixedRegistry registry(width, width, experts, 8 << 20,
            [](int, int, auto &) -> std::shared_ptr<PinnedExpertStorage> { throw std::runtime_error("no native promotion in fixture"); },
            0, false, true);
        // Baseline pointers are valid until first replacement and retained by this scope.
        std::vector<std::shared_ptr<PinnedExpertStorage>> baseline;
        std::vector<uint64_t> table(6 * experts);
        auto store = [&](const Expert & expert) {
            std::array<size_t, 3> sizes;
            for (int p = 0; p < 3; ++p) sizes[p] = expert[p].payload.size();
            return PinnedExpertStorage::allocate_and_fill(registry.candidate_budget(), sizes,
                [&](size_t p, void * destination, size_t bytes) { std::memcpy(destination, expert[p].payload.data(), bytes); });
        };
        for (int e = 0; e < experts; ++e) {
            baseline.push_back(store(initial[e]));
            for (int p = 0; p < 3; ++p) table[p * experts + e] = reinterpret_cast<uintptr_t>(baseline.back()->projection(p));
        }
        ggml_backend_tensor_set(pointers, table.data(), 0, table.size() * sizeof(uint64_t));
        std::vector<uint8_t> codec(experts, 16);
        ggml_backend_tensor_set(formats, codec.data(), 0, codec.size());
        registry.bind_layer(0, static_cast<uint64_t *>(pointers->data), static_cast<uint8_t *>(formats->data), table);
        std::vector<float> previous_output;
        for (int generation = 0; generation < 2; ++generation) {
            const auto & candidates = generation ? refined : initial;
            for (int e = 0; e < experts; ++e) {
                auto owner = store(candidates[e]);
                const auto incumbent = registry.incumbent_snapshot(0, e);
                assert(registry.submit_compact_candidate(0, e, owner, incumbent.version));
            }
            const auto expected_publications = uint64_t((generation + 1) * experts);
            // A per-layer copy event may defer expert two to the next owner pump.
            for (int pump = 0; pump < 8 && registry.stats().compact_published < expected_publications; ++pump) {
                registry.before_graph(stream);
                assert(hipStreamSynchronize(stream) == hipSuccess);
            }
            assert(registry.stats().compact_published == expected_publications);
            for (int e = 0; e < experts; ++e) assert(registry.incumbent_snapshot(0, e).version == uint64_t(generation + 1));
            assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            registry.after_graph(stream);
            assert(hipStreamSynchronize(stream) == hipSuccess);
            std::vector<float> actual(width * tokens);
            ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
            if (generation) {
                assert(!std::equal(actual.begin(), actual.end(), previous_output.begin()));
            }
            previous_output = actual;
            const auto reference = cpu_reference(candidates, inputs, shared_values, selected, weights, tokens, bulk);
            double squared = 0, energy = 0;
            float maximum = 0, peak = 0;
            for (size_t i = 0; i < actual.size(); ++i) {
                assert(std::isfinite(actual[i]) && std::isfinite(reference[i]));
                const float error = actual[i] - reference[i];
                squared += double(error) * error;
                energy += double(reference[i]) * reference[i];
                maximum = std::max(maximum, std::abs(error));
                peak = std::max(peak, std::abs(reference[i]));
            }
            const double nmse = squared / std::max(energy, 1e-30);
            std::cout << "candidate generation=" << generation << " tokens=" << tokens
                      << " NMSE=" << nmse << " max_abs=" << maximum << " reference_peak=" << peak << std::endl;
            assert(nmse < 1e-5 && maximum < .01f * peak);
        }
    }
    assert(hipStreamDestroy(stream) == hipSuccess);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    const auto initial = encode_candidates(false), refined = encode_candidates(true);
    bool changed = false;
    for (int e = 0; e < experts; ++e) for (int p = 0; p < 3; ++p)
        changed |= initial[e][p].payload != refined[e][p].payload;
    assert(changed);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    for (int tokens : {1, 17, 129}) check(backend, initial, refined, tokens);
    ggml_backend_free(backend);
}
