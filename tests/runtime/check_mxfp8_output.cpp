#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"
#include "ggml-cuda-workspace.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <memory>
#include <mutex>
// Limit only real GGML pool allocations. Input/output graph buffers and BLAS
// platform workspace deliberately belong to separate component domains.
struct PoolBudget final : ggml_cuda_workspace_provider {
    static constexpr size_t cap = 4u << 20;
    std::mutex mutex;
    size_t used = 0, peak = 0;
    struct Ticket final : ggml_cuda_workspace_reservation {
        PoolBudget &owner;
        size_t bytes;
        Ticket(PoolBudget &owner, size_t bytes) : owner(owner), bytes(bytes) {}
        ~Ticket() override { retire_after_physical_free(); }
        void mark_materialized() noexcept override {}
        void retire_after_physical_free() noexcept override {
            std::lock_guard<std::mutex> lock(owner.mutex);
            assert(owner.used >= bytes);
            owner.used -= bytes;
            bytes = 0;
        }
    };
    std::unique_ptr<ggml_cuda_workspace_reservation>
    reserve(size_t bytes, ggml_cuda_workspace_kind kind) override {
        std::lock_guard<std::mutex> lock(mutex);
        const size_t charge = kind == ggml_cuda_workspace_kind::PoolPhysical ? bytes : 0;
        if (charge > cap - used)
            throw std::bad_alloc();
        auto ticket = std::make_unique<Ticket>(*this, charge);
        used += charge;
        peak = std::max(peak, used);
        return ticket;
    }
};

static void check(ggml_backend_t backend, int tokens, int groups, bool precise,
                  bool permuted = false, bool broadcast = false, PoolBudget *observed = nullptr,
                  int output_rows = 97) {
    if (observed) {
        ggml_backend_cuda_trim_pool(backend);
        assert(!observed->used);
        observed->peak = 0;
    }
    constexpr int K = 256;
    const int M = output_rows; // Odd output stride catches incorrect temporary ldc.
    auto *ctx = ggml_init(
        {64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true});
    assert(ctx);
    const int weight_groups = broadcast ? 1 : groups;
    auto *w = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP8, K, M, weight_groups);
    auto *storage = permuted ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, groups, tokens + 3)
                             : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, tokens + 3, groups);
    auto *x = ggml_view_3d(ctx, storage, K, tokens, groups, storage->nb[permuted ? 2 : 1],
                           storage->nb[permuted ? 1 : 2], 0);
    auto *inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(inputs);
    std::vector<block_mxfp8> packed(M * weight_groups);
    std::vector<float> weights(K * M * weight_groups), activation(K * (tokens + 3) * groups);
    for (int r = 0; r < M * weight_groups; r++) {
        for (int b = 0; b < 8; b++)
            packed[r].e[b] = uint8_t(120 + (r + b) % 4);
        for (int k = 0; k < K; k++)
            packed[r].qs[k] =
                uint8_t(8 + (r * 13 + k * 7) % 48) | uint8_t((r + k) % 3 == 0 ? 128 : 0);
        dequantize_row_mxfp8(&packed[r], weights.data() + r * K, K);
    }
    for (size_t i = 0; i < activation.size(); i++)
        activation[i] = .1f * std::sin(float(i) * .017f);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size() * sizeof(block_mxfp8));
    ggml_backend_tensor_set(storage, activation.data(), 0, activation.size() * 4);
    auto *out = ggml_mul_mat(ctx, w, x);
    if (precise)
        ggml_mul_mat_set_prec(out, GGML_PREC_F32);
    constexpr size_t guard = 256;
    auto *output = ggml_backend_alloc_buffer(backend, ggml_nbytes(out) + 2 * guard);
    assert(output);
    ggml_backend_buffer_clear(output, 0x5a);
    assert(ggml_backend_tensor_alloc(
               output, out, static_cast<uint8_t *>(ggml_backend_buffer_get_base(output)) + guard) ==
           GGML_STATUS_SUCCESS);
    auto *graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);
    ggml_cuda_graph_pool_estimate pool_bound;
    assert(ggml_backend_cuda_size_graph_pool(
        ggml_backend_get_default_buffer_type(backend), graph, &pool_bound));
    assert(pool_bound.complete && !pool_bound.unsupported_nodes);
    auto allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(allocator, graph));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    std::vector<float> actual(M * tokens * groups);
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * 4);
    for (float value : actual)
        assert(std::isfinite(value));
    double error = 0, signal = 0, maxabs = 0, old_error = 0;
    for (int g = 0; g < groups; g++)
        for (int t = 0; t < tokens; t++)
            for (int r = 0; r < M; r++) {
                // Keep the constrained allocation test quick while checking
                // every group, strided interior columns, midpoint and tail.
                if (tokens > 1024 && t % 64 != 0 && t != tokens / 2 && t != tokens - 1)
                    continue;
                double sum = 0;
                for (int k = 0; k < K; k++) {
                    const size_t input_row =
                        permuted ? size_t(t) * groups + g : size_t(g) * (tokens + 3) + t;
                    float a = activation[input_row * K + k];
                    if (tokens > 8)
                        a = ggml_bf16_to_fp32(ggml_fp32_to_bf16(a));
                    sum += double(weights[((broadcast ? 0 : g) * M + r) * K + k]) * a;
                }
                const float old_reference = float(sum);
                float reference = old_reference;
                if (tokens > 8 && !precise)
                    reference = ggml_bf16_to_fp32(ggml_fp32_to_bf16(reference));
                const float value = actual[(size_t(g) * tokens + t) * M + r];
                assert(std::isfinite(value));
                double d = double(value) - reference;
                error += d * d;
                signal += double(reference) * reference;
                maxabs = std::max(maxabs, std::abs(d));
                d = double(value) - old_reference;
                old_error += d * d;
            }
    const double nmse = error / std::max(signal, 1e-30);
    printf("MXFP8 output tokens%d groups%d explicitF32%d NMSE%.12g maxabs%.12g oldF32_NMSE%.12g\n",
           tokens, groups, int(precise), nmse, maxabs, old_error / std::max(signal, 1e-30));
    assert(nmse < 1e-8 && maxabs < 1e-3); // Independent dequantized F64-dot oracle.
    std::vector<uint8_t> canary(guard);
    auto *base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(output));
    assert(hipMemcpy(canary.data(), base, guard, hipMemcpyDeviceToHost) == hipSuccess);
    for (auto c : canary)
        assert(c == 0x5a);
    assert(hipMemcpy(canary.data(), base + guard + ggml_nbytes(out), guard,
                     hipMemcpyDeviceToHost) == hipSuccess);
    for (auto c : canary)
        assert(c == 0x5a);
    if (observed) {
        assert(observed->peak <= pool_bound.total_charge);
        std::printf("MXFP8 checked graph scratch peak%zu bound%zu retained%zu\n",
            observed->peak, pool_bound.total_charge, pool_bound.retained_charge);
    }
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(output);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}
int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    {
        auto *constrained = ggml_backend_cuda_init(0);
        assert(constrained);
        auto budget = std::make_shared<PoolBudget>();
        // The previous all-groups pack alone exceeded the entire budget.
        bool rejected = false;
        try {
            (void)budget->reserve(size_t(256) * 2057 * 3 * 4,
                                  ggml_cuda_workspace_kind::PoolPhysical);
        } catch (const std::bad_alloc &) {
            rejected = true;
        }
        assert(rejected && budget->used == 0);
        assert(ggml_backend_cuda_set_workspace_provider(constrained, budget));
        for (bool permuted : {false, true})
            for (bool broadcast : {false, true})
                check(constrained, 2057, 3, false, permuted, broadcast, budget.get());
        ggml_backend_cuda_trim_pool(
            constrained); // Retire thread copy staging and captured pool owners.
        ggml_backend_free(constrained);
        assert(ggml_backend_cuda_clear_workspace_provider(0, budget));
        assert(budget->used == 0 && budget->peak <= PoolBudget::cap);
        std::printf("MXFP8 matrix-pack constrained pool PASS peak%zu cap%zu oldpack%zu\n",
                    budget->peak, PoolBudget::cap, size_t(256) * 2057 * 3 * 4);
    }
    auto *backend = ggml_backend_cuda_init(0);
    assert(backend);
    for (int tokens : {1, 2, 3, 4, 5, 8, 9, 33, 513})
        for (int groups : {1, 3})
            for (bool precise : {false, true})
                check(backend, tokens, groups, precise);
    // Exercise the RDNA3.5 two-row five-column launch with an odd tail row.
    check(backend, 5, 1, false, false, false, nullptr, 8193);
    check(backend, 5, 3, true, true, false, nullptr, 4097);
    ggml_backend_free(backend);
}
