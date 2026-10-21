// Actual indexed and dense attention: cropped analytic bounds versus populated masks.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-cuda-workspace.h"
#include <memory>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr int dimension = 512, heads = 4, tokens = 129, window = 128, keep = 512;
struct PoolObserver final : ggml_cuda_workspace_provider {
    size_t used = 0, peak = 0;
    struct Ticket final : ggml_cuda_workspace_reservation {
        PoolObserver &owner;
        size_t bytes;
        Ticket(PoolObserver &owner, size_t bytes) : owner(owner), bytes(bytes) {}
        ~Ticket() override { retire_after_physical_free(); }
        void mark_materialized() noexcept override {}
        void retire_after_physical_free() noexcept override {
            assert(owner.used >= bytes);
            owner.used -= bytes;
            bytes = 0;
        }
    };
    std::unique_ptr<ggml_cuda_workspace_reservation>
    reserve(size_t bytes, ggml_cuda_workspace_kind kind) override {
        const size_t charge = kind == ggml_cuda_workspace_kind::PoolPhysical ? bytes : 0;
        auto ticket = std::make_unique<Ticket>(*this, charge);
        used += charge;
        peak = std::max(peak, used);
        return ticket;
    }
};
struct Context {
    ggml_context *value = ggml_init({2 << 20, nullptr, true});
    ~Context() { ggml_free(value); }
};
struct Graph {
    Context context;
    ggml_tensor *output = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_gallocr_t allocator = nullptr;
    Graph(ggml_backend_t backend, ggml_tensor *query, ggml_tensor *kv,
          ggml_tensor *selection, ggml_tensor *mask, ggml_tensor *sinks,
          int position, int prior, int ratio) {
        auto *ctx = context.value;
        output = ggml_flash_attn_ext(ctx, query, kv, kv, mask,
            1.f / std::sqrt(float(dimension)), 0.f, 0.f);
        ggml_flash_attn_ext_set_prec(output, GGML_PREC_F32);
        ggml_flash_attn_ext_add_sinks(output, sinks);
        ggml_flash_attn_ext_set_ds4_inverse_rope(output, position, 10000.f,
            1.f / 16.f, 1.f, 1.f, 32.f, 1.f, 4096, true);
        ggml_flash_attn_ext_set_ds4_sparse(output, prior + tokens, window,
                                              selection ? -keep : 0, 32);
        if (selection) ggml_flash_attn_ext_set_ds4_indexer_topk(output, selection);
        if (!mask) ggml_flash_attn_ext_set_ds4_causal_ratio(output, ratio);
        ggml_set_output(output);
        graph = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(graph, output);
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        assert(ggml_gallocr_alloc_graph(allocator, graph));
    }
    ~Graph() { ggml_gallocr_free(allocator); }
    std::vector<float> run(ggml_backend_t backend, PoolObserver *observer = nullptr) {
        ggml_cuda_graph_pool_estimate scratch;
        if (observer) {
            ggml_backend_cuda_trim_pool(backend);
            assert(!observer->used);
            observer->peak = 0;
            assert(ggml_backend_cuda_size_graph_pool(
                ggml_backend_get_default_buffer_type(backend), graph, &scratch));
            assert(scratch.complete);
        }
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> values(size_t(ggml_nelements(output)));
        ggml_backend_tensor_get(output, values.data(), 0, values.size() * sizeof(float));
        if (observer) {
            assert(observer->peak <= scratch.total_charge);
            std::printf("dense cropped scratch peak=%zu bound=%zu\n",
                        observer->peak, scratch.total_charge);
        }
        return values;
    }
};
void test(ggml_backend_t backend, int ratio, int prior, ggml_type type,
          int position = 3072, bool indexed = true, PoolObserver *observer = nullptr) {
    const int compressed = indexed ? (position + tokens) / ratio : 0;
    const int rows = prior + tokens + compressed;
    Context inputs;
    auto *ctx = inputs.value;
    auto *query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dimension, tokens, heads);
    auto *kv = ggml_new_tensor_3d(ctx, type, dimension, rows, 1);
    auto *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows, tokens);
    auto *selection = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, keep, tokens);
    auto *sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::mt19937 random(29 + unsigned(ratio * 137 + prior));
    std::uniform_real_distribution<float> sample(-.4f, .4f);
    for (auto *tensor : {query, kv, sinks}) {
        std::vector<float> values(size_t(ggml_nelements(tensor)));
        for (auto &v : values) v = sample(random);
        if (tensor->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half(values.size());
            std::transform(values.begin(), values.end(), half.begin(), ggml_fp32_to_fp16);
            ggml_backend_tensor_set(tensor, half.data(), 0, half.size() * sizeof(half[0]));
        } else ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
    }
    std::vector<int32_t> selected(size_t(keep) * tokens);
    std::vector<ggml_fp16_t> masks(size_t(rows) * tokens);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < keep; ++j)
            selected[size_t(t) * keep + j] = j * compressed / keep;
        for (int r = 0; r < rows; ++r) {
            bool visible;
            if (r < prior + tokens) {
                const int key = position - prior + r;
                visible = key <= position + t && key >= position + t - window + 1;
            } else visible = r - prior - tokens < (position + t + 1) / ratio;
            masks[size_t(t) * rows + r] = ggml_fp32_to_fp16(visible ? 0.f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(selection, selected.data(), 0, selected.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask, masks.data(), 0, masks.size() * sizeof(masks[0]));
    {
        Graph explicit_mask(backend, query, kv, indexed ? selection : nullptr, mask, sinks, position, prior, ratio);
        Graph analytic(backend, query, kv, indexed ? selection : nullptr, nullptr, sinks, position, prior, ratio);
        const auto reference = explicit_mask.run(backend, observer);
        const auto actual = analytic.run(backend, observer);
        double error = 0, scale = 0;
        float maximum = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            assert(std::isfinite(actual[i]) && std::isfinite(reference[i]));
            const double difference = double(actual[i]) - reference[i];
            error += difference * difference;
            scale += double(reference[i]) * reference[i];
            maximum = std::max(maximum, float(std::abs(difference)));
        }
        std::printf("cropped attention ratio=%d prior=%d KV=%s NMSE=%.9g maxabs=%.9g exact=%d\n",
            ratio, prior, ggml_type_name(type), error / std::max(scale, 1e-30), maximum,
            int(!std::memcmp(actual.data(), reference.data(), actual.size() * sizeof(float))));
        if (indexed)
            assert(!std::memcmp(actual.data(), reference.data(), actual.size() * sizeof(float)));
        else {
            // Dense analytic dispatch uses its qualified single-head reduction,
            // unlike the explicit-mask grouped path; both retain F32 arithmetic.
            assert(error / std::max(scale, 1e-30) < 1e-6);
            assert(maximum < 1e-5f);
        }
    }
    ggml_backend_buffer_free(buffer);
}
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto *backend = ggml_backend_cuda_init(0);
    if (!backend) return 77;
    auto observer = std::make_shared<PoolObserver>();
    assert(ggml_backend_cuda_set_workspace_provider(backend, observer));
    for (int ratio : {1, 2, 4})
        for (int prior : {0, 64, 128})
            for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) test(backend, ratio, prior, type);
    for (int position : {1, 3072})
        for (int prior : {0, position == 1 ? 1 : 64, std::min(position, window)})
            for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32})
                test(backend, 1, prior, type, position, false, observer.get());
    ggml_backend_synchronize(backend);
    ggml_backend_cuda_trim_pool(backend);
    assert(!observer->used);
    ggml_backend_free(backend);
    assert(ggml_backend_cuda_clear_workspace_provider(0, observer));
}
