#include "common/reusable_graph_metadata.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>
using namespace luce::common;
static std::vector<float> evaluate(ReusableGraphMetadata &metadata,
        ggml_backend_t backend, const std::shared_ptr<PinnedOwnerPool> &pool,
        const std::shared_ptr<MandatoryWorkspaceCudaProvider> &provider,
        ggml_gallocr_t allocator, ggml_backend_buffer_t input_buffer,
        void *input_data, int rows, size_t metadata_bytes) {
    auto *context = metadata.context(backend, pool, metadata_bytes, [&](size_t bytes) {
        return provider->reserve(bytes, ggml_cuda_workspace_kind::HostGraphBuffer);
    });
    assert(context);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> control(context, ggml_free);
    auto *input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 256, rows);
    ggml_set_input(input);
    assert(ggml_backend_tensor_alloc(input_buffer, input, input_data) == GGML_STATUS_SUCCESS);
    auto *output = input;
    // Reusing metadata replaces all tensor headers and native graph keys.
    for (int i = 0; i < 8; ++i)
        output = ggml_scale_bias(context, output, 0.5f, float(i + 1) / 16);
    auto *graph = ggml_new_graph_custom(context, 128, false);
    ggml_build_forward_expand(graph, output);
    assert(ggml_gallocr_alloc_graph(allocator, graph));
    for (int repeat = 0; repeat < 3; ++repeat)
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(256 * rows);
    ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(float));
    return result;
}
int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) return 77;
    auto pool = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, size_t(64) << 20);
    auto provider = std::make_shared<MandatoryWorkspaceCudaProvider>(bank, 4096, pool);
    assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
    auto *input_context = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    assert(input_context);
    auto *input = ggml_new_tensor_2d(input_context, GGML_TYPE_F32, 256, 129);
    auto input_buffer = ggml_backend_alloc_ctx_tensors(input_context, backend);
    assert(input_buffer);
    std::mt19937 random(495);
    std::vector<float> values(256 * 129);
    for (auto &value : values) value = float(int(random() % 2001) - 1000) / 1024;
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto reused_allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(reused_allocator);
    {
        ReusableGraphMetadata reused;
        for (int rows : {129, 7, 65, 8, 129}) {
            const size_t bytes = rows >= 64 ? 2 << 20 : 128 << 10;
            const auto actual = evaluate(reused, backend, pool, provider, reused_allocator,
                input_buffer, input->data, rows, bytes);
            ReusableGraphMetadata independent;
            auto private_allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            assert(private_allocator);
            const auto expected = evaluate(independent, backend, pool, provider, private_allocator,
                input_buffer, input->data, rows, bytes);
            assert(actual == expected);
            for (size_t i = 0; i < actual.size(); ++i) {
                float oracle = values[i];
                for (int step = 0; step < 8; ++step) oracle = oracle * 0.5f + float(step + 1) / 16;
                assert(std::isfinite(actual[i]) && std::abs(actual[i] - oracle) < 1e-6f);
            }
            // Retire capture keys before freeing their bound device storage.
            independent.reset();
            ggml_gallocr_free(private_allocator);
        }
        reused.reset();
    }
    ggml_gallocr_free(reused_allocator);
    ggml_backend_buffer_free(input_buffer);
    ggml_free(input_context);
    ggml_backend_cuda_trim_pool(backend);
    assert(ggml_backend_cuda_clear_workspace_provider(0, provider));
    provider->context_destroyed();
    assert(bank->snapshot().physical == 0 && bank->snapshot().used == 0 && !bank->snapshot().poisoned);
    ggml_backend_free(backend);
}
