#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/deepseek4_internal.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
using namespace luce::common;

// Model-free actual Engram apply, including its projection and external
// in-place residual. Alternate row shapes to force allocator plan replacement.
static void check(ggml_backend_t backend, ggml_gallocr_t shared, int rows, ggml_type affine_type) {
    constexpr int width = 32, copies = 4, key_width = 64;
    auto *context = ggml_init({256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true});
    assert(context);
    DeepSeek4Layer layer{};
    layer.engram_wkv = ggml_new_tensor_2d(context, GGML_TYPE_F32, key_width, width * (copies + 1));
    layer.engram_q = ggml_new_tensor_2d(context, affine_type, width, copies);
    layer.engram_k = ggml_new_tensor_2d(context, affine_type, width, copies);
    auto *reference = ggml_new_tensor_2d(context, GGML_TYPE_F32, width * copies, rows);
    auto *actual = ggml_new_tensor_2d(context, GGML_TYPE_F32, width * copies, rows);
    auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    assert(buffer);
    std::vector<float> weights(key_width * width * (copies + 1)), affine(width * copies);
    std::vector<float> initial(width * copies * rows), keys(key_width * rows);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = float(int(i % 19) - 9) / 128;
    for (size_t i = 0; i < affine.size(); ++i) affine[i] = float(int(i % 9) - 4) / 16;
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = float(int(i % 23) - 11) / 64;
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = float(int(i % 17) - 8) / 32;
    std::vector<ggml_bf16_t> bf16(affine.size());
    ggml_fp32_to_bf16_row_ref(affine.data(), bf16.data(), affine.size());
    ggml_backend_tensor_set(layer.engram_wkv, weights.data(), 0, ggml_nbytes(layer.engram_wkv));
    for (auto *tensor : {layer.engram_q, layer.engram_k})
        ggml_backend_tensor_set(tensor, affine_type == GGML_TYPE_F32
            ? static_cast<const void *>(affine.data()) : static_cast<const void *>(bf16.data()),
            0, ggml_nbytes(tensor));
    ggml_backend_tensor_set(reference, initial.data(), 0, ggml_nbytes(reference));
    ggml_backend_tensor_set(actual, initial.data(), 0, ggml_nbytes(actual));
    {
        DeepSeek4EngramApplyRunner owned, borrowed;
        assert(owned.run_device(backend, layer, width, copies, 1e-6f, reference, keys.data(), rows));
        std::vector<float> expected(initial.size()), got(initial.size());
        ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(reference));
        // Keep one runner alive across private -> borrowed -> private ->
        // borrowed transitions. Each apply starts from identical canonical
        // values so stale buffers or an accidentally retained borrow are visible.
        for (bool lend : {false, true, false, true}) {
            ggml_backend_tensor_set(actual, initial.data(), 0, ggml_nbytes(actual));
            assert(borrowed.run_device(backend, layer, width, copies, 1e-6f,
                actual, keys.data(), rows, lend ? shared : nullptr));
            ggml_backend_tensor_get(actual, got.data(), 0, ggml_nbytes(actual));
            for (size_t i = 0; i < got.size(); ++i) {
                assert(std::isfinite(got[i]));
                assert(std::abs(got[i] - expected[i]) < 1e-6f);
            }
        }
        // Explicit release and destructor may free private state, never shared.
        borrowed.release();
        // Null/unbound residual is not proof of independent physical ownership.
        auto unbound = *actual; unbound.data = nullptr; unbound.buffer = nullptr;
        assert(!borrowed.run_device(backend, layer, width, copies, 1e-6f, &unbound, keys.data(), rows, shared));
    }
    // Reuse that same allocator for a different consumer after runner teardown.
    auto *next = ggml_scale(context, actual, 2.f);
    auto *graph = ggml_new_graph_custom(context, 128, false);
    ggml_build_forward_expand(graph, next);
    assert(ggml_gallocr_alloc_graph(shared, graph));
    assert(ggml_gallocr_owns_tensor(shared, next));
    assert(!ggml_gallocr_owns_tensor(shared, actual));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    // A caller must never supply a residual inside the allocator being lent.
    DeepSeek4EngramApplyRunner reject;
    assert(!reject.run_device(backend, layer, width, copies, 1e-6f, next, keys.data(), rows, shared));
    if (ggml_backend_is_cuda(backend))
        ggml_backend_cuda_graph_invalidate_range(backend,
            ggml_get_mem_buffer(context), ggml_get_mem_size(context));
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
}
int main(int argc, char **argv) {
    const bool cpu = argc == 2 && std::strcmp(argv[1], "--cpu") == 0;
    auto backend = cpu ? ggml_backend_cpu_init() : ggml_backend_cuda_init(0);
    assert(backend);
    auto shared = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(shared);
    for (int rows : {6, 63, 64, 96, 257, 8, 129})
        for (auto type : {GGML_TYPE_F32, GGML_TYPE_BF16}) check(backend, shared, rows, type);
    ggml_gallocr_free(shared);
    ggml_backend_free(backend);
    std::cout << "PASS Engram borrowed arena ownership, replans, tail shapes and BF16 affine\n";
}
