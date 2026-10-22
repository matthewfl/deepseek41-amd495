#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdint>
int main() {
    auto *context = ggml_init({128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true});
    assert(context);
    auto *external = ggml_new_tensor_1d(context, GGML_TYPE_F32, 64);
    auto buffer = ggml_backend_alloc_ctx_tensors_from_buft(context, ggml_backend_cpu_buffer_type());
    assert(buffer);
    auto *output = ggml_scale(context, external, 2);
    auto *graph = ggml_new_graph_custom(context, 128, false);
    ggml_build_forward_expand(graph, output);
    auto allocator = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    assert(ggml_gallocr_alloc_graph(allocator, graph));
    assert(ggml_gallocr_owns_tensor(allocator, output));
    assert(!ggml_gallocr_owns_tensor(allocator, external));
    assert(!ggml_gallocr_owns_tensor(allocator, nullptr));
    auto *view = ggml_view_1d(context, output, 32, 16);
    assert(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
    assert(ggml_gallocr_owns_tensor(allocator, view));
    // Address containment catches aliases even through a different buffer handle.
    auto alias = *external;
    alias.data = static_cast<char *>(output->data) + 16;
    assert(ggml_gallocr_owns_tensor(allocator, &alias));
    alias.data = reinterpret_cast<void *>(UINTPTR_MAX - 1);
    assert(ggml_gallocr_owns_tensor(allocator, &alias));
    alias.data = nullptr;
    assert(!ggml_gallocr_owns_tensor(allocator, &alias));
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
}
