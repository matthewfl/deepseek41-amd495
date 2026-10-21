#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <cassert>
#include <array>
#include <cstdio>

int main() {
    auto *ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    assert(ctx);
    auto *weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 512);
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2);
    auto *dest = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 2);
    auto *view = ggml_view_2d(ctx, weights, 256, 512, weights->nb[1], 0);
    auto *product = ggml_mul_mat(ctx, view, input);
    auto *scaled = ggml_scale(ctx, product, 2.f);
    auto *copy = ggml_cpy(ctx, scaled, dest);
    auto *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, copy);
    auto buft = ggml_backend_cpu_buffer_type();
    auto alloc = ggml_gallocr_new(buft);
    std::array<ggml_tensor*, 2> external{weights, dest};
    size_t estimated = 0, ordinary = 0, repeated = 0;
    ggml_gallocr_reserve_n_size_external(alloc, gf, nullptr, nullptr,
        external.data(), external.size(), &estimated);
    assert(!weights->data && !weights->buffer && !dest->data && !dest->buffer);
    assert(!view->data && view->view_src == weights);
    ggml_gallocr_reserve_n_size(alloc, gf, nullptr, nullptr, &ordinary);
    assert(ordinary > estimated + ggml_nbytes(weights) / 2);
    ggml_gallocr_reserve_n_size_external(alloc, gf, nullptr, nullptr,
        external.data(), external.size(), &repeated);
    assert(repeated == estimated);

    // Compare to the allocator's actual externally buffered tensor semantics.
    auto wb = ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(weights));
    auto db = ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(dest));
    assert(wb && db);
    assert(ggml_backend_tensor_alloc(wb, weights, ggml_backend_buffer_get_base(wb)) == GGML_STATUS_SUCCESS);
    assert(ggml_backend_tensor_alloc(db, dest, ggml_backend_buffer_get_base(db)) == GGML_STATUS_SUCCESS);
    size_t physical_external = 0;
    ggml_gallocr_reserve_n_size(alloc, gf, nullptr, nullptr, &physical_external);
    assert(physical_external == estimated);
    assert(ggml_gallocr_reserve(alloc, gf));
    assert(ggml_gallocr_alloc_graph(alloc, gf));
    assert(product->data != weights->data && scaled->data != weights->data);
    assert(copy->data == dest->data);
    // A unary in-place-capable op still needs its own temporary when its
    // parent is external; it must not borrow that parent's storage.
    auto *external_input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096);
    auto *unary = ggml_scale(ctx, external_input, 3.f);
    auto *unary_graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(unary_graph, unary);
    size_t unary_size = 0;
    ggml_gallocr_reserve_n_size_external(alloc, unary_graph, nullptr, nullptr,
        &external_input, 1, &unary_size);
    assert(unary_size >= ggml_nbytes(unary));
    assert(!external_input->data && !unary->data);
    // Allocation after the sizing-only call rebuilds an executable plan,
    // rather than reusing its transient external ownership annotations.
    assert(ggml_gallocr_alloc_graph(alloc, unary_graph));
    assert(external_input->data && unary->data);
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(db);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    std::printf("External sizing matches buffered graph: %zu bytes\n", estimated);
}
