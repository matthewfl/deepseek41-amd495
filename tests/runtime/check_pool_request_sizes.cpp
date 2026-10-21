#include "ggml-cuda/pool-sizing.h"
#include <cassert>
#include <cstdio>

int main() {
    for (size_t bytes : {size_t(1), size_t(255), size_t(256), size_t(4095),
                         size_t(4) << 20, size_t(504168448)}) {
        const size_t legacy = 256 * ((size_t(1.05 * bytes) + 255) / 256);
        assert(ggml_cuda_pool_cold_bytes(bytes) == legacy);
        assert(ggml_cuda_pool_cold_charge(bytes) == ((legacy + 4095) / 4096) * 4096);
    }
    assert(!ggml_cuda_pool_cold_charge(0));
    for (int operation = 0; operation < 4; ++operation) {
        bool rejected = false;
        try {
            if (operation == 0) (void)ggml_cuda_pool_cold_bytes(SIZE_MAX);
            if (operation == 1) (void)ggml_cuda_pool_checked_mul(SIZE_MAX, 2);
            if (operation == 2) (void)ggml_cuda_workspace_page_charge(SIZE_MAX);
            if (operation == 3) (void)ggml_cuda_mmq_activation_bytes(512, 2, 128, 36, 0, 144);
        } catch (const std::bad_alloc &) { rejected = true; }
        assert(rejected);
    }
    const auto grouped = ggml_cuda_bf16_blas_sizes(4096, 1024, 8192, true, true, true);
    assert(grouped.weights_elements == size_t(4096) * 1024);
    assert(grouped.activation_elements == size_t(4096) * 8192);
    assert(grouped.output_elements == size_t(1024) * 8192);
    assert(ggml_cuda_matrix_pack_elements(true, 4096, 8192, size_t(4096) * 8192 * 8)
           == size_t(4096) * 8192); // Serial groups share ONE matrix pack.
    const auto head = ggml_cuda_bf16_blas_sizes(5120, 163840, 1, false, true, true);
    assert(!head.weights_elements && head.activation_elements == 5120 && head.output_elements == 163840);
    ggml_cuda_pool_fragment head_bound;
    head_bound.add(head.activation_elements * 2);
    head_bound.add(head.output_elements * 2);
    assert(head_bound.transient_charge < (1u << 20)); // Tied head is not chunk8192.
    const auto routes = ggml_cuda_mmq_route_sizes(5, 3, 128, 128);
    assert(routes.src_ids == 15 && routes.dst_ids == 143 && routes.expert_bounds == 129);
    assert(ggml_cuda_mmq_activation_bytes(5120, 15, 128, 36, 32, 144) == 104832);
    ggml_cuda_pool_fragment retained;
    retained.add(4096, true);
    retained.add(8192, true);
    retained.add(1024);
    assert(retained.retained_charge == 20480 && retained.transient_charge == 4096);
    assert(!retained.supported); // A size fragment is not coverage evidence.
    std::puts("PASS checked cold charges, one-matrix packing, actual head width, MMQ routes and retained sums");
}
