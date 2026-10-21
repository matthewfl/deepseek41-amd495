#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>

// Allocation requests shared by execution and startup scratch sizing. Each
// concurrently live allocation is rounded independently by the legacy pool.
inline size_t ggml_cuda_pool_checked_add(size_t a, size_t b) {
    if (a > SIZE_MAX - b) throw std::bad_alloc();
    return a + b;
}
inline size_t ggml_cuda_pool_checked_mul(size_t a, size_t b) {
    if (a && b > SIZE_MAX / a) throw std::bad_alloc();
    return a * b;
}
inline size_t ggml_cuda_pool_cold_bytes(size_t bytes) {
    if (!bytes) return 0;
    if (bytes > SIZE_MAX / 2 || bytes > (uint64_t(1) << 53))
        throw std::bad_alloc();
    return 256 * ((size_t(1.05 * double(bytes)) + 255) / 256);
}
inline size_t ggml_cuda_workspace_page_charge(size_t bytes) {
    constexpr size_t page = 4096;
    return ggml_cuda_pool_checked_add(bytes, page - 1) / page * page;
}
inline size_t ggml_cuda_pool_cold_charge(size_t request) {
    return request ? ggml_cuda_workspace_page_charge(ggml_cuda_pool_cold_bytes(request)) : 0;
}
struct ggml_cuda_pool_fragment {
    bool supported = false;
    const char *reason = "uncovered operator";
    size_t transient_charge = 0;
    size_t retained_charge = 0;
    size_t largest_request = 0;
    void add(size_t bytes, bool retained = false) {
        const auto charge = ggml_cuda_pool_cold_charge(bytes);
        auto &total = retained ? retained_charge : transient_charge;
        total = ggml_cuda_pool_checked_add(total, charge);
        largest_request = std::max(largest_request, bytes);
    }
};
struct ggml_cuda_bf16_blas_requests {
    size_t weights_elements = 0, activation_elements = 0, output_elements = 0;
};
inline ggml_cuda_bf16_blas_requests ggml_cuda_bf16_blas_sizes(
        size_t k, size_t n, size_t columns, bool decode_weights,
        bool convert_activations, bool convert_output) {
    return {decode_weights ? ggml_cuda_pool_checked_mul(k, n) : 0,
            convert_activations ? ggml_cuda_pool_checked_mul(k, columns) : 0,
            convert_output ? ggml_cuda_pool_checked_mul(n, columns) : 0};
}
inline size_t ggml_cuda_mmq_activation_bytes(size_t padded_k, size_t rows,
        size_t tile_x, size_t q8_block_bytes, size_t q8_block_elements,
        size_t mmq_block_bytes) {
    const auto elements = ggml_cuda_pool_checked_mul(padded_k, rows);
    if (!q8_block_elements || elements % q8_block_elements) throw std::bad_alloc();
    return ggml_cuda_pool_checked_add(
        ggml_cuda_pool_checked_mul(elements / q8_block_elements, q8_block_bytes),
        ggml_cuda_pool_checked_mul(tile_x, mmq_block_bytes));
}

struct ggml_cuda_mmq_route_requests {
    size_t src_ids = 0, dst_ids = 0, expert_bounds = 0;
};
inline ggml_cuda_mmq_route_requests ggml_cuda_mmq_route_sizes(
        size_t tokens, size_t experts_used, size_t experts, size_t tile_x) {
    const auto routes = ggml_cuda_pool_checked_mul(tokens, experts_used);
    return {routes, ggml_cuda_pool_checked_add(routes, tile_x),
            ggml_cuda_pool_checked_add(experts, 1)};
}
// Preserve the currently allocated element count (not just the number of SMs).
inline size_t ggml_cuda_softmax_scratch_elements(size_t multiprocessors) {
    return ggml_cuda_pool_checked_mul(multiprocessors, sizeof(float));
}

inline size_t ggml_cuda_matrix_pack_elements(bool reuse_matrix, size_t k,
        size_t columns, size_t all_elements) {
    return reuse_matrix ? ggml_cuda_pool_checked_mul(k, columns) : all_elements;
}
