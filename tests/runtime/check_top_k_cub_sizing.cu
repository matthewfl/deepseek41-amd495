// Candidate-prefill hipCUB scratch: query metadata first, then execute real
// top-k with a cold pool and independently check its numerical result.
#include "top-k.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <vector>
int main() {
    auto backend = ggml_backend_cuda_init(0);
    if (!backend)
        return 77;
    auto *native = static_cast<ggml_backend_cuda_context *>(backend->context);
    for (int columns : {2048, 4096})
        for (int rows : {1, 5, 64}) {
            ggml_backend_cuda_trim_pool(backend);
            ggml_cuda_scratch_stats before{}, after{};
            assert(ggml_backend_cuda_get_scratch_stats(backend, &before));
            assert(!before.physical);
            auto *ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
            auto *source = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, columns, rows);
            auto *op = ggml_top_k(ctx, source, 2048);
            const auto bound = ggml_cuda_size_top_k_pool(op, 0);
            assert(bound.supported && !bound.retained_charge);
            ggml_cuda_scratch_stats after_query{};
            assert(ggml_backend_cuda_get_scratch_stats(backend, &after_query));
            assert(!after_query.physical && after_query.allocated == before.allocated);
            auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            assert(buffer);
            std::vector<float> input(size_t(columns) * rows);
            for (int row = 0; row < rows; ++row)
                for (int col = 0; col < columns; ++col)
                    input[size_t(row) * columns + col] = float((col * 17 + row * 13) % columns);
            ggml_backend_tensor_set(source, input.data(), 0, ggml_nbytes(source));
            ggml_cuda_op_top_k(*native, op);
            ggml_backend_synchronize(backend);
            std::vector<int32_t> output(size_t(rows) * 2048);
            ggml_backend_tensor_get(op, output.data(), 0, ggml_nbytes(op));
            for (int row = 0; row < rows; ++row) {
                std::vector<int> gold(columns);
                std::iota(gold.begin(), gold.end(), 0);
                std::sort(gold.begin(), gold.end(), [&](int a, int b) {
                    return input[size_t(row) * columns + a] > input[size_t(row) * columns + b];
                });
                for (int i = 0; i < 2048; ++i)
                    assert(output[size_t(row) * 2048 + i] == gold[i]);
            }
            assert(ggml_backend_cuda_get_scratch_stats(backend, &after));
            assert(after.physical && !after.in_use &&
                   after.physical == after.allocated - before.allocated);
            assert(after.physical <= bound.transient_charge);
            printf("PASS k2048 cols%d rows%d: actual_pool=%zu bounded=%zu largest_raw=%zu "
                   "exact_topk\n",
                   columns, rows, after.physical, bound.transient_charge, bound.largest_request);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    ggml_backend_cuda_trim_pool(backend);
    ggml_backend_free(backend);
}
