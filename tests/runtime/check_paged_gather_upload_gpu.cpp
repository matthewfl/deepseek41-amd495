#include "deepseek4/paged_gather_upload.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace luce::common;
static void check(ggml_backend_t backend, int history_count) {
    constexpr int width = 512, physical = 256;
    auto *ctx = ggml_init({2 << 20, nullptr, true});
    assert(ctx);
    auto *raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, physical);
    auto *ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, history_count + 1);
    auto *current = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto *write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    auto *gathered = ggml_get_rows(ctx, raw, ids);
    auto *updated = ggml_set_rows(ctx, gathered, current, write);
    auto *first = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(first, gathered);
    auto *second = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(second, updated);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::vector<ggml_fp16_t> raw_values(size_t(width) * physical);
    for (int row = 0; row < physical; ++row)
        for (int d = 0; d < width; ++d)
            raw_values[size_t(row) * width + d] = ggml_fp32_to_fp16(float(row) / 256 + float(d) / 2048);
    std::vector<float> current_values(width), output(size_t(width) * (history_count + 1));
    for (int d = 0; d < width; ++d) current_values[size_t(d)] = .1234567f + float(d) / 1009;
    std::vector<int64_t> history;
    for (int i = 0; i < history_count; ++i) history.push_back((i + 19) % physical);
    const int64_t target_row = history_count;
    ggml_backend_tensor_set(raw, raw_values.data(), 0, ggml_nbytes(raw));
    ggml_backend_tensor_set(current, current_values.data(), 0, ggml_nbytes(current));
    ggml_backend_tensor_set(write, &target_row, 0, sizeof(target_row));
    for (int iteration = 0; iteration < 4; ++iteration) {
        std::vector<int32_t> retained(size_t(history_count + 1), 1000000 + iteration);
        assert(fill_paged_gather_indices({retained.data(), retained.size()}, history));
        for (int row : retained) assert(row >= 0 && row < physical);
        ggml_backend_tensor_set(ids, retained.data(), 0, ggml_nbytes(ids));
        assert(ggml_backend_graph_compute(backend, first) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(gathered, output.data(), 0, ggml_nbytes(gathered));
        for (int row = 0; row <= history_count; ++row)
            for (int d = 0; d < width; ++d)
                assert(output[size_t(row) * width + d] == ggml_fp16_to_fp32(raw_values[size_t(retained[size_t(row)]) * width + d]));
        assert(ggml_backend_graph_compute(backend, second) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(updated, output.data(), 0, ggml_nbytes(updated));
        for (int d = 0; d < width; ++d)
            assert(output[size_t(history_count) * width + d] == current_values[size_t(d)]);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    std::printf("PASS real raw GET_ROWS before SET_ROWS history=%d poisoned reuse x4\n", history_count);
}
int main() {
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) return 77;
    for (int count : {0, 31, 127}) check(backend, count);
    ggml_backend_free(backend);
}
