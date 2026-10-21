#include "common/mandatory_workspace_cuda_provider.h"
#include "deepseek4/hc_function_weights.h"
#include "workspace-provider.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
using namespace luce::common;
using luce::deepseek4::HcFunctionWeights;

int main() {
    auto pool = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, 1u << 20);
    auto provider = pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool, bank, 4096, pool);
    ggml_cuda_workspace_binding binding;
    assert(binding.set(provider));
    const float values[] = {1.0001f, 0.00001f, -1.0002f, 65536.0f};
    auto matrix = HcFunctionWeights::allocate_and_fill(GGML_TYPE_F32, 4,
        binding.reserve(4096, ggml_cuda_workspace_kind::HostPhysical), pool,
        [&](void *destination, size_t bytes) {
            assert(bytes == sizeof(values));
            std::memcpy(destination, values, bytes);
        });
    assert(matrix.type() == GGML_TYPE_F32 && matrix.nbytes() == sizeof(values));
    assert(matrix.admitted() && !matrix.half_data());
    assert(std::memcmp(matrix.data(), values, sizeof(values)) == 0);
    const float input[] = {1.0f, 2.0f};
    int half_calls = 0;
    auto half_dot = [&](const uint16_t *row, const float *x, int cols) {
        ++half_calls;
        float sum = 0;
        for (int i = 0; i < cols; ++i) sum += ggml_fp16_to_fp32(row[i]) * x[i];
        return sum;
    };
    assert(matrix.dot_row(0, input, 2, half_dot) == values[0] + 2 * values[1]);
    assert(matrix.dot_row(1, input, 2, half_dot) == values[2] + 2 * values[3]);
    assert(half_calls == 0);
    auto copy = matrix;
    matrix.clear();
    assert(bank->snapshot().physical == 4096);
    assert(copy.dot_row(0, input, 2, half_dot) != 1.0f); // no F16 narrowing
    copy.clear();
    assert(bank->snapshot().physical == 0);
    const uint16_t legacy[] = {ggml_fp32_to_fp16(1.5f), ggml_fp32_to_fp16(-2.0f)};
    auto half = HcFunctionWeights::allocate_and_fill(GGML_TYPE_F16, 2,
        binding.reserve(4096, ggml_cuda_workspace_kind::HostPhysical), pool,
        [&](void *destination, size_t bytes) { std::memcpy(destination, legacy, bytes); });
    assert(half.type() == GGML_TYPE_F16 && half.nbytes() == sizeof(legacy) && half.half_data());
    assert(half.dot_row(0, input, 2, half_dot) == -2.5f && half_calls == 1);
    half.clear();
    assert(bank->snapshot().physical == 0);
    assert(binding.set(nullptr));
    provider->context_destroyed();
    std::cout << "PASS immutable native F32 bytes, exact full-precision dot, F16 dispatch, shared admission lifetime\n";
}
