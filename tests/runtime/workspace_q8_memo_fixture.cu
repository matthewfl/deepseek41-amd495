// Test-only construction of the exact backend owner retained after evaluation.
#include "common.cuh"
#include "ggml-backend-impl.h"
#include <cassert>
extern "C" void ds41_fixture_completed_q8_memo(ggml_backend_t backend) {
    auto &context=*static_cast<ggml_backend_cuda_context*>(backend->context);
    ggml_backend_cuda_context::luce_q8_memo_entry memo;
    memo.buf=std::make_unique<ggml_cuda_pool_alloc<char>>(context.pool(),256,
        ggml_cuda_pool_alloc<char>::lifetime::retained);
    assert(hipMemsetAsync(memo.buf->get(),91,256,context.stream())==hipSuccess);
    context.luce_q8_memo.push_back(std::move(memo));
    ggml_backend_synchronize(backend);
}
extern "C" size_t ds41_fixture_q8_memos(ggml_backend_t backend) {
    return static_cast<ggml_backend_cuda_context*>(backend->context)->luce_q8_memo.size();
}
