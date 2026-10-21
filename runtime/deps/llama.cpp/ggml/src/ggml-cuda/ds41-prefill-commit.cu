#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ds41-prefill-journal.cuh"

bool ggml_backend_cuda_ds41_commit_prefill_ranges(ggml_backend_t backend,void*committed,
        const void*tentative,size_t stride,int experts,int layers,uint64_t rows,
        const void*epochs,const void*ranges,void*device_status,int*host_status) {
#if defined(GGML_USE_HIP)
    if(!ggml_backend_is_cuda(backend)||!committed||!tentative||committed==tentative||
       !epochs||!ranges||!device_status||!host_status||experts<6||experts>4096||
       layers<1||layers>128||rows<6||rows>16384||
       stride!=size_t(2*experts)+sizeof(ds41_sample_tail)/8)return false;
    auto*ctx=static_cast<ggml_backend_cuda_context*>(backend->context);
    ggml_cuda_set_device(ctx->device);
    auto stream=ctx->stream();auto*invalid=static_cast<int*>(device_status);
    CUDA_CHECK(cudaMemsetAsync(invalid,0,sizeof(int),stream));
    ds41_validate_prefill_journal<<<1,256,0,stream>>>(
        static_cast<const uint64_t*>(tentative),stride,experts,layers,rows,
        static_cast<const uint64_t*>(epochs),invalid,static_cast<const uint64_t*>(ranges));
    CUDA_CHECK(cudaGetLastError());
    ds41_merge_prefill_journal<<<layers,256,0,stream>>>(
        static_cast<uint64_t*>(committed),static_cast<const uint64_t*>(tentative),stride,experts,invalid);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host_status,invalid,sizeof(int),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return *host_status==0;
#else
    GGML_UNUSED(backend);GGML_UNUSED(committed);GGML_UNUSED(tentative);GGML_UNUSED(stride);
    GGML_UNUSED(experts);GGML_UNUSED(layers);GGML_UNUSED(rows);GGML_UNUSED(epochs);
    GGML_UNUSED(ranges);GGML_UNUSED(device_status);GGML_UNUSED(host_status);return false;
#endif
}
