#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "workspace-provider.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>
using namespace luce::common;
#define HIP_OK(expr) assert((expr)==hipSuccess)
// Delegate actual physical accounting but leave automatic placement off so the
// existing explicit spill selector can force a tiny mapped fixture on an empty
// GPU. This avoids filling the native heap with >150 GiB merely to test fallback.
struct ForcedPlacement final:ggml_cuda_workspace_provider {
    std::shared_ptr<MandatoryWorkspaceCudaProvider> delegate;
    struct Ticket final:ggml_cuda_workspace_reservation {
        std::unique_ptr<ggml_cuda_workspace_reservation> inner;
        explicit Ticket(std::unique_ptr<ggml_cuda_workspace_reservation> p):inner(std::move(p)){}
        void mark_materialized()noexcept override{inner->mark_materialized();}
        void mark_materialized_device(bool charged)noexcept override{inner->mark_materialized_device(charged);}
        void retire_after_physical_free()noexcept override{inner->retire_after_physical_free();}
    };
    std::unique_ptr<ggml_cuda_workspace_reservation> reserve(size_t n,ggml_cuda_workspace_kind k)override {
        auto t=delegate->reserve(n,k);return t?std::make_unique<Ticket>(std::move(t)):nullptr;
    }
};
static __global__ void write_values(float*x,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)x[i]=float(i%251);}
static __global__ void copy_values(float*y,const float*x,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)y[i]=x[i];}
static float timed_copy(float *destination,const float *source,size_t count) {
    hipEvent_t first,last;HIP_OK(hipEventCreate(&first));HIP_OK(hipEventCreate(&last));
    for(int i=0;i<3;++i)copy_values<<<(count+255)/256,256>>>(destination,source,count);
    HIP_OK(hipEventRecord(first));
    for(int i=0;i<20;++i)copy_values<<<(count+255)/256,256>>>(destination,source,count);
    HIP_OK(hipEventRecord(last));HIP_OK(hipEventSynchronize(last));
    float ms;HIP_OK(hipEventElapsedTime(&ms,first,last));HIP_OK(hipEventDestroy(first));HIP_OK(hipEventDestroy(last));return ms/20;
}
int main(){
    constexpr size_t MiB=1u<<20,bytes=64*MiB,count=bytes/4;
    assert(!ggml_cuda_admitted_graph_needs_mapping(64*MiB,576*MiB));
    assert(ggml_cuda_admitted_graph_needs_mapping(64*MiB,576*MiB-1));
    assert(ggml_cuda_admitted_graph_needs_mapping(SIZE_MAX,SIZE_MAX));
    setenv("LUCE_HIP_NO_AUTO_UMA","1",1);
    auto backend=ggml_backend_cuda_init(0);assert(backend);
    auto pool=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(pool,256*MiB);
    auto provider=std::make_shared<ForcedPlacement>();
    provider->delegate=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,MiB,pool);
    // Serving receives a tracked reservation, not the provider's inner ticket.
    // Placement capabilities must survive this exact production wrapper.
    ggml_cuda_workspace_binding binding;
    assert(binding.set(provider->delegate));
    auto admitted=binding.reserve(4096,ggml_cuda_workspace_kind::GraphBuffer);
    assert(admitted && admitted->allows_locked_host_mapping());
    admitted.reset();
    assert(binding.set(provider));
    auto restricted=binding.reserve(4096,ggml_cuda_workspace_kind::GraphBuffer);
    assert(restricted && !restricted->allows_locked_host_mapping());
    restricted.reset();
    assert(binding.set(nullptr));
    assert(ggml_backend_cuda_set_workspace_provider(backend,provider));
    const auto buft=ggml_backend_get_default_buffer_type(backend);
    auto native=ggml_backend_buft_alloc_buffer(buft,bytes);assert(native);
    auto second_native=ggml_backend_buft_alloc_buffer(buft,bytes);assert(second_native);
    assert(ggml_backend_cuda_host_spill_bytes(0)==0);
    assert(ggml_backend_cuda_set_host_spill(0,SIZE_MAX/2,128*MiB));
    auto mapped=ggml_backend_buft_alloc_buffer(buft,bytes);assert(mapped);
    assert(ggml_backend_cuda_host_spill_bytes(0)==bytes);
    auto *a=static_cast<float*>(ggml_backend_buffer_get_base(native));
    auto *b=static_cast<float*>(ggml_backend_buffer_get_base(mapped));
    void *device=nullptr;HIP_OK(hipHostGetDevicePointer(&device,b,0));assert(device==b);
    write_values<<<(count+255)/256,256>>>(a,count);HIP_OK(hipDeviceSynchronize());
    const float native_copy=timed_copy(static_cast<float*>(ggml_backend_buffer_get_base(second_native)),a,count);
    const float to_host=timed_copy(b,a,count),to_device=timed_copy(a,b,count);
    HIP_OK(hipDeviceSynchronize());
    for(size_t i=0;i<count;++i)assert(b[i]==float(i%251));
    printf("PASS64MiB locked same-address GraphBuffer kernel read/write; native->native %.3f ms %.1f GB/s; native->mapped %.3f ms %.1f GB/s; mapped->native %.3f ms %.1f GB/s (read+write bytes)\n",native_copy,2.*bytes/native_copy/1e6,to_host,2.*bytes/to_host/1e6,to_device,2.*bytes/to_device/1e6);
    ggml_backend_buffer_free(mapped);assert(ggml_backend_cuda_host_spill_bytes(0)==0);
    ggml_backend_buffer_free(second_native);ggml_backend_buffer_free(native);assert(bank->snapshot().physical==0);
    ggml_backend_cuda_set_host_spill(0,0,0);
    assert(ggml_backend_cuda_clear_workspace_provider(0,provider));provider->delegate->context_destroyed();
    assert(bank->snapshot().used==0);provider.reset();ggml_backend_free(backend);
}
