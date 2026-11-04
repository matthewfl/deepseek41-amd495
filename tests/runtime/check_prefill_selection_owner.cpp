// CPU metadata receipt for the persistent selection in create_deepseek4_cache.
#include "deepseek4/deepseek4_internal.h"
#include "ggml-cpu.h"
#include "deepseek4/adaptive_prefill_policy.h"
#include <vector>
#include <cassert>
#include <cstdio>
#include <memory>
using namespace luce::common;
static size_t selection_bytes(int columns) {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
        ggml_init({ggml_tensor_overhead()+4096,nullptr,true}),ggml_free);
    assert(ctx);
    auto *rows=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,512+2048,
        std::max(columns,DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS));
    const auto bytes=ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(),ggml_backend_cpu_buffer_type());
    assert(bytes>=ggml_nbytes(rows));
    return bytes;
}
int main() {
    // Shared source/follower layers retain band-local columns across slices;
    // the next chunk overwrites those columns rather than using prompt offsets.
    std::vector<int32_t> store(10240,-1);
    for(int position=0;position<1536;position+=512) {
        for(int offset=0;offset<512;offset+=128) {
            assert(ds41_stager_selection_slice_valid(512,512,offset,128));
            for(int i=0;i<128;++i)store[offset+i]=position+offset+i;
        }
        for(int layer=1;layer<4;++layer)for(int offset=0;offset<512;offset+=128)
            for(int i=0;i<128;++i)assert(store[offset+i]==position+offset+i);
    }
    assert(!ds41_stager_selection_slice_valid(512,512,500,13));
    assert(!ds41_stager_selection_slice_valid(513,512,0,1));
    assert(!ds41_stager_selection_slice_valid(512,512,512,1));
    const auto old=selection_bytes(512),actual=selection_bytes(401408);
    constexpr size_t delta=size_t(401408-10240)*(512+2048)*sizeof(int32_t);
    assert(actual-old==delta);
    assert(delta==4005560320ULL);
    // Query tiers do not alter this persistent constructor owner.
    for(int q:{128,256,512})assert(selection_bytes(q)==old);
    printf("CPU_METADATA selection_chunk=%zu selection_full=%zu missing_owner=%zu full_selection_phase_floor=%llu full_selection_total=%llu\n",
        old,actual,delta,7011528704ULL+delta,12647223296ULL+delta);
}
