#include "deepseek4/mxfp8_hilo_allocation_proof.h"
#include "deepseek4/mxfp8_hilo_projection.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdio>
#include <memory>
using namespace luce::deepseek4;
namespace {
const std::array<std::array<int64_t,3>,4> shapes{{{1,1280,32768},{2,8192,5120},{3,2304,5120},{4,6144,25600}}};
std::pair<size_t,size_t> measure(unsigned mask,int columns,int rows) {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({size_t(2)<<20,nullptr,true}),ggml_free);
    auto *buft=ggml_backend_cpu_buffer_type();
    size_t bytes=0,nodes=0;
    for(size_t role=0;role<4;++role) {
        const auto shape=shapes[role];
        auto *weight=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_MXFP8,shape[1],shape[2]);
        auto *input=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,shape[1],rows);
        auto *before=ggml_get_next_tensor(ctx.get(),input);
        assert(!before);
        auto *output=(mask&(1u<<role))?build_metadata_mxfp8_hilo_projection(ctx.get(),weight,input,int(shape[0]),
                Mxfp8HiloSizingPolicy::native_and_hilo_allocation_union):
            luce::common::build_column_projection(ctx.get(),weight,input,columns);
        assert(output && output->ne[0]==shape[2] && output->ne[1]==rows && ggml_is_contiguous(output));
        for(auto *tensor=ggml_get_next_tensor(ctx.get(),input);tensor;tensor=ggml_get_next_tensor(ctx.get(),tensor)) {
            ++nodes;
            if(!tensor->view_src)bytes+=ggml_backend_buft_get_alloc_size(buft,tensor);
        }
        // Structural sizing is separate from numerical receipts. Empty
        // receipts must reject even the explicitly requested numerical path.
        assert(!build_admitted_mxfp8_hilo_projection(ctx.get(),weight,input,int(shape[0]),{}, {},true,true));
    }
    return {bytes,nodes};
}
}
int main() {
    const auto policy=Mxfp8HiloSizingPolicy::native_and_hilo_allocation_union;
    const auto proof=prove_mxfp8_hilo_allocation_profile(ggml_backend_cpu_buffer_type(),policy);
    assert(proof.complete && proof.reason.empty() && proof.largest_raw_request==393216 && proof.largest_pool_charge==413696);
    for(const auto &role:proof.roles) {
        assert(role.native_bytes==2*role.hilo_bytes && role.native_nodes==5 && role.hilo_nodes==1);
        std::printf("role=%d native_bytes=%zu hilo_bytes=%zu native_nodes=%zu hilo_nodes=%zu raw=%zu cold=%zu\n",
            role.role,role.native_bytes,role.hilo_bytes,role.native_nodes,role.hilo_nodes,role.raw_pool_request,role.pool_charge);
    }
    for(int rows=8;rows<=12;++rows)for(int columns:{0,4,8,12,16}) {
        const auto native=measure(0,columns,rows);
        for(unsigned mask=0;mask<16;++mask) {
            const auto mixed=measure(mask,columns,rows);
            assert(mixed.first<=native.first && mixed.second<=native.second);
        }
    }
    for(int rows=1;rows<=13;++rows)for(const auto shape:shapes)
        assert(ggml_ds41_mxfp8_hilo_scratch_bytes(shape[0],shape[1],shape[2],rows)==
            (rows>=8&&rows<=12?size_t(shape[1])*rows*4:0));
    auto native=luce::common::absent_graph_kernel_scratch();
    native.transient_charge=4096;native.retained_charge=8192;native.total_charge=12288;
    auto combined=mxfp8_hilo_allocation_union_scratch(native);
    assert(combined.complete && combined.largest_request==393216 && combined.transient_charge==413696 &&
        combined.retained_charge==8192 && combined.total_charge==421888);
    native.transient_charge=1u<<20;native.total_charge=native.transient_charge+native.retained_charge;
    combined=mxfp8_hilo_allocation_union_scratch(native);
    assert(combined.total_charge==native.total_charge);
    native.complete=false;bool rejected=false;
    try{mxfp8_hilo_allocation_union_scratch(native);}catch(const std::invalid_argument &){rejected=true;}
    assert(rejected);
    assert(!prove_mxfp8_hilo_allocation_profile(ggml_backend_cpu_buffer_type(),Mxfp8HiloSizingPolicy::native_only).complete);
    auto *ctx=ggml_init({size_t(1)<<20,nullptr,true});
    auto *weight=ggml_new_tensor_2d(ctx,GGML_TYPE_MXFP8,8192,5120);
    auto *input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,8192,12);
    assert(!build_metadata_mxfp8_hilo_projection(ctx,weight,input,2,Mxfp8HiloSizingPolicy::native_only));
    input->data=reinterpret_cast<void *>(16);
    assert(!build_metadata_mxfp8_hilo_projection(ctx,weight,input,2,policy));input->data=nullptr;
    weight->data=reinterpret_cast<void *>(16);
    assert(!build_metadata_mxfp8_hilo_projection(ctx,weight,input,2,policy));weight->data=nullptr;
    assert(!build_metadata_mxfp8_hilo_projection(ctx,weight,input,99,policy));
    auto *allocated=ggml_init({4096,nullptr,false});
    assert(!build_metadata_mxfp8_hilo_projection(allocated,weight,input,2,policy));
    ggml_free(allocated);
    ggml_free(ctx);
    std::puts("PASS20shape metadata alternatives, all16 partial mixes, native partition policies, complete pool union; no numerical receipts or GPU");
}
