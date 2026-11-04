#include "mxfp8_hilo_allocation_proof.h"
#include <memory>
namespace luce::deepseek4 {
Mxfp8HiloAllocationProfile prove_mxfp8_hilo_allocation_profile(
        ggml_backend_buffer_type_t buft,Mxfp8HiloSizingPolicy policy) {
    Mxfp8HiloAllocationProfile result;
    try {
        if(!buft || policy!=Mxfp8HiloSizingPolicy::native_and_hilo_allocation_union)
            throw std::invalid_argument("HILO allocation union not requested");
        const size_t alignment=ggml_backend_buft_get_alignment(buft);
        if(!alignment || alignment>4096 || (alignment&(alignment-1)))
            throw std::invalid_argument("unsupported projection allocation alignment");
        size_t index=0;
        for(const auto shape:{std::array<int64_t,3>{1,1280,32768},{2,8192,5120},{3,2304,5120},{4,6144,25600}}) {
            auto &proof=result.roles[index++];proof.role=int(shape[0]);
            auto build=[&](bool hilo,int columns,int rows=12) {
                std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
                    ggml_init({size_t(2)<<20,nullptr,true}),ggml_free);
                if(!ctx)throw std::bad_alloc();
                auto *weight=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_MXFP8,shape[1],shape[2]);
                auto *input=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,shape[1],rows);
                auto *output=hilo?build_metadata_mxfp8_hilo_projection(ctx.get(),weight,input,proof.role,policy):
                    luce::common::build_column_projection(ctx.get(),weight,input,columns);
                if(!output || output->type!=GGML_TYPE_F32 || output->ne[0]!=shape[2] ||
                    output->ne[1]!=rows || !ggml_is_contiguous(output))
                    throw std::runtime_error("projection replacement output contract");
                size_t bytes=0,nodes=0;
                for(auto *tensor=ggml_get_first_tensor(ctx.get());tensor;tensor=ggml_get_next_tensor(ctx.get(),tensor)) {
                    if(tensor==weight || tensor==input)continue;
                    ++nodes;
                    if(tensor->view_src)continue;
                    const size_t size=ggml_backend_buft_get_alloc_size(buft,tensor);
                    const size_t aligned=ggml_cuda_pool_checked_add(size,alignment-1)/alignment*alignment;
                    bytes=ggml_cuda_pool_checked_add(bytes,aligned);
                }
                return std::pair<size_t,size_t>{bytes,nodes};
            };
            const auto hilo=build(true,0),native=build(false,4);
            // Every actual column policy is either unpartitioned or a sum of
            // disjoint output parts plus nonnegative concat allocations. Prove
            // both the minimal unpartitioned case and the current8+4 producer.
            for(int rows=8;rows<=12;++rows)for(int columns:{0,4,8,12,16}) {
                const auto alternative=build(false,columns,rows),replacement=build(true,0,rows);
                if(alternative.first<replacement.first || alternative.second<replacement.second)
                    throw std::runtime_error("HILO projection increases native allocation/node bound");
            }
            proof.native_bytes=native.first;proof.native_nodes=native.second;
            proof.hilo_bytes=hilo.first;proof.hilo_nodes=hilo.second;
            proof.raw_pool_request=ggml_ds41_mxfp8_hilo_scratch_bytes(proof.role,shape[1],shape[2],12);
            if(!proof.raw_pool_request)throw std::runtime_error("missing HILO pool request");
            proof.pool_charge=ggml_cuda_pool_cold_charge(proof.raw_pool_request);
            result.largest_raw_request=std::max(result.largest_raw_request,proof.raw_pool_request);
            result.largest_pool_charge=std::max(result.largest_pool_charge,proof.pool_charge);
        }
        result.complete=true;
    } catch(const std::exception &error) {result.reason=error.what();}
    return result;
}
}
