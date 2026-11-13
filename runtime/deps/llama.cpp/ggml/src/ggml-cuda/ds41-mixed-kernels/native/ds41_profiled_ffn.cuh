#pragma once
#include "ds41_batched_mixed_ffn.cuh"
#include "ds41_compact_tier_ffn.cuh"
#include "../../ds41-sample-layout.h"

// Immutable descriptor banks: full active, ready IQ1/fallback, preferred IQ2.
// Mapping preserves original route IDs outside this numerical invocation, so
// usage and promotion journals never mistake a bank index for an expert ID.
namespace ds41_profiled {
static __global__ void select_routes(const uint64_t *pointers,const uint8_t *formats,
        const int32_t *ids,const ds41_sample_row *rows,int32_t *selected,
        int experts,int used,int tokens) {
    const int route=blockIdx.x*blockDim.x+threadIdx.x;
    if(route>=used*tokens)return;
    const auto row=rows[route/used];
    const int expert=ids[route], count=3*experts;
    if(row.valid!=1||row.serving_profile>2||expert<0||expert>=experts) {
        selected[route]=-1;return;
    }
    int bank=int(row.serving_profile);
    if(bank==1 && formats[experts+expert]!=1)bank=2;
    // Share a compact descriptor ID with full requests only when the actual
    // immutable payload matches, not merely because their format bytes match.
    if(bank==0 && formats[expert]==16 && formats[2*experts+expert]==16) {
        bool same=true;
        for(int p=0;p<6;++p)
            same &= pointers[p*count+expert]==pointers[p*count+2*experts+expert];
        if(same)bank=2;
    }
    selected[route]=bank*experts+expert;
}
// The caller owns all scratch and leases all published versions through the
// completion fence. Never allocates, publishes a version, or reads a file.
inline hipError_t launch(const uint64_t *pointers,const uint8_t *formats,
        const int32_t *ids,const ds41_sample_row *rows,int32_t *selected,
        const float *input,const float *routing,float *output,
        ds41_mixed::Workspace w,int dim,int inter,int experts,int used,int tokens,
        int input_rows,int64_t stride,float limit,hipStream_t stream) {
    if(!pointers||!formats||!ids||!rows||!selected||!input||!routing||!output||
       !w.q8_input||!w.q8_hidden||!w.hidden||!w.routed||!w.native_activation||
       !w.native_hidden||!w.native_quantized||!w.native_output||
       dim<256||dim>8192||dim%256||inter<256||inter>8192||inter%256||
       stride<dim||!std::isfinite(limit)||limit<=0||experts<1||experts>4096||used<1||used>72||tokens<1||tokens>12)
        return hipErrorInvalidValue;
    const int routes=used*tokens;
    if(routes>72||(input_rows!=1&&input_rows!=routes)||
       (input_rows==1&&tokens!=1))return hipErrorInvalidValue;
    select_routes<<<(routes+127)/128,128,0,stream>>>(pointers,formats,ids,rows,selected,experts,used,tokens);
    auto error=hipGetLastError();if(error!=hipSuccess)return error;
    // Reuse the independently qualified compact projection arithmetic.
    error=ds41_compact_tier::launch(pointers,formats,selected,input,routing,output,w,
        dim,inter,routes,input_rows,3*experts,stride,limit,stream,true);
    if(error!=hipSuccess)return error;
    if(input_rows==1)
        return ds41_fp4::launch(pointers,formats,selected,input,routing,output,w.routed,
            w.native_activation,w.native_hidden,w.native_quantized,w.native_output,
            dim,inter,routes,3*experts,stride,limit,stream);
    // Expanded-input native routes retain the existing mixed-batch arithmetic.
    ds41_mixed::prepare_native<<<dim3((dim+127)/128,routes),128,0,stream>>>(
        pointers,formats,selected,w.routed,input,w.native_activation,dim,3*experts,routes);
    error=hipGetLastError();if(error!=hipSuccess)return error;
    ::routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(
        w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,
        routing,w.native_hidden,inter,dim,dim,limit);
    error=hipGetLastError();if(error!=hipSuccess)return error;
    ds41_fp4::quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(
        w.native_hidden,w.native_quantized,formats,selected,inter,routes,3*experts);
    error=hipGetLastError();if(error!=hipSuccess)return error;
    ::routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(
        w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,
        w.native_output,dim,inter,inter,0);
    error=hipGetLastError();if(error!=hipSuccess)return error;
    ds41_fp4::copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(
        w.native_output,output,formats,selected,dim,routes,3*experts,stride);
    return hipGetLastError();
}
} // namespace ds41_profiled
