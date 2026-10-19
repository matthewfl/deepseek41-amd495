// Adapted from Gufo's indexer_scores_wmma128_kernel<true>, MIT.
// Original snapshot/license/revision: third_party/gufo/indexer.provenance.json.
// Preserve BF16 operands and source BF16 dot/product/output rounding. This is
// a standalone component; it changes neither KV updates nor expert policy.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <climits>

namespace {
using Fragment=__attribute__((__vector_size__(16*sizeof(_Float16)))) _Float16;
using Accumulator=__attribute__((__vector_size__(8*sizeof(float)))) float;
__device__ __forceinline__ Fragment load(const unsigned short* p) {
    union { Fragment value; uint4 words[2]; } result;
    result.words[0]=*reinterpret_cast<const uint4*>(p);
    result.words[1]=*reinterpret_cast<const uint4*>(p+8);
    return result.value;
}
__device__ __forceinline__ unsigned short bf16(float value) {
    unsigned bits=__float_as_uint(value);
    if((bits&0x7fffffff)>0x7f800000)return (bits>>16)|0x40;
    bits+=0x7fff+((bits>>16)&1);return bits>>16;
}
__device__ __forceinline__ float f32(unsigned short value) {
    return __uint_as_float(unsigned(value)<<16);
}
__global__ void scores(const unsigned short* q,const unsigned short* keys,
    const unsigned short* weights,unsigned short* output,
    int rows,int key_rows,int heads,int first,int ratio) {
    const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    const int query_first=blockIdx.y*16,key_first=blockIdx.x*128;
    const int batch=blockIdx.z,sub=lane%16,hi=lane/16;
    q+=std::size_t(batch)*rows*heads*128;
    keys+=std::size_t(batch)*key_rows*128;
    weights+=std::size_t(batch)*rows*heads;
    output+=std::size_t(batch)*rows*key_rows;
    // Entirely future tiles need no Q/K loads or head work.
    if(key_first>=(first+min(query_first+16,rows))/ratio) {
        for(int i=tid;i<16*128;i+=256) {
            int r=query_first+i/128,c=key_first+i%128;
            if(r<rows&&c<key_rows)output[std::size_t(r)*key_rows+c]=0xff80;
        }
        return;
    }
    Fragment cached_keys[8];
    const int key=key_first+warp*16+sub;
    #pragma unroll
    for(int k=0;k<8;++k) {
        if(key<key_rows)cached_keys[k]=load(keys+std::size_t(key)*128+k*16);
        else cached_keys[k]=Fragment{};
    }
    constexpr int Pitch=144;
    __shared__ __align__(16) unsigned short queries[16*Pitch];
    float total[8]={};
    const int query=query_first+sub;
    for(int head=0;head<heads;++head) {
        const int row=tid/16,column=(tid%16)*8;
        uint4 value=make_uint4(0,0,0,0);
        if(query_first+row<rows)value=*reinterpret_cast<const uint4*>(
            q+(std::size_t(query_first+row)*heads+head)*128+column);
        *reinterpret_cast<uint4*>(queries+row*Pitch+column)=value;
        __syncthreads();
        Accumulator acc={};
        #pragma unroll
        for(int k=0;k<8;++k) {
            Fragment query_fragment=load(queries+sub*Pitch+k*16);
            acc=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(cached_keys[k],query_fragment,acc);
        }
        if(query<rows) {
            const float weight=f32(weights[std::size_t(query)*heads+head]);
            #pragma unroll
            for(int e=0;e<8;++e) {
                const float dot=f32(bf16(acc[e]));
                const float relu=dot<0.0f?0.0f:dot; // Preserve NaN propagation.
                const float product=f32(bf16(relu*weight));
                total[e]+=product;
            }
        }
        // Readers must finish before another head overwrites shared queries.
        __syncthreads();
    }
    if(query<rows) {
        const int visible=(first+query+1)/ratio;
        #pragma unroll
        for(int e=0;e<8;++e) {
            const int key=key_first+warp*16+2*e+hi;
            if(key<key_rows)output[std::size_t(query)*key_rows+key]=
                key<visible?bf16(total[e]):0xff80;
        }
    }
}
}
extern "C" __attribute__((visibility("default"))) int ds41_indexer_score(
    const unsigned short* q,const unsigned short* keys,const unsigned short* weights,
    unsigned short* output,int batches,int rows,int key_rows,int heads,int first,int ratio,
    hipStream_t stream) {
    if(!q||!keys||!weights||!output||batches<1||batches>16||rows<1||rows>8192||
       key_rows<1||key_rows>1048576||heads<1||heads>128||first<0||ratio<1||ratio>128||
       first>INT_MAX-rows||std::uint64_t(batches)*rows*heads*128>INT_MAX||
       std::uint64_t(batches)*rows*key_rows>INT_MAX||
       (reinterpret_cast<std::uintptr_t>(q)&15)||(reinterpret_cast<std::uintptr_t>(keys)&15))return hipErrorInvalidValue;
    scores<<<dim3((key_rows+127)/128,(rows+15)/16,batches),256,0,stream>>>(q,keys,weights,output,rows,key_rows,heads,first,ratio);
    return int(hipGetLastError());
}
