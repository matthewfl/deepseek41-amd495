// E4M3/E2M1 exact four-product regrouping, explicit opt-in runtime profile.
#include <hip/hip_runtime.h>
#include "native_kernels.cuh"

namespace {
__global__ void prepare(const unsigned char* x, unsigned* digits, int groups) {
    int i = blockIdx.x*128 + threadIdx.x;
    if (i >= groups*8) return;
    int g = i/8, lane = i%8;
    unsigned packed[3] = {};
    #pragma unroll
    for (int j=0;j<4;++j) {
        int pos = lane + ((j&1)*16) + ((j>>1)*8);
        unsigned code=x[g*32+pos], mag=code&127;
        int e=mag>>3, m=mag&7;
        int integer=e ? (8+m)<<(e-1) : m;
        #pragma unroll
        for(int limb=0;limb<3;++limb) {
            int d=(integer>>(7*limb))&127;
            if(code&128) d=-d;
            packed[limb] |= (unsigned(d)&255)<<(8*j);
        }
    }
    #pragma unroll
    for(int limb=0;limb<3;++limb) digits[(g*3+limb)*8+lane]=packed[limb];
}
__global__ void project(const unsigned char* x, const unsigned* digits,
 const unsigned char* xs, const unsigned char* w, const unsigned char* ws,
 unsigned short* out, int n, int k) {
    int row=blockIdx.x*16+threadIdx.x/8, lane=threadIdx.x%8;
    if(row>=n) return;
    int token=blockIdx.y, groups=k/32;
    float total=0;
    for(int g=0;g<groups;++g) {
        const uint4 packed=*reinterpret_cast<const uint4*>(w+std::size_t(row)*(k/2)+g*16);
        unsigned words[4]={packed.x,packed.z,packed.y,packed.w};
        unsigned weight=0;
        bool all_negative_zero=true;
        bool has_nan=false;
        #pragma unroll
        for(int j=0;j<4;++j) {
            unsigned code=(words[j]>>(4*lane))&15, m=code&7;
            int v=m<2 ? m : (2+(m&1))<<((m>>1)-1);
            if(code&8) v=-v;
            weight |= (unsigned(v)&255)<<(8*j);
            int pos=lane+(j&1)*16+(j>>1)*8;
            unsigned q=x[std::size_t(token)*k+g*32+pos];
            has_nan |= (q&127)==127;
            all_negative_zero &= ((q&127)==0 || m==0) && bool((q>>7)^((code>>3)&1));
        }
        int d[3];
        #pragma unroll
        for(int limb=0;limb<3;++limb) {
            unsigned a=digits[((token*groups+g)*3+limb)*8+lane];
            d[limb]=__builtin_amdgcn_sudot4(true,a,true,weight,0,false);
        }
        int integer=d[0]+128*d[1]+16384*d[2];
        float partial=float(integer)*(1.0f/1024);
        if(all_negative_zero) partial=-0.0f;
        if(has_nan) partial=__uint_as_float(0x7fc00000u);
        for(int offset=4;offset;offset/=2)
            partial+=__shfl_down(partial,offset,8);
        if(lane==0)
            total=fmaf(partial*ds41::gpu::scale8(xs[token*groups+g]),
                       ds41::gpu::scale8(ws[std::size_t(row)*groups+g]),total);
    }
    if(lane==0) {
        unsigned bits=__float_as_uint(total);
        bits+=0x7fff+((bits>>16)&1);
        out[std::size_t(token)*n+row]=bits>>16;
    }
}
}
extern "C" int ds41_fp4_integer_prepare(const unsigned char* x, unsigned* digits,
 int rows,int k,hipStream_t stream) {
    if(rows<1 || rows>65535 || k<32 || k%32 ||
       std::size_t(rows)*k>2147483647u) return int(hipErrorInvalidValue);
    int groups=rows*(k/32);
    prepare<<<(groups*8+127)/128,128,0,stream>>>(x,digits,groups);
    return int(hipGetLastError());
}
extern "C" int ds41_fp4_integer_project(const unsigned char* x,const unsigned* digits,
 const unsigned char* xs,const unsigned char* w,const unsigned char* ws,
 unsigned short* out,int rows,int n,int k,hipStream_t stream) {
    if(rows<1 || rows>65535 || n<1 || n>2147483632 || k<32 || k%32 ||
       std::size_t(rows)*k>2147483647u) return int(hipErrorInvalidValue);
    project<<<dim3((n+15)/16,rows),128,0,stream>>>(x,digits,xs,w,ws,out,n,k);
    return int(hipGetLastError());
}
