// Routed decode prototype adapted from Lucebox's rocmfp2_mix.cu flat-fold
// block-strided matvec and fused gate/up design. Original source/provenance and
// MIT/Apache licenses are preserved under third_party. This standalone variant
// retains the native BF16/FP8 activation and BF16 projection interfaces, supports
// immutable per-expert pointers and native FP4 as well as uniform signed FP2S.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <climits>
#include <cmath>
#include <type_traits>

namespace {
__device__ __forceinline__ float fp8(unsigned code) {
    unsigned e=(code&127)>>3,m=code&7;
    if((code&127)==127)return __uint_as_float(0x7fc00000u);
    if(!e)return (code&128)?-float(m)/512:float(m)/512;
    return __uint_as_float(((code&128)<<24)|((e+120)<<23)|(m<<20));
}
__device__ __forceinline__ float e8(unsigned code) {
    return __uint_as_float(code==255?0x7fc00000u:code?code<<23:0x00400000u);
}
__device__ __forceinline__ unsigned short bf16(float x) {
    unsigned u=__float_as_uint(x);u+=0x7fff+((u>>16)&1);return u>>16;
}
__device__ __forceinline__ float f32(unsigned short x) {return __uint_as_float(unsigned(x)<<16);}

template<int Bits> struct Block {
    // FP4 extraction stays within one 32-bit word. Avoid 64-bit variable
    // shifts on gfx1151 while retaining the FP2 packed representation.
    std::conditional_t<Bits==4,std::uint32_t,std::uint64_t> code[Bits==4?4:2];float scale[2];
    __device__ __forceinline__ Block(const unsigned char* w,const unsigned char* s,int row,int g,int k) {
        if constexpr(Bits==2) {
            const unsigned char* p=w+(std::size_t(row)*(k/32)+g)*10;
            unsigned short meta;
            __builtin_memcpy(code,p,8);__builtin_memcpy(&meta,p+8,2);
            #pragma unroll
            for(int h=0;h<2;++h){unsigned m=(meta>>(h*8))&255;scale[h]=fp8(m&127)*((m&128)?-.5f:.5f);}
        } else {
            __builtin_memcpy(code,w+std::size_t(row)*(k/2)+g*16,16);
            scale[0]=scale[1]=e8(s[std::size_t(row)*(k/32)+g]);
        }
    }
    __device__ __forceinline__ float value(int j) const {
        if constexpr(Bits==2)return scale[j/16]*float(int((code[0]>>(2*j))&3)-1);
        else {
            unsigned c=(code[j/8]>>(4*(j%8)))&15,m=c&7;
            constexpr float levels[8]={0,.5f,1,1.5f,2,3,4,6};
            return scale[0]*((c&8)?-levels[m]:levels[m]);
        }
    }
};

template<int Bits,bool Glu> __global__ void routed(
    const std::uint64_t* wp,const std::uint64_t* up,
    const std::uint64_t* sp,const std::uint64_t* su,
    const unsigned short* x,const float* routing,unsigned short* output,
    int n,int k,int input_stride,float limit) {
    int expert=blockIdx.y,lane=threadIdx.x%32;
    int base=(blockIdx.x*4+threadIdx.x/32)*2;
    if(base>=n || !wp[expert])return;
    const auto* w=reinterpret_cast<const unsigned char*>(wp[expert]);
    const auto* s=Bits==4?reinterpret_cast<const unsigned char*>(sp[expert]):nullptr;
    const auto* wu=Glu?reinterpret_cast<const unsigned char*>(up[expert]):nullptr;
    const auto* ss=(Glu&&Bits==4)?reinterpret_cast<const unsigned char*>(su[expert]):nullptr;
    x+=std::size_t(expert)*input_stride;
    float sums[2][2]={{0,0},{0,0}};
    // Same lane-to-block assignment and per-lane flat fold as the reused
    // matvec. Across-lane summation differs from the old per32 scalar adapter.
    for(int g=lane;g<k/32;g+=32) {
        Block<Bits> w0(w,s,base,g,k),w1(w,s,base+1,g,k);
        if constexpr(Glu) {
            Block<Bits> u0(wu,ss,base,g,k),u1(wu,ss,base+1,g,k);
            #pragma unroll
            for(int j=0;j<32;++j){float a=f32(x[g*32+j]);
                sums[0][0]+=w0.value(j)*a;sums[1][0]+=w1.value(j)*a;
                sums[0][1]+=u0.value(j)*a;sums[1][1]+=u1.value(j)*a;}
        } else {
            #pragma unroll
            for(int j=0;j<32;++j){float a=f32(x[g*32+j]);
                sums[0][0]+=w0.value(j)*a;sums[1][0]+=w1.value(j)*a;}
        }
    }
    #pragma unroll
    for(int r=0;r<2;++r) {
        #pragma unroll
        for(int off=16;off;off/=2) {
            sums[r][0]+=__shfl_down(sums[r][0],off,32);
            if constexpr(Glu)sums[r][1]+=__shfl_down(sums[r][1],off,32);
        }
        if(lane==0) {
            float value=sums[r][0];
            if constexpr(Glu) {
                float gate=f32(bf16(value)),upvalue=f32(bf16(sums[r][1]));
                if(limit>0){gate=fminf(gate,limit);upvalue=fminf(fmaxf(upvalue,-limit),limit);}
                value=(gate/(1.0f+expf(-gate)))*upvalue*routing[expert];
            }
            output[std::size_t(expert)*n+base+r]=bf16(value);
        }
    }
}
}
extern "C" __attribute__((visibility("default"))) int ds41_routed_gemv(
    const std::uint64_t* weights,const std::uint64_t* scales,
    const unsigned short* x,unsigned short* output,
    int n,int k,int experts,int bits,int input_stride,hipStream_t stream) {
    if(!weights||!x||!output||n<8||n%8||n>INT_MAX-8||k<128||k>8192||k%128||experts<1||experts>1024||
       (bits!=2&&bits!=4)||(bits==4&&!scales)||(input_stride!=0&&input_stride!=k))return hipErrorInvalidValue;
    if(bits==2)routed<2,false><<<dim3((n+7)/8,experts),128,0,stream>>>(weights,nullptr,scales,nullptr,x,nullptr,output,n,k,input_stride,0);
    else routed<4,false><<<dim3((n+7)/8,experts),128,0,stream>>>(weights,nullptr,scales,nullptr,x,nullptr,output,n,k,input_stride,0);
    return int(hipGetLastError());
}
extern "C" __attribute__((visibility("default"))) int ds41_routed_glu(
    const std::uint64_t* gate,const std::uint64_t* up,const std::uint64_t* gs,const std::uint64_t* us,
    const unsigned short* x,const float* routing,unsigned short* output,
    int n,int k,int experts,int bits,float limit,hipStream_t stream) {
    if(!gate||!up||!x||!routing||!output||n<8||n%8||n>INT_MAX-8||k<128||k>8192||k%128||experts<1||experts>1024||
       (bits!=2&&bits!=4)||(bits==4&&(!gs||!us))||!std::isfinite(limit)||limit<0)return hipErrorInvalidValue;
    if(bits==2)routed<2,true><<<dim3((n+7)/8,experts),128,0,stream>>>(gate,up,gs,us,x,routing,output,n,k,0,limit);
    else routed<4,true><<<dim3((n+7)/8,experts),128,0,stream>>>(gate,up,gs,us,x,routing,output,n,k,0,limit);
    return int(hipGetLastError());
}

// Route-major input for several token rows. Arithmetic and weight decoding are
// identical to ds41_routed_glu; callers expand each quantized token to its routes.
extern "C" __attribute__((visibility("default"))) int ds41_routed_glu_strided(
    const std::uint64_t* gate,const std::uint64_t* up,const std::uint64_t* gs,const std::uint64_t* us,
    const unsigned short* x,const float* routing,unsigned short* output,
    int n,int k,int experts,int bits,int input_stride,float limit,hipStream_t stream) {
    if(!gate||!up||!x||!routing||!output||n<8||n%8||n>INT_MAX-8||k<128||k>8192||k%128||experts<1||experts>1024||
       (bits!=2&&bits!=4)||(bits==4&&(!gs||!us))||(input_stride!=0&&input_stride!=k)||!std::isfinite(limit)||limit<0)
        return hipErrorInvalidValue;
    if(bits==2)routed<2,true><<<dim3((n+7)/8,experts),128,0,stream>>>(gate,up,gs,us,x,routing,output,n,k,input_stride,limit);
    else routed<4,true><<<dim3((n+7)/8,experts),128,0,stream>>>(gate,up,gs,us,x,routing,output,n,k,input_stride,limit);
    return int(hipGetLastError());
}
