// Parallelize four K32 groups per output wave; retain the ordered FP32 FMAs.
// Reuse preparation and keep the serial baseline as a distinct symbol.
#define ds41_fp4_integer_project ds41_fp4_integer_serial_project
#include "../src/hip/integer_fp4.hip"
#undef ds41_fp4_integer_project

namespace {
template<int Parallel>
__global__ void grouped_project(const unsigned char* x, const unsigned* digits,
 const unsigned char* xs, const unsigned char* w, const unsigned char* ws,
 unsigned short* out, int n, int k) {
    constexpr int Width=8*Parallel;
    int row=blockIdx.x*(128/Width)+threadIdx.x/Width, lane=threadIdx.x%Width;
    if(row>=n) return;
    int local=lane%8, token=blockIdx.y, groups=k/32;
    float total=0;
    for(int first=0;first<groups;first+=Parallel) {
        int g=first+lane/8;
        float partial=0;
        if(g<groups) {
            const uint4 packed=*reinterpret_cast<const uint4*>(w+std::size_t(row)*(k/2)+g*16);
            unsigned words[4]={packed.x,packed.z,packed.y,packed.w};
            unsigned weight=0;
            bool all_negative_zero=true, has_nan=false;
            #pragma unroll
            for(int j=0;j<4;++j) {
                unsigned code=(words[j]>>(4*local))&15, m=code&7;
                int v=m<2 ? m : (2+(m&1))<<((m>>1)-1);
                if(code&8) v=-v;
                weight|=(unsigned(v)&255)<<(8*j);
                int pos=local+(j&1)*16+(j>>1)*8;
                unsigned q=x[std::size_t(token)*k+g*32+pos];
                has_nan|=(q&127)==127;
                all_negative_zero&=((q&127)==0 || m==0) && bool((q>>7)^((code>>3)&1));
            }
            int d[3];
            #pragma unroll
            for(int limb=0;limb<3;++limb) {
                unsigned a=digits[((token*groups+g)*3+limb)*8+local];
                d[limb]=__builtin_amdgcn_sudot4(true,a,true,weight,0,false);
            }
            partial=float(d[0]+128*d[1]+16384*d[2])*(1.0f/1024);
            if(all_negative_zero) partial=-0.0f;
            if(has_nan) partial=__uint_as_float(0x7fc00000u);
        }
        for(int offset=4;offset;offset/=2)
            partial+=__shfl_down(partial,offset,8);
        #pragma unroll
        for(int j=0;j<Parallel;++j) {
            float dot=__shfl(partial,j*8,Width);
            if(lane==0 && first+j<groups)
                total=fmaf(dot*ds41::gpu::scale8(xs[token*groups+first+j]),
                    ds41::gpu::scale8(ws[std::size_t(row)*groups+first+j]),total);
        }
    }
    if(lane==0) {
        unsigned bits=__float_as_uint(total);
        bits+=0x7fff+((bits>>16)&1);
        out[std::size_t(token)*n+row]=bits>>16;
    }
}
}
extern "C" int ds41_fp4_integer_project(const unsigned char* x,const unsigned* digits,
 const unsigned char* xs,const unsigned char* w,const unsigned char* ws,
 unsigned short* out,int rows,int n,int k,hipStream_t stream) {
    if(rows<1 || rows>65535 || n<1 || n>2147483632 || k<32 || k%32 ||
       std::size_t(rows)*k>2147483647u) return int(hipErrorInvalidValue);
    grouped_project<4><<<dim3((n+3)/4,rows),128,0,stream>>>(x,digits,xs,w,ws,out,n,k);
    return int(hipGetLastError());
}
extern "C" int ds41_fp4_integer_project2(const unsigned char* x,const unsigned* digits,
 const unsigned char* xs,const unsigned char* w,const unsigned char* ws,
 unsigned short* out,int rows,int n,int k,hipStream_t stream) {
    if(rows<1 || rows>65535 || n<1 || n>2147483632 || k<32 || k%32 ||
       std::size_t(rows)*k>2147483647u) return int(hipErrorInvalidValue);
    grouped_project<2><<<dim3((n+7)/8,rows),128,0,stream>>>(x,digits,xs,w,ws,out,n,k);
    return int(hipGetLastError());
}
