// Tiny F32 projection probe: sequential explicit FMAs, no production dispatch.
#include <hip/hip_runtime.h>
__global__ void projection(const float* x,const float* w,float* y,int rows,int n,int k) {
    int channel=blockIdx.x*32+threadIdx.x;
    int row=blockIdx.y;
    if(channel>=n) return;
    float total=0;
    for(int i=0;i<k;++i)
        total=fmaf(x[std::size_t(row)*k+i],w[std::size_t(channel)*k+i],total);
    y[std::size_t(row)*n+channel]=total;
}
extern "C" int ds41_hc_ordered_projection(const float* x,const float* w,float* y,
 int rows,int n,int k,hipStream_t stream) {
    if(rows<1 || rows>65535 || n<1 || n>1024 || k<1 || k>32768)
        return int(hipErrorInvalidValue);
    projection<<<dim3((n+31)/32,rows),32,0,stream>>>(x,w,y,rows,n,k);
    return int(hipGetLastError());
}

template<int Width>
__global__ void vector_projection(const float* x,const float* w,float* y,int n,int k) {
    int channel=blockIdx.x*32+threadIdx.x, row=blockIdx.y;
    if(channel>=n) return;
    float total=0;
    int i=0;
    for(;i+Width<=k;i+=Width) {
        float4 a[Width/4],b[Width/4];
        #pragma unroll
        for(int j=0;j<Width/4;++j) {
            a[j]=*reinterpret_cast<const float4*>(x+std::size_t(row)*k+i+4*j);
            b[j]=*reinterpret_cast<const float4*>(w+std::size_t(channel)*k+i+4*j);
        }
        #pragma unroll
        for(int j=0;j<Width/4;++j) {
            total=fmaf(a[j].x,b[j].x,total);
            total=fmaf(a[j].y,b[j].y,total);
            total=fmaf(a[j].z,b[j].z,total);
            total=fmaf(a[j].w,b[j].w,total);
        }
    }
    for(;i<k;++i) total=fmaf(x[std::size_t(row)*k+i],w[std::size_t(channel)*k+i],total);
    y[std::size_t(row)*n+channel]=total;
}
#define ENTRY(WIDTH) \
extern "C" int ds41_hc_ordered_projection##WIDTH(const float* x,const float* w,float* y, \
 int rows,int n,int k,hipStream_t stream) { \
    if(rows<1 || rows>65535 || n<1 || n>1024 || k<1 || k>32768 || k%4) \
        return int(hipErrorInvalidValue); \
    vector_projection<WIDTH><<<dim3((n+31)/32,rows),32,0,stream>>>(x,w,y,n,k); \
    return int(hipGetLastError()); \
}
ENTRY(4)
ENTRY(16)
ENTRY(64)
