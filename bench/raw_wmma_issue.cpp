#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <type_traits>
using s16=short __attribute__((ext_vector_type(16)));
using i2=int __attribute__((ext_vector_type(2)));
using i4=int __attribute__((ext_vector_type(4)));
using i8=int __attribute__((ext_vector_type(8)));
using f8=float __attribute__((ext_vector_type(8)));
#define CK(x) do { auto e=(x); if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));exit(1);} }while(0)
template<int T> __global__ void issue(float*out,const int*in,int n){
 int t=blockIdx.x*blockDim.x+threadIdx.x; int one=*in;
 s16 a; i4 b; i2 d;
 for(int j=0;j<16;j++)a[j]=one*0x3f80;
 for(int j=0;j<4;j++)b[j]=one*0x01010101;
 for(int j=0;j<2;j++)d[j]=one*0x11111111;
 using V=typename std::conditional<T==0,f8,i8>::type; V c[8];
 #pragma unroll
 for(int s=0;s<8;s++)for(int j=0;j<8;j++)c[s][j]=s;
 #pragma unroll 1
 for(int k=0;k<n;k++){
 #pragma unroll
 for(int s=0;s<8;s++){
 if constexpr(T==0)c[s]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,a,c[s]);
 if constexpr(T==1)c[s]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,b,true,b,c[s],false);
 if constexpr(T==2)c[s]=__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true,d,true,d,c[s],false);
 }}
 for(int s=0;s<8;s++)for(int j=0;j<8;j++)out[t*64+s*8+j]=c[s][j];
}
template<int T>void run(float*out,int*in){ constexpr int blocks=160,threads=128,n=4096;hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));
 auto launch=[&](){hipLaunchKernelGGL((issue<T>),dim3(blocks),dim3(threads),0,0,out,in,n);};launch();CK(hipDeviceSynchronize());
 std::vector<float>h(blocks*threads*64); CK(hipMemcpy(h.data(),out,h.size()*4,hipMemcpyDeviceToHost));for(size_t j=0;j<h.size();j++)if(h[j]!=float(16*n+(j/8)%8)){fprintf(stderr,"bad T%d idx%zu got%g\n",T,j,h[j]);exit(2);}
 double total=0;int count=0;while(total<600){CK(hipEventRecord(a));launch();CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));total+=ms;count++;}double ops=double(blocks)*threads/32*8*n*8192;printf("type=%d streams=8 blocks=%d threads=%d iterations=%d repeats=%d mean_ms=%.8f TOPS=%.8f full_exact=1\n",T,blocks,threads,n,count,total/count,ops/(total/count)/1e9);fflush(stdout);}
int main(){int*in;float*out;CK(hipMalloc(&in,4));int one=1;CK(hipMemcpy(in,&one,4,hipMemcpyHostToDevice));CK(hipMalloc(&out,160*128*64*4));run<0>(out,in);run<1>(out,in);run<2>(out,in);}
