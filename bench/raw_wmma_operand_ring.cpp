// Diagnostic only: on-chip BF16 operand toggling, not a GEMM roofline.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
using s16=short __attribute__((ext_vector_type(16)));
using f8=float __attribute__((ext_vector_type(8)));
#define CK(x) do { auto e=(x); if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));exit(1);} }while(0)
constexpr int blocks=160,threads=128,iterations=4096;
static_assert(iterations%4==0);
__global__ void operand_ring(float*out,const short*input,int groups){
 const int t=blockIdx.x*blockDim.x+threadIdx.x;
 s16 a[4],b[4]; f8 c[8];
 #pragma unroll
 for(int r=0;r<4;r++){
  #pragma unroll
  for(int j=0;j<16;j++){a[r][j]=input[r*32+j];b[r][j]=input[r*32+16+j];}
 }
 #pragma unroll
 for(int s=0;s<8;s++)for(int j=0;j<8;j++)c[s][j]=float(s);
 #pragma unroll 1
 for(int k=0;k<groups;k++){
  // Rotate across logical iterations, not merely across accumulator streams.
  // Exactly32 WMMA per loop, total identical to original8*4096 per wave.
  #pragma unroll
  for(int r=0;r<4;r++){
   #pragma unroll
   for(int s=0;s<8;s++)c[s]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(s+r)%4],b[(s+r)%4],c[s]);
  }
 }
 #pragma unroll
 for(int s=0;s<8;s++)for(int j=0;j<8;j++)out[t*64+s*8+j]=c[s][j];
}
static short bf16(float x){union{float f;unsigned u;}v{x};if(v.u&65535u){fprintf(stderr,"nonexact BF16 input\n");exit(2);}return short(v.u>>16);}
static void run(float*out,short*in,bool varying,double window){
 const float av[4]={0.5625f,-0.9375f,1.3125f,-0.6875f};
 const float bv[4]={-1.1875f,0.8125f,0.4375f,-1.4375f};
 short h[128];for(int r=0;r<4;r++)for(int j=0;j<16;j++){h[r*32+j]=bf16(varying?av[r]:1.f);h[r*32+16+j]=bf16(varying?bv[r]:1.f);}
 CK(hipMemcpy(in,h,sizeof(h),hipMemcpyHostToDevice));
 auto launch=[&](){hipLaunchKernelGGL(operand_ring,dim3(blocks),dim3(threads),0,0,out,in,iterations/4);CK(hipGetLastError());};
 launch();CK(hipDeviceSynchronize());
 hipEvent_t start,end;CK(hipEventCreate(&start));CK(hipEventCreate(&end));
 printf("BEGIN varying=%d\n",int(varying));fflush(stdout);
 double total=0;int repeats=0;
 while(total<window){CK(hipEventRecord(start));launch();CK(hipEventRecord(end));CK(hipEventSynchronize(end));float ms;CK(hipEventElapsedTime(&ms,start,end));total+=ms;repeats++;}
 std::vector<float> result(blocks*threads*64);CK(hipMemcpy(result.data(),out,result.size()*4,hipMemcpyDeviceToHost));
 float expected[8];for(int s=0;s<8;s++){expected[s]=float(s);for(int k=0;k<iterations/4;k++)for(int r=0;r<4;r++){int slot=(s+r)%4;expected[s]+=varying?16.f*av[slot]*bv[slot]:16.f;}}
 for(size_t i=0;i<result.size();i++)if(result[i]!=expected[(i/8)%8]){fprintf(stderr,"mismatch %zu got%.9g expected%.9g\n",i,result[i],expected[(i/8)%8]);exit(3);}
 double flops=double(blocks)*threads/32*8*iterations*8192;
 printf("RESULT varying=%d mean_ms=%.9f TFps=%.9f repeats=%d full_exact=1\n",int(varying),total/repeats,flops/(total/repeats)/1e9,repeats);fflush(stdout);
 CK(hipEventDestroy(start));CK(hipEventDestroy(end));
}
int main(int argc,char**argv){if(argc!=2){fprintf(stderr,"explicit --run required\n");return 2;}if(std::string(argv[1])!="--run")return 2;
 short*in;float*out;CK(hipMalloc(&in,256));CK(hipMalloc(&out,blocks*threads*64*4));
 hipFuncAttributes attr{};CK(hipFuncGetAttributes(&attr,(const void*)operand_ring));int active=0;CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,operand_ring,threads,0));
 printf("RESOURCE registers=%d static_lds=%zu local_bytes=%zu active_blocks_per_CU=%d operand_payload_VGPR=64 accumulator_payload_VGPR=64\n",attr.numRegs,attr.sharedSizeBytes,attr.localSizeBytes,active);fflush(stdout);
 // ABBA controls order/thermal drift; same kernel and resource allocation.
 for(bool mode:{false,true,true,false})run(out,in,mode,600.);
 CK(hipFree(out));CK(hipFree(in));
}
