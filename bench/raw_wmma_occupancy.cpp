// Diagnostic only: on-chip BF16 operand toggling, not a GEMM roofline.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
using s16=short __attribute__((ext_vector_type(16)));
using f8=float __attribute__((ext_vector_type(8)));
#define CK(x) do { auto e=(x); if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));exit(1);} }while(0)
constexpr int iterations=4096;
static_assert(iterations%4==0);
template<int ACC> __global__ __launch_bounds__(256,1) void operand_ring(float*out,const short*input,int groups,int lds_bytes){
 const int t=blockIdx.x*blockDim.x+threadIdx.x;
 extern __shared__ volatile unsigned char slab[];
 if(lds_bytes){for(int i=threadIdx.x;i<lds_bytes;i+=blockDim.x)slab[i]=static_cast<unsigned char>(i);__syncthreads();}

 s16 a[4],b[4];
 #pragma unroll
 for(int r=0;r<4;r++){
 #pragma unroll
 for(int j=0;j<16;j++){a[r][j]=input[r*32+j];b[r][j]=input[r*32+16+j];}}
 f8 c0={}; if constexpr(ACC>0) c0=f8{0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0};
 f8 c1={}; if constexpr(ACC>1) c1=f8{1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0};
 f8 c2={}; if constexpr(ACC>2) c2=f8{2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0};
 f8 c3={}; if constexpr(ACC>3) c3=f8{3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0};
 f8 c4={}; if constexpr(ACC>4) c4=f8{4.0,4.0,4.0,4.0,4.0,4.0,4.0,4.0};
 f8 c5={}; if constexpr(ACC>5) c5=f8{5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0};
 f8 c6={}; if constexpr(ACC>6) c6=f8{6.0,6.0,6.0,6.0,6.0,6.0,6.0,6.0};
 f8 c7={}; if constexpr(ACC>7) c7=f8{7.0,7.0,7.0,7.0,7.0,7.0,7.0,7.0};
 f8 c8={}; if constexpr(ACC>8) c8=f8{8.0,8.0,8.0,8.0,8.0,8.0,8.0,8.0};
 f8 c9={}; if constexpr(ACC>9) c9=f8{9.0,9.0,9.0,9.0,9.0,9.0,9.0,9.0};
 f8 c10={}; if constexpr(ACC>10) c10=f8{10.0,10.0,10.0,10.0,10.0,10.0,10.0,10.0};
 f8 c11={}; if constexpr(ACC>11) c11=f8{11.0,11.0,11.0,11.0,11.0,11.0,11.0,11.0};
 f8 c12={}; if constexpr(ACC>12) c12=f8{12.0,12.0,12.0,12.0,12.0,12.0,12.0,12.0};
 f8 c13={}; if constexpr(ACC>13) c13=f8{13.0,13.0,13.0,13.0,13.0,13.0,13.0,13.0};
 f8 c14={}; if constexpr(ACC>14) c14=f8{14.0,14.0,14.0,14.0,14.0,14.0,14.0,14.0};
 f8 c15={}; if constexpr(ACC>15) c15=f8{15.0,15.0,15.0,15.0,15.0,15.0,15.0,15.0};
 #pragma unroll 1
 for(int k=0;k<groups;k++){
 #pragma unroll
 for(int r=0;r<4;r++){
 if constexpr(ACC>0) c0=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(0+r)%4],b[(0+r)%4],c0);
 if constexpr(ACC>1) c1=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(1+r)%4],b[(1+r)%4],c1);
 if constexpr(ACC>2) c2=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(2+r)%4],b[(2+r)%4],c2);
 if constexpr(ACC>3) c3=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(3+r)%4],b[(3+r)%4],c3);
 if constexpr(ACC>4) c4=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(4+r)%4],b[(4+r)%4],c4);
 if constexpr(ACC>5) c5=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(5+r)%4],b[(5+r)%4],c5);
 if constexpr(ACC>6) c6=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(6+r)%4],b[(6+r)%4],c6);
 if constexpr(ACC>7) c7=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(7+r)%4],b[(7+r)%4],c7);
 if constexpr(ACC>8) c8=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(8+r)%4],b[(8+r)%4],c8);
 if constexpr(ACC>9) c9=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(9+r)%4],b[(9+r)%4],c9);
 if constexpr(ACC>10) c10=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(10+r)%4],b[(10+r)%4],c10);
 if constexpr(ACC>11) c11=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(11+r)%4],b[(11+r)%4],c11);
 if constexpr(ACC>12) c12=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(12+r)%4],b[(12+r)%4],c12);
 if constexpr(ACC>13) c13=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(13+r)%4],b[(13+r)%4],c13);
 if constexpr(ACC>14) c14=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(14+r)%4],b[(14+r)%4],c14);
 if constexpr(ACC>15) c15=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[(15+r)%4],b[(15+r)%4],c15);
 if constexpr(ACC==8) asm volatile("" : "+v"(c0),"+v"(c1),"+v"(c2),"+v"(c3),"+v"(c4),"+v"(c5),"+v"(c6),"+v"(c7));
 if constexpr(ACC==16) asm volatile("" : "+v"(c0),"+v"(c1),"+v"(c2),"+v"(c3),"+v"(c4),"+v"(c5),"+v"(c6),"+v"(c7),"+v"(c8),"+v"(c9),"+v"(c10),"+v"(c11),"+v"(c12),"+v"(c13),"+v"(c14),"+v"(c15));
 }}
 if(lds_bytes){__syncthreads();if(slab[threadIdx.x] != static_cast<unsigned char>(threadIdx.x)) c0[0]=-123456.f;}
 if constexpr(ACC>0){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+0*8+j]=c0[j];}
 if constexpr(ACC>1){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+1*8+j]=c1[j];}
 if constexpr(ACC>2){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+2*8+j]=c2[j];}
 if constexpr(ACC>3){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+3*8+j]=c3[j];}
 if constexpr(ACC>4){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+4*8+j]=c4[j];}
 if constexpr(ACC>5){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+5*8+j]=c5[j];}
 if constexpr(ACC>6){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+6*8+j]=c6[j];}
 if constexpr(ACC>7){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+7*8+j]=c7[j];}
 if constexpr(ACC>8){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+8*8+j]=c8[j];}
 if constexpr(ACC>9){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+9*8+j]=c9[j];}
 if constexpr(ACC>10){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+10*8+j]=c10[j];}
 if constexpr(ACC>11){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+11*8+j]=c11[j];}
 if constexpr(ACC>12){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+12*8+j]=c12[j];}
 if constexpr(ACC>13){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+13*8+j]=c13[j];}
 if constexpr(ACC>14){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+14*8+j]=c14[j];}
 if constexpr(ACC>15){
 #pragma unroll
 for(int j=0;j<8;j++)out[t*(ACC*8)+15*8+j]=c15[j];}
}

static short bf16(float x){union{float f;unsigned u;}v{x};if(v.u&65535u){fprintf(stderr,"nonexact BF16 input\n");exit(2);}return short(v.u>>16);}

template<int ACC> static void run(float*out,short*in,int lds_bytes,double window){
 constexpr int threads=ACC==8?128:256,blocks=ACC==8?160:80,its=32768/ACC;
 auto launch=[&](){hipLaunchKernelGGL((operand_ring<ACC>),dim3(blocks),dim3(threads),lds_bytes,0,out,in,its/4,lds_bytes);CK(hipGetLastError());};
 hipFuncAttributes attr{};CK(hipFuncGetAttributes(&attr,(const void*)operand_ring<ACC>));int active=0;CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,operand_ring<ACC>,threads,lds_bytes));
 printf("RESOURCE acc=%d threads=%d blocks=%d dynamic_lds=%d vgpr=%d private=%zu static_lds=%zu active_blocks_per_CU=%d\n",ACC,threads,blocks,lds_bytes,attr.numRegs,attr.localSizeBytes,attr.sharedSizeBytes,active);fflush(stdout);
 launch();CK(hipDeviceSynchronize());hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));double total=0;int count=0;
 while(total<window){CK(hipEventRecord(a));launch();CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));total+=ms;++count;}
 const float av[4]={.5625f,-.9375f,1.3125f,-.6875f},bv[4]={-1.1875f,.8125f,.4375f,-1.4375f};
 float expected[ACC];for(int z=0;z<ACC;z++){expected[z]=float(z);for(int k=0;k<its/4;k++)for(int r=0;r<4;r++){int slot=(z+r)%4;expected[z]+=16.f*av[slot]*bv[slot];}}
 std::vector<float>h(size_t(blocks)*threads*ACC*8);CK(hipMemcpy(h.data(),out,h.size()*4,hipMemcpyDeviceToHost));for(size_t i=0;i<h.size();i++)if(h[i]!=expected[(i/8)%ACC]){fprintf(stderr,"FAIL %zu %.9g %.9g\n",i,h[i],expected[(i/8)%ACC]);exit(3);}
 double ops=double(blocks)*threads/32*ACC*its*8192;
 printf("RESULT acc=%d lds=%d mean_ms=%.9f TFps=%.9f repeats=%d native_wmma=%.0f full_exact=1\n",ACC,lds_bytes,total/count,ops/(total/count)/1e9,count,ops/8192);fflush(stdout);CK(hipEventDestroy(a));CK(hipEventDestroy(b));
}
int main(int argc,char**argv){if(argc!=2||std::string(argv[1])!="--run")return 2;
 short*in;float*out;CK(hipMalloc(&in,256));CK(hipMalloc(&out,size_t(80)*256*128*4));
 const float av[4]={.5625f,-.9375f,1.3125f,-.6875f},bv[4]={-1.1875f,.8125f,.4375f,-1.4375f};short h[128];for(int r=0;r<4;r++)for(int j=0;j<16;j++){h[r*32+j]=bf16(av[r]);h[r*32+16+j]=bf16(bv[r]);}CK(hipMemcpy(in,h,sizeof(h),hipMemcpyHostToDevice));
 for(int round=0;round<2;round++){run<8>(out,in,0,150);run<16>(out,in,0,150);run<16>(out,in,55296,150);run<16>(out,in,55296,150);run<16>(out,in,0,150);run<8>(out,in,0,150);}
 CK(hipFree(out));CK(hipFree(in));
}
