// Diagnostic only: on-chip BF16 operand toggling, not a GEMM roofline.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <cmath>
#include <cstring>
#include <cstdint>
using s16=short __attribute__((ext_vector_type(16)));
using f8=float __attribute__((ext_vector_type(8)));
#define CK(x) do { auto e=(x); if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));exit(1);} }while(0)
constexpr int iterations=4096;
static_assert(iterations%4==0);
template<int ACC> __global__ __launch_bounds__(256,1) void operand_ring(float*out,const short*input,int groups,int lds_bytes,int lane_stride){
 const int t=blockIdx.x*blockDim.x+threadIdx.x;
 extern __shared__ volatile unsigned char slab[];
 if(lds_bytes){for(int i=threadIdx.x;i<lds_bytes;i+=blockDim.x)slab[i]=static_cast<unsigned char>(i);__syncthreads();}

 s16 a[4],b[4];
 #pragma unroll
 for(int r=0;r<4;r++){
 #pragma unroll
 for(int j=0;j<16;j++){a[r][j]=input[r*512+(threadIdx.x&15)*lane_stride+j];b[r][j]=input[r*512+(threadIdx.x&15)*lane_stride+16+j];}}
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


__global__ __launch_bounds__(32,1) void mapping_probe(float*out,const short*input,int lane_stride){
 const int lane=threadIdx.x;
 #pragma unroll
 for(int pair=0;pair<4;pair++){
 s16 a,b;for(int k=0;k<16;k++){a[k]=input[pair*512+(lane&15)*lane_stride+k];b[k]=input[pair*512+(lane&15)*lane_stride+16+k];}
 f8 c={};c=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,c);
 for(int g=0;g<8;g++)out[(pair*32+lane)*8+g]=c[g];
 }
}
static uint32_t ordered(float f){uint32_t u;std::memcpy(&u,&f,4);return(u&0x80000000u)?~u:(u|0x80000000u);}
static short bf16(float x){union{float f;unsigned u;}v{x};if(v.u&65535u){fprintf(stderr,"nonexact BF16 input\n");exit(2);}return short(v.u>>16);}


static void run(float*out,short*in,bool entropy,double window){
 constexpr int ACC=16,threads=256,blocks=80,its=2048,lds_bytes=55296;
 short h[2048];int values[2048];unsigned state=0x1234abcd;
 const int av[4]={3,-5,7,-4},bv[4]={-6,4,2,-8};
 for(int r=0;r<4;r++)for(int row=0;row<16;row++)for(int j=0;j<32;j++){
   state^=state<<13;state^=state>>17;state^=state<<5;
   int value=entropy?int(state%17)-8:(j<16?av[r]:bv[r]);
   int index=r*512+row*32+j;values[index]=value;h[index]=bf16(float(value)/16.f);
 }
 CK(hipMemcpy(in,h,sizeof(h),hipMemcpyHostToDevice));
 const int lane_stride=entropy?32:0;
 auto launch=[&](){hipLaunchKernelGGL((operand_ring<16>),dim3(blocks),dim3(threads),lds_bytes,0,out,in,its/4,lds_bytes,lane_stride);CK(hipGetLastError());};

 float*map_device;CK(hipMalloc(&map_device,1024*4));hipLaunchKernelGGL(mapping_probe,dim3(1),dim3(32),0,0,map_device,in,lane_stride);CK(hipGetLastError());float map[1024];CK(hipMemcpy(map,map_device,sizeof(map),hipMemcpyDeviceToHost));CK(hipFree(map_device));double map_error=0;
 for(int pair=0;pair<4;pair++)for(int lane=0;lane<32;lane++)for(int g=0;g<8;g++){
 int row=2*g+lane/16,col=lane%16,dot=0;for(int k=0;k<16;k++)dot+=values[pair*512+(entropy?row:0)*32+k]*values[pair*512+(entropy?col:0)*32+16+k];
 double err=std::fabs(double(map[(pair*32+lane)*8+g])-double(dot)/256);if(err>map_error)map_error=err;
 }printf("MAP entropy=%d checked_words=1024 maxabs=%.12g\n",int(entropy),map_error);fflush(stdout);if(map_error>1e-5){fprintf(stderr,"mapping error\n");exit(4);}
 hipFuncAttributes attr{};CK(hipFuncGetAttributes(&attr,(const void*)operand_ring<16>));int active=0;CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,operand_ring<16>,threads,lds_bytes));
 printf("RESOURCE entropy=%d lane_stride=%d vgpr=%d private=%zu static_lds=%zu dynamic_lds=%d API_active_blocks=%d\n",int(entropy),lane_stride,attr.numRegs,attr.localSizeBytes,attr.sharedSizeBytes,lds_bytes,active);fflush(stdout);
 launch();CK(hipDeviceSynchronize());hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));double total=0;int count=0;
 printf("BEGIN entropy=%d\n",int(entropy));fflush(stdout);
 while(total<window){CK(hipEventRecord(a));launch();CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));total+=ms;++count;}
 printf("END entropy=%d event_ms=%.9f\n",int(entropy),total);fflush(stdout);
 float expected[32][16][8];
 // RDNA3 WMMA: A row and B column indexed by lane%16; output row=2*g+lane/16,column=lane%16.
 // CPU dot/256 recurrence is exact in F32 here; hardware WMMA may differ slightly (reported below).
 for(int lane=0;lane<32;lane++)for(int acc=0;acc<16;acc++)for(int g=0;g<8;g++){
   const int row=2*g+lane/16,col=lane%16;int dots[4]={};
   for(int pair=0;pair<4;pair++)for(int k=0;k<16;k++)dots[pair]+=values[pair*512+(entropy?row:0)*32+k]*values[pair*512+(entropy?col:0)*32+16+k];
   float e=float(acc);for(int repeat=0;repeat<its/4;repeat++)for(int r=0;r<4;r++)e+=float(dots[(acc+r)%4])/256.f;
   expected[lane][acc][g]=e;
 }
 std::vector<float>h_out(size_t(blocks)*threads*ACC*8);CK(hipMemcpy(h_out.data(),out,h_out.size()*4,hipMemcpyDeviceToHost));

 double maxabs=0;long double err2=0,ref2=0;uint32_t maxulp=0;size_t mismatches=0;
 for(size_t i=0;i<h_out.size();i++){int lane=(i/(ACC*8))%32,acc=(i/8)%ACC,g=i%8;float e=expected[lane][acc][g],v=h_out[i];if(!std::isfinite(v)){fprintf(stderr,"nonfinite\n");exit(3);}double d=double(v)-e;maxabs=std::fmax(maxabs,std::fabs(d));err2+=d*d;ref2+=double(e)*e;uint32_t x=ordered(v),y=ordered(e),u=x>y?x-y:y-x;if(u>maxulp)maxulp=u;if(v!=e)++mismatches;}
 double nmse=double(err2/ref2);printf("NUMERIC entropy=%d maxabs=%.12g nmse=%.12g maxulp=%u nonexact_words=%zu full_exact=%d\n",int(entropy),maxabs,nmse,maxulp,mismatches,int(mismatches==0));fflush(stdout);
 if(maxabs>0.01 || nmse>1e-10){fprintf(stderr,"numeric tolerance failed (diagnostic only)\n");exit(3);}

 double ops=double(blocks)*threads/32*ACC*its*8192;
 printf("RESULT entropy=%d mean_ms=%.9f TFps=%.9f repeats=%d native_wmma=%.0f checked_words=%zu full_reference_pass=1\n",int(entropy),total/count,ops/(total/count)/1e9,count,ops/8192,h_out.size());fflush(stdout);CK(hipEventDestroy(a));CK(hipEventDestroy(b));
}
int main(int argc,char**argv){if(argc<2||std::string(argv[1])!="--run")return 2;
 double window=150,warmup=0;for(int i=2;i<argc;i+=2){if(i+1>=argc)return 2;std::string key=argv[i];double value=std::atof(argv[i+1]);if(key=="--window-ms")window=value;else if(key=="--warmup-ms")warmup=value;else return 2;}if(!(window>=100&&window<=2000&&warmup>=0&&warmup<=5000))return 2;
 short*in;float*out;CK(hipMalloc(&in,4096));CK(hipMalloc(&out,size_t(80)*256*128*4));
 if(warmup>0){printf("WARMUP_BEGIN\n");fflush(stdout);run(out,in,true,warmup);printf("WARMUP_END\n");fflush(stdout);}
 for(int round=0;round<2;round++)for(bool entropy:{false,true,true,false})run(out,in,entropy,window);
 CK(hipFree(out));CK(hipFree(in));
}
