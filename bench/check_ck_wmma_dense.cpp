// Diagnostic only: existing installed CK BF16 GEMM, no runtime integration.
#include <ck/ck.hpp>
#ifndef DS41_CK_PIPELINE_V3
#define DS41_CK_PIPELINE_V3 0
#endif
#if DS41_CK_PIPELINE_V3
#include <ck/tensor_operation/gpu/device/impl/device_gemm_wmma_cshuffle_v3.hpp>
#else
#include <ck/tensor_operation/gpu/device/impl/device_gemm_wmma.hpp>
#endif
#include <ck/tensor_operation/gpu/element/element_wise_operation.hpp>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>
#define HIP_OK(x) do {auto e=(x);if(e!=hipSuccess){fprintf(stderr,"HIP %s\n",hipGetErrorString(e));std::abort();}}while(0)
#define BLAS_OK(x) do {auto e=(x);if(e!=HIPBLAS_STATUS_SUCCESS){fprintf(stderr,"BLAS %d\n",int(e));std::abort();}}while(0)
using Row=ck::tensor_layout::gemm::RowMajor;
using Col=ck::tensor_layout::gemm::ColumnMajor;
using Pass=ck::tensor_operation::element_wise::PassThrough;
template<ck::index_t... I>using S=ck::Sequence<I...>;
#if DS41_CK_PIPELINE_V3
// Official BF16 v3 geometry; source transfers adapted to physical K-contiguous
// RowA [M,K] and ColB [K,N]. Both factor as [K0,M-or-N,K1].
// K1=8, K0=4 at BK32. Cluster [4,64,1] owns K0/row/K1; order
// [row,K0,K1], vector dimension2 yields aligned 8-half K packets.
// Output has no transpose and split-K=1 forbids gfx11 BF16 atomics.
using Gemm=ck::tensor_operation::device::DeviceGemm_Wmma_CShuffleV3<
 Row,Col,Row,ck::bhalf_t,ck::bhalf_t,ck::bhalf_t,float,float,Pass,Pass,Pass,
 ck::tensor_operation::device::GemmSpecialization::Default,
 256,128,128,32,8,8,16,16,4,2,
 S<4,64,1>,S<1,0,2>,S<1,0,2>,2,8,8,true,
 S<4,64,1>,S<1,0,2>,S<1,0,2>,2,8,8,true,
 1,1,S<1,32,1,8>,8,
 ck::BlockGemmPipelineScheduler::Intrawave,ck::BlockGemmPipelineVersion::v3>;
#else
// Official example/01_gemm/gemm_wmma_bf16.cpp instance, unchanged geometry.
using Gemm=ck::tensor_operation::device::DeviceGemmWmma_CShuffle<
 Row,Col,Row,ck::bhalf_t,ck::bhalf_t,ck::bhalf_t,float,float,Pass,Pass,Pass,
 ck::tensor_operation::device::GemmSpecialization::MNKPadding,
 1,128,64,128,64,2,16,16,2,4,
 S<4,32,1>,S<1,0,2>,S<1,0,2>,2,2,2,true,
 S<4,32,1>,S<1,0,2>,S<1,0,2>,2,2,2,true,
 1,1,S<1,32,1,4>,8>;
#endif
uint16_t bf16(float v){uint32_t u;std::memcpy(&u,&v,4);return uint16_t((u+0x7fff+((u>>16)&1))>>16);}
float fp32(uint16_t b){uint32_t u=uint32_t(b)<<16;float f;std::memcpy(&f,&u,4);return f;}
double time_ms(const std::function<void()>&fn){
 hipEvent_t a,b;HIP_OK(hipEventCreate(&a));HIP_OK(hipEventCreate(&b));
 for(int i=0;i<3;++i)fn();HIP_OK(hipDeviceSynchronize());
 double elapsed=0;int count=0;
 while(elapsed<300){HIP_OK(hipEventRecord(a));for(int i=0;i<5;++i)fn();HIP_OK(hipEventRecord(b));HIP_OK(hipEventSynchronize(b));float ms;HIP_OK(hipEventElapsedTime(&ms,a,b));elapsed+=ms;count+=5;}
 HIP_OK(hipEventDestroy(a));HIP_OK(hipEventDestroy(b));return elapsed/count;
}
int main(int argc,char**argv){
 assert(argc==2&&!std::strcmp(argv[1],"--run"));setvbuf(stdout,nullptr,_IONBF,0);
 hipblasHandle_t blas;BLAS_OK(hipblasCreate(&blas));Gemm gemm;
 for(int rows:{2048,8192})for(auto shape:std::vector<std::pair<int,int>>{{32768,1280},{5120,8192}}){
  const auto [out,k]=shape;const size_t nx=size_t(rows)*k,nw=size_t(out)*k,ny=size_t(rows)*out;
  std::vector<uint16_t>x(nx),w(nw),reference(ny),actual(ny);uint32_t seed=713;
  auto next=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return bf16((int(seed%257)-128)/128.f);};
  for(auto &v:x)v=next();for(auto &v:w)v=next();
  void *dx,*dw,*dy;HIP_OK(hipMalloc(&dx,nx*2));HIP_OK(hipMalloc(&dw,nw*2));HIP_OK(hipMalloc(&dy,ny*2));
  HIP_OK(hipMemcpy(dx,x.data(),nx*2,hipMemcpyHostToDevice));HIP_OK(hipMemcpy(dw,w.data(),nw*2,hipMemcpyHostToDevice));
  // CK C[row,output] equals GGML C[output,row] physical memory. No transpose/copy.
  auto arg=gemm.MakeArgumentPointer(dx,dw,dy,rows,out,k,k,k,out,
#if DS41_CK_PIPELINE_V3
   1, // No split-K or atomic accumulation.
#endif
   Pass{},Pass{},Pass{});
  printf("CK_ARGUMENT rows%d out%d k%d supported%d instance=%s device_bytes%zu host_bytes%zu\n",rows,out,k,int(gemm.IsSupportedArgument(arg.get())),gemm.GetTypeString().c_str(),(nx+nw+ny)*2,(nx+nw+2*ny)*2);
  assert(gemm.IsSupportedArgument(arg.get()));auto invoker=gemm.MakeInvokerPointer();
  auto candidate=[&](){invoker->Run(arg.get(),StreamConfig{nullptr,false});};
  const float alpha=1,beta=0;
  auto baseline=[&](){BLAS_OK(hipblasGemmEx(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,out,rows,k,&alpha,dw,HIP_R_16BF,k,dx,HIP_R_16BF,k,&beta,dy,HIP_R_16BF,out,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
  baseline();HIP_OK(hipDeviceSynchronize());HIP_OK(hipMemcpy(reference.data(),dy,ny*2,hipMemcpyDeviceToHost));
  candidate();HIP_OK(hipDeviceSynchronize());HIP_OK(hipMemcpy(actual.data(),dy,ny*2,hipMemcpyDeviceToHost));
  double ss=0,rr=0,maxabs=0,samplemax=0;size_t unequal=0;
  for(size_t i=0;i<ny;++i){double a=fp32(reference[i]),b=fp32(actual[i]);assert(std::isfinite(a)&&std::isfinite(b));ss+=(a-b)*(a-b);rr+=a*a;maxabs=std::max(maxabs,std::abs(a-b));unequal+=reference[i]!=actual[i];}
  for(int s=0;s<64;++s){const int row=(s*7919+17)%rows,col=(s*131+7)%out;double sum=0;for(int z=0;z<k;++z)sum+=double(fp32(x[size_t(row)*k+z]))*fp32(w[size_t(col)*k+z]);samplemax=std::max(samplemax,std::abs(double(fp32(actual[size_t(row)*out+col]))-fp32(bf16(float(sum)))));}
  printf("QUALITY rows%d out%d k%d full_elements%zu finite1 nmse%.12g maxabs%.12g unequal%zu independent_FP64_BF16_maxabs%.12g\n",rows,out,k,ny,ss/std::max(rr,1e-30),maxabs,unequal,samplemax);
  assert(ss/std::max(rr,1e-30)<1e-7&&samplemax<=1e-3);
  const double b0=time_ms(baseline),c0=time_ms(candidate),c1=time_ms(candidate),b1=time_ms(baseline);
  const double dots=2.*rows*out*k;
  printf("ABBA rows%d out%d k%d blas_ms%.9g,%.9g ck_ms%.9g,%.9g blas_TF%.9g ck_TF%.9g ratio%.9g\n",rows,out,k,b0,b1,c0,c1,dots/((b0+b1)/2)/1e9,dots/((c0+c1)/2)/1e9,(b0+b1)/(c0+c1));
  HIP_OK(hipFree(dx));HIP_OK(hipFree(dw));HIP_OK(hipFree(dy));
 }
 BLAS_OK(hipblasDestroy(blas));puts("PASS CK diagnostic only, no model quality/serving roofline claim");
}
