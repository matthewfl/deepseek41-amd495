// Bounded installed-library capability/compute probe; not an MoE adapter.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#define HIP(call) do {auto s=(call);if(s!=hipSuccess)throw std::runtime_error(hipGetErrorString(s));}while(0)
#define LT(call) do {auto s=(call);if(s!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(#call)+" status="+std::to_string(s));}while(0)
struct Device {void*p=nullptr;Device(size_t n){HIP(hipMalloc(&p,n));}~Device(){if(p)(void)hipFree(p);}Device(const Device&)=delete;};
__host__ __device__ float sample(size_t i,int seed){return float(int((i*17+seed*29)%257)-128)/512.f;}
__global__ void fill_bf16(hip_bfloat16*p,size_t n,int seed){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=hip_bfloat16(sample(i,seed));}
int main(int argc,char**argv) {
 try {
 const bool execute=argc>1&&std::string(argv[1])=="--run";
 const int groups=16,N=128;
 hipDeviceProp_t prop{};HIP(hipGetDeviceProperties(&prop,0));
 hipblasLtHandle_t handle;LT(hipblasLtCreate(&handle));
 std::printf("{\"device\":\"%s\",\"execute\":%s,\"groups\":16,\"rows_per_expert\":128,\"shapes\":[",prop.gcnArchName,execute?"true":"false");
 std::fflush(stdout);bool comma=false;
 for(auto shape:std::vector<std::pair<int,int>>{{2304,5120},{5120,2304}}) {
 const int M=shape.first,K=shape.second;
 size_t a_bytes=size_t(groups)*M*K*2,b_bytes=size_t(groups)*N*K*2,d_bytes=size_t(groups)*N*M*4;
 // Capability-only query never allocates or touches full projection buffers.
 Device A(execute?a_bytes:16),B(execute?b_bytes:16),D(execute?d_bytes:16);
 float alpha=1,beta=0;
 std::vector<int64_t>m(groups,M),n(groups,N),k(groups,K),batch(groups,1);
 std::vector<int64_t>lda(groups,K),ldb(groups,K),ldc(groups,M),ldd(groups,M);
 std::vector<int64_t>sa(groups,size_t(M)*K),sb(groups,size_t(N)*K),sc(groups,size_t(N)*M),sd(sc);
 std::vector<hipblaslt_ext::GemmEpilogue>epilogue(groups);
 std::vector<hipblaslt_ext::GemmInputs>inputs(groups);
 for(int g=0;g<groups;++g){
  inputs[g].setA(static_cast<char*>(A.p)+(execute?size_t(g)*M*K*2:0));
  inputs[g].setB(static_cast<char*>(B.p)+(execute?size_t(g)*N*K*2:0));
  inputs[g].setC(static_cast<char*>(D.p)+(execute?size_t(g)*N*M*4:0));
  inputs[g].setD(inputs[g].getC());inputs[g].setAlpha(&alpha);inputs[g].setBeta(&beta);
 }
 hipblaslt_ext::GroupedGemm gemm(handle,HIPBLAS_OP_T,HIPBLAS_OP_N,HIP_R_16BF,HIP_R_16BF,HIP_R_32F,HIP_R_32F,HIPBLAS_COMPUTE_32F);
 auto problem_types=gemm.getProblemTypes();
 auto set_status=gemm.setProblem(m,n,k,batch,lda,ldb,ldc,ldd,sa,sb,sc,sd,epilogue,inputs,problem_types[0]);
 if(set_status!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("setProblem status="+std::to_string(set_status));
 std::vector<hipblasLtMatmulHeuristicResult_t>algos;
 auto query=hipblaslt_ext::getAllAlgos(handle,hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM,HIPBLAS_OP_T,HIPBLAS_OP_N,HIP_R_16BF,HIP_R_16BF,HIP_R_32F,HIP_R_32F,HIPBLAS_COMPUTE_32F,algos);
 std::vector<hipblasLtMatmulHeuristicResult_t> bf16_output_algos;
 auto bf16_output_query=hipblaslt_ext::getAllAlgos(handle,hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM,HIPBLAS_OP_T,HIPBLAS_OP_N,HIP_R_16BF,HIP_R_16BF,HIP_R_16BF,HIP_R_16BF,HIPBLAS_COMPUTE_32F,bf16_output_algos);
 const size_t cap=64ull<<20;Device workspace(cap);gemm.setMaxWorkspaceBytes(cap);
 std::vector<hipblaslt_ext::UserArguments>user(groups);
 // User arguments are obtained only after successful algorithm initialization.
 Device user_gpu(sizeof(user[0])*groups);

 if(execute){fill_bf16<<<(size_t(groups)*M*K+255)/256,256>>>(static_cast<hip_bfloat16*>(A.p),size_t(groups)*M*K,1);fill_bf16<<<(size_t(groups)*N*K+255)/256,256>>>(static_cast<hip_bfloat16*>(B.p),size_t(groups)*N*K,2);HIP(hipDeviceSynchronize());}
 int supported=0,user_supported=0;double best_ms=1e100;int best_id=-1;double max_abs=0,nmse=0;size_t best_workspace=0;
 for(auto &heuristic:algos){
  size_t required=0;
  if(gemm.isAlgoSupported(heuristic.algo,required)!=HIPBLAS_STATUS_SUCCESS||required>cap)continue;
  ++supported;
  if(gemm.initialize(heuristic.algo,workspace.p,true,0)!=HIPBLAS_STATUS_SUCCESS)continue;
  ++user_supported;
  LT(gemm.getDefaultValueForDeviceUserArguments(user.data()));
  HIP(hipMemcpy(user_gpu.p,user.data(),sizeof(user[0])*groups,hipMemcpyHostToDevice));
  if(!execute||user_supported>8)continue;
  LT(gemm.run(user_gpu.p,0));HIP(hipDeviceSynchronize());
  std::vector<float>got(size_t(groups)*N*M);HIP(hipMemcpy(got.data(),D.p,d_bytes,hipMemcpyDeviceToHost));
  double se=0,ss=0,error=0;
  for(int g=0;g<groups;++g)for(int row:std::vector<int>{0,M/3,M-1})for(int token:std::vector<int>{0,N/2,N-1}){
   double expected=0;
   for(int col=0;col<K;++col)expected+=double(sample((size_t(g)*M+row)*K+col,1))*sample((size_t(g)*N+token)*K+col,2);
   double actual=got[(size_t(g)*N+token)*M+row],delta=actual-expected;
   if(!std::isfinite(actual))throw std::runtime_error("nonfinite grouped output");
   se+=delta*delta;ss+=expected*expected;error=std::max(error,std::abs(delta));
  }
  if(se/std::max(ss,1e-30)>1e-8)throw std::runtime_error("grouped numerical error");
  for(int warm=0;warm<3;++warm)LT(gemm.run(user_gpu.p,0));HIP(hipDeviceSynchronize());
  std::vector<float>times;
  for(int repeat=0;repeat<11;++repeat){hipEvent_t start,end;HIP(hipEventCreate(&start));HIP(hipEventCreate(&end));HIP(hipEventRecord(start,0));LT(gemm.run(user_gpu.p,0));HIP(hipEventRecord(end,0));HIP(hipEventSynchronize(end));float ms=0;HIP(hipEventElapsedTime(&ms,start,end));times.push_back(ms);HIP(hipEventDestroy(start));HIP(hipEventDestroy(end));}
  std::sort(times.begin(),times.end());
  if(times[5]<best_ms){best_ms=times[5];best_id=hipblaslt_ext::getIndexFromAlgo(heuristic.algo);max_abs=error;nmse=se/std::max(ss,1e-30);best_workspace=required;}
 }
 if(comma)std::printf(",");comma=true;
 std::printf("{\"m\":%d,\"k\":%d,\"query_status\":%d,\"enumerated_algorithms\":%zu,\"shape_supported\":%d,\"device_userargs_initialized\":%d,\"workspace_cap_bytes\":%zu,\"matrix_bytes\":%zu",M,K,int(query),algos.size(),supported,user_supported,cap,a_bytes+b_bytes+d_bytes);
 std::printf(",\"bf16_output_query_status\":%d,\"bf16_output_enumerated_algorithms\":%zu",int(bf16_output_query),bf16_output_algos.size());
 if(best_id>=0)std::printf(",\"best_ms\":%.9f,\"best_algorithm\":%d,\"best_workspace\":%zu,\"sampled_nmse\":%.9g,\"max_abs\":%.9g",best_ms,best_id,best_workspace,nmse,max_abs);
 std::printf("}");std::fflush(stdout);
 }
 std::printf("],\"scope\":\"BF16 grouped GEMM only; no dequantization, route gather/scatter, model or TPS claim\"}\n");
 LT(hipblasLtDestroy(handle));return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
