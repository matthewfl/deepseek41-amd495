// Integer matrix-engine compute reference only; no model quantization change.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>
#define H(x) do{auto e=(x);if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}while(0)
#define B(x) do{auto e=(x);if(e!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("BLAS status "+std::to_string(int(e)));}while(0)
struct Buffer{void*p=nullptr;explicit Buffer(size_t n){H(hipMalloc(&p,n));}~Buffer(){if(p)hipFree(p);}};
static double window(hipStream_t stream,const std::function<void()>&fn,double &total){
 hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));fn();H(hipStreamSynchronize(stream));
 H(hipEventRecord(a,stream));fn();H(hipEventRecord(b,stream));H(hipEventSynchronize(b));float estimate;H(hipEventElapsedTime(&estimate,a,b));
 int iterations=std::max(1,int(std::ceil(250./std::max(double(estimate),.001))));
 H(hipEventRecord(a,stream));for(int i=0;i<iterations;++i)fn();H(hipEventRecord(b,stream));H(hipEventSynchronize(b));float elapsed;H(hipEventElapsedTime(&elapsed,a,b));
 total+=elapsed;H(hipEventDestroy(a));H(hipEventDestroy(b));return elapsed/iterations;
}
static double once(hipStream_t stream,const std::function<void()>&fn){double elapsed=0;hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));fn();H(hipStreamSynchronize(stream));H(hipEventRecord(a,stream));fn();H(hipEventRecord(b,stream));H(hipEventSynchronize(b));float ms;H(hipEventElapsedTime(&ms,a,b));H(hipEventDestroy(a));H(hipEventDestroy(b));return ms;}
static double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
static std::vector<int32_t> verify(const char*name,const std::function<void()>&fn,hipStream_t stream,void*output,
 const std::vector<int8_t>&a,const std::vector<int8_t>&b,int m,int n,int k){
 fn();H(hipStreamSynchronize(stream));std::vector<int32_t> c(size_t(m)*n);H(hipMemcpy(c.data(),output,c.size()*4,hipMemcpyDeviceToHost));
 int64_t total=0,expected_total=0;std::vector<int64_t> sums_a(k),sums_b(k);
 for(int row=0;row<m;++row)for(int z=0;z<k;++z)sums_a[z]+=a[size_t(row)*k+z];
 for(int col=0;col<n;++col)for(int z=0;z<k;++z)sums_b[z]+=b[size_t(col)*k+z];
 for(int z=0;z<k;++z)expected_total+=sums_a[z]*sums_b[z];
 for(auto value:c){assert(std::abs(int64_t(value))<=int64_t(9)*k);total+=value;}assert(total==expected_total);
 for(int sample=0;sample<64;++sample){int row=(sample*7919+17)%m,col=(sample*131+7)%n;int64_t ref=0;
  for(int z=0;z<k;++z)ref+=int(a[size_t(row)*k+z])*int(b[size_t(col)*k+z]);assert(c[size_t(col)*m+row]==ref);}
 printf("CHECK library=%s M=%d N=%d K=%d exact_samples=64 full_bound=1 exact_full_checksum=1 checksum=%lld\n",name,m,n,k,(long long)total);fflush(stdout);return c;
}
int main()try{
 hipStream_t stream;H(hipStreamCreate(&stream));hipblasHandle_t blas;B(hipblasCreate(&blas));B(hipblasSetStream(blas,stream));hipblasLtHandle_t lt;B(hipblasLtCreate(&lt));
 for(auto shape:std::vector<std::vector<int>>{{2048,2048,2048},{4096,4096,4096},{2304,256,5120}}){
  const int m=shape[0],n=shape[1],k=shape[2];uint32_t state=19671+m+n+k;
  auto value=[&]{state^=state<<13;state^=state>>17;state^=state<<5;return int8_t(int(state%7)-3);};
  std::vector<int8_t>a(size_t(m)*k),b(size_t(n)*k);for(auto &x:a)x=value();for(auto &x:b)x=value();
  Buffer ad(a.size()),bd(b.size()),cd(size_t(m)*n*4);H(hipMemcpy(ad.p,a.data(),a.size(),hipMemcpyHostToDevice));H(hipMemcpy(bd.p,b.data(),b.size(),hipMemcpyHostToDevice));
  const int32_t alpha=1,beta=0;
  auto ordinary=[&]{B(hipblasGemmEx(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,m,n,k,&alpha,ad.p,HIP_R_8I,k,bd.p,HIP_R_8I,k,&beta,cd.p,HIP_R_32I,m,HIPBLAS_COMPUTE_32I,HIPBLAS_GEMM_DEFAULT));};
  auto reference=verify("rocblas",ordinary,stream,cd.p,a,b,m,n,k);
  hipblasLtMatmulDesc_t desc;hipblasLtMatrixLayout_t la,lb,lc;hipblasLtMatmulPreference_t pref;
  B(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32I,HIP_R_32I));hipblasOperation_t trans=HIPBLAS_OP_T;
  B(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
  B(hipblasLtMatrixLayoutCreate(&la,HIP_R_8I,k,m,k));B(hipblasLtMatrixLayoutCreate(&lb,HIP_R_8I,k,n,k));B(hipblasLtMatrixLayoutCreate(&lc,HIP_R_32I,m,n,m));
  B(hipblasLtMatmulPreferenceCreate(&pref));const size_t cap=64u<<20;B(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));
  hipblasLtMatmulHeuristicResult_t algorithms[16];int count=0;auto status=hipblasLtMatmulAlgoGetHeuristic(lt,desc,la,lb,lc,lc,pref,16,algorithms,&count);
  size_t workspace_size=1;for(int i=0;i<count;++i)if(algorithms[i].state==HIPBLAS_STATUS_SUCCESS)workspace_size=std::max(workspace_size,algorithms[i].workspaceSize);Buffer workspace(workspace_size);
  auto alternative=[&](int i){B(hipblasLtMatmul(lt,desc,&alpha,ad.p,la,bd.p,lb,&beta,cd.p,lc,cd.p,lc,&algorithms[i].algo,workspace.p,algorithms[i].workspaceSize,stream));};
  int best=-1;double best_ms=INFINITY;
  if(status==HIPBLAS_STATUS_SUCCESS)for(int i=0;i<count;++i){if(algorithms[i].state!=HIPBLAS_STATUS_SUCCESS)continue;try{double ms=once(stream,[&]{alternative(i);});if(ms<best_ms){best=i;best_ms=ms;}}catch(const std::exception&e){printf("LT_CANDIDATE_FAILED index=%d %s\n",i,e.what());}}
  if(best>=0){auto got=verify("hipblasLt",[&]{alternative(best);},stream,cd.p,a,b,m,n,k);assert(reference==got);}
  // Exact whole-output changed-input test, without any integer overflow.
  for(auto &x:b)x=-x;H(hipMemcpy(bd.p,b.data(),b.size(),hipMemcpyHostToDevice));ordinary();H(hipStreamSynchronize(stream));std::vector<int32_t> changed(reference.size());H(hipMemcpy(changed.data(),cd.p,changed.size()*4,hipMemcpyDeviceToHost));
  for(size_t i=0;i<changed.size();++i)assert(changed[i]==-reference[i]);for(auto &x:b)x=-x;H(hipMemcpy(bd.p,b.data(),b.size(),hipMemcpyHostToDevice));
  std::vector<double> br,bl;double tr=0,tl=0;
  for(int pass=0;pass<8&&(pass<3||tr<600||(best>=0&&tl<600));++pass){if(pass%2&&best>=0){bl.push_back(window(stream,[&]{alternative(best);},tl));br.push_back(window(stream,ordinary,tr));}
   else{br.push_back(window(stream,ordinary,tr));if(best>=0)bl.push_back(window(stream,[&]{alternative(best);},tl));}}
  assert(tr>=500&&(best<0||tl>=500));double ops=2.*m*n*k;
  printf("INT8_REFERENCE M=%d N=%d K=%d operations=%.0f input=I8 output=I32 accumulation=I32 rocblas_ms=%.9g rocblas_TOPS=%.9g rocblas_sustained_ms=%.9g lt_ms=%.9g lt_TOPS=%.9g lt_sustained_ms=%.9g lt_algo=%d lt_candidates=%d exact_cross_library=%d exact_changed_input_full=1 overflow_bound=%d\n",m,n,k,ops,median(br),ops/(median(br)*1e9),tr,best>=0?median(bl):0.,best>=0?ops/(median(bl)*1e9):0.,tl,best,count,best>=0,9*k);fflush(stdout);
  B(hipblasLtMatmulPreferenceDestroy(pref));B(hipblasLtMatrixLayoutDestroy(la));B(hipblasLtMatrixLayoutDestroy(lb));B(hipblasLtMatrixLayoutDestroy(lc));B(hipblasLtMatmulDescDestroy(desc));
 }
 B(hipblasLtDestroy(lt));B(hipblasDestroy(blas));H(hipStreamDestroy(stream));return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
