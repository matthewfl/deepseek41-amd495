// Standalone exact-shape library comparison. No model, server or runtime policy.
// Build: hipcc -O2 -std=c++17 --offload-arch=gfx1151 tools/probe_bf16_gemm.cpp -lhipblas -lhipblaslt -o /tmp/ds41-bf16-gemm
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <hipblas/hipblas-version.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iomanip>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using BF16=hip_bfloat16;
static void hip(hipError_t s){if(s!=hipSuccess)throw std::runtime_error(hipGetErrorString(s));}
static void blas(hipblasStatus_t s){if(s!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("BLAS status "+std::to_string(int(s)));}
struct Buffer {
 void *p=nullptr;size_t n=0;
 explicit Buffer(size_t bytes=0):n(bytes){if(n)hip(hipMalloc(&p,n));}
 ~Buffer(){if(p)(void)hipFree(p);} Buffer(const Buffer&)=delete;
 void reset(){if(p){hip(hipFree(p));p=nullptr;n=0;}}
};
struct Shape {
 const char *name;int m,n,k,batches;bool interleaved;
 size_t a_count()const{return size_t(m)*k*batches;}
 size_t b_count()const{return size_t(k)*n*batches;}
 size_t c_count()const{return size_t(m)*n*batches;}
 int ldb()const{return k*(interleaved?batches:1);}
 int64_t sa()const{return int64_t(m)*k;}
 int64_t sb()const{return interleaved?k:int64_t(k)*n;}
 int64_t sc()const{return int64_t(m)*n;}
 size_t ai(int batch,int row,int inner)const{return size_t(batch)*sa()+size_t(row)*k+inner;}
 size_t bi(int batch,int col,int inner)const{return size_t(batch)*sb()+size_t(col)*ldb()+inner;}
};
static const Shape shapes[]={{"output_b",5120,4096,8192,1,false},
 {"q_b",32768,4096,1280,1,false},{"output_a_grouped",1024,4096,4096,8,true}};
struct Compare {float error=0,signal=0;unsigned nonfinite=0,max_abs_bits=0;unsigned long long different=0;};
__global__ void compare_outputs(const BF16 *a,const BF16 *b,size_t n,Compare *out){
 float error=0,signal=0,max_abs=0;unsigned bad=0;unsigned long long different=0;
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){
  float x=float(a[i]),y=float(b[i]);if(!isfinite(x)||!isfinite(y)){++bad;continue;}
  float d=x-y;error+=d*d;signal+=y*y;max_abs=fmaxf(max_abs,fabsf(d));different+=d!=0;
 }
 atomicAdd(&out->error,error);atomicAdd(&out->signal,signal);atomicAdd(&out->nonfinite,bad);
 atomicMax(&out->max_abs_bits,__float_as_uint(max_abs));atomicAdd(&out->different,different);
}
__global__ void bf16_to_f32(const BF16 *src,float *dst,size_t n){
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)dst[i]=float(src[i]);
}
struct Golden {size_t index;float value;};
static std::vector<Golden> golden(const Shape&s,const std::vector<BF16>&a,const std::vector<BF16>&b){
 std::vector<Golden> out;std::mt19937 rng(20261115);
 for(int batch=0;batch<s.batches;++batch)for(int i=0;i<64;++i){
  int row=i==0?0:i==1?s.m-1:int(rng()%s.m),col=i==0?0:i==1?s.n-1:int(rng()%s.n);
  double sum=0;for(int k=0;k<s.k;++k)sum+=double(float(a[s.ai(batch,row,k)]))*float(b[s.bi(batch,col,k)]);
  out.push_back({size_t(batch)*s.sc()+size_t(col)*s.m+row,float(BF16(float(sum)))});
 }return out;
}
static float validate_golden(const Buffer&c,const std::vector<Golden>&g){
 float max_abs=0;
 for(const auto &e:g){BF16 result;hip(hipMemcpy(&result,static_cast<const BF16*>(c.p)+e.index,sizeof(result),hipMemcpyDeviceToHost));
  float x=float(result),d=std::abs(x-e.value);max_abs=std::max(max_abs,d);
  // BF16-rounded F64 oracle; allow two BF16 rounding steps for F32 reduction order.
  if(!std::isfinite(x)||d>std::max(2e-5f,std::abs(e.value)*0.016f))throw std::runtime_error("CPU golden mismatch at "+std::to_string(e.index));
 }return max_abs;
}
static Compare compare(const Buffer&c,const Buffer&reference,Buffer&stats,size_t n,hipStream_t stream){
 hip(hipMemsetAsync(stats.p,0,sizeof(Compare),stream));
 compare_outputs<<<1024,256,0,stream>>>(static_cast<const BF16*>(c.p),static_cast<const BF16*>(reference.p),n,static_cast<Compare*>(stats.p));
 hip(hipGetLastError());Compare result;hip(hipMemcpyAsync(&result,stats.p,sizeof(result),hipMemcpyDeviceToHost,stream));hip(hipStreamSynchronize(stream));
 if(result.nonfinite || !(result.signal>0) || result.error/result.signal>1e-5f)throw std::runtime_error("full-output numerical validation failed");
 return result;
}
static double time_ms(const std::function<void()>&run,hipStream_t stream,int repeats){
 for(int i=0;i<2;++i)run();hip(hipStreamSynchronize(stream));
 hipEvent_t begin,end;hip(hipEventCreate(&begin));hip(hipEventCreate(&end));std::vector<float> ms;
 for(int i=0;i<repeats;++i){hip(hipEventRecord(begin,stream));run();hip(hipEventRecord(end,stream));hip(hipEventSynchronize(end));float t;hip(hipEventElapsedTime(&t,begin,end));ms.push_back(t);}
 hip(hipEventDestroy(begin));hip(hipEventDestroy(end));std::sort(ms.begin(),ms.end());return ms[ms.size()/2];
}
struct Libraries {
 hipblasHandle_t standard=nullptr;hipblasLtHandle_t lt=nullptr;hipStream_t stream=nullptr;
 Libraries(){hip(hipStreamCreate(&stream));blas(hipblasCreate(&standard));blas(hipblasSetStream(standard,stream));blas(hipblasLtCreate(&lt));}
 ~Libraries(){if(lt)hipblasLtDestroy(lt);if(standard)hipblasDestroy(standard);if(stream)(void)hipStreamDestroy(stream);}
};
struct LtDescriptors {
 hipblasLtMatmulDesc_t op=nullptr;hipblasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;hipblasLtMatmulPreference_t pref=nullptr;
 LtDescriptors(const Shape&s,uint64_t workspace){
  blas(hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F));hipblasOperation_t ta=HIPBLAS_OP_T;
  blas(hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
  blas(hipblasLtMatrixLayoutCreate(&a,HIP_R_16BF,s.k,s.m,s.k));
  blas(hipblasLtMatrixLayoutCreate(&b,HIP_R_16BF,s.k,s.n,s.ldb()));
  blas(hipblasLtMatrixLayoutCreate(&c,HIP_R_16BF,s.m,s.n,s.m));
  if(s.batches>1){
   auto batch=s.batches;int64_t strides[]={s.sa(),s.sb(),s.sc()};int i=0;
   for(auto layout:{a,b,c}){blas(hipblasLtMatrixLayoutSetAttribute(layout,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&batch,sizeof(batch)));
    blas(hipblasLtMatrixLayoutSetAttribute(layout,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&strides[i++],sizeof(int64_t)));}
  }
  blas(hipblasLtMatmulPreferenceCreate(&pref));
  blas(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)));
 }
 ~LtDescriptors(){if(pref)hipblasLtMatmulPreferenceDestroy(pref);if(a)hipblasLtMatrixLayoutDestroy(a);if(b)hipblasLtMatrixLayoutDestroy(b);if(c)hipblasLtMatrixLayoutDestroy(c);if(op)hipblasLtMatmulDescDestroy(op);}
};
// getAllAlgos is an enumeration, not a promise that any shape is supported.
// Check the exact descriptors and immutable 64 MiB workspace cap before launch.
static void scan_all(const Shape&s,Libraries&lib,LtDescriptors&desc,
                     Buffer&a,Buffer&b,Buffer&c,Buffer&reference,Buffer&workspace,
                     Buffer&stats,const std::vector<Golden>&oracle,
                     const std::function<void()>&baseline,int repeats,int budget_ms,
                     std::chrono::steady_clock::time_point started){
 using Clock=std::chrono::steady_clock;
 auto elapsed=[&]{return std::chrono::duration<double,std::milli>(Clock::now()-started).count();};
 const float alpha=1,beta=0;
 std::vector<hipblasLtMatmulHeuristicResult_t> all;
 blas(hipblaslt_ext::getAllAlgos(lib.lt,hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
      HIPBLAS_OP_T,HIPBLAS_OP_N,HIP_R_16BF,HIP_R_16BF,HIP_R_16BF,HIP_R_16BF,
      HIPBLAS_COMPUTE_32F,all));
 auto launch=[&](hipblasLtMatmulAlgo_t&algo){blas(hipblasLtMatmul(lib.lt,desc.op,&alpha,a.p,desc.a,b.p,desc.b,&beta,c.p,desc.c,c.p,desc.c,&algo,workspace.p,workspace.n,lib.stream));};
 hipEvent_t begin,end;hip(hipEventCreate(&begin));hip(hipEventCreate(&end));
 auto single=[&](const std::function<void()>&fn){hip(hipEventRecord(begin,lib.stream));fn();hip(hipEventRecord(end,lib.stream));hip(hipEventSynchronize(end));float ms;hip(hipEventElapsedTime(&ms,begin,end));return double(ms);};
 struct Result{hipblasLtMatmulAlgo_t algo;int index;size_t workspace;double ms,ratio;};
 std::vector<Result> results;size_t checked=0,supported=0,group_begin=0;
 double left=single(baseline);int bracket=0;
 auto close_group=[&]{double right=single(baseline);std::cout<<"{\"shape\":\""<<s.name<<"\",\"stage\":\"default_bracket\",\"bracket\":"<<bracket<<",\"before_ms\":"<<left<<",\"after_ms\":"<<right<<"}\n";
  for(size_t j=group_begin;j<results.size();++j){auto&r=results[j];r.ratio=r.ms/((left+right)*.5);std::cout<<"{\"shape\":\""<<s.name<<"\",\"stage\":\"coarse_unvalidated\",\"algorithm_index\":"<<r.index<<",\"workspace_bytes\":"<<r.workspace<<",\"gemm_ms\":"<<r.ms<<",\"bracket\":"<<bracket<<",\"normalized_speedup\":"<<1/r.ratio<<"}\n";}
  left=right;group_begin=results.size();++bracket;std::cout.flush();};
 const double scan_end=budget_ms*.55;
 for(auto &choice:all){if(elapsed()>=scan_end)break;++checked;size_t bytes=0;
  if(hipblaslt_ext::matmulIsAlgoSupported(lib.lt,desc.op,&alpha,desc.a,desc.b,&beta,desc.c,desc.c,choice.algo,bytes)!=HIPBLAS_STATUS_SUCCESS||bytes>workspace.n)continue;
  ++supported;double ms=single([&]{launch(choice.algo);});results.push_back({choice.algo,hipblaslt_ext::getIndexFromAlgo(choice.algo),bytes,ms,0});
  if(results.size()-group_begin==8)close_group();
 }
 if(group_begin<results.size())close_group();
 std::sort(results.begin(),results.end(),[](const auto&x,const auto&y){return x.ratio<y.ratio;});
 // Refine at most eight candidates, each with local ABBA baseline brackets.
 size_t refined=0,qualified=0;
 for(auto&r:results){if(refined==8||elapsed()>=budget_ms-750)break;
  double before=time_ms(baseline,lib.stream,1);
  double x=time_ms([&]{launch(r.algo);},lib.stream,std::min(repeats,3));
  double y=time_ms([&]{launch(r.algo);},lib.stream,std::min(repeats,3));
  double after=time_ms(baseline,lib.stream,1),ms=(x+y)*.5,speedup=(before+after)*.5/ms;
  ++refined;std::cout<<"{\"shape\":\""<<s.name<<"\",\"stage\":\"refine\",\"algorithm_index\":"<<r.index<<",\"gemm_ms\":"<<ms<<",\"before_default_ms\":"<<before<<",\"after_default_ms\":"<<after<<",\"local_speedup\":"<<speedup<<"}\n";
  if(speedup>1.10){launch(r.algo);hip(hipStreamSynchronize(lib.stream));auto gold=validate_golden(c,oracle);auto comparison=compare(c,reference,stats,s.c_count(),lib.stream);++qualified;
   std::cout<<"{\"shape\":\""<<s.name<<"\",\"stage\":\"promising_validated\",\"algorithm_index\":"<<r.index<<",\"local_speedup\":"<<speedup<<",\"nmse\":"<<comparison.error/comparison.signal<<",\"different_elements\":"<<comparison.different<<",\"cpu_golden_max_abs\":"<<gold<<"}\n";}
  std::cout.flush();
 }
 hip(hipEventDestroy(begin));hip(hipEventDestroy(end));
 std::cout<<"{\"shape\":\""<<s.name<<"\",\"stage\":\"scan_summary\",\"enumerated\":"<<all.size()<<",\"checked\":"<<checked<<",\"supported_within_workspace\":"<<supported<<",\"refined\":"<<refined<<",\"promising_validated\":"<<qualified<<",\"enumeration_complete\":"<<(checked==all.size()?"true":"false")<<",\"elapsed_ms\":"<<elapsed()<<",\"budget_ms\":"<<budget_ms<<"}\n";
}
static void run_shape(const Shape&s,int algorithms,int repeats,bool plan,bool scan,int budget_ms){
 const auto started=std::chrono::steady_clock::now();
 constexpr size_t workspace_bytes=64u<<20;
 const auto input_bytes=2*(s.a_count()+s.b_count()),output_bytes=2*s.c_count();
 std::cout<<std::defaultfloat<<std::setprecision(9)<<"{\"shape\":\""<<s.name<<"\",\"m\":"<<s.m<<",\"n\":"<<s.n<<",\"k\":"<<s.k
  <<",\"batch\":"<<s.batches<<",\"lda\":"<<s.k<<",\"ldb\":"<<s.ldb()<<",\"stride_a\":"<<s.sa()<<",\"stride_b\":"<<s.sb()
  <<",\"stride_c\":"<<s.sc()<<",\"gemm_device_bytes\":"<<input_bytes+2*output_bytes+workspace_bytes
  <<",\"conversion_device_bytes\":"<<input_bytes+3*output_bytes<<",\"host_input_bytes\":"<<input_bytes<<",\"scan_all_algorithms\":"<<(scan?"true":"false")<<",\"budget_ms\":"<<budget_ms<<",\"plan_only\":"<<(plan?"true":"false")<<"}\n";
 if(plan)return;
 Libraries lib;hipDeviceProp_t properties{};hip(hipGetDeviceProperties(&properties,0));
 int lt_version=0;blas(hipblasLtGetVersion(lib.lt,&lt_version));
 std::cout<<std::defaultfloat<<std::setprecision(9)<<"{\"device_arch\":\""<<properties.gcnArchName<<"\",\"hipblas_compile_version\":\""<<hipblasVersionMajor<<"."<<hipblasVersionMinor<<"."<<hipblasVersionPatch<<"\",\"hipblaslt_version\":"<<lt_version<<",\"input_output\":\"BF16\",\"accumulation\":\"F32\"}\n";
 Buffer a(2*s.a_count()),b(2*s.b_count()),reference(output_bytes),c(output_bytes),workspace(workspace_bytes),stats(sizeof(Compare));
 std::vector<BF16> ha(s.a_count()),hb(s.b_count());std::mt19937 rng(58111);std::uniform_real_distribution<float> random(-1,1);
 for(auto &v:ha)v=BF16(random(rng)/std::sqrt(float(s.k)));for(auto &v:hb)v=BF16(random(rng));
 const auto oracle=golden(s,ha,hb);
 hip(hipMemcpy(a.p,ha.data(),a.n,hipMemcpyHostToDevice));hip(hipMemcpy(b.p,hb.data(),b.n,hipMemcpyHostToDevice));
 const float alpha=1,beta=0;
 auto baseline=[&]{
  if(s.batches==1)blas(hipblasGemmEx(lib.standard,HIPBLAS_OP_T,HIPBLAS_OP_N,s.m,s.n,s.k,
   &alpha,a.p,HIP_R_16BF,s.k,b.p,HIP_R_16BF,s.ldb(),&beta,reference.p,HIP_R_16BF,s.m,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
  else blas(hipblasGemmStridedBatchedEx(lib.standard,HIPBLAS_OP_T,HIPBLAS_OP_N,s.m,s.n,s.k,
   &alpha,a.p,HIP_R_16BF,s.k,s.sa(),b.p,HIP_R_16BF,s.ldb(),s.sb(),&beta,reference.p,HIP_R_16BF,s.m,s.sc(),s.batches,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
 hip(hipMemset(reference.p,0xff,reference.n));baseline();hip(hipStreamSynchronize(lib.stream));
 const auto baseline_error=validate_golden(reference,oracle);const auto baseline_ms=time_ms(baseline,lib.stream,repeats);
 std::cout<<std::defaultfloat<<std::setprecision(9)<<"{\"shape\":\""<<s.name<<"\",\"library\":\"hipblas_default_rocblas\",\"gemm_ms\":"<<baseline_ms<<",\"cpu_golden_max_abs\":"<<baseline_error<<",\"samples\":"<<oracle.size()<<"}\n";
 LtDescriptors desc(s,workspace.n);
 if(scan){scan_all(s,lib,desc,a,b,c,reference,workspace,stats,oracle,baseline,repeats,budget_ms,started);return;}
 std::vector<hipblasLtMatmulHeuristicResult_t> choices(algorithms);int returned=0;
 const auto query=hipblasLtMatmulAlgoGetHeuristic(lib.lt,desc.op,desc.a,desc.b,desc.c,desc.c,desc.pref,algorithms,choices.data(),&returned);
 std::cout<<std::defaultfloat<<std::setprecision(9)<<"{\"shape\":\""<<s.name<<"\",\"heuristic_status\":"<<int(query)<<",\"heuristics\":"<<returned<<"}\n";
 for(int i=0;i<returned;++i){auto &choice=choices[i];if(choice.state!=HIPBLAS_STATUS_SUCCESS || choice.workspaceSize>workspace.n)continue;
  auto candidate=[&]{return hipblasLtMatmul(lib.lt,desc.op,&alpha,a.p,desc.a,b.p,desc.b,&beta,c.p,desc.c,c.p,desc.c,&choice.algo,workspace.p,workspace.n,lib.stream);};
  hip(hipMemset(c.p,0xff,c.n));auto status=candidate();if(status!=HIPBLAS_STATUS_SUCCESS){std::cout<<std::defaultfloat<<std::setprecision(9)<<"{\"shape\":\""<<s.name<<"\",\"heuristic\":"<<i<<",\"unsupported_status\":"<<int(status)<<"}\n";continue;}
  hip(hipStreamSynchronize(lib.stream));auto error=validate_golden(c,oracle);auto comparison=compare(c,reference,stats,s.c_count(),lib.stream);
  auto ms=time_ms([&]{blas(candidate());},lib.stream,repeats);
  std::cout<<std::defaultfloat<<std::setprecision(9)<<"{\"shape\":\""<<s.name<<"\",\"library\":\"hipblaslt\",\"heuristic\":"<<i<<",\"algorithm_index\":"<<hipblaslt_ext::getIndexFromAlgo(choice.algo)<<",\"workspace_bytes\":"<<choice.workspaceSize
   <<",\"gemm_ms\":"<<ms<<",\"speedup_vs_default\":"<<baseline_ms/ms<<",\"nmse\":"<<comparison.error/comparison.signal
   <<",\"different_elements\":"<<comparison.different<<",\"cpu_golden_max_abs\":"<<error<<"}\n";
 }
 const auto baseline_tail=time_ms(baseline,lib.stream,repeats);
 std::cout<<std::defaultfloat<<std::setprecision(9)<<"{\"shape\":\""<<s.name<<"\",\"library\":\"hipblas_default_recheck\",\"gemm_ms\":"<<baseline_tail<<",\"ratio_to_initial\":"<<baseline_tail/baseline_ms<<"}\n";
 // Separate output conversion, not silently included in one library's GEMM.
 // Recompute validated baseline into C, release reference/workspace, then allocate
 // full F32 output. No chunked surrogate/extrapolation of the real conversion.
 baseline();hip(hipMemcpyAsync(c.p,reference.p,c.n,hipMemcpyDeviceToDevice,lib.stream));hip(hipStreamSynchronize(lib.stream));reference.reset();workspace.reset();
 Buffer fp32(4*s.c_count());const auto conversion=time_ms([&]{bf16_to_f32<<<1024,256,0,lib.stream>>>(static_cast<const BF16*>(c.p),static_cast<float*>(fp32.p),s.c_count());hip(hipGetLastError());},lib.stream,repeats);
 for(const auto &e:oracle){float converted;hip(hipMemcpy(&converted,static_cast<float*>(fp32.p)+e.index,sizeof(converted),hipMemcpyDeviceToHost));
  BF16 original;hip(hipMemcpy(&original,static_cast<BF16*>(c.p)+e.index,sizeof(original),hipMemcpyDeviceToHost));
  if(converted!=float(original))throw std::runtime_error("output conversion mismatch");}
 std::cout<<std::defaultfloat<<std::setprecision(9)<<"{\"shape\":\""<<s.name<<"\",\"operation\":\"bf16_to_f32_output_conversion\",\"ms\":"<<conversion<<",\"epilogue\":\"none_alpha1_beta0\"}\n";
}
int main(int argc,char**argv){try{
 std::cout<<std::unitbuf;
 std::string selection="all";int algorithms=8,repeats=5,budget_ms=18000;bool plan=false,scan=false;
 for(int i=1;i<argc;++i){std::string arg=argv[i];if(arg=="--plan")plan=true;else if(arg=="--all-algos")scan=true;else if(arg=="--budget-ms"&&i+1<argc)budget_ms=std::stoi(argv[++i]);
  else if(arg=="--shape"&&i+1<argc)selection=argv[++i];else if(arg=="--algorithms"&&i+1<argc)algorithms=std::stoi(argv[++i]);
  else if(arg=="--repeats"&&i+1<argc)repeats=std::stoi(argv[++i]);else throw std::invalid_argument("usage: --plan --shape all|output_b|q_b|output_a_grouped --algorithms1..32 --repeats1..100 --all-algos --budget-ms2000..20000");}
 if(scan&&selection=="all")throw std::invalid_argument("--all-algos requires a single --shape");
 if(budget_ms<2000||budget_ms>20000)throw std::invalid_argument("budget must be2000..20000ms");
 if(algorithms<1||algorithms>32||repeats<1||repeats>100)throw std::invalid_argument("bounded algorithms/repeats exceeded");
 bool found=false;for(const auto &s:shapes)if(selection=="all"||selection==s.name){found=true;run_shape(s,algorithms,repeats,plan,scan,budget_ms);}if(!found)throw std::invalid_argument("unknown shape");
 return 0;
 }catch(const std::exception&e){std::cerr<<"ERROR "<<e.what()<<'\n';return 1;}}
