// Random-data dense-prefill library screen. No production dispatch/admission.
// Exact existing conversion functions and BF16 result boundary; not a quality
// qualification. All allocations and library selection are outside timing.
#include "ggml-cuda/convert.cuh"
extern "C" void launch_external_output_b(float*,const __hip_bfloat16*,const __hip_bfloat16*,hipStream_t);
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <chrono>
#include <set>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#define HIP(x) do{auto e=(x);if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}while(0)
#define BLAS(x) do{if((x)!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("BLAS call failed: " #x);}while(0)
struct Buffer {void *p=nullptr;explicit Buffer(size_t n){HIP(hipMalloc(&p,n));}~Buffer(){if(p)hipFree(p);}};
static float bf16(uint16_t bits){uint32_t raw=uint32_t(bits)<<16;float f;std::memcpy(&f,&raw,4);return f;}
static double timed(hipStream_t stream,const std::function<void()> &fn,int reps){
 hipEvent_t a,b;HIP(hipEventCreate(&a));HIP(hipEventCreate(&b));fn();HIP(hipStreamSynchronize(stream));
 std::vector<float> samples;
 for(int r=0;r<reps;++r){HIP(hipEventRecord(a,stream));fn();HIP(hipEventRecord(b,stream));HIP(hipEventSynchronize(b));float ms;HIP(hipEventElapsedTime(&ms,a,b));samples.push_back(ms);}
 HIP(hipEventDestroy(a));HIP(hipEventDestroy(b));std::sort(samples.begin(),samples.end());return samples[samples.size()/2];
}
static double sustained(hipStream_t stream,const std::function<void()> &fn,double &total_ms){
 hipEvent_t a,b;HIP(hipEventCreate(&a));HIP(hipEventCreate(&b));fn();HIP(hipStreamSynchronize(stream));
 HIP(hipEventRecord(a,stream));fn();HIP(hipEventRecord(b,stream));HIP(hipEventSynchronize(b));
 float estimate;HIP(hipEventElapsedTime(&estimate,a,b));
 const int iterations=std::max(1,int(std::ceil(600./std::max(double(estimate),.001))));
 HIP(hipEventRecord(a,stream));for(int i=0;i<iterations;++i)fn();HIP(hipEventRecord(b,stream));HIP(hipEventSynchronize(b));
 float elapsed;HIP(hipEventElapsedTime(&elapsed,a,b));total_ms+=elapsed;
 HIP(hipEventDestroy(a));HIP(hipEventDestroy(b));return elapsed/iterations;
}
int main(int argc,char **argv)try {
 if(argc==2&&std::string(argv[1])=="--list"){
  std::puts("role=q_a M=1280 K=5120 batch=1; role=q_b M=32768 K=1280 batch=1; role=out_b M=5120 K=8192 batch=1; role=shared_gu M=2304 K=5120 batch=1; role=shared_down M=5120 K=2304 batch=1; role=out_a M=1024 K=4096 batch=8; N=1024|4096|8192. Caller chooses bounded subset, not an automatic18-case sweep.");return 0;}
 if(argc!=3){std::fprintf(stderr,"usage: %s q_a|q_b|out_b|out_a|shared_gu|shared_down|square 1024|2048|4096|8192\n",argv[0]);return 2;}
 const bool roofline=true; // Winner and rocBLAS each receive >=600ms stable alternating windows.
 const std::string role=argv[1];const int n=std::stoi(argv[2]);
 if(n!=256&&n!=512&&n!=1024&&n!=2048&&n!=4096&&n!=8192)throw std::runtime_error("unsupported N");
 const int k=role=="square"?n:(role=="shared_gu"||role=="q_a")?5120:role=="shared_down"?2304:role=="q_b"?1280:role=="out_b"?8192:4096;
 const int m=role=="square"?n:role=="shared_gu"?2304:role=="shared_down"?5120:role=="q_a"?1280:role=="q_b"?32768:role=="out_b"?5120:1024;
 const int groups=role=="out_a"?8:1;
 if(role!="out_b"||n!=2048)throw std::runtime_error("Only fixed outputB2048 is authorized");
 if(role!="q_b"&&role!="out_b"&&role!="out_a"&&role!="square"&&role!="shared_gu"&&role!="shared_down"&&role!="q_a")throw std::runtime_error("unsupported role");
 hipStream_t stream;HIP(hipStreamCreate(&stream));hipblasHandle_t blas;BLAS(hipblasCreate(&blas));BLAS(hipblasSetStream(blas,stream));
 hipblasLtHandle_t lt;BLAS(hipblasLtCreate(&lt));
 const float alpha=1,beta=0;
 hipblasLtMatmulDesc_t desc;hipblasLtMatrixLayout_t a,b,c;hipblasLtMatmulPreference_t pref;
 BLAS(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));hipblasOperation_t trans=HIPBLAS_OP_T;
 BLAS(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
 BLAS(hipblasLtMatrixLayoutCreate(&a,HIP_R_16BF,k,m,k));BLAS(hipblasLtMatrixLayoutCreate(&b,HIP_R_16BF,k,n,k));BLAS(hipblasLtMatrixLayoutCreate(&c,HIP_R_16BF,m,n,m));
 int64_t stride_a=int64_t(k)*m,stride_b=int64_t(k)*n,stride_c=int64_t(m)*n;int batch=groups;
 for(auto layout:{a,b,c})BLAS(hipblasLtMatrixLayoutSetAttribute(layout,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&batch,sizeof(batch)));
 BLAS(hipblasLtMatrixLayoutSetAttribute(a,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride_a,sizeof(stride_a)));
 BLAS(hipblasLtMatrixLayoutSetAttribute(b,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride_b,sizeof(stride_b)));
 BLAS(hipblasLtMatrixLayoutSetAttribute(c,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride_c,sizeof(stride_c)));
 BLAS(hipblasLtMatmulPreferenceCreate(&pref));const size_t workspace_cap=256u<<20;
 BLAS(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_cap,sizeof(workspace_cap)));
 hipblasLtMatmulHeuristicResult_t legacy[16];int legacy_count=0;
 auto legacy_status=hipblasLtMatmulAlgoGetHeuristic(lt,desc,a,b,c,c,pref,16,legacy,&legacy_count);
 std::set<int> legacy_ids;for(int i=0;i<legacy_count;++i)if(legacy[i].state==HIPBLAS_STATUS_SUCCESS)legacy_ids.insert(hipblaslt_ext::getIndexFromAlgo(legacy[i].algo));
 std::vector<hipblasLtMatmulHeuristicResult_t> all,candidates;
 auto enum_status=hipblaslt_ext::getAllAlgos(lt,hipblaslt_ext::GemmType::HIPBLASLT_GEMM,HIPBLAS_OP_T,HIPBLAS_OP_N,HIP_R_16BF,HIP_R_16BF,HIP_R_16BF,HIP_R_16BF,HIPBLAS_COMPUTE_32F,all);
 if(enum_status!=HIPBLAS_STATUS_SUCCESS||all.empty())throw std::runtime_error("BF16-output ALL enumeration unavailable");
 size_t workspace_bytes=1;int unsupported=0,over_budget=0;
 for(auto candidate:all){size_t bytes=0;auto status=hipblaslt_ext::matmulIsAlgoSupported(lt,desc,&alpha,a,b,&beta,c,c,candidate.algo,bytes);
  int id=hipblaslt_ext::getIndexFromAlgo(candidate.algo);
  if(status!=HIPBLAS_STATUS_SUCCESS){unsupported++;std::printf("FILTER algo_id=%d support_status=%d\n",id,int(status));continue;}
  if(bytes>workspace_cap){over_budget++;std::printf("FILTER algo_id=%d workspace=%zu over_budget=1\n",id,bytes);continue;}
  if(std::getenv("DS41_LT_ONLY_ALGO_ID") && id!=std::stoi(std::getenv("DS41_LT_ONLY_ALGO_ID")))continue;
  candidate.workspaceSize=bytes;candidates.push_back(candidate);workspace_bytes=std::max(workspace_bytes,bytes);
 }
 const int count=int(candidates.size());if(!count)throw std::runtime_error("No supported within-budget BF16-output algorithms");
 int version=0;BLAS(hipblasLtGetVersion(lt,&version));
 std::printf("ENUM role=%s M=%d N=%d K=%d batch=%d TN=1 input=BF16 output=BF16 accum=F32 version=%d enum_status=%d all=%zu unsupported=%d over_budget=%d eligible=%d legacy_status=%d legacy_count=%d workspace_cap=%zu tuning_splitK=default tuning_wgm=default wavesCount_readonly=1\n",role.c_str(),m,n,k,groups,version,int(enum_status),all.size(),unsupported,over_budget,count,int(legacy_status),legacy_count,workspace_cap);
 if(std::getenv("DS41_LT_QUERY_ONLY")){
  std::printf("QUERY_ONLY payload_allocations=0 conversion_kernels=0 gpu_gemm_calls=0 eligible=%d\n",count);
  BLAS(hipblasLtMatmulPreferenceDestroy(pref));BLAS(hipblasLtMatrixLayoutDestroy(a));BLAS(hipblasLtMatrixLayoutDestroy(b));BLAS(hipblasLtMatrixLayoutDestroy(c));BLAS(hipblasLtMatmulDescDestroy(desc));BLAS(hipblasLtDestroy(lt));BLAS(hipblasDestroy(blas));HIP(hipStreamDestroy(stream));return 0;
 }
 const size_t nw=size_t(k)*m*groups,nx=size_t(k)*n*groups,ny=size_t(m)*n*groups;
 const size_t quant_bytes=ggml_row_size(GGML_TYPE_MXFP8,k)*m*groups;
 std::mt19937 rng(17421);std::uniform_real_distribution<float> random(-.1f,.1f);
 std::vector<float> host_weights(nw),host_x(nx);for(auto &v:host_weights)v=random(rng);for(auto &v:host_x)v=random(rng);
 std::vector<uint8_t> quant(quant_bytes);
 if(ggml_quantize_chunk(GGML_TYPE_MXFP8,host_weights.data(),quant.data(),0,size_t(m)*groups,k,nullptr)!=quant_bytes)throw std::runtime_error("MXFP8 quantization size");
 // Output-A input is token-major [K,groups,N], just as the production permute.
 // Other roles are [K,N]. Pack each group with the same 2D-copy semantics.
 Buffer qw(quant_bytes),x(nx*4),packed(size_t(k)*n*4),bw(nw*2),bx(nx*2),by(ny*2),y(ny*4);
 HIP(hipMemcpy(qw.p,quant.data(),quant_bytes,hipMemcpyHostToDevice));HIP(hipMemcpy(x.p,host_x.data(),nx*4,hipMemcpyHostToDevice));
 const auto to_weight=ggml_get_to_bf16_cuda(GGML_TYPE_MXFP8);
 const auto to_x=ggml_get_to_bf16_cuda(GGML_TYPE_F32);
 const auto to_output=ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
 if(!to_weight||!to_x||!to_output)throw std::runtime_error("missing existing conversions");
 auto convert=[&](int g){
  const float *src=static_cast<const float*>(x.p)+size_t(g)*k;
  if(groups>1){HIP(hipMemcpy2DAsync(packed.p,size_t(k)*4,src,size_t(k)*groups*4,size_t(k)*4,n,hipMemcpyDeviceToDevice,stream));src=static_cast<float*>(packed.p);}
  to_weight(static_cast<char*>(qw.p)+size_t(g)*quant_bytes/groups,static_cast<nv_bfloat16*>(bw.p)+size_t(g)*k*m,size_t(k)*m,stream);
  to_x(src,static_cast<nv_bfloat16*>(bx.p)+size_t(g)*k*n,size_t(k)*n,stream);
 };
 // Same TN strides and actual batchcount for BOTH libraries, not8 serialcalls vsonebatch.
 auto ordinary=[&](int){BLAS(hipblasGemmStridedBatchedEx(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,m,n,k,
  &alpha,bw.p,HIP_R_16BF,k,int64_t(k)*m,bx.p,HIP_R_16BF,k,int64_t(k)*n,&beta,
  by.p,HIP_R_16BF,m,int64_t(m)*n,groups,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
 auto restore=[&](int g){to_output(static_cast<uint16_t*>(by.p)+size_t(g)*m*n,static_cast<float*>(y.p)+size_t(g)*m*n,size_t(m)*n,stream);};
 for(int g=0;g<groups;++g)convert(g);
 Buffer workspace(workspace_bytes);
 Buffer external_storage((ny+128)*4);
 auto* external_result=static_cast<float*>(external_storage.p)+64;
 auto external_gemm=[&]{launch_external_output_b(external_result,static_cast<const __hip_bfloat16*>(bw.p),static_cast<const __hip_bfloat16*>(bx.p),stream);HIP(hipGetLastError());};
 auto external_adapter=[&]{external_gemm();to_x(external_result,static_cast<nv_bfloat16*>(by.p),ny,stream);};
 auto external_whole=[&]{for(int g=0;g<groups;++g)convert(g);external_adapter();for(int g=0;g<groups;++g)restore(g);};

 auto alternative=[&](int i,int g){BLAS(hipblasLtMatmul(lt,desc,&alpha,static_cast<uint16_t*>(bw.p),a,
  static_cast<uint16_t*>(bx.p),b,&beta,static_cast<uint16_t*>(by.p),c,
  static_cast<uint16_t*>(by.p),c,&candidates[i].algo,workspace.p,candidates[i].workspaceSize,stream));};
 // Every timed algorithm receives independent FP64 sampled validation first.
 // Exact frozen payload generator/converters, not original F32 operands.
 std::vector<uint16_t> screen_w(nw),screen_x(nx);
 HIP(hipStreamSynchronize(stream));
 HIP(hipMemcpy(screen_w.data(),bw.p,nw*2,hipMemcpyDeviceToHost));
 HIP(hipMemcpy(screen_x.data(),bx.p,nx*2,hipMemcpyDeviceToHost));
 std::vector<size_t> sample_indices;std::vector<double> sample_gold;
 for(int sample=0;sample<64;++sample){int row=(sample*7919+17)%m,col=(sample*131+7)%n;double gold=0;
  for(int j=0;j<k;++j)gold+=double(bf16(screen_w[size_t(row)*k+j]))*bf16(screen_x[size_t(col)*k+j]);
  sample_indices.push_back(size_t(col)*m+row);sample_gold.push_back(gold);
 }
 auto numerical_screen=[&](int index,int id){
  HIP(hipMemsetAsync(by.p,0xff,ny*2,stream));alternative(index,0);HIP(hipStreamSynchronize(stream));
  double error=0,energy=0,maxabs=0;std::vector<uint16_t> samples(64);
  for(int j=0;j<64;++j)HIP(hipMemcpy(&samples[j],static_cast<uint16_t*>(by.p)+sample_indices[j],2,hipMemcpyDeviceToHost));
  for(int j=0;j<64;++j){double v=bf16(samples[j]),gold=sample_gold[j];if(!std::isfinite(v))throw std::runtime_error("algorithm nonfinite/poison FP64 spot");
   double d=v-gold;error+=d*d;energy+=gold*gold;maxabs=std::max(maxabs,std::abs(d));}
  double nmse=error/std::max(energy,1e-300);
  std::printf("ALGO_NUMERIC role=%s algo_id=%d samples=64 FP64_NMSE=%.12g maxabs=%.12g finite=1 pass=%d\n",role.c_str(),id,nmse,maxabs,int(nmse<=1e-5));
  if(nmse>1e-5)throw std::runtime_error("algorithm sampled FP64 NMSE gate failed");
 };
 int best=-1;double best_ms=INFINITY;int timed_count=0;std::vector<std::pair<double,int>> ranking;
 const double screen_seconds=std::getenv("DS41_LT_SCREEN_SECONDS")?std::stod(std::getenv("DS41_LT_SCREEN_SECONDS")):30.;
 if(!(screen_seconds>0&&screen_seconds<=120))throw std::runtime_error("Screen seconds must be within(0,120]");
 const auto screen_start=std::chrono::steady_clock::now();
 for(int i=0;i<count;++i){
  if(std::chrono::duration<double>(std::chrono::steady_clock::now()-screen_start).count()>screen_seconds){std::printf("SCREEN incomplete=1 timed=%d eligible=%d reason=wall_budget\n",timed_count,count);break;}
  int id=hipblaslt_ext::getIndexFromAlgo(candidates[i].algo);
  const auto name=hipblaslt_ext::getKernelNameFromAlgo(lt,candidates[i].algo);
  const auto solution=hipblaslt_ext::getSolutionNameFromAlgo(lt,candidates[i].algo);
  try{numerical_screen(i,id);double ms=timed(stream,[&]{alternative(i,0);},3);timed_count++;
   std::printf("CANDIDATE role=%s N=%d index=%d algo_id=%d legacy16=%d gemm_ms=%.8f workspace=%zu wavesCount_metadata=%.6g kernel=%s solution=%s\n",role.c_str(),n,i,id,int(legacy_ids.count(id)),ms,candidates[i].workspaceSize,candidates[i].wavesCount,name.c_str(),solution.c_str());
   ranking.emplace_back(ms,i);if(ms<best_ms){best=i;best_ms=ms;}}
  catch(const std::exception&e){std::printf("CANDIDATE_FAILED index=%d algo_id=%d reason=%s\n",i,id,e.what());}
 }
 if(best<0)throw std::runtime_error("all Lt candidates failed");
 // All numerical gates happen BEFORE warmup and final timing.
 std::vector<float> pre_reference(ny),pre_candidate(ny);
 ordinary(0);restore(0);HIP(hipStreamSynchronize(stream));HIP(hipMemcpy(pre_reference.data(),y.p,ny*4,hipMemcpyDeviceToHost));
 auto check_arm=[&](bool ext){
  HIP(hipMemsetAsync(by.p,0xff,ny*2,stream));HIP(hipMemsetAsync(external_storage.p,0xff,(ny+128)*4,stream));
  if(ext)external_adapter();else alternative(best,0);restore(0);HIP(hipStreamSynchronize(stream));
  HIP(hipMemcpy(pre_candidate.data(),y.p,ny*4,hipMemcpyDeviceToHost));
  double err=0,energy=0,maxabs=0;for(size_t j=0;j<ny;++j){if(!std::isfinite(pre_candidate[j])||!std::isfinite(pre_reference[j]))throw std::runtime_error("nonfinite fulloutput");double d=double(pre_candidate[j])-pre_reference[j];err+=d*d;energy+=double(pre_reference[j])*pre_reference[j];maxabs=std::max(maxabs,std::abs(d));}
  double sample_err=0,sample_energy=0;for(size_t j=0;j<64;++j){double d=pre_candidate[sample_indices[j]]-sample_gold[j];sample_err+=d*d;sample_energy+=sample_gold[j]*sample_gold[j];}
  if(ext){uint32_t guards[128];HIP(hipMemcpy(guards,external_storage.p,256,hipMemcpyDeviceToHost));HIP(hipMemcpy(guards+64,external_result+ny,256,hipMemcpyDeviceToHost));for(auto v:guards)if(v!=0xffffffffu)throw std::runtime_error("external F32 guard overwritten");}
  double nmse=err/std::max(energy,1e-300),snmse=sample_err/std::max(sample_energy,1e-300);
  std::printf("FULL_CHECK external=%d words=%zu full_NMSE=%.12g maxabs=%.12g FP64_spots=64 FP64_NMSE=%.12g guards=pass\n",int(ext),ny,nmse,maxabs,snmse);std::fflush(stdout);
  if(nmse>1e-5||snmse>1e-5)throw std::runtime_error("fixed numerical gate failed");
 };
 double baseline_error=0,baseline_energy=0;for(size_t j=0;j<64;++j){double d=pre_reference[sample_indices[j]]-sample_gold[j];baseline_error+=d*d;baseline_energy+=sample_gold[j]*sample_gold[j];}if(baseline_error/std::max(baseline_energy,1e-300)>1e-5)throw std::runtime_error("baseline FP64 gate failed");
 check_arm(false);check_arm(true);
 std::puts("WARMUP_BEGIN seconds=30 arms=rocblas,Lt898,external all_cost=1");std::fflush(stdout);
 auto warm_start=std::chrono::steady_clock::now();
 auto whole_roc=[&]{convert(0);ordinary(0);restore(0);};auto whole_lt=[&]{convert(0);alternative(best,0);restore(0);};
 do{whole_roc();whole_lt();external_whole();HIP(hipStreamSynchronize(stream));}while(std::chrono::duration<double>(std::chrono::steady_clock::now()-warm_start).count()<30.);
 std::puts("WARMUP_END");std::fflush(stdout);
 std::vector<double> raw[3],complete[3];double raw_total[3]={},complete_total[3]={};
 std::function<void()> raw_fns[3]={[&]{ordinary(0);},[&]{alternative(best,0);},external_gemm};
 std::function<void()> all_fns[3]={whole_roc,whole_lt,external_whole};
 for(int pass=0;pass<3;++pass){for(int x=0;x<3;++x){int arm=(x+pass)%3;raw[arm].push_back(sustained(stream,raw_fns[arm],raw_total[arm]));}std::printf("RAW_WINDOW pass=%d roc_ms=%.9g lt_ms=%.9g external_ms=%.9g\n",pass,raw[0].back(),raw[1].back(),raw[2].back());std::fflush(stdout);}
 for(int pass=0;pass<6;++pass){for(int x=0;x<3;++x){int arm=(x+pass)%3;complete[arm].push_back(sustained(stream,all_fns[arm],complete_total[arm]));}std::printf("FINAL_ALL_WINDOW pass=%d roc_ms=%.9g lt_ms=%.9g external_ms=%.9g\n",pass,complete[0].back(),complete[1].back(),complete[2].back());std::fflush(stdout);}
 check_arm(false);check_arm(true);
 std::vector<uint16_t> after_w(nw),after_x(nx);HIP(hipMemcpy(after_w.data(),bw.p,nw*2,hipMemcpyDeviceToHost));HIP(hipMemcpy(after_x.data(),bx.p,nx*2,hipMemcpyDeviceToHost));if(after_w!=screen_w||after_x!=screen_x)throw std::runtime_error("BF16 input mutated");
 std::vector<uint8_t> final_quant(quant_bytes);std::vector<float> final_f32(nx);HIP(hipMemcpy(final_quant.data(),qw.p,quant_bytes,hipMemcpyDeviceToHost));HIP(hipMemcpy(final_f32.data(),x.p,nx*4,hipMemcpyDeviceToHost));if(final_quant!=quant||std::memcmp(final_f32.data(),host_x.data(),nx*4))throw std::runtime_error("original checkpoint or activation payload mutated");
 auto med=[](std::vector<double> v){std::sort(v.begin(),v.end());return v.size()%2?v[v.size()/2]:(v[v.size()/2-1]+v[v.size()/2])/2;};
 for(int arm=0;arm<3;++arm)std::printf("RESULT arm=%d raw_ms=%.9g all_ms=%.9g useful_TFps=%.9g raw_total_ms=%.9g all_total_ms=%.9g useful_GF=171.79869184 external_issued_GF=177.16740096 external_F32_scratch=%zu unchanged_BF16_operands=1\n",arm,med(raw[arm]),med(complete[arm]),171.79869184/med(raw[arm]),raw_total[arm],complete_total[arm],(ny+128)*4);
 std::fflush(stdout);
 BLAS(hipblasLtMatmulPreferenceDestroy(pref));BLAS(hipblasLtMatrixLayoutDestroy(a));BLAS(hipblasLtMatrixLayoutDestroy(b));BLAS(hipblasLtMatrixLayoutDestroy(c));BLAS(hipblasLtMatmulDescDestroy(desc));BLAS(hipblasLtDestroy(lt));BLAS(hipblasDestroy(blas));HIP(hipStreamSynchronize(stream));HIP(hipStreamDestroy(stream));return 0;
}catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
