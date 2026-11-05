// Random-data dense-prefill library screen. No production dispatch/admission.
// Exact existing conversion functions and BF16 result boundary; not a quality
// qualification. All allocations and library selection are outside timing.
#include "ggml-cuda/convert.cuh"
#include <hipblaslt/hipblaslt.h>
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
 const int iterations=std::max(1,int(std::ceil(250./std::max(double(estimate),.001))));
 HIP(hipEventRecord(a,stream));for(int i=0;i<iterations;++i)fn();HIP(hipEventRecord(b,stream));HIP(hipEventSynchronize(b));
 float elapsed;HIP(hipEventElapsedTime(&elapsed,a,b));total_ms+=elapsed;
 HIP(hipEventDestroy(a));HIP(hipEventDestroy(b));return elapsed/iterations;
}
int main(int argc,char **argv)try {
 if(argc!=3){std::fprintf(stderr,"usage: %s q_b|out_b|out_a 512|2048|4096\n",argv[0]);return 2;}
 const bool roofline=std::getenv("DS41_BF16_ROOFLINE")!=nullptr;
 const std::string role=argv[1];const int n=std::stoi(argv[2]);
 if(n!=256&&n!=512&&n!=2048&&n!=4096&&n!=8192)throw std::runtime_error("unsupported N");
 const int k=role=="square"?n:role=="ffn_gu"?5120:role=="ffn_down"?2304:role=="q_b"?1280:role=="out_b"?8192:4096;
 const int m=role=="square"?n:role=="ffn_gu"?2304:role=="ffn_down"?5120:role=="q_b"?32768:role=="out_b"?5120:1024;
 const int groups=role=="out_a"?8:1;
 if(role!="q_b"&&role!="out_b"&&role!="out_a"&&role!="square"&&role!="ffn_gu"&&role!="ffn_down")throw std::runtime_error("unsupported role");
 hipStream_t stream;HIP(hipStreamCreate(&stream));hipblasHandle_t blas;BLAS(hipblasCreate(&blas));BLAS(hipblasSetStream(blas,stream));
 hipblasLtHandle_t lt;BLAS(hipblasLtCreate(&lt));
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
 const float alpha=1,beta=0;
 auto convert=[&](int g){
  const float *src=static_cast<const float*>(x.p)+size_t(g)*k;
  if(groups>1){HIP(hipMemcpy2DAsync(packed.p,size_t(k)*4,src,size_t(k)*groups*4,size_t(k)*4,n,hipMemcpyDeviceToDevice,stream));src=static_cast<float*>(packed.p);}
  to_weight(static_cast<char*>(qw.p)+size_t(g)*quant_bytes/groups,static_cast<nv_bfloat16*>(bw.p)+size_t(g)*k*m,size_t(k)*m,stream);
  to_x(src,static_cast<nv_bfloat16*>(bx.p)+size_t(g)*k*n,size_t(k)*n,stream);
 };
 auto ordinary=[&](int g){BLAS(hipblasGemmEx(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,m,n,k,
  &alpha,static_cast<uint16_t*>(bw.p)+size_t(g)*k*m,HIPBLAS_R_16B,k,
  static_cast<uint16_t*>(bx.p)+size_t(g)*k*n,HIPBLAS_R_16B,k,&beta,
  static_cast<uint16_t*>(by.p)+size_t(g)*m*n,HIPBLAS_R_16B,m,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
 auto restore=[&](int g){to_output(static_cast<uint16_t*>(by.p)+size_t(g)*m*n,static_cast<float*>(y.p)+size_t(g)*m*n,size_t(m)*n,stream);};
 for(int g=0;g<groups;++g)convert(g);
 hipblasLtMatmulDesc_t desc;hipblasLtMatrixLayout_t a,b,c;hipblasLtMatmulPreference_t pref;
 BLAS(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));hipblasOperation_t trans=HIPBLAS_OP_T;
 BLAS(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
 BLAS(hipblasLtMatrixLayoutCreate(&a,HIP_R_16BF,k,m,k));BLAS(hipblasLtMatrixLayoutCreate(&b,HIP_R_16BF,k,n,k));BLAS(hipblasLtMatrixLayoutCreate(&c,HIP_R_16BF,m,n,m));
 BLAS(hipblasLtMatmulPreferenceCreate(&pref));const size_t workspace_cap=256u<<20;
 BLAS(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_cap,sizeof(workspace_cap)));
 hipblasLtMatmulHeuristicResult_t candidates[16];int count=0;
 auto status=hipblasLtMatmulAlgoGetHeuristic(lt,desc,a,b,c,c,pref,16,candidates,&count);
 if(status!=HIPBLAS_STATUS_SUCCESS||!count){std::printf("UNSUPPORTED role=%s N=%d status=%d candidates=%d\n",role.c_str(),n,int(status),count);return 3;}
 size_t workspace_bytes=1;for(int i=0;i<count;++i)if(candidates[i].state==HIPBLAS_STATUS_SUCCESS)workspace_bytes=std::max(workspace_bytes,candidates[i].workspaceSize);
 Buffer workspace(workspace_bytes);
 auto alternative=[&](int i,int g){BLAS(hipblasLtMatmul(lt,desc,&alpha,static_cast<uint16_t*>(bw.p)+size_t(g)*k*m,a,
  static_cast<uint16_t*>(bx.p)+size_t(g)*k*n,b,&beta,static_cast<uint16_t*>(by.p)+size_t(g)*m*n,c,
  static_cast<uint16_t*>(by.p)+size_t(g)*m*n,c,&candidates[i].algo,workspace.p,candidates[i].workspaceSize,stream));};
 int best=-1;double best_ms=INFINITY;
 for(int i=0;i<count;++i){if(candidates[i].state!=HIPBLAS_STATUS_SUCCESS)continue;
  try{double ms=timed(stream,[&]{alternative(i,0);},3);std::printf("CANDIDATE role=%s N=%d index=%d gemm_ms=%.6f workspace=%zu\n",role.c_str(),n,i,ms,candidates[i].workspaceSize);if(ms<best_ms){best=i;best_ms=ms;}}
  catch(const std::exception&e){std::printf("CANDIDATE_FAILED index=%d reason=%s\n",i,e.what());}}
 if(best<0)throw std::runtime_error("all Lt candidates failed");
 auto gemm_ordinary=[&]{for(int g=0;g<groups;++g)ordinary(g);};
 auto gemm_lt=[&]{for(int g=0;g<groups;++g)alternative(best,g);};
 auto whole_ordinary=[&]{for(int g=0;g<groups;++g){convert(g);ordinary(g);restore(g);}};
 auto whole_lt=[&]{for(int g=0;g<groups;++g){convert(g);alternative(best,g);restore(g);}};
 // Alternating order across passes reduces simple thermal/order bias. Median
 // events include exactly the same conversions/copies in both whole paths.
 std::vector<double> gr,gl,wr,wl;
 double total_rocblas_ms=0,total_lt_ms=0;
 if(roofline){
  for(int pass=0;pass<8 && (pass<3 || total_rocblas_ms<600 || total_lt_ms<600);++pass){
   if(pass%2){gl.push_back(sustained(stream,gemm_lt,total_lt_ms));gr.push_back(sustained(stream,gemm_ordinary,total_rocblas_ms));}
   else{gr.push_back(sustained(stream,gemm_ordinary,total_rocblas_ms));gl.push_back(sustained(stream,gemm_lt,total_lt_ms));}
  }
  if(total_rocblas_ms<500 || total_lt_ms<500)throw std::runtime_error("insufficient sustained duration");
 }else for(int pass=0;pass<4;++pass){if(pass%2){gl.push_back(timed(stream,gemm_lt,5));gr.push_back(timed(stream,gemm_ordinary,5));wl.push_back(timed(stream,whole_lt,5));wr.push_back(timed(stream,whole_ordinary,5));}
  else{gr.push_back(timed(stream,gemm_ordinary,5));gl.push_back(timed(stream,gemm_lt,5));wr.push_back(timed(stream,whole_ordinary,5));wl.push_back(timed(stream,whole_lt,5));}}
 auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return v.size()%2?v[v.size()/2]:(v[v.size()/2-1]+v[v.size()/2])/2;};
 whole_ordinary();HIP(hipStreamSynchronize(stream));std::vector<float> reference(ny),candidate(ny);
 HIP(hipMemcpy(reference.data(),y.p,ny*4,hipMemcpyDeviceToHost));whole_lt();HIP(hipStreamSynchronize(stream));HIP(hipMemcpy(candidate.data(),y.p,ny*4,hipMemcpyDeviceToHost));
 double error=0,energy=0,maxabs=0;size_t different=0;
 for(size_t i=0;i<ny;++i){if(!std::isfinite(reference[i])||!std::isfinite(candidate[i]))throw std::runtime_error("nonfinite output");double delta=double(reference[i])-candidate[i];error+=delta*delta;energy+=double(reference[i])*reference[i];maxabs=std::max(maxabs,std::abs(delta));different+=reference[i]!=candidate[i];}
 // FP64 samples use exactly the converted BF16 operands, not original F32.
 std::vector<uint16_t> w_bf16(nw),x_bf16(nx);HIP(hipMemcpy(w_bf16.data(),bw.p,nw*2,hipMemcpyDeviceToHost));HIP(hipMemcpy(x_bf16.data(),bx.p,nx*2,hipMemcpyDeviceToHost));
 double ref_error=0,lt_error=0,fp64_energy=0;
 for(int g=0;g<groups;++g)for(int sample=0;sample<16;++sample){int row=(sample*7919+17)%m,col=(sample*131+7)%n;double exact=0;
  for(int j=0;j<k;++j)exact+=double(bf16(w_bf16[(size_t(g)*m+row)*k+j]))*bf16(x_bf16[(size_t(g)*n+col)*k+j]);
  size_t index=(size_t(g)*n+col)*m+row;ref_error+=std::pow(reference[index]-exact,2);lt_error+=std::pow(candidate[index]-exact,2);fp64_energy+=exact*exact;}
 if(!roofline)std::printf("RESULT role=%s M=%d N=%d K=%d groups=%d algo_index=%d candidates=%d workspace=%zu explicit_allocations_in_timing=0 input=BF16 accum=F32 output=BF16_then_F32 gemm_rocblas_ms=%.6f gemm_lt_ms=%.6f gemm_speedup=%.4f whole_rocblas_ms=%.6f whole_lt_ms=%.6f whole_speedup=%.4f differing=%zu elements=%zu full_NMSE=%.12g maxabs=%.12g fp64_reference_NMSE=%.12g fp64_lt_NMSE=%.12g\n",
  role.c_str(),m,n,k,groups,best,count,candidates[best].workspaceSize,median(gr),median(gl),median(gr)/median(gl),median(wr),median(wl),median(wr)/median(wl),different,ny,error/std::max(energy,1e-300),maxabs,ref_error/std::max(fp64_energy,1e-300),lt_error/std::max(fp64_energy,1e-300));
 if(roofline){const double ops=2.*m*n*k*groups;
  std::printf("ROOFLINE role=%s M=%d N=%d K=%d groups=%d operations=%.0f input=BF16 accum=F32 output=BF16 rocblas_ms=%.9g lt_ms=%.9g rocblas_TFLOPs=%.9g lt_TFLOPs=%.9g sustained_rocblas_ms=%.9g sustained_lt_ms=%.9g windows=%zu algo_index=%d heuristic_count=%d fp64_reference_NMSE=%.12g fp64_lt_NMSE=%.12g full_NMSE=%.12g finite=1\n",
    role.c_str(),m,n,k,groups,ops,median(gr),median(gl),ops/(median(gr)*1e9),ops/(median(gl)*1e9),total_rocblas_ms,total_lt_ms,gr.size(),best,count,ref_error/std::max(fp64_energy,1e-300),lt_error/std::max(fp64_energy,1e-300),error/std::max(energy,1e-300));fflush(stdout);}
 BLAS(hipblasLtMatmulPreferenceDestroy(pref));BLAS(hipblasLtMatrixLayoutDestroy(a));BLAS(hipblasLtMatrixLayoutDestroy(b));BLAS(hipblasLtMatrixLayoutDestroy(c));BLAS(hipblasLtMatmulDescDestroy(desc));BLAS(hipblasLtDestroy(lt));BLAS(hipblasDestroy(blas));HIP(hipStreamSynchronize(stream));HIP(hipStreamDestroy(stream));return 0;
}catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
