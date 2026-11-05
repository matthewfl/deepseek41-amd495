// Actual GGML MXFP8 Q_B profile control. No model or algorithm override.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#define H(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));abort();}}while(0)
#define B(x) assert((x)==HIPBLAS_STATUS_SUCCESS)
static uint16_t bf(float f){uint32_t u;memcpy(&u,&f,4);u+=32767+((u>>16)&1);return u>>16;}
static float fp(uint16_t h){uint32_t u=uint32_t(h)<<16;float f;memcpy(&f,&u,4);return f;}
static void ptr(const char*n,void*p){hipPointerAttribute_t a{};H(hipPointerGetAttributes(&a,p));printf("POINTER %s=%p mod256=%zu mod4096=%zu memoryType=%d device=%d managed=%d\n",n,p,size_t(p)%256,size_t(p)%4096,int(a.type),a.device,a.isManaged);}
int main(int argc,char**argv){assert(argc==2&&!strcmp(argv[1],"--run"));setvbuf(stdout,nullptr,_IONBF,0);
 constexpr int K=1280,M=32768,N=2048;auto backend=ggml_backend_cuda_init(0);assert(backend);
 auto c=ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead_custom(8,false),nullptr,true});assert(c);
 auto*w=ggml_new_tensor_2d(c,GGML_TYPE_MXFP8,K,M);auto*x=ggml_new_tensor_2d(c,GGML_TYPE_F32,K,N);auto*y=ggml_mul_mat(c,w,x);ggml_set_output(y);
 auto*g=ggml_new_graph_custom(c,8,false);ggml_build_forward_expand(g,y);
 auto buffer=ggml_backend_alloc_ctx_tensors(c,backend);assert(buffer);
 std::vector<block_mxfp8> encoded(size_t(K)*M/QK_MXFP8);std::vector<float> input(size_t(K)*N),row(K),output(size_t(M)*N);uint32_t seed=713;
 auto next=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return float(int(seed%257)-128)/128;};
 for(int r=0;r<M;++r){for(auto&v:row)v=next()*.02f;quantize_row_mxfp8_ref(row.data(),encoded.data()+size_t(r)*K/QK_MXFP8,K);}for(auto&v:input)v=next()*.1f;
 ggml_backend_tensor_set(w,encoded.data(),0,encoded.size()*sizeof(block_mxfp8));ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
 ptr("encoded_weight",w->data);ptr("F32_input",x->data);ptr("F32_output",y->data);
 puts("PROFILE_FIRST actual GGML Q_B default precision TN32768x2048x1280; legacy pool, not admitted serving arena");
 assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);ggml_backend_tensor_get(y,output.data(),0,output.size()*4);
 // The first library GEMM above is the profile target. Reference is later.
 std::vector<uint16_t> wb(size_t(K)*M),xb(input.size()),reference(output.size());
 for(int r=0;r<M;++r){dequantize_row_mxfp8(encoded.data()+size_t(r)*K/QK_MXFP8,row.data(),K);for(int k=0;k<K;++k)wb[size_t(r)*K+k]=bf(row[k]);}for(size_t i=0;i<input.size();++i)xb[i]=bf(input[i]);
 void *dw,*dx,*dy;H(hipMalloc(&dw,wb.size()*2));H(hipMalloc(&dx,xb.size()*2));H(hipMalloc(&dy,reference.size()*2));H(hipMemcpy(dw,wb.data(),wb.size()*2,hipMemcpyHostToDevice));H(hipMemcpy(dx,xb.data(),xb.size()*2,hipMemcpyHostToDevice));ptr("reference_BF16_weight",dw);ptr("reference_BF16_input",dx);ptr("reference_BF16_output",dy);
 hipblasHandle_t h;B(hipblasCreate(&h));float alpha=1,beta=0;B(hipblasGemmEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,M,N,K,&alpha,dw,HIP_R_16BF,K,dx,HIP_R_16BF,K,&beta,dy,HIP_R_16BF,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));H(hipDeviceSynchronize());H(hipMemcpy(reference.data(),dy,reference.size()*2,hipMemcpyDeviceToHost));
 size_t unequal=0;double ss=0,rr=0,maxabs=0,sample=0;for(size_t i=0;i<output.size();++i){assert(std::isfinite(output[i]));double ref=fp(reference[i]),d=output[i]-ref;unequal+=output[i]!=ref;ss+=d*d;rr+=ref*ref;maxabs=fmax(maxabs,fabs(d));}
 for(int s=0;s<64;++s){int m=(s*131+7)%M,n=(s*7919+17)%N;double sum=0;for(int k=0;k<K;++k){auto &b=encoded[(size_t(m)*K+k)/QK_MXFP8];unsigned code=b.qs[k%QK_MXFP8],mag=code&127,e=mag>>3,t=mag&7;double v=std::ldexp(double(e?8+t:t),int(b.e[(k%QK_MXFP8)/32])+(e?int(e)-137:-136));sum+=(code&128?-v:v)*fp(xb[size_t(n)*K+k]);}sample=fmax(sample,fabs(double(output[size_t(n)*M+m])-fp(bf(float(sum)))));}
 printf("QUALITY elements=%zu unequal=%zu NMSE=%.12g maxabs=%.12g FP64_BF16_sample_maxabs=%.12g\n",output.size(),unequal,ss/fmax(rr,1e-30),maxabs,sample);assert(unequal==0&&sample<=.001);
 B(hipblasDestroy(h));H(hipFree(dw));H(hipFree(dx));H(hipFree(dy));ggml_backend_buffer_free(buffer);ggml_free(c);ggml_backend_free(backend);puts("PASS actual GGML Q_B control");
}
