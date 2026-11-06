// Profile-driven HC projection library control. FP32 operands, accumulation and output.
// Adapted from index_query_f32_lt_control.cu; no production dispatch changes.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>
#define H(x) do{auto z=(x);if(z!=hipSuccess)throw std::runtime_error(hipGetErrorString(z));}while(0)
#define B(x) do{auto z=(x);if(z!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error(#x);}while(0)
struct Mem{void*p;Mem(size_t n){H(hipMalloc(&p,n));}~Mem(){hipFree(p);}};
static float f(float x){return x;}
static double ms(const std::function<void()>&fn,int reps=5){hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));std::vector<float>t;fn();H(hipDeviceSynchronize());for(int r=0;r<reps;r++){H(hipEventRecord(a));fn();H(hipEventRecord(b));H(hipEventSynchronize(b));float v;H(hipEventElapsedTime(&v,a,b));t.push_back(v);}hipEventDestroy(a);hipEventDestroy(b);sort(t.begin(),t.end());return t[t.size()/2];}
int main()try{setbuf(stdout,nullptr);constexpr int M=24,K=20480,MAXN=2048;std::mt19937 rng(721);std::vector<float>w(size_t(M)*K),x(size_t(MAXN)*K);for(auto*p:{&w,&x})for(auto&v:*p)v=float(int(rng()%257)-128)/1024;Mem dw(w.size()*4),dx(x.size()*4),ref(size_t(M)*MAXN*4),out(size_t(M)*MAXN*4),work(256u<<20);H(hipMemcpy(dw.p,w.data(),w.size()*4,hipMemcpyHostToDevice));H(hipMemcpy(dx.p,x.data(),x.size()*4,hipMemcpyHostToDevice));hipblasHandle_t blas;B(hipblasCreate(&blas));hipblasLtHandle_t lt;B(hipblasLtCreate(&lt));float alpha=1,beta=0;
for(int N:{2048}){auto base=[&]{B(hipblasGemmEx(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,M,N,K,&alpha,dw.p,HIPBLAS_R_32F,K,dx.p,HIPBLAS_R_32F,K,&beta,ref.p,HIPBLAS_R_32F,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};base();size_t O=size_t(M)*N;std::vector<float>r(O),v(O);H(hipMemcpy(r.data(),ref.p,O*4,hipMemcpyDeviceToHost));double err=0,den=0,mx=0;for(int i=0;i<64;i++){int row=(i*131+7)%M,col=(i*67+3)%N;double dot=0;for(int k=0;k<K;k++)dot+=double(f(w[size_t(row)*K+k]))*f(x[size_t(col)*K+k]);double d=r[size_t(col)*M+row]-dot;err+=d*d;den+=dot*dot;mx=std::max(mx,fabs(d));}printf("BASE_ORACLE N%d NMSE%.12g maxabs%.12g\n",N,err/den,mx);if(err/den>1e-9)throw std::runtime_error("base oracle");
hipblasLtMatmulDesc_t desc;hipblasLtMatrixLayout_t a,b,c;hipblasLtMatmulPreference_t pref;B(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));hipblasOperation_t tr=HIPBLAS_OP_T;B(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)));B(hipblasLtMatrixLayoutCreate(&a,HIP_R_32F,K,M,K));B(hipblasLtMatrixLayoutCreate(&b,HIP_R_32F,K,N,K));B(hipblasLtMatrixLayoutCreate(&c,HIP_R_32F,M,N,M));B(hipblasLtMatmulPreferenceCreate(&pref));size_t cap=256u<<20;B(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));hipblasLtMatmulHeuristicResult_t cand[16];int count=0;B(hipblasLtMatmulAlgoGetHeuristic(lt,desc,a,b,c,c,pref,16,cand,&count));printf("SUPPORT N%d count%d F32AB_F32CD_TN1 strides%d,%d,%d\n",N,count,K,K,M);auto alt=[&](int i){B(hipblasLtMatmul(lt,desc,&alpha,dw.p,a,dx.p,b,&beta,out.p,c,out.p,c,&cand[i].algo,work.p,cand[i].workspaceSize,0));};int best=-1;double bestms=1e9;for(int i=0;i<count;i++)if(cand[i].state==HIPBLAS_STATUS_SUCCESS&&cand[i].workspaceSize<=cap){double t=ms([&]{alt(i);},3);printf("SCREEN N%d algo%d ms%.9g workspace%zu\n",N,i,t,cand[i].workspaceSize);if(t<bestms){bestms=t;best=i;}}if(best<0)throw std::runtime_error("unsupported");alt(best);H(hipMemcpy(v.data(),out.p,O*4,hipMemcpyDeviceToHost));err=den=mx=0;size_t diff=0;for(size_t i=0;i<O;i++){if(!std::isfinite(v[i])||!std::isfinite(r[i]))throw std::runtime_error("nonfinite");double d=v[i]-r[i];err+=d*d;den+=double(r[i])*r[i];mx=std::max(mx,fabs(d));diff+=memcmp(&v[i],&r[i],4)!=0;}printf("FULL N%d words%zu NMSE%.12g maxabs%.12g different%zu best%d\n",N,O,err/den,mx,diff,best);if(err/den>1e-8)throw std::runtime_error("full oracle");for(int arm:{0,1,1,0}){auto fn=[&]{if(arm)alt(best);else base();};double pilot=ms(fn,3);int reps=std::max(1,int(150/pilot));double t=ms([&]{for(int j=0;j<reps;j++)fn();},1)/reps;printf("WINDOW N%d arm%d reps%d ms%.9g TF%.9g\n",N,arm,reps,t,2.*M*N*K/t/1e9);}
hipblasLtMatmulPreferenceDestroy(pref);hipblasLtMatrixLayoutDestroy(a);hipblasLtMatrixLayoutDestroy(b);hipblasLtMatrixLayoutDestroy(c);hipblasLtMatmulDescDestroy(desc);}return 0;}catch(const std::exception&e){printf("ERROR %s\n",e.what());return 1;}
