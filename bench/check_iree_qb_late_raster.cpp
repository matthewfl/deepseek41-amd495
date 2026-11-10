// Standalone generated-HSACO Q_B control. Host only; no new device code.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cblas.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <functional>
#include <unistd.h>
#include <vector>
#define H(call) do { const auto e=(call); if(e!=hipSuccess){fprintf(stderr,"HIP %s: %s\n",#call,hipGetErrorString(e));std::abort();}}while(0)
#define B(call) do { const auto e=(call); if(e!=HIPBLAS_STATUS_SUCCESS){fprintf(stderr,"HIPBLAS %s: %d\n",#call,int(e));std::abort();}}while(0)
constexpr int N=2048,M=32768,K=1280;
uint16_t bf16(float f){uint32_t u;memcpy(&u,&f,4);return uint16_t((u+0x7fff+((u>>16)&1))>>16);}
float fp32(uint16_t h){uint32_t u=uint32_t(h)<<16;float f;memcpy(&f,&u,4);return f;}
uint64_t hash(const std::vector<uint16_t>&v){uint64_t h=1469598103934665603ull;for(uint16_t x:v){h=(h^uint8_t(x))*1099511628211ull;h=(h^uint8_t(x>>8))*1099511628211ull;}return h;}
struct Buffer {
 uint8_t*base=nullptr;uint16_t*data=nullptr;size_t bytes;
 explicit Buffer(size_t n):bytes(n*2){H(hipMalloc(&base,bytes+128));data=reinterpret_cast<uint16_t*>(base+64);assert(uintptr_t(data)%64==0);H(hipMemset(base,0xa5,bytes+128));}
 ~Buffer(){H(hipFree(base));}
 void poison(){H(hipMemset(data,0xff,bytes));}
 void guards()const{uint8_t lo[64],hi[64];H(hipMemcpy(lo,base,64,hipMemcpyDeviceToHost));H(hipMemcpy(hi,base+64+bytes,64,hipMemcpyDeviceToHost));for(int i=0;i<64;++i)assert(lo[i]==0xa5&&hi[i]==0xa5);}
 void immutable(const std::vector<uint16_t>&v,const char*name)const{std::vector<uint16_t>copy(v.size());H(hipMemcpy(copy.data(),data,bytes,hipMemcpyDeviceToHost));assert(copy==v);guards();printf("IMMUTABLE name%s words%zu fnv%016llx exact1\n",name,v.size(),(unsigned long long)hash(v));}
};
void compare(const char*name,const std::vector<uint16_t>&ref,const std::vector<uint16_t>&got){
 double ss=0,rr=0,maxabs=0;size_t unequal=0,signal=0;
 for(size_t i=0;i<ref.size();++i){const double a=fp32(ref[i]),b=fp32(got[i]);assert(std::isfinite(a)&&std::isfinite(b));ss+=(a-b)*(a-b);rr+=a*a;maxabs=std::max(maxabs,std::abs(a-b));unequal+=ref[i]!=got[i];signal+=b!=0;}
 const double nmse=ss/std::max(rr,1e-30);printf("FULL name%s elements%zu finite1 signal%zu nmse%.12g maxabs%.12g unequal%zu\n",name,ref.size(),signal,nmse,maxabs,unequal);assert(signal&&nmse<1e-7);
}
void spots(const char*name,const std::vector<uint16_t>&out,const std::vector<uint16_t>&x,const std::vector<uint16_t>&w){
 double maxabs=0;
 for(int s=0;s<64;++s){int n=(s*7919+17)%N,m=(s*131+7)%M;double sum=0;for(int k=0;k<K;++k)sum+=double(fp32(x[size_t(n)*K+k]))*fp32(w[size_t(m)*K+k]);maxabs=std::max(maxabs,std::abs(double(fp32(out[size_t(n)*M+m]))-fp32(bf16(float(sum)))));}
 printf("FP64 name%s spots64 canonicalBF16maxabs%.12g\n",name,maxabs);assert(maxabs<=1e-3);
}
struct Timing{double event_ms,cpu_wall_ms;size_t calls;};
Timing window(const std::function<void()>&fn,hipStream_t stream,double minms){
 hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));double elapsed=0;size_t calls=0;auto t0=std::chrono::steady_clock::now();
 do{H(hipEventRecord(a,stream));for(int i=0;i<16;++i)fn();H(hipEventRecord(b,stream));H(hipEventSynchronize(b));float ms;H(hipEventElapsedTime(&ms,a,b));elapsed+=ms;calls+=16;}while(elapsed<minms);
 auto t1=std::chrono::steady_clock::now();H(hipEventDestroy(a));H(hipEventDestroy(b));return{elapsed/calls,std::chrono::duration<double,std::milli>(t1-t0).count(),calls};
}
int main(int argc,char**argv){
 assert(argc==4);setvbuf(stdout,nullptr,_IONBF,0);printf("BEGIN pid%d QB M%d N%d K%d runtimeBF16F32accBF16edge\n",getpid(),M,N,K);
 std::vector<uint16_t>x(size_t(N)*K),w(size_t(M)*K),reference(size_t(N)*M),base(reference.size()),candidate(reference.size());uint32_t seed=713;
 auto next=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return bf16((int(seed%257)-128)/128.f);};for(auto&v:x)v=next();for(auto&v:w)v=next();
 size_t sx=0,sw=0;for(auto v:x)sx+=v!=0;for(auto v:w)sw+=v!=0;assert(sx&&sw);printf("PAYLOAD xwords%zu wwords%zu xnonzero%zu wnonzero%zu xhash%016llx whash%016llx\n",x.size(),w.size(),sx,sw,(unsigned long long)hash(x),(unsigned long long)hash(w));
 // Full independent CPU F32 SGEMM and canonical BF16 edge, same physical layout.
 {std::vector<float>xf(x.size()),wf(w.size()),cf(reference.size());for(size_t i=0;i<x.size();++i)xf[i]=fp32(x[i]);for(size_t i=0;i<w.size();++i)wf[i]=fp32(w[i]);
 auto t=std::chrono::steady_clock::now();cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,M,K,1,xf.data(),K,wf.data(),K,0,cf.data(),M);for(size_t i=0;i<cf.size();++i){assert(std::isfinite(cf[i]));reference[i]=bf16(cf[i]);}printf("CPU_REFERENCE full%zu wall_ms%.3f\n",reference.size(),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());spots("CPU",reference,x,w);}
 H(hipSetDeviceFlags(hipDeviceScheduleBlockingSync));H(hipSetDevice(0));hipDeviceProp_t prop;H(hipGetDeviceProperties(&prop,0));assert(strncmp(prop.gcnArchName,"gfx1151",7)==0);printf("DEVICE arch%s nativeHIPrequired1\n",prop.gcnArchName);
 hipStream_t stream;H(hipStreamCreate(&stream));hipblasHandle_t blas;B(hipblasCreate(&blas));B(hipblasSetStream(blas,stream));hipModule_t modules[3];hipFunction_t functions[3];for(int i=0;i<3;++i){H(hipModuleLoad(&modules[i],argv[i+1]));H(hipModuleGetFunction(&functions[i],modules[i],"qb_dispatch_0_matmul_like_2048x32768x1280_bf16xbf16xf32"));}
 int selected=0;
 {Buffer dx(x.size()),dw(w.size()),db(base.size()),dc(candidate.size());H(hipMemcpy(dx.data,x.data(),dx.bytes,hipMemcpyHostToDevice));H(hipMemcpy(dw.data,w.data(),dw.bytes,hipMemcpyHostToDevice));float alpha=1,beta=0;
 auto runbase=[&](){B(hipblasGemmEx(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,M,N,K,&alpha,dw.data,HIP_R_16BF,K,dx.data,HIP_R_16BF,K,&beta,db.data,HIP_R_16BF,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
 auto runnew=[&](){void*args[]={&dx.data,&dw.data,&dc.data};H(hipModuleLaunchKernel(functions[selected],4096,1,1,128,1,1,0,stream,args,nullptr));};
 std::vector<uint16_t> exact_baseline;
 auto numerical=[&](const char*phase){db.poison();dc.poison();runbase();runnew();H(hipStreamSynchronize(stream));H(hipMemcpy(base.data(),db.data,db.bytes,hipMemcpyDeviceToHost));H(hipMemcpy(candidate.data(),dc.data,dc.bytes,hipMemcpyDeviceToHost));compare("CPU_vs_rocBLAS",reference,base);compare("CPU_vs_IREE",reference,candidate);compare("rocBLAS_vs_IREE",base,candidate);spots("rocBLAS",base,x,w);spots("IREE",candidate,x,w);if(selected==1)exact_baseline=candidate;if(selected==2){assert(exact_baseline==candidate);printf("EXACT baseline23_vs_mapped23 words%zu phase%s PASS\n",candidate.size(),phase);}dx.immutable(x,"X");dw.immutable(w,"W");db.guards();dc.guards();printf("NUMERICAL phase%s PASS allguards1\n",phase);};
 for(selected=0;selected<3;++selected){printf("ARM_MODULE index%d path%s\n",selected,argv[selected+1]);numerical("before_timing");}
 std::function<void()> arms[4]={runbase,[&](){selected=0;runnew();},[&](){selected=1;runnew();},[&](){selected=2;runnew();}};
 if(!getenv("DS41_NUMERICAL_ONLY")) for(int arm=0;arm<4;++arm){auto t=window(arms[arm],stream,3000);printf("WARMUP arm%d calls%zu eventmean_ms%.9f cpuwall_ms%.6f\n",arm,t.calls,t.event_ms,t.cpu_wall_ms);}
 const int sequence[8]={0,1,2,3,3,2,1,0};if(!getenv("DS41_NUMERICAL_ONLY")) for(int order=0;order<8;++order){int arm=sequence[order];auto t=window(arms[arm],stream,1000);printf("WINDOW round0 order%d arm%d calls%zu eventmean_ms%.9f active_ms%.6f cpuwall_ms%.6f\n",order,arm,t.calls,t.event_ms,t.event_ms*t.calls,t.cpu_wall_ms);}

 for(selected=0;selected<3;++selected){printf("ARM_MODULE index%d path%s\n",selected,argv[selected+1]);numerical("after_timing");}}

 for(auto module:modules)H(hipModuleUnload(module));B(hipblasDestroy(blas));H(hipStreamDestroy(stream));puts("PASS IREE_QB_MODULE fullCPUreference_FP64_guards_immutables_noengine");
}
