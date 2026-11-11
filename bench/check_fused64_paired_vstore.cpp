// Module-only paired V-store qualification. No model or serving code.
#include <hip/hip_runtime_api.h>
#include "ggml.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#define CK(x) do { auto e=(x);if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e)); } while(0)
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Buffer {
 void *owner,*p;size_t bytes;
 explicit Buffer(size_t n):bytes(n){CK(hipMalloc(&owner,n+512));p=(char*)owner+256;CK(hipMemset(owner,0xa7,256));CK(hipMemset((char*)p+n,0xa7,256));}
 ~Buffer(){if(hipFree(owner)!=hipSuccess)std::abort();}
 void put(const void*q){CK(hipMemcpy(p,q,bytes,hipMemcpyHostToDevice));}
 void guard(){unsigned char a[256],b[256];CK(hipMemcpy(a,owner,256,hipMemcpyDeviceToHost));CK(hipMemcpy(b,(char*)p+bytes,256,hipMemcpyDeviceToHost));for(int i=0;i<256;++i)need(a[i]==0xa7&&b[i]==0xa7,"allocation guard");}
 void immutable(const void*q){std::vector<unsigned char>v(bytes);CK(hipMemcpy(v.data(),p,bytes,hipMemcpyDeviceToHost));need(!memcmp(q,v.data(),bytes),"input mutated");}
};
static float random_value(size_t i,unsigned seed){uint32_t v=uint32_t(i)+seed*0x9e3779b9u;v^=v>>16;v*=0x7feb352du;v^=v>>15;return (float(v&65535)/65535.f-.5f)*.5f;}
static void run_case(hipFunction_t baseline,hipFunction_t candidate,int rows,int raw_count,bool mixed,bool timing){
 constexpr int D=512,H=64,C=65536;const int raw_rows=rows+128,nkv=raw_rows+C;
 std::vector<uint16_t>q(size_t(rows)*H*D),kv(size_t(nkv)*D);std::vector<int>ids(rows*512,-1),lens(rows),bounds(rows*4);std::vector<float>sinks(H);
 for(size_t i=0;i<q.size();++i)q[i]=ggml_fp32_to_fp16(random_value(i,1));
 for(size_t i=0;i<kv.size();++i)kv[i]=ggml_fp32_to_fp16(random_value(i,2));
 for(int h=0;h<H;++h)sinks[h]=h%8?random_value(h,3)*2:8.f;
 const int lengths[]={0,1,7,15,16,17,31,127,511,512};
 for(int t=0;t<rows;++t){bounds[4*t]=t+1;bounds[4*t+1]=t+raw_count;bounds[4*t+2]=raw_rows;const int visible=(131072-rows+t+1)/2;bounds[4*t+3]=raw_rows+visible-1;lens[t]=mixed?lengths[t%10]:512;for(int j=0;j<lens[t];++j){int id=raw_rows+(j*131+t*37)%visible;if(mixed&&j%29==0)id=-1;if(mixed&&j%31==0)id=nkv+3;ids[t*512+j]=id;}}
 Buffer dq(q.size()*2),dk(kv.size()*2),di(ids.size()*4),dl(lens.size()*4),db(bounds.size()*4),ds(sinks.size()*4),out0(q.size()*4),out1(q.size()*4);
 dq.put(q.data());dk.put(kv.data());di.put(ids.data());dl.put(lens.data());db.put(bounds.data());ds.put(sinks.data());
 auto owners=[&]{for(auto*b:{&dq,&dk,&di,&dl,&db,&ds,&out0,&out1})b->guard();dq.immutable(q.data());dk.immutable(kv.data());di.immutable(ids.data());dl.immutable(lens.data());db.immutable(bounds.data());ds.immutable(sinks.data());};
 auto launch=[&](int arm){void*out=arm?out1.p:out0.p,*qp=dq.p,*kp=dk.p,*ip=di.p,*lp=dl.p,*bp=db.p,*sp=ds.p;int n=rows,k=nkv;float scale=1.4426950408889634f/std::sqrt(512.f);void*args[]={&out,&qp,&kp,&ip,&lp,&bp,&n,&k,&scale,&sp};CK(hipModuleLaunchKernel(arm?candidate:baseline,rows,1,1,512,1,1,0,nullptr,args,nullptr));};
 std::vector<float>a(q.size()),b(q.size());
 auto qualify=[&](const char*phase){CK(hipMemset(out0.p,0xff,out0.bytes));CK(hipMemset(out1.p,0xff,out1.bytes));launch(0);launch(1);CK(hipDeviceSynchronize());CK(hipMemcpy(a.data(),out0.p,out0.bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),out1.p,out1.bytes,hipMemcpyDeviceToHost));need(!memcmp(a.data(),b.data(),out0.bytes),"full current output mismatch");for(float x:b)need(std::isfinite(x),"nonfinite or unwritten output");owners();printf("OUTPUT_PASS phase%s rows%d raw%d mixed%d words%zu exact1 guards1 immutable1\n",phase,rows,raw_count,mixed,b.size());};
 qualify("before");
 double error=0,norm=0,maxabs=0;
 for(int spot=0;spot<32;++spot){int t=spot*31%rows,h=spot*13%H,dim=spot*37%D;std::vector<int>selected;for(int j=0;j<raw_count;++j)selected.push_back(t+1+j);for(int j=0;j<lens[t];++j){int k=ids[t*512+j];if(k>=0&&k<nkv)selected.push_back(k);}std::vector<double>scores;double maximum=sinks[h];
  for(int k:selected){double dot=0;for(int d=0;d<D;++d)dot+=double(ggml_fp16_to_fp32(q[(size_t(h)*rows+t)*D+d]))*ggml_fp16_to_fp32(kv[size_t(k)*D+d]);dot*=1.f/std::sqrt(512.f);scores.push_back(dot);maximum=std::max(maximum,dot);}
  double den=std::exp(double(sinks[h])-maximum),num=0;for(size_t j=0;j<selected.size();++j){double w=std::exp(scores[j]-maximum);den+=w;num+=w*ggml_fp16_to_fp32(kv[size_t(selected[j])*D+dim]);}
  double ref=num/den,delta=double(b[(size_t(t)*H+h)*D+dim])-ref;error+=delta*delta;norm+=ref*ref;maxabs=std::max(maxabs,std::abs(delta));
 }
 double nmse=error/std::max(norm,1e-30);printf("FP64 rows%d raw%d mixed%d spots32 NMSE%.12g maxabs%.12g\n",rows,raw_count,mixed,nmse,maxabs);need(nmse<1e-4&&maxabs<1e-3,"original FP64 error bounds");
 auto window=[&](int arm,double target,const char*phase,int index){hipEvent_t begin,end;CK(hipEventCreate(&begin));CK(hipEventCreate(&end));double total=0;int calls=0;while(total<target){CK(hipEventRecord(begin));launch(arm);CK(hipEventRecord(end));CK(hipEventSynchronize(end));float ms;CK(hipEventElapsedTime(&ms,begin,end));total+=ms;++calls;}CK(hipEventDestroy(begin));CK(hipEventDestroy(end));printf("WINDOW phase%s rows%d raw%d arm%d index%d calls%d total_ms%.9g mean_ms%.9g\n",phase,rows,raw_count,arm,index,calls,total,total/calls);};
 if(timing){window(0,3000,"warmup",-1);window(1,3000,"warmup",-1);int index=0;for(int round=0;round<2;++round)for(int arm:{0,1,1,0})window(arm,1000,"timing",index++);}
 qualify("after");printf("CASE_PASS rows%d raw%d mixed%d payload_bytes%zu no_model1 consumer_only1\n",rows,raw_count,mixed,dq.bytes+dk.bytes+di.bytes+dl.bytes+db.bytes+ds.bytes+out0.bytes+out1.bytes);
}
int main(int argc,char**argv)try{
 setbuf(stdout,nullptr);need(argc==4,"baselineELF candidateELF numerical|timing");bool timing=!strcmp(argv[3],"timing");need(timing||!strcmp(argv[3],"numerical"),"mode");hipModule_t modules[2];CK(hipModuleLoad(&modules[0],argv[1]));CK(hipModuleLoad(&modules[1],argv[2]));hipFunction_t baseline,candidate;
 CK(hipModuleGetFunction(&baseline,modules[0],"_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf"));CK(hipModuleGetFunction(&candidate,modules[1],"_ZN26ds41_prefill_paired_vstore6kernelEPfPKtS2_PKiS4_S4_iifPKf"));
 for(int rows:{1,3,17}){run_case(baseline,candidate,rows,128,true,false);run_case(baseline,candidate,rows,0,true,false);}
 for(int raw:{128,0})run_case(baseline,candidate,2048,raw,false,timing);
 CK(hipModuleUnload(modules[1]));CK(hipModuleUnload(modules[0]));puts("PASS paired V-store full masks/FP64/ownership checks; no GGML integration or TPS claim");return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
