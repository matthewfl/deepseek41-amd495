// Diagnostic only. Generated production attention declarations precede this file.
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#define OK(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"HIP %s\n",hipGetErrorString(e));abort();}}while(0)
#define BL(x) do{if((x)!=HIPBLAS_STATUS_SUCCESS)abort();}while(0)
template<class T>struct Buffer{T*p;size_t n;Buffer(size_t z):n(z){OK(hipMalloc(&p,z*sizeof(T)));}~Buffer(){hipFree(p);}void put(const std::vector<T>&v){assert(v.size()==n);OK(hipMemcpy(p,v.data(),n*sizeof(T),hipMemcpyHostToDevice));}std::vector<T>get(){std::vector<T>v(n);OK(hipMemcpy(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));return v;}};
float rnd(size_t i){unsigned x=i*747796405u+2891336453u;x=((x>>((x>>28)+4))^x)*277803737u;return float((x^(x>>22))&65535)/65536.f-.5f;}
int main(){setbuf(stdout,nullptr);constexpr int T=2048,H=64,D=512,C=65536,R=T+128,N=R+C,K=1280,M=32768;
 hipDeviceProp_t prop{};OK(hipGetDeviceProperties(&prop,0));printf("DEVICE %s concurrent=%d\n",prop.name,prop.concurrentKernels);
 hipStream_t a,b,join;OK(hipStreamCreateWithFlags(&a,hipStreamNonBlocking));OK(hipStreamCreateWithFlags(&b,hipStreamNonBlocking));OK(hipStreamCreateWithFlags(&join,hipStreamNonBlocking));
 Buffer<float>q(size_t(T)*H*D),coeff(T*64),sink(H),scores(size_t(T)*H*640),den(T*H),out(q.n);
 Buffer<half>kv(size_t(N)*D),qp(q.n),prob(scores.n);Buffer<int>bounds(T*4),ids(T*512),counts(T);
 std::vector<float>hq(q.n),hc(coeff.n),hs(H);for(size_t i=0;i<hq.size();i++)hq[i]=rnd(i)*.25f;for(int t=0;t<T;t++)for(int j=0;j<32;j++){float z=.001f*(t+1)*(j+1);hc[t*64+j*2]=cosf(z);hc[t*64+j*2+1]=sinf(z);}for(int h=0;h<H;h++)hs[h]=rnd(h+19);
 std::vector<half>hk(kv.n);for(size_t i=0;i<hk.size();i++)hk[i]=__float2half(rnd(i+73)*.25f);
 std::vector<int>hb(T*4),hi(T*512),hn(T,512);for(int t=0;t<T;t++){hb[4*t]=t+1;hb[4*t+1]=t+128;hb[4*t+2]=R;int visible=(129024+t+1)/2;hb[4*t+3]=R+visible-1;for(int j=0;j<512;j++)hi[t*512+j]=R+(j*127+t)%visible;}
 q.put(hq);coeff.put(hc);sink.put(hs);kv.put(hk);bounds.put(hb);ids.put(hi);counts.put(hn);
 Buffer<hip_bfloat16>w(size_t(M)*K),x(size_t(T)*K),y(size_t(T)*M);std::vector<hip_bfloat16>hw(w.n),hx(x.n);for(size_t i=0;i<hw.size();i++)hw[i]=hip_bfloat16(rnd(i+97)*.125f);for(size_t i=0;i<hx.size();i++)hx[i]=hip_bfloat16(rnd(i+17)*.125f);w.put(hw);x.put(hx);
 hipblasHandle_t handle;BL(hipblasCreate(&handle));float alpha=1,beta=0;
 auto attention=[&](hipStream_t s){using namespace ds4_prefill_two_pass;pack_q<<<(q.n/2+255)/256,256,0,s>>>(qp.p,q.p,T,coeff.p,true,D,size_t(T)*D);qk_tiled<<<dim3(10,T),dim3(32,4),0,s>>>(scores.p,qp.p,kv.p,bounds.p,ids.p,counts.p,T,N,1.f/sqrtf(512.f));softmax<<<T*H,256,0,s>>>(prob.p,den.p,scores.p,sink.p);pv_tiled<<<dim3(8,T),dim3(32,4),0,s>>>(out.p,prob.p,den.p,kv.p,bounds.p,ids.p,counts.p,N,coeff.p,true);OK(hipGetLastError());};
 auto dense=[&](hipStream_t s){BL(hipblasSetStream(handle,s));BL(hipblasGemmEx(handle,HIPBLAS_OP_T,HIPBLAS_OP_N,M,T,K,&alpha,w.p,HIP_R_16BF,K,x.p,HIP_R_16BF,K,&beta,y.p,HIP_R_16BF,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
 attention(a);dense(b);OK(hipDeviceSynchronize());auto ar=out.get();auto br=y.get();
 // Independent FP64 dense spots and attention spots including sink/half probability policy tolerance.
 double worst=0;for(int z=0;z<32;z++){int t=z*61%T,m=z*997%M;double v=0;for(int k=0;k<K;k++)v+=float(hw[size_t(m)*K+k])*double(float(hx[size_t(t)*K+k]));worst=std::max(worst,std::abs(double(float(br[size_t(t)*M+m]))-v));}printf("DENSE_FP64 maxabs=%g\n",worst);assert(worst<.005);
 double ae=0,ap=0,am=0;for(int z=0;z<32;z++){int t=z*61%T,h=z*13%H,d=z*37%D;std::vector<double>sc(640);double mx=hs[h];for(int j=0;j<640;j++){int r=j<128?hb[4*t]+j:hi[t*512+j-128];double dot=0;for(int k=0;k<D;k+=2){float u=hq[(size_t(h)*T+t)*D+k],v=hq[(size_t(h)*T+t)*D+k+1];if(k>=448){float c=hc[t*64+k-448],s=hc[t*64+k-447],u0=u;u=u*c-v*s;v=u0*s+v*c;}dot+=double(__half2float(__float2half(u)))*__half2float(hk[size_t(r)*D+k])+double(__half2float(__float2half(v)))*__half2float(hk[size_t(r)*D+k+1]);}sc[j]=dot/sqrtf(512.f);mx=std::max(mx,sc[j]);}double denom=exp(hs[h]-mx),v0=0,v1=0;for(int j=0;j<640;j++){int r=j<128?hb[4*t]+j:hi[t*512+j-128];double p=exp(sc[j]-mx);denom+=p;v0+=p*__half2float(hk[size_t(r)*D+(d&~1)]);v1+=p*__half2float(hk[size_t(r)*D+(d&~1)+1]);}v0/=denom;v1/=denom;double v=(d&1)?v1:v0;if(d>=448){int c=t*64+(d&~1)-448;v=(d&1)?v0*hc[c+1]+v1*hc[c]:v0*hc[c]-v1*hc[c+1];}double e=ar[(size_t(t)*H+h)*D+d]-v;ae+=e*e;ap+=v*v;am=std::max(am,abs(e));}printf("ATTENTION_FP64 nmse=%g maxabs=%g\n",ae/ap,am);assert(ae/ap<1e-4&&am<.001);
 hipEvent_t start,ea,eb,end;for(auto p:{&start,&ea,&eb,&end})OK(hipEventCreate(p));double total[4]={};int reps=getenv("DS41_OVERLAP_TRACE")?1:8;
 for(int rep=-2;rep<reps;rep++)for(int k=0;k<4;k++){int mode=(k+(rep<0?0:rep))%4;OK(hipEventRecord(start,join));OK(hipStreamWaitEvent(a,start,0));OK(hipStreamWaitEvent(b,start,0));if(mode==0)attention(a);if(mode==1)dense(b);if(mode==2){attention(a);dense(a);}if(mode==3){attention(a);dense(b);}OK(hipEventRecord(ea,a));OK(hipEventRecord(eb,b));OK(hipStreamWaitEvent(join,ea,0));OK(hipStreamWaitEvent(join,eb,0));OK(hipEventRecord(end,join));OK(hipEventSynchronize(end));float ms;OK(hipEventElapsedTime(&ms,start,end));if(rep>=0)total[mode]+=ms/reps;if(mode>=2){auto av=out.get();auto bv=y.get();assert(!memcmp(av.data(),ar.data(),ar.size()*4));assert(!memcmp(bv.data(),br.data(),br.size()*2));}}
 printf("RESULT A_ms=%.6f B_ms=%.6f serial_ms=%.6f concurrent_ms=%.6f speedup=%.6f\n",total[0],total[1],total[2],total[3],total[2]/total[3]);size_t bytes=(q.n+coeff.n+sink.n+scores.n+den.n+out.n)*4+(kv.n+qp.n+prob.n+w.n+x.n+y.n)*2+(bounds.n+ids.n+counts.n)*4;printf("OWNERS bytes=%zu independent_no_alias=1 PASS\n",bytes);
}
