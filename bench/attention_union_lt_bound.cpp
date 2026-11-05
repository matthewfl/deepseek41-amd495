// Compute-only optimistic union bound: random resident F16, F32 accumulate/output.
// No gather/mask/softmax, production admission, or attention-quality claim.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#define HIP(x) do{auto e=(x);if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}while(0)
#define LT(x) do{if((x)!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("Lt failure: " #x);}while(0)
struct Buf{void*p=nullptr;size_t bytes;Buf(size_t n):bytes(n){HIP(hipMalloc(&p,n));}~Buf(){if(p)hipFree(p);}};
struct Op{
 hipblasLtMatmulDesc_t desc;hipblasLtMatrixLayout_t a,b,c;hipblasLtMatmulAlgo_t algo;size_t ws;std::vector<hipblasLtMatmulHeuristicResult_t> choices;std::vector<int> returned_indices;int selected=-1;
 Op(hipblasLtHandle_t h,bool qk,int u,int batch){
  LT(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
  hipblasOperation_t tr=qk?HIPBLAS_OP_T:HIPBLAS_OP_N;
  LT(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)));
  int ar=512,ac=u,br=qk?512:u,bc=128,cr=qk?u:512;
  LT(hipblasLtMatrixLayoutCreate(&a,HIP_R_16F,ar,ac,ar));
  LT(hipblasLtMatrixLayoutCreate(&b,HIP_R_16F,br,bc,br));
  LT(hipblasLtMatrixLayoutCreate(&c,HIP_R_32F,cr,128,cr));
  int64_t sa=int64_t(ar)*ac,sb=int64_t(br)*bc,sc=int64_t(cr)*128;
  for(auto z:{a,b,c})LT(hipblasLtMatrixLayoutSetAttribute(z,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&batch,sizeof(batch)));
  LT(hipblasLtMatrixLayoutSetAttribute(a,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sa,sizeof(sa)));
  LT(hipblasLtMatrixLayoutSetAttribute(b,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sb,sizeof(sb)));
  LT(hipblasLtMatrixLayoutSetAttribute(c,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sc,sizeof(sc)));
  hipblasLtMatmulPreference_t pref;LT(hipblasLtMatmulPreferenceCreate(&pref));size_t cap=32u<<20;
  LT(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));
  hipblasLtMatmulHeuristicResult_t results[8];int n=0;
  LT(hipblasLtMatmulAlgoGetHeuristic(h,desc,a,b,c,c,pref,8,results,&n));
  int chosen=-1;for(int i=0;i<n;i++)if(results[i].state==HIPBLAS_STATUS_SUCCESS&&results[i].workspaceSize<=cap){if(chosen<0)chosen=i;choices.push_back(results[i]);returned_indices.push_back(i);}
  if(chosen<0)throw std::runtime_error("no bounded F16/F32 stridedbatched Lt solution");
  algo=results[chosen].algo;ws=results[chosen].workspaceSize;
  printf("SOLUTION qk%d U%d batch%d heuristic%d/%d workspace%zu F16AB_F32CD_acc32\n",qk,u,batch,chosen,n,ws);
  LT(hipblasLtMatmulPreferenceDestroy(pref));
 }
 ~Op(){hipblasLtMatmulDescDestroy(desc);hipblasLtMatrixLayoutDestroy(a);hipblasLtMatrixLayoutDestroy(b);hipblasLtMatrixLayoutDestroy(c);}
 void select(hipblasLtHandle_t h,hipStream_t s,void*av,void*bv,void*cv,void*workspace,const char*label,int u,int batch){
  hipEvent_t start,end;HIP(hipEventCreate(&start));HIP(hipEventCreate(&end));float best=INFINITY;
  for(size_t i=0;i<choices.size();i++){
   algo=choices[i].algo;ws=choices[i].workspaceSize;bool good=true;
   // Errors are a failed supported-heuristic candidate, never a relaxed oracle.
   try{run(h,s,av,bv,cv,workspace);run(h,s,av,bv,cv,workspace);HIP(hipStreamSynchronize(s));}catch(const std::exception&e){printf("HEURISTIC %s U%d batch%d candidate%zu returned%d workspace%zu warmup_failed %s\n",label,u,batch,i,returned_indices[i],ws,e.what());good=false;}
   if(!good)continue;
   std::vector<float> times;for(int r=0;r<3;r++){HIP(hipEventRecord(start,s));run(h,s,av,bv,cv,workspace);HIP(hipEventRecord(end,s));HIP(hipEventSynchronize(end));float ms;HIP(hipEventElapsedTime(&ms,start,end));times.push_back(ms);}
   std::sort(times.begin(),times.end());printf("HEURISTIC %s U%d batch%d candidate%zu returned%d workspace%zu median_ms%.9g samples%.9g,%.9g,%.9g\n",label,u,batch,i,returned_indices[i],ws,times[1],times[0],times[1],times[2]);
   if(times[1]<best){best=times[1];selected=int(i);}
  }
  HIP(hipEventDestroy(start));HIP(hipEventDestroy(end));if(selected<0)throw std::runtime_error("all bounded heuristics failed");algo=choices[selected].algo;ws=choices[selected].workspaceSize;printf("SELECTED %s U%d batch%d candidate%d returned%d workspace%zu median_ms%.9g\n",label,u,batch,selected,returned_indices[selected],ws,best);
 }
 void run(hipblasLtHandle_t h,hipStream_t s,void*av,void*bv,void*cv,void*workspace){float alpha=1,beta=0;LT(hipblasLtMatmul(h,desc,&alpha,av,a,bv,b,&beta,cv,c,cv,c,&algo,workspace,ws,s));}
};
struct Bucket{
 int u,n;std::vector<half> q,kv,p;Buf dq,dk,dp,score,out;Op qk,pv;
 Bucket(hipblasLtHandle_t h,int U,int N,std::mt19937&r):u(U),n(N),q(size_t(N)*128*512),kv(size_t(N)*U*512),p(size_t(N)*128*U),dq(q.size()*2),dk(kv.size()*2),dp(p.size()*2),score(size_t(N)*128*U*4),out(size_t(N)*128*512*4),qk(h,true,U,N),pv(h,false,U,N){
  std::uniform_int_distribution<int>d(-16,16);for(auto*v:{&q,&kv,&p})for(auto&x:*v)x=__float2half(float(d(r))/64);
  HIP(hipMemcpy(dq.p,q.data(),dq.bytes,hipMemcpyHostToDevice));HIP(hipMemcpy(dk.p,kv.data(),dk.bytes,hipMemcpyHostToDevice));HIP(hipMemcpy(dp.p,p.data(),dp.bytes,hipMemcpyHostToDevice));
 }
 size_t bytes()const{return dq.bytes+dk.bytes+dp.bytes+score.bytes+out.bytes;}
 void check(){
  std::vector<float>s(score.bytes/4),o(out.bytes/4);HIP(hipMemcpy(s.data(),score.p,score.bytes,hipMemcpyDeviceToHost));HIP(hipMemcpy(o.data(),out.p,out.bytes,hipMemcpyDeviceToHost));for(auto*v:{&s,&o})for(float x:*v)if(!std::isfinite(x))throw std::runtime_error("nonfinite");
  double maxerr=0;for(int i=0;i<16;i++){int z=(i*17)%n,head=(i*13)%128,key=(i*37)%u,dim=(i*29)%512;double a=0,b=0;
   for(int k=0;k<512;k++)a+=double(__half2float(q[(size_t(z)*128+head)*512+k]))*__half2float(kv[(size_t(z)*u+key)*512+k]);
   for(int k=0;k<u;k++)b+=double(__half2float(p[(size_t(z)*128+head)*u+k]))*__half2float(kv[(size_t(z)*u+k)*512+dim]);
   double ea=std::abs(a-s[(size_t(z)*128+head)*u+key]),eb=std::abs(b-o[(size_t(z)*128+head)*512+dim]);maxerr=std::max({maxerr,ea,eb});if(ea>2e-4*std::max(1.,std::abs(a))||eb>2e-4*std::max(1.,std::abs(b)))throw std::runtime_error("FP64 spot mismatch");
  }printf("CHECK U%d batch%d finite_all FP64spots32 maxabs%.9g\n",u,n,maxerr);
 }
};
static float timing(hipStream_t s,const std::function<void()>&fn){hipEvent_t a,b;HIP(hipEventCreate(&a));HIP(hipEventCreate(&b));fn();HIP(hipStreamSynchronize(s));std::vector<float>v;for(int i=0;i<5;i++){HIP(hipEventRecord(a,s));fn();HIP(hipEventRecord(b,s));HIP(hipEventSynchronize(b));float ms;HIP(hipEventElapsedTime(&ms,a,b));v.push_back(ms);}HIP(hipEventDestroy(a));HIP(hipEventDestroy(b));std::sort(v.begin(),v.end());return v[2];}
int main(int argc,char**argv)try{
 if(argc!=2)throw std::runtime_error("usage: bound histogram.tsv (label U64 paircount)");
 std::ifstream f(argv[1]);if(!f)throw std::runtime_error("histogram missing");std::map<std::string,std::map<int,int>>cases;std::string label;int u,n;while(f>>label>>u>>n){if(u<640||u>1216||u%64||n<1)throw std::runtime_error("bad bucket");cases[label][u]+=n;}if(cases.empty())throw std::runtime_error("empty histogram");
 hipStream_t stream;HIP(hipStreamCreate(&stream));hipblasLtHandle_t h;LT(hipblasLtCreate(&h));Buf work(32u<<20);std::mt19937 rng(91341);
 for(auto&[name,hist]:cases){std::vector<std::unique_ptr<Bucket>>bs;size_t bytes=work.bytes;int pairs=0;double flop=0;for(auto&[U,N]:hist){bs.emplace_back(new Bucket(h,U,N,rng));bytes+=bs.back()->bytes();pairs+=N;flop+=double(N)*4*128*U*512;}if(pairs!=256)throw std::runtime_error("expected256 actual captured pairs");if(bytes>size_t(2)<<30)throw std::runtime_error("case owner cap2GiB");
  for(auto&b:bs){b->qk.select(h,stream,b->dk.p,b->dq.p,b->score.p,work.p,"QK",b->u,b->n);b->pv.select(h,stream,b->dk.p,b->dp.p,b->out.p,work.p,"PV",b->u,b->n);}
  auto q=[&]{for(auto&b:bs)b->qk.run(h,stream,b->dk.p,b->dq.p,b->score.p,work.p);};auto p=[&]{for(auto&b:bs)b->pv.run(h,stream,b->dk.p,b->dp.p,b->out.p,work.p);};q();p();HIP(hipStreamSynchronize(stream));for(auto&b:bs)b->check();float tq=timing(stream,q),tp=timing(stream,p),all=timing(stream,[&]{q();p();});printf("RESULT %s queries%d buckets%zu owner_bytes%zu QK_ms%.9g PV_ms%.9g set_ms%.9g issued_TF_s%.9g compute_only1 adapter_excluded1 not_attention_win1\n",name.c_str(),2*pairs,bs.size(),bytes,tq,tp,all,flop/(all*1e9));
 }LT(hipblasLtDestroy(h));HIP(hipStreamDestroy(stream));return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
