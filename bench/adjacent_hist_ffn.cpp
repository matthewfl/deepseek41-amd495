// One current-library complete routed FFN: two chronological cohorts vs joined.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ds41-bulk.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <fstream>
#include <cstdlib>
#include <string>
#include <chrono>
#define CK(x) do{auto z=(x);if(z!=hipSuccess){fprintf(stderr,"HIP %d %s\n",__LINE__,hipGetErrorString(z));abort();}}while(0)
constexpr int D=5120,H=2304,E=384,R=6,S=4,T=4095,N=S*T,Native=48;
static ggml_tensor *pack(ggml_context*c,ggml_tensor *const*x){return ggml_concat(c,ggml_concat(c,x[0],x[1],1),ggml_concat(c,x[2],x[3],1),1);}
static uint64_t hash_device(const void*p,size_t bytes){uint64_t h=0;std::vector<uint64_t>buf((8<<20)/8);for(size_t at=0;at<bytes;at+=8<<20){size_t n=std::min(bytes-at,size_t(8<<20));CK(hipMemcpy(buf.data(),(const char*)p+at,n,hipMemcpyDeviceToHost));for(size_t j=0;j<n/8;++j)h=(h<<1)|(h>>63),h+=buf[j];for(size_t j=n/8*8;j<n;++j)h+=((uint8_t*)buf.data())[j];}return h;}
int main(int argc,char**argv){assert(argc==2);setvbuf(stdout,nullptr,_IONBF,0);auto backend=ggml_backend_cuda_init(0);assert(backend);ggml_backend_cuda_set_graphs_disabled_override(true);auto stream=(hipStream_t)ggml_backend_cuda_get_stream(backend);assert(stream);
#include "weights.inc"
 auto weight_hash=[&](){uint64_t h=0;for(int p=0;p<3;++p){auto type=p==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;size_t bytes=ggml_row_size(type,p==2?H:D)*(p==2?D:H);for(int e=0;e<E;++e)h^=hash_device((void*)compact_ptr[p*E+e],bytes);}for(int e=0;e<48;++e)for(int s=0;s<6;++s){int p=s%3;size_t bytes=size_t(p==2?H:D)*(p==2?D:H)/(s<3?2:32);h^=hash_device((void*)native_ptr[s*E+e],bytes);}return h;};const auto weights_before=weight_hash();
 for(int layer:{0,8,14,20}){
  auto ctx=ggml_init({1024*ggml_tensor_overhead()+4*ggml_graph_overhead_custom(512,false),nullptr,true});assert(ctx);
  auto pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,E,6);auto formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,E);
  ggml_tensor *x[S],*ids[S],*routing[S],*shared[S],*outputs[2][S],*guarded[2][S];
  for(int s=0;s<S;++s){x[s]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,T);ids[s]=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,R,T);routing[s]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,R,T);shared[s]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,T);for(int m=0;m<2;++m){guarded[m][s]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,T+2);outputs[m][s]=ggml_view_2d(ctx,guarded[m][s],D,T,guarded[m][s]->nb[1],D*4);}}
  ggml_cgraph *g[2]={ggml_new_graph_custom(ctx,512,false),ggml_new_graph_custom(ctx,512,false)};
  for(int mode=0;mode<2;++mode)for(int tile=0;tile<(mode?1:2);++tile){int rows=mode?T:(tile?2047:2048),first=mode?0:(tile?2048:0);ggml_tensor *vx[S],*vi[S],*vr[S],*vs[S];
   for(int s=0;s<S;++s){auto view=[&](ggml_tensor*t,int width){return ggml_view_2d(ctx,t,width,rows,t->nb[1],size_t(first)*t->nb[1]);};vx[s]=view(x[s],D);vi[s]=view(ids[s],R);vr[s]=view(routing[s],R);vs[s]=view(shared[s],D);}
   auto out=ggml_ds41_bulk_ffn(ctx,pack(ctx,vx),pack(ctx,vi),pack(ctx,vr),pointers,formats,pack(ctx,vs),H,10.f);
   for(int s=0;s<S;++s){auto from=ggml_view_2d(ctx,out,D,rows,out->nb[1],size_t(s)*rows*out->nb[1]);auto to=ggml_view_2d(ctx,outputs[mode][s],D,rows,outputs[mode][s]->nb[1],size_t(first)*outputs[mode][s]->nb[1]);ggml_build_forward_expand(g[mode],ggml_cpy(ctx,from,to));}
  }
  auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
  for(int m=0;m<2;++m)for(int s=0;s<S;++s)CK(hipMemset(guarded[m][s]->data,0x5a,ggml_nbytes(guarded[m][s])));
  std::ifstream hist(std::string(argv[1])+"/layer"+std::to_string(layer)+".bin",std::ios::binary);assert(hist);hist.read((char*)fmt.data(),E);auto active_ptr=compact_ptr;int ni=0;for(int e=0;e<E;++e)if(fmt[e]==4){for(int p=0;p<6;++p)active_ptr[p*E+e]=native_ptr[p*E+ni];++ni;}else assert(fmt[e]==16);
  ggml_backend_tensor_set(pointers,active_ptr.data(),0,active_ptr.size()*8);ggml_backend_tensor_set(formats,fmt.data(),0,E);
  std::vector<int32_t> idbuf[S];for(auto&v:idbuf)v.resize(R*T);int census[2][E]={};
  for(int tile=0;tile<2;++tile){int rows=tile?2047:2048;for(int s=0;s<S;++s){auto at=idbuf[s].data()+(tile?2048*R:0);hist.read((char*)at,rows*R*4);assert(hist);for(int t=0;t<rows;++t)for(int r=0;r<R;++r){int e=at[t*R+r];assert(e>=0&&e<E);++census[tile][e];for(int q=0;q<r;++q)assert(e!=at[t*R+q]);}}}
  for(int s=0;s<S;++s){std::vector<float>a(D*T),b(D*T),w(R*T);for(auto&v:a)v=(int(rng()%2001)-1000)*.0005f;for(auto&v:b)v=(int(rng()%2001)-1000)*.00001f;for(int t=0;t<T;++t)for(int r=0;r<R;++r)w[t*R+r]=(r==5&&t%7==0)?0.f:float(r+1)/21;ggml_backend_tensor_set(x[s],a.data(),0,a.size()*4);ggml_backend_tensor_set(shared[s],b.data(),0,b.size()*4);ggml_backend_tensor_set(routing[s],w.data(),0,w.size()*4);ggml_backend_tensor_set(ids[s],idbuf[s].data(),0,idbuf[s].size()*4);}
  auto source_hash=[&](){uint64_t h=hash_device(pointers->data,active_ptr.size()*8)^hash_device(formats->data,E);for(int s=0;s<S;++s)for(auto*t:{x[s],ids[s],routing[s],shared[s]})h^=hash_device(t->data,ggml_nbytes(t));return h;};auto input_before=source_hash();
  auto enqueue=[&](int m){assert(ggml_backend_graph_compute_async(backend,g[m])==GGML_STATUS_SUCCESS);};
  auto poison=[&](int m){for(int s=0;s<S;++s)CK(hipMemsetAsync(outputs[m][s]->data,0xff,ggml_nbytes(outputs[m][s]),stream));};
  std::vector<float>reference(size_t(N)*D),actual(size_t(N)*D);
  auto read=[&](int m,std::vector<float>&v){for(int s=0;s<S;++s)ggml_backend_tensor_get(outputs[m][s],v.data()+size_t(s)*T*D,0,size_t(T)*D*4);};
  auto compare=[&](const char*when){double err=0,en=0,ma=0;size_t changed=0;for(size_t i=0;i<actual.size();++i){assert(std::isfinite(reference[i])&&std::isfinite(actual[i]));double d=double(actual[i])-reference[i];err+=d*d;en+=double(reference[i])*reference[i];ma=std::max(ma,std::abs(d));changed+=memcmp(&actual[i],&reference[i],4)!=0;}double nmse=err/std::max(en,1e-30);printf("CHECK layer=%d when=%s words=%zu nmse=%.12g maxabs=%.12g changed=%zu\n",layer,when,actual.size(),nmse,ma,changed);assert(en>0&&nmse<1e-10);};
  for(int m=0;m<2;++m){poison(m);enqueue(m);ggml_backend_synchronize(backend);}read(0,reference);read(1,actual);compare("pre");
  hipGraph_t graphs[2];hipGraphExec_t exec[2];for(int m=0;m<2;++m){CK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));enqueue(m);CK(hipStreamEndCapture(stream,&graphs[m]));CK(hipGraphInstantiate(&exec[m],graphs[m],nullptr,nullptr,0));size_t nodes=0;CK(hipGraphGetNodes(graphs[m],nullptr,&nodes));printf("GRAPH layer=%d mode=%d semantic_nodes=%d captured_nodes=%zu includes_pack_scatter=1\n",layer,m,ggml_graph_n_nodes(g[m]),nodes);}
  hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));
  auto packet=[&](int m){CK(hipEventRecord(a,stream));CK(hipGraphLaunch(exec[m],stream));CK(hipEventRecord(b,stream));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));return double(ms);};
  for(int m=0;m<2;++m){double total=0;while(total<2000)total+=packet(m);}
  for(int round=0;round<2;++round){double sum[2]={};int count[2]={};for(int m:{0,1,1,0}){double total=0;int n=0;while(total<1000||n<3){total+=packet(m);++n;}sum[m]+=total;count[m]+=n;printf("WINDOW layer=%d round=%d mode=%d calls=%d gpu_ms=%.6f mean_ms=%.6f\n",layer,round,m,n,total,total/n);}printf("RESULT layer=%d round=%d rows=%d two_ms=%.6f joined_ms=%.6f speedup=%.8f two_tps=%.6f joined_tps=%.6f useful_TFLOPs=%.9f\n",layer,round,N,sum[0]/count[0],sum[1]/count[1],(sum[0]/count[0])/(sum[1]/count[1]),1000.*N/(sum[0]/count[0]),1000.*N/(sum[1]/count[1]),6.*D*H*R*N/1e12);}
  for(int m=0;m<2;++m){poison(m);CK(hipGraphLaunch(exec[m],stream));CK(hipStreamSynchronize(stream));}read(0,reference);read(1,actual);compare("post_poison_replay");assert(input_before==source_hash());for(int m=0;m<2;++m)for(int s=0;s<S;++s){std::vector<uint32_t> guard(D);for(int end:{0,T+1}){ggml_backend_tensor_get(guarded[m][s],guard.data(),size_t(end)*D*4,D*4);for(auto v:guard)assert(v==0x5a5a5a5a);}}printf("GUARDS layer=%d all16boundaryrows=1\n",layer);printf("IMMUTABLE layer=%d inputs_ids_routing_shared_tables=1 native_experts=%d tensor_bytes=%zu\n",layer,ni,ggml_backend_buffer_get_size(buffer));
  for(int m=0;m<2;++m){CK(hipGraphExecDestroy(exec[m]));CK(hipGraphDestroy(graphs[m]));}CK(hipEventDestroy(a));CK(hipEventDestroy(b));ggml_backend_buffer_free(buffer);ggml_free(ctx);
 }
 assert(weights_before==weight_hash());printf("IMMUTABLE all_compact_and_native_payloads=1 PASS=1\n");for(void*p:owners)CK(hipFree(p));ggml_backend_free(backend);
}
