// Actual GGML CONT-vs-direct top-k control. No production dispatch change.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <limits>
#define H(x) do{hipError_t e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));abort();}}while(0)
static uint32_t bits(float x){uint32_t u;memcpy(&u,&x,4);return u;}
static float value(size_t i){uint32_t x=uint32_t(i)*747796405u+2891336453u;x=((x>>((x>>28)+4))^x)*277803737u;x^=x>>22;return float(int(x%61)-30)/64.f;}
struct Fixture {
 ggml_backend_t b;ggml_context*c;ggml_backend_buffer_t buf;ggml_tensor *score,*selected[2],*other,*copy;
 ggml_cgraph *g[2],*score_only;std::vector<float> reference;std::vector<int32_t> selected_ref;std::vector<float> other_ref;int N,T,K;bool mapped;
 Fixture(ggml_backend_t backend,int n,int t,int k,bool owner_mapped,bool scorer):b(backend),N(n),T(t),K(k),mapped(owner_mapped){
 c=ggml_init({ggml_tensor_overhead()*48+ggml_graph_overhead_custom(48,false)*4,nullptr,true});assert(c);
 ggml_tensor *q=nullptr,*hw=nullptr,*keys=nullptr,*map=nullptr;
 if(scorer){constexpr int D=128,HEADS=32;q=ggml_new_tensor_3d(c,GGML_TYPE_F32,D,HEADS,T);hw=ggml_new_tensor_2d(c,GGML_TYPE_F32,HEADS,T);keys=ggml_new_tensor_2d(c,GGML_TYPE_F16,D,N);if(T<=128)map=ggml_new_tensor_1d(c,GGML_TYPE_I32,N);score=map?ggml_ds4_indexer_score_tokenwise_mapped(c,q,hw,keys,map,nullptr,129024,2):ggml_ds4_indexer_score_masked(c,q,hw,keys,nullptr,129024,2);assert(score->op==GGML_OP_DS4_INDEXER_SCORE&&score->view_src==nullptr);}
 else{score=ggml_new_tensor_2d(c,GGML_TYPE_F32,N,T);ggml_set_input(score);}
 assert(score->type==GGML_TYPE_F32&&ggml_is_contiguous(score));ggml_set_output(score);
 copy=ggml_cont(c,score);selected[0]=ggml_top_k(c,copy,K);selected[1]=ggml_top_k(c,score,K);other=ggml_sum_rows(c,score);ggml_set_output(other);
 for(int a=0;a<2;a++){ggml_set_output(selected[a]);g[a]=ggml_new_graph_custom(c,48,false);ggml_build_forward_expand(g[a],selected[a]);ggml_build_forward_expand(g[a],other);}
 score_only=ggml_new_graph_custom(c,48,false);ggml_build_forward_expand(score_only,score);
 if(mapped){size_t f,total;H(hipMemGetInfo(&f,&total));size_t got=ggml_backend_cuda_set_host_spill(0,f+(size_t(512)<<20),size_t(3)<<30);assert(got>0);}
 buf=ggml_backend_alloc_ctx_tensors(c,b);assert(buf);if(mapped){assert(ggml_backend_cuda_host_spill_bytes(0)>0);ggml_backend_cuda_set_host_spill(0,0,0);}
 assert(score->data!=copy->data&&score->data!=selected[0]->data&&score->data!=selected[1]->data);
 hipPointerAttribute_t attr{};H(hipPointerGetAttributes(&attr,score->data));printf("OWNER mapped=%d score_type=%d ptr_host=%p ptr_device=%p bytes=%zu buffer_bytes=%zu\n",mapped,int(attr.type),attr.hostPointer,attr.devicePointer,ggml_nbytes(score),ggml_backend_buffer_get_size(buf));if(mapped)assert(attr.hostPointer==score->data&&attr.devicePointer==score->data);
 if(scorer){std::vector<ggml_fp16_t> v(size_t(128)*32*T);for(size_t i=0;i<v.size();i++)v[i]=ggml_fp32_to_fp16(value(i));if(q->type==GGML_TYPE_F16)ggml_backend_tensor_set(q,v.data(),0,v.size()*2);else{std::vector<float>f(v.size());for(size_t i=0;i<f.size();i++)f[i]=ggml_fp16_to_fp32(v[i]);ggml_backend_tensor_set(q,f.data(),0,f.size()*4);}v.resize(size_t(128)*N);for(size_t i=0;i<v.size();i++)v[i]=ggml_fp32_to_fp16(value(i+17));ggml_backend_tensor_set(keys,v.data(),0,v.size()*2);std::vector<float>w(size_t(32)*T);for(size_t i=0;i<w.size();i++)w[i]=float(i%7+1)/16;ggml_backend_tensor_set(hw,w.data(),0,w.size()*4);std::vector<int32_t> m(N);for(int i=0;i<N;i++)m[i]=i;if(map)ggml_backend_tensor_set(map,m.data(),0,m.size()*4);compute(score_only);}
 else{std::vector<float> v(size_t(N)*T);for(int r=0;r<T;r++)for(int i=0;i<N;i++){float x=value(i);if(r==0)x=1;else if(r==1){switch(i%9){case 0:x=std::numeric_limits<float>::quiet_NaN();break;case 1:x=INFINITY;break;case 2:x=-INFINITY;break;case 3:x=-0.f;break;case 4:x=0.f;break;default:break;}}else if(r==2)x=float(i%17);v[size_t(r)*N+i]=x;}ggml_backend_tensor_set(score,v.data(),0,v.size()*4);}
 reference.resize(size_t(N)*T);ggml_backend_tensor_get(score,reference.data(),0,reference.size()*4);
 }
 void compute(ggml_cgraph*x){assert(ggml_backend_graph_compute(b,x)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(b);}
 void check(int a){std::vector<float> s(reference.size()),o(T);std::vector<int32_t> ids(size_t(K)*T);ggml_backend_tensor_get(score,s.data(),0,s.size()*4);assert(!memcmp(s.data(),reference.data(),s.size()*4));ggml_backend_tensor_get(selected[a],ids.data(),0,ids.size()*4);ggml_backend_tensor_get(other,o.data(),0,o.size()*4);for(auto id:ids)assert(id>=0&&id<N);if(selected_ref.empty()){selected_ref=ids;other_ref=o;}else{assert(ids==selected_ref);assert(!memcmp(o.data(),other_ref.data(),o.size()*4));}printf("CHECK arm=%d N=%d T=%d selected_words=%zu score_immutable_words=%zu second_consumer_words=%zu bitexact=1\n",a,N,T,ids.size(),s.size(),o.size());}
 void capture(int a){auto stream=(hipStream_t)ggml_backend_cuda_get_stream(b);hipGraph_t graph;hipGraphExec_t exec;H(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));assert(ggml_backend_graph_compute_async(b,g[a])==GGML_STATUS_SUCCESS);H(hipStreamEndCapture(stream,&graph));H(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));for(int r=0;r<2;r++){H(hipGraphLaunch(exec,stream));H(hipStreamSynchronize(stream));check(a);}H(hipGraphExecDestroy(exec));H(hipGraphDestroy(graph));}
 void qualify(bool timed){for(int a=0;a<2;a++){compute(g[a]);check(a);compute(g[a]);capture(a);}if(timed){auto stream=(hipStream_t)ggml_backend_cuda_get_stream(b);hipEvent_t start,end;H(hipEventCreate(&start));H(hipEventCreate(&end));for(int round=0;round<2;round++)for(int a:{0,1,1,0}){H(hipEventRecord(start,stream));auto t0=std::chrono::steady_clock::now();assert(ggml_backend_graph_compute_async(b,g[a])==GGML_STATUS_SUCCESS);H(hipEventRecord(end,stream));H(hipEventSynchronize(end));auto t1=std::chrono::steady_clock::now();float ms;H(hipEventElapsedTime(&ms,start,end));printf("TIME mapped=%d arm=%s N=%d T=%d whole_score_topk_plus_second_consumer_GPU_ms=%.9g CPU_wall_ms=%.9g\n",mapped,a?"direct":"cont",N,T,ms,std::chrono::duration<double,std::milli>(t1-t0).count());}H(hipEventDestroy(start));H(hipEventDestroy(end));for(int a=0;a<2;a++){compute(g[a]);check(a);}}}
 ~Fixture(){ggml_backend_buffer_free(buf);ggml_free(c);if(mapped)assert(ggml_backend_cuda_host_spill_bytes(0)==0);}
};
int main(int argc,char**argv){assert(argc==2&&!strcmp(argv[1],"--run"));setvbuf(stdout,nullptr,_IONBF,0);auto b=ggml_backend_cuda_init(0);assert(b);ggml_backend_cuda_set_graphs_disabled_override(true);if(getenv("DS41_TOPK_SCORE_ONLY")){Fixture f(b,65536,2048,512,false,true);puts("SCORE_ONLY one production-sized masked F32 score dispatch complete");return 0;}for(bool mapped:{false,true}){for(int n:{1024,2048,8192,65536}){Fixture f(b,n,4,512,mapped,false);f.qualify(false);}{Fixture f(b,2048,4,512,mapped,true);f.qualify(false);}Fixture f(b,65536,2048,512,mapped,true);f.qualify(true);}ggml_backend_free(b);puts("PASS all graph selections/source immutability/capture replays; no production edit");}
