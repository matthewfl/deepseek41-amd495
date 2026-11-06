// Private backend fusion qualification; public GGML APIs only.
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <dlfcn.h>
#include <string>
#include <vector>
using namespace luce::common;
static void need(bool v, const char *m) {
  if (!v)
    throw std::runtime_error(m);
}
static void H(hipError_t e) { need(e == hipSuccess, hipGetErrorString(e)); }
static std::vector<float> read(const std::string &p, size_t n) {
  std::ifstream f(p, std::ios::binary);
  need(bool(f), "weight open");
  std::vector<float> v(n);
  f.read((char *)v.data(), n * 4);
  need(size_t(f.gcount()) == n * 4, "weight bytes");
  for (float x : v)
    need(std::isfinite(x), "finite actual weight");
  return v;
}
static std::vector<float> get(ggml_tensor *t) {
  std::vector<float> v(ggml_nelements(t));
  ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
  return v;
}
static void compare(const std::vector<float> &a, const std::vector<float> &b, const char *name) {
  double e = 0, d = 0, mx = 0, scale = 0;
  need(a.size() == b.size(), "compare size");
  for (size_t i = 0; i < a.size(); ++i) {
    need(std::isfinite(a[i]) && std::isfinite(b[i]), "finite output");
    double z = double(a[i]) - b[i];
    e += z * z;
    d += double(a[i]) * a[i];
    mx = std::max(mx, std::abs(z));
    scale = std::max(scale, std::abs(double(a[i])));
  }
  printf("ORACLE %s words%zu NMSE%.12g maxabs%.12g maxsignal%.12g\n", name, a.size(), e / std::max(d, 1e-30),
         mx, scale);
  need(d > 0 && e / d < 1e-10 && mx < 2e-4 * std::max(scale, 1.), "unchanged HC oracle threshold");
}
int main(int argc,char**argv) {
 setvbuf(stdout,nullptr,_IONBF,0);
 try {
  need(argc==2 && std::getenv("DS41_HC_F32_BACKEND_RUN"),"reviewed optin");
  need(std::getenv("LUCE_DS41_HC_F32_RMS_DOT") && std::string(std::getenv("LUCE_DS41_HC_F32_RMS_DOT"))=="1","fusion fixed before init");
  need(std::getenv("LUCE_DS4_FUSE_COLLAPSE") && std::string(std::getenv("LUCE_DS4_FUSE_COLLAPSE"))=="1","public collapse policy");
  constexpr int K=20480,N=2048,D=5120; constexpr float eps=1e-6f;
  auto weights=read(std::string(argv[1])+"/hc_attn_fn.weight",K*24), bases=read(std::string(argv[1])+"/hc_attn_base.weight",24), scales=read(std::string(argv[1])+"/hc_attn_scale.weight",3);
  auto backend=ggml_backend_cuda_init(0); need(backend,"backend");
  ggml_backend_cuda_set_graphs_disabled_override(true);
  auto metadata=PinnedOwnerPool::create(8u<<20);
  auto bank=MandatoryWorkspaceBank::create_pinned(metadata,3ull<<30);
  auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,256u<<20);
  need(ggml_backend_cuda_set_workspace_provider(backend,provider),"provider");
  auto ctx=ggml_init({size_t(160)*ggml_tensor_overhead()+12*ggml_graph_overhead_custom(64,false),nullptr,true});need(ctx,"ctx");
  auto*r=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,N);auto*w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,24);ggml_set_name(w,"blk.0.hc_attn_fn.weight");
  auto*base=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,24);auto*prev=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,4,N);
  struct Arm {ggml_tensor* norm;ggml_tensor* mix;ggml_cgraph* graph;};
  auto build=[&](ggml_tensor*xx,ggml_tensor*ww,bool output,bool sibling,bool precision){
   Arm a; a.norm=ggml_rms_norm(ctx,xx,eps);if(output)ggml_set_output(a.norm);
   a.mix=ggml_mul_mat(ctx,ww,a.norm);if(precision)ggml_mul_mat_set_prec(a.mix,GGML_PREC_F32);
   a.graph=ggml_new_graph_custom(ctx,64,false);ggml_build_forward_expand(a.graph,a.mix);
   if(sibling){auto*t=ggml_scale(ctx,a.norm,1.01f);ggml_set_output(t);ggml_build_forward_expand(a.graph,t);}
   return a;
  };
  std::vector<Arm> arms;
  arms.push_back(build(r,w,true,false,false)); // OFF guard, stable graph identity
  arms.push_back(build(r,w,false,false,false)); // ON
  arms.push_back(build(r,w,false,true,false));
  auto*otherw=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,24);ggml_set_name(otherw,"blk.0.not_hc.weight");
  arms.push_back(build(r,otherw,false,false,false));
  arms.push_back(build(r,w,false,false,true));
  auto*shortx=ggml_view_2d(ctx,r,K,N-1,r->nb[1],0);arms.push_back(build(shortx,w,false,false,false));
  auto*halfweight=ggml_cast(ctx,w,GGML_TYPE_F16);ggml_set_name(halfweight,"blk.0.hc_attn_fn.weight");arms.push_back(build(r,halfweight,false,false,false));
  int32_t precision;memcpy(&precision,arms[1].mix->op_params,4);need(precision==GGML_PREC_DEFAULT,"gold PREC_DEFAULT");
  auto*inputmix=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,24,N);
  auto*pre=ggml_ds4_hc_pre(ctx,inputmix,base,r,4,20,scales[0],scales[1],scales[2]);
  auto*split=ggml_cont(ctx,ggml_view_2d(ctx,pre,24,N,pre->nb[1],size_t(D)*4));
  auto*collapse=ggml_ds4_hc_collapse(ctx,r,prev,4);
  auto*suffix=ggml_new_graph_custom(ctx,64,false);ggml_build_forward_expand(suffix,collapse);ggml_build_forward_expand(suffix,split);
  auto*buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);need(buffer,"buffer");
  for(auto*t:{w,otherw})ggml_backend_tensor_set(t,weights.data(),0,weights.size()*4);
  ggml_backend_tensor_set(base,bases.data(),0,bases.size()*4);
  std::vector<float> previous(N*4);for(size_t i=0;i<previous.size();++i)previous[i]=.2f+.03f*std::sin(double(i)*.019);
  ggml_backend_tensor_set(prev,previous.data(),0,previous.size()*4);
  auto stream=(hipStream_t)ggml_backend_cuda_get_stream(backend);
  auto execute=[&](int arm,bool complete){need(ggml_backend_graph_compute_async(backend,arms[arm].graph)==GGML_STATUS_SUCCESS,"backend stage");if(complete){H(hipMemcpyAsync(inputmix->data,arms[arm].mix->data,N*24*4,hipMemcpyDeviceToDevice,stream));need(ggml_backend_graph_compute_async(backend,suffix)==GGML_STATUS_SUCCESS,"suffix");}H(hipGetLastError());};
  auto poison=[&](int arm){for(auto*t:{arms[arm].mix,split,collapse})H(hipMemsetAsync(t->data,0xff,ggml_nbytes(t),stream));};
  std::vector<float>x(size_t(K)*N);
  auto setinput=[&](float amplitude,unsigned salt){for(size_t i=0;i<x.size();++i){uint32_t z=(uint32_t(i)+salt)*747796405u+2891336453u;z=((z>>((z>>28)+4))^z)*277803737u;x[i]=amplitude*float(int((z^(z>>22))&65535)-32768)/32768.f;}ggml_backend_tensor_set(r,x.data(),0,x.size()*4);};
  auto check=[&](float amplitude){
   poison(0);execute(0,true);ggml_backend_synchronize(backend);auto refmix=get(arms[0].mix),refsplit=get(split),refcollapse=get(collapse);
   poison(1);execute(1,true);ggml_backend_synchronize(backend);auto actual=get(arms[1].mix);
   compare(refmix,actual,"backend_all24_mix");compare(refsplit,get(split),"backend_Sinkhorn_split");need(refcollapse==get(collapse),"previous collapse exact");
   double errors[2]={},energy=0;
   for(int spot=0;spot<128;++spot){int token=(spot*67+3)%N,row=(spot*131+7)%24,kprobe=(spot*137+11)%K;double ss=0,dot=0,sumabs=0;for(int k=0;k<K;++k){double a=x[size_t(token)*K+k],b=weights[size_t(row)*K+k];ss+=a*a;dot+=a*b;sumabs+=std::abs(a*b);}double factor=1/std::sqrt(ss/K+eps),truth=dot*factor;float nv;ggml_backend_tensor_get(arms[0].norm,&nv,(size_t(token)*K+kprobe)*4,4);double normtruth=x[size_t(token)*K+kprobe]*factor;need(std::isfinite(nv)&&std::abs(nv-normtruth)<2e-5*std::max(1.,std::abs(normtruth)),"OFF normalized CPU spot");size_t ix=size_t(token)*24+row;for(int a=0;a<2;++a){double err=(a?actual[ix]:refmix[ix])-truth;errors[a]+=err*err;double gamma=(K*std::ldexp(1.,-24))/(1-K*std::ldexp(1.,-24));need(std::abs(err)<=4*gamma*(sumabs*factor+std::abs(truth))+1e-12,"conditional F32 envelope");}energy+=truth*truth;}
   printf("FP64 amplitude%.9g OFF_NMSE%.12g ON_NMSE%.12g spots128\n",amplitude,errors[0]/energy,errors[1]/energy);need(errors[0]/energy<1e-10&&errors[1]/energy<1e-10,"FP64 threshold");need(get(r)==x,"immutable residual");
  };
  for(float amp:{1.f,1e-6f,1e8f}){setinput(amp,0);check(amp);}
  // Inspect actual backend kernel nodes, rather than assuming the opt-in matched.
  void *symbols[2]={dlsym(RTLD_DEFAULT,"ds4_hc_f32_partial"),dlsym(RTLD_DEFAULT,"ds4_hc_f32_finish")};
  void *functions[2]={}; const char* expected_names[2]={"ds4_hc_f32_partial","ds4_hc_f32_finish"};
  for(int i=0;i<2;++i){need(symbols[i],"registered kernel D symbol");void* stub=nullptr;std::memcpy(&stub,symbols[i],sizeof(stub));need(stub,"nonnull stub pointer");functions[i]=symbols[i];need(functions[i],"registered nonnull Dsymbol key");const char*name=hipKernelNameRefByPtr(functions[i],stream);printf("QUALIFIED_FUNCTION symbol%s data_address%p registered_key%p name%s\n",expected_names[i],symbols[i],functions[i],name?name:"UNNAMED");printf("STUB_METADATA %s stub%p\n",expected_names[i],stub);need(name&&std::strcmp(name,expected_names[i])==0,"exact registered kernel name");}
  need(functions[0]!=functions[1],"distinct kernel functions");
  auto countfusion=[&](hipGraph_t graph){size_t n=0;H(hipGraphGetNodes(graph,nullptr,&n));std::vector<hipGraphNode_t>nodes(n);H(hipGraphGetNodes(graph,nodes.data(),&n));int hits[2]={},unnamed=0;for(auto node:nodes){hipGraphNodeType type;H(hipGraphNodeGetType(node,&type));if(type==hipGraphNodeTypeKernel){hipKernelNodeParams params{};H(hipGraphKernelNodeGetParams(node,&params));const char*name=hipKernelNameRefByPtr(params.func,stream);printf("KERNEL_NODE func%p name%s\n",params.func,name?name:"UNNAMED_EXTERNAL");unnamed+=!name;for(int i=0;i<2;++i)hits[i]+=params.func==functions[i];}}printf("IDENTITY partial%d finish%d unnameable_external%d\n",hits[0],hits[1],unnamed);need(hits[0]==hits[1],"both exact fusion functions");return hits[0];};
  setinput(1,0);
  for(int arm=0;arm<int(arms.size());++arm){execute(arm,false);ggml_backend_synchronize(backend);hipGraph_t graph;hipGraphExec_t exec;H(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));execute(arm,arm==1);H(hipStreamEndCapture(stream,&graph));int hits=countfusion(graph);printf("GUARD arm%d fusion_hits%d expected%d scratchbytes1638400 used%zu physical%zu\n",arm,hits,int(arm==1),bank->snapshot().used,bank->snapshot().physical);need(hits==int(arm==1),"actual fusion kernel positive/negative guard");H(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
   for(int repeat=0;repeat<2;++repeat){std::vector<float> expected_split,expected_collapse;if(arm==1){setinput(1,unsigned(repeat+1));check(1);expected_split=get(split);expected_collapse=get(collapse);H(hipMemsetAsync(split->data,0xff,ggml_nbytes(split),stream));H(hipMemsetAsync(collapse->data,0xff,ggml_nbytes(collapse),stream));}H(hipMemsetAsync(arms[arm].mix->data,0xff,ggml_nbytes(arms[arm].mix),stream));H(hipGraphLaunch(exec,stream));H(hipStreamSynchronize(stream));auto observed=get(arms[arm].mix);for(float v:observed)need(std::isfinite(v),"guard/capture finite");if(arm==1){compare(get(arms[0].mix),observed,"changed_input_capture_mix");compare(expected_split,get(split),"changed_input_capture_split");need(expected_collapse==get(collapse),"changed input captured collapse exact");}}
   H(hipGraphExecDestroy(exec));H(hipGraphDestroy(graph));
  }
  setinput(1,0);check(1);
  for(bool complete:{false,true}){for(int arm:{0,1}){execute(arm,complete);ggml_backend_synchronize(backend);}for(int arm:{0,1,1,0,0,1,1,0}){hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));auto begin=std::chrono::steady_clock::now();H(hipEventRecord(a,stream));for(int i=0;i<32;++i)execute(arm,complete);H(hipEventRecord(b,stream));H(hipEventSynchronize(b));float ms;H(hipEventElapsedTime(&ms,a,b));double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();printf("WINDOW complete%d arm%d calls32 event_ms%.9g CPU_batch_ms%.9g CPU_mean_ms%.9g\n",int(complete),arm,ms/32,wall,wall/32);H(hipEventDestroy(a));H(hipEventDestroy(b));}}
  check(1);need(get(w)==weights&&get(otherw)==weights&&get(base)==bases&&get(prev)==previous,"immutable weights/coeffs");
  ggml_backend_synchronize(backend);ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_cuda_trim_pool(backend);need(ggml_backend_cuda_clear_workspace_provider(0,provider),"detach");ggml_backend_free(backend);provider->context_destroyed();need(bank->snapshot().used==0,"refund");puts("ALL_CHECKS_PASS backend_F32_HC actual_kernel_capture_guards");return 0;
 }catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
