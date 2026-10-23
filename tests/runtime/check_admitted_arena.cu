// Real graph_compute + separately compiled MMVQ and BF16 conversion kernels.
#include "common.cuh"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-backend-impl.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cstring>
#include "ggml-cuda/pool-sizing.h"
#include "ggml-cuda/unary.cuh"
using namespace luce::common;
int main() {
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);setenv("LUCE_Q8_MEMO","1",1);
 constexpr size_t MiB=1u<<20,cap=8*MiB;
 auto backend=ggml_backend_cuda_init(0);assert(backend);
 auto metadata=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(metadata,64*MiB);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata,bank,MiB,metadata);
 assert(ggml_backend_cuda_set_workspace_provider(backend,provider));
 auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,cap);
 assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
 auto &ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);
 // HC-boundary fusion requires an F16 fn matrix. Such a graph is currently
 // producer-incomplete, so its hidden memo cannot execute inside the arena.
 // Keep this coverage boundary explicit instead of expanding F16 admission.
 {auto c=ggml_init({1u<<20,nullptr,true});
  auto fn=ggml_new_tensor_2d(c,GGML_TYPE_F16,5120*4,24);
  auto state=ggml_new_tensor_2d(c,GGML_TYPE_F32,5120*4,3);
  auto mix=ggml_mul_mat(c,fn,state);auto g=ggml_new_graph(c);ggml_build_forward_expand(g,mix);
  ggml_cuda_graph_pool_estimate uncovered{};
  assert(!ggml_backend_cuda_size_graph_pool(ggml_backend_get_default_buffer_type(backend),g,&uncovered));
  assert(!uncovered.complete && uncovered.unsupported_nodes>0);ggml_free(c);}
 // Exact warmup regression: SwiGLU hidden2304 pads to2560 q8 columns,
 // giving the observed2880-byte unused memo before a native MXFP8 down.
 for(int columns:{1,3,33}) {
  const int nout=columns==1?5120:128; // exact failing down geometry for q1
  auto gc=ggml_init({1u<<20,nullptr,true});assert(gc);
  auto gate=ggml_new_tensor_2d(gc,GGML_TYPE_F32,2304,columns);
  auto up=ggml_new_tensor_2d(gc,GGML_TYPE_F32,2304,columns);
  auto glu=ggml_swiglu_ds4_split(gc,gate,up,7.f);
  auto w=ggml_new_tensor_2d(gc,GGML_TYPE_MXFP8,2304,nout);
  auto out=ggml_mul_mat(gc,w,glu);auto graph=ggml_new_graph(gc);ggml_build_forward_expand(graph,out);
  ggml_cuda_graph_pool_estimate estimate{};
  assert(ggml_backend_cuda_size_graph_pool(ggml_backend_get_default_buffer_type(backend),graph,&estimate));
  assert(!estimate.retained_charge && estimate.total_charge<=cap);
  auto buf=ggml_backend_alloc_ctx_tensors_from_buft(gc,ggml_backend_get_default_buffer_type(backend));assert(buf);
  std::vector<float> g(2304*columns),u(g.size()),wf(2304*nout);
  for(size_t i=0;i<g.size();i++){g[i]=float(int(i%97)-48)*.03125f;u[i]=float(int(i%53)-26)*.0625f;}
  for(size_t i=0;i<wf.size();i++)wf[i]=float(int(i%11)-5)*.03125f;
  std::vector<char> qw(ggml_nbytes(w));assert(ggml_quantize_chunk(GGML_TYPE_MXFP8,wf.data(),qw.data(),0,nout,2304,nullptr)==qw.size());
  ggml_backend_tensor_set(gate,g.data(),0,g.size()*4);ggml_backend_tensor_set(up,u.data(),0,u.size()*4);ggml_backend_tensor_set(w,qw.data(),0,qw.size());
  // Legacy write-along kernel is an independent arithmetic reference for
  // the same float SwiGLU output; its q8 side output is deliberately unused.
  setenv("GGML_CUDA_EAGER_POOL_ARENA","0",1);
  {ggml_cuda_pool_alloc<char> q8(ctx.pool(),size_t(columns)*2880);
   ggml_cuda_op_swiglu_ds4(ctx,glu,q8.get(),2560);ggml_backend_synchronize(backend);}
  std::vector<float> reference_glu(g.size());ggml_backend_tensor_get(glu,reference_glu.data(),0,reference_glu.size()*4);
  std::vector<float> reference_output;
  const bool reproduce=std::getenv("DS41_UNUSED_Q8_REPRO")!=nullptr;
  for(int mode:{0,1,1,0}) {
   setenv("GGML_CUDA_EAGER_POOL_ARENA",mode?"1":"0",1);
   bool failed=false;try{assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);}
   catch(const std::bad_alloc&){failed=true;}
   if(reproduce && mode==1){assert(failed && columns==1);puts("REPRODUCED unused MXFP8 producer memo request2880 with declared M0");return 0;}
   assert(!failed);ggml_backend_synchronize(backend);
   std::vector<float> actual_glu(g.size()),actual_out(nout*columns);
   ggml_backend_tensor_get(glu,actual_glu.data(),0,actual_glu.size()*4);ggml_backend_tensor_get(out,actual_out.data(),0,actual_out.size()*4);
   assert(actual_glu==reference_glu);for(float v:actual_out)assert(std::isfinite(v));
   if(reference_output.empty())reference_output=actual_out;else assert(reference_output==actual_out);
   if(reproduce){assert(ctx.luce_q8_memo.size()==1);assert(ctx.luce_q8_memo.back().buf->actual_size>=2880);}
   else assert(ctx.luce_q8_memo.empty());
  }
  ggml_backend_cuda_trim_pool(backend);ggml_backend_buffer_free(buf);ggml_free(gc);
  printf("PASS SwiGLU2304 to MXFP8 columns%d no unused memo, exact write-along float reference and arena OFF/ON\n",columns);
 }
 for(auto type:{GGML_TYPE_Q8_0,GGML_TYPE_MXFP8}) {
  const int columns=type==GGML_TYPE_Q8_0?2:33;
  auto gc=ggml_init({1u<<20,nullptr,true});assert(gc);
  auto w=ggml_new_tensor_2d(gc,type,256,128);
  auto x=ggml_new_tensor_2d(gc,GGML_TYPE_F32,256,columns);
  auto a=ggml_mul_mat(gc,w,x),b=ggml_mul_mat(gc,w,x),out=ggml_add(gc,a,b);
  auto gf=ggml_new_graph(gc);ggml_build_forward_expand(gf,out);
  auto fallback=ggml_cumsum(gc,x);auto unsupported=ggml_new_graph(gc);ggml_build_forward_expand(unsupported,fallback);
  ggml_cuda_graph_pool_estimate bound{};
  assert(ggml_backend_cuda_size_graph_pool(ggml_backend_get_default_buffer_type(backend),gf,&bound));
  assert(bound.total_charge<=cap);
  if(type==GGML_TYPE_Q8_0)assert(bound.retained_charge>0);else assert(bound.transient_charge>0);
  ggml_cuda_graph_pool_estimate unknown{};assert(!ggml_backend_cuda_size_graph_pool(ggml_backend_get_default_buffer_type(backend),unsupported,&unknown));
  auto buffer=ggml_backend_alloc_ctx_tensors_from_buft(gc,ggml_backend_get_default_buffer_type(backend));assert(buffer);
  std::vector<float> weights(256*128,1.f),input(256*columns);
  for(int col=0;col<columns;col++)for(int k=0;k<256;k++)input[col*256+k]=float(col+1);
  std::vector<char> quantized(ggml_nbytes(w));
  assert(ggml_quantize_chunk(type,weights.data(),quantized.data(),0,128,256,nullptr)==quantized.size());
  ggml_backend_tensor_set(w,quantized.data(),0,quantized.size());ggml_backend_tensor_set(x,input.data(),0,input.size()*sizeof(float));
  // Compare the baseline against the actual stored weights, rather than
  // assuming quantizing literal 1 preserves it exactly. MMVQ also quantizes
  // activations; allow its normal q8 rounding here, independently of the
  // strict bit-for-bit arena ON/OFF comparison below.
  std::vector<float> dequantized(weights.size());
  ggml_get_type_traits(type)->to_float(quantized.data(),dequantized.data(),dequantized.size());
  std::vector<double> row_sums(128);
  for(int n=0;n<128;n++)for(int k=0;k<256;k++)row_sums[n]+=dequantized[n*256+k];
  std::vector<float> reference;
  // Start unset to verify the actual default; then reuse and disable the arena.
  for(int mode:{-1,1,1,0}) {
   if(mode<0)unsetenv("GGML_CUDA_EAGER_POOL_ARENA");else setenv("GGML_CUDA_EAGER_POOL_ARENA",mode?"1":"0",1);
   assert(ggml_backend_graph_compute(backend,gf)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);
   std::vector<float> output(128*columns);ggml_backend_tensor_get(out,output.data(),0,output.size()*sizeof(float));
   for(int col=0;col<columns;col++)for(int n=0;n<128;n++) {
    const double expected=2*row_sums[n]*(col+1);
    const double tolerance=0.02+0.002*std::abs(expected);
    if(!std::isfinite(output[col*128+n]) || std::abs(output[col*128+n]-expected)>tolerance) {
     fprintf(stderr,"arena numeric failure type=%s mode=%d col=%d row=%d actual=%.9g dequant_expected=%.12g tolerance=%.9g\n",
       ggml_type_name(type),mode,col,n,output[col*128+n],expected,tolerance);
     assert(false);
    }
   }
   if(reference.empty())reference=output;else {
    if(reference!=output)for(size_t i=0;i<output.size();i++)if(reference[i]!=output[i]) {
     fprintf(stderr,"arena equality failure type=%s mode=%d index=%zu legacy=%.9g actual=%.9g\n",
       ggml_type_name(type),mode,i,reference[i],output[i]);break;
    }
    assert(reference==output);
   }
   assert(ggml_cuda_pool_eager_arena_active(ctx.pool())==(mode==1));
   ggml_cuda_eager_pool_stats stats{};assert(ggml_backend_cuda_get_eager_pool_stats(backend,&stats));
   assert(stats.physical_charge<=cap && stats.active_charge<=bound.retained_charge);
   if(mode==1)assert(stats.physical_charge==cap);
   if(type==GGML_TYPE_Q8_0)assert(ctx.luce_q8_memo.empty()==(mode==1));
  }
  // Regression: an external helper must not inherit the previous graph's
  // much smaller transient envelope. Its allocation uses fenced legacy mode.
  setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
  assert(ggml_backend_graph_compute(backend,gf)==GGML_STATUS_SUCCESS);
  {ggml_cuda_pool_alloc<char> external(ctx.pool(),MiB);assert(external.get());}
  assert(!ggml_cuda_pool_eager_arena_active(ctx.pool()));
  setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
  assert(ggml_backend_graph_compute(backend,gf)==GGML_STATUS_SUCCESS);
  assert(ggml_cuda_pool_eager_arena_active(ctx.pool()));
  assert(ggml_backend_graph_compute(backend,unsupported)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);
  assert(!ggml_cuda_pool_eager_arena_active(ctx.pool()));
  ggml_backend_cuda_trim_pool(backend);ggml_backend_buffer_free(buffer);ggml_free(gc);
  printf("PASS admitted arena real graph type=%s transient=%zu retained=%zu default/1/1/0 exact, unsupported fallback\n",ggml_type_name(type),bound.transient_charge,bound.retained_charge);
 }
 assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));ggml_backend_free(backend);
 assert(ggml_backend_cuda_clear_workspace_provider(0,provider));provider->context_destroyed();assert(!bank->snapshot().used);
}
