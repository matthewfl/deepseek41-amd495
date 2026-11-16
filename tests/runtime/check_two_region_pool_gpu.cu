// Standalone model-free lifetime/physical-bound fixture. Compile the changed
// host backend TU into the fixture; existing pool virtual ABI stays unchanged.
#include "ggml-cuda/ggml-cuda.cu"
#include "common/mandatory_workspace_cuda_provider.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main(){
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);constexpr size_t MiB=1u<<20,B=48*MiB;
 auto backend=ggml_backend_cuda_init(0);assert(backend);auto metadata=PinnedOwnerPool::create();
 auto bank=MandatoryWorkspaceBank::create_pinned(metadata,B+2*MiB);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata,bank,MiB,metadata);
 assert(ggml_backend_cuda_set_workspace_provider(backend,provider));
 auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,B);assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
 auto &ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);auto &pool=ctx.pool();
 setenv("LUCE_Q8_MEMO","1",1);
 // Exercise the actual producer on a two-matmul graph (shared activation).
 // Its retained bound deliberately sums both possible memo misses.
 auto gc=ggml_init({1u<<20,nullptr,true});assert(gc);
 auto w=ggml_new_tensor_2d(gc,GGML_TYPE_Q8_0,256,128);
 auto input=ggml_new_tensor_2d(gc,GGML_TYPE_F32,256,1);
 auto x=ggml_scale(gc,input,1.0f);
 auto a0=ggml_mul_mat(gc,w,x),a1=ggml_mul_mat(gc,w,x);
 auto gf=ggml_new_graph(gc);ggml_build_forward_expand(gf,a0);ggml_build_forward_expand(gf,a1);
 ggml_cuda_graph_pool_estimate bound{};
 assert(ggml_backend_cuda_size_graph_pool(ggml_backend_get_default_buffer_type(backend),gf,&bound));
 assert(bound.retained_charge>0 && bound.retained_charge%4096==0);
 auto f0=ggml_cuda_size_matrix_pool(a0,0); // device zero, actual dispatch qualification
 assert(f0.supported && bound.retained_charge==2*f0.retained_charge);
 auto buf=ggml_backend_alloc_ctx_tensors_from_buft(gc,ggml_backend_get_default_buffer_type(backend));assert(buf);
 ggml_cuda_pool_begin_eager_graph(pool,bound.transient_charge,bound.retained_charge,true);
 void *q8=nullptr;int padded=0;
 ggml_cuda_q8_memo_for_producer(ctx,gf,0,&q8,&padded);
 assert(q8 && padded==GGML_PAD(256,MATRIX_ROW_PADDING) && ctx.luce_q8_memo.size()==1);
 assert(ctx.luce_q8_memo.back().buf->actual_size==f0.retained_charge);
 assert(hipStreamSynchronize(ctx.stream())==hipSuccess);
 ctx.luce_q8_memo.clear();
 ggml_backend_buffer_free(buf);
 printf("producer transient=%zu retained=%zu per_memo=%zu\n",bound.transient_charge,bound.retained_charge,f0.retained_charge);
 ggml_free(gc);
 std::unique_ptr<ggml_cuda_pool_alloc<char>> memo;
 void *physical_first=nullptr;
 for(int graph=0;graph<10;graph++){
  memo.reset(); // exact same retirement order as graph_compute's memo clear
  ggml_cuda_pool_begin_eager_graph(pool,32*MiB,16*MiB,true);
  memo=std::make_unique<ggml_cuda_pool_alloc<char>>(pool,4*MiB,ggml_cuda_pool_alloc<char>::lifetime::retained);
  assert(hipMemsetAsync(memo->get(),graph+1,64,ctx.stream())==hipSuccess);
  for(int op=0;op<4;op++){
   ggml_cuda_pool_alloc<char>a(pool,6*MiB),b(pool,3*MiB);
   assert(a.get()!=memo->get()&&b.get()!=memo->get());
   assert(hipMemcpyAsync(a.get(),memo->get(),64,hipMemcpyDeviceToDevice,ctx.stream())==hipSuccess);
   char output[64];assert(hipMemcpyAsync(output,a.get(),64,hipMemcpyDeviceToHost,ctx.stream())==hipSuccess);
   assert(hipStreamSynchronize(ctx.stream())==hipSuccess);for(char x:output)assert(x==graph+1);
   if(!physical_first)physical_first=a.get();else assert(physical_first==a.get());
   bool refused=false;try{ggml_cuda_pool_begin_eager_graph(pool,32*MiB,16*MiB,true);}catch(const std::logic_error&){refused=true;}assert(refused);
  }
  ggml_cuda_eager_pool_stats s{};assert(ggml_backend_cuda_get_eager_pool_stats(backend,&s));
  assert(s.limit==B&&s.physical_charge==B&&s.peak_charge==B&&s.evicted_charge==0&&s.oversized_skipped==0);
  assert(s.active_charge==ggml_cuda_pool_cold_charge(4*MiB));assert(bank->snapshot().physical==B);
 }
 memo.reset();
 // Reuse without a CPU fence is safe because all readers/writers are stream0 ordered.
 char *pinned=nullptr;assert(hipHostMalloc(&pinned,64)==hipSuccess);
 {ggml_cuda_pool_alloc<char>a(pool,MiB);
  assert(hipMemsetAsync(a.get(),37,64,ctx.stream())==hipSuccess);
  assert(hipMemcpyAsync(pinned,a.get(),64,hipMemcpyDeviceToHost,ctx.stream())==hipSuccess);}
 {ggml_cuda_pool_alloc<char>a(pool,MiB);assert(hipMemsetAsync(a.get(),91,64,ctx.stream())==hipSuccess);}
 assert(hipStreamSynchronize(ctx.stream())==hipSuccess);for(int i=0;i<64;i++)assert(pinned[i]==37);
 assert(hipHostFree(pinned)==hipSuccess);
 bool overflow=false;try{ggml_cuda_pool_alloc<char>too_large(pool,33*MiB);}catch(const std::bad_alloc&){overflow=true;}assert(overflow);
 // Unsupported graph: fence and retire the arena before legacy can allocate.
 ggml_cuda_pool_begin_eager_graph(pool,0,0,false);assert(!ggml_cuda_pool_eager_arena_active(pool));assert(!bank->snapshot().physical);
 {ggml_cuda_pool_alloc<char>legacy(pool,MiB);assert(legacy.get());}
 ggml_cuda_pool_begin_eager_graph(pool,32*MiB,16*MiB,true);
 {ggml_cuda_pool_alloc<char>a(pool,MiB);assert(a.get());}
 // Zero live allocations is insufficient while the graph scope still owns
 // the arena's contract. After ending it, resize retires real backing first.
 ggml_cuda_eager_pool_stats before_resize{};
 assert(ggml_backend_cuda_get_eager_pool_stats(backend,&before_resize));
 assert(!before_resize.active_charge && before_resize.physical_charge==B);
 assert(!ggml_backend_cuda_resize_eager_pool_budget(backend,B,B/2));
 assert(bank->snapshot().physical==B);
 ggml_cuda_pool_end_eager_graph(pool);
 assert(ggml_backend_cuda_resize_eager_pool_budget(backend,B,B/2));
 ggml_cuda_eager_pool_stats resized{};
 assert(ggml_backend_cuda_get_eager_pool_stats(backend,&resized));
 assert(resized.limit==B/2 && !resized.active_charge && !resized.physical_charge);
 assert(bank->snapshot().capacity==B+2*MiB && !bank->snapshot().physical);
 ggml_cuda_pool_begin_eager_graph(pool,16*MiB,8*MiB,true);
 {ggml_cuda_pool_alloc<char>a(pool,MiB);assert(a.get());}
 assert(bank->snapshot().physical==B/2);
 ggml_cuda_pool_end_eager_graph(pool);
 assert(ggml_backend_cuda_resize_eager_pool_budget(backend,B/2,B));
 assert(!bank->snapshot().physical);
 assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));assert(!bank->snapshot().physical);
 assert(ggml_backend_cuda_set_workspace_provider(backend,nullptr));ggml_backend_free(backend);
 puts("PASS two-region actual pool, stable backing, retained separation, graph retirement, unsupported fallback and unchanged cap");
}
