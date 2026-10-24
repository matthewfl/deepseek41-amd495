// Model-free actual backend copy + full CPU map preparation component screen.
#define DS41_MAP_COMPONENT
#include "screen_paged_map_metadata.cpp"
#include "ggml-cuda.h"
#include <hip/hip_runtime.h>
#include <cstring>
int main(){setvbuf(stdout,nullptr,_IOLBF,0);
 auto backend=ggml_backend_cuda_init(0);assert(backend);
 constexpr size_t capacity=16u<<20;int32_t *pinned=nullptr;
 assert(hipHostMalloc((void**)&pinned,capacity*4,hipHostMallocMapped|hipHostMallocNonCoherent)==hipSuccess);
 auto ctx=ggml_init({16*ggml_tensor_overhead(),nullptr,true});assert(ctx);
 auto tensor=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,capacity);ggml_set_input(tensor);
 auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
 puts("q,mode,prepare_fill_us,actual_backend_upload_us,total_wall_us,logical_upload_bytes");
 for(int q=1;q<=5;++q){std::vector<int32_t> tables(q*stride);for(int t=0;t<q;++t)for(uint32_t p=0;p<stride;++p)tables[size_t(t)*stride+p]=int32_t((p*197+t*13)%blocks);
  for(bool compact:{false,true}){auto s=build(q,65536,compact,tables,nullptr,pinned,capacity);ggml_backend_tensor_set(tensor,pinned,0,s.bytes);ggml_backend_synchronize(backend);std::vector<int32_t> read(s.bytes/4);ggml_backend_tensor_get(tensor,read.data(),0,s.bytes);assert(!std::memcmp(read.data(),pinned,s.bytes));}
  double prep[2]{},upload[2]{},wall[2]{};size_t bytes[2]{};int count[2]{};
  for(int trial=0;trial<12;++trial){const bool compact=(trial%4==1||trial%4==2);const auto begin=Clock::now();
   auto s=build(q,65536,compact,tables,nullptr,pinned,capacity);const auto packed=Clock::now();
   ggml_backend_tensor_set(tensor,pinned,0,s.bytes);ggml_backend_synchronize(backend);const auto end=Clock::now();
   prep[compact]+=std::chrono::duration<double,std::micro>(packed-begin).count();upload[compact]+=std::chrono::duration<double,std::micro>(end-packed).count();wall[compact]+=std::chrono::duration<double,std::micro>(end-begin).count();bytes[compact]=s.bytes;++count[compact];
  }
  for(int mode=0;mode<2;++mode)printf("%d,%s,%.3f,%.3f,%.3f,%zu\n",q,mode?"ratio-shared-model":"current-copy-fill",prep[mode]/count[mode],upload[mode]/count[mode],wall[mode]/count[mode],bytes[mode]);
 }
 ggml_backend_buffer_free(buffer);ggml_free(ctx);assert(hipHostFree(pinned)==hipSuccess);ggml_backend_free(backend);
 puts("actual backend upload bit-exact; CPU shared-map mode is a traffic bound, not serving TPS");
}
