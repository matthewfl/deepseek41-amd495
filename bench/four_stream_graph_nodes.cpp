// Metadata-only screen. No backend initialization, checkpoint payload reads,
// GPU allocation, kernel execution or replay admission occurs here.
#include "deepseek4/prepared_model_descriptors.h"
#include "deepseek4/deepseek4_internal.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace luce::common;
int main(int argc,char **argv){
 if(argc!=3){fprintf(stderr,"usage: %s prepared-target.gguf checkpoint.sqlite\n",argv[0]);return 2;}
 setvbuf(stdout,nullptr,_IONBF,0);
 for(const char *key:{"LUCE_DS41_PAGED_MAP_BUCKETS","LUCE_DS41_SHARE_PAGED_MAP_INPUTS",
 "LUCE_DS41_INDEXER_DIRECT_PAGED_B","GGML_CUDA_EAGER_POOL_ARENA","GGML_CUDA_EAGER_REPLAY",
 "LUCE_DS4_FUSE_ROUTER","LUCE_DS41_HIP_BLOCKING_WAIT","LUCE_DS41_STATIC_NORM_MIRRORS",
 "LUCE_DS41_BATCHED_VOCAB","GGML_CUDA_MLA_STREAM_TOPK","GGML_CUDA_MLA_STREAM_WMMA"})setenv(key,"1",1);
 setenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS","5",1);
 setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS","1",1);
 for(int context:{131072,401408}){
  PreparedModelDescriptorRequest request;request.slots=4;request.max_context=context;
  request.physical_blocks=4*((context+127)/128);
  request.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
  auto owner=PreparedModelDescriptors::load(argv[1],argv[2],request);
  const auto &w=owner->weights();auto &cache=owner->cache();
  const int stride=(context+127)/128;const int32_t slots[]{0,1,2,3};
  std::vector<int32_t> tables(4*stride);
  for(int lane=0;lane<4;++lane)for(int p=0;p<stride;++p)tables[lane*stride+p]=lane*stride+p;
  for(int start:{131068,131069,context-2,context-1}){
   int64_t positions[]{start,start,start,start};
   std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(w.n_layer);
   for(int il=0;il<w.n_layer;++il)
    assert(prepare_deepseek4_gathered_lane_rows(slots,positions,4,tables.data(),stride,
      request.physical_blocks,w.compress_ratios[il],rows[il]));
   auto inputs=owner->verification_inputs();inputs.bucket_history=false;inputs.mapped_buckets=true;
   auto result=deepseek4_size_paged_verification(w,cache,rows,ggml_backend_cpu_buffer_type(),inputs);
   printf("context=%d position=%d rows=4 layers=%d graph_nodes=%zu adaptive_ffn_nodes=%zu arena=%zu metadata_used=%zu scratch=%zu scratch_complete=%d reason=%s\n",
    context,start,w.n_layer,result.graph_nodes,result.adaptive_ffn_nodes,result.arena_bytes,
    result.metadata_used_bytes,result.kernel_scratch.total_charge,result.kernel_scratch.complete,
    result.kernel_scratch.reason.c_str());
  }
 }
}
