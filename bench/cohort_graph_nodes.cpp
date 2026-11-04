// Metadata-only actual-model topology/signature-bound screen. No backend
// initialization, GPU allocation, model payload loading or capture admission.
#include "deepseek4/deepseek4_graph.cpp"
#include "ggml-cuda/eager-replay-limits.h"
#include <unordered_set>
#include "deepseek4/paged_mtp_target_memory.h"
#include "deepseek4/prepared_model_descriptors.h"
#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/paged_mtp_cohort_graph_inputs.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cassert>
using namespace luce::common;
// Same signature field visitation as the backend. Upper-bound every pointer
// by10 varint bytes and each reversible64-byte block by66 bytes, including
// device-populated op_params. Other scalar extents/strides are metadata-exact.
static size_t signature_upper_bound(const ggml_cgraph &graph) {
 size_t bytes=90;std::unordered_set<const ggml_tensor*> seen;
 const auto number=[&](uint64_t value){do{++bytes;value>>=7;}while(value);};
 const auto tensor=[&](const ggml_tensor *t){bytes+=10;if(!t)return;
  const bool fresh=seen.insert(t).second;number(fresh?1:0);if(!fresh)return;
  bytes+=30;number(t->type);number(t->op);number(t->flags);
  for(int i=0;i<GGML_MAX_DIMS;++i)number(uint64_t(t->ne[i]));
  for(int i=0;i<GGML_MAX_DIMS;++i)number(uint64_t(t->nb[i]));
  bytes+=66+10;number(t->view_offs);bytes+=66;
 };
 for(int i=0;i<graph.n_nodes;++i){const auto*n=graph.nodes[i];tensor(n);uint64_t mask=0;
  for(int j=0;j<GGML_MAX_SRC;++j)if(n->src[j])mask|=uint64_t(1)<<j;
  number(mask);for(const auto*source:n->src)if(source)tensor(source);
 }
 extern char **environ;for(char **e=environ;*e;++e)
  if(!std::strncmp(*e,"GGML_",5)||!std::strncmp(*e,"LUCE_",5)){size_t n=std::strlen(*e)+1;number(n);bytes+=n;}
 return bytes;
}
int main(int argc,char**argv){if(argc!=3){std::fprintf(stderr,"usage: %s prepared-target.gguf checkpoint.sqlite\n",argv[0]);return 2;}setvbuf(stdout,nullptr,_IONBF,0);
 PreparedModelDescriptorRequest request;request.slots=4;request.max_context=401408;request.physical_blocks=4*(401408/128);
 request.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
 auto owner=PreparedModelDescriptors::load(argv[1],argv[2],request);const auto&w=owner->weights();auto&cache=owner->cache();
 for(int width:{2,3})for(int parity:{0,1}){
  std::array<PagedMtpCohortSlot,4> seq;int start=139264-width;if((start&1)!=parity)--start;
  for(int s=0;s<4;++s)seq[s]={s,1,uint64_t(s+1),uint64_t(start),uint32_t(width)};
  DeepSeek4PagedCohortGraphInputs cohort;cohort.snapshots.manifest=PagedMtpCohortRows::make(seq.data(),4,401408);int q=cohort.snapshots.manifest.rows;
  cohort.journal_layer_bytes=16*size_t(w.n_expert)+sizeof(ds41_sample_tail);cohort.journal_bytes=w.n_layer*q*cohort.journal_layer_bytes;
  for(auto&snap:cohort.snapshots.slot_snapshots){snap.state_bytes=deepseek4_paged_prefix_state_bytes(cache);snap.stride=paged_mtp_snapshot_align(snap.state_bytes);snap.prefixes=width-1;snap.bytes=snap.stride*snap.prefixes;}
  const int stride=cache.plan.max_blocks_per_sequence;std::vector<int32_t>slots(q),tables(q*stride);std::vector<int64_t>pos(q);
  for(int t=0;t<q;++t){slots[t]=cohort.snapshots.manifest.row_slots[t];pos[t]=cohort.snapshots.manifest.identities[t].position;for(int b=0;b<stride;++b)tables[t*stride+b]=slots[t]*stride+b;}
  std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(w.n_layer);for(int l=0;l<w.n_layer;++l)assert(prepare_deepseek4_gathered_lane_rows(slots.data(),pos.data(),q,tables.data(),stride,request.physical_blocks,w.compress_ratios[l],rows[l]));
  auto inputs=owner->verification_inputs();inputs.bucket_history=false;inputs.mapped_buckets=true;inputs.cohort=&cohort;
  auto metadata=ds4_build_metadata_verification(w,cache,rows,ggml_backend_cpu_buffer_type(),inputs);
  const auto &e=metadata->sizing.result;const size_t signature=signature_upper_bound(*metadata->graph.sg.gf);
  printf("signature_pointer_and_block_upper_bound=%zu signature_cap=%zu topology_cap=%zu eligible_nodes=%d\n",signature,
    ggml_cuda_eager_max_signature_bytes,ggml_cuda_eager_max_topology_nodes,int(ggml_cuda_eager_topology_nodes_supported(e.graph_nodes)));
  assert(signature<=ggml_cuda_eager_max_signature_bytes&&ggml_cuda_eager_topology_nodes_supported(e.graph_nodes));
  printf("CPU_METADATA_ONLY layers=%d rows=%d width=%d start=%d mapped_buckets=1 capture_layers=0 graph_nodes=%zu metadata=%zu arena=%zu kernel_complete=%d reason=%s\n",w.n_layer,q,width,start,e.graph_nodes,e.metadata_bytes,e.arena_bytes,e.kernel_scratch.complete,e.kernel_scratch.reason.c_str());
 }
}
