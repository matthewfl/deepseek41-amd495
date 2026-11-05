#pragma once
// Bounded opt-in metadata diagnostic; no graph marks, kernels or payload owners.
#include "ggml.h"
#include "ggml-backend.h"
#include "../../deps/llama.cpp/ggml/src/ggml-ds41-bulk.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>
namespace luce::common {
inline constexpr std::array<int,3> prefill_histogram_bands{65536,126976,129024};
inline int prefill_histogram_band(int position){
 for(int i=0;i<3;++i)if(position>=prefill_histogram_bands[i]&&position-prefill_histogram_bands[i]<2048)return i;
 return -1;
}
class PrefillHistogramClaims {
 std::array<std::atomic<bool>,120> claimed_{};
public:
 bool claim(int layer,int band){if(layer<0||layer>=40||band<0||band>=3)throw std::runtime_error("route histogram claim invalid");bool expected=false;return claimed_[size_t(layer)*3+band].compare_exchange_strong(expected,true);}
};
struct PrefillHistogramMember {int slot=0;uint64_t first_position=0;int rows=0;};
struct PrefillHistogramCounts {std::vector<int32_t> counts;uint64_t total=0,native=0,compact=0;};
inline PrefillHistogramCounts validate_prefill_histogram(int tokens,int routes,int experts,
 const std::vector<int32_t>&bounds,const std::vector<uint8_t>&formats){
 if(tokens<6||tokens>16384||routes!=6||experts<6||experts>4096||bounds.size()!=size_t(experts+1)||formats.size()!=size_t(experts)||bounds[0]!=0||bounds.back()!=tokens*routes)
  throw std::runtime_error("route histogram dimensions/total invalid");
 PrefillHistogramCounts r;r.counts.resize(experts);
 for(int e=0;e<experts;++e){if(bounds[e]<0||bounds[e+1]<bounds[e]||(formats[e]!=4&&formats[e]!=16))throw std::runtime_error("route histogram bounds/format invalid");
  int n=bounds[e+1]-bounds[e];r.counts[e]=n;r.total+=n;(formats[e]==4?r.native:r.compact)+=n;
 }
 if(r.total!=uint64_t(tokens)*6)throw std::runtime_error("route histogram route sum invalid");
 return r;
}
inline bool prefill_histogram_overlap(uintptr_t a,size_t an,uintptr_t b,size_t bn){
 if(an>UINTPTR_MAX-a||bn>UINTPTR_MAX-b)throw std::runtime_error("route histogram address overflow");
 return an&&bn&&a<b+bn&&b<a+an;
}
// Caller is post-backend-sync, before graph retirement, under the active lease.
inline void dump_prefill_route_histogram(ggml_cgraph*graph,ggml_tensor*op,int layer,int band_position,
 uint64_t epoch,const std::shared_ptr<const void>&lease,const PrefillHistogramMember*members,size_t count){
 const char*dir=std::getenv("LUCE_DS41_PREFILL_ROUTE_HIST_DIR");if(!dir||!*dir)return;
 int band=prefill_histogram_band(band_position);if(band<0)return;
 if(layer<0||layer>=40||!graph||!op||op->op!=GGML_OP_DS41_BULK_FFN||!lease||!members||count<1||count>4)throw std::runtime_error("route histogram owner invalid");
 static PrefillHistogramClaims claimed;if(!claimed.claim(layer,band))return;
 const int tokens=int(op->ne[1]),routes=int(op->src[1]->ne[0]),experts=int(op->src[3]->ne[0]);int inter=0;std::memcpy(&inter,op->op_params,sizeof(inter));
 auto w=ggml_ds41_bulk_layout(op->ne[0],inter,routes,tokens,experts);const size_t bytes=size_t(experts+1)*4;
 if(!w.bytes||w.bytes>ggml_nbytes(op->src[5])||w.bounds>ggml_nbytes(op->src[5])||bytes>ggml_nbytes(op->src[5])-w.bounds||!op->src[5]->data)throw std::runtime_error("route histogram scratch bounds invalid");
 // Scratch can be reused after producer execution. Prove this subrange survives
 // every later node; do NOT retain the whole scratch via ggml_set_output.
 uintptr_t address=reinterpret_cast<uintptr_t>(op->src[5]->data);if(w.bounds>UINTPTR_MAX-address)throw std::runtime_error("route histogram bounds address overflow");address+=w.bounds;
 bool found=false;for(int i=0;i<ggml_graph_n_nodes(graph);++i){
  auto*n=ggml_graph_node(graph,i);if(n==op){found=true;continue;}if(!found)continue;
  if(n->op!=GGML_OP_VIEW&&n->op!=GGML_OP_DS41_PREFILL_CAPTURE)throw std::runtime_error("route histogram unsupported graph tail");
  if(n->data&&prefill_histogram_overlap(address,bytes,reinterpret_cast<uintptr_t>(n->data),ggml_nbytes(n)))throw std::runtime_error("route histogram bounds overwritten by later graph output");
  // Capture is the only admitted tail side effect; its journal is external.
  if(n->op==GGML_OP_DS41_PREFILL_CAPTURE){auto*j=n->src[4];if(!j||!j->data||prefill_histogram_overlap(address,bytes,reinterpret_cast<uintptr_t>(j->data),ggml_nbytes(j)))throw std::runtime_error("route histogram journal aliases bounds");}
 }
 if(!found)throw std::runtime_error("route histogram producer absent");
 size_t rows=0;std::array<bool,4>slots{};for(size_t i=0;i<count;++i){auto&m=members[i];if(m.slot<0||m.slot>=4||slots[m.slot]||m.rows<6||m.rows>2048||m.first_position>UINT64_MAX-uint64_t(m.rows))throw std::runtime_error("route histogram member mapping invalid");slots[m.slot]=true;rows+=m.rows;}if(rows!=size_t(tokens))throw std::runtime_error("route histogram member total invalid");
 std::vector<int32_t>bounds(experts+1);std::vector<uint8_t>formats(experts);
 ggml_backend_tensor_get(op->src[5],bounds.data(),w.bounds,bytes);ggml_backend_tensor_get(op->src[4],formats.data(),0,formats.size());
 auto r=validate_prefill_histogram(tokens,routes,experts,bounds,formats);
 std::filesystem::path path=std::filesystem::path(dir)/("band"+std::to_string(prefill_histogram_bands[band])+"-layer"+std::to_string(layer)+".json");std::filesystem::create_directories(path.parent_path());if(std::filesystem::exists(path))throw std::runtime_error("route histogram output exists");std::ofstream f(path);
 f<<"{\"schema\":1,\"diagnostic_only\":true,\"band_anchor\":"<<prefill_histogram_bands[band]<<",\"coordinator_position\":"<<band_position<<",\"layer\":"<<layer<<",\"epoch\":"<<epoch<<",\"tokens\":"<<tokens<<",\"routes\":"<<routes<<",\"experts\":"<<experts<<",\"threshold\":"<<ggml_ds41_bulk_big_threshold(op->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM])<<",\"total_routes\":"<<r.total<<",\"native_routes\":"<<r.native<<",\"compact_routes\":"<<r.compact<<",\"readback_bytes\":"<<bytes+formats.size()<<",\"members\":[";
 size_t offset=0;for(size_t i=0;i<count;++i){auto&m=members[i];f<<(i?",":"")<<"{\"slot\":"<<m.slot<<",\"packed_offset\":"<<offset<<",\"first_position\":"<<m.first_position<<",\"rows\":"<<m.rows<<"}";offset+=m.rows;}
 f<<"],\"expert_counts\":[";for(int e=0;e<experts;++e)f<<(e?",":"")<<r.counts[e];f<<"],\"formats\":[";for(int e=0;e<experts;++e)f<<(e?",":"")<<unsigned(formats[e]);f<<"]}\n";if(!f)throw std::runtime_error("route histogram write failed");
}
} // namespace luce::common
