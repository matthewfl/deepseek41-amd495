#pragma once
// Diagnostic MTP weight conversion preserves the SOURCE activation contract.
#include "ggml.h"
#include "gguf.h"
#include <set>
#include <stdexcept>
#include <string>
namespace luce::common {
inline constexpr const char *dspark_fp8_origin_key="ds41.draft.fp8_activation_origins";
using DSparkFp8Origins=std::set<std::string>;
inline bool dspark_requires_fp8_input(const DSparkFp8Origins &names,const ggml_tensor *weight) {
 if(!weight)return false;
 if(weight->type==GGML_TYPE_MXFP8||weight->type==GGML_TYPE_MXFP4)return true;
 while(weight->view_src)weight=weight->view_src;
 return names.count(ggml_get_name(weight))!=0;
}
inline DSparkFp8Origins load_dspark_fp8_origins(const gguf_context *g,ggml_context *tensors) {
 DSparkFp8Origins names;const auto id=gguf_find_key(g,dspark_fp8_origin_key);if(id<0)return names;
 if(gguf_get_kv_type(g,id)!=GGUF_TYPE_ARRAY||gguf_get_arr_type(g,id)!=GGUF_TYPE_STRING)
  throw std::invalid_argument("MTP FP8 origins must be a string array");
 const size_t count=gguf_get_arr_n(g,id);if(count>4096)throw std::invalid_argument("MTP FP8 origins exceed tensor limit");
 for(size_t i=0;i<count;++i){const std::string name=gguf_get_arr_str(g,id,i);
  if(name.empty()||name.size()>=GGML_MAX_NAME||!names.insert(name).second)
   throw std::invalid_argument("invalid or duplicate MTP FP8 origin name");
  const auto *t=ggml_get_tensor(tensors,name.c_str());
  if(!t)throw std::invalid_argument("MTP FP8 origin tensor missing: "+name);
  if(t->ne[0]<2||t->ne[1]<2||t->ne[2]!=1||t->ne[3]!=1)
   throw std::invalid_argument("MTP FP8 origin is not a dense matrix: "+name);
  if(t->type!=GGML_TYPE_Q4_K&&t->type!=GGML_TYPE_Q8_0)
   throw std::invalid_argument("MTP FP8 origin has invalid converted type: "+name);
 }
 // Shared gate/up execution intentionally reuses one prepared activation.
 // Marked artifacts must preserve that contract instead of silently choosing
 // one side's policy. Unmarked legacy files returned above unchanged.
 const std::string suffix=".ffn_gate_shexp.weight";
 for(auto *gate=ggml_get_first_tensor(tensors);gate;gate=ggml_get_next_tensor(tensors,gate)) {
  const std::string name=ggml_get_name(gate);
  if(name.size()<suffix.size()||name.compare(name.size()-suffix.size(),suffix.size(),suffix)!=0)continue;
  const auto up_name=name.substr(0,name.size()-suffix.size())+".ffn_up_shexp.weight";
  const auto *up=ggml_get_tensor(tensors,up_name.c_str());
  if(up&&dspark_requires_fp8_input(names,gate)!=dspark_requires_fp8_input(names,up))
   throw std::invalid_argument("MTP shared gate/up FP8 input policies disagree: "+name);
 }
 return names;
}

}
