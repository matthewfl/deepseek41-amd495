// CPU-only actual scheduling headers; no backend, tensors, model or GPU.
#include "deepseek4/deepseek4_prefill_plan.h"
#include "deepseek4/adaptive_prefill_policy.h"
#include <cstdio>
#include <cstdlib>
using namespace luce::common;
int main(int argc,char**argv){
 const int prefix=131071,checkpoint=argc>1?std::atoi(argv[1]):0;
 for(int pos=0;pos<prefix;){
  const int count=ds41_stager_chunk_rows(pos,prefix,checkpoint,false,2048);
  const int endpoint=checkpoint>pos?checkpoint:prefix;
  for(int layer=0;layer<40;++layer){
   const auto cone=ds4_prefill_layer_rows(endpoint,40,layer,20,128,true);
   const auto slice=ds4_prefill_suffix_slice(pos,count,cone.first);
   if(!slice.count)continue;
   const bool kv=ds4_prefill_kv_only_band(layer,20,pos,count,cone);
   std::printf("%d,%d,%d,%d,%d,%d,%d\n",layer,pos,count,slice.first,slice.count,int(kv),cone.first);
  }
  pos+=count;
 }
}
