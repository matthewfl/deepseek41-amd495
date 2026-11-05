// CPU-only actual scheduling headers; no backend, tensors, model or GPU.
#include "deepseek4/deepseek4_prefill_plan.h"
#include "deepseek4/adaptive_prefill_policy.h"
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <stdexcept>
using namespace luce::common;
int main(int argc,char**argv){
 try {
 if(argc>4)throw std::invalid_argument("usage: prefill_dot_plan [checkpoint [prefix_tokens [chunk_rows]]]");
 auto number=[](const char*s){char*end=nullptr;const long n=std::strtol(s,&end,10);
  if(end==s || *end || n<0 || n>INT_MAX)throw std::invalid_argument("invalid nonnegative integer");return int(n);};
 const int checkpoint=argc>1?number(argv[1]):0;
 const int prefix=argc>2?number(argv[2]):131071;
 const int chunk=argc>3?number(argv[3]):2048;
 if(prefix<6 || checkpoint>prefix || chunk<6 || chunk>8192)
  throw std::invalid_argument("invalid prefix/checkpoint/chunk geometry");
 for(int pos=0;pos<prefix;){
  const int count=ds41_stager_chunk_rows(pos,prefix,checkpoint,false,chunk);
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
 }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 2;}
}
