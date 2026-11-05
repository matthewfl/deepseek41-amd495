#include "../runtime/src/deepseek4/deepseek4_prefill_plan.h"
#include "../runtime/src/deepseek4/selected_id_capture_plan.h"
#include <cstdio>
#include <cassert>
int main() {
 using namespace luce::common;
 using luce::deepseek4::selected_id_capture_plan;
 const int sources[]={2,8,14,20,24,28,32,36};
 std::puts("{\"schema\":\"ds41-selection-execution-plan-v1\",\"endpoint\":131071,\"checkpoint\":0,\"layers\":40,\"swa\":128,\"cut\":20,\"chunk\":2048,\"streams\":4,\"causal_tail\":true,\"kv_only_enabled\":true,\"windows\":[");
 int pairs=0;bool comma=false;
 for(int frontier:{65536,131072}) for(int layer:sources) {
  auto cone=ds4_prefill_layer_rows(131071,40,layer,20,128,true);
  const int query_end=luce::deepseek4::selected_id_capture_window_end(frontier,131071);
  int observed=0,graph_first=-1,graph_rows=0;bool kv_only_seen=false;
  for(int pos=0;pos<131071;pos+=2048) {
   auto slice=ds4_prefill_suffix_slice(pos,std::min(2048,131071-pos),cone.first);
   bool kv=layer==20 && ds4_prefill_kv_only_band(layer,20,pos,std::min(2048,131071-pos),cone);
   if(kv && pos<=query_end-512 && pos+std::min(2048,131071-pos)>=query_end)kv_only_seen=true;
   if(!kv && slice.count && selected_id_capture_plan(slice.first,slice.count,query_end).rows) {
    ++observed;graph_first=slice.first;graph_rows=slice.count;
   }
  }
  assert(observed<=1);pairs+=observed*4;
  if(comma)std::puts(",");comma=true;
  std::printf("{\"source\":%d,\"frontier\":%d,\"ratio\":%d,\"retained_query_first\":%d,\"cutoff_suffix_first\":%d,\"query_first\":%d,\"rows\":512,\"expected\":%s,\"graph_query_first\":%d,\"graph_query_rows\":%d,\"reason\":\"%s\"}",layer,frontier,layer<20?2:1,cone.first,cone.cutoff_suffix_first,query_end-512,observed?"true":"false",graph_first,graph_rows,observed?"executed-final-selection":kv_only_seen?"cut-layer-KV-only-no-selection":"consumer-query-cone-pruned");
 }
 assert(pairs==44);std::printf("\n],\"expected_pairs\":%d,\"expected_sources_by_frontier\":{\"65536\":[2,8,14],\"131072\":[2,8,14,20,24,28,32,36]},\"excluded_sources_by_frontier\":{\"65536\":{\"20\":{\"reason\":\"cut-layer-KV-only-no-selection\",\"retained_query_first\":0,\"cutoff_suffix_first\":128384},\"24\":{\"reason\":\"consumer-query-cone-pruned\",\"retained_query_first\":128896},\"28\":{\"reason\":\"consumer-query-cone-pruned\",\"retained_query_first\":129408},\"32\":{\"reason\":\"consumer-query-cone-pruned\",\"retained_query_first\":129920},\"36\":{\"reason\":\"consumer-query-cone-pruned\",\"retained_query_first\":130432}},\"131072\":{}}}\n",pairs);
}
