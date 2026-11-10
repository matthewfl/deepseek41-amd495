#include "deepseek4/deepseek4_image_policy.h"
#include <cassert>
#include <cstdio>
#include <cmath>
using namespace luce::vision;
int main(){
 // V4.1's official get_window_topk_idxs starts at max(0,q-window+1)
 // and discards every key above q, including keys in the same image.
 for(int q=0;q<400;++q)for(int k=0;k<450;++k){
  bool visible=false;
  assert(raw_key_visible(q,k,128,20,300,visible,false));
  assert(visible==(k>=((q-127)>0?q-127:0)&&k<=q));
 }
 bool visible=false;
 assert(raw_key_visible(21,250,128,20,300,visible,true)&&visible);
 assert(raw_key_visible(21,250,128,20,300,visible,false)&&!visible);
 assert(!raw_key_visible(21,0,128,30,20,visible,false)&&!visible);
 // The CPU fallback must also handle all 384 V4.1 experts.
 float scores[384],bias[384]{};for(int i=0;i<384;++i)scores[i]=1.0f;
 bias[383]=10;ImageExpertSelection selected;std::string error;
 assert(select_image_experts(scores,bias,384,6,selected,error));
 assert(selected.count==6&&selected.indices[0]==383);
 float sum=0;for(size_t i=0;i<selected.count;++i)sum+=selected.weights[i];
 assert(std::fabs(sum-1.5f)<1e-6f);
 puts("PASS causal V4.1 image attention, legacy bidirectionality and 384-expert routing");
}
