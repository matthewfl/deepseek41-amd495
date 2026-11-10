#include "deepseek4/deepseek4_engram.h"
#include <vector>
#include <numeric>
#include <cassert>
#include <iostream>
using namespace luce::common;
int main(){
 DeepSeek4EngramHasher h;std::vector<int32_t>map(257);std::iota(map.begin(),map.end(),0);
 std::vector<uint64_t>offsets(28);for(int l=0;l<2;l++)for(int c=0;c<14;c++)offsets[l*14+c]=c*263;
 std::string error;assert(h.init_raw({0,3},2,8,0,map,std::vector<uint64_t>(16,3),std::vector<uint64_t>(28,263),offsets,{14*263,14*263},&error));
 for(int start:{0,17,65534})for(int count:{6,63,64,65,512,8192}){
  DeepSeek4EngramTokens ctx;for(int p=std::max(0,start-64);p<start;p++)ctx.put(p,(p*13)%257);
  std::vector<int32_t>tokens(count);for(int t=0;t<count;t++)tokens[t]=(t*37+11)%257;
  // Image marker crosses the 64-row reader boundary; marker hashing must
  // match the explicit dead-mask reference without a persistent span handle.
  std::vector<uint8_t> dead(count,0);
  for(int t=0;t<count;t++)if(t%67>=61){tokens[t]=257+(t%5);dead[t]=1;}
  auto history=[&](const DeepSeek4EngramTokens&c,int pos){DeepSeek4EngramHistory x;for(int j=0;j<7&&pos-1-j>=0;j++)x.tail[j]=h.compress(c.at(pos-1-j));return x;};
  std::vector<uint32_t>full(count*28),split(count*28);auto x=history(ctx,start);h.hash(x,tokens.data(),dead.data(),count,full.data());
  for(int o=0;o<count;o+=64){int n=std::min(64,count-o);auto y=history(ctx,start+o);h.hash(y,tokens.data()+o,nullptr,n,split.data()+o*28);for(int t=0;t<n;t++)ctx.put(start+o+t,tokens[o+t]);}
  assert(full==split);
 }
 std::cout<<"PASS actual Engram hasher: 64-token sub-batches bitexact, 18 position/tail/8192 cases\n";
}
