// CPU-only actual map preparation/fill screen; shared mode is a traffic bound,
// not a production graph change or a cache of historical page identities.
#include "deepseek4/deepseek4_paged_cache.h"
#include "deepseek4/paged_gather_upload.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <vector>
using namespace luce::common;
using Clock=std::chrono::steady_clock;
constexpr uint32_t blocks=1152,stride=576;
static volatile uint64_t checksum;
struct Screen {std::vector<std::vector<DeepSeek4GatheredLaneRows>> owners;std::vector<size_t> layer_owner;size_t bytes=0;};
static Screen build(int q,int64_t start,bool compact,const std::vector<int32_t>& tables,std::vector<int32_t>*retained=nullptr,int32_t *external=nullptr,size_t capacity=0){
 std::vector<int32_t> slots(q,0);std::vector<int64_t> positions(q);for(int t=0;t<q;++t)positions[t]=start+t;
 std::vector<uint32_t> ratios(40,1);ratios[0]=ratios[1]=0;for(int l=2;l<20;++l)ratios[l]=2;
 Screen result;std::vector<std::pair<uint32_t,std::vector<DeepSeek4GatheredLaneRows>>> ratio_rows;
 for(auto ratio:ratios){auto it=std::find_if(ratio_rows.begin(),ratio_rows.end(),[&](const auto&v){return v.first==ratio;});
  if(it==ratio_rows.end()){ratio_rows.emplace_back(ratio,std::vector<DeepSeek4GatheredLaneRows>{});it=ratio_rows.end()-1;assert(prepare_deepseek4_gathered_lane_rows(slots.data(),positions.data(),q,tables.data(),stride,blocks,ratio,it->second));}
  if(compact)result.layer_owner.push_back(size_t(it-ratio_rows.begin()));
  else {result.layer_owner.push_back(result.owners.size());result.owners.push_back(it->second);}
 }
 if(compact)for(auto&v:ratio_rows)result.owners.push_back(std::move(v.second));
 for(auto&layer:result.owners)for(auto&row:layer)if(!row.compressed_history.empty()){
  const uint32_t ratio=row.indexer_page_rows?128/row.indexer_page_rows:0;assert(ratio);
  assert(bucket_deepseek4_compressed_map(row,256,blocks*128/ratio));
 }
 size_t total=0;for(auto&layer:result.owners)for(auto&row:layer)total+=row.raw_history.size()+1+row.compressed_history.size();
 std::vector<int32_t> local;auto &bundle=retained?*retained:local;if(!external)bundle.resize(total);else assert(total<=capacity);auto *data=external?external:bundle.data();size_t offset=0;
 for(auto&layer:result.owners)for(auto&row:layer){assert(fill_paged_gather_indices({data+offset,row.raw_history.size()+1},row.raw_history));offset+=row.raw_history.size()+1;if(!row.compressed_history.empty()){assert(fill_paged_gather_indices({data+offset,row.compressed_history.size()},row.compressed_history));offset+=row.compressed_history.size();}}
 assert(offset==total);result.bytes=total*4;return result;
}
static void correctness(int q,int64_t start,std::vector<int32_t> tables){
 auto a=build(q,start,false,tables),b=build(q,start,true,tables);
 for(size_t l=0;l<40;++l)for(int t=0;t<q;++t){auto&x=a.owners[a.layer_owner[l]][t];auto&y=b.owners[b.layer_owner[l]][t];assert(x.raw_history==y.raw_history&&x.compressed_history==y.compressed_history&&x.compressed_history_valid==y.compressed_history_valid&&x.compressed_scatter==y.compressed_scatter);}
 for(int t=0;t<q;++t)tables[size_t(t)*stride+size_t(start+t)/128]=int32_t(blocks-1-t);
 auto changed=build(q,start,true,tables),ref=build(q,start,false,tables);
 for(size_t l=0;l<40;++l)for(int t=0;t<q;++t)assert(changed.owners[changed.layer_owner[l]][t].compressed_history==ref.owners[ref.layer_owner[l]][t].compressed_history);
}
#ifndef DS41_MAP_COMPONENT
int main(){setvbuf(stdout,nullptr,_IOLBF,0);puts("q,context,mode,mean_us,logical_upload_bytes");
 for(int q=1;q<=5;++q){std::vector<int32_t> tables(q*stride);for(int t=0;t<q;++t)for(uint32_t p=0;p<stride;++p)tables[size_t(t)*stride+p]=int32_t((p*197+t*13)%blocks);
  for(int64_t start:{65534,65535,65536,65663})correctness(q,start,tables);
  for(bool compact:{false,true}){double time=0;size_t bytes=0;std::vector<int32_t> retained;build(q,65536,compact,tables,&retained);for(int repeat=0;repeat<12;++repeat){auto begin=Clock::now();auto screen=build(q,65536,compact,tables,&retained);auto end=Clock::now();time+=std::chrono::duration<double,std::micro>(end-begin).count();bytes=screen.bytes;checksum+=retained[retained.size()/2];}printf("%d,65536,%s,%.3f,%zu\n",q,compact?"ratio-shared-model":"current-copy-fill",time/12,bytes);}
 }
 puts("actual map identity/COW boundary comparison PASS; shared mode is only a metadata traffic bound");
}

#endif
