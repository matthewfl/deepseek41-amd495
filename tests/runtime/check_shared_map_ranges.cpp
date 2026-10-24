#include "deepseek4/paged_shared_maps.h"
#include "deepseek4/deepseek4_paged_cache.h"
#include <climits>
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main(){int a=0,b=0;PagedGatherInputRanges ranges;
 auto x=ranges.add(&a,381,196608),y=ranges.add(&b,381,98304),z=ranges.add(&a,381,196608);
 assert(x.raw==z.raw&&x.comp==z.comp&&ranges.total()==381*2+196608+98304);
 assert(y.raw==x.comp+x.comp_count&&x.comp==x.raw+x.raw_count);
 bool failed=false;try{ranges.add(&a,381,196609);}catch(const std::logic_error&){failed=true;}assert(failed);
 PagedGatherFilledSpans filled;assert(filled.first(x.raw,x.raw_count));assert(!filled.first(z.raw,z.raw_count));assert(filled.first(x.comp,x.comp_count));
 failed=false;try{filled.first(x.comp,x.comp_count-1);}catch(const std::logic_error&){failed=true;}assert(failed);
 // A fresh invocation with the same owner address has no inherited identity.
 PagedGatherInputRanges next;assert(next.add(&a,381,196864).comp_count==196864);
 // Real constructor/reference check: physical identities, padding, frontier
 // rollback and fresh slot/COW tables, not an inherited chronological prefix.
 constexpr uint32_t blocks=1152,stride=576;
 for(uint32_t ratio:{0u,1u,2u,4u,128u})for(int q=1;q<=5;++q)
  for(int64_t position:{0,1,127,128,129,65534,65535,65536,65663}) {
   std::vector<int32_t> slots(q),tables(size_t(q)*stride);std::vector<int64_t> positions(q);
   for(int t=0;t<q;++t){slots[t]=t==q-1&&q>2?-1:t%2;positions[t]=slots[t]<0?INT64_MIN:position+t;
    for(uint32_t b=0;b<stride;++b)tables[size_t(t)*stride+b]=int32_t((b*197+t*13)%blocks);}
   std::vector<DeepSeek4GatheredLaneRows> rows;
   for(int generation=0;generation<3;++generation){
    if(generation)for(int t=0;t<q;++t)if(slots[t]>=0)tables[size_t(t)*stride+size_t(positions[t])/128]=int32_t(blocks-1-t-generation*7);
    assert(prepare_deepseek4_gathered_lane_rows(slots.data(),positions.data(),q,tables.data(),stride,blocks,ratio,rows));
    for(int t=0;t<q;++t){const auto &row=rows[t];if(slots[t]<0){assert(row.compressed_history.empty()&&row.raw_history.empty());continue;}
     assert(row.compressed_history.size()==(ratio?size_t(positions[t]/ratio):0));
     for(size_t g=0;g<row.compressed_history.size();++g){uint64_t end=g*ratio+ratio-1;auto phys=tables[size_t(t)*stride+end/128];
      assert(row.compressed_history[g]==int64_t(phys)*(128/ratio)+int64_t(g%(128/ratio)));}
    }
   }
  }
 puts("shared map range/read-only owner/fill/reset guards PASS");}
