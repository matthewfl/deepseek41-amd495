// Frozen pre-blockwalk per-group address oracle; compare every output field.
#include "deepseek4/deepseek4_paged_cache.h"
#include "deepseek4/deepseek4_page_layout.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <climits>
#include <random>
#include <tuple>
using namespace luce::common;
bool reference_rows(
        const int32_t * slots, const int64_t * positions, uint32_t lanes,
        const int32_t * block_tables, uint32_t block_table_stride,
        uint32_t physical_blocks, uint32_t ratio,
        std::vector<DeepSeek4GatheredLaneRows> & out) {
    if (!slots || !positions || !block_tables || !block_table_stride ||
        !physical_blocks || (ratio != 0 && !ds4_compress_ratio_pages(ratio))) {
        return false;
    }
    std::vector<DeepSeek4GatheredLaneRows> prepared(lanes);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        auto & rows = prepared[lane];
        rows.slot = slots[lane];
        if (rows.slot < 0) continue; // Padding must remain entirely passive.
        // Padding lanes do not have a validated position. Keep the default
        // zero so inverse RoPE and compressor bookkeeping cannot inherit an
        // arbitrary positions[] value once callers use constant-width steps.
        rows.position = positions[lane];
        if (rows.position < 0) return false;
        const uint64_t pos = static_cast<uint64_t>(rows.position);
        // The current row is appended in-graph, so retain at most the 127
        // preceding rows that can coexist with it in the 128-row SWA window.
        const uint64_t first_raw = pos >= DS4_PAGE_TOKENS
            ? pos - DS4_PAGE_TOKENS + 1 : 0;
        rows.raw_history.reserve(static_cast<size_t>(pos - first_raw));
        for (uint64_t p = first_raw; p < pos; ++p) {
            rows.raw_history.push_back(
                int64_t(rows.slot) * DS4_PAGE_TOKENS + ds4_raw_ring_row(p));
        }
        rows.raw_history_valid =
            static_cast<uint32_t>(rows.raw_history.size());
        rows.raw_scatter = int64_t(rows.slot) * DS4_PAGE_TOKENS +
                           ds4_raw_ring_row(pos);
        // Validate all active pages even when this layer has no compressor.
        // Bound the position before reserving compressed history.
        const uint64_t current_logical_block = pos / DS4_PAGE_TOKENS;
        if (current_logical_block >= block_table_stride) return false;
        const int32_t * lane_table = block_tables + size_t(lane) * block_table_stride;
        for (uint64_t block = 0; block <= current_logical_block; ++block) {
            if (lane_table[block] < 0 || uint32_t(lane_table[block]) >= physical_blocks) {
                return false;
            }
        }
        if (!ratio) continue;
        const int32_t current_physical = lane_table[current_logical_block];

        // Every completed group before the current token contributes one
        // chronological row.  Looking up each logical page (rather than
        // assuming contiguous physical pages) is the reference behaviour.
        const uint64_t completed = pos / ratio;
        rows.compressed_history.reserve(static_cast<size_t>(completed));
        for (uint64_t group = 0; group < completed; ++group) {
            const uint64_t end_token = group * ratio + ratio - 1;
            const uint64_t logical_block = end_token / DS4_PAGE_TOKENS;
            const int32_t physical = lane_table[logical_block];
            uint64_t row = 0; bool emitted = false;
            if (!ds4_compressed_page_row(end_token, uint32_t(physical), ratio,
                                         row, emitted) || !emitted ||
                row > uint64_t(INT64_MAX)) return false;
            rows.compressed_history.push_back(static_cast<int64_t>(row));
        }
        rows.compressed_history_valid =
            static_cast<uint32_t>(rows.compressed_history.size());
        uint64_t scatter = 0;
        if (!ds4_compressed_page_row(pos, uint32_t(current_physical), ratio, scatter,
                                     rows.compressed_emitted) ||
            scatter > uint64_t(INT64_MAX)) return false;
        if (rows.compressed_emitted) rows.compressed_scatter = int64_t(scatter);
        // Every 16-row logical key tile starts inside one validated physical
        // page. The complete tile, including invisible future columns, fits
        // because page_rows is a multiple of 16 and the allocation contains
        // every full physical page. The visible current row extends this same
        // prefix; no kernel needs a second packed cache to consume it.
        const uint32_t page_rows = DS4_PAGE_TOKENS / ratio;
        if (page_rows >= 32 && page_rows <= 128 && page_rows % 16 == 0)
            rows.indexer_page_rows = page_rows;
    }
    out = std::move(prepared);
    return true;
}

auto fields(const DeepSeek4GatheredLaneRows&r){return std::tie(r.slot,r.position,r.raw_history,r.compressed_history,r.raw_history_valid,r.compressed_history_valid,r.raw_scatter,r.compressed_scatter,r.compressed_emitted,r.compressed_map_includes_current,r.indexer_page_rows);}
int main(){
 constexpr unsigned stride=576,physical=1152;std::mt19937 rng(495);
 for(unsigned test=0;test<3000;++test){unsigned q=1+rng()%5;unsigned ratios[]={0,1,2,4,128,3};unsigned ratio=ratios[rng()%6];
  std::vector<int32_t>slots(q),tables(q*stride);std::vector<int64_t>pos(q);
  for(unsigned t=0;t<q;++t){slots[t]=(rng()%5==0)?-1:int(t%2);pos[t]=int64_t(rng()%(stride*128));if(slots[t]<0)pos[t]=INT64_MIN;}
  for(auto &x:tables)x=int(rng()%physical);
  if(test%5==0)tables[rng()%tables.size()]=test%2?-1:physical;
  if(test%19==0)pos[rng()%q]=stride*128;
  if(test%23==0)pos[rng()%q]=-1;
  std::vector<DeepSeek4GatheredLaneRows>a(1),b(1);a[0].slot=b[0].slot=77;a[0].compressed_history=b[0].compressed_history={99};
  bool ar=reference_rows(slots.data(),pos.data(),q,tables.data(),stride,physical,ratio,a);
  bool br=prepare_deepseek4_gathered_lane_rows(slots.data(),pos.data(),q,tables.data(),stride,physical,ratio,b);
  assert(ar==br&&a.size()==b.size());for(size_t i=0;i<a.size();++i)assert(fields(a[i])==fields(b[i]));
 }
 std::puts("PASS 3000 exact full-field randomized/invalid/COW page tables");
 for(unsigned q:{2u,3u})for(unsigned ratio:{0u,1u,2u,128u}){
  std::vector<int32_t>slots(q),tables(q*stride);std::vector<int64_t>pos(q);for(unsigned t=0;t<q;++t){slots[t]=t%2;pos[t]=65536+t;}
  for(size_t i=0;i<tables.size();++i)tables[i]=(i*197+13)%physical;
  std::vector<double>oldms,newms;size_t checksum=0;
  for(int sample=0;sample<31;++sample)for(int pass=0;pass<2;++pass){bool old=(pass==(sample%2));auto start=std::chrono::steady_clock::now();
   for(int it=0;it<30;++it){std::vector<DeepSeek4GatheredLaneRows>out;bool ok=old?reference_rows(slots.data(),pos.data(),q,tables.data(),stride,physical,ratio,out):prepare_deepseek4_gathered_lane_rows(slots.data(),pos.data(),q,tables.data(),stride,physical,ratio,out);assert(ok);checksum+=out[0].compressed_history.size();}
   double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/30;(old?oldms:newms).push_back(ms);
  }
  std::sort(oldms.begin(),oldms.end());std::sort(newms.begin(),newms.end());std::printf("q=%u ratio=%u old_ms=%.6f new_ms=%.6f checksum=%zu\n",q,ratio,oldms[15],newms[15],checksum);
 }
}
