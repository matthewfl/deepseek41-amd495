#include "deepseek4/deepseek4_paged_cache.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main() {
    // Fragmented pages, all compressor parities, verifier widths, bucket edges
    // and continuation positions. Compare the visible logical map directly.
    constexpr uint32_t blocks = 600;
    std::vector<int32_t> table(blocks);
    for (uint32_t i=0;i<blocks;++i) table[i]=int32_t((i*197)%blocks);
    for (uint32_t ratio : {1u,2u,4u}) for (int q=1;q<=5;++q)
        for (int64_t start : {1023,1024,1025,2046,2047,2048,65534,65535,65536,65663}) {
            std::vector<int32_t> slots(size_t(q),0), tables;
            std::vector<int64_t> positions;
            for(int i=0;i<q;++i) { positions.push_back(start+i); tables.insert(tables.end(),table.begin(),table.end()); }
            std::vector<DeepSeek4GatheredLaneRows> rows;
            assert(prepare_deepseek4_gathered_lane_rows(slots.data(),positions.data(),q,tables.data(),blocks,blocks,ratio,rows));
            for(auto &row:rows) {
                auto expected=row.compressed_history;
                if(row.compressed_emitted) expected.push_back(row.compressed_scatter);
                auto original_raw=row.raw_history;
                assert(row.indexer_page_rows == 128 / ratio);
                for (size_t base=0;base<expected.size();base+=16) {
                    const int64_t physical=expected[base];
                    assert(physical%16==0 && physical+16<=int64_t(blocks*128/ratio));
                    assert(physical%row.indexer_page_rows+16<=row.indexer_page_rows);
                    for (size_t i=0;i<16 && base+i<expected.size();++i)
                        assert(expected[base+i]==physical+int64_t(i));
                }
                assert(bucket_deepseek4_compressed_map(row,256,blocks*128/ratio));
                assert(row.compressed_map_includes_current);
                assert(row.compressed_history_valid==expected.size());
                assert(row.compressed_history.size()%256==0);
                assert(std::equal(expected.begin(),expected.end(),row.compressed_history.begin()));
                assert(std::all_of(row.compressed_history.begin()+expected.size(),row.compressed_history.end(),[](int64_t x){return x==0;}));
                assert(row.raw_history==original_raw);
                assert(row.compressed_history_valid==uint64_t(row.position+1)/ratio);
                assert(!bucket_deepseek4_compressed_map(row,256,blocks*128/ratio));
            }
        }
    DeepSeek4GatheredLaneRows row; assert(!bucket_deepseek4_compressed_map(row,256,100));
    row.slot=0; row.compressed_emitted=true; assert(!bucket_deepseek4_compressed_map(row,256,100));
    row.compressed_scatter=7; assert(!bucket_deepseek4_compressed_map(row,0,100));
    assert(bucket_deepseek4_compressed_map(row,256,1));
    assert(row.compressed_history.size()==1&&row.compressed_history[0]==7);
    std::puts("PASS exact compressed map buckets, emitted row logical index, fragmented pages, q1..5 and continuation");
}
