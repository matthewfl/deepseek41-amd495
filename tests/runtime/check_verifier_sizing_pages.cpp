#include "deepseek4/verifier_sizing_pages.h"
#include "deepseek4/deepseek4_paged_cache.h"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace luce::common;
int main() {
    constexpr uint32_t stride=460800/128, full=4*stride;
    const std::vector<int32_t> slots{0,1,2,3};
    // Include a pool smaller than a single logical history. Such independent
    // envelope geometry is intentionally not a concurrent execution claim.
    for(uint32_t physical:{1u,66u,1026u,full})
        for(int64_t position:{0,127,128,16383,131071}) {
            std::vector<int64_t> positions(4,position);
            std::vector<int32_t> tables(4*stride), reference(4*stride);
            for(size_t lane=0;lane<slots.size();++lane)
                for(uint32_t page=0;page<stride;++page) {
                    tables[lane*stride+page]=verifier_sizing_page_id(page,slots[lane],stride,physical);
                    reference[lane*stride+page]=int32_t(page+slots[lane]*stride);
                    assert(tables[lane*stride+page]>=0 && uint32_t(tables[lane*stride+page])<physical);
                }
            for(uint32_t ratio:{0u,1u,2u}) {
                std::vector<DeepSeek4GatheredLaneRows> actual,expected;
                assert(prepare_deepseek4_gathered_lane_rows(slots.data(),positions.data(),4,
                    reference.data(),stride,full,ratio,expected));
                assert(prepare_deepseek4_gathered_lane_rows(slots.data(),positions.data(),4,
                    tables.data(),stride,physical,ratio,actual));
                for(size_t lane=0;lane<4;++lane) {
                    const auto &a=actual[lane],&b=expected[lane];
                    assert(a.position==b.position && a.slot==b.slot);
                    assert(a.raw_history==b.raw_history && a.raw_scatter==b.raw_scatter);
                    assert(a.raw_history_valid==b.raw_history_valid);
                    assert(a.compressed_history_valid==b.compressed_history_valid);
                    assert(a.compressed_history.size()==b.compressed_history.size());
                    assert(a.compressed_emitted==b.compressed_emitted);
                    assert(a.indexer_page_rows==b.indexer_page_rows);
                    if(ratio) for(auto row:a.compressed_history)
                        assert(row>=0 && uint64_t(row)<uint64_t(physical)*(128/ratio));
                    // Bucket policy depends on counts/capacity, never distinct
                    // payload page IDs. Aliases must not reduce padded shapes.
                    auto ac=a,bc=b;
                    const bool aa=bucket_deepseek4_compressed_map(ac,256,131072);
                    const bool bb=bucket_deepseek4_compressed_map(bc,256,131072);
                    assert(aa==bb);
                    if(aa) {
                        assert(ac.compressed_history.size()==bc.compressed_history.size());
                        assert(ac.compressed_history_valid==bc.compressed_history_valid);
                        assert(ac.compressed_map_includes_current==bc.compressed_map_includes_current);
                        assert(ac.indexer_page_rows==bc.indexer_page_rows);
                    }
                }
            }
        }
    const auto invalid=[](uint32_t page,int32_t slot,uint32_t width,uint32_t physical) {
        bool rejected=false;
        try{(void)verifier_sizing_page_id(page,slot,width,physical);}
        catch(const std::invalid_argument&){rejected=true;}
        assert(rejected);
    };
    invalid(0,0,stride,0);
    invalid(0,0,0,1);
    invalid(stride,0,stride,1);
    invalid(0,-1,stride,1);
    invalid(0,0,stride,UINT32_MAX);
    // Multiplication is widened before addition, even for invalid-for-runtime
    // large slot IDs, so this sizing helper cannot overflow signed arithmetic.
    assert(verifier_sizing_page_id(stride-1,INT32_MAX,stride,66)<66);
    puts("Partial-pool verifier sizing preserves gathered geometry PASS");
}
