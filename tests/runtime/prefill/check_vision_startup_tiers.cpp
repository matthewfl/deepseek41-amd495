#include "deepseek4/startup_execution_profile.h"
#include "deepseek4/adaptive_prefill_policy.h"
#include "deepseek4/deepseek4_image_spans.h"
#include <cassert>
#include <iostream>
int main() {
    using namespace luce::deepseek4;
    assert(startup_kernel_pool_history_ceiling(8192,8192,460800)==460800);
    assert(startup_kernel_pool_history_ceiling(4096,8192,460800)==8192);
    assert(startup_kernel_pool_history_ceiling(2048,8192,460800)==8192);
    assert(startup_kernel_pool_history_ceiling(8192,0,460800)==0);
    assert(startup_kernel_pool_history_ceiling(8192,460800,460800)==460800);
    const std::array<int,3> original{4096,3072,2048},image{4096,3072,1280};
    assert(startup_execution_tier_rows(2,false)==original);
    assert(startup_execution_tier_rows(2,true)==image);
    assert(startup_execution_tier_rows(4,true)==image);
    assert(startup_execution_tier_rows(4,false)==original);
    const std::array<int,3> large_text{8192,4096,2048},large_image{8192,4096,1280};
    assert(startup_execution_tier_rows(2,false,131072,8192)==large_text);
    assert(startup_execution_tier_rows(2,true,131072,8192)==large_image);
    assert(startup_execution_tier_rows(2,false,131072,4096)==original);
    assert(startup_execution_tier_rows(2,false,131072,2048)==original);
    for(unsigned context:{128u,512u,1280u,2048u,4096u,8192u,131072u})
        for(bool images:{false,true})
            for(int rows:startup_execution_tier_rows(2,images,context,8192))
                assert(rows>=128 && unsigned(rows)<=context);
    for(int prefix:{1280,1281,1285,1286,2570,65536}) {
        const luce::vision::TokenSpan span{100,100,1124,1124}; // Maximum 1024-row image.
        const luce::vision::ImageSpanView spans{&span,1};
        int position=0;
        while(position<prefix) {
            int rows=luce::common::ds41_stager_chunk_rows(position,prefix,0,false,1280);
            rows=luce::vision::staged_prefill_chunk(spans,position,prefix-position,rows,6);
            assert(rows>=6 && rows<=1280);
            assert(!(position<100 && position+rows>100 && position+rows<1124));
            assert(position!=100 || rows>=1024);
            position+=rows;
        }
        assert(position==prefix);
    }
    for (unsigned slots : {1u,2u,3u,4u})
        for (unsigned context : {128u,512u,1280u,2048u,4096u,460800u})
            for (bool images : {false,true})
                for (int rows : startup_execution_tier_rows(slots,images,context))
                    assert(rows>=128 && unsigned(rows)<=context);
    std::cout<<"PASS image fallback and context-bounded startup tiers for 1..4 slots\n";
}
