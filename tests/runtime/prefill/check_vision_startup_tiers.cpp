#include "deepseek4/startup_execution_profile.h"
#include "deepseek4/adaptive_prefill_policy.h"
#include "deepseek4/deepseek4_image_spans.h"
#include <cassert>
#include <iostream>
int main() {
    using namespace luce::deepseek4;
    const std::array<int,3> original{4096,3072,2048},image{4096,3072,1280};
    assert(startup_execution_tier_rows(2,false)==original);
    assert(startup_execution_tier_rows(2,true)==image);
    assert(startup_execution_tier_rows(4,true)==original);
    assert(startup_execution_tier_rows(4,false)==original);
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
    std::cout<<"PASS two-slot image 1280 fallback: text/four-stream tiers unchanged, whole 1024-row image and short tails fit\n";
}
