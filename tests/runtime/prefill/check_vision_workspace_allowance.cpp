#include "deepseek4/startup_execution_working_set.h"
#include <cassert>
#include <iostream>
int main() {
    using namespace luce::common;
    constexpr uint64_t GiB=uint64_t(1)<<30;
    for (uint64_t ordinary : {3*GiB, 16*GiB, 25*GiB}) {
        StartupExecutionWorkingSet text,image;
        text.execution_floor=image.execution_floor=ordinary;
        add_startup_vision_workspace(text,false);
        add_startup_vision_workspace(image,true);
        assert(text.execution_floor==ordinary && text.vision_workspace_bytes==0);
        assert(image.execution_floor==ordinary+3*GiB && image.vision_workspace_bytes==3*GiB);
        auto text_startup=image;
        text_startup.image_prefill_topologies=false;
        const auto operating=text_startup;
        omit_absent_startup_encoder(text_startup,true);
        assert(text_startup.execution_floor==ordinary && text_startup.vision_workspace_bytes==0);
        omit_absent_startup_encoder(text_startup,true); // No repeated credit.
        assert(text_startup.execution_floor==ordinary);
        auto live_encoder=operating;
        omit_absent_startup_encoder(live_encoder,false);
        assert(live_encoder.execution_floor==ordinary+3*GiB && live_encoder.vision_workspace_bytes==3*GiB);
        auto image_startup=image;image_startup.image_prefill_topologies=true;
        omit_absent_startup_encoder(image_startup,true);
        assert(image_startup.execution_floor==ordinary+3*GiB && image_startup.vision_workspace_bytes==3*GiB);
        // Derived cohort tiers inherit exactly one allowance; changing their
        // graph phases must not subtract or repeat the retained vision charge.
        auto cohort=image;
        cohort.execution_floor-=GiB;
        assert(cohort.execution_floor==ordinary+2*GiB && cohort.vision_workspace_bytes==3*GiB);
        bool refused=false;
        try { add_startup_vision_workspace(cohort,true); } catch(...) { refused=true; }
        assert(refused);
    }
    StartupExecutionWorkingSet overflow;
    overflow.execution_floor=UINT64_MAX;
    bool refused=false;
    try { add_startup_vision_workspace(overflow,true); } catch(...) { refused=true; }
    assert(refused && overflow.vision_workspace_bytes==0 && overflow.execution_floor==UINT64_MAX);
    StartupExecutionWorkingSet invalid;
    invalid.execution_floor=1;invalid.vision_workspace_bytes=3*GiB;
    refused=false;
    try{omit_absent_startup_encoder(invalid,true);}catch(const std::logic_error &){refused=true;}
    assert(refused && invalid.execution_floor==1 && invalid.vision_workspace_bytes==3*GiB);
    std::cout<<"PASS vision allowance, absent startup encoder omission, live/image preservation and checked credit\n";
}
