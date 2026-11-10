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
        assert(image.execution_floor==ordinary+4*GiB && image.vision_workspace_bytes==4*GiB);
        // Derived cohort tiers inherit exactly one allowance; changing their
        // graph phases must not subtract or repeat the retained vision charge.
        auto cohort=image;
        cohort.execution_floor-=GiB;
        assert(cohort.execution_floor==ordinary+3*GiB && cohort.vision_workspace_bytes==4*GiB);
        bool refused=false;
        try { add_startup_vision_workspace(cohort,true); } catch(...) { refused=true; }
        assert(refused);
    }
    StartupExecutionWorkingSet overflow;
    overflow.execution_floor=UINT64_MAX;
    bool refused=false;
    try { add_startup_vision_workspace(overflow,true); } catch(...) { refused=true; }
    assert(refused && overflow.vision_workspace_bytes==0 && overflow.execution_floor==UINT64_MAX);
    std::cout<<"PASS additive 4 GiB vision bank allowance, text unchanged, no phase credit/double charge/overflow\n";
}
