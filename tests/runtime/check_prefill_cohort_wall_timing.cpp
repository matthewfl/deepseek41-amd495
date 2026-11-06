#include "../../runtime/src/deepseek4/prefill_cohort_wall_timing.h"
#include <cassert>
#include <cstdio>
using luce::common::PrefillCohortWallTiming;
int main() {
    PrefillCohortWallTiming t;
    t.start(true,4,100);
    t.close_operation(120); // begin 20
    t.start_step(150);
    t.add(t.Prepare,10);t.add(t.Compute,20);
    t.close_operation(200); // step 50: 30 phases +20 control
    t.close_operation(201); // failure/reset + scope destructor must not double merge
    t.start_step(220);t.not_ready_yields++;
    t.close_operation(225); // poll is step control, not I/O wait
    t.cleanup_ns=10;t.wall_ns=140;t.live=false;
    assert(t.steps==2 && t.begin_ns==20 && t.step_ns==55);
    assert(t.classified_ns()==30 && t.control_ns()==25 && t.gap_ns()==55 && t.closes());
    assert(t.begin_ns+t.step_ns+t.cleanup_ns+t.gap_ns()==t.wall_ns);
    assert(t.classified_ns()+t.control_ns()==t.step_ns);
    t.close_operation(1000);t.add(t.Finish,1000);assert(t.step_ns==55 && t.ns[t.Finish]==0);
    t.start(false,4,0);t.start_step(10);t.add(t.Prepare,10);t.close_operation(20);
    assert(!t.live && t.classified_ns()==0 && t.steps==0);
    t.start(true,2,1000);assert(t.cancelled==0 && t.calls[t.Prepare]==0 && t.wall_ns==0);
    t.cancelled|=2;t.close_operation(1010);t.cleanup_ns=5;t.wall_ns=15;t.live=false;
    assert(t.closes() && t.gap_ns()==0 && t.cancelled==2 && !t.complete);
    t.ns[t.Compute]=100;assert(!t.closes()); // invalid accounting is visible, not wrapped
    std::printf("PASS fixed cohort CPU-wall accounting sizeof=%zu bytes\n",sizeof(t));
}
