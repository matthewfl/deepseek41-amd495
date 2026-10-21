#include "deepseek4/expert_rollback.h"
#include "deepseek4/expert_maintenance.h"
#include "deepseek4/adaptive_compact_capacity.h"
#include <cassert>
using namespace luce::deepseek4;
int main() {
    auto state = std::make_shared<luce::deepseek4::maintenance::IdleState>();
    luce::deepseek4::maintenance::IdleLease lease(state, 0);
    assert(!lease.cancelled());
    state->pressure.store(true);
    assert(lease.cancelled());
    state->pressure.store(false);
    state->foreground.store(1);
    assert(lease.cancelled());
    state->foreground.store(0);
    state->generation.store(1);
    assert(lease.cancelled());
    assert(!compact_incumbent_version_matches(2, 3, 16));
    assert(compact_incumbent_version_matches(3, 3, 16));
    ExpertRollbackHistory h;
    const auto a = rollback_artifact_id(std::string(64, 'a')),
               b = rollback_artifact_id(std::string(64, 'b'));
    h.publication(a);
    assert(h.available && h.current == a && !h.previous[0]);
    h.publication(b);
    assert(h.current == b && h.previous == a);
    h.restore(a);
    assert(h.current == a && h.quarantined == b && !h.available);
    bool rejected = false;
    try {
        h.publication(b);
    } catch (const std::logic_error &) {
        rejected = true;
    }
    assert(rejected);
    ExpertRollbackHistory first;
    first.publication(a);
    first.restore({});
    assert(!first.current[0] && first.quarantined == a);
    rejected = false;
    try {
        h.restore(b);
    } catch (const std::logic_error &) {
        rejected = true;
    }
    assert(rejected);
}
