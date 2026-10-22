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
    RollbackRecoveryHistory recovery;
    const auto source = rollback_artifact_id(std::string(64, 'f'));
    RollbackRecoveryRecord observed{0, 237, source, {}, a, true, 1};
    observed.observe_current(b, 2);
    assert(!observed.selected_was_current_at_discovery && observed.observed_version == 2);
    observed.observe_current({}, 3);
    assert(observed.selected_was_current_at_discovery);
    recovery.observe(observed);
    assert(recovery.find(0, 237) && recovery.find(0, 237)->selected == RollbackArtifactId{});
    recovery.observe({0, 237, source, {}, a, true, 1});
    assert(recovery.find(0, 237)->discovery_skips == 2);
    assert(recovery.find(0, 237)->selected_was_current_at_discovery);
    assert(recovery.find(0, 237)->observed_version == 3); // Later promotion/rediscovery cannot erase proof.
    recovery.observe({0, 237, source, b, a, true, 1});
    assert(!recovery.find(0, 237)->selected_was_current_at_discovery); // New selection needs its own proof.
    for (int expert = 0; expert < 8; ++expert)
        recovery.observe({1, expert, source, a, b, true, 1});
    assert(!recovery.find(0, 237)); // Bounded observations are not full lineage.
    assert(recovery.find(1, 7)->committed);

}
