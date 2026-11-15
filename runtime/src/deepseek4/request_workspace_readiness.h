#pragma once
#include "adaptive_prefill_policy.h"
#include "common/concurrency/seq_engine.h"

namespace luce::common {
// Slot generations prevent an asynchronous sizing result from retaining a
// reservation for a different request that subsequently reused the same slot.
struct Ds41WorkspaceForecastOwner {
    int slot=-1;
    uint64_t generation=0;
    bool select(int next,uint64_t epoch) noexcept {
        const bool changed=slot!=next || generation!=epoch;
        slot=next;generation=epoch;return changed;
    }
    bool matches(int candidate,uint64_t epoch) const noexcept {
        return slot>=0 && slot==candidate && generation==epoch;
    }
};
// Collect execution and control candidates independently. Stopping at the first
// fitting quantum hides blocked growth whenever fitting peers remain runnable.
struct Ds41BulkWorkspaceSelection {
    int ready_slot = -1;
    int growth_slot = -1;
    bool growth_bulk = false;
    Ds41WorkspaceDemand growth;
    int upgrade_slot = -1;
    Ds41WorkspaceDemand upgrade;
    void consider_upgrade(int slot,const Ds41WorkspaceDemand &demand,bool proved_and_funded) {
        if (proved_and_funded && (upgrade_slot<0 || demand.history<upgrade.history)) {
            upgrade_slot=slot;upgrade=demand;
        }
    }
    void consider(int slot, const Ds41WorkspaceDemand &demand, bool ready, bool bulk = false) {
        if (ready) {
            if (ready_slot < 0) ready_slot = slot;
        } else if (growth_slot < 0 || demand.history < growth.history) {
            growth_slot = slot;
            growth = demand;
            growth_bulk = bulk;
        } else if (slot == growth_slot) {
            // Gathered discovery may precede the same producer's bulk
            // quantum. Its row-recovery intent belongs to the selected
            // producer, even when the selected history does not change.
            growth_bulk = growth_bulk || bulk;
        }
    }
    bool service_growth(bool peers_ready, bool due) const {
        return growth_slot >= 0 && (due || (ready_slot < 0 && !peers_ready));
    }
    bool service_upgrade(bool peers_ready,bool due) const {
        return growth_slot<0 && upgrade_slot>=0 && (due || !peers_ready);
    }
};
// The outer plan remains the protocol contract. Only ready rows may mutate
// KV, sampling state or graph owners; excluded rows receive deferred outputs.
struct Ds41WorkspaceSelection {
    SeqEngine::StepPlan ready;
    SeqEngine::StepPlan deferred;
    Ds41WorkspaceDemand growth;
    bool needs_growth = false;
    int growth_slot = -1;
};
template<class DecodeDemand, class PrefillDemand, class IsReady>
Ds41WorkspaceSelection ds41_select_workspace_rows(const SeqEngine::StepPlan &planned,
        DecodeDemand decode_demand, PrefillDemand prefill_demand, IsReady is_ready) {
    Ds41WorkspaceSelection selected;
    auto blocked = [&](const Ds41WorkspaceDemand &demand, int slot) {
        // Grow for one runnable operation, never the union of waiting requests.
        // Decode order breaks ties, while shorter demands can release memory
        // before a larger request is reconsidered.
        if (!selected.needs_growth || demand.history < selected.growth.history) {
            selected.growth = demand;
            selected.growth_slot = slot;
            selected.needs_growth = true;
        }
    };
    for (const auto &input : planned.decode) {
        const auto demand = decode_demand(input);
        if (is_ready(demand)) selected.ready.decode.push_back(input);
        else { selected.deferred.decode.push_back(input); blocked(demand,input.slot); }
    }
    for (const auto &slice : planned.prefills) {
        const auto demand = prefill_demand(slice);
        if (is_ready(demand)) selected.ready.prefills.push_back(slice);
        else { selected.deferred.prefills.push_back(slice); blocked(demand,slice.slot); }
    }
    return selected;
}
}
