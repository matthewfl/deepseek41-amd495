#pragma once
#include "adaptive_prefill_policy.h"
#include "common/concurrency/seq_engine.h"

namespace luce::common {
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
