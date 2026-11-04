#pragma once

#include "diagnostic_workspace_plan.h"
#include "paged_mtp_memory_plan.h"
#include "deepseek4_paged_cache.h"
#include "common/paged_attention_config.h"
#include "common/baseline_residency_policy.h"
#include <utility>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace luce::deepseek4 {

struct StartupWorkspacePlan {
    uint64_t execution = 0; // Selected capacity; initially the preferred value.
    uint64_t execution_floor = 0, preferred_execution = 0;
    bool derived_execution_complete = false;
    uint64_t paged_persistent = 0;
    uint64_t checkpoint_state = 0;
    uint64_t transport = 0;
    uint64_t capacity = 0;
    uint64_t mtp_workspace = 0, shared_mtp_weights = 0;
    // Fixed physical signature slab in every configured replay provider,
    // including generic AR/diagnostic profiles without a derived MTP floor.
    uint64_t replay_signature = 0;
};

inline uint64_t workspace_add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a)
        throw std::overflow_error("workspace size overflow");
    return a + b;
}
inline uint64_t workspace_mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a)
        throw std::overflow_error("workspace size overflow");
    return a * b;
}
inline uint64_t workspace_align(uint64_t bytes, uint64_t alignment) {
    if (!alignment)
        throw std::invalid_argument("zero workspace alignment");
    return workspace_add(bytes, alignment - 1) / alignment * alignment;
}

// The serial execution allowance includes ONE contiguous staging cache and
// its graph/temporary working set. Paged KV and retained prefix state coexist
// with that cache; account them separately, never multiply the stager by slots.
// Tensor alignment is the HIP buffer alignment (128); physical tickets round
// each backend buffer or host owner to pages (4096 on the supported host).
inline StartupWorkspacePlan
startup_workspace_plan(int diagnostic_context, const luce::common::DeepSeek4PagedCachePlan *paged,
                       const std::vector<luce::common::DeepSeek4LayerGeometry> &layers,
                       uint64_t vocabulary, uint64_t embedding, uint64_t engram_state_bytes,
                       const PagedMtpMemoryGeometry *mtp = nullptr) {
    StartupWorkspacePlan out;
    out.execution = diagnostic_workspace_bytes(diagnostic_context);
    out.execution_floor = out.preferred_execution = out.execution;
    out.replay_signature = uint64_t(8)<<20;
    out.capacity = workspace_add(out.execution,out.replay_signature);
    if (!paged) {
        if (mtp)
            throw std::invalid_argument("paged MTP needs paged target workspace");
        return out;
    }
    if (diagnostic_context || !paged->slots || !paged->max_ctx ||
        paged->slots > luce::common::DEEPSEEK4_MAX_PAGED_SEQUENCES ||
        layers.size() != paged->physical_rows.size())
        throw std::invalid_argument("invalid paged workspace profile");
    uint64_t persistent = 0, state = engram_state_bytes, page_scratch = 0;
    const auto tensor = [&](uint64_t bytes) {
        persistent = workspace_add(persistent, workspace_align(bytes, 128));
    };
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &g = layers[i];
        const uint64_t raw = workspace_mul(workspace_mul(uint64_t(g.head_dim), 128), 2);
        tensor(workspace_mul(raw, paged->slots));
        state = workspace_add(state, raw);
        if (!g.has_comp)
            continue;
        for (uint64_t width : {uint64_t(g.head_dim), g.has_index ? uint64_t(g.index_dim) : 0}) {
            if (!width)
                continue;
            tensor(workspace_mul(workspace_mul(paged->physical_rows[i], width), 2));
            page_scratch =
                std::max(page_scratch, workspace_mul(workspace_mul(128 / g.ratio, width), 2));
        }
        for (const auto shape :
             {std::pair<uint64_t, uint64_t>{uint64_t(g.comp_width), uint64_t(g.comp_state_rows)},
              {uint64_t(g.index_state_width), uint64_t(g.index_state_rows)}}) {
            const uint64_t bytes = workspace_mul(workspace_mul(shape.first, shape.second), 4);
            if (!bytes)
                continue;
            tensor(workspace_mul(bytes, paged->slots));
            tensor(workspace_mul(bytes, paged->slots));
            state = workspace_add(state, workspace_mul(bytes, 2));
        }
    }
    out.paged_persistent = workspace_align(persistent, 4096);
    // Retained HTTP checkpoints plus one capture per active sequence.
    // Compressed pages are retained references inside the already counted pool.
    const uint64_t checkpoint_owners =
        luce::common::DEEPSEEK4_MAX_PREFIX_CHECKPOINTS + paged->slots;
    out.checkpoint_state =
        workspace_mul(workspace_align(workspace_add(state, page_scratch), 4096), checkpoint_owners);
    const uint64_t table_stride = (uint64_t(paged->max_ctx) + 127) / 128;
    out.transport = workspace_align(
        workspace_mul(workspace_add(workspace_add(vocabulary, embedding), table_stride), 5 * 4),
        4096);
    out.capacity = workspace_add(
        workspace_add(out.execution,out.replay_signature),
        workspace_add(out.paged_persistent, workspace_add(out.checkpoint_state, out.transport)));
    if (mtp) {
        if (mtp->slots != paged->slots)
            throw std::invalid_argument("MTP/target slot geometry mismatch");
        const auto mp = plan_paged_mtp_memory(*mtp);
        out.mtp_workspace = mp.workspace_bytes;
        out.shared_mtp_weights = mp.shared_weights; // Separate immutable admission bucket.
        out.capacity = workspace_add(out.capacity, out.mtp_workspace);
    }
    return out;
}

// Only execution's reproducible cache surplus is optional. Paged canonical
// payloads, snapshots, transport and MTP working owners remain fixed.
inline uint64_t startup_workspace_fixed_bytes(const StartupWorkspacePlan &plan) {
    return workspace_add(workspace_add(plan.paged_persistent, plan.checkpoint_state),
                         workspace_add(plan.replay_signature,workspace_add(plan.transport, plan.mtp_workspace)));
}

struct DerivedExecutionWorkspace {
    bool complete = false;
    uint64_t minimum = 0;
};

inline StartupWorkspacePlan with_derived_execution_workspace(
        const StartupWorkspacePlan &plan, const DerivedExecutionWorkspace &derived) {
    if (!derived.complete || !derived.minimum)
        throw std::invalid_argument("complete nonzero derived execution bound required");
    const uint64_t fixed = startup_workspace_fixed_bytes(plan);
    if (workspace_add(fixed, plan.execution) != plan.capacity ||
        !plan.execution_floor || plan.execution_floor > plan.execution ||
        plan.execution > plan.preferred_execution)
        throw std::invalid_argument("inconsistent startup workspace plan");
    StartupWorkspacePlan out = plan;
    out.execution_floor = derived.minimum;
    out.preferred_execution = std::max(plan.preferred_execution, derived.minimum);
    out.execution = out.preferred_execution;
    out.capacity = workspace_add(fixed, out.execution);
    out.derived_execution_complete = true;
    return out;
}

// Internal startup policy, not a user memory setting. Floor-only admission
// defers reproducible cache surplus until real materialization is accounted.
enum class StartupWorkspacePreference { preferred, floor_only };

struct StartupWorkspaceAdmission {
    StartupWorkspacePlan workspace;
    luce::common::BaselineStartupAdmission baseline;
};

// fixed_nonworkspace includes immutable weights (including shared MTP), the
// host guard and control owners, but excludes every term in plan.capacity.
// Without a complete derived floor, the legacy execution allowance is fixed.
inline StartupWorkspaceAdmission admit_startup_workspace(
        const StartupWorkspacePlan &plan, uint64_t available,
        uint64_t fixed_nonworkspace, uint64_t baseline,
        uint64_t minimum_expert_working_set,
        StartupWorkspacePreference preference = StartupWorkspacePreference::preferred) {
    const uint64_t fixed_workspace = startup_workspace_fixed_bytes(plan);
    if (!plan.execution_floor || plan.execution_floor > plan.execution ||
        plan.execution > plan.preferred_execution ||
        workspace_add(fixed_workspace, plan.execution) != plan.capacity ||
        (!plan.derived_execution_complete &&
         (plan.execution_floor != plan.execution || plan.preferred_execution != plan.execution)))
        throw std::invalid_argument("inconsistent startup workspace admission");
    const uint64_t requested_execution = preference == StartupWorkspacePreference::floor_only
        ? plan.execution_floor : plan.preferred_execution;
    const auto selected = luce::common::admit_baseline_execution_startup(
        available, workspace_add(fixed_nonworkspace, fixed_workspace), baseline,
        minimum_expert_working_set, plan.execution_floor, requested_execution);
    StartupWorkspaceAdmission out{plan, selected.baseline};
    out.workspace.execution = selected.execution_capacity;
    out.workspace.capacity = workspace_add(fixed_workspace, selected.execution_capacity);
    return out;
}

} // namespace luce::deepseek4
