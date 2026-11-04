#pragma once
#include "deepseek4_paged_mtp_cohort.h"
#include "deepseek4_paged_mtp.h"
#include "deepseek4_paged_cache.h"
#include "startup_workspace_plan.h"
#include <stdexcept>
namespace luce::common {
struct PagedMtpCohortOwnerMemoryPlan {
    uint64_t slot_rollback_payload = 0, slot_rollback_charge = 0, all_rollback_charge = 0;
    uint64_t lane_payload = 0, lane_charge = 0;
    uint64_t journal_payload = 0, journal_charge = 0, journal_backup_bytes = 0;
    uint64_t total_charge = 0;
    uint32_t slots = 4, rows = 12, width = 3;
};
// Exact six-owner allocation policy: one isolated page-rounded arena per slot,
// one lane arena and one journal arena. No native/execution graph allowance is
// inferred here. All caller dimensions must come from the same authenticated
// target descriptors used to construct the transaction owner.
PagedMtpCohortOwnerMemoryPlan plan_paged_mtp_cohort_owners(
        const DeepSeek4PagedCache &cache, size_t embedding, size_t vocabulary,
        size_t feature_columns, size_t journal_bytes);

struct PagedMtpCohortFixedWorkspace {
    luce::deepseek4::StartupWorkspacePlan workspace;
    uint64_t serial_round_reservation = 0, replaced_serial_round = 0;
    uint64_t retained_serial_round_slack = 0, cohort_round = 0;
};
// Replace only the old serialized target-round owner, preserving canonical KV,
// request slots, retained prefixes, cold capture and immutable draft weights.
// The returned plan deliberately retains legacy execution admission. A complete
// wide-graph producer must separately establish a new execution floor before
// any production admission may use a reduced bank.
inline PagedMtpCohortFixedWorkspace replace_paged_mtp_serial_round(
        const luce::deepseek4::StartupWorkspacePlan &serial_workspace,
        const luce::deepseek4::PagedMtpMemoryPlan &serial_mtp,
        uint64_t serial_round_payload_bytes, const PagedMtpCohortOwnerMemoryPlan &cohort) {
    using luce::deepseek4::workspace_add;
    if (serial_workspace.derived_execution_complete ||
        serial_workspace.mtp_workspace != serial_mtp.workspace_bytes ||
        serial_workspace.shared_mtp_weights != serial_mtp.shared_weights ||
        !cohort.total_charge || !cohort.slot_rollback_payload || !cohort.lane_payload ||
        !cohort.journal_backup_bytes || cohort.slots != 4 || cohort.rows != 12 || cohort.width != 3 ||
        cohort.slot_rollback_charge != luce::deepseek4::workspace_align(cohort.slot_rollback_payload, 4096) ||
        cohort.all_rollback_charge != luce::deepseek4::workspace_mul(cohort.slot_rollback_charge, 4) ||
        cohort.lane_charge != luce::deepseek4::workspace_align(cohort.lane_payload, 4096) ||
        cohort.journal_charge != luce::deepseek4::workspace_align(cohort.journal_payload, 4096) ||
        cohort.journal_payload != PagedMtpCohortJournalLayout(cohort.journal_backup_bytes).bytes ||
        cohort.total_charge != workspace_add(cohort.all_rollback_charge,
            workspace_add(cohort.lane_charge, cohort.journal_charge)) ||
        workspace_add(serial_workspace.execution,
            luce::deepseek4::startup_workspace_fixed_bytes(serial_workspace)) != serial_workspace.capacity)
        throw std::invalid_argument("inconsistent serial/cohort workspace replacement");
    PagedMtpCohortFixedWorkspace out;
    out.workspace = serial_workspace;
    out.serial_round_reservation = workspace_add(serial_mtp.shared_round, serial_mtp.shared_rollback);
    out.replaced_serial_round = luce::deepseek4::workspace_align(serial_round_payload_bytes, 4096);
    if (!serial_round_payload_bytes || out.replaced_serial_round > out.serial_round_reservation ||
        out.serial_round_reservation - out.replaced_serial_round > 4096)
        throw std::invalid_argument("serial round physical producer charge");
    // Its two old plan terms can round to one extra page although the serial
    // producer owns one mapping. Preserve that slack; credit physical bytes only.
    out.retained_serial_round_slack = out.serial_round_reservation - out.replaced_serial_round;
    out.cohort_round = cohort.total_charge;
    if (out.replaced_serial_round > out.workspace.mtp_workspace ||
        out.replaced_serial_round > out.workspace.capacity)
        throw std::invalid_argument("serial round exceeds workspace");
    out.workspace.mtp_workspace = workspace_add(
        out.workspace.mtp_workspace - out.replaced_serial_round, out.cohort_round);
    out.workspace.capacity = workspace_add(
        out.workspace.capacity - out.replaced_serial_round, out.cohort_round);
    return out;
}
} // namespace luce::common
