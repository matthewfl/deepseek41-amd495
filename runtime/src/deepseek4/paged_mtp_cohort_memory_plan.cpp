#include "paged_mtp_cohort_memory_plan.h"
#include "deepseek4_internal.h"
namespace luce::common {
PagedMtpCohortOwnerMemoryPlan plan_paged_mtp_cohort_owners(
        const DeepSeek4PagedCache &cache, size_t embedding, size_t vocabulary,
        size_t feature_columns, size_t journal_bytes) {
    using luce::deepseek4::workspace_add;
    using luce::deepseek4::workspace_align;
    using luce::deepseek4::workspace_mul;
    if (cache.plan.slots != 4 || cache.plan.max_ctx < 3 || !cache.plan.max_blocks_per_sequence)
        throw std::invalid_argument("cohort owner plan requires four-slot cache");
    PagedMtpCohortOwnerMemoryPlan out;
    out.slot_rollback_payload = DeepSeek4PagedMtpRollback::required_bytes(cache, out.width);
    out.slot_rollback_charge = workspace_align(out.slot_rollback_payload, 4096);
    out.all_rollback_charge = workspace_mul(out.slot_rollback_charge, out.slots);
    out.lane_payload = PagedMtpCohortLaneLayout(embedding, vocabulary, feature_columns,
                                             cache.plan.max_blocks_per_sequence).bytes;
    out.lane_charge = workspace_align(out.lane_payload, 4096);
    out.journal_payload = PagedMtpCohortJournalLayout(journal_bytes).bytes;
    out.journal_charge = workspace_align(out.journal_payload, 4096);
    out.journal_backup_bytes = journal_bytes;
    out.total_charge = workspace_add(out.all_rollback_charge,
                                    workspace_add(out.lane_charge, out.journal_charge));
    return out;
}
} // namespace luce::common
