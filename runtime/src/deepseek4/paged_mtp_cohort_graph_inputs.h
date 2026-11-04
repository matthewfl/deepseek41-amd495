#pragma once
#include "paged_mtp_cohort_snapshots.h"
namespace luce::common {
// Explicit admitted mappings for one externally frozen cohort evaluation.
// Journal images are ALL global rows, layer-major; state images remain per slot.
struct DeepSeek4PagedCohortGraphInputs {
    DeepSeek4PagedCohortSnapshots snapshots;
    std::shared_ptr<void> active_transaction, journal_owner;
    unsigned char *journal_host = nullptr, *journal_device = nullptr;
    size_t journal_bytes = 0, journal_layer_bytes = 0;
};
}
