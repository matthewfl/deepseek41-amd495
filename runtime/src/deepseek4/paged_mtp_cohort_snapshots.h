#pragma once
#include "paged_mtp_cohort_journal.h"
#include "deepseek4_paged_prefix_snapshots.h"
#include <array>
#include <optional>
namespace luce::common {
// Cohort graph addressing only. State images belong to independent existing
// per-slot rollback owners; journal images have a separate global row layout.
struct DeepSeek4PagedCohortSnapshots {
    struct Destination {
        int slot;
        uint32_t local_row;
        unsigned char *host, *device;
        size_t state_bytes;
        std::shared_ptr<void> owner;
    };
    PagedMtpCohortRows manifest;
    std::array<DeepSeek4PagedPrefixSnapshots, PagedMtpCohortRows::max_slots> slot_snapshots;
    std::optional<Destination> destination(size_t global_row, bool require_device = true) const {
        const auto image = manifest.state_prefix_image(global_row);
        if (!image) return std::nullopt;
        size_t sequence = 0;
        while (sequence < manifest.slots && manifest.sequences[sequence].slot != manifest.row_slots[global_row])
            ++sequence;
        if (sequence == manifest.slots) throw std::logic_error("cohort snapshot slot mapping");
        const auto &snapshots = slot_snapshots[sequence];
        if (!snapshots.owner || !snapshots.data || (require_device && !snapshots.device_data) ||
            !snapshots.state_bytes || snapshots.stride < snapshots.state_bytes ||
            *image >= snapshots.prefixes || snapshots.bytes / snapshots.stride <= *image)
            throw std::invalid_argument("cohort snapshot admitted destination");
        return Destination{manifest.row_slots[global_row], uint32_t(*image),
            snapshots.data + *image * snapshots.stride,
            snapshots.device_data ? snapshots.device_data + *image * snapshots.stride : nullptr,
            snapshots.state_bytes, snapshots.owner};
    }
};
} // namespace luce::common
