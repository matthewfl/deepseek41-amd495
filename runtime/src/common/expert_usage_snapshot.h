#pragma once

#include <cstdint>
#include <vector>

namespace luce::common {

// Cumulative committed-journal counters, already copied back by maintenance.
// Reading this snapshot never submits GPU work. Format/version describe the
// publication observed when maintenance consumed the counters; they must not be used to infer historical precision.
struct ExpertUsageEntry {
    int layer = 0, expert = 0;
    uint64_t total = 0, native = 0, last_window = 0, observed_version = 0;
    double frequency = 0;
    int observed_format = 0;
};
struct ExpertUsageSnapshot {
    uint64_t sequence = 0, age_ms = 0;
    std::vector<ExpertUsageEntry> entries;
};

} // namespace luce::common
