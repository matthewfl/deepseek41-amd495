#pragma once
#include <cstdint>
namespace luce::deepseek4 {
// Physical telemetry, not descriptor retirement or booked-byte refunds, grants
// admission. Baseline reclaim is permitted only after optional physical drain.
enum class OptionalMaterializationAction { admitted, retire_optional, wait_for_release, reclaim_baseline };
inline OptionalMaterializationAction optional_materialization_action(
        uint64_t deficit, uint64_t optional_physical, bool candidate) noexcept {
    if (!deficit) return OptionalMaterializationAction::admitted;
    if (!optional_physical) return OptionalMaterializationAction::reclaim_baseline;
    return candidate ? OptionalMaterializationAction::retire_optional
                     : OptionalMaterializationAction::wait_for_release;
}
}
