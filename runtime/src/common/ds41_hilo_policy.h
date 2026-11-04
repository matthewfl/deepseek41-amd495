#pragma once
#include <string_view>
#include <cstddef>
namespace luce::common {
enum class Ds41HiloPolicy { NativeOnly, ExperimentalQ12Hilo };
inline bool parse_ds41_hilo_policy(std::string_view value, Ds41HiloPolicy &out) {
    if (value == "native_only") { out = Ds41HiloPolicy::NativeOnly; return true; }
    if (value == "experimental_q12_hilo") { out = Ds41HiloPolicy::ExperimentalQ12Hilo; return true; }
    return false;
}
inline const char *ds41_hilo_policy_name(Ds41HiloPolicy policy) {
    switch (policy) {
    case Ds41HiloPolicy::NativeOnly: return "native_only";
    case Ds41HiloPolicy::ExperimentalQ12Hilo: return "experimental_q12_hilo";
    default: return "invalid";
    }
}
inline bool ds41_hilo_exact_gfx1151(std::string_view arch) {
    return arch == "gfx1151" || (arch.size() >= 8 && arch.substr(0, 8) == "gfx1151:");
}
// Runtime facts come from backend/loader admission, never from user settings.
inline bool ds41_hilo_experimental_admitted(Ds41HiloPolicy policy, bool exact_gfx1151,
        bool allocation_union, unsigned admitted_rows, std::size_t expected, std::size_t matched) {
    return policy == Ds41HiloPolicy::ExperimentalQ12Hilo && exact_gfx1151 &&
        allocation_union && admitted_rows == 12 && expected > 0 && matched == expected;
}
} // namespace luce::common
