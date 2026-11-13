#pragma once
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace luce::common {
// Immutable request policy. These profiles share the same model's tensors,
// but not cached activations or promotion demand.
enum class ServingProfile : uint8_t { full, fast_1bit, fast_2bit };
inline std::string_view serving_profile_model(ServingProfile profile) {
    switch (profile) {
    case ServingProfile::full: return "ds41";
    case ServingProfile::fast_1bit: return "ds41-fast-1bit";
    case ServingProfile::fast_2bit: return "ds41-fast-2bit";
    }
    throw std::invalid_argument("invalid serving profile");
}
inline std::optional<ServingProfile> serving_profile_from_model(std::string_view model) {
    if (model == "ds41") return ServingProfile::full;
    if (model == "ds41-fast-1bit") return ServingProfile::fast_1bit;
    if (model == "ds41-fast-2bit") return ServingProfile::fast_2bit;
    return std::nullopt;
}
inline int serving_profile_desired_expert_bits(ServingProfile profile) {
    switch (profile) {
    case ServingProfile::full: return 4;
    case ServingProfile::fast_1bit: return 1;
    case ServingProfile::fast_2bit: return 2;
    }
    throw std::invalid_argument("invalid serving profile");
}
inline bool serving_profile_drives_promotions(ServingProfile profile) {
    (void)serving_profile_desired_expert_bits(profile);
    return profile == ServingProfile::full;
}
inline bool serving_profiles_share_kv(ServingProfile a, ServingProfile b) {
    (void)serving_profile_desired_expert_bits(a);
    (void)serving_profile_desired_expert_bits(b);
    return a == b;
}
} // namespace luce::common
