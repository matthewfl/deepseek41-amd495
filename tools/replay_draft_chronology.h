#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace ds41_replay {
inline int validate_append(const std::vector<float> &previous, int previous_position,
                           const std::vector<float> &current, int position,
                           int context, int features_per_row, int maximum_step = 3) {
    const int64_t delta = int64_t(position) - previous_position;
    if (delta < 1 || delta > maximum_step || delta > context ||
        previous.size() != size_t(context) * features_per_row || current.size() != previous.size())
        throw std::runtime_error("chronological capture position/window gap");
    const size_t retained = size_t(context - delta) * features_per_row;
    if (std::memcmp(previous.data() + size_t(delta) * features_per_row,
                    current.data(), retained * sizeof(float)))
        throw std::runtime_error("chronological captured feature overlap differs bytewise");
    return int(delta);
}
}
