#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace luce::common {
struct DSparkContextGeometry {
    uint64_t head_dim = 0, window = 0, layers = 0;
};
// Two ping-pong F32 projected-context windows. Both the runtime allocator and
// startup admission use this exact geometry; weights and graph scratch differ.
inline uint64_t dspark_projected_context_bytes(const DSparkContextGeometry &g) {
    uint64_t bytes = 2 * sizeof(float);
    for (uint64_t n : {g.head_dim, g.window, g.layers}) {
        if (!n || n > UINT64_MAX / bytes)
            throw std::invalid_argument("invalid DSpark projected-window geometry");
        bytes *= n;
    }
    if (bytes > SIZE_MAX)
        throw std::overflow_error("DSpark projected-window host size overflow");
    return bytes;
}
// Zero-context portable fallback is a separate host window. Existing runtime
// uses std::vector here; capacity reservation does not prove pinned ownership.
inline uint64_t dspark_context_host_bytes(const DSparkContextGeometry &g) {
    return dspark_projected_context_bytes(g) / 2;
}
} // namespace luce::common
