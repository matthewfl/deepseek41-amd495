#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
namespace luce::common {
// Token-major target features, captured in the requested layer order. The
// half-open token interval ends at the committed position. owner keeps every
// byte behind data alive; a missing tail must not be treated as warm context.
struct DeepSeek4PagedTargetFeatures {
    int64_t first_position = 0;
    size_t rows = 0, columns = 0;
    const float *data = nullptr;
    std::shared_ptr<const void> owner;
};
// Mutable admitted window. rows is capacity; the consumer tracks valid rows.
struct DeepSeek4PagedTargetFeatureWindow {
    size_t rows = 0, columns = 0;
    float *data = nullptr;
    std::shared_ptr<void> owner;
};
struct DeepSeek4PagedTargetCapturePlan {
    std::vector<int> layer_ids;
    size_t window_rows = 0;
};
} // namespace luce::common
