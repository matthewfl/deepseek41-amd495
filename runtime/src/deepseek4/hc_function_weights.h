#pragma once

#include "ggml.h"
#include "shared_immutable_array.h"
#include <variant>

namespace luce::deepseek4 {
// One immutable allocation retains the checkpoint's scalar encoding. The view
// travels with its owner, so CPU evaluation and GPU mirrors cannot accidentally
// interpret official F32 bytes as a legacy F16 matrix.
class HcFunctionWeights {
    using Half = SharedImmutableArray<uint16_t>;
    using Float = SharedImmutableArray<float>;
    std::variant<Half, Float> storage_;

public:
    HcFunctionWeights() = default;
    explicit HcFunctionWeights(Half values) : storage_(std::move(values)) {}
    explicit HcFunctionWeights(Float values) : storage_(std::move(values)) {}

    template <class Fill>
    static HcFunctionWeights allocate_and_fill(
            ggml_type type, size_t count,
            std::unique_ptr<ggml_cuda_workspace_reservation> ticket,
            std::shared_ptr<luce::common::PinnedOwnerPool> pool, Fill &&fill) {
        if (type == GGML_TYPE_F16) {
            return HcFunctionWeights(Half::allocate_and_fill(count, std::move(ticket), std::move(pool),
                [&](uint16_t *out, size_t n) { fill(out, n * sizeof(*out)); }));
        }
        if (type == GGML_TYPE_F32) {
            return HcFunctionWeights(Float::allocate_and_fill(count, std::move(ticket), std::move(pool),
                [&](float *out, size_t n) { fill(out, n * sizeof(*out)); }));
        }
        throw std::invalid_argument("HC function weights require native F16 or F32");
    }

    ggml_type type() const { return std::holds_alternative<Float>(storage_) ? GGML_TYPE_F32 : GGML_TYPE_F16; }
    size_t size() const { return std::visit([](const auto &values) { return values.size(); }, storage_); }
    size_t nbytes() const { return size() * (type() == GGML_TYPE_F32 ? sizeof(float) : sizeof(uint16_t)); }
    const void *data() const { return std::visit([](const auto &values) -> const void * { return values.data(); }, storage_); }
    const uint16_t *half_data() const { return type() == GGML_TYPE_F16 ? std::get<Half>(storage_).data() : nullptr; }
    bool admitted() const { return std::visit([](const auto &values) { return values.admitted(); }, storage_); }
    void clear() { storage_ = Half{}; }

    template <class HalfDot>
    float dot_row(size_t row, const float *input, size_t cols, HalfDot &&half_dot) const {
        if (!cols || row >= size() / cols || size() % cols || !input)
            throw std::out_of_range("HC immutable matrix row");
        if (type() == GGML_TYPE_F16)
            return half_dot(std::get<Half>(storage_).data() + row * cols, input, int(cols));
        const float *weights = std::get<Float>(storage_).data() + row * cols;
        float result = 0;
        for (size_t column = 0; column < cols; ++column)
            result += weights[column] * input[column];
        return result;
    }
};
} // namespace luce::deepseek4
