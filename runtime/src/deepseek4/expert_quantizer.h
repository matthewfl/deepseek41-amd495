#pragma once
// Worker-only adapters to existing ggml IQ2_XXS, Q2_K and IQ1_S encoders.
// A codec's availability here does not establish runtime kernel qualification.
#include "expert_quantizer_policy.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory_resource>
#include <span>
#include <stdexcept>
#include <vector>

namespace luce::deepseek4::quantization {
struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("idle expert quantization cancelled") {}
};
using Checkpoint = std::function<bool()>; // true only while idle lease is valid
void checkpoint(const Checkpoint &alive);
unsigned configured_iq1_row_workers();
struct NativeProjection {
    size_t rows = 0, cols = 0;
    std::span<const uint8_t> weights, scales;
    void validate() const;
    void decode_row(size_t row, std::span<float> out) const;
};
struct CompactProjection {
    int type = 0;
    size_t rows = 0, cols = 0;
    std::pmr::vector<uint8_t> payload;
    CompactProjection(int t = 0, size_t r = 0, size_t c = 0,
                      std::pmr::memory_resource *resource = std::pmr::get_default_resource())
        : type(t), rows(r), cols(c), payload(resource) {}
    CompactProjection(const CompactProjection &) = delete;
    CompactProjection &operator=(const CompactProjection &) = delete;
    CompactProjection(CompactProjection &&) = default;
    CompactProjection &operator=(CompactProjection &&other) {
        if (this == &other)
            return *this;
        if (payload.get_allocator().resource() != other.payload.get_allocator().resource())
            throw std::invalid_argument("compact payload allocator/lease change");
        type = other.type;
        rows = other.rows;
        cols = other.cols;
        payload = std::move(other.payload);
        return *this;
    }
    size_t row_bytes() const;
    void validate() const;
    void decode_row(size_t row, std::span<float> out) const;
};
// Cancellation callbacks stay serialized even when IQ1 rows run in parallel.
// Importance is E[x_k^2] from CALIBRATION requests only. Existing encoders
// receive the exact vector without custom codebook or integer reinterpretation.
CompactProjection encode(const NativeProjection &source, int ggml_type,
                         std::span<const float> importance, const Checkpoint &alive,
                         std::pmr::memory_resource *resource = std::pmr::get_default_resource(),
                         unsigned row_workers = 0);
} // namespace luce::deepseek4::quantization
