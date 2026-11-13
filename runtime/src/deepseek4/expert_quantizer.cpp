#include "expert_quantizer.h"
#include "ggml-quants.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace luce::deepseek4::quantization {
void checkpoint(const Checkpoint &alive) {
    if (!alive || !alive())
        throw Cancelled{};
}
void NativeProjection::validate() const {
    if (!rows || rows > 8192 || !cols || cols > 8192 || cols % 256 ||
        weights.size() != rows * (cols / 2) || scales.size() != rows * (cols / 32))
        throw std::invalid_argument("canonical FP4/E8M0 projection geometry");
    if (std::find(scales.begin(), scales.end(), uint8_t(255)) != scales.end())
        throw std::invalid_argument("invalid canonical E8M0 scale");
}
void NativeProjection::decode_row(size_t row, std::span<float> out) const {
    if (row >= rows || out.size() != cols)
        throw std::out_of_range("native row");
    static constexpr float values[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (size_t k = 0; k < cols; ++k) {
        const uint8_t code = (weights[row * (cols / 2) + k / 2] >> (4 * (k & 1))) & 15;
        const uint8_t exponent = scales[row * (cols / 32) + k / 32];
        // E8M0 includes the subnormal 2^-127 representation.
        const float scale = std::ldexp(1.0f, int(exponent) - 127);
        out[k] = (code & 8 ? -values[code & 7] : values[code & 7]) * scale;
        if (!std::isfinite(out[k]))
            throw std::invalid_argument("nonfinite official weight");
    }
}
size_t CompactProjection::row_bytes() const {
    if (type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_Q2_K &&
        type != GGML_TYPE_Q1_0 && type != GGML_TYPE_Q2_0)
        throw std::invalid_argument("unsupported expert codec");
    return ggml_row_size(ggml_type(type), cols);
}
void CompactProjection::validate() const {
    if (!rows || rows > 8192 || !cols || cols > 8192 || cols % 256 ||
        payload.size() != rows * row_bytes())
        throw std::invalid_argument("compact geometry");
}
void CompactProjection::decode_row(size_t row, std::span<float> out) const {
    if (row >= rows || out.size() != cols)
        throw std::out_of_range("compact row");
    const auto *p = payload.data() + row * row_bytes();
    if (type == GGML_TYPE_IQ2_XXS)
        dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs *>(p), out.data(), cols);
    else if (type == GGML_TYPE_Q2_K)
        dequantize_row_q2_K(reinterpret_cast<const block_q2_K *>(p), out.data(), cols);
    else if (type == GGML_TYPE_Q1_0)
        dequantize_row_q1_0(reinterpret_cast<const block_q1_0 *>(p), out.data(), cols);
    else if (type == GGML_TYPE_Q2_0)
        dequantize_row_q2_0(reinterpret_cast<const block_q2_0 *>(p), out.data(), cols);
    else
        throw std::invalid_argument("unsupported expert codec");
}
CompactProjection encode(const NativeProjection &source, int type,
                         std::span<const float> importance, const Checkpoint &alive,
                         std::pmr::memory_resource *resource) {
    checkpoint(alive);
    source.validate();
    if (importance.size() != source.cols ||
        std::any_of(importance.begin(), importance.end(),
                    [](float x) { return !std::isfinite(x) || x < 0; }))
        throw std::invalid_argument("finite calibration feature importance required");
    if (std::none_of(importance.begin(), importance.end(), [](float x) { return x > 0; }))
        throw std::invalid_argument("empty calibration information");
    CompactProjection out{type, source.rows, source.cols, resource};
    const auto bytes = out.row_bytes();
    // ggml's IQ2 lookup initialization is process-global; do it once before
    // row cancellation points. Never ggml_quantize_free while server lives.
    static std::once_flag initialized;
    std::call_once(initialized, [] { ggml_quantize_init(GGML_TYPE_IQ2_XXS); });
    out.payload.resize(source.rows * bytes);
    std::vector<float> row(source.cols);
    for (size_t r = 0; r < source.rows; ++r) {
        checkpoint(alive);
        source.decode_row(r, row);
        const size_t got =
            ggml_quantize_chunk(ggml_type(type), row.data(), out.payload.data() + r * bytes, 0, 1,
                                source.cols, importance.data());
        if (got != bytes)
            throw std::runtime_error("ggml encoder payload size mismatch");
    }
    checkpoint(alive);
    return out;
}
} // namespace luce::deepseek4::quantization
