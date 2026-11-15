#include "expert_quantizer.h"
#include "common/blocking_row_pool.h"
#include "ggml-quants.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <string_view>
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
        type != GGML_TYPE_IQ1_S)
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
    else if (type == GGML_TYPE_IQ1_S)
        dequantize_row_iq1_s(reinterpret_cast<const block_iq1_s *>(p), out.data(), cols);
    else
        throw std::invalid_argument("unsupported expert codec");
}
unsigned configured_iq1_row_workers() {
    static const unsigned configured=[] {
        const char *value=std::getenv("LUCE_DS41_IQ1_ROW_WORKERS");
        if(!value)return 16u;
        if(std::string_view(value)=="1")return 1u;
        if(std::string_view(value)=="8")return 8u;
        if(std::string_view(value)=="16")return 16u;
        throw std::invalid_argument("IQ1 row workers must be 1, 8 or 16");
    }();
    return configured;
}
CompactProjection encode(const NativeProjection &source, int type,
                         std::span<const float> importance, const Checkpoint &alive,
                         std::pmr::memory_resource *resource, unsigned row_workers) {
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
    // Initialize only the requested codec: preparing ordinary IQ2/Q2 experts
    // must not pay for the optional IQ1 lookup table. Initialization is global;
    // never ggml_quantize_free while the server lives.
    static std::once_flag iq2_initialized, iq1_initialized;
    if (type == GGML_TYPE_IQ2_XXS)
        std::call_once(iq2_initialized, [] { ggml_quantize_init(GGML_TYPE_IQ2_XXS); });
    if (type == GGML_TYPE_IQ1_S)
        std::call_once(iq1_initialized, [] { ggml_quantize_init(GGML_TYPE_IQ1_S); });
    out.payload.resize(source.rows * bytes);
    if(!row_workers) {
        row_workers=type==GGML_TYPE_IQ1_S && source.rows>=32?configured_iq1_row_workers():1;
    }
    if(row_workers<1 || row_workers>MaxIq1RowWorkers)
        throw std::invalid_argument("expert row worker bound");
    std::mutex checkpoint_mutex;
    const auto encode_row=[&](size_t r,std::span<float> row) {
        {std::lock_guard<std::mutex> lock(checkpoint_mutex);checkpoint(alive);}
        source.decode_row(r,row);
        const size_t got=ggml_quantize_chunk(ggml_type(type),row.data(),
            out.payload.data()+r*bytes,0,1,source.cols,importance.data());
        if(got!=bytes)throw std::runtime_error("ggml encoder payload size mismatch");
    };
    if(row_workers==1) {
        std::vector<float> row(source.cols);
        for(size_t r=0;r<source.rows;++r)encode_row(r,row);
    } else {
        const auto workers=std::min<size_t>(row_workers,source.rows);
        std::pmr::vector<float> private_rows(resource);
        private_rows.resize(workers*source.cols);
        static common::BlockingRowPool pool(MaxIq1RowWorkers);
        std::atomic<bool> failed=false;
        std::exception_ptr failure;
        std::mutex failure_mutex;
        // Pool callbacks cannot throw. Drain every borrowed callback before
        // propagating cancellation/errors or returning the output allocation.
        pool.run_custom(int(workers),[&](int worker) noexcept {
            try {
                std::span<float> row(private_rows.data()+size_t(worker)*source.cols,source.cols);
                const auto begin=source.rows*size_t(worker)/workers;
                const auto end=source.rows*(size_t(worker)+1)/workers;
                for(size_t r=begin;r<end && !failed.load(std::memory_order_relaxed);++r)
                    encode_row(r,row);
            } catch(...) {
                std::lock_guard<std::mutex> lock(failure_mutex);
                if(!failure)failure=std::current_exception();
                failed.store(true,std::memory_order_relaxed);
            }
        });
        if(failure)std::rethrow_exception(failure);
    }
    checkpoint(alive);
    return out;
}
} // namespace luce::deepseek4::quantization
