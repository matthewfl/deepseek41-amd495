#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace luce::common {
struct SerialBulkHistogramCounts {
    std::vector<int32_t> counts;
    uint64_t total = 0, native = 0, iq1 = 0, iq2 = 0;
};
inline SerialBulkHistogramCounts
validate_serial_bulk_histogram(int tokens, int routes, int experts,
                               const std::vector<int32_t> &bounds,
                               const std::vector<uint8_t> &formats) {
    if (tokens < 6 || tokens > 8192 || routes != 6 || experts < 6 || experts > 4096 ||
        bounds.size() != size_t(experts + 1) || formats.size() != size_t(experts) ||
        bounds.front() != 0 || bounds.back() != tokens * routes)
        throw std::runtime_error("serial histogram dimensions/total invalid");
    SerialBulkHistogramCounts out;
    out.counts.resize(experts);
    for (int e = 0; e < experts; ++e) {
        if (bounds[e] < 0 || bounds[e + 1] < bounds[e] ||
            (formats[e] != 1 && formats[e] != 4 && formats[e] != 16))
            throw std::runtime_error("serial histogram bounds/format invalid");
        auto n = bounds[e + 1] - bounds[e];
        if (n > tokens)
            throw std::runtime_error("serial histogram duplicate/excess expert routes");
        out.counts[e] = n;
        out.total += n;
        (formats[e] == 4 ? out.native : formats[e] == 1 ? out.iq1 : out.iq2) += n;
    }
    return out;
}
// Caller serializes claim + write + commit. Failed writes close the diagnostic.
class SerialBulkHistogramClaims {
    uint64_t request_ = 0, position_ = 0;
    std::array<bool, 40> layers_{};
    size_t read_bytes_ = 0, json_bytes_ = 0;
    bool closed_ = false;

  public:
    bool eligible(uint64_t request, uint64_t position, int layer, uint64_t minimum) {
        if (closed_ || !request || position < minimum)
            return false;
        if (layer < 0 || layer >= 40)
            throw std::runtime_error("serial histogram layer invalid");
        if (!request_) {
            request_ = request;
            position_ = position;
        }
        if (request_ != request || position_ != position) {
            closed_ = true;
            return false;
        }
        return !layers_[size_t(layer)];
    }
    void check_budget(int layer, size_t read, size_t json) const {
        if (!request_ || closed_ || layer < 0 || layer >= 40 || layers_[size_t(layer)] ||
            read > (1u << 20) - read_bytes_ || json > 65536 || json > (2u << 20) - json_bytes_)
            throw std::runtime_error("serial histogram diagnostic budget exceeded");
    }
    void commit(int layer, size_t read, size_t json) {
        check_budget(layer, read, json);
        layers_[size_t(layer)] = true;
        read_bytes_ += read;
        json_bytes_ += json;
    }
    void fail() { closed_ = true; }
};
} // namespace luce::common
