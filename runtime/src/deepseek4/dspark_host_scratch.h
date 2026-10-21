#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <stdexcept>
#include <vector>

namespace luce::common {
template<class T> class DSparkSpan {
    T *data_ = nullptr;
    size_t size_ = 0;
public:
    DSparkSpan() = default;
    DSparkSpan(T *data, size_t size) : data_(data), size_(size) {}
    T *data() const { return data_; }
    size_t size() const { return size_; }
    bool empty() const { return size() == 0; }
    DSparkSpan subspan(size_t offset, size_t count) const {
        if (offset > size_ || count > size_ - offset) throw std::out_of_range("DSpark span");
        return {data_ + offset, count};
    }
};
// A vector compatibility sink or a bounded admitted output. Capacity is checked
// before a graph/readback writes; the bounded form never allocates a fallback.
class DSparkFloatOutput {
    std::vector<float> * vector_ = nullptr;
    DSparkSpan<float> bounded_;
public:
    explicit DSparkFloatOutput(std::vector<float> &v) : vector_(&v) {}
    explicit DSparkFloatOutput(DSparkSpan<float> v) : bounded_(v) {
        if (v.size() && !v.data()) throw std::invalid_argument("null DSpark bounded output");
    }
    void resize(size_t count) {
        if (vector_) vector_->resize(count);
        else if (count > bounded_.size()) throw std::length_error("DSpark output capacity exceeded");
    }
    float * data() const { return vector_ ? vector_->data() : bounded_.data(); }
    size_t capacity() const { return vector_ ? SIZE_MAX : bounded_.size(); }
};
class DSparkFloatBuffer {
    std::vector<float> legacy_;
    DSparkSpan<float> bounded_;
    size_t size_ = 0;
public:
    void bind(DSparkSpan<float> values) {
        if (!legacy_.empty() || size_) throw std::logic_error("DSpark buffer already initialized");
        if (!values.data() || !values.size()) throw std::invalid_argument("empty admitted DSpark buffer");
        bounded_ = values;
    }
    void resize(size_t count) {
        if (bounded_.data()) {
            if (count > bounded_.size()) throw std::length_error("DSpark scratch capacity exceeded");
        } else legacy_.resize(count);
        size_ = count;
    }
    void clear() { resize(0); }
    bool bounded() const { return bounded_.data() != nullptr; }
    std::vector<float> &legacy() {
        if (bounded()) throw std::logic_error("admitted DSpark buffer cannot allocate legacy storage");
        return legacy_;
    }
    void assign(size_t count, float value) { resize(count); std::fill_n(data(), count, value); }
    size_t size() const { return bounded_.data() ? size_ : legacy_.size(); }
    bool empty() const { return size() == 0; }
    float * data() { return bounded_.data() ? bounded_.data() : legacy_.data(); }
    const float * data() const { return bounded_.data() ? bounded_.data() : legacy_.data(); }
    float * begin() { return data(); }
    float * end() { return data() + size(); }
    DSparkSpan<float> span() { return {data(), size()}; }
};
struct DSparkHostScratch {
    std::shared_ptr<void> owner;
    DSparkSpan<float> noise, hidden, confidence, padded, padded_confidence, verify_features, verify_logits;
};
struct DSparkHostScratchGeometry {
    size_t embedding, block, capture_layers = 0, vocabulary = 0;
    static constexpr size_t verify_rows = 5;
    size_t values() const {
        if (!embedding || !block || !capture_layers || !vocabulary || block > (SIZE_MAX - 2) / 5 ||
            5 * block + 2 > SIZE_MAX / embedding)
            throw std::overflow_error("DSpark host scratch geometry overflow");
        const size_t count = embedding * (5 * block + 2);
        if (count > SIZE_MAX / sizeof(float)) throw std::overflow_error("DSpark host scratch byte overflow");
        if (capture_layers > SIZE_MAX / embedding / verify_rows || vocabulary > SIZE_MAX / verify_rows)
            throw std::overflow_error("DSpark verification geometry overflow");
        const size_t features = embedding * capture_layers * verify_rows;
        const size_t logits = vocabulary * verify_rows;
        if (features > SIZE_MAX - count || logits > SIZE_MAX - count - features ||
            count + features + logits > SIZE_MAX / sizeof(float))
            throw std::overflow_error("DSpark verification byte overflow");
        return count + features + logits;
    }
    size_t bytes() const { return values() * sizeof(float); }
    DSparkHostScratch bind(void *data, size_t bytes, std::shared_ptr<void> owner) const {
        if (!data || !owner || bytes < this->bytes() || uintptr_t(data) % alignof(float))
            throw std::invalid_argument("DSpark admitted host scratch shape/capacity");
        auto all = DSparkSpan<float>(static_cast<float *>(data), values());
        size_t offset = 0;
        auto take = [&](size_t n) { auto result = all.subspan(offset, n); offset += n; return result; };
        return {std::move(owner), take(embedding * block), take(embedding * block),
                take(embedding * block), take(embedding * (block + 1)), take(embedding * (block + 1)),
                take(embedding * capture_layers * verify_rows), take(vocabulary * verify_rows)};
    }
};
} // namespace luce::common
