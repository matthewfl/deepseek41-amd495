#pragma once
#include "common/bounded_host_buffer.h"
#include "common/sampler.h"
#include <array>
#include <new>
#include <type_traits>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <stdexcept>
#include <vector>

namespace luce::common {
template<class T> using DSparkSpan = BufferView<T>;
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
using DSparkFloatBuffer = BoundedHostBuffer<float>;
struct DSparkSamplingRowScratch {
    BufferView<float> logits, probabilities;
    BufferView<double> masses;
    BufferView<std::pair<double,int>> candidates;
    BufferView<std::pair<float,int>> distribution;
    BufferView<int32_t> counts, history;
};
struct DSparkHostScratch {
    std::shared_ptr<void> owner;
    DSparkSpan<float> noise, hidden, confidence, padded, padded_confidence, verify_features, verify_logits;
    std::array<DSparkSamplingRowScratch,5> sampling;
    BufferView<int32_t> history;
};
struct DSparkScratchCursor {
    unsigned char *base;
    size_t capacity, offset=0;
    template<class T> BufferView<T> take(size_t count) {
        if (offset>SIZE_MAX-(alignof(T)-1)) throw std::overflow_error("DSpark scratch alignment");
        offset=(offset+alignof(T)-1)/alignof(T)*alignof(T);
        if (count>(SIZE_MAX-offset)/sizeof(T)) throw std::overflow_error("DSpark scratch geometry");
        const auto end=offset+count*sizeof(T);
        if (end>capacity) throw std::length_error("DSpark scratch capacity");
        auto result=base ? BufferView<T>{reinterpret_cast<T*>(base+offset),count} : BufferView<T>{};
        if constexpr (!std::is_trivially_default_constructible_v<T>) {
            static_assert(std::is_trivially_destructible_v<T>);
            if (base) for (size_t i=0;i<count;++i) ::new (result.data()+i) T{};
        }
        offset=end;
        return result;
    }
};
struct DSparkHostScratchGeometry {
    size_t embedding, block, capture_layers=0, vocabulary=0, max_context=0;
    bool sampled=false;
    static constexpr size_t verify_rows=5;
    DSparkHostScratch layout(DSparkScratchCursor &cursor) const {
        if (!embedding || !block || !capture_layers || !vocabulary || block>SIZE_MAX-1 ||
            (sampled && (!max_context || max_context>SIZE_MAX-5)))
            throw std::overflow_error("DSpark host scratch geometry");
        auto multiply=[](size_t a,size_t b) {
            if (b && a>SIZE_MAX/b) throw std::overflow_error("DSpark scratch product");
            return a*b;
        };
        const auto hidden=multiply(embedding,block), padded=multiply(embedding,block+1);
        DSparkHostScratch result;
        result.noise=cursor.take<float>(hidden);
        result.hidden=cursor.take<float>(hidden);
        result.confidence=cursor.take<float>(hidden);
        result.padded=cursor.take<float>(padded);
        result.padded_confidence=cursor.take<float>(padded);
        result.verify_features=cursor.take<float>(multiply(multiply(embedding,capture_layers),verify_rows));
        result.verify_logits=cursor.take<float>(multiply(vocabulary,verify_rows));
        if (sampled) {
            result.history=cursor.take<int32_t>(max_context+1);
            for (auto &row:result.sampling) {
                row.logits=cursor.take<float>(vocabulary);
                row.probabilities=cursor.take<float>(vocabulary);
                row.masses=cursor.take<double>(vocabulary);
                row.candidates=cursor.take<std::pair<double,int>>(vocabulary);
                row.distribution=cursor.take<std::pair<float,int>>(vocabulary);
                row.counts=cursor.take<int32_t>(vocabulary);
                row.history=cursor.take<int32_t>(max_context+5);
            }
        }
        return result;
    }
    size_t bytes() const { DSparkScratchCursor cursor{nullptr,SIZE_MAX}; (void)layout(cursor);return cursor.offset; }
    size_t values() const { const auto n=bytes();return n/sizeof(float)+(n%sizeof(float)!=0); }
    DSparkHostScratch bind(void *data,size_t capacity,std::shared_ptr<void> owner) const {
        if (!data || !owner || uintptr_t(data)%alignof(std::max_align_t))
            throw std::invalid_argument("DSpark admitted scratch mapping");
        DSparkScratchCursor cursor{static_cast<unsigned char*>(data),capacity};
        auto result=layout(cursor); result.owner=std::move(owner); return result;
    }
};
} // namespace luce::common
