#pragma once
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <vector>
namespace luce::common {
template<class T> class BufferView {
    T *data_ = nullptr;
    size_t size_ = 0;
public:
    BufferView() = default;
    BufferView(T *data, size_t size) : data_(data), size_(size) {
        if (size && !data) throw std::invalid_argument("null bounded view");
    }
    T *data() const { return data_; }
    size_t size() const { return size_; }
    bool empty() const { return !size_; }
    T *begin() const { return data_; }
    T *end() const { return size_ ? data_ + size_ : data_; }
    T &operator[](size_t index) const { return data_[index]; }
    T &back() const { return data_[size_-1]; }
    BufferView subspan(size_t offset, size_t count) const {
        if (offset > size_ || count > size_ - offset) throw std::out_of_range("bounded view");
        return {offset ? data_ + offset : data_, count};
    }
};
// Request-owner views never grow or spill into pageable fallback. The legacy
// form preserves vector semantics for existing dense compatibility callers.
template<class T> class BoundedHostBuffer {
    std::vector<T> legacy_;
    BufferView<T> bounded_;
    size_t size_ = 0;
public:
    void bind(BufferView<T> values) {
        if (bounded() || legacy_.capacity() || size_ || !values.data() || !values.size())
            throw std::invalid_argument("invalid admitted buffer binding");
        bounded_ = values;
    }
    bool bounded() const { return bounded_.data() != nullptr; }
    void reserve(size_t count) {
        if (bounded()) { if (count > bounded_.size()) throw std::length_error("bounded reserve"); }
        else legacy_.reserve(count);
    }
    void resize(size_t count) {
        if (bounded()) { if (count > bounded_.size()) throw std::length_error("bounded capacity exceeded"); }
        else legacy_.resize(count);
        size_ = count;
    }
    void clear() { resize(0); }
    void assign(size_t count, const T &value) { resize(count); std::fill_n(data(), count, value); }
    template<class Iterator> void assign(Iterator first, Iterator last) {
        if (first == last) { resize(0); return; }
        const auto count = std::distance(first, last);
        if (count < 0) throw std::invalid_argument("reversed bounded assignment");
        resize(size_t(count)); std::copy(first, last, data());
    }
    void push_back(const T &value) { const auto n=size(); resize(n+1); data()[n]=value; }
    size_t size() const { return bounded() ? size_ : legacy_.size(); }
    bool empty() const { return !size(); }
    T *data() { return bounded() ? bounded_.data() : legacy_.data(); }
    const T *data() const { return bounded() ? bounded_.data() : legacy_.data(); }
    T *begin() { return data(); }
    T *end() { return size() ? data()+size() : data(); }
    const T *begin() const { return data(); }
    const T *end() const { return size() ? data()+size() : data(); }
    T &operator[](size_t n) { return data()[n]; }
    const T &operator[](size_t n) const { return data()[n]; }
    T &front() { return data()[0]; }
    T &back() { return data()[size()-1]; }
    const T &back() const { return data()[size()-1]; }
    BufferView<T> span() { return {data(),size()}; }
    BufferView<const T> view() const { return {data(),size()}; }
    std::vector<T> &legacy() {
        if (bounded()) throw std::logic_error("admitted buffer cannot allocate legacy storage");
        return legacy_;
    }
};
} // namespace luce::common
