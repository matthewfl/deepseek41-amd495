#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
namespace luce::common {
template <class T> struct NumericUploadSpan {
  T *pointer = nullptr;
  size_t count = 0;
  T *data() const { return pointer; }
  size_t size() const { return count; }
  T *begin() const { return pointer; }
  T *end() const { return count ? pointer + count : pointer; }
  T &operator[](size_t index) const { return pointer[index]; }
};
// Actual per-graph tensor-derived storage, not a fixed context-sized promise.
// Caller admits/pins bytes() before bind(); spans never own separate payloads.
struct NumericUploadLayout {
  size_t keys = 0, i32 = 0, i64 = 0, gather = 0, mask = 0, reader_bytes = 0;
  bool operator==(const NumericUploadLayout &o) const {
    return keys == o.keys && i32 == o.i32 && i64 == o.i64 &&
           gather == o.gather && mask == o.mask &&
           reader_bytes == o.reader_bytes;
  }
  bool contains(const NumericUploadLayout &o) const {
    return keys >= o.keys && i32 >= o.i32 && i64 >= o.i64 &&
           gather >= o.gather && mask >= o.mask &&
           reader_bytes >= o.reader_bytes;
  }
  struct Views {
    NumericUploadSpan<float> keys, mask;
    NumericUploadSpan<int32_t> i32, gather;
    NumericUploadSpan<int64_t> i64;
    void *reader = nullptr;
  };
  size_t bind(void *base, Views *out = nullptr) const {
    size_t offset = 0;
    auto take = [&](size_t count, size_t width, size_t align) {
      if (offset > std::numeric_limits<size_t>::max() - (align - 1))
        throw std::overflow_error("numeric upload alignment");
      offset = (offset + align - 1) / align * align;
      if (count > (std::numeric_limits<size_t>::max() - offset) / width)
        throw std::overflow_error("numeric upload extent");
      void *p = base ? static_cast<char *>(base) + offset : nullptr;
      offset += count * width;
      return p;
    };
    auto *k = static_cast<float *>(take(keys, 4, 4));
    auto *a = static_cast<int32_t *>(take(i32, 4, 4));
    auto *b = static_cast<int64_t *>(take(i64, 8, 8));
    auto *c = static_cast<int32_t *>(take(gather, 4, 4));
    auto *m = static_cast<float *>(take(mask, 4, 4));
    void *r = reader_bytes ? take(reader_bytes, 1, 4096) : nullptr;
    // Bounded long-context/<=5-row transport. Graph-derived extents still
    // require physical workspace admission before allocation or binding.
    if (offset > (size_t(256) << 20))
      throw std::length_error(
          "numeric upload requires " + std::to_string(offset) +
          " bytes; long-context bound is 256MiB");
    if (out)
      *out = {{k, keys}, {m, mask}, {a, i32}, {c, gather}, {b, i64}, r};
    return offset;
  }
  size_t bytes() const { return bind(nullptr); }
};
} // namespace luce::common
