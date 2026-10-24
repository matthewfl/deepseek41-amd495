#pragma once
#include <cstddef>
#include <cstring>
#include <utility>

// Preserve the exact serialized stream while amortizing tiny comparison calls.
// A failed sink never publishes a partially matched stream as a valid match.
template <class Emit, size_t Capacity = 2048> class ggml_eager_signature_buffer {
    Emit emit;
    unsigned char data[Capacity];
    size_t used = 0;
    bool valid = true;

  public:
    explicit ggml_eager_signature_buffer(Emit sink) : emit(std::move(sink)) {}
    bool flush() {
        if (!valid)
            return false;
        if (used && !emit(data, used)) {
            valid = false;
            return false;
        }
        used = 0;
        return true;
    }
    bool write(const void *source, size_t bytes) {
        if (!valid)
            return false;
        const auto *p = static_cast<const unsigned char *>(source);
        while (bytes) {
            if (!used && bytes >= Capacity)
                return valid = emit(p, bytes);
            const size_t n = bytes < Capacity - used ? bytes : Capacity - used;
            std::memcpy(data + used, p, n);
            used += n;
            p += n;
            bytes -= n;
            if (used == Capacity && !flush())
                return false;
        }
        return true;
    }
};
