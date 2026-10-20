#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace luce::common {
struct BorrowedInputForbiddenSpan { std::uintptr_t address; std::size_t bytes; };
struct HcInputBindingError : std::runtime_error { using std::runtime_error::runtime_error; };
using HcInputBinder = ggml_status (*)(ggml_backend_buffer_t, ggml_tensor *, void *);

// Bind a newly constructed graph leaf before gallocr sees it. Binding alone
// does not authorize writes: each caller enforces its graph's read/write
// ownership contract. Retain the source owner through synchronous completion
// and retire native graph captures before rebuilding or releasing the owner.
inline bool bind_hc_borrowed_input(
        ggml_backend_t backend, ggml_tensor * leaf,
        const ggml_tensor * source,
        const std::vector<BorrowedInputForbiddenSpan> & forbidden_buffers = {},
        HcInputBinder binder = ggml_backend_tensor_alloc) {
    if (!backend || !leaf || !source || !binder || leaf->op != GGML_OP_NONE ||
        leaf->data || leaf->buffer || leaf->view_src ||
        leaf->type != GGML_TYPE_F32 || source->type != GGML_TYPE_F32 ||
        leaf->ne[0] != 5120 * 4 || leaf->ne[1] < 2 || leaf->ne[1] > 16384 ||
        leaf->ne[2] != 1 || leaf->ne[3] != 1 ||
        !ggml_is_contiguous(leaf) || !ggml_is_contiguous(source) ||
        !ggml_are_same_shape(leaf, source) || !source->data || !source->buffer ||
        !(leaf->flags & GGML_TENSOR_FLAG_INPUT)) return false;
    for (auto * input : leaf->src) if (input) return false;
    const auto type = ggml_backend_buffer_get_type(source->buffer);
    if (type != ggml_backend_get_default_buffer_type(backend) ||
        ggml_backend_buft_get_device(type) != ggml_backend_get_device(backend)) return false;
    const auto start = reinterpret_cast<std::uintptr_t>(source->data);
    const auto base = reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(source->buffer));
    const std::size_t size = ggml_backend_buffer_get_size(source->buffer);
    const std::size_t bytes = ggml_nbytes(leaf);
    const std::size_t allocated = ggml_backend_buft_get_alloc_size(type, leaf);
    const std::size_t align = ggml_backend_buft_get_alignment(type);
    if (!base || start < base || start - base > size || !align ||
        (start - base) % align || allocated < bytes || allocated > size - (start - base) ||
        bytes > std::numeric_limits<std::uintptr_t>::max() - start) return false;
    for (const auto & span : forbidden_buffers) {
        const auto other = span.address;
        const auto extent = span.bytes;
        if (extent > std::numeric_limits<std::uintptr_t>::max() - other ||
            (start < other + extent && other < start + bytes)) return false;
    }
    if (binder(source->buffer, leaf, source->data) != GGML_STATUS_SUCCESS)
        throw HcInputBindingError("HC borrowed input backend initialization failed");
    return true;
}
} // namespace luce::common
