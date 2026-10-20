#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <limits>
namespace luce::common {
// Preserve capacity across changing graph topologies. Only scratch storage
// is reserved; the actual graph is replanned/bound by alloc_graph afterwards.
inline bool reserve_graph_arena(ggml_gallocr_t alloc, ggml_backend_buffer_type_t buft,
        ggml_cgraph * graph, size_t quantum) {
    if (!alloc || !buft || !graph || quantum == 0) return false;
    auto sizing = ggml_gallocr_new(buft);
    size_t required = 0;
    ggml_gallocr_reserve_n_size(sizing, graph, nullptr, nullptr, &required);
    ggml_gallocr_free(sizing);
    if (required <= ggml_gallocr_get_buffer_size(alloc, 0)) return true;
    if (required > std::numeric_limits<size_t>::max() - (quantum - 1)) return false;
    const size_t capacity = ((required + quantum - 1) / quantum) * quantum;
    if (capacity > (size_t)std::numeric_limits<int64_t>::max()) return false;
    auto ctx = ggml_init({64 * 1024, nullptr, true});
    if (!ctx) return false;
    auto storage = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)capacity);
    ggml_set_input(storage);
    auto reserve = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(reserve, storage);
    const bool ok = ggml_gallocr_reserve(alloc, reserve);
    ggml_free(ctx);
    return ok;
}
}
