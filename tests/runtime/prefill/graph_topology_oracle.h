#pragma once
#include "ggml.h"
#include <cassert>
#include <cstring>
namespace ds41_fixture {
inline void same_tensor_shape(const ggml_tensor *a, const ggml_tensor *b) {
    assert(bool(a) == bool(b));
    if (!a)
        return;
    assert(a->type == b->type && a->op == b->op);
    assert(!std::memcmp(a->ne, b->ne, sizeof(a->ne)));
    assert(!std::memcmp(a->nb, b->nb, sizeof(a->nb)));
}
inline void same_topology(ggml_cgraph *a, ggml_cgraph *b) {
    assert(ggml_graph_n_nodes(a) == ggml_graph_n_nodes(b));
    for (int i = 0; i < ggml_graph_n_nodes(a); ++i) {
        auto *x = ggml_graph_node(a, i), *y = ggml_graph_node(b, i);
        same_tensor_shape(x, y);
        assert(!std::memcmp(x->op_params, y->op_params, sizeof(x->op_params)));
        for (int j = 0; j < GGML_MAX_SRC; ++j)
            same_tensor_shape(x->src[j], y->src[j]);
    }
}
} // namespace ds41_fixture
