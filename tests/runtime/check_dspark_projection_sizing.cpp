// Independent materialized-buffer vs payload-free projection topology and arena.
#include "deepseek4/deepseek4_graph.cpp"
#include "prefill/graph_topology_oracle.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>

using namespace luce::common;
namespace {
struct DraftOwner {
    DSparkDrafter draft;
    explicit DraftOwner(int layers) {
        auto &w = draft.core;
        w.ctx = ggml_init({1 << 20, nullptr, true});
        assert(w.ctx);
        w.n_embd = 128;
        w.head_dim = 512;
        w.n_rot = 64;
        w.n_swa = 128;
        w.n_layer = layers;
        w.rope_freq_base = 10000.f;
        w.rope_orig_ctx = 16384;
        w.rms_eps = 1e-6f;
        w.layers.resize(size_t(layers));
        draft.n_target_layers = 2;
        draft.main_proj = ggml_new_tensor_2d(w.ctx, GGML_TYPE_Q8_0, 256, 128);
        draft.main_norm = ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, 128);
        for (auto &layer : w.layers) {
            layer.attn_kv = ggml_new_tensor_2d(w.ctx, GGML_TYPE_Q8_0, 128, 512);
            layer.attn_kv_a_norm = ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, 512);
        }
    }
    ~DraftOwner() {
        if (draft.core.buf) ggml_backend_buffer_free(draft.core.buf);
        if (draft.core.ctx) ggml_free(draft.core.ctx);
    }
};
struct GraphOwner {
    DsparkContextKvGraph graph;
    ~GraphOwner() { graph.release(); }
};
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool hip = std::getenv("DS41_PROJECTION_HIP") != nullptr;
    auto *backend = hip ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init();
    assert(backend);
    auto *buffer_type = ggml_backend_get_default_buffer_type(backend);
    for (int layers : {1, 3}) {
        DraftOwner descriptors(layers), materialized(layers);
        materialized.draft.core.buf =
            ggml_backend_alloc_ctx_tensors_from_buft(materialized.draft.core.ctx, buffer_type);
        assert(materialized.draft.core.buf);
        size_t retained_arenas = 0, retained_metadata = 0, shared_transport = 0;
        for (int columns : {1, 2, 3, 4, 5, 6, 7, 8, 128}) {
            const auto estimate = deepseek4_size_dspark_context_projection(
                descriptors.draft, columns, buffer_type);
            for (auto *tensor = ggml_get_first_tensor(descriptors.draft.core.ctx); tensor;
                 tensor = ggml_get_next_tensor(descriptors.draft.core.ctx, tensor))
                assert(!tensor->data && !tensor->buffer);
            GraphOwner actual, sizing;
            assert(dspark_build_context_projection_graph(actual.graph, materialized.draft, columns));
            assert(dspark_build_context_projection_graph(sizing.graph, descriptors.draft, columns));
            ds41_fixture::same_topology(actual.graph.gf, sizing.graph.gf);
            assert(estimate.graph_nodes == size_t(ggml_graph_n_nodes(actual.graph.gf)));
            assert(estimate.metadata_used_bytes == ggml_used_mem(actual.graph.ctx));
            assert(estimate.metadata_bytes == dspark_projection_metadata_bytes());
            assert(estimate.transport_bytes == std::max(
                dspark_projection_transport_bytes(actual.graph), size_t(1) << 20));
            assert(estimate.cache_slot == (columns < 8 ? size_t(columns) : 0));
            actual.graph.alloc = ggml_gallocr_new(buffer_type);
            assert(ggml_gallocr_alloc_graph(actual.graph.alloc, actual.graph.gf));
            assert(ggml_gallocr_get_buffer_size(actual.graph.alloc, 0) == estimate.arena_bytes);
            if (columns != 8) {
                // A full-window graph replaces slot0's earlier eight-row graph.
                retained_arenas += estimate.arena_bytes;
                retained_metadata += estimate.metadata_bytes;
            }
            shared_transport = std::max(shared_transport, estimate.transport_bytes);
            std::printf("projection %s layers%d columns%d slot%zu arena%zu metadata%zu transport%zu exact\n",
                hip ? "HIP" : "CPU", layers, columns, estimate.cache_slot,
                estimate.arena_bytes, estimate.metadata_bytes, estimate.transport_bytes);
        }
        assert(retained_arenas && retained_metadata && shared_transport >= (1u << 20));
        for (int columns : {-1, 0, 129}) {
            bool rejected = false;
            try { deepseek4_size_dspark_context_projection(descriptors.draft, columns, buffer_type); }
            catch (const std::invalid_argument &) { rejected = true; }
            assert(rejected);
        }
    }
    ggml_backend_free(backend);
}
