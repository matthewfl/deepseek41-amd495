// Actual draft graph definition, independent real-buffer construction, no
// inference or model payload reads. GPU execution stays in engine controls.
#include "deepseek4/deepseek4_graph.cpp"
#include "prefill/random_target_fixture.h"
#include "prefill/graph_topology_oracle.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
namespace {
void metadata(DSparkDrafter &d, bool flash) {
    ds41_fixture::initialize_random_target_metadata(d.core, 1);
    d.core.n_layer = 1;
    d.core.layers.resize(1);
    d.block_size = 5;
    d.n_target_layers = 2;
    d.flash_attention = flash;
    d.main_proj = ggml_new_tensor_2d(d.core.ctx, GGML_TYPE_Q8_0,
                                    d.n_target_layers * d.core.n_embd, d.core.n_embd);
    d.main_norm = ggml_new_tensor_1d(d.core.ctx, GGML_TYPE_F32, d.core.n_embd);
}
struct DraftOwner {
    DSparkDrafter draft;
    explicit DraftOwner(bool flash) { metadata(draft, flash); }
    ~DraftOwner() {
        if (draft.core.buf) ggml_backend_buffer_free(draft.core.buf);
        if (draft.core.ctx) ggml_free(draft.core.ctx);
    }
};
struct GraphOwner {
    DsparkDraftCache graph;
    ~GraphOwner() {
        if (graph.alloc) ggml_gallocr_free(graph.alloc);
        if (graph.ctx) ggml_free(graph.ctx);
    }
};
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool hip = std::getenv("DS41_DRAFT_SIZING_HIP") != nullptr;
    auto *backend = hip ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init();
    if (!backend && hip) return 77;
    assert(backend);
    auto *buffer_type = ggml_backend_get_default_buffer_type(backend);
    for (bool flash : {false, true}) {
        DraftOwner descriptors(flash), materialized(flash);
        materialized.draft.core.buf =
            ggml_backend_alloc_ctx_tensors_from_buft(materialized.draft.core.ctx, buffer_type);
        assert(materialized.draft.core.buf);
        for (bool projected : {false, true})
            for (int rows : {0, 1, 128}) {
                const auto estimate = deepseek4_size_dspark_draft_graph(
                    descriptors.draft, rows, projected, buffer_type);
                for (auto *t = ggml_get_first_tensor(descriptors.draft.core.ctx); t;
                     t = ggml_get_next_tensor(descriptors.draft.core.ctx, t))
                    assert(!t->data && !t->buffer);
                GraphOwner normal, sizing;
                for (auto *C : {&normal.graph, &sizing.graph}) {
                    C->s_attn.assign(1, {1.f, 1.f, 1.f});
                    C->s_ffn.assign(1, {1.f, 1.f, 1.f});
                    C->s_out = 1.f;
                }
                assert(dspark_build_draft_graph(normal.graph, materialized.draft,
                    rows, projected, nullptr, false, false));
                assert(dspark_build_draft_graph(sizing.graph, descriptors.draft,
                    rows, projected, nullptr, false, false));
                ds41_fixture::same_topology(normal.graph.gf, sizing.graph.gf);
                assert(estimate.graph_nodes == size_t(ggml_graph_n_nodes(normal.graph.gf)));
                assert(estimate.metadata_bytes == normal.graph.arena.size());
                assert(estimate.metadata_used_bytes == ggml_used_mem(normal.graph.ctx));
                assert(estimate.transport_bytes ==
                    std::max(dspark_draft_transport_bytes(normal.graph), size_t(1) << 20));
                if (flash) {
                    bool found = false;
                    for (int i = 0; i < ggml_graph_n_nodes(normal.graph.gf); ++i)
                        found |= ggml_graph_node(normal.graph.gf, i)->op == GGML_OP_FLASH_ATTN_EXT;
                    assert(found);
                }
                normal.graph.alloc = ggml_gallocr_new(buffer_type);
                size_t reserved = 0;
                ggml_gallocr_reserve_n_size(normal.graph.alloc, normal.graph.gf, nullptr, nullptr, &reserved);
                assert(reserved == estimate.arena_bytes);
                // A sizing-only reserve is not an executable allocation plan.
                ggml_gallocr_free(normal.graph.alloc);
                normal.graph.alloc = ggml_gallocr_new(buffer_type);
                assert(ggml_gallocr_alloc_graph(normal.graph.alloc, normal.graph.gf));
                assert(ggml_gallocr_get_buffer_size(normal.graph.alloc, 0) == estimate.arena_bytes);
                std::printf("draft flash%d projected%d rows%d: topology and arena exact (%zu bytes)\n",
                            flash, projected, rows, estimate.arena_bytes);
            }
        for (int rows : {-1, 129}) {
            bool rejected = false;
            try { deepseek4_size_dspark_draft_graph(descriptors.draft, rows, true, buffer_type); }
            catch (const std::invalid_argument &) { rejected = true; }
            assert(rejected);
        }
        descriptors.draft.split_size = 2;
        bool rejected = false;
        try { deepseek4_size_dspark_draft_graph(descriptors.draft, 128, true, buffer_type); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
        descriptors.draft.split_size = 1;
        setenv("LUCE_DS4_DSPARK_DEBUG", "0", 1); // production uses presence, not value
        rejected = false;
        try { deepseek4_size_dspark_draft_graph(descriptors.draft, 128, true, buffer_type); }
        catch (const std::invalid_argument &) { rejected = true; }
        unsetenv("LUCE_DS4_DSPARK_DEBUG");
        assert(rejected);
    }
    ggml_backend_free(backend);
}
