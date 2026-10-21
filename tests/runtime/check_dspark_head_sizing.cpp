#include "common/dspark_head.cpp"
#include "prefill/graph_topology_oracle.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
namespace {
struct Weights {
    ggml_context *ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    DraftWeights draft{};
    ggml_tensor *head = nullptr;
    explicit Weights(int confidence_dim) {
        ctx = ggml_init({1 << 20, nullptr, true});
        assert(ctx);
        draft.n_embd = 128;
        draft.dspark.markov_rank = 32;
        draft.dspark.vocab_size = 64;
        draft.dspark.enabled = true;
        draft.dspark.confidence_dim = confidence_dim;
        head = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 128, 64);
        draft.dspark.markov_w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 64);
        draft.dspark.markov_w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 64);
        draft.dspark.confidence_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, confidence_dim, 1);
        draft.dspark.confidence_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    }
    ~Weights() {
        if (buffer) ggml_backend_buffer_free(buffer);
        if (ctx) ggml_free(ctx);
    }
};
struct Graph {
    std::vector<uint8_t> arena;
    ggml_context *ctx = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_gallocr_t allocator = nullptr;
    ~Graph() {
        if (allocator) ggml_gallocr_free(allocator);
        if (ctx) ggml_free(ctx);
    }
};
void build(Graph &out, const Weights &weights, int count,
           DSparkHeadGraphMode mode, bool confidence, bool margin) {
    if (mode == DSparkHeadGraphMode::fallback_step) {
        StepHeadGraph graph;
        assert(build_step_head_graph(weights.draft, 64, confidence, out.arena, graph));
        out.ctx = graph.ctx;
        out.graph = graph.graph;
    } else {
        MarkovChainGraph graph;
        const bool sampling = mode == DSparkHeadGraphMode::sampling_chain;
        assert(build_markov_chain_graph(weights.draft, weights.head,
            count + int(sampling), int(sampling), sampling, confidence, margin,
            out.arena, graph));
        out.ctx = graph.ctx;
        out.graph = graph.gf;
    }
}
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool hip = std::getenv("DS41_HEAD_SIZING_HIP") != nullptr;
    auto *backend = hip ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init();
    assert(backend);
    auto *type = ggml_backend_get_default_buffer_type(backend);
    size_t cases = 0;
    for (int confidence_dim : {128, 160}) {
        Weights descriptors(confidence_dim), materialized(confidence_dim);
        materialized.buffer = ggml_backend_alloc_ctx_tensors_from_buft(materialized.ctx, type);
        assert(materialized.buffer);
        for (int count : {1, 2, 3, 4})
            for (auto mode : {DSparkHeadGraphMode::greedy_chain,
                              DSparkHeadGraphMode::sampling_chain,
                              DSparkHeadGraphMode::fallback_step})
                for (bool confidence : {false, true})
                    for (bool margin : {false, true}) {
                        if (mode != DSparkHeadGraphMode::greedy_chain && margin) continue;
                        if (mode == DSparkHeadGraphMode::sampling_chain && confidence) continue;
                        const auto estimate = dspark_size_head_graph(descriptors.draft,
                            descriptors.head, count, mode, confidence, margin, type);
                        Graph actual, sizing;
                        build(actual, materialized, count, mode, confidence, margin);
                        build(sizing, descriptors, count, mode, confidence, margin);
                        ds41_fixture::same_topology(actual.graph, sizing.graph);
                        actual.allocator = ggml_gallocr_new(type);
                        assert(ggml_gallocr_alloc_graph(actual.allocator, actual.graph));
                        assert(ggml_gallocr_get_buffer_size(actual.allocator, 0) == estimate.arena_bytes);
                        assert(ggml_used_mem(actual.ctx) == estimate.metadata_used_bytes);
                        assert(actual.arena.size() == estimate.metadata_bytes);
                        assert(size_t(ggml_graph_n_nodes(actual.graph)) == estimate.graph_nodes);
                        assert(estimate.pinned_stage_bytes ==
                            (mode == DSparkHeadGraphMode::greedy_chain ? size_t(1) << 20 : 0));
                        assert(estimate.host_logits_bytes ==
                            (mode == DSparkHeadGraphMode::sampling_chain ? size_t(count + 1) * 64 * 4 : 0));
                        ++cases;
                    }
        for (int rows : {1, 2, 3, 4, 5}) {
            const auto estimate = dspark_size_hidden_logits_graph(descriptors.head, rows, type);
            Graph actual, sizing;
            actual.ctx = ggml_init({DSparkHiddenLogitsMetadataBytes, nullptr, true});
            sizing.ctx = ggml_init({DSparkHiddenLogitsMetadataBytes, nullptr, true});
            actual.graph = dspark_define_hidden_logits_graph(actual.ctx, materialized.head, materialized.draft.n_embd, rows).graph;
            sizing.graph = dspark_define_hidden_logits_graph(sizing.ctx, descriptors.head, descriptors.draft.n_embd, rows).graph;
            ds41_fixture::same_topology(actual.graph, sizing.graph);
            actual.allocator = ggml_gallocr_new(type);
            assert(ggml_gallocr_alloc_graph(actual.allocator, actual.graph));
            assert(ggml_gallocr_get_buffer_size(actual.allocator, 0) == estimate.arena_bytes);
            assert(estimate.metadata_bytes == DSparkHiddenLogitsMetadataBytes);
            assert(estimate.host_logits_bytes == size_t(rows) * 64 * sizeof(float));
            ++cases;
        }
        for (auto *t = ggml_get_first_tensor(descriptors.ctx); t;
             t = ggml_get_next_tensor(descriptors.ctx, t)) assert(!t->data && !t->buffer);
        for (int count : {0, 5}) {
            bool rejected = false;
            try { dspark_size_head_graph(descriptors.draft, descriptors.head, count,
                DSparkHeadGraphMode::greedy_chain, false, false, type); }
            catch (const std::invalid_argument &) { rejected = true; }
            assert(rejected);
        }
        descriptors.draft.dspark.confidence_w = nullptr;
        descriptors.draft.dspark.confidence_b = nullptr;
        (void)dspark_size_head_graph(descriptors.draft, descriptors.head, 1,
            DSparkHeadGraphMode::greedy_chain, false, false, type);
    }
    ggml_backend_free(backend);
    std::printf("PASS %zu independent %s head/step/logits arena and output-mode cases\n",
        cases, hip ? "HIP" : "CPU");
}
