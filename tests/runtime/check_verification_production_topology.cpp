// Compare separately built production and metadata graphs, not two allocators
// applied to a single graph. This fixture requires a real HIP backend.
#include "deepseek4/deepseek4_graph.cpp"
#include "prefill/adaptive_target_fixture.h"
#include "prefill/random_target_fixture.h"
#include <cassert>
#include <cstdio>
#include <cstring>
using namespace luce::common;

static void same_tensor_shape(const ggml_tensor *a, const ggml_tensor *b) {
    assert(bool(a) == bool(b));
    if (!a)
        return;
    assert(a->type == b->type && a->op == b->op);
    assert(!std::memcmp(a->ne, b->ne, sizeof(a->ne)));
    assert(!std::memcmp(a->nb, b->nb, sizeof(a->nb)));
}
static void same_topology(ggml_cgraph *a, ggml_cgraph *b) {
    assert(ggml_graph_n_nodes(a) == ggml_graph_n_nodes(b));
    for (int i = 0; i < ggml_graph_n_nodes(a); ++i) {
        auto *x = ggml_graph_node(a, i), *y = ggml_graph_node(b, i);
        same_tensor_shape(x, y);
        assert(!std::memcmp(x->op_params, y->op_params, sizeof(x->op_params)));
        for (int j = 0; j < GGML_MAX_SRC; ++j)
            same_tensor_shape(x->src[j], y->src[j]);
    }
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    for (int ratio : {1, 2, 128}) {
        DeepSeek4Weights weights, metadata;
        std::vector<uint64_t> pointers;
        ds41_fixture::initialize_random_target(weights, backend, ratio, 0, pointers);
        ds41_fixture::initialize_random_target_metadata(metadata, ratio);
        weights.layers[1] = weights.layers[0];
        metadata.layers[1] = metadata.layers[0];
        // Preserve the production journal's external VIEW topology, not just
        // its byte count. The registry owns one root and per-layer views.
        const size_t stride = 12 + sizeof(ds41_sample_tail) / 8;
        auto *journal = ggml_new_tensor_1d(metadata.ctx, GGML_TYPE_I64, 2 * stride);
        for (int layer = 0; layer < 2; ++layer)
            metadata.layers[size_t(layer)].adaptive_expert_usage =
                ggml_view_1d(metadata.ctx, journal, stride, size_t(layer) * stride * 8);
        {
            ds41_fixture::AdaptiveFixture domain(backend, weights, pointers);
            DeepSeek4PagedCache cache;
            assert(create_deepseek4_paged_cache(backend, weights, 2, 512, 8, cache));
            std::vector<HcLayerWeightsCpu> hc(2);
            HcWeightsCpu output;
            for (int layer = 0; layer < 2; ++layer) {
                auto &l = weights.layers[size_t(layer)];
                assert(load_hc_weights_cpu(hc[size_t(layer)].attn, l.hc_attn_fn, l.hc_attn_scale,
                                           l.hc_attn_base, weights, backend));
                assert(load_hc_weights_cpu(hc[size_t(layer)].ffn, l.hc_ffn_fn, l.hc_ffn_scale,
                                           l.hc_ffn_base, weights, backend));
            }
            DeepSeek4FusedDecodeCache mirrors;
            assert(ds4_fused_ensure_fn_mirrors(mirrors, backend, weights, hc, output));
            int32_t blocks[5 * 4];
            for (int lane = 0; lane < 5; ++lane)
                for (int page = 0; page < 4; ++page)
                    blocks[lane * 4 + page] = page;
            DeepSeek4VerificationSizingInputs inputs;
            inputs.backend_capabilities =
                luce::deepseek4::graph_backend_capabilities(ggml_backend_name(backend));
            assert(inputs.backend_capabilities->segmented_kv_default);
            inputs.adaptive = true;
            inputs.hash_routing_loaded = {false, false};
            inputs.capture_layers = {0, 1};
            for (int q = 1; q <= 5; ++q) {
                std::vector<int32_t> slots(size_t(q), 0);
                std::vector<int64_t> positions;
                for (int t = 0; t < q; ++t)
                    positions.push_back(127 + t);
                std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(2);
                for (auto &layer : rows)
                    assert(prepare_deepseek4_gathered_lane_rows(slots.data(), positions.data(), q,
                                                                blocks, 4, 8, ratio, layer));
                DeepSeek4FusedDecodeGraph production;
                Ds4FusedVerifyCache::Extra extra;
                std::vector<HashRoutingTableCpu> hash(2);
                assert(ds4_build_fused_verify_graph(
                    mirrors, production, extra, backend, weights, nullptr, hc, output, hash, 0, q,
                    true, inputs.capture_layers, nullptr, false, {}, &cache, &rows, true));
                auto topology = ds4_build_metadata_verification(
                    metadata, cache, rows, ggml_backend_get_default_buffer_type(backend), inputs);
                same_topology(production.sg.gf, topology->graph.sg.gf);
                if (ratio == 1) {
                    bool selected_path = false;
                    for (int node = 0; node < ggml_graph_n_nodes(production.sg.gf); ++node) {
                        const auto *op = ggml_graph_node(production.sg.gf, node);
                        if (op->op != GGML_OP_FLASH_ATTN_EXT)
                            continue;
                        selected_path |= op->src[9] != nullptr;
                    }
                    assert(selected_path);
                }
                const auto actual = ggml_gallocr_get_buffer_size(production.sg.alloc, 0);
                assert(actual == topology->sizing.result.arena_bytes);
                std::printf("ratio%d q%d topology exact, arena %zu\n", ratio, q, actual);
                production.destroy(backend);
                extra.reset();
            }
            mirrors.destroy();
            free_deepseek4_paged_cache(cache);
        }
        free_deepseek4_weights(weights);
        ggml_free(metadata.ctx);
        metadata.ctx = nullptr;
    }
    ggml_backend_free(backend);
}
