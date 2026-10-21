// Real synthetic DSpark execution: compatibility wrapper versus round session.
// No checkpoint, HTTP server, or production test switch is involved.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/deepseek4_dspark_spec.cpp"
#include "prefill/random_dspark_fixture.h"
#include <cassert>
#include <iostream>
using namespace luce::common;
namespace {
struct Result {
    std::vector<int32_t> tokens;
    DSparkEndState end;
    std::vector<std::vector<uint8_t>> cache;
    float acceptance = -1;
    int position = -1;
};
std::vector<std::vector<uint8_t>> cache_bytes(const DeepSeek4Cache &cache) {
    std::vector<std::vector<uint8_t>> result;
    auto copy = [&](ggml_tensor *tensor, size_t rows = SIZE_MAX) {
        const size_t bytes = !tensor            ? 0
                             : rows == SIZE_MAX ? ggml_nbytes(tensor)
                                                : rows * tensor->nb[1];
        result.emplace_back(bytes);
        if (bytes)
            ggml_backend_tensor_get(tensor, result.back().data(), 0, bytes);
    };
    copy(cache.hc_state);
    for (const auto &layer : cache.layers) {
        copy(layer.raw_kv, std::min<int64_t>(cache.cur_pos, layer.raw_kv->ne[1]));
        copy(layer.comp_kv, layer.n_comp);
        copy(layer.index_comp_kv, layer.n_index_comp);
        copy(layer.attn_compressor.state_kv);
        copy(layer.attn_compressor.state_score);
        copy(layer.indexer_compressor.state_kv);
        copy(layer.indexer_compressor.state_score);
        result.emplace_back(sizeof(layer.n_comp) + sizeof(layer.n_index_comp));
        std::memcpy(result.back().data(), &layer.n_comp, sizeof(layer.n_comp));
        std::memcpy(result.back().data() + sizeof(layer.n_comp), &layer.n_index_comp,
                    sizeof(layer.n_index_comp));
    }
    return result;
}
std::vector<float> seed_cache(ggml_backend_t backend, const DeepSeek4Weights &weights,
                              DeepSeek4Cache &cache, const DSparkDrafter &draft) {
    assert(create_deepseek4_cache(backend, weights, 64, cache));
    std::vector<float> features;
    for (int position = 0; position < 4; ++position) {
        const int32_t token = position + 1;
        std::vector<float> embedding(weights.n_embd), captured, logits;
        assert(weights.embedder.embed(&token, 1, embedding.data()));
        Ds4VerifyHooks hooks;
        hooks.capture_layer_ids = &draft.capture_layer_ids;
        hooks.capture_out = &captured;
        assert(deepseek4_step(backend, 0, weights, cache, embedding.data(), 1, position, logits,
                              nullptr, &token, nullptr, nullptr, nullptr, &hooks));
        assert(captured.size() == size_t(draft.n_target_layers * weights.n_embd));
        features.insert(features.end(), captured.begin(), captured.end());
    }
    assert(cache.cur_pos == 4);
    return features;
}
Result run(ggml_backend_t backend, const DeepSeek4Weights &weights, const DSparkDrafter &draft,
           bool stepped) {
    DeepSeek4Cache cache;
    auto features = seed_cache(backend, weights, cache, draft);
    Result result;
    ThinkingBudget budget;
    if (!stepped) {
        assert(run_deepseek4_dspark_spec_decode(
            backend, 0, weights, cache, draft, 4, 0, 8, budget, features.data(), 4, result.tokens,
            &result.acceptance, {}, nullptr, nullptr, nullptr, nullptr, {}, nullptr, &result.end));
    } else {
        auto emit = [&](int32_t token) {
            result.tokens.push_back(token);
            return true;
        };
        DSparkSerialSession session({backend,
                                     0,
                                     weights,
                                     cache,
                                     draft,
                                     4,
                                     0,
                                     8,
                                     budget,
                                     emit,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     {},
                                     nullptr});
        assert(session.initialize(features.data(), 4));
        unsigned rounds = 0;
        while (session.can_step()) {
            const auto progress = session.step();
            assert(progress.ok && ++rounds <= 16);
        }
        assert(session.finish(&result.acceptance, &result.end));
    }
    ggml_backend_synchronize(backend);
    result.cache = cache_bytes(cache);
    result.position = cache.cur_pos;
    free_deepseek4_cache(cache);
    return result;
}
void check(ggml_backend_t backend, DeepSeek4Weights &weights, bool reject) {
    DSparkDrafter draft;
    ds41_fixture::initialize_random_drafter(draft, weights, backend, reject);
    const auto wrapper = run(backend, weights, draft, false);
    const auto stepped = run(backend, weights, draft, true);
    assert(wrapper.tokens == stepped.tokens && wrapper.tokens.size() == 8);
    assert(wrapper.position == stepped.position && wrapper.cache == stepped.cache);
    assert(wrapper.end.ready() && stepped.end.ready());
    assert(wrapper.end.position == stepped.end.position);
    assert(wrapper.end.logits == stepped.end.logits);
    assert(wrapper.end.feature_tail == stepped.end.feature_tail);
    assert(wrapper.acceptance == stepped.acceptance);
    assert(reject ? wrapper.acceptance == 0 : wrapper.acceptance > 0);
    std::cout << "PASS real DSpark wrapper/session reject=" << reject
              << " tokens=" << wrapper.tokens.size() << " acceptance=" << wrapper.acceptance
              << " position=" << wrapper.position << " logits/features/cache exact\n";
    deepseek4_release_runtime_graphs(draft.core);
    free_deepseek4_dspark_drafter(draft);
}
} // namespace
int main() {
    setenv("LUCE_DS41_MONOLITHIC_PREFILL_FLASH", "1", 1);
    setenv("LUCE_DS4_ADAPTIVE_WIDTH", "0", 1);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    DeepSeek4Weights weights;
    std::vector<uint64_t> pointers;
    ds41_fixture::initialize_random_target(weights, backend, 2, 0, pointers);
    weights.layers[1] = weights.layers[0];
    ds41_fixture::initialize_embeddings(weights);
    // Only the tied vocabulary projection is zero: all real core, attention,
    // FFN, hyperconnection, feature and cache computations remain nontrivial.
    // This makes target greedy token0 deterministic; Markov row1 forces rejection.
    std::vector<uint8_t> zeros(ggml_nbytes(weights.output));
    ggml_backend_tensor_set(weights.output, zeros.data(), 0, zeros.size());
    for (bool reject : {false, true})
        check(backend, weights, reject);
    deepseek4_release_runtime_graphs(weights);
    weights.shared_hc_mirrors.reset();
    ggml_backend_buffer_free(weights.buf);
    ggml_free(weights.ctx);
    ggml_backend_free(backend);
}
