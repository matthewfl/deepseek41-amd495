// Actual paged target verification and rollback, using bounded random weights.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/deepseek4_paged_mtp.cpp"
#include "prefill/random_target_fixture.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
namespace {
void compare(const std::vector<float> & a, const std::vector<float> & b, const char * what, bool exact = true) {
    assert(a.size() == b.size());
    double error = 0, signal = 0, maxabs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        error += double(a[i] - b[i]) * (a[i] - b[i]);
        signal += double(b[i]) * b[i];
        maxabs = std::max(maxabs, std::abs(double(a[i]) - b[i]));
    }
    const double nmse = error / std::max(signal, 1e-30);
    std::fprintf(stderr, "COMPARE %s nmse %.9g maxabs %.9g\n", what, nmse, maxabs);
    if (exact) assert(a == b);
}
std::vector<unsigned char> other_payload(const DeepSeek4PagedCache & cache,
                                         const int32_t * blocks) {
    std::vector<unsigned char> bytes;
    for (const auto & layer : cache.layers) {
        if (!layer.ratio) continue;
        for (auto * plane : {layer.comp_kv, layer.index_comp_kv}) {
            if (!plane) continue;
            const size_t page_bytes = size_t(128 / layer.ratio) * plane->nb[1];
            for (size_t logical = 0; logical < 2; ++logical) {
                const size_t start = bytes.size();
                bytes.resize(start + page_bytes);
                ggml_backend_tensor_get(plane, bytes.data() + start,
                                        size_t(blocks[logical]) * page_bytes, page_bytes);
            }
        }
    }
    return bytes;
}
void check(ggml_backend_t backend, DeepSeek4Weights & weights, int accepted) {
    constexpr int prefix = 4, proposed = 3;
    DeepSeek4Cache dense;
    assert(create_deepseek4_cache(backend, weights, 256, dense));
    DeepSeek4PagedCache paged;
    assert(create_deepseek4_paged_cache(backend, weights, 3, 256, 6, paged));
    const int32_t blocks[]{2, 0};
    const int32_t other[]{1, 3};
    const int32_t reference_blocks[]{4, 5};
    std::vector<int> layers{0, 1};
    std::vector<float> embeddings((prefix + proposed + 1) * weights.n_embd);
    std::vector<int32_t> tokens(prefix + proposed + 1);
    for (int t = 0; t <= prefix + proposed; ++t) {
        tokens[t] = t;
        for (int d = 0; d < weights.n_embd; ++d)
            embeddings[size_t(t) * weights.n_embd + d] =
                ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::sin(float(t * weights.n_embd + d) * .013f) * .1f));
    }
    std::vector<float> logits, features;
    Ds4VerifyHooks hooks;
    hooks.capture_layer_ids = &layers;
    hooks.capture_out = &features;
    for (int t = 0; t < prefix; ++t)
        assert(deepseek4_step(backend, 0, weights, dense,
            embeddings.data() + size_t(t) * weights.n_embd, 1, t, logits,
            nullptr, tokens.data() + t, nullptr, nullptr, nullptr, &hooks));
    std::string error;
    assert(import_deepseek4_paged_slot(dense, prefix, paged, 0, blocks, 2, error));
    assert(import_deepseek4_paged_slot(dense, prefix, paged, 1, other, 2, error));
    assert(import_deepseek4_paged_slot(dense, prefix, paged, 2, reference_blocks, 2, error));
    std::vector<unsigned char> other_state(deepseek4_paged_prefix_state_bytes(paged));
    deepseek4_paged_prefix_save(paged, 1, other_state.data(), other_state.size());
    const auto other_pages = other_payload(paged, other);
    std::vector<unsigned char> arena(DeepSeek4PagedMtpRollback::required_bytes(paged, proposed));
    DeepSeek4PagedMtpRollback rollback;
    rollback.save(paged, 0, prefix, proposed, blocks, 2, arena.data(), arena.size());
    std::vector<unsigned char> reference_arena(arena.size());
    DeepSeek4PagedMtpRollback reference_rollback;
    reference_rollback.save(paged, 2, prefix, proposed, reference_blocks, 2,
                            reference_arena.data(), reference_arena.size());
    const int32_t slots[]{0, 0, 0};
    const int64_t positions[]{prefix, prefix + 1, prefix + 2};
    const int32_t tables[]{2, 0, 2, 0, 2, 0};
    const uint8_t want[]{1, 1, 1};
    std::vector<float> paged_logits, captured(size_t(proposed) * layers.size() * weights.n_embd);
    std::vector<int32_t> argmax;
    assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
        embeddings.data() + size_t(prefix) * weights.n_embd, tokens.data() + prefix,
        positions, slots, proposed, tables, 2, false, want, paged_logits, argmax,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0, &layers, captured.data(), captured.size()));
    std::vector<float> dense_logits, dense_features;
    for (int i = 0; i < proposed; ++i) {
        assert(deepseek4_step(backend, 0, weights, dense,
            embeddings.data() + size_t(prefix + i) * weights.n_embd, 1, prefix + i, logits,
            nullptr, tokens.data() + prefix + i, nullptr, nullptr, nullptr, &hooks));
        dense_logits.insert(dense_logits.end(), logits.begin(), logits.end());
        dense_features.insert(dense_features.end(), features.begin(), features.end());
    }
    // First separate gathered multi-row correctness from the dense-profile
    // arithmetic comparison: slot 1 starts from the same immutable prefix.
    std::vector<float> q1_logits, q1_features;
    for (int i = 0; i < proposed; ++i) {
        const int32_t reference_slot = 2;
        std::vector<float> one_logits;
        std::vector<float> one_features(layers.size() * weights.n_embd);
        assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
            embeddings.data() + size_t(prefix + i) * weights.n_embd,
            tokens.data() + prefix + i, positions + i, &reference_slot, 1, reference_blocks, 2,
            false, want, one_logits, argmax, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, &layers, one_features.data(), one_features.size()));
        q1_logits.insert(q1_logits.end(), one_logits.begin(), one_logits.end());
        q1_features.insert(q1_features.end(), one_features.begin(), one_features.end());
    }
    compare(paged_logits, q1_logits, "paged q3 vs paged q1 logits");
    compare(captured, q1_features, "paged q3 vs paged q1 features");
    // Diagnostic only: dense fused decode rounds current KV through its F16
    // ring; gathered decode attends to the current transient F32 row. All
    // historical rows and the attended row set are equal in this tiny case.
    // Cross-profile errors are recorded, not a model-quality pass threshold.
    compare(paged_logits, dense_logits, "dense all-row logits (diagnostic)", false);
    compare(captured, dense_features, "dense all-row features (diagnostic)", false);
    // Rejection restores bounded state then replays only retained inputs.
    rollback.restore(paged);
    if (accepted) {
        assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
            embeddings.data() + size_t(prefix) * weights.n_embd, tokens.data() + prefix,
            positions, slots, accepted, tables, 2, false, want, paged_logits, argmax,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, &layers, captured.data(), captured.size()));
        q1_logits.resize(size_t(accepted) * weights.n_vocab);
        compare(paged_logits, q1_logits, "accepted replay logits");
    }
    std::vector<unsigned char> after(other_state.size());
    deepseek4_paged_prefix_save(paged, 1, after.data(), after.size());
    assert(after == other_state);
    assert(other_payload(paged, other) == other_pages);
    // Restore the independently executed q1 oracle, retain precisely the
    // accepted inputs, then compare the next actual target forward exactly.
    reference_rollback.restore(paged);
    std::vector<float> next_reference;
    for (int t = 0; t <= accepted; ++t) {
        const int64_t position = prefix + t;
        const int32_t reference_slot = 2;
        assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
            embeddings.data() + size_t(position) * weights.n_embd, tokens.data() + position,
            &position, &reference_slot, 1, reference_blocks, 2, false, want,
            next_reference, argmax));
    }
    const int64_t next = prefix + accepted;
    assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
        embeddings.data() + size_t(next) * weights.n_embd, tokens.data() + next,
        &next, slots, 1, tables, 2, false, want, paged_logits, argmax));
    compare(paged_logits, next_reference, "continued rejection state");
    std::printf("PASS paged target verify/reject accepted=%d other slot unchanged\n", accepted);
    free_deepseek4_paged_cache(paged);
    free_deepseek4_cache(dense);
}
} // namespace
int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    setenv("LUCE_DS41_VERIFY_GRAPH_DECODE", "1", 1);
    setenv("LUCE_DS4_FUSED_VERIFY", "1", 1);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    DeepSeek4Weights weights;
    std::vector<uint64_t> pointers;
    ds41_fixture::initialize_random_target(weights, backend, 2, 0, pointers);
    weights.layers[1] = weights.layers[0];
    weights.n_indexer_top_k = 512; // all compressed rows; indexed semantics tested separately.
    for (int accepted : {0, 1, 3}) check(backend, weights, accepted);
    deepseek4_release_runtime_graphs(weights);
    weights.shared_hc_mirrors.reset();
    ggml_backend_buffer_free(weights.buf);
    ggml_free(weights.ctx);
    ggml_backend_free(backend);
}
