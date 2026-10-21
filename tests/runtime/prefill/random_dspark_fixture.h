#pragma once
#include "random_target_fixture.h"
#include "deepseek4/deepseek4_dspark.h"
namespace ds41_fixture {
// The fixture borrows target's immutable layer tensors. Its extra draft weights
// have independent ownership; the target must outlive the drafter.
inline void initialize_random_drafter(luce::common::DSparkDrafter &draft,
                                      const luce::common::DeepSeek4Weights &target,
                                      ggml_backend_t backend, bool reject) {
    initialize_random_geometry(draft.core, backend, 0);
    auto &core = draft.core;
    core.n_layer = 1;
    core.compress_ratios = {0};
    core.kv_src = {0};
    core.idx_src = {0};
    core.kv_source_flags = {0};
    core.index_source_flags = {0};
    core.kv_source_layer_ids.clear();
    core.index_source_layer_ids.clear();
    core.shared_index_topk = false;
    core.layers = {target.layers[0]};
    auto &layer = core.layers[0];
    layer.adaptive_expert_pointers = nullptr;
    layer.adaptive_expert_formats = nullptr;
    layer.adaptive_expert_usage = nullptr;
    core.out_norm = target.out_norm;
    core.ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    if (!core.ctx)
        throw std::runtime_error("synthetic draft context allocation failed");
    draft.block_size = 5;
    draft.n_target_layers = 2;
    draft.capture_layer_ids = {0, 1};
    draft.markov_rank = 32;
    draft.vocab_size = target.n_vocab;
    draft.confidence_dim = target.n_embd + draft.markov_rank;
    draft.mask_token_id = target.n_vocab - 1;
    draft.dspark_enabled = true;
    draft.head_hc_enabled = false;
    draft.main_proj = ggml_new_tensor_2d(core.ctx, GGML_TYPE_Q8_0,
                                         target.n_embd * draft.n_target_layers, target.n_embd);
    draft.main_norm = ggml_new_tensor_1d(core.ctx, GGML_TYPE_F32, target.n_embd);
    draft.markov_w1 =
        ggml_new_tensor_2d(core.ctx, GGML_TYPE_BF16, draft.markov_rank, target.n_vocab);
    draft.markov_w2 =
        ggml_new_tensor_2d(core.ctx, GGML_TYPE_BF16, draft.markov_rank, target.n_vocab);
    draft.confidence_w = ggml_new_tensor_2d(core.ctx, GGML_TYPE_F32, draft.confidence_dim, 1);
    draft.confidence_b = ggml_new_tensor_1d(core.ctx, GGML_TYPE_F32, 1);
    core.buf = ggml_backend_alloc_ctx_tensors(core.ctx, backend);
    if (!core.buf)
        throw std::runtime_error("synthetic draft weight allocation failed");
    std::mt19937 random(1017);
    std::vector<uint8_t> projection(ggml_nbytes(draft.main_proj));
    for (auto &value : projection)
        value = uint8_t(random());
    const auto scale = ggml_fp32_to_fp16(.0002f);
    for (size_t offset = 0; offset < projection.size(); offset += ggml_type_size(GGML_TYPE_Q8_0))
        std::memcpy(projection.data() + offset, &scale, sizeof(scale));
    ggml_backend_tensor_set(draft.main_proj, projection.data(), 0, projection.size());
    std::vector<float> norm(target.n_embd, 1.f), confidence(draft.confidence_dim, .0001f);
    ggml_backend_tensor_set(draft.main_norm, norm.data(), 0, ggml_nbytes(draft.main_norm));
    ggml_backend_tensor_set(draft.confidence_w, confidence.data(), 0,
                            ggml_nbytes(draft.confidence_w));
    const float bias = 4.f;
    ggml_backend_tensor_set(draft.confidence_b, &bias, 0, sizeof(bias));
    std::vector<ggml_bf16_t> first(size_t(draft.markov_rank) * target.n_vocab,
                                   ggml_fp32_to_bf16(1.f));
    std::vector<ggml_bf16_t> second(first.size(), ggml_fp32_to_bf16(0.f));
    if (reject)
        std::fill(second.begin() + draft.markov_rank, second.begin() + 2 * draft.markov_rank,
                  ggml_fp32_to_bf16(1.f));
    ggml_backend_tensor_set(draft.markov_w1, first.data(), 0, ggml_nbytes(draft.markov_w1));
    ggml_backend_tensor_set(draft.markov_w2, second.data(), 0, ggml_nbytes(draft.markov_w2));
}

inline void initialize_embeddings(luce::common::DeepSeek4Weights &weights) {
    auto &embedder = weights.embedder;
    embedder.n_embd = weights.n_embd;
    embedder.n_vocab = weights.n_vocab;
    embedder.tok_embd_type = GGML_TYPE_F16;
    embedder.row_bytes = size_t(weights.n_embd) * sizeof(ggml_fp16_t);
    embedder.tok_embd_owned.resize(embedder.row_bytes * weights.n_vocab);
    for (size_t i = 0; i < embedder.tok_embd_owned.size() / 2; ++i) {
        const auto value = ggml_fp32_to_fp16(.1f * std::sin(float(i) * .013f));
        std::memcpy(embedder.tok_embd_owned.data() + 2 * i, &value, sizeof(value));
    }
    embedder.tok_embd_bytes = embedder.tok_embd_owned.data();
}
} // namespace ds41_fixture
