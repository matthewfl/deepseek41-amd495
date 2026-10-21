#pragma once
#include "random_dspark_fixture.h"
#include "gguf.h"
#include <filesystem>
#include <memory>

namespace ds41_fixture {
// Write independent CPU copies of the complete synthetic draft. Reloading this
// artifact exercises the production GGUF reader, not a retained tensor alias.
inline void write_random_draft_artifact(const luce::common::DSparkDrafter &draft,
                                       const std::filesystem::path &path,
                                       bool metadata_only = false,
                                       const std::string &source_identity = {}) {
    const auto &w = draft.core;
    auto *metadata = gguf_init_empty();
    auto *context = ggml_init({128 * ggml_tensor_overhead(), nullptr, true});
    if (!metadata || !context) throw std::runtime_error("draft export metadata");
    const std::string prefix = "deepseek41-dflash-draft.";
    gguf_set_val_str(metadata, "general.architecture", "deepseek41-dflash-draft");
    if (!source_identity.empty())
        gguf_set_val_str(metadata, "general.source.identity", source_identity.c_str());
    const auto number = [&](const char *key, int value) {
        gguf_set_val_u32(metadata, (prefix + key).c_str(), uint32_t(value));
    };
    number("block_count", w.n_layer);
    number("embedding_length", w.n_embd);
    number("vocab_size", w.n_vocab);
    number("attention.head_count", w.n_head);
    number("attention.head_count_kv", w.n_head_kv);
    number("attention.key_length", w.head_dim);
    number("rope.dimension_count", w.n_rot);
    number("attention.q_lora_rank", w.n_lora_q);
    number("attention.output_lora_rank", w.n_lora_o);
    number("attention.output_group_count", w.n_out_group);
    number("expert_count", w.n_expert);
    number("expert_used_count", w.n_expert_used);
    number("expert_shared_count", w.n_expert_shared);
    number("expert_feed_forward_length", w.n_ff_exp);
    number("attention.sliding_window", w.n_swa);
    number("hyper_connection.count", w.n_hc);
    number("hyper_connection.sinkhorn_iterations", w.n_hc_sinkhorn_iter);
    number("dflash.n_target_layers", draft.n_target_layers);
    number("dflash.block_size", draft.block_size);
    number("dflash.mask_token_id", draft.mask_token_id);
    number("dflash.dspark.enabled", 1);
    number("dflash.dspark.markov_rank", draft.markov_rank);
    number("dflash.dspark.vocab_size", draft.vocab_size);
    number("dflash.dspark.confidence_dim", draft.confidence_dim);
    const auto real = [&](const char *key, float value) {
        gguf_set_val_f32(metadata, (prefix + key).c_str(), value);
    };
    real("expert_weights_scale", w.expert_weight_scale);
    real("rope.freq_base", w.rope_freq_base);
    real("rope.scaling.factor", w.rope_scale_factor);
    real("rope.scaling.yarn_beta_fast", w.rope_yarn_beta_fast);
    real("rope.scaling.yarn_beta_slow", w.rope_yarn_beta_slow);
    real("attention.layer_norm_rms_epsilon", w.rms_eps);
    real("swiglu_clamp_exp", w.swiglu_clamp_exp);
    gguf_set_arr_data(metadata, (prefix + "dflash.capture_layer_ids").c_str(),
                      GGUF_TYPE_INT32, draft.capture_layer_ids.data(), draft.capture_layer_ids.size());
    std::vector<std::vector<unsigned char>> payloads;
    const auto tensor = [&](ggml_tensor *source, const std::string &name) {
        if (!source) return;
        auto *copy = ggml_dup_tensor(context, source);
        ggml_set_name(copy, name.c_str());
        if (!metadata_only) {
            payloads.emplace_back(ggml_nbytes(source));
            ggml_backend_tensor_get(source, payloads.back().data(), 0, payloads.back().size());
            copy->data = payloads.back().data();
        }
        gguf_add_tensor(metadata, copy);
    };
    tensor(w.out_norm, "output_norm.weight");
    tensor(draft.main_proj, "dflash.fc.weight");
    tensor(draft.main_norm, "dflash.hidden_norm.weight");
    tensor(draft.markov_w1, "dflash.dspark.markov.w1");
    tensor(draft.markov_w2, "dflash.dspark.markov.w2");
    tensor(draft.confidence_w, "dflash.dspark.confidence.weight");
    tensor(draft.confidence_b, "dflash.dspark.confidence.bias");
    for (int i = 0; i < w.n_layer; ++i) {
        const auto &layer = w.layers[size_t(i)];
        const std::string p = "blk." + std::to_string(i) + ".";
#define EXPORT(field, suffix) tensor(layer.field, p + suffix)
        EXPORT(attn_norm, "attn_norm.weight");
        EXPORT(attn_q_a, "attn_q_a.weight");
        EXPORT(attn_q_a_norm, "attn_q_a_norm.weight");
        EXPORT(attn_q_b, "attn_q_b.weight");
        EXPORT(attn_kv, "attn_kv.weight");
        EXPORT(attn_kv_a_norm, "attn_kv_a_norm.weight");
        EXPORT(attn_sinks, "attn_sinks.weight");
        EXPORT(attn_output_a, "attn_output_a.weight");
        EXPORT(attn_output_b, "attn_output_b.weight");
        EXPORT(hc_attn_fn, "hc_attn_fn.weight");
        EXPORT(hc_attn_scale, "hc_attn_scale.weight");
        EXPORT(hc_attn_base, "hc_attn_base.weight");
        EXPORT(ffn_norm, "ffn_norm.weight");
        EXPORT(ffn_gate_inp, "ffn_gate_inp.weight");
        EXPORT(ffn_exp_probs_b, "exp_probs_b.bias");
        EXPORT(ffn_gate_exps, "ffn_gate_exps.weight");
        EXPORT(ffn_up_exps, "ffn_up_exps.weight");
        EXPORT(ffn_down_exps, "ffn_down_exps.weight");
        EXPORT(ffn_gate_shexp, "ffn_gate_shexp.weight");
        EXPORT(ffn_up_shexp, "ffn_up_shexp.weight");
        EXPORT(ffn_down_shexp, "ffn_down_shexp.weight");
        EXPORT(hc_ffn_fn, "hc_ffn_fn.weight");
        EXPORT(hc_ffn_scale, "hc_ffn_scale.weight");
        EXPORT(hc_ffn_base, "hc_ffn_base.weight");
#undef EXPORT
    }
    const bool written = gguf_write_to_file(metadata, path.c_str(), metadata_only);
    if (written && metadata_only) {
        const auto last = gguf_get_n_tensors(metadata) - 1;
        std::filesystem::resize_file(path, gguf_get_meta_size(metadata) +
            gguf_get_tensor_offset(metadata, last) + gguf_get_tensor_size(metadata, last));
    }
    gguf_free(metadata);
    ggml_free(context);
    if (!written) throw std::runtime_error("draft export failed");
}
} // namespace ds41_fixture
