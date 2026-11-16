#pragma once
// Shared deterministic synthetic target. No checkpoint or model download.
#include "deepseek4/deepseek4_internal.h"
#include "ggml-alloc.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <random>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace ds41_fixture {
inline void initialize_random_geometry(luce::common::DeepSeek4Weights &w, ggml_backend_t backend,
                                       int ratio) {
    w.backend = backend;
    w.arch = "deepseek41";
    w.n_layer = 2;
    w.n_embd = 5120;
    w.n_vocab = 64;
    w.n_head = 64;
    w.n_head_kv = 1;
    w.head_dim = 512;
    w.n_rot = 64;
    w.n_out_group = 8;
    w.n_lora_q = 1280;
    w.n_lora_o = 1024;
    w.n_expert = 6;
    w.n_expert_used = 6;
    w.n_ff_exp = 2304;
    w.n_hash_layer = 0;
    w.n_swa = 128;
    w.n_indexer_head = 32;
    w.n_indexer_head_dim = 128;
    w.n_indexer_top_k = (std::getenv("DS41_METADATA_LONG") || std::getenv("DS41_POPULATED_64K"))
                            ? 512
                            : 2; // bounded fixture forces real top-k selection after the seed
    w.n_hc = 4;
    w.n_hc_sinkhorn_iter = 20;
    w.compress_ratios = {uint32_t(ratio), uint32_t(ratio)};
    w.kv_src = {0, 1};
    w.idx_src = {0, 1};
    w.kv_source_flags = {1, 1};
    w.index_source_flags = {1, 1};
    w.kv_source_layer_ids = {0, 1};
    w.index_source_layer_ids = {0, 1};
    w.shared_index_topk = true;
    w.indexer_rotate = false;
    w.hc_staggered_pre = true;
    w.attn_q_head_norm = false;
}
inline void initialize_random_target_metadata(luce::common::DeepSeek4Weights &w, int ratio) {
    initialize_random_geometry(w, nullptr, ratio);
    w.ctx = ggml_init({16 << 20, nullptr, true});
    w.layers.resize(2);
    auto &L = w.layers[0];
    auto tensor = [&](ggml_type t, int a, int b = 1, int c = 1) {
        return ggml_new_tensor_3d(w.ctx, t, a, b, c);
    };
    // Qualified interval sizing covers the production BF16 dense branches.
    // Preserve the legacy Q8 fixture for all other test modes.
    const bool interval_fixture = std::getenv("DS41_INTERVAL_RECEIPT_FIXTURE") != nullptr;
    auto mat = [&](int a, int b) { return tensor(interval_fixture ? GGML_TYPE_BF16 : GGML_TYPE_Q8_0, a, b); };
    auto norm = [&](int a) { return tensor(GGML_TYPE_F32, a); };
    L.attn_norm = norm(5120);
    L.attn_q_a = mat(5120, 1280);
    L.attn_q_a_norm = norm(1280);
    L.attn_q_b = mat(1280, 32768);
    L.attn_kv = mat(5120, 512);
    L.attn_kv_a_norm = norm(512);
    L.attn_sinks = norm(64);
    L.attn_output_a = mat(4096, 8192);
    L.attn_output_b = mat(8192, 5120);
    L.attn_compressor_ape = tensor(GGML_TYPE_F32, 512, ratio);
    L.attn_compressor_kv = mat(5120, 512);
    L.attn_compressor_gate = mat(5120, 512);
    L.attn_compressor_norm = norm(512);
    L.indexer_attn_q_b = mat(1280, 4096);
    L.indexer_proj = mat(5120, 32);
    L.indexer_k = mat(512, 128);
    L.indexer_k_norm = norm(128);
    L.ffn_norm = norm(5120);
    L.ffn_gate_inp = mat(5120, 6);
    L.ffn_gate_exps = tensor(GGML_TYPE_IQ2_XXS, 5120, 2304, 6);
    L.ffn_up_exps = tensor(GGML_TYPE_IQ2_XXS, 5120, 2304, 6);
    L.ffn_down_exps = tensor(GGML_TYPE_Q2_K, 2304, 5120, 6);
    L.ffn_gate_shexp = mat(5120, 2304);
    L.ffn_up_shexp = mat(5120, 2304);
    L.ffn_down_shexp = mat(2304, 5120);
    L.hc_attn_fn = tensor(interval_fixture ? GGML_TYPE_F32 : GGML_TYPE_F16, 20480, 24);
    L.hc_attn_scale = norm(3);
    L.hc_attn_base = norm(24);
    L.hc_ffn_fn = tensor(interval_fixture ? GGML_TYPE_F32 : GGML_TYPE_F16, 20480, 24);
    L.hc_ffn_scale = norm(3);
    L.hc_ffn_base = norm(24);
    w.output_hc_fn = tensor(interval_fixture ? GGML_TYPE_F32 : GGML_TYPE_F16, 20480, 24);
    w.output_hc_scale = norm(3);
    w.output_hc_base = norm(24);
    w.out_norm = norm(5120);
    w.output = mat(5120, 64);
    L.adaptive_expert_pointers = tensor(GGML_TYPE_I64, 6, 6);
    L.adaptive_expert_formats = tensor(GGML_TYPE_I8, 6);
    L.adaptive_expert_usage =
        ggml_new_tensor_1d(w.ctx, GGML_TYPE_I64, 12 + sizeof(ds41_sample_tail) / 8);
}
inline void initialize_random_target(luce::common::DeepSeek4Weights &w, ggml_backend_t backend,
                                     int ratio, int hot, std::vector<uint64_t> &ptr) {
    initialize_random_target_metadata(w, ratio);
    w.backend = backend;
    auto &L = w.layers[0];
    auto tensor = [&](ggml_type t, int a, int b = 1, int c = 1) {
        return ggml_new_tensor_3d(w.ctx, t, a, b, c);
    };
    std::vector<ggml_tensor *> native, scales;
    for (int j = 0; j < 3; j++) {
        int k = j == 2 ? 2304 : 5120, n = j == 2 ? 5120 : 2304;
        native.push_back(tensor(GGML_TYPE_I8, k / 2, n * 6));
        scales.push_back(tensor(GGML_TYPE_I8, k / 32, n * 6));
    }
    w.buf = ggml_backend_alloc_ctx_tensors(w.ctx, backend);
    if (!w.buf)
        throw std::runtime_error("synthetic target weights allocation failed");
    std::mt19937 rng(495);
    for (auto *t = ggml_get_first_tensor(w.ctx); t; t = ggml_get_next_tensor(w.ctx, t)) {
        std::vector<uint8_t> data(ggml_nbytes(t), 0);
        if (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_IQ2_XXS ||
            t->type == GGML_TYPE_Q2_K) {
            for (auto &v : data)
                v = rng();
            auto d = ggml_fp32_to_fp16(.0002f);
            size_t bs = ggml_type_size(t->type);
            for (size_t off = 0; off < data.size(); off += bs) {
                if (t->type == GGML_TYPE_Q2_K) {
                    memcpy(data.data() + off + bs - 4, &d, 2);
                    memcpy(data.data() + off + bs - 2, &d, 2);
                } else
                    memcpy(data.data() + off, &d, 2);
            }
        } else if (t->type == GGML_TYPE_F16) {
            auto *d = reinterpret_cast<ggml_fp16_t *>(data.data());
            for (size_t i = 0; i < data.size() / 2; i++)
                d[i] = ggml_fp32_to_fp16(float(int(rng() % 101) - 50) * .00001f);
        } else if (t->type == GGML_TYPE_BF16) {
            auto *d = reinterpret_cast<ggml_bf16_t *>(data.data());
            for (size_t i = 0; i < data.size() / 2; i++)
                d[i] = ggml_fp32_to_bf16(float(int(rng() % 101) - 50) * .00001f);
        } else if (t->type == GGML_TYPE_F32) {
            auto *d = reinterpret_cast<float *>(data.data());
            for (size_t i = 0; i < data.size() / 4; i++)
                d[i] = t->ne[0] == 20480 && t->ne[1] == 24
                    ? float(int(rng() % 101) - 50) * .00001f
                    : t->ne[0] == 24 ? 0.f : 1.f;
        }
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    for (auto *t : native) {
        std::vector<uint8_t> data(ggml_nbytes(t));
        for (auto &v : data)
            v = rng();
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    for (auto *t : scales) {
        std::vector<uint8_t> data(ggml_nbytes(t), 116);
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    ptr.resize(36);
    for (int j = 0; j < 3; j++)
        for (int e = 0; e < 6; e++) {
            auto *t = j == 0 ? L.ffn_gate_exps : j == 1 ? L.ffn_up_exps : L.ffn_down_exps;
            ptr[j * 6 + e] = reinterpret_cast<uintptr_t>(e < hot ? native[j]->data : t->data) +
                             size_t(e) * (e < hot ? ggml_nbytes(native[j]) / 6 : t->nb[2]);
            ptr[(j + 3) * 6 + e] = e < hot ? reinterpret_cast<uintptr_t>(scales[j]->data) +
                                                 size_t(e) * ggml_nbytes(scales[j]) / 6
                                           : 0;
        }
    ggml_backend_tensor_set(L.adaptive_expert_pointers, ptr.data(), 0, ptr.size() * 8);
    std::vector<uint8_t> formats(6, 16);
    for (int e = 0; e < hot; e++)
        formats[e] = 4;
    ggml_backend_tensor_set(L.adaptive_expert_formats, formats.data(), 0, 6);
}
} // namespace ds41_fixture
