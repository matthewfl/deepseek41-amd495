#include "deepseek4/static_norm_mirror.h"
#include "deepseek4/deepseek4_norm.h"
#include "ggml-alloc.h"
#include "deepseek4/deepseek4_internal.h"
#include "gguf.h"
#include <filesystem>
#include <numeric>
#include <unistd.h>
namespace fs = std::filesystem;
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace luce::common;
static void model(const fs::path &path, const std::string &identity, bool omit_norm = false) {
    auto *ctx = ggml_init({32u << 20, nullptr, false});
    auto *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "deepseek41");
    gguf_set_val_str(g, "general.source.identity", identity.c_str());
    auto u = [&](const char *key, uint32_t value) {
        gguf_set_val_u32(g, (std::string("deepseek41.") + key).c_str(), value);
    };
    for (auto kv : {std::pair{"block_count", 1u},
                    {"embedding_length", 256u},
                    {"vocab_size", 8u},
                    {"attention.head_count", 4u},
                    {"attention.head_count_kv", 1u},
                    {"attention.key_length", 512u},
                    {"rope.dimension_count", 64u},
                    {"attention.q_lora_rank", 256u},
                    {"attention.output_lora_rank", 256u},
                    {"attention.output_group_count", 1u},
                    {"expert_count", 6u},
                    {"expert_used_count", 6u},
                    {"expert_shared_count", 1u},
                    {"expert_feed_forward_length", 256u},
                    {"attention.sliding_window", 128u},
                    {"attention.indexer.head_count", 32u},
                    {"attention.indexer.key_length", 128u},
                    {"attention.indexer.top_k", 2u},
                    {"hyper_connection.count", 4u},
                    {"hyper_connection.sinkhorn_iterations", 20u}})
        u(kv.first, kv.second);
    uint32_t ratio = 1;
    int32_t layer = 0;
    gguf_set_arr_data(g, "deepseek41.attention.compress_ratios", GGUF_TYPE_UINT32, &ratio, 1);
    gguf_set_arr_data(g, "deepseek41.engram.layer_ids", GGUF_TYPE_INT32, &layer, 1);
    u("engram.head_count", 1);
    u("engram.key_length", 256);
    u("engram.max_ngram_size", 2);
    uint64_t multipliers[] = {3, 5}, prime = 3, offset = 0;
    gguf_set_arr_data(g, "deepseek41.engram.multipliers", GGUF_TYPE_UINT64, multipliers, 2);
    gguf_set_arr_data(g, "deepseek41.engram.primes", GGUF_TYPE_UINT64, &prime, 1);
    gguf_set_arr_data(g, "deepseek41.engram.offsets", GGUF_TYPE_UINT64, &offset, 1);
    gguf_set_arr_data(g, "deepseek41.engram.rows", GGUF_TYPE_UINT64, &prime, 1);
    int32_t tokens[8];
    std::iota(tokens, tokens + 8, 0);
    gguf_set_arr_data(g, "deepseek41.engram.token_map", GGUF_TYPE_INT32, tokens, 8);
    auto t = [&](const char *name, ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1) {
        auto *tensor = ggml_new_tensor_3d(ctx, type, a, b, c);
        ggml_set_name(tensor, name);
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        if (type == GGML_TYPE_BF16 && std::strstr(name, "norm.weight")) {
            auto *v = static_cast<ggml_bf16_t *>(tensor->data);
            for (int64_t i = 0; i < ggml_nelements(tensor); ++i)
                v[i] = ggml_fp32_to_bf16(float(int(i % 17) - 8) * .125f);
        }
        gguf_add_tensor(g, tensor);
    };
    t("token_embd.weight", GGML_TYPE_BF16, 256, 8);
    if (!omit_norm)
        t("output_norm.weight", GGML_TYPE_BF16, 256);
    t("output.weight", GGML_TYPE_BF16, 256, 8);
    auto l = [&](const char *name, ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1) {
        auto full = std::string("blk.0.") + name;
        t(full.c_str(), type, a, b, c);
    };
    l("attn_norm.weight", GGML_TYPE_BF16, 256);
    l("attn_q_a.weight", GGML_TYPE_Q8_0, 256, 256);
    l("attn_q_a_norm.weight", GGML_TYPE_F32, 256);
    l("attn_q_b.weight", GGML_TYPE_Q8_0, 256, 2048);
    l("attn_kv.weight", GGML_TYPE_MXFP8, 256, 512);
    l("attn_kv_a_norm.weight", GGML_TYPE_F32, 512);
    l("attn_sinks.weight", GGML_TYPE_F32, 4);
    l("attn_output_a.weight", GGML_TYPE_Q8_0, 2048, 256);
    l("attn_output_b.weight", GGML_TYPE_Q8_0, 256, 256);
    l("attn_compressor_kv.weight", GGML_TYPE_MXFP8, 256, 512);
    l("attn_compressor_norm.weight", GGML_TYPE_F32, 512);
    l("indexer.attn_q_b.weight", GGML_TYPE_Q8_0, 256, 4096);
    l("indexer.proj.weight", GGML_TYPE_F32, 256, 32);
    l("indexer.attn_k.weight", GGML_TYPE_Q8_0, 512, 128);
    l("indexer.k_norm.weight", GGML_TYPE_F32, 128);
    for (const char *prefix : {"hc_attn", "hc_ffn"}) {
        l((std::string(prefix) + "_fn.weight").c_str(), GGML_TYPE_F32, 1024, 24);
        l((std::string(prefix) + "_scale.weight").c_str(), GGML_TYPE_F32, 3);
        l((std::string(prefix) + "_base.weight").c_str(), GGML_TYPE_F32, 24);
    }
    l("ffn_norm.weight", GGML_TYPE_F32, 256);
    l("ffn_gate_inp.weight", GGML_TYPE_F32, 256, 6);
    l("ffn_gate_exps.weight", GGML_TYPE_IQ2_XXS, 256, 256, 6);
    l("ffn_up_exps.weight", GGML_TYPE_IQ2_XXS, 256, 256, 6);
    l("ffn_down_exps.weight", GGML_TYPE_Q2_K, 256, 256, 6);
    for (const char *name :
         {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
        l(name, GGML_TYPE_Q8_0, 256, 256);
    l("engram_q.weight", GGML_TYPE_BF16, 256, 4);
    l("engram_k.weight", GGML_TYPE_BF16, 256, 4);
    l("engram_wkv.weight", GGML_TYPE_MXFP8, 256, 1280);
    l("engram_embd.weight", GGML_TYPE_I8, 264, 3);
    assert(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
}
static void check_loader(ggml_backend_t backend) {
    const auto path =
        fs::temp_directory_path() / ("ds41-static-norm-" + std::to_string(getpid()) + ".gguf");
    model(path, std::string(64, 'a'));
    for (bool enabled : {false, true}) {
        setenv("LUCE_DS41_STATIC_NORM_MIRRORS", enabled ? "1" : "0", 1);
        DeepSeek4Weights weights;
        TargetLoadPlan plan;
        assert(load_deepseek4_gguf_partial(path.string(), backend, plan, weights));
        auto *original = ggml_get_tensor(weights.ctx, "blk.0.attn_norm.weight");
        auto *runtime = weights.layers[0].attn_norm;
        assert(original && original->type == GGML_TYPE_BF16);
        assert(runtime->type == (enabled ? GGML_TYPE_F32 : GGML_TYPE_BF16));
        assert((runtime != original) == enabled);
        assert(runtime->buffer == original->buffer);
        assert(weights.layers[0].ffn_norm->type == GGML_TYPE_F32);
        std::vector<ggml_bf16_t> source(256);
        ggml_backend_tensor_get(original, source.data(), 0, 512);
        if (enabled) {
            assert(weights.static_norm_ctx);
            std::vector<float> actual(256), expected(256);
            ggml_backend_tensor_get(runtime, actual.data(), 0, 1024);
            ds41_widen_norm(source.data(), expected.data(), 256);
            assert(!std::memcmp(actual.data(), expected.data(), 1024));
        } else
            assert(!weights.static_norm_ctx);
        free_deepseek4_weights(weights);
        assert(!weights.static_norm_ctx);
    }
    fs::remove(path);
    std::puts("PASS tiny GGUF loader OFF/ON: original BF16 retained, runtime mirror F32, same "
              "planned buffer, exact payload, clean teardown");
}
int main() {
    // This tiny synthetic GGUF tests ordinary loader mirrors, not catalog-backed
    // adaptive residency. The maintained wrapper also serves adaptive fixtures.
    setenv("LUCE_DS41_ADAPTIVE_MIXED_FFN", "0", 1);
    setenv("LUCE_DS41_BASELINE_VMM", "0", 1);
    auto *backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto *ctx = ggml_init({2u << 20, nullptr, true});
    assert(ctx);
    auto *source = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, 65536);
    ggml_set_name(source, "blk.0.attn_norm.weight");
    assert(ds41_static_norm_source(source));
    for (const char *name : {"vision.norm.weight", "blk.0.attn_q_a.weight",
                             "blk.0.attn_norm.weight.extra", "blk.x.ffn_norm.weight"}) {
        ggml_set_name(source, name);
        assert(!ds41_static_norm_source(source));
    }
    ggml_set_name(source, "blk.0.attn_norm.weight");
    auto *cast = ggml_cast(ctx, source, GGML_TYPE_F32);
    ggml_set_output(cast);
    auto *weight = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, 5120);
    ggml_set_name(weight, "blk.0.ffn_norm.weight");
    auto *mirror = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 5120);
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5120, 3);
    // Keep the dynamic BF16 rounding boundary in BOTH graphs.
    auto *rounded = ggml_cast(ctx, ggml_cast(ctx, input, GGML_TYPE_BF16), GGML_TYPE_F32);
    auto *old = detail::build_rms_norm(ctx, rounded, weight, 1e-6f);
    auto *current = detail::build_rms_norm(ctx, rounded, mirror, 1e-6f);
    ggml_set_output(old);
    ggml_set_output(current);
    auto *graph = ggml_new_graph_custom(ctx, 256, false);
    for (auto *out : {cast, old, current})
        ggml_build_forward_expand(graph, out);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(alloc, graph));
    std::vector<ggml_bf16_t> bits(65536);
    for (unsigned i = 0; i < bits.size(); ++i) {
        const uint16_t raw = uint16_t(i);
        std::memcpy(&bits[i], &raw, 2);
    }
    // This checks all finite patterns, signed zero, subnormals and infinities.
    std::vector<float> widened(bits.size());
    ds41_widen_norm(bits.data(), widened.data(), bits.size());
    std::vector<ggml_bf16_t> weights(5120);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = ggml_fp32_to_bf16(float(int(i % 31) - 15) * .125f);
    std::vector<float> mw(weights.size()), values(5120 * 3);
    ds41_widen_norm(weights.data(), mw.data(), mw.size());
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = std::sin(float(i) * .073f) * .73127f;
    ggml_backend_tensor_set(source, bits.data(), 0, bits.size() * 2);
    ggml_backend_tensor_set(weight, weights.data(), 0, weights.size() * 2);
    ggml_backend_tensor_set(mirror, mw.data(), 0, mw.size() * 4);
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * 4);
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(bits.size()), a(values.size()), b(values.size());
    ggml_backend_tensor_get(cast, actual.data(), 0, actual.size() * 4);
    for (unsigned i = 0; i < bits.size(); ++i)
        if ((i & 0x7f80) != 0x7f80 || !(i & 0x7f))
            assert(!std::memcmp(&actual[i], &widened[i], 4));
    ggml_backend_tensor_get(old, a.data(), 0, a.size() * 4);
    ggml_backend_tensor_get(current, b.data(), 0, b.size() * 4);
    assert(!std::memcmp(a.data(), b.data(), a.size() * 4));
    std::vector<ggml_bf16_t> retained(weights.size());
    ggml_backend_tensor_get(weight, retained.data(), 0, retained.size() * 2);
    assert(!std::memcmp(weights.data(), retained.data(), weights.size() * 2));
    auto *before = ggml_new_graph_custom(ctx, 128, false),
         *after = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(before, old);
    ggml_build_forward_expand(after, current);
    int old_casts = 0, new_casts = 0;
    for (int i = 0; i < ggml_graph_n_nodes(before); ++i)
        old_casts += ggml_graph_node(before, i)->op == GGML_OP_CPY;
    for (int i = 0; i < ggml_graph_n_nodes(after); ++i)
        new_casts += ggml_graph_node(after, i)->op == GGML_OP_CPY;
    assert(old_casts == 3 && new_casts == 2);
    std::puts("PASS finite BF16 patterns/infinities/signed-zero exact GPU-cast widening; q3 RMS "
              "outputs bit-exact; constant cast removed, both dynamic casts retained");
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    check_loader(backend);
    ggml_backend_free(backend);
}
