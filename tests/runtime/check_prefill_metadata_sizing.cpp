// Exercise shared production phase definitions without running inference.
#include "deepseek4/deepseek4_graph.cpp"
#include "ggml-cpu.h"
#include "prefill/random_target_fixture.h"
#include "prefill/graph_topology_oracle.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;

// A vision-capable server must also admit text-only topology. Text can
// select the large two-pass attention workspace that image masking disables.
static void check_vision_envelope_text_scratch(ggml_backend_t backend) {
    DeepSeek4Weights w;ds41_fixture::initialize_random_target_metadata(w,2);
    w.n_indexer_top_k=512;w.shared_comp_cache=true;
    w.layers[0].ffn_gate_bias_vl=ggml_new_tensor_1d(w.ctx,GGML_TYPE_F32,w.n_expert);
    w.layers[1]=w.layers[0];
    DeepSeek4PrefillOwnerRequest request;
    request.images=true;request.max_context=8192;request.history_ceiling=8192;
    request.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
    for(int cap:{2048,4096}) {
        request.maximum_chunk_rows=cap;
        const auto envelope=deepseek4_size_prefill_owner_envelope(w,ggml_backend_get_default_buffer_type(backend),request);
        auto *const vl_bias=w.layers[0].ffn_gate_bias_vl;
        request.include_image_topologies=false;
        const auto text=deepseek4_size_prefill_owner_envelope(w,ggml_backend_get_default_buffer_type(backend),request);
        request.include_image_topologies=true;
        assert(w.layers[0].ffn_gate_bias_vl==vl_bias && w.layers[1].ffn_gate_bias_vl==vl_bias);
        assert(text.native_bytes<=envelope.native_bytes && text.host_bytes<=envelope.host_bytes);
        assert(text.kernel_scratch.total_charge<=envelope.kernel_scratch.total_charge);
        assert(text.kernel_scratch.transient_charge>=503840768); // text two-pass stays covered
        assert(text.kernel_scratch.complete==envelope.kernel_scratch.complete);
        assert(text.cache_and_selection_bytes==envelope.cache_and_selection_bytes);
        assert(text.native_transport_bytes==envelope.native_transport_bytes);
        assert(text.native_bytes<envelope.native_bytes || text.host_bytes<envelope.host_bytes);
        // Production's text two-pass payload alone is 503840768 bytes at
        // 2048 rows, before page charge and visibility/selection buffers.
        assert(envelope.kernel_scratch.transient_charge>=503840768);
        std::printf("PASS vision/text prefill scratch union cap=%d transient=%zu\n",cap,envelope.kernel_scratch.transient_charge);
    }
    ggml_free(w.ctx);w.ctx=nullptr;
}

static void check_case(ggml_backend_t backend, int ratio, int position, int tokens,
                       bool engram, bool physical_oracle) {
    auto *buffer_type = ggml_backend_get_default_buffer_type(backend);
    const bool hip_backend = ds4_backend_is_hip(backend);
    DeepSeek4Weights w;
    ds41_fixture::initialize_random_target_metadata(w, ratio);
    w.layers[1] = w.layers[0];
    if (engram) {
        auto &L = w.layers[0];
        L.engram_wkv = ggml_new_tensor_2d(w.ctx, GGML_TYPE_MXFP8, 256, w.n_embd * (w.n_hc + 1));
        L.engram_q = ggml_new_tensor_2d(w.ctx, GGML_TYPE_BF16, w.n_embd, w.n_hc);
        L.engram_k = ggml_new_tensor_2d(w.ctx, GGML_TYPE_BF16, w.n_embd, w.n_hc);
    }
    DeepSeek4Cache cache;
    assert(deepseek4_define_cache(w, position + tokens + 128, cache));
    for (auto &L : cache.layers) {
        L.n_comp = position / ratio;
        L.n_index_comp = position / ratio;
        L.swa_floor = std::max(0, position - w.n_swa);
    }
    DeepSeek4PrefillSizingInputs inputs;
    inputs.backend_capabilities = luce::deepseek4::graph_backend_capabilities(ggml_backend_name(backend));
    inputs.adaptive = true;
    inputs.selection_first = position ? 3 : 0;
    inputs.selection_columns = inputs.selection_first + tokens;
    auto estimate = deepseek4_size_prefill_layer(w, cache, 0, position, tokens,
        buffer_type, inputs);
    for (const auto &phase : {estimate.attention, estimate.ffn, estimate.hc_pre,
                             estimate.hc_post})
        assert(phase.arena_bytes && phase.graph_nodes &&
               phase.metadata_bytes >= phase.metadata_used_bytes);
    assert(bool(estimate.engram.arena_bytes) == engram);
    for (const auto &phase : {estimate.attention, estimate.ffn, estimate.hc_pre,
                             estimate.hc_post, estimate.engram}) {
        if (!phase.graph_nodes) {
            assert(phase.kernel_scratch.complete && !phase.kernel_scratch.total_charge);
        }
        std::printf("prefill scratch nodes=%zu complete=%d total=%zu retained=%zu "
                    "unsupported=%zu first=%d reason=%s\n",
                    phase.graph_nodes, phase.kernel_scratch.complete,
                    phase.kernel_scratch.total_charge, phase.kernel_scratch.retained_charge,
                    phase.kernel_scratch.unsupported_nodes,
                    phase.kernel_scratch.first_unsupported_node,
                    phase.kernel_scratch.reason.c_str());
    }
    assert(estimate.attention_ffn_share_arena == (tokens > 8));
    assert(estimate.ffn_retained_per_layer == (tokens <= 8));
    for (auto *t = ggml_get_first_tensor(w.ctx); t; t = ggml_get_next_tensor(w.ctx, t))
        assert(!t->data && !t->buffer);
    for (auto *t = ggml_get_first_tensor(cache.ctx); t; t = ggml_get_next_tensor(cache.ctx, t))
        assert(!t->data && !t->buffer);

    if (ratio == 1 && !engram) {
        auto only = inputs;
        only.kv_only = true;
        auto pruned = deepseek4_size_prefill_layer(w, cache, 0, position, tokens,
            buffer_type, only);
        assert(!pruned.ffn.arena_bytes && !pruned.ffn.graph_nodes);
        assert(pruned.ffn.kernel_scratch.complete && !pruned.ffn.kernel_scratch.total_charge);
        assert(pruned.attention.graph_nodes < estimate.attention.graph_nodes);
    }
    auto hip_inputs = inputs;
    hip_inputs.backend_capabilities = luce::deepseek4::graph_backend_capabilities("HIP0");
    auto hip = deepseek4_size_prefill_layer(w, cache, 0, position, tokens,
        buffer_type, hip_inputs);
    assert(hip.hc_pre_borrowed);
    assert(hip.hc_post_inplace == (tokens >= 64));
    assert(hip.hc_post_borrowed == (tokens >= 64));
    auto cpu_inputs = inputs;
    cpu_inputs.backend_capabilities = luce::deepseek4::graph_backend_capabilities("CPU");
    const auto cpu_policy = deepseek4_size_prefill_layer(w, cache, 0, position, tokens,
        buffer_type, cpu_inputs);
    assert(hip.hc_pre.arena_bytes < cpu_policy.hc_pre.arena_bytes);
    if (tokens >= 64) assert(hip.hc_post.arena_bytes < cpu_policy.hc_post.arena_bytes);
    auto invalid = inputs;
    invalid.backend_capabilities.reset();
    bool rejected = false;
    try {
        deepseek4_size_prefill_layer(w, cache, 0, position, tokens,
            buffer_type, invalid);
    } catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);

    if (physical_oracle) {
        // Build the actual production attention definition with populated host
        // input values. Unlike sizing, ordinary gallocr sees real external
        // buffers; it must reserve exactly the reported bytes.
        auto *ctx = quality_ggml_init({ds4_attn_step_meta_size(tokens), nullptr, true});
        auto *external_ctx = quality_ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
        assert(ctx && external_ctx);
        Ds4IndexSelectionStore store;
        store.rows = ggml_new_tensor_2d(external_ctx, GGML_TYPE_I32, w.n_indexer_top_k,
            DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
        auto *residual = ggml_new_tensor_2d(external_ctx, GGML_TYPE_F32,
            int64_t(w.n_embd) * w.n_hc, tokens);
        auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, tokens);
        ggml_set_input(input);
        auto *graph = ggml_new_graph_custom(ctx, ds4_attn_step_graph_size(tokens), false);
        std::vector<DeepSeek4I32InputBinding> i32;
        std::vector<DeepSeek4I32ArrayBinding> i32_arrays;
        std::vector<DeepSeek4I64ArrayBinding> i64_arrays;
        std::vector<DeepSeek4F32ArrayBinding> f32_arrays;
        ggml_tensor *view = nullptr, *selection = nullptr;
        auto weights = ggml_backend_alloc_ctx_tensors_from_buft(w.ctx, buffer_type);
        auto kv = ggml_backend_alloc_ctx_tensors_from_buft(cache.ctx, buffer_type);
        auto selections = ggml_backend_alloc_ctx_tensors_from_buft(external_ctx, buffer_type);
        assert(weights && kv && selections);
        auto *out = ds4_define_prefill_attention(ctx, graph, input, w, w.layers[0],
            cache.layers[0], ds4_comp_cache(cache, w, 0), 0, position, tokens,
            DeepSeek4AttentionImpl::DenseFlash, store, inputs.selection_first,
            view, selection, i32, i32_arrays, i64_arrays, f32_arrays,
            {}, 0, 0, &*inputs.backend_capabilities);
        assert(out);
        ds4_finish_prefill_attention(ctx, graph, w, 0, view, selection, out, false);
        size_t staging = i32.size() * sizeof(int32_t);
        for (const auto &b : i32_arrays) staging += b.values.size() * sizeof(int32_t);
        for (const auto &b : i64_arrays) staging += b.values.size() * sizeof(int64_t);
        for (const auto &b : f32_arrays) staging += b.values.size() * sizeof(float);
        assert(staging == estimate.attention.host_input_bytes);
        assert(size_t(ggml_graph_n_nodes(graph)) == estimate.attention.graph_nodes);
        auto *alloc = ggml_gallocr_new(buffer_type);
        size_t bytes = 0;
        ggml_gallocr_reserve_n_size(alloc, graph, nullptr, nullptr, &bytes);
        assert(bytes == estimate.attention.arena_bytes);
        assert(ggml_gallocr_reserve(alloc, graph));
        assert(ggml_gallocr_alloc_graph(alloc, graph));
        ggml_gallocr_free(alloc);
        DeepSeek4PrefillHcPreGraph pre;
        const float scales[3] = {1, 1, 1};
        assert(build_prefill_hc_pre_graph(pre, backend, w, w.layers[0].hc_attn_fn,
            w.layers[0].hc_attn_base, scales, 0, false, tokens, true,
            estimate.hc_pre_borrowed ? residual : nullptr));
        assert(pre.borrowed_input == estimate.hc_pre_borrowed);
        DeepSeek4PrefillHcPreGraph pre_metadata;
        pre_metadata.sg.ctx = quality_ggml_init({ds4_prefill_hc_pre_metadata, nullptr, true});
        assert(pre_metadata.sg.ctx);
        ds4_define_prefill_hc_pre_input(pre_metadata, w, tokens);
        ds4_define_prefill_hc_pre(pre_metadata, w, w.layers[0].hc_attn_fn,
            w.layers[0].hc_attn_base, scales, tokens, true);
        ds41_fixture::same_topology(pre.sg.gf, pre_metadata.sg.gf);
        pre_metadata.free();
        assert(ggml_gallocr_get_buffer_size(pre.sg.alloc, 0) == estimate.hc_pre.arena_bytes);
        assert(size_t(ggml_graph_n_nodes(pre.sg.gf)) == estimate.hc_pre.graph_nodes);
        pre.free();
        DeepSeek4PrefillHcPostGraph post;
        assert(build_prefill_hc_post_graph(post, backend, w, tokens, false, nullptr,
            estimate.hc_post_borrowed ? residual : nullptr));
        assert(bool(post.borrowed_buffer) == estimate.hc_post_borrowed);
        DeepSeek4PrefillHcPostGraph post_metadata;
        post_metadata.sg.ctx = quality_ggml_init({ds4_prefill_hc_post_metadata, nullptr, true});
        assert(post_metadata.sg.ctx);
        ds4_define_prefill_hc_post_inputs(post_metadata, w, tokens, false);
        ds4_define_prefill_hc_post_output(post_metadata, w, post_metadata.block_out,
            estimate.hc_post_inplace);
        ds41_fixture::same_topology(post.sg.gf, post_metadata.sg.gf);
        post_metadata.free();
        assert(ggml_gallocr_get_buffer_size(post.sg.alloc, 0) == estimate.hc_post.arena_bytes);
        assert(size_t(ggml_graph_n_nodes(post.sg.gf)) == estimate.hc_post.graph_nodes);
        DeepSeek4CachedDecodeFfnGraph ffn;
        assert(build_cached_decode_ffn_graph(ffn, backend, w, w.layers[0], 0,
            tokens, false, nullptr, w.layers[0].adaptive_expert_usage));
        DeepSeek4CachedDecodeFfnGraph ffn_metadata;
        assert(ds4_define_prefill_ffn(ffn_metadata, w, w.layers[0], 0, tokens, false,
            w.layers[0].adaptive_expert_usage));
        ds41_fixture::same_topology(ffn.sg.gf, ffn_metadata.sg.gf);
        ffn_metadata.free();
        assert(ggml_gallocr_get_buffer_size(ffn.sg.alloc, 0) == estimate.ffn.arena_bytes);
        assert(size_t(ggml_graph_n_nodes(ffn.sg.gf)) == estimate.ffn.graph_nodes);
        ffn.free();
        if (engram) {
            const size_t metadata = deepseek4_engram_apply_metadata_bytes();
            auto *ectx = quality_ggml_init({metadata, nullptr, true});
            assert(ectx);
            auto e = deepseek4_define_engram_apply_graph(ectx, w.layers[0], w.n_embd,
                w.n_hc, w.rms_eps, residual, 0, tokens);
            assert(e.graph);
            auto *ea = ggml_gallocr_new(buffer_type);
            size_t engram_bytes = 0;
            ggml_gallocr_reserve_n_size(ea, e.graph, nullptr, nullptr, &engram_bytes);
            assert(engram_bytes == estimate.engram.arena_bytes);
            assert(ggml_gallocr_reserve(ea, e.graph));
            assert(ggml_gallocr_alloc_graph(ea, e.graph));
            ggml_gallocr_free(ea);
            quality_ggml_free(ectx);
        }
        post.free();
        ggml_backend_buffer_free(selections);
        ggml_backend_buffer_free(kv);
        ggml_backend_buffer_free(weights);
        quality_ggml_free(external_ctx);
        quality_ggml_free(ctx);
    }
    std::printf("PASS prefill %s ratio=%d position=%d rows=%d Engram=%d physical=%d arena=%zu staging=%zu\n",
        hip_backend ? "HIP" : "CPU", ratio, position, tokens, engram, physical_oracle,
        estimate.attention.arena_bytes,
        estimate.attention.host_input_bytes);
    free_deepseek4_cache(cache);
    ggml_free(w.ctx);
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setenv("LUCE_DS41_MONOLITHIC_PREFILL_FLASH", "1", 1);
    setenv("LUCE_DS41_PREFILL_SHARED_ARENA", "1", 1);
    setenv("LUCE_DS41_HC_PRE_BORROW_INPUT", "1", 1);
    setenv("LUCE_DS41_HC_POST_BORROW_BOUNDARY", "1", 1);
    setenv("LUCE_DS41_HC_POST_INPLACE", "1", 1);
    const bool hip = std::getenv("DS41_PREFILL_SIZING_HIP") != nullptr;
    auto *backend = hip ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init();
    if (!backend && hip) return 77;
    assert(backend);
    if(std::getenv("DS41_PREFILL_ENVELOPE_TOPOLOGY_ONLY")) {
        assert(hip);check_vision_envelope_text_scratch(backend);
        ggml_backend_free(backend);return 0;
    }
    for (int ratio : {1, 2, 128}) {
        check_case(backend, ratio, 0, 6, false, true);
        check_case(backend, ratio, 127, 129, true, true);
        check_case(backend, ratio, 8191, 8192, false, hip && ratio == 128);
    }
    ggml_backend_free(backend);
}
