// Image prefill contracts shared by the physical and descriptor-only paths.
#include "deepseek4_internal.h"
#include "deepseek4_image_spans.h"
#include "common/moe_hybrid_storage.h"
#include <algorithm>

namespace luce::common {
bool deepseek4_validate_image_batch(
        const DeepSeek4Weights & w, const DeepSeek4Cache & cache,
        const MoeHybridStorage * hybrid, const int32_t * tokens,
        int count, int position, vision::ImageSpanView spans,
        bool & has_images, std::string & error) {
    has_images = false;
    error.clear();
    if (!spans.size) return true;
    const auto fail = [&](const char * message) { error = message; return false; };
    if (count <= 0 || position < 0 || int64_t(position) + count > cache.max_ctx ||
        !vision::valid_image_spans(spans, uint64_t(std::max(0, cache.max_ctx))))
        return fail("invalid image batch bounds");
    const uint64_t end = uint64_t(position) + uint64_t(count);
    for (size_t i = 0; i < spans.size; ++i) {
        const auto & span = spans.data[i];
        if (span.block_begin >= end || span.block_end <= uint64_t(position)) continue;
        if (span.block_begin < uint64_t(position) || span.block_end > end)
            return fail("prefill batch would split an image block");
        has_images = true;
    }
    if (has_images && !tokens) return fail("image batch requires bound token IDs");
    if (tokens) {
        for (int i = 0; i < count; ++i) {
            const bool image_row = vision::image_block_at(spans, uint64_t(position) + uint64_t(i));
            const int32_t token = tokens[i];
            if (image_row ? (token < w.n_vocab || int64_t(token) >= int64_t(w.n_vocab) + 5)
                          : (token < 0 || token >= w.n_vocab))
                return fail("token IDs do not match image block positions");
        }
    }
    if (!has_images) return true;
    // Images run through a batched sparse prefill: the single-GPU layer-major
    // path, or the two-GPU path with both expert owners materialized on GPUs.
    if ((cache.prefill_mode != PrefillAttentionMode::Sparse &&
         !(cache.prefill_mode == PrefillAttentionMode::Dense && cache.layer_major_band &&
           cache.layer_major_band->tentative_layer_journal)) || count <= 4 ||
        count > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS ||
        w.layers.size() != size_t(w.n_layer) || cache.layers.size() != size_t(w.n_layer) ||
        w.compress_ratios.size() != size_t(w.n_layer))
        return fail("image batch requires batched sparse or admitted adaptive prefill");
    if ((hybrid || w.moe_hybrid) &&
        (!hybrid || !w.moe_hybrid || !hybrid->materialized_cold_experts ||
         hybrid->cold_backend_kind != MoeHybridColdBackend::Gpu || !hybrid->cold_backend ||
         hybrid->layers.size() != size_t(w.n_layer)))
        return fail("image batch requires both expert owners on GPUs");
    const auto valid_size = [&](size_t n) { return n == 0 || n == size_t(w.n_layer); };
    if (!valid_size(w.kv_source_flags.size()) || !valid_size(w.index_source_flags.size()) ||
        !valid_size(w.kv_src.size()) || !valid_size(w.idx_src.size()))
        return fail("image decoder has malformed source maps");
    for (int il = 0; il < w.n_layer; ++il) {
        const auto &layer = w.layers[size_t(il)];
        const auto &state = cache.layers[size_t(il)];
        const auto bias = layer.ffn_gate_bias_vl;
        const int ratio = int(w.compress_ratios[size_t(il)]);
        if (!bias || bias->type != GGML_TYPE_F32 || bias->ne[0] != w.n_expert ||
            ggml_nelements(bias) != w.n_expert || !state.raw_kv)
            return fail("image decoder is missing a validated router bias or attention state");
        if (!ratio) continue;
        const int source = deepseek4_kv_source_layer(w, il);
        if (source < 0 || source > il || source >= w.n_layer ||
            !deepseek4_is_kv_source(w, source) ||
            w.compress_ratios[size_t(source)] != w.compress_ratios[size_t(il)] ||
            (deepseek4_is_kv_source(w, il) && source != il))
            return fail("image decoder has an invalid compressed KV source");
        const auto &producer = w.layers[size_t(source)];
        const auto &owned = cache.layers[size_t(source)];
        if (!owned.comp_kv || !producer.attn_compressor_kv || !producer.attn_compressor_norm ||
            (ratio > 1 && (!producer.attn_compressor_gate ||
                !owned.attn_compressor.state_kv || !owned.attn_compressor.state_score)))
            return fail("image decoder has incomplete attention compressor state at its KV source");
        // Ratio 1 directly emits a latent; ratio 2 pools with attention state.
        // V4.1 index keys come from that latent, not a second rolling compressor.
        if (w.shared_index_topk) {
            const int index_source = deepseek4_index_source_layer(w, il);
            if (index_source < 0 || index_source > il || index_source >= w.n_layer ||
                !deepseek4_is_index_source(w, index_source) ||
                deepseek4_kv_source_layer(w, index_source) != source ||
                !deepseek4_is_index_source(w, source))
                return fail("image decoder has an invalid shared index source");
            const auto &indexer = w.layers[size_t(index_source)];
            if (!owned.index_comp_kv || !producer.indexer_k || !producer.indexer_k_norm ||
                !indexer.indexer_attn_q_b || !indexer.indexer_proj)
                return fail("image decoder has incomplete shared index keys or selection weights");
        } else if (deepseek4_is_index_source(w, il)) {
            if (!state.index_comp_kv || !layer.indexer_compressor_kv ||
                !layer.indexer_compressor_gate || !layer.indexer_compressor_norm ||
                !state.indexer_compressor.state_kv || !state.indexer_compressor.state_score ||
                !layer.indexer_attn_q_b || !layer.indexer_proj)
                return fail("image decoder has incomplete indexer compressor state");
        }
    }
    return true;
}

} // namespace luce::common
