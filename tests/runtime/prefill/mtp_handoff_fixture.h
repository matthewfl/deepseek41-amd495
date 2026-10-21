#pragma once
#include "deepseek4/deepseek4_dspark.h"
#include "deepseek4/dspark_request_progress.h"

// Reuses the existing random two-layer numerical model. The reference invokes
// the canonical target directly; the handoff invokes the real DSpark q1 helper.
static void check_mtp_handoff(DeepSeek4Weights & w, ggml_backend_t backend,
                              const DeepSeek4Cache & source, ggml_tensor * journal) {
    auto runtime = w.adaptive_runtime;
    need(bool(runtime), "handoff registry");
    runtime->begin_sample_request(0x49541, uint64_t(source.cur_pos));
    const std::vector<int> capture_layers{0, 1};
    const int feature_rows = int(capture_layers.size()) * w.n_embd;
    DeepSeek4Snapshot snapshot;
    need(deepseek4_snapshot_save(source, backend, snapshot), "handoff seed snapshot");
    DeepSeek4Cache reference, actual;
    need(create_deepseek4_cache(backend, w, 128, reference), "handoff reference cache");
    need(create_deepseek4_cache(backend, w, 128, actual), "handoff actual cache");
    reference.prefill_mode = actual.prefill_mode = PrefillAttentionMode::Dense;
    need(deepseek4_snapshot_restore(snapshot, reference), "handoff reference restore");
    need(deepseek4_snapshot_restore(snapshot, actual), "handoff actual restore");
    free_deepseek4_snapshot(snapshot);

    auto retained_state = [&](const DeepSeek4Cache & cache) {
        std::vector<std::vector<uint8_t>> state;
        auto tensor = [&](ggml_tensor * value, size_t rows = SIZE_MAX) {
            const size_t bytes = value ? (rows == SIZE_MAX ? ggml_nbytes(value) : rows * value->nb[1]) : 0;
            state.emplace_back(bytes);
            if (bytes) ggml_backend_tensor_get(value, state.back().data(), 0, bytes);
        };
        tensor(cache.hc_state);
        for (const auto & layer : cache.layers) {
            tensor(layer.raw_kv, std::min<int64_t>(cache.cur_pos, layer.raw_kv->ne[1]));
            tensor(layer.comp_kv, layer.n_comp);
            tensor(layer.index_comp_kv, layer.n_index_comp);
            tensor(layer.attn_compressor.state_kv);
            tensor(layer.attn_compressor.state_score);
            tensor(layer.indexer_compressor.state_kv);
            tensor(layer.indexer_compressor.state_score);
            state.emplace_back(sizeof(layer.n_comp) + sizeof(layer.n_index_comp));
            std::memcpy(state.back().data(), &layer.n_comp, sizeof(layer.n_comp));
            std::memcpy(state.back().data() + sizeof(layer.n_comp), &layer.n_index_comp, sizeof(layer.n_index_comp));
        }
        state.emplace_back(sizeof(cache.engram_tokens.token) + sizeof(cache.engram_tokens.pos));
        std::memcpy(state.back().data(), cache.engram_tokens.token, sizeof(cache.engram_tokens.token));
        std::memcpy(state.back().data() + sizeof(cache.engram_tokens.token), cache.engram_tokens.pos, sizeof(cache.engram_tokens.pos));
        return state;
    };
    auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
    const size_t journal_bytes = runtime->owner_freeze_journal_bytes();
    auto ticket = ggml_backend_cuda_reserve_workspace(backend, journal_bytes, ggml_cuda_workspace_kind::HostGraphBuffer);
    auto backup = PinnedGraphMetadata::create(runtime->owner_metadata_pool(), journal_bytes, std::move(ticket));
    std::vector<float> initial_features(size_t(feature_rows), .125f);

    // Consecutive positions exercise both sides of this model's ratio-2 pool
    // boundary. The second case deliberately declines learning publication;
    // valid numerical state must remain usable while observations roll back.
    for (int step = 0; step < 2; ++step) {
        const int position = actual.cur_pos;
        const int32_t token = 17 + step;
        std::vector<float> embedding(w.n_embd);
        need(w.embedder.embed(&token, 1, embedding.data()), "handoff embedding");
        std::vector<float> canonical_logits, canonical_features, hc;
        Ds4VerifyHooks hooks;
        hooks.capture_layer_ids = &capture_layers;
        hooks.capture_out = &canonical_features;
        need(deepseek4_step_layer_range(backend, 0, w, reference, hc,
            embedding.data(), 1, position, 0, w.n_layer, &canonical_logits,
            &token, nullptr, true, &hooks), "handoff canonical q1");
        need(canonical_features.size() == size_t(feature_rows), "handoff exactly one canonical feature column");

        DSparkRequestProgress progress(position, token, 0, 5, 2, false);
        progress.seed_features(initial_features.data(), 1, feature_rows, 2);
        DSparkEndState end_state;
        bool journal_committed = false;
        std::vector<uint8_t> journal_before(ggml_nbytes(journal));
        const auto status = progress.finish_pending(w.n_vocab, end_state,
            [&](int pending, int base, auto & logits, auto & features) {
                need(pending == token && base == position, "handoff pending boundary");
                runtime->before_graph(stream, false, base);
                need(hipStreamSynchronize(stream) == hipSuccess, "handoff journal boundary sync");
                ggml_backend_tensor_get(journal, journal_before.data(), 0, journal_before.size());
                auto transaction = runtime->begin_speculation_transaction(stream,
                    backup, backup->data(), journal_bytes);
                std::vector<int32_t> argmax;
                if (!deepseek4_dspark_verify_forward(backend, 0, w, actual,
                    capture_layers, embedding.data(), &token, 1, base,
                    argmax, &logits, features, nullptr, true)) return false;
                need(actual.cur_pos == base + 1, "handoff consumed q1 cache position");
                journal_committed = runtime->commit_owner_freeze_journal(stream, step == 0 ? 1 : 2);
                return true;
            }, [] { return false; });
        need(status == DSparkEndStateStatus::ready && end_state.ready(), "handoff ready");
        need(journal_committed == (step == 0), "handoff journal accepts only actual row count");
        if (step == 1) {
            std::vector<uint8_t> journal_after(journal_before.size());
            need(hipStreamSynchronize(stream) == hipSuccess, "handoff discarded journal sync");
            ggml_backend_tensor_get(journal, journal_after.data(), 0, journal_after.size());
            need(journal_after == journal_before, "handoff incomplete learning journal restored exactly");
        }
        need(end_state.position == actual.cur_pos && reference.cur_pos == actual.cur_pos, "handoff positions exact");
        need(end_state.logits == canonical_logits, "handoff logits match canonical q1 exactly");
        need(end_state.feature_tail.size() == size_t(feature_rows) * 2, "handoff bounded feature tail shape");
        need(std::equal(canonical_features.begin(), canonical_features.end(),
            end_state.feature_tail.begin() + feature_rows), "handoff last feature column exact");
        need(retained_state(reference) == retained_state(actual), "handoff retained KV HC compressors counters Engram exact");
        need(progress.generated == 0 && progress.steps == 0 && progress.offered == 0,
             "handoff emits no output and invents no proposal");
        for (float value : end_state.logits) need(std::isfinite(value), "handoff finite logits");
        initial_features.assign(canonical_features.begin(), canonical_features.end());
        std::printf("PASS real DSpark final-q1 handoff position=%d logits=%zu feature_rows=%d journal_committed=%d\n",
                    end_state.position, end_state.logits.size(), feature_rows, int(journal_committed));
    }
    ggml_backend_synchronize(backend);
    backup.reset();
    free_deepseek4_cache(reference);
    free_deepseek4_cache(actual);
}
