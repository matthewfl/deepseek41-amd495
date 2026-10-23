#pragma once
#include <chrono>

namespace {
// Check every byte of another slot's compressed/index pages without retaining
// a full-context host snapshot. The synthetic seed is identically zero.
void check_zero_pages(const DeepSeek4PagedCache & cache, const std::vector<int32_t> & blocks) {
    for (const auto & layer : cache.layers) {
        if (!layer.ratio) continue;
        for (auto * plane : {layer.comp_kv, layer.index_comp_kv}) {
            if (!plane) continue;
            const size_t bytes = size_t(128 / layer.ratio) * plane->nb[1];
            std::vector<unsigned char> page(bytes);
            for (int32_t block : blocks) {
                if (block < 0) continue;
                ggml_backend_tensor_get(plane, page.data(), size_t(block) * bytes, bytes);
                for (auto byte : page) assert(byte == 0);
            }
        }
    }
}
void check_long_adapter(ggml_backend_t backend, DeepSeek4Weights & weights,
                        ds41_fixture::AdaptiveFixture & adaptive, int retained, bool cancel, int width = 3) {
    constexpr int initial_position = 65535, context = initial_position + 16;
    constexpr int stride = (context + 127) / 128;
    DeepSeek4PagedCache cache;
    assert(create_deepseek4_paged_cache(backend, weights, 2, context, 2 * stride, cache));
    auto manager = std::make_unique<SeqSlotManager>(*cache.pool, context);
    SamplerCfg sampler;
    sampler.temp = 0;
    // Only host position/page accounting is advanced. No prompt tokens are
    // forwarded: zero persistent KV and bounded zero compressor state are the
    // deliberately synthetic input to the component under test.
    std::vector<int32_t> prompt(initial_position, 0);
    auto admit = [&](uint64_t request) {
        const auto admission = manager->admit(request, prompt, sampler);
        assert(admission.status == SeqEngine::AdmitResult::Status::admitted);
        assert(manager->append_prefill(admission.slot, initial_position).ok);
        manager->commit_prefill(admission.slot);
        return admission.slot;
    };
    const int slot = admit(69), reference_slot = admit(102);
    const int32_t tokens[]{4, 5, 6, 4, 5};
    auto reference_lease = manager->reserve_target_round(reference_slot, tokens, width);
    assert(reference_lease);
    const auto & reference_blocks = reference_lease.block_table();
    const size_t rollback_bytes = deepseek4_paged_mtp_rollback_bytes(cache, 5);
    auto allocate = [&](size_t bytes) {
        auto ticket = ggml_backend_cuda_reserve_workspace(
            backend, bytes, ggml_cuda_workspace_kind::HostGraphBuffer);
        return PinnedGraphMetadata::create(adaptive.registry->owner_metadata_pool(), bytes,
                                           std::move(ticket));
    };
    auto reference_storage = allocate(rollback_bytes);
    DeepSeek4PagedMtpRollback reference_rollback;
    reference_rollback.save(cache, reference_slot, initial_position, width,
        reference_blocks.data(), reference_blocks.size(), reference_storage->data(),
        reference_storage->size());
    std::vector<unsigned char> other_state(deepseek4_paged_prefix_state_bytes(cache));
    deepseek4_paged_prefix_save(cache, reference_slot, other_state.data(), other_state.size());
    auto journal = [&] {
        std::vector<uint64_t> result(2 * adaptive.stride);
        ggml_backend_tensor_get(adaptive.journal, result.data(), 0, result.size() * 8);
        return result;
    };
    const auto before = journal();
    auto scratch = allocate(DeepSeek4PagedTargetRound::scratch_bytes(weights, cache, 2));
    ds41_sample_row rows[5]{};
    for (int i = 0; i < width; ++i)
        rows[i] = {69, uint64_t(initial_position + i), manager->slot(slot).handle.generation, 1};
    std::vector<float> actual_logits, actual_features, retained_logits;
    bool poisoned = false;
    double verify_ms = 0, commit_ms = 0;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    {
        DeepSeek4PagedTargetRound round(backend, 0, weights, cache, *manager, slot,
            {0, 1}, scratch, [&] { poisoned = true; });
        auto started = now();
        assert(round.verify(tokens, width, reinterpret_cast<const uint64_t *>(rows)));
        verify_ms = std::chrono::duration<double, std::milli>(now() - started).count();
        {
            auto *runtime = static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
            assert(runtime);
            int combined = 0;
            for (const auto &graph : runtime->model.fused_verify_graph_cache.slots) {
                if (!graph.sg.gf) continue;
                for (int n = 0; n < ggml_graph_n_nodes(graph.sg.gf); ++n) {
                    auto *op = ggml_graph_node(graph.sg.gf, n);
                    if (std::strcmp(op->name, "ds41_consecutive_mapped_attention") != 0) continue;
                    assert(op->op == GGML_OP_FLASH_ATTN_EXT && op->src[0]->ne[1] == width);
                    assert(op->src[1]->ne[1] == weights.n_swa + width - 1 && op->src[9]);
                    ++combined;
                }
            }
            const bool enabled = width >= 2 && width <= 3 && ds4_env_flag("GGML_CUDA_MLA_STREAM_TOPK") &&
                ds4_env_flag("GGML_CUDA_MLA_STREAM_WMMA");
            assert(enabled ? combined > 0 : combined == 0);
        }

        actual_logits.assign(round.logits(), round.logits() + width * weights.n_vocab);
        actual_features.assign(round.verification_features(),
                                round.verification_features() + width * 2 * weights.n_embd);
        assert(manager->slot(slot).cur_pos == initial_position);
        started = now();
        if (cancel) assert(round.cancel());
        else assert(round.commit(retained));
        commit_ms = std::chrono::duration<double, std::milli>(now() - started).count();
        if (!cancel)
            retained_logits.assign(round.logits(), round.logits() + retained * weights.n_vocab);
    }
    const int committed = cancel ? 0 : retained;
    assert(!poisoned && manager->slot(slot).cur_pos == initial_position + committed);
    const auto after = journal();
    for (int layer = 0; layer < 2; ++layer) {
        uint64_t added = 0;
        for (int expert = 0; expert < 6; ++expert)
            added += after[size_t(layer) * adaptive.stride + expert] -
                     before[size_t(layer) * adaptive.stride + expert];
        assert(added == uint64_t(committed * 6));
        const auto * old = reinterpret_cast<const ds41_sample_tail *>(
            before.data() + size_t(layer) * adaptive.stride + 12);
        const auto * tail = reinterpret_cast<const ds41_sample_tail *>(
            after.data() + size_t(layer) * adaptive.stride + 12);
        for (const auto & record : tail->records)
            if (record.sequence > old->counter && record.request_hash == 69)
                assert(record.position >= initial_position &&
                       record.position < uint64_t(initial_position + committed));
    }
    std::vector<unsigned char> other_after(other_state.size());
    deepseek4_paged_prefix_save(cache, reference_slot, other_after.data(), other_after.size());
    assert(other_after == other_state);
    check_zero_pages(cache, reference_blocks);

    std::vector<float> reference_logits, reference_features;
    auto q1 = [&](int offset, bool capture) {
        std::vector<float> embedding(weights.n_embd), unused;
        assert(weights.embedder.embed(tokens + offset, 1, embedding.data()));
        const int32_t id = reference_slot;
        const int64_t position = initial_position + offset;
        const uint8_t want = 1;
        std::vector<int32_t> argmax;
        const ds41_sample_row control{102, uint64_t(position),
                                      manager->slot(reference_slot).handle.generation, 1};
        std::vector<int> layers{0, 1};
        float * output = static_cast<float *>(scratch->data());
        float * features = output + weights.n_vocab;
        assert(deepseek4_paged_gathered_step(backend, 0, weights, cache, embedding.data(),
            tokens + offset, &position, &id, 1, reference_blocks.data(), stride, false,
            &want, unused, argmax, nullptr, nullptr, nullptr,
            reinterpret_cast<const uint64_t *>(&control), output, weights.n_vocab,
            capture ? &layers : nullptr, capture ? features : nullptr,
            capture ? size_t(2) * weights.n_embd : 0));
        if (capture) {
            reference_logits.insert(reference_logits.end(), output, output + weights.n_vocab);
            reference_features.insert(reference_features.end(), features, features + 2 * weights.n_embd);
        }
        return std::vector<float>(output, output + weights.n_vocab);
    };
    const bool buckets = ds4_env_flag("LUCE_DS41_PAGED_MAP_BUCKETS");
    if (buckets) setenv("LUCE_DS41_PAGED_MAP_BUCKETS", "0", 1);
    for (int i = 0; i < width; ++i) q1(i, true);
    compare(actual_logits, reference_logits, "64K target qN vs independent q1 logits");
    compare(actual_features, reference_features, "64K target qN vs independent q1 features");
    reference_rollback.restore(cache);
    std::vector<float> replayed;
    for (int i = 0; i < committed; ++i) {
        auto one = q1(i, false);
        replayed.insert(replayed.end(), one.begin(), one.end());
    }
    if (!cancel) compare(retained_logits, replayed, "64K accepted replay logits");
    assert(reference_lease.commit(committed));
    auto continue_one = [&](int id, uint64_t request) {
        const int32_t token = 7;
        const ds41_sample_row row{request, uint64_t(manager->slot(id).cur_pos),
                                  manager->slot(id).handle.generation, 1};
        DeepSeek4PagedTargetRound next(backend, 0, weights, cache, *manager, id,
            {0, 1}, scratch, [&] { poisoned = true; });
        assert(next.verify(&token, 1, reinterpret_cast<const uint64_t *>(&row)));
        assert(next.commit(1));
        return std::vector<float>(next.logits(), next.logits() + weights.n_vocab);
    };
    if (buckets) setenv("LUCE_DS41_PAGED_MAP_BUCKETS", "1", 1);
    const auto continuation = continue_one(slot, 69);
    if (buckets) setenv("LUCE_DS41_PAGED_MAP_BUCKETS", "0", 1);
    const auto reference_continuation = continue_one(reference_slot, 102);
    if (buckets) setenv("LUCE_DS41_PAGED_MAP_BUCKETS", "1", 1);
    compare(continuation, reference_continuation, "64K continuation after decision");
    if (buckets) {
        const auto bucket_graphs = [&] {
            size_t count = 0;
            auto *runtime = static_cast<Ds4PagedGatheredRuntime *>(cache.gathered_runtime);
            for (const auto &graph : runtime->model.fused_verify_graph_cache.slots)
                if (graph.built() && graph.shape_key.size() > 7 &&
                    graph.shape_key[1] == 1 && graph.shape_key[5] == 1 &&
                    graph.shape_key[7] == slot) ++count;
            return count;
        };
        size_t before_reuse = 0;
        for (int iteration = 0; iteration < 8; ++iteration) {
            setenv("LUCE_DS41_PAGED_MAP_BUCKETS", "1", 1);
            const auto candidate = continue_one(slot, 69);
            setenv("LUCE_DS41_PAGED_MAP_BUCKETS", "0", 1);
            const auto reference = continue_one(reference_slot, 102);
            compare(candidate, reference, "64K reused bucket continuation");
            if (iteration == 3) before_reuse = bucket_graphs();
        }
        setenv("LUCE_DS41_PAGED_MAP_BUCKETS", "1", 1);
        // Warm both ratio2 compressor parities after crossing both bucket
        // boundary, then four rounds must reuse exactly those graph templates.
        assert(bucket_graphs() == before_reuse);
    }
    assert(!poisoned);
    std::fprintf(stderr,
        "PASS synthetic64K position%d q%d ratios%u/%u retained%d cancel%d verify_ms%.3f commit_ms%.3f "
        "cache_bytes%zu scratch_bytes%zu rollback_bytes%zu (component only, no prompt prefill)\n",
        initial_position, width, weights.compress_ratios[0], weights.compress_ratios[1], retained, cancel, verify_ms, commit_ms,
        ggml_backend_buffer_get_size(cache.buf), scratch->size(), rollback_bytes);
    reference_rollback.clear();
    reference_storage.reset();
    scratch.reset();
    manager.reset();
    free_deepseek4_paged_cache(cache);
}
} // namespace
