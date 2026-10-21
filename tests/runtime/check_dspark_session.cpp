// Real synthetic DSpark execution: compatibility wrapper versus round session.
// No checkpoint, HTTP server, or production test switch is involved.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/deepseek4_dspark_spec.cpp"
#include "prefill/random_dspark_fixture.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "common/pinned_mtp_rollback.h"
#include <cassert>
#include <iostream>
#include <map>
#include <set>
using namespace luce::common;
namespace {
struct AdaptiveFixture {
    ggml_backend_t backend;
    DeepSeek4Weights &weights;
    std::shared_ptr<luce::deepseek4::AdaptiveMixedRegistry> registry;
    std::shared_ptr<MandatoryWorkspaceBank> bank;
    std::shared_ptr<MandatoryWorkspaceCudaProvider> provider;
    std::shared_ptr<PinnedGraphMetadata> journal_backup;
    std::shared_ptr<PinnedMtpRollback> arena = std::make_shared<PinnedMtpRollback>(1u << 20);
    ggml_context *context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor *journal = nullptr;
    size_t stride = 12 + sizeof(ds41_sample_tail) / 8;
    std::array<ggml_tensor *, 2> previous_usage{};
    std::set<uint64_t> observed_samples;
    std::map<std::tuple<uint64_t, uint64_t, int>, std::vector<uint8_t>> reference_samples;
    bool recording_reference = false;

    AdaptiveFixture(ggml_backend_t b, DeepSeek4Weights &w, const std::vector<uint64_t> &pointers)
        : backend(b), weights(w) {
        registry = luce::deepseek4::AdaptiveMixedRegistry::create_pinned(
            5120, 2304, 6, 1u << 20,
            [](int, int, auto &) -> std::shared_ptr<PinnedExpertStorage> { return {}; }, 0, false,
            false);
        const auto pool = registry->owner_metadata_pool();
        bank = MandatoryWorkspaceBank::create_pinned(pool, 4ull << 30);
        provider = std::make_shared<MandatoryWorkspaceCudaProvider>(bank, 256u << 20, pool);
        assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
        bank->set_coverage(MandatoryWorkspaceBank::Required); // Synthetic test domain only.
        context = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
        journal = ggml_new_tensor_1d(context, GGML_TYPE_I64, 2 * stride);
        std::array<ggml_tensor *, 2> layers;
        for (int layer = 0; layer < 2; ++layer)
            layers[layer] = ggml_view_1d(context, journal, stride, layer * stride * 8);
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        assert(buffer);
        ggml_backend_buffer_clear(buffer, 0);
        for (int layer = 0; layer < 2; ++layer) {
            auto &l = weights.layers[layer];
            previous_usage[layer] = l.adaptive_expert_usage;
            l.adaptive_expert_usage = layers[layer];
            registry->bind_layer(layer, l.adaptive_expert_pointers->data,
                                 l.adaptive_expert_formats->data, pointers);
        }
        registry->bind_journal(journal->data, 2, true);
        registry->initialize_paged_journal();
        registry->bind_mandatory_workspace(bank);
        registry->maintenance_state()->foreground = 1;
        weights.adaptive_runtime = registry;
        weights.admitted_workspace_capacity = bank->snapshot().capacity;
        const auto bytes = registry->owner_freeze_journal_bytes();
        auto ticket = ggml_backend_cuda_reserve_workspace(
            backend, bytes, ggml_cuda_workspace_kind::HostGraphBuffer);
        journal_backup = PinnedGraphMetadata::create(pool, bytes, std::move(ticket));
    }
    void attach(DSparkDrafter &draft) {
        draft.adaptive_journal_owner = journal_backup;
        draft.adaptive_journal_data = journal_backup->data();
        draft.adaptive_journal_bytes = journal_backup->size();
        draft.adaptive_short_rollback_allocator = [owner = arena](ggml_context *ctx) {
            return owner->allocate_context(ctx);
        };
    }
    void probe_arena() {
        auto *ctx = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
        ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 128);
        auto view = arena->allocate_context(ctx);
        assert(view); // Every yielded round must have retired its real arena lease.
        ggml_backend_buffer_free(view);
        ggml_free(ctx);
    }
    void check_identity(uint64_t request) {
        assert(registry->sample_request_identity()[0] == request);
        std::vector<uint64_t> copy(2 * stride);
        ggml_backend_tensor_get(journal, copy.data(), 0, copy.size() * sizeof(uint64_t));
        for (int layer = 0; layer < 2; ++layer) {
            const auto *tail =
                reinterpret_cast<const ds41_sample_tail *>(copy.data() + layer * stride + 12);
            assert(tail->magic == DS41_SAMPLE_MAGIC && tail->request_hash == request);
            for (const auto &sample : tail->records) {
                // Old ring slots remain physically present after a request
                // switch; use the request/sequence/position validity checks.
                // Serial q1 capture samples the first row, not hash-phased rows.
                if (!sample.sequence || sample.sequence > tail->counter ||
                    sample.request_hash != request || sample.position < tail->base_position)
                    continue;
                assert(sample.position >= 4 && sample.position < 16);
                observed_samples.insert(request);
                std::vector<uint8_t> values(sizeof(sample.values));
                std::memcpy(values.data(), sample.values, values.size());
                const auto key = std::make_tuple(request, sample.position, layer);
                if (recording_reference)
                    reference_samples[key] = std::move(values);
                else {
                    const auto saved = reference_samples.find(key);
                    assert(saved != reference_samples.end() && saved->second == values);
                }
            }
        }
    }
    ~AdaptiveFixture() {
        ggml_backend_synchronize(backend);
        registry->shutdown_maintenance();
        weights.adaptive_runtime.reset();
        registry.reset();
        journal_backup.reset();
        for (int layer = 0; layer < 2; ++layer)
            weights.layers[layer].adaptive_expert_usage = previous_usage[layer];
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        deepseek4_release_runtime_graphs(weights);
        weights.shared_hc_mirrors.reset();
        ggml_backend_cuda_trim_pool(backend);
        assert(ggml_backend_cuda_clear_workspace_provider(0, provider));
        provider->context_destroyed();
        assert(bank->snapshot().used == 0);
    }
};
struct Result {
    std::vector<int32_t> tokens;
    DSparkEndState end;
    std::vector<std::vector<uint8_t>> cache;
    std::vector<std::vector<float>> draft_outputs;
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
                              DeepSeek4Cache &cache, const DSparkDrafter &draft, int prefix = 0) {
    assert(create_deepseek4_cache(backend, weights, 64, cache));
    std::vector<float> features;
    for (int position = 0; position < 4; ++position) {
        const int32_t token = position + 1 + prefix;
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
std::vector<float> draft_output() {
    // This fixture includes the real graph implementation. Inspect its actual
    // completed output, not a second forward or a synthesized head result.
    const auto &cache = g_dspark_draft_cache;
    assert(cache.out && cache.confidence_out);
    std::vector<float> result(ggml_nelements(cache.out) + ggml_nelements(cache.confidence_out));
    ggml_backend_tensor_get(cache.out, result.data(), 0, ggml_nbytes(cache.out));
    ggml_backend_tensor_get(cache.confidence_out, result.data() + ggml_nelements(cache.out), 0,
                            ggml_nbytes(cache.confidence_out));
    return result;
}
Result run(ggml_backend_t backend, const DeepSeek4Weights &weights, const DSparkDrafter &draft,
           bool stepped, AdaptiveFixture *adaptive = nullptr, uint64_t request = 0,
           int prefix = 0) {
    DeepSeek4Cache cache;
    if (adaptive)
        adaptive->registry->begin_sample_request(request, 4);
    auto features = seed_cache(backend, weights, cache, draft, prefix);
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
            result.draft_outputs.push_back(draft_output());
            if (adaptive) {
                assert(session.can_yield());
                adaptive->probe_arena();
                adaptive->check_identity(request);
            }
        }
        assert(session.finish(&result.acceptance, &result.end));
    }
    ggml_backend_synchronize(backend);
    result.cache = cache_bytes(cache);
    result.position = cache.cur_pos;
    free_deepseek4_cache(cache);
    return result;
}
void compare(const Result &reference, const Result &actual) {
    assert(reference.tokens == actual.tokens && reference.tokens.size() == 8);
    assert(reference.position == actual.position && reference.cache == actual.cache);
    assert(reference.end.ready() && actual.end.ready());
    assert(reference.end.position == actual.end.position);
    assert(reference.end.logits == actual.end.logits);
    assert(reference.end.feature_tail == actual.end.feature_tail);
    assert(reference.acceptance == actual.acceptance);
    if (reference.draft_outputs != actual.draft_outputs) {
        for (size_t round = 0; round < reference.draft_outputs.size(); ++round) {
            const auto &gold = reference.draft_outputs[round];
            const auto &value = actual.draft_outputs.at(round);
            double error = 0, energy = 0;
            float maximum = 0;
            size_t changed = 0, first = SIZE_MAX;
            for (size_t i = 0; i < gold.size(); ++i) {
                const auto delta = value[i] - gold[i];
                error += double(delta) * delta;
                energy += double(gold[i]) * gold[i];
                maximum = std::max(maximum, std::abs(delta));
                if (value[i] != gold[i]) {
                    ++changed;
                    if (first == SIZE_MAX)
                        first = i;
                }
            }
            std::cerr << "draft round=" << round << " changed=" << changed << " first=" << first
                      << " NMSE=" << error / std::max(energy, 1e-30) << " max_abs=" << maximum
                      << '\n';
        }
    }
    assert(reference.draft_outputs == actual.draft_outputs);
}
void check_interleaved(ggml_backend_t backend, DeepSeek4Weights &weights, AdaptiveFixture &adaptive,
                       bool reject, bool incremental) {
    setenv("LUCE_DS4_DRAFT_CONTEXT_KV_CACHE", incremental ? "1" : "0", 1);
    DSparkDrafter draft;
    ds41_fixture::initialize_random_drafter(draft, weights, backend, reject);
    adaptive.attach(draft);
    adaptive.reference_samples.clear();
    adaptive.observed_samples.clear();
    adaptive.recording_reference = true;
    constexpr uint64_t request_a = 69, request_b = 102;
    const auto reference_a = run(backend, weights, draft, true, &adaptive, request_a, 0);
    adaptive.check_identity(request_a);
    const auto reference_b = run(backend, weights, draft, true, &adaptive, request_b, 8);
    adaptive.check_identity(request_b);
    const auto reference_identities = adaptive.observed_samples;
    if (!reject)
        assert(reference_identities.count(request_a) && reference_identities.count(request_b));
    adaptive.recording_reference = false;
    adaptive.observed_samples.clear();
    adaptive.probe_arena();
    DeepSeek4Cache cache_a, cache_b;
    adaptive.registry->begin_sample_request(request_a, 4);
    auto features_a = seed_cache(backend, weights, cache_a, draft, 0);
    adaptive.registry->begin_sample_request(request_b, 4);
    auto features_b = seed_cache(backend, weights, cache_b, draft, 8);
    assert(features_a != features_b);
    Result actual_a, actual_b;
    ThinkingBudget budget_a, budget_b;
    auto emit_a = [&](int32_t token) {
        actual_a.tokens.push_back(token);
        return true;
    };
    auto emit_b = [&](int32_t token) {
        actual_b.tokens.push_back(token);
        return true;
    };
    DSparkSerialSession a({backend,
                           0,
                           weights,
                           cache_a,
                           draft,
                           4,
                           0,
                           8,
                           budget_a,
                           emit_a,
                           nullptr,
                           nullptr,
                           nullptr,
                           nullptr,
                           {},
                           nullptr});
    DSparkSerialSession b({backend,
                           0,
                           weights,
                           cache_b,
                           draft,
                           4,
                           0,
                           8,
                           budget_b,
                           emit_b,
                           nullptr,
                           nullptr,
                           nullptr,
                           nullptr,
                           {},
                           nullptr});
    adaptive.registry->begin_sample_request(request_a, 4);
    assert(a.initialize(features_a.data(), 4));
    adaptive.registry->begin_sample_request(request_b, 4);
    assert(b.initialize(features_b.data(), 4));
    unsigned rounds = 0;
    std::weak_ptr<DSparkContextKvState> context_a, context_b;
    const auto declared_window = deepseek4_dspark_context_bytes(draft);
    while (a.can_step() || b.can_step()) {
        if (a.can_step()) {
            assert(a.step().ok && a.can_yield());
            actual_a.draft_outputs.push_back(draft_output());
            if (incremental) {
                const auto active = g_dspark_ctx_kv.active.lock();
                assert(active && active->win_buf &&
                       ggml_backend_buffer_get_size(active->win_buf) == declared_window);
                if (context_a.expired())
                    context_a = active;
                else
                    assert(context_a.lock() == active);
            }
            adaptive.probe_arena();
            adaptive.check_identity(request_a);
        }
        if (b.can_step()) {
            assert(b.step().ok && b.can_yield());
            actual_b.draft_outputs.push_back(draft_output());
            if (incremental) {
                const auto active = g_dspark_ctx_kv.active.lock();
                assert(active && active->win_buf &&
                       ggml_backend_buffer_get_size(active->win_buf) == declared_window);
                if (context_b.expired())
                    context_b = active;
                else
                    assert(context_b.lock() == active);
                assert(context_a.lock() != active && context_a.lock()->win_buf != active->win_buf);
                assert(adaptive.bank->snapshot().physical >= 2 * declared_window);
            }
            adaptive.probe_arena();
            adaptive.check_identity(request_b);
        }
        assert(++rounds <= 16);
    }
    assert(a.finish(&actual_a.acceptance, &actual_a.end));
    if (incremental)
        assert(context_a.expired() && !context_b.expired());
    adaptive.probe_arena();
    assert(b.finish(&actual_b.acceptance, &actual_b.end));
    if (incremental)
        assert(context_b.expired());
    adaptive.probe_arena();
    ggml_backend_synchronize(backend);
    actual_a.cache = cache_bytes(cache_a);
    actual_b.cache = cache_bytes(cache_b);
    actual_a.position = cache_a.cur_pos;
    actual_b.position = cache_b.cur_pos;
    compare(reference_a, actual_a);
    compare(reference_b, actual_b);
    assert(adaptive.observed_samples == reference_identities);
    assert(actual_a.end.feature_tail != actual_b.end.feature_tail);
    assert(reject ? actual_a.acceptance == 0 : actual_a.acceptance > 0);
    free_deepseek4_cache(cache_a);
    free_deepseek4_cache(cache_b);
    deepseek4_release_runtime_graphs(draft.core);
    free_deepseek4_dspark_drafter(draft);
    std::cout
        << "PASS interleaved real DSpark reject=" << reject << " incremental=" << incremental
        << " rounds=" << rounds
        << " request identities distinct, shared pinned arena reusable, isolated oracle exact\n";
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
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    unsetenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    setenv("LUCE_DS41_MONOLITHIC_PREFILL_FLASH", "1", 1);
    setenv("LUCE_DS41_VERIFY_GRAPH_DECODE", "1", 1);
    setenv("LUCE_DS4_FUSED_VERIFY", "1", 1);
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
    {
        deepseek4_release_runtime_graphs(weights);
        weights.shared_hc_mirrors.reset();
        ggml_backend_cuda_trim_pool(backend);
        AdaptiveFixture adaptive(backend, weights, pointers);
        for (bool incremental : {false, true})
            for (bool reject : {false, true})
                check_interleaved(backend, weights, adaptive, reject, incremental);
    }
    deepseek4_release_runtime_graphs(weights);
    weights.shared_hc_mirrors.reset();
    ggml_backend_buffer_free(weights.buf);
    ggml_free(weights.ctx);
    ggml_backend_free(backend);
}
