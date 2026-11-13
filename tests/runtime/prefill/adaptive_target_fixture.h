#pragma once
// Shared actual registry, admitted provider and activation-journal test domain.
#include "deepseek4/deepseek4_dspark.h"
#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/adaptive_mixed_registry.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "common/pinned_mtp_rollback.h"
#include <array>
#include <cassert>
#include <map>
#include <set>
namespace ds41_fixture {
using namespace luce::common;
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
    std::array<ggml_tensor *, 2> previous_usage{},previous_profiles{},previous_formats{};
    std::set<uint64_t> observed_samples;
    std::map<std::tuple<uint64_t, uint64_t, int>, std::vector<uint8_t>> reference_samples;
    bool recording_reference = false;

    AdaptiveFixture(ggml_backend_t b, DeepSeek4Weights &w, const std::vector<uint64_t> &pointers, size_t opaque_bytes = 256u << 20, size_t capacity = size_t(4) << 30, size_t replay_bytes = 0)
        : backend(b), weights(w) {
        registry = luce::deepseek4::AdaptiveMixedRegistry::create_pinned(
            5120, 2304, 6, 1u << 20,
            [](int, int, auto &) -> std::shared_ptr<PinnedExpertStorage> { return {}; }, 0, false,
            false);
        const auto pool = registry->owner_metadata_pool();
        bank = MandatoryWorkspaceBank::create_pinned(pool, capacity);
        provider = std::make_shared<MandatoryWorkspaceCudaProvider>(bank, opaque_bytes, pool, replay_bytes);
        assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
        bank->set_coverage(MandatoryWorkspaceBank::Required); // Synthetic test domain only.
        context = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
        journal = ggml_new_tensor_1d(context, GGML_TYPE_I64, 2 * stride);
        std::array<ggml_tensor *, 2> layers;
        for (int layer = 0; layer < 2; ++layer)
            layers[layer] = ggml_view_1d(context, journal, stride, layer * stride * 8);
        for(int layer=0;layer<2;++layer) {
            auto &l=weights.layers[layer];
            previous_profiles[layer]=l.adaptive_profile_pointers;
            previous_formats[layer]=l.adaptive_profile_formats;
            l.adaptive_profile_pointers=ggml_new_tensor_2d(context,GGML_TYPE_I64,18,6);
            l.adaptive_profile_formats=ggml_new_tensor_1d(context,GGML_TYPE_I8,18);
        }
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        assert(buffer);
        ggml_backend_buffer_clear(buffer, 0);
        for (int layer = 0; layer < 2; ++layer) {
            auto &l = weights.layers[layer];
            previous_usage[layer] = l.adaptive_expert_usage;
            l.adaptive_expert_usage = layers[layer];
            registry->bind_layer(layer, l.adaptive_expert_pointers->data,
                                 l.adaptive_expert_formats->data, pointers,
                                 l.adaptive_profile_pointers->data,l.adaptive_profile_formats->data);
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
        for (int layer = 0; layer < 2; ++layer) {
            weights.layers[layer].adaptive_expert_usage = previous_usage[layer];
            weights.layers[layer].adaptive_profile_pointers=previous_profiles[layer];
            weights.layers[layer].adaptive_profile_formats=previous_formats[layer];
        }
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
} // namespace ds41_fixture
