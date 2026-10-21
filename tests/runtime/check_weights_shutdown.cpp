#include "common/mandatory_workspace_cuda_provider.h"
#include "common/pinned_graph_metadata.h"
#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/deepseek4_internal.h"
#include "ggml-cuda.h"

#include <cassert>
#include <cstring>
#include <iostream>
#include <numeric>
#include <unistd.h>

using namespace luce::common;

static void bind_engram(DeepSeek4Weights &weights, ggml_backend_t backend,
                        const std::shared_ptr<PinnedOwnerPool> &pool,
                        std::weak_ptr<PinnedGraphMetadata> &weak_payload,
                        std::weak_ptr<const DeepSeek4EngramRuntime> &weak_runtime) {
    weights.n_vocab = 128;
    auto &engram = weights.engram;
    engram.layer_ids = {1};
    engram.n_heads = 8;
    engram.key_len = 256;
    engram.max_ngram = 4;
    engram.pad_id = 0;
    engram.token_map.resize(weights.n_vocab);
    std::iota(engram.token_map.begin(), engram.token_map.end(), 0);
    engram.multipliers = {3, 5, 7, 9};
    engram.primes.assign(24, 11);
    engram.offsets.resize(24);
    for (int i = 0; i < 24; ++i) engram.offsets[i] = i * 11;
    engram.rows = {264};
    engram.tables = {{1, 0, 264, 264, 0}};
    char path[] = "/tmp/ds41-weights-shutdown-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0 && ftruncate(fd, 264 * 264) == 0);
    close(fd);
    auto runtime = std::make_shared<DeepSeek4EngramRuntime>();
    std::string error;
    assert(runtime->init(weights, path, &error));
    unlink(path);
    const size_t bytes = runtime->immutable_storage_bytes();
    auto ticket = ggml_backend_cuda_reserve_workspace(
        backend, bytes, ggml_cuda_workspace_kind::HostGraphBuffer);
    assert(ticket);
    auto payload = PinnedGraphMetadata::create(pool, bytes, std::move(ticket));
    runtime->bind_immutable_storage(payload, payload->data(), payload->size());
    weak_payload = payload;
    weak_runtime = runtime;
    weights.engram_runtime = std::move(runtime);
}

int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    // Repeat the real free_weights -> context free -> provider detach ordering.
    // The weights object deliberately remains alive after free_weights.
    for (int cycle = 0; cycle < 3; ++cycle) {
        auto backend = ggml_backend_cuda_init(0);
        assert(backend);
        auto pool = PinnedOwnerPool::create();
        auto bank = MandatoryWorkspaceBank::create_pinned(pool, 8u << 20);
        auto provider = pinned_shared_owner<MandatoryWorkspaceCudaProvider>(
            pool, bank, 1u << 20, pool);
        assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
        DeepSeek4Weights weights;
        std::weak_ptr<PinnedGraphMetadata> payload;
        std::weak_ptr<const DeepSeek4EngramRuntime> runtime;
        bind_engram(weights, backend, pool, payload, runtime);
        assert(!payload.expired() && !runtime.expired());
        assert(bank->snapshot().physical != 0);
        // A live real tracked owner must actually prevent provider detachment.
        assert(!ggml_backend_cuda_clear_workspace_provider(0, provider));
        free_deepseek4_weights(weights);
        assert(!weights.engram_runtime && payload.expired() && runtime.expired());
        assert(bank->snapshot().physical == 0);
        free_deepseek4_weights(weights); // Repeated cleanup is harmless.
        ggml_backend_free(backend);
        assert(ggml_backend_cuda_clear_workspace_provider(0, provider));
        provider->context_destroyed();
        assert(bank->snapshot().used == 0 && !bank->snapshot().poisoned);
    }
    std::cout << "PASS real weights Engram owner retires before context/provider detach, three cycles\n";
}
