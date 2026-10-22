#include "deepseek4_vocab.h"
#include "deepseek4_internal.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace luce::common {
struct DeepSeek4BinaryVocab {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * packed = nullptr;
    ~DeepSeek4BinaryVocab() { if (buffer) ggml_backend_buffer_free(buffer); if (ctx) ggml_free(ctx); }
};

ggml_tensor * deepseek4_binary_vocab_tensor(const DeepSeek4Weights & w) {
    return w.binary_vocab ? w.binary_vocab->packed : nullptr;
}

size_t deepseek4_binary_vocab_reserve(const ggml_tensor * head, ggml_backend * backend) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    const char *mode=std::getenv("LUCE_DS41_VOCAB");
    if ((mode && std::strcmp(mode,"exact")==0) || !head || !backend ||
        !ggml_backend_is_cuda(backend) || head->type!=GGML_TYPE_BF16 ||
        head->ne[0]!=5120 || !ggml_is_contiguous(head)) return 0;
    const size_t bytes=size_t(head->ne[1])*161*sizeof(uint32_t);
    return (bytes+4095)&~size_t(4095);
#else
    (void) head; (void) backend;
    return 0;
#endif
}

size_t deepseek4_binary_vocab_reserve(const DeepSeek4Weights & w) {
    return deepseek4_binary_vocab_reserve(w.output, w.backend);
}

bool deepseek4_init_binary_vocab(DeepSeek4Weights & w) {
    const char * mode = std::getenv("LUCE_DS41_VOCAB");
    if (mode && std::strcmp(mode, "exact") == 0) {
        std::fprintf(stderr, "[ds41-vocab] mode=exact packed_bytes=0\n");
        return true;
    }
    if (mode && std::strcmp(mode, "binary") != 0) {
        std::fprintf(stderr, "[ds41-vocab] invalid LUCE_DS41_VOCAB=%s (expected binary or exact)\n", mode);
        return false;
    }
    const size_t reservation=deepseek4_binary_vocab_reserve(w);
    if (!reservation) {
        std::fprintf(stderr, "[ds41-vocab] unsupported head/backend; preserving exact lookup\n");
        return true;
    }
    auto owner = std::make_shared<DeepSeek4BinaryVocab>();
    owner->ctx = ggml_init({ggml_tensor_overhead()*4 + ggml_graph_overhead_custom(8, false), nullptr, true});
    if (!owner->ctx) return false;
    owner->packed = ggml_ds41_vocab_pack(owner->ctx, w.output);
    ggml_set_name(owner->packed, "ds41.vocab.binary");
    ggml_set_output(owner->packed);
    auto * graph = ggml_new_graph_custom(owner->ctx, 8, false);
    ggml_build_forward_expand(graph, owner->packed);
    owner->buffer = ggml_backend_alloc_ctx_tensors(owner->ctx, w.backend);
    if (!owner->buffer || ggml_backend_buffer_get_size(owner->buffer)>reservation) return false;
    if (ggml_backend_graph_compute(w.backend, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_synchronize(w.backend);
    // Freeze startup output as a leaf weight: inference must never repack it.
    owner->packed->op = GGML_OP_NONE;
    owner->packed->src[0] = nullptr;
    // This is immutable model storage, not disposable per-request scratch.
    ggml_backend_buffer_set_usage(owner->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::fprintf(stderr, "[ds41-vocab] mode=binary candidates=%d packed_bytes=%zu "
        "greedy_only=1 exact_sampling=1 exact_draft_markov=1\n",
        DS41_BINARY_VOCAB_CANDIDATES, ggml_backend_buffer_get_size(owner->buffer));
    w.binary_vocab = std::move(owner);
    return true;
}

void deepseek4_record_vocab_lookup(bool approximate, unsigned lanes) {
    static std::atomic<uint64_t> binary{0}, exact{0};
    auto & counter = approximate ? binary : exact;
    const auto total = counter.fetch_add(lanes, std::memory_order_relaxed) + lanes;
    // Test-only per-forward evidence; normal serving keeps bounded log volume.
    static const bool audit=[] { const char *v=std::getenv("LUCE_DS41_VOCAB_AUDIT"); return v && std::strcmp(v,"1")==0; }();
    if (audit || total == lanes || total / 256 != (total-lanes) / 256)
        std::fprintf(stderr, "[ds41-vocab] %s_lanes=%llu\n", approximate ? "binary" : "exact",
            static_cast<unsigned long long>(total));
}

} // namespace luce::common
