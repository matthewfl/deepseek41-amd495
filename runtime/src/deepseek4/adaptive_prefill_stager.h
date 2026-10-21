#pragma once
#include "deepseek4_internal.h"
#include "adaptive_prefill_storage.h"
namespace luce::common {
// ONE owner-thread prefill executor. A successful step runs exactly one layer
// of one bounded chunk, then fences before yielding to admitted decoders.
class AdaptivePrefillStager {
  public:
    enum class Progress { Yielded, Checkpoint, Complete, Failed };
    static std::shared_ptr<AdaptivePrefillStager>
    create(const std::shared_ptr<PinnedOwnerPool> &metadata,
           std::shared_ptr<MandatoryWorkspaceBank> bank, ggml_backend_t backend, int device,
           const DeepSeek4Weights &weights, int max_context);
    AdaptivePrefillStager(std::shared_ptr<PinnedOwnerPool>, std::shared_ptr<MandatoryWorkspaceBank>,
                          ggml_backend_t, int, const DeepSeek4Weights &, int);
    ~AdaptivePrefillStager();
    bool begin(uint64_t request_hash, const int32_t *tokens, int prefix, bool decoders,
               std::string &error,int checkpoint=0);
    Progress step(bool decoders, std::string &error);
    DeepSeek4Cache *completed_cache() noexcept { return complete_ ? &cache_ : nullptr; }
    DeepSeek4Cache *checkpoint_cache() noexcept { return checkpoint_ready_?&cache_:nullptr; }
    int completed_tokens() const noexcept { return position_; }
    void reset() noexcept;
    bool waiting_for_retired_payloads() const {
        return !permit_ && bank_->snapshot().stager_generation != 0;
    }

  private:
    bool start_chunk(bool decoders, std::string &error);
    void release_chunk() noexcept;
    void start_engram_read(int first_layer);
    struct EngramReadState;
    std::shared_ptr<EngramReadState> reader_;
    std::shared_ptr<DeepSeek4EngramReadScratch> engram_scratch_;
    int reader_layer_ = -1;
    std::shared_ptr<AdaptivePrefillPinnedStorage> engram_keys_;
    std::shared_ptr<PinnedOwnerPool> metadata_;
    std::shared_ptr<MandatoryWorkspaceBank> bank_;
    MandatoryWorkspaceBank::Ticket permit_;
    ggml_backend_t backend_;
    int device_;
    const DeepSeek4Weights &w_;
    int max_context_;
    DeepSeek4Cache cache_;
    bool cache_live_ = false, complete_ = false,checkpoint_ready_=false;
    int checkpoint_=0;
    bool causal_tail_ = false, kv_only_enabled_ = false;
    int decoder_cut_ = -1;
    float *hc_pre_ = nullptr, *hc_split_ = nullptr;
    uint64_t request_hash_ = 0;
    int prefix_ = 0, position_ = 0, rows_ = 0, layer_ = 0;
    std::shared_ptr<AdaptivePrefillPinnedStorage> tokens_, cpu_, tensor_meta_;
    ggml_context *ctx_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_tensor *residual_ = nullptr, *journal_ = nullptr, *epochs_ = nullptr, *ranges_ = nullptr, *status_ = nullptr;
    ggml_tensor *layer_journals_[128]{};
    float *embedding_ = nullptr;
    uint64_t *cpu_journal_ = nullptr, *cpu_epochs_ = nullptr, *cpu_ranges_ = nullptr;
    int *cpu_status_ = nullptr;
    size_t stride_ = 0;
    DeepSeek4LayerMajorBand band_;
    DeepSeek4EngramTokens engram_before_;
};
} // namespace luce::common
