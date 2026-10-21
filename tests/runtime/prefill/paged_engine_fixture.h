#pragma once
#include "deepseek4/deepseek4_backend.h"
#include "random_dspark_fixture.h"

namespace ds41_fixture {
// The single friend seam constructs actual owned backend components. All
// request execution below uses DeepSeek4SeqEngine's production public API.
struct PagedEngineFixtureAccess {
    static luce::common::DeepSeek4Weights & weights(luce::common::DeepSeek4Backend & b) { return b.w_; }
    static luce::common::DeepSeek4PagedCache & cache(luce::common::DeepSeek4Backend & b) { return b.paged_cache_; }
    static void initialize(luce::common::DeepSeek4Backend & b, ggml_backend_t backend,
                            std::vector<uint64_t> & pointers) {
        b.backend_ = backend; // Owned by normal backend shutdown.
        initialize_random_target(b.w_, backend, 2, 0, pointers);
        b.w_.layers[1] = b.w_.layers[0];
        initialize_embeddings(b.w_);
        std::vector<unsigned char> zero(ggml_nbytes(b.w_.output));
        ggml_backend_tensor_set(b.w_.output, zero.data(), 0, zero.size());
    }
    static void bind_activity(luce::common::DeepSeek4Backend & b) {
        b.publish_foreground_handle();
    }
    static luce::common::DSparkDrafter & draft(luce::common::DeepSeek4Backend & b) { return *b.spec_drafter_; }
    static void install_draft(luce::common::DeepSeek4Backend & b, ggml_backend_t backend, bool reject) {
        b.spec_drafter_ = std::make_unique<luce::common::DSparkDrafter>();
        initialize_random_drafter(*b.spec_drafter_, b.w_, backend, reject);
        b.spec_enabled_ = true;
    }
    static void release_draft(luce::common::DeepSeek4Backend & b) {
        if (b.spec_drafter_) {
            luce::common::deepseek4_release_runtime_graphs(b.spec_drafter_->core);
            luce::common::free_deepseek4_dspark_drafter(*b.spec_drafter_);
            b.spec_drafter_.reset();
        }
        b.spec_enabled_ = false;
    }
};
} // namespace ds41_fixture
