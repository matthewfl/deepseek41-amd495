#pragma once
#include "deepseek4_dspark.h"
#include "deepseek4_dspark_target.h"
#include "dspark_request_progress.h"
#include <functional>
#include <memory>

namespace luce::common {
class ThinkingBudget;
struct DSparkTargetSessionOptions {
    ggml_backend_t backend;
    int device;
    const DeepSeek4Weights & weights;
    const DSparkDrafter & drafter;
    std::shared_ptr<DSparkTargetOperations> target;
    int committed, pending_token, output_limit;
    ThinkingBudget & budget;
    DeepSeek4PagedTargetFeatureWindow feature_window;
    DSparkSpecSampling * sampling = nullptr;
    std::function<bool()> cancelled;
    DSparkHostScratch host_scratch;
};
struct DSparkTargetProposal {
    int position = -1;
    bool want_full_logits = false;
    std::vector<int32_t> tokens; // seed first, followed by request-owned proposals
};
struct DSparkTargetSessionRound {
    DSparkRoundProgress progress;
    std::vector<int32_t> emitted_tokens;
    uint64_t accepted = 0, proposed = 0;
    int position = 0, pending_token = -1;
};
// Owns the existing DSpark draft/sampling state; numerical target transactions
// are injected. Model, drafter, backend, budget and sampler remain explicit
// request-lifetime borrows. No target transaction survives step/finish.
class DSparkTargetSession {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit DSparkTargetSession(DSparkTargetSessionOptions options);
    ~DSparkTargetSession();
    bool initialize(const DeepSeek4PagedTargetFeatures & features);
    bool can_step() const;
    DeepSeek4PagedTargetFeatures feature_tail() const;
    DSparkTargetSessionRound step(int remaining_outputs, bool allow_speculation = true);
    // Local paged two-phase round. prepare emits nothing and leaves KV alone.
    // An executor may evaluate a cohort before complete consumes its injected
    // TargetOperations result. Until then step/finish/re-entry are rejected.
    // Failure/cancellation retires the request; no proposal is returned as output.
    bool prepare(int remaining_outputs, bool allow_speculation, DSparkTargetProposal &proposal);
    DSparkTargetSessionRound complete();
    void cancel_prepared() noexcept;
    bool finish(float * acceptance = nullptr, DSparkEndState * state = nullptr);
};
} // namespace luce::common
