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
    bool finish(float * acceptance = nullptr, DSparkEndState * state = nullptr);
};
} // namespace luce::common
