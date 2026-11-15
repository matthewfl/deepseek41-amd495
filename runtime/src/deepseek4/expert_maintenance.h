#pragma once
// Immutable sample views retain their pinned backing allocation. No producer
// callback or allocation is permitted on the inference sampling path.
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace luce::common {
class MandatoryWorkspaceBank;
}
namespace luce::deepseek4::maintenance {
enum class SampleSplit : uint8_t { train, validation };
enum class SamplePhase : uint8_t { decode, prefill };
struct Sample {
    int layer = -1, expert = -1;
    uint64_t request_hash = 0, position = 0, precision_epoch = 0;
    SampleSplit split = SampleSplit::train;
    SamplePhase phase = SamplePhase::decode;
    float routing = 0;
    const float *values = nullptr;
    size_t width = 0;
    // Owns the entire immutable pinned record, not merely its float view.
    std::shared_ptr<const void> backing;
};
struct SampleBatch {
    int layer = -1, expert = -1;
    uint64_t generation = 0;
    std::vector<Sample> samples;
};
struct IdleState {
    std::atomic<uint64_t> generation{0};
    std::atomic<unsigned> foreground{0}, evaluators{0};
    // Scheduling hint only. Unlike foreground, excludes idle-owner polls.
    std::atomic<unsigned> inference{0};
    std::atomic<bool> pressure{false}, stopping{false};
    std::shared_ptr<common::MandatoryWorkspaceBank> workspace;
    std::mutex evaluator_mutex;
    std::condition_variable evaluator_done;
    void wait_for_evaluators() {
        std::unique_lock<std::mutex> lock(evaluator_mutex);
        evaluator_done.wait(lock, [&] { return evaluators.load(std::memory_order_seq_cst) == 0; });
    }
};
// Publish before checking the lease. A new foreground owner either sees this
// job and waits for its physical cleanup, or this job sees foreground and
// cancels before allocating. The completion notification follows arena unwind.
class IdleEvaluation {
    IdleState &state_;

  public:
    explicit IdleEvaluation(IdleState &state) : state_(state) {
        state_.evaluators.fetch_add(1, std::memory_order_seq_cst);
    }
    IdleEvaluation(const IdleEvaluation &) = delete;
    ~IdleEvaluation() {
        {
            std::lock_guard<std::mutex> lock(state_.evaluator_mutex);
            state_.evaluators.fetch_sub(1, std::memory_order_seq_cst);
        }
        state_.evaluator_done.notify_all();
    }
};
// An evaluator made bounded progress and has continuation work ready without
// needing new observations. Distinct from cancellation and missing cohorts.
class IdleContinuation : public std::exception {
  public:
    const char *what() const noexcept override { return "bounded idle continuation"; }
};
class IdleCancelled : public std::runtime_error {
  public:
    IdleCancelled() : std::runtime_error("expert maintenance cancelled") {}
};
// Cancellation is cooperative at row/chunk boundaries. A lease alone does not
// authorize GPU launches: the native owner must also grant an idle GPU epoch.
class IdleLease {
    std::shared_ptr<const IdleState> state_;
    uint64_t generation_ = 0;

  public:
    IdleLease() = default;
    IdleLease(std::shared_ptr<const IdleState> state, uint64_t generation)
        : state_(std::move(state)), generation_(generation) {}
    bool cancelled() const noexcept {
        return !state_ || state_->stopping.load(std::memory_order_acquire) ||
               state_->pressure.load(std::memory_order_seq_cst) ||
               state_->foreground.load(std::memory_order_seq_cst) != 0 ||
               state_->generation.load(std::memory_order_acquire) != generation_;
    }
    void checkpoint() const {
        if (cancelled())
            throw IdleCancelled();
    }
    uint64_t generation() const noexcept { return generation_; }
    std::shared_ptr<common::MandatoryWorkspaceBank> workspace_bank() const {
        return state_ ? std::atomic_load(&state_->workspace) : nullptr;
    }
};
inline SampleSplit request_split(uint64_t request_hash) noexcept {
    // All positions and experts from a request stay in one split.
    return request_hash % 5 == 0 ? SampleSplit::validation : SampleSplit::train;
}
} // namespace luce::deepseek4::maintenance
