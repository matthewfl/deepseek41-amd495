#pragma once
#include "expert_maintenance.h"
#include <utility>
namespace luce::deepseek4::maintenance {
// Execution-owner scope, never queued requests. Publishing foreground cancels
// idle CPU work; wait for its arena to retire before reusing mandatory memory.
// Nested guards preserve the same exclusion for direct backend callers.
class ForegroundActivity final {
    std::shared_ptr<IdleState> state_;
    std::function<void()> wake_;

  public:
    ForegroundActivity(std::shared_ptr<IdleState> state, std::function<void()> wake)
        : state_(std::move(state)), wake_(std::move(wake)) {
        if (!state_)
            throw std::invalid_argument("foreground activity needs idle state");
        state_->foreground.fetch_add(1, std::memory_order_seq_cst);
        state_->inference.fetch_add(1, std::memory_order_acq_rel);
        state_->generation.fetch_add(1, std::memory_order_acq_rel);
        if (wake_) {
            try {
                wake_();
            } catch (...) {
            }
        }
        try {
            state_->wait_for_evaluators();
        } catch (...) {
            state_->generation.fetch_add(1, std::memory_order_acq_rel);
            state_->inference.fetch_sub(1, std::memory_order_acq_rel);
            state_->foreground.fetch_sub(1, std::memory_order_seq_cst);
            throw;
        }
    }
    ForegroundActivity(const ForegroundActivity &) = delete;
    ForegroundActivity &operator=(const ForegroundActivity &) = delete;
    ~ForegroundActivity() {
        state_->generation.fetch_add(1, std::memory_order_acq_rel);
        state_->inference.fetch_sub(1, std::memory_order_acq_rel);
        state_->foreground.fetch_sub(1, std::memory_order_acq_rel);
        if (wake_) {
            try {
                wake_();
            } catch (...) {
            }
        }
    }
};
// An inference-owner maintenance poll must exclude CPU evaluation/reclaim just
// like foreground, without pretending a new request arrived. Real request
// entry/exit bumps generation; this guard only excludes work while it is held.
class IdleOwnerActivity final {
    std::shared_ptr<IdleState> state_;
    std::function<void()> wake_;
    bool acquired_ = false;

  public:
    IdleOwnerActivity(std::shared_ptr<IdleState> state, std::function<void()> wake)
        : state_(std::move(state)), wake_(std::move(wake)) {
        if (!state_ || state_->foreground.load(std::memory_order_acquire) ||
            state_->evaluators.load(std::memory_order_acquire))
            return;
        // SC publication/cross-check pairs with evaluator SC increment and
        // IdleLease SC foreground load; forbids both sides observing zero.
        const auto previous = state_->foreground.fetch_add(1, std::memory_order_seq_cst);
        if (previous || state_->evaluators.load(std::memory_order_seq_cst)) {
            state_->foreground.fetch_sub(1, std::memory_order_seq_cst);
            return;
        }
        acquired_ = true;
    }
    IdleOwnerActivity(const IdleOwnerActivity &) = delete;
    IdleOwnerActivity &operator=(const IdleOwnerActivity &) = delete;
    explicit operator bool() const noexcept { return acquired_; }
    ~IdleOwnerActivity() {
        if (!acquired_)
            return;
        state_->foreground.fetch_sub(1, std::memory_order_seq_cst);
        if (wake_) {
            try {
                wake_();
            } catch (...) {
            }
        }
    }
};
} // namespace luce::deepseek4::maintenance
