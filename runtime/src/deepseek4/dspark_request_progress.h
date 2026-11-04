#pragma once
// Request-owned CPU state for the serial DSpark executor. This is deliberately
// internal: advance_round borrows a synchronous numerical callback whose graph,
// cache and workspace owners must remain alive in the enclosing serial call.
// It is not an owning/resumable numerical session or a paged-MTP API.
#include "common/adaptive_spec_width.h"
#include "deepseek4_paged_target_features.h"
#include <limits>
#include <climits>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <utility>

namespace luce::common {
struct DSparkEndState {
    int position = -1;
    std::vector<float> logits;
    std::vector<float> feature_tail; // dense compatibility storage only
    DeepSeek4PagedTargetFeatures feature_view;
    bool ready() const { return position >= 0 && !logits.empty(); }
};
enum class DSparkEndStateStatus { unavailable, ready, failed };

struct DSparkRoundProgress {
    int emitted = 0;
    int committed = 0;
    bool terminal = false;
    bool ok = true;
};

class DSparkRequestProgress {
    int output_limit_;
    int initial_position_;
    bool width_costs_saved_ = false;
    bool width_cost_observed_ = false;
    int feature_rows_ = 0, feature_capacity_ = 0;
    bool in_round_ = false, terminal_ = false, finalization_attempted_ = false;
    DeepSeek4PagedTargetFeatureWindow feature_window_;
    int round_generated_ = 0, round_position_ = 0;
    long round_steps_ = 0;

  public:
    int pending_token;
    int position;
    int generated = 0;
    int feature_count = 0;
    long accepted = 0, offered = 0, steps = 0;
    bool ok = true, stop_requested = false;
    std::vector<float> features;
    std::vector<long> width_steps;
    AdaptiveSpecWidth width_controller;

    DSparkRequestProgress(int committed, int seed, int output_limit,
                          int max_width, int min_width, bool adaptive)
        : output_limit_(std::max(0, output_limit)), initial_position_(committed),
          pending_token(seed), position(committed),
          width_steps(size_t(max_width) + 1, 0),
          width_controller(max_width, min_width, adaptive) {}

    void bind_feature_window(DeepSeek4PagedTargetFeatureWindow window) {
        if (in_round_ || feature_capacity_ || !window.owner || !window.data ||
            !window.rows || !window.columns || window.rows > size_t(INT_MAX) ||
            window.columns > size_t(INT_MAX) || window.rows > SIZE_MAX / window.columns)
            throw std::invalid_argument("invalid admitted DSpark feature window");
        feature_window_ = std::move(window);
    }
    float * feature_data() noexcept { return feature_window_.data ? feature_window_.data : features.data(); }
    const float * feature_data() const noexcept { return feature_window_.data ? feature_window_.data : features.data(); }
    DeepSeek4PagedTargetFeatures feature_view() const {
        if (!feature_window_.owner || !feature_count) return {};
        return {int64_t(position) - feature_count, size_t(feature_count), size_t(feature_rows_),
                feature_window_.data, feature_window_.owner};
    }

    void seed_features(const float * source, int count, int rows, int capacity) {
        if (in_round_ || rows < 1 || capacity < 1 || count < 0)
            throw std::invalid_argument("invalid DSpark feature window initialization");
        if (feature_window_.owner && (feature_window_.rows < size_t(capacity) ||
            feature_window_.columns != size_t(rows)))
            throw std::invalid_argument("admitted DSpark feature shape mismatch");
        feature_rows_ = rows;
        feature_capacity_ = capacity;
        if (!feature_window_.owner) features.assign(size_t(rows) * capacity, 0.f);
        feature_count = std::min(count, capacity);
        if (source && feature_count > 0)
            std::memmove(feature_data(), source + size_t(count - feature_count) * rows,
                        sizeof(float) * size_t(rows) * feature_count);
    }

    void push_features(const float * columns, int count) {
        if (!columns || count <= 0) return;
        if (feature_rows_ <= 0 || feature_capacity_ <= 0)
            throw std::logic_error("DSpark feature window is not initialized");
        if (count >= feature_capacity_) {
            std::memmove(feature_data(), columns + size_t(count - feature_capacity_) * feature_rows_,
                        sizeof(float) * size_t(feature_rows_) * feature_capacity_);
            feature_count = feature_capacity_;
            return;
        }
        const int keep = std::min(feature_count, feature_capacity_ - count);
        const int drop = feature_count - keep;
        if (drop > 0 && keep > 0)
            std::memmove(feature_data(), feature_data() + size_t(drop) * feature_rows_,
                         sizeof(float) * size_t(feature_rows_) * keep);
        std::memmove(feature_data() + size_t(keep) * feature_rows_, columns,
                    sizeof(float) * size_t(feature_rows_) * count);
        feature_count = keep + count;
    }

    // Consume the already-emitted pending token, without generating output or
    // changing proposal/budget/sampler accounting. The numerical callback must
    // perform one q1 forward at the supplied position and return its full
    // logits and one captured feature column. Publication is all-or-nothing.
    template<class Consume, class Cancelled>
    DSparkEndStateStatus finish_pending(int vocabulary, DSparkEndState & output,
                                       Consume && consume, Cancelled && cancelled) {
        output = {};
        if (in_round_ || !ok || stop_requested || finalization_attempted_ || cancelled())
            return DSparkEndStateStatus::unavailable;
        finalization_attempted_ = true;
        terminal_ = true;
        if (vocabulary < 1 || feature_rows_ < 1) return DSparkEndStateStatus::failed;
        std::vector<float> logits, captured;
        if (!consume(pending_token, position, logits, captured) ||
            vocabulary < 1 || logits.size() != size_t(vocabulary) ||
            captured.size() != size_t(feature_rows_))
            return DSparkEndStateStatus::failed;
        for (float value : logits) if (!std::isfinite(value)) return DSparkEndStateStatus::failed;
        for (float value : captured) if (!std::isfinite(value)) return DSparkEndStateStatus::failed;
        if (cancelled()) return DSparkEndStateStatus::unavailable;
        push_features(captured.data(), 1);
        ++position;
        terminal_ = true;
        DSparkEndState complete;
        complete.position = position;
        complete.logits = std::move(logits);
        if (feature_window_.owner) complete.feature_view = feature_view();
        else complete.feature_tail = features;
        output = std::move(complete);
        return DSparkEndStateStatus::ready;
    }

    bool can_advance() const {
        return !terminal_ && ok && !stop_requested && generated < output_limit_;
    }
    // Persist only successful round timings. This does not finalize inference,
    // consume a pending token, publish KV, or alter acceptance/sampling state.
    // The initial context matches the bucket loaded at session initialization.
    void observe_width_costs(int accepted_rows, int width, float milliseconds) {
        width_controller.observe(accepted_rows, width, milliseconds);
        width_cost_observed_ = width_cost_observed_ ||
            (std::isfinite(milliseconds) && milliseconds > 0.f);
    }
    bool save_width_costs(SpecWidthCostMemory &memory) {
        if (width_costs_saved_ || !width_cost_observed_ || !width_controller.enabled()) return false;
        const auto &costs = width_controller.measured_costs();
        if (std::none_of(costs.begin(), costs.end(), [](float cost) {
                return std::isfinite(cost) && cost > 0.f;
            })) return false;
        memory.store(width_controller, initial_position_);
        width_costs_saved_ = true;
        return true;
    }
    void finish() { terminal_ = true; }
    float acceptance_rate() const {
        return offered > 0 ? float(accepted) / float(offered) : 0.f;
    }

    // A staged round retains only request CPU accounting between proposal and
    // acceptance. Numerical/cache ownership belongs to the enclosing executor.
    // No output or KV is published merely by beginning a round.
    bool begin_round() {
        if (in_round_) throw std::logic_error("DSpark round re-entry");
        if (!can_advance()) return false;
        round_generated_ = generated;
        round_position_ = position;
        round_steps_ = steps;
        in_round_ = true;
        return true;
    }
    DSparkRoundProgress complete_round() {
        if (!in_round_) throw std::logic_error("DSpark round was not begun");
        in_round_ = false;
        if (!ok || stop_requested || generated >= output_limit_ || steps == round_steps_)
            terminal_ = true;
        return {generated - round_generated_, position - round_position_, !can_advance(), ok};
    }
    void fail_round() noexcept {
        in_round_ = false;
        ok = false;
        terminal_ = true;
    }

    // Compatibility execution uses the same accounting boundary in one call.
    template<class Round> DSparkRoundProgress advance_round(Round && numerical_round) {
        if (!begin_round()) return {0, 0, true, ok};
        try {
            numerical_round();
        } catch (...) {
            fail_round();
            throw;
        }
        return complete_round();
    }
};
} // namespace luce::common
