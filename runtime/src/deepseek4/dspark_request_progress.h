#pragma once
// Request-owned CPU state for the serial DSpark executor. This is deliberately
// internal: advance_round borrows a synchronous numerical callback whose graph,
// cache and workspace owners must remain alive in the enclosing serial call.
// It is not an owning/resumable numerical session or a paged-MTP API.
#include "common/adaptive_spec_width.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace luce::common {
struct DSparkRoundProgress {
    int emitted = 0;
    int committed = 0;
    bool terminal = false;
    bool ok = true;
};

class DSparkRequestProgress {
    int output_limit_;
    int feature_rows_ = 0, feature_capacity_ = 0;
    bool in_round_ = false, terminal_ = false;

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
        : output_limit_(std::max(0, output_limit)), pending_token(seed), position(committed),
          width_steps(size_t(max_width) + 1, 0),
          width_controller(max_width, min_width, adaptive) {}

    void seed_features(const float * source, int count, int rows, int capacity) {
        if (in_round_ || rows < 1 || capacity < 1 || count < 0)
            throw std::invalid_argument("invalid DSpark feature window initialization");
        feature_rows_ = rows;
        feature_capacity_ = capacity;
        features.assign(size_t(rows) * capacity, 0.f);
        feature_count = std::min(count, capacity);
        if (source && feature_count > 0)
            std::memcpy(features.data(), source + size_t(count - feature_count) * rows,
                        sizeof(float) * size_t(rows) * feature_count);
    }

    void push_features(const float * columns, int count) {
        if (!columns || count <= 0) return;
        if (feature_rows_ <= 0 || feature_capacity_ <= 0)
            throw std::logic_error("DSpark feature window is not initialized");
        if (count >= feature_capacity_) {
            std::memcpy(features.data(), columns + size_t(count - feature_capacity_) * feature_rows_,
                        sizeof(float) * size_t(feature_rows_) * feature_capacity_);
            feature_count = feature_capacity_;
            return;
        }
        const int keep = std::min(feature_count, feature_capacity_ - count);
        const int drop = feature_count - keep;
        if (drop > 0 && keep > 0)
            std::memmove(features.data(), features.data() + size_t(drop) * feature_rows_,
                         sizeof(float) * size_t(feature_rows_) * keep);
        std::memcpy(features.data() + size_t(keep) * feature_rows_, columns,
                    sizeof(float) * size_t(feature_rows_) * count);
        feature_count = keep + count;
    }

    bool can_advance() const {
        return !terminal_ && ok && !stop_requested && generated < output_limit_;
    }
    void finish() { terminal_ = true; }
    float acceptance_rate() const {
        return offered > 0 ? float(accepted) / float(offered) : 0.f;
    }

    // Exactly one existing draft/verify/rollback/commit round. All mutation
    // still occurs in the serial numerical implementation; this boundary owns
    // re-entry, terminal transitions and the before/after progress result.
    template<class Round> DSparkRoundProgress advance_round(Round && numerical_round) {
        if (in_round_) throw std::logic_error("DSpark round re-entry");
        if (!can_advance()) return {0, 0, true, ok};
        const int previous_generated = generated, previous_position = position;
        const long previous_steps = steps;
        in_round_ = true;
        try {
            numerical_round();
        } catch (...) {
            in_round_ = false;
            ok = false;
            terminal_ = true;
            throw;
        }
        in_round_ = false;
        // Cancellation before work and an empty cluster end marker end the
        // serial loop without manufacturing a completed numerical step.
        if (!ok || stop_requested || generated >= output_limit_ || steps == previous_steps)
            terminal_ = true;
        return {generated - previous_generated, position - previous_position, !can_advance(), ok};
    }
};
} // namespace luce::common
