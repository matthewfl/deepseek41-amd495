#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace luce::common {
// Temperature-one probability ratio: softmax(draft)/softmax(top1) = exp(ld-lb).
// A value of one preserves exact greedy ID matching, including tied logits.
struct DSparkGreedyAcceptance {
    double minimum_ratio = 1.0;
    explicit DSparkGreedyAcceptance(double ratio = 1.0) : minimum_ratio(ratio) {
        if (!std::isfinite(ratio) || ratio <= 0 || ratio > 1)
            throw std::invalid_argument("speculation_min_probability_ratio must be in (0,1]");
    }
    bool approximate() const { return minimum_ratio < 1.0; }
    bool accepts(int proposal, int top1, float proposal_logit, float top1_logit) const {
        if (proposal == top1) return true;
        if (!approximate() || !std::isfinite(proposal_logit) || !std::isfinite(top1_logit)) return false;
        return double(top1_logit) - double(proposal_logit) <= -std::log(minimum_ratio);
    }
};
} // namespace luce::common
