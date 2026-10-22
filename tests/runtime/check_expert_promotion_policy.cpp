#include "deepseek4/expert_promotion_policy.h"
#include <cassert>
#include <limits>
using namespace luce::deepseek4;
int main() {
    ExpertPromotionEvidence value;
    ExpertPromotionReferences reference;
    assert(expert_promotion_score(10, 0, value, reference) == 10);
    assert(!value.observe_error(0, 1, .1));
    assert(!value.compact_error);
    assert(!value.observe_error(1, 1, -1));
    assert(!value.observe_error(1, 1, std::numeric_limits<double>::infinity()));
    assert(value.observe_error(1, 1, .1));
    reference.observe_error(.1);
    reference.observe_load(100);
    value.loaded(100, 1000);
    const auto neutral = expert_promotion_score(10, 1, value, reference);
    assert(neutral == 7.5);
    value.observe_error(1, 1, .5);
    assert(expert_promotion_score(10, 1, value, reference) > neutral);
    value.observe_error(1, 1, 0);
    assert(expert_promotion_score(10, 1, value, reference) > 0); // No starvation.
    value.observe_error(1, 1, .5);
    value.loaded(200, 1000);
    assert(expert_promotion_score(10, 1, value, reference) < neutral);
    // A preferred change invalidates old evidence; only exact published
    // candidate evidence is transferred. Native overlays leave it untouched.
    value.publication(2, {});
    assert(!value.compact_error && value.error_version == 2);
    assert(!value.observe_error(1, 2, 999));
    value.publication(3, .02);
    assert(value.compact_error == .02 && value.error_version == 3);
    assert(!value.observe_error(2, 3, .9));
    auto missing = ExpertPromotionEvidence{};
    assert(expert_promotion_score(10, 3, missing, reference) == neutral);
    assert(expert_promotion_score(10, 4, value, reference) == 5); // Stale quality neutral, measured slow load retained.
    value.loaded(0, 0);
    assert(value.load_ns == 200 && value.load_bytes == 1000);
    assert(expert_promotion_score(0, 3, value, reference) == 0);
}
