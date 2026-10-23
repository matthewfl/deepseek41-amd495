#include "common/adaptive_spec_width.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

using luce::common::AdaptiveSpecWidth;
using luce::common::SpecWidthCostMemory;

static AdaptiveSpecWidth controller() {
    AdaptiveSpecWidth result(3);
    result.set_relative_costs({0, 0, 75, 100}, AdaptiveSpecWidth::CostSeed::kShape);
    return result;
}

static void convergence(float probability, bool misleading_depth = false) {
    auto width = controller();
    if (misleading_depth) {
        // A transient bad patch must not permanently suppress depth two.
        for (int i = 0; i < 40; ++i) {
            width.observe(2, 3, 212);
            width.observe_confidence({probability, probability}, 2, 3);
        }
    }
    std::mt19937 random(4711);
    std::bernoulli_distribution accepted(probability);
    double tokens = 0, milliseconds = 0;
    int counts[4]{};
    for (int step = 0; step < 10000; ++step) {
        const int offered = width.next_width_cost_aware({probability, probability}, 3);
        assert(offered >= 2 && offered <= 3);
        int retained = 1;
        while (retained < offered && accepted(random)) ++retained;
        const float elapsed = offered == 2 ? 173 : 212;
        width.observe(retained, offered, elapsed);
        width.observe_confidence({probability, probability}, retained, offered);
        if (step >= 2000) {
            ++counts[offered];
            tokens += retained;
            milliseconds += elapsed;
        }
    }
    const double q2 = (1 + probability) / 173;
    const double q3 = (1 + probability + probability * probability) / 212;
    const double utility = tokens / milliseconds;
    // Includes exploration overhead and finite Bernoulli sampling variance.
    assert(utility >= .975 * std::max(q2, q3));
    assert(counts[q3 > q2 ? 3 : 2] > 4000);
    if (probability == .30f) {
        // Clearly inferior widths are offered only by the bounded periodic
        // exploration, not on every round.
        assert(counts[3] <= 8000 / AdaptiveSpecWidth::kProbeInterval + 1);
    }
    assert(width.next_width_cost_aware({probability, probability}, 2) == 2);
    const auto costs = width.measured_costs();
    assert(std::abs(costs[2] - 173) < .001);
    assert(std::abs(costs[3] - 212) < .001);
    std::printf("p=%.2f misleading=%d q2=%d q3=%d utility=%.6f oracle=%.6f\n",
                probability, misleading_depth, counts[2], counts[3], utility,
                std::max(q2, q3));
}

static void context_memory() {
    SpecWidthCostMemory memory;
    auto short_context = controller();
    short_context.set_measured_costs({0, 0, 90, 100});
    memory.store(short_context, 1024);
    auto long_context = controller();
    long_context.set_measured_costs({0, 0, 173, 212});
    memory.store(long_context, 65536);
    auto restored = controller();
    memory.load(restored, 70000);
    assert(restored.measured_costs()[2] == 173);
    memory.load(restored, 512);
    assert(restored.measured_costs()[2] == 90);
    // An unmeasured middle bucket borrows the nearest bucket, then replaces
    // that low-trust estimate with its own observations.
    memory.load(restored, 10000);
    assert(restored.measured_costs()[2] == 173);
    for (int i = 0; i < 100; ++i) restored.observe(2, 2, 140);
    assert(std::abs(restored.measured_costs()[2] - 140) < .1);
    memory.store(restored, 10000);
    auto own_bucket = controller();
    memory.load(own_bucket, 20000);
    assert(std::abs(own_bucket.measured_costs()[2] - 140) < .1);
    memory.load(own_bucket, 65536);
    assert(own_bucket.measured_costs()[2] == 173);
    assert(SpecWidthCostMemory::range(2047) == 0);
    assert(SpecWidthCostMemory::range(2048) == 1);
    assert(SpecWidthCostMemory::range(8192) == 2);
    assert(SpecWidthCostMemory::range(32768) == 3);
}

static void weak_memory_confidence() {
    SpecWidthCostMemory memory;
    auto original = controller();
    // q2 has four live samples; q3 has only one after its four warmups.
    for (int i=0;i<8;++i) original.observe(2,2,100);
    for (int i=0;i<5;++i) original.observe(3,3,1000);
    assert(original.next_width_cost_aware({1,1},3)==3);
    memory.store(original,65536);
    auto restored=controller();memory.load(restored,65536);
    // Pure storage must not promote q3's single sample into a trusted window.
    assert(restored.next_width_cost_aware({1,1},3)==3);
    assert(restored.measured_costs()[2]==original.measured_costs()[2]);
    assert(restored.measured_costs()[3]==original.measured_costs()[3]);
    auto borrowed=controller();memory.load(borrowed,8192);
    assert(borrowed.next_width_cost_aware({1,1},3)==3);
    // Three more actual live timings complete q3's four-sample trust floor.
    for(int i=0;i<3;++i)restored.observe(3,3,1000);
    assert(restored.next_width_cost_aware({1,1},3)==2);
    std::puts("PASS weak measured cost confidence survives own/borrowed request boundary; trust requires actual samples");
}

int main() {
    convergence(.30f);
    convergence(.68f);
    convergence(.90f);
    convergence(.68f, true);
    context_memory();
    weak_memory_confidence();
}
