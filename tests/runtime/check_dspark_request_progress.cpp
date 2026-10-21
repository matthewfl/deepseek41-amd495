#include "deepseek4/dspark_request_progress.h"
#include <cassert>
#include <iostream>
using namespace luce::common;

int main() {
    DSparkRequestProgress a(64, 11, 6, 5, 2, true);
    DSparkRequestProgress b(128, 22, 3, 5, 2, true);
    const float initial[]{1, 10, 2, 20, 3, 30, 4, 40, 5, 50};
    a.seed_features(initial, 5, 2, 3);
    b.seed_features(initial, 1, 2, 3);
    assert((a.features == std::vector<float>{3, 30, 4, 40, 5, 50}));
    assert(a.feature_count == 3 && b.feature_count == 1);
    const auto untouched = b.features;

    // First round emits a seed plus bonus while only the seed enters KV.
    const float one[]{6, 60};
    auto first = a.advance_round([&] {
        a.generated += 2;
        a.position += 1;
        a.pending_token = 12;
        a.offered += 4;
        ++a.steps;
        ++a.width_steps[5];
        a.width_controller.observe(1, 5, 10.f);
        a.push_features(one, 1);
    });
    assert(first.emitted == 2 && first.committed == 1 && !first.terminal && first.ok);
    assert(a.pending_token == 12 && a.position == 65 && a.acceptance_rate() == 0);
    assert((a.features == std::vector<float>{4, 40, 5, 50, 6, 60}));
    assert(b.features == untouched && b.generated == 0 && b.position == 128);

    // Interleave the other request and stop it explicitly at EOS. No later
    // advance may execute its callback or mutate the first request.
    auto stopped = b.advance_round([&] {
        ++b.generated;
        ++b.position;
        ++b.steps;
        b.pending_token = 23;
        b.push_features(one, 1);
        b.finish();
    });
    assert(stopped.terminal && stopped.ok && a.steps == 1 && a.generated == 2);
    bool called = false;
    assert(b.advance_round([&] { called = true; }).terminal && !called);
    assert((b.features == std::vector<float>{1, 10, 6, 60, 0, 0}));

    // A window-sized update replaces the ring; partial acceptance counters
    // survive between rounds and exclude the bonus (pending, not in KV).
    const float many[]{7, 70, 8, 80, 9, 90, 10, 100};
    auto second = a.advance_round([&] {
        a.generated += 4;
        a.position += 4;
        a.pending_token = 16;
        a.accepted += 3;
        a.offered += 4;
        ++a.steps;
        ++a.width_steps[5];
        a.width_controller.observe(4, 5, 10.f);
        a.push_features(many, 4);
    });
    assert(second.terminal && second.emitted == 4 && second.committed == 4);
    assert(a.generated == 6 && a.position == 69 && a.steps == 2);
    assert(a.acceptance_rate() == 3.f / 8.f && a.width_steps[5] == 2);
    assert((a.features == std::vector<float>{8, 80, 9, 90, 10, 100}));
    assert(b.accepted == 0 && b.offered == 0 && b.width_steps[5] == 0);

    DSparkRequestProgress cancelled(4, 1, 8, 1, 1, false);
    const auto no_work = cancelled.advance_round([] {});
    assert(no_work.terminal && no_work.ok && no_work.emitted == 0 && no_work.committed == 0);
    assert(cancelled.steps == 0 && cancelled.acceptance_rate() == 0);
    DSparkRequestProgress q1(4, 1, 1, 1, 1, false);
    q1.advance_round([&] { ++q1.steps; ++q1.generated; ++q1.position; });
    assert(!q1.can_advance() && q1.acceptance_rate() == 0);
    DSparkRequestProgress failed(4, 1, 8, 5, 2, true);
    assert(failed.advance_round([&] { failed.ok = false; }).terminal);
    assert(!failed.ok && failed.generated == 0);
    DSparkRequestProgress throwing(4, 1, 8, 5, 2, true);
    bool caught = false;
    try { throwing.advance_round([] { throw std::runtime_error("numerical round failed"); }); }
    catch (const std::runtime_error &) { caught = true; }
    assert(caught && !throwing.ok && !throwing.can_advance());
    DSparkRequestProgress reentry(4, 1, 8, 5, 2, true);
    caught = false;
    try { reentry.advance_round([&] { reentry.advance_round([] {}); }); }
    catch (const std::logic_error &) { caught = true; }
    assert(caught && !reentry.can_advance());
    DSparkRequestProgress empty(4, 1, 0, 5, 2, true);
    assert(!empty.can_advance());
    std::cout << "PASS DSpark extracted request state, bounded rounds, interleaving, terminal/error lifecycle\n";
}
