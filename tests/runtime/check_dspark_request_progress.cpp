#include "deepseek4/dspark_request_progress.h"
#include <cassert>
#include <array>
#include <iostream>
#include <limits>
using namespace luce::common;

static void admitted_feature_window() {
    DSparkEndState end;
    std::weak_ptr<std::array<float, 6>> lifetime;
    {
        auto owner = std::make_shared<std::array<float, 6>>(std::array<float, 6>{1, 10, 2, 20, 9, 90});
        lifetime = owner;
        DSparkRequestProgress request(2, 11, 8, 5, 2, false);
        request.bind_feature_window({3, 2, owner->data(), owner});
        // Cold transfer aliases the admitted source. Seeding must not zero it.
        request.seed_features(owner->data(), 2, 2, 3);
        assert(request.features.empty() && request.feature_data() == owner->data());
        for (int value : {3, 4}) {
            const float column[]{float(value), float(value * 10)};
            request.advance_round([&] {
                request.push_features(column, 1);
                ++request.position; ++request.generated; ++request.steps;
            });
        }
        assert((*owner == std::array<float, 6>{2, 20, 3, 30, 4, 40}));
        assert(request.feature_view().first_position == 1 && request.feature_view().rows == 3);
        const auto ready = request.finish_pending(2, end,
            [](int32_t, int, std::vector<float> & logits, std::vector<float> & captured) {
                logits = {1, 2}; captured = {5, 50}; return true;
            }, [] { return false; });
        assert(ready == DSparkEndStateStatus::ready && end.ready());
        assert(end.feature_tail.empty() && end.feature_view.data == owner->data());
        assert(end.feature_view.first_position == 2 && end.feature_view.rows == 3);
        assert((*owner == std::array<float, 6>{3, 30, 4, 40, 5, 50}));
    }
    assert(!lifetime.expired()); // final state keeps the same charged mapping alive
    end = {};
    assert(lifetime.expired());
}

static void end_state_handoff() {
    const float initial[]{1, 10, 2, 20};
    for (bool eos : {false, true}) {
        DSparkRequestProgress request(64, 11, 3, 5, 2, true);
        request.seed_features(initial, 2, 2, 3);
        // Rejected q5: retain only two verified tokens; final emitted bonus
        // remains pending at position 66. EOS and output-cap ends share this
        // same committed-vs-pending boundary.
        request.advance_round([&] {
            request.position = 66;
            request.pending_token = eos ? 99 : 42;
            request.generated = 3;
            request.accepted = 1;
            request.offered = 4;
            request.steps = 1;
            if (eos) request.finish();
        });
        int calls = 0;
        DSparkEndState result;
        const auto status = request.finish_pending(3, result,
            [&](int token, int position, auto & logits, auto & features) {
                ++calls;
                assert(token == (eos ? 99 : 42) && position == 66);
                logits = {-.25f, .5f, 1.f};
                features = {3, 30};
                return true;
            }, [] { return false; });
        assert(status == DSparkEndStateStatus::ready && result.ready());
        assert(result.position == 67 && request.position == 67);
        assert((result.feature_tail == std::vector<float>{1, 10, 2, 20, 3, 30}));
        assert((result.logits == std::vector<float>{-.25f, .5f, 1.f}));
        assert(request.generated == 3 && request.accepted == 1 && request.offered == 4 && request.steps == 1);
        assert(request.acceptance_rate() == .25f && calls == 1);
        DSparkEndState duplicate;
        assert(request.finish_pending(3, duplicate, [&](auto...) { ++calls; return false; },
                                      [] { return false; }) == DSparkEndStateStatus::unavailable);
        assert(calls == 1 && !duplicate.ready());
    }
    // Cancellation before the forward does no numerical work. Cancellation
    // during it, malformed outputs and execution failure never publish state.
    for (int failure = 0; failure < 5; ++failure) {
        DSparkRequestProgress request(64, 11, 3, 5, 2, true);
        request.seed_features(initial, 2, 2, 3);
        DSparkEndState result;
        bool cancellation = failure == 0;
        int calls = 0;
        const auto status = request.finish_pending(3, result,
            [&](int, int, auto & logits, auto & features) {
                ++calls;
                logits = failure == 3 ? std::vector<float>{1} : std::vector<float>{1, 2, 3};
                features = {3, 30};
                if (failure == 1) cancellation = true;
                if (failure == 4) logits[0] = std::numeric_limits<float>::quiet_NaN();
                return failure != 2;
            }, [&] { return cancellation; });
        assert(!result.ready() && result.logits.empty() && result.feature_tail.empty());
        assert(request.position == 64 && request.generated == 0);
        assert(calls == (failure == 0 ? 0 : 1));
        assert(status == (failure < 2 ? DSparkEndStateStatus::unavailable : DSparkEndStateStatus::failed));
    }
}

static void staged_rounds() {
    DSparkRequestProgress a(64, 11, 6, 3, 2, true), b(128, 22, 6, 3, 2, true);
    assert(a.begin_round() && b.begin_round());
    // Proposal may be interleaved without publishing either request's output.
    assert(a.position == 64 && b.position == 128 && !a.generated && !b.generated);
    bool rejected = false;
    try { a.begin_round(); } catch (const std::logic_error &) { rejected = true; }
    assert(rejected);
    a.position += 2; a.generated += 2; ++a.steps;
    auto done = a.complete_round();
    assert(done.ok && !done.terminal && done.emitted == 2 && done.committed == 2);
    b.position += 1; b.generated += 1; ++b.steps;
    auto other = b.complete_round();
    assert(other.ok && other.emitted == 1 && other.committed == 1);
    rejected = false;
    try { a.complete_round(); } catch (const std::logic_error &) { rejected = true; }
    assert(rejected);
    assert(a.begin_round());
    a.fail_round();
    assert(!a.can_advance() && !a.ok && !a.begin_round());
    assert(b.begin_round());
    auto empty = b.complete_round();
    assert(empty.ok && empty.terminal && !empty.emitted && !empty.committed);
}

int main() {
    staged_rounds();
    admitted_feature_window();
    end_state_handoff();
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
    // The same idempotent CPU publication hook is used by explicit finish
    // and by owning-session destruction (retire, q1 fallback, cancellation).
    luce::common::SpecWidthCostMemory costs;
    luce::common::AdaptiveSpecWidth other(3, 2, true);
    other.set_measured_costs({0, 0, 300, 330});
    costs.store(other, 32768);
    DSparkRequestProgress learned(32760, 19, 1000, 3, 2, true);
    learned.width_controller.set_relative_costs({0, 0, 178, 194},
        luce::common::AdaptiveSpecWidth::CostSeed::kShape);
    for (int i = 0; i < 64; ++i) learned.advance_round([&] {
        const int width = i % 2 ? 3 : 2;
        learned.observe_width_costs(width, width, width == 2 ? 178.f : 194.f);
        ++learned.generated; ++learned.position; ++learned.steps;
    });
    const auto before_position = learned.position;
    const auto before_pending = learned.pending_token;
    learned.stop_requested = true; // A cancelled request still has valid prior timings.
    assert(learned.save_width_costs(costs));
    assert(!learned.save_width_costs(costs)); // finish followed by destruction.
    assert(learned.position == before_position && learned.pending_token == before_pending);
    assert(learned.generated == 64 && learned.accepted == 0 && learned.offered == 0);
    luce::common::AdaptiveSpecWidth restored(3, 2, true), isolated(3, 2, true);
    costs.load(restored, 32760);
    costs.load(isolated, 32768);
    assert(restored.measured_costs()[2] == 178.f && restored.measured_costs()[3] == 194.f);
    assert(isolated.measured_costs()[2] == 300.f && isolated.measured_costs()[3] == 330.f);
    // No completed round: neither cancellation nor an initialization failure
    // may replace a learned bucket with seeds/empty measurements.
    assert(!cancelled.save_width_costs(costs));
    assert(!throwing.save_width_costs(costs));
    DSparkRequestProgress forced(32760, 1, 10, 3, 2, true);
    costs.load(forced.width_controller, 32760);
    forced.advance_round([&] { ++forced.steps; ++forced.generated; ++forced.position; });
    assert(!forced.save_width_costs(costs)); // Loaded costs are not new observations.
    costs.load(restored, 32760);
    assert(restored.measured_costs()[2] == 178.f);
    std::cout << "PASS DSpark extracted request state, bounded rounds, interleaving, terminal/error lifecycle\n";
}
