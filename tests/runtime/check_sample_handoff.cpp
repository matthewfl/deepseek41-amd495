#include "deepseek4/expert_sample_journal.h"
#include "deepseek4/expert_sample_worker.h"
#include "deepseek4/expert_candidate_store.h"
#include "deepseek4/expert_quantizer.h"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <random>
#include <unistd.h>

using namespace luce::deepseek4;

int main() {
    using namespace maintenance;
    // Every short request contributes its first actual decode input; long
    // requests retain the same bounded rate and two-record device ring.
    for (uint64_t length : {1, 2, 15, 31, 32, 33, 65}) {
        unsigned captures = 0;
        for (uint64_t sequence = 1; sequence <= length; ++sequence) {
            if (ds41_sample_serial_due(sequence, 32)) {
                assert(ds41_sample_serial_slot(sequence, 32) < DS41_SAMPLE_SLOTS);
                ++captures;
            }
        }
        assert(captures == 1 + (length - 1) / 32);
    }
    assert(!ds41_sample_serial_due(0, 32));
    assert(!ds41_sample_serial_due(1, 0));
    SampleJournalCursor cursor;
    ds41_sample_tail tail{};
    tail.magic = DS41_SAMPLE_MAGIC;
    tail.request_hash = 10;
    tail.base_position = 65536;
    tail.counter = 1;
    tail.records[0].sequence = 1;
    tail.records[0].request_hash = 10;
    tail.records[0].position = 65536;
    unsigned offered = 0;
    auto count = [&](uint64_t generation, const ds41_sample_record &record) {
        assert(generation == record.request_hash);
        ++offered;
    };
    consume_sample_records(tail, false, 10, 10, cursor, count);
    consume_sample_records(tail, false, 10, 10, cursor, count);
    assert(offered == 1); // completed readbacks are consumed exactly once
    tail.request_hash = tail.records[0].request_hash = 15;
    consume_sample_records(tail, false, 10, 10, cursor, count);
    assert(offered == 1); // stale/unrelated readback identity is rejected
    consume_sample_records(tail, false, 15, 15, cursor, count);
    assert(offered == 2); // next request sequence starts at one again

    tail.counter = 2;
    tail.records[0].sequence = 2;
    tail.records[0].position = tail.base_position + 7;
    consume_sample_records(tail, false, 15, 15, cursor, count);
    assert(offered == 3); // accepted KV can advance past discarded observations
    tail.counter = 3;
    tail.records[0].sequence = 3;
    tail.records[0].position = tail.base_position - 1;
    consume_sample_records(tail, false, 15, 15, cursor, count);
    assert(offered == 3); // stale positions still cannot enter the current cohort

    // Feed the same production journal consumer into the real pinned worker,
    // then run the real compact quantizer and artifact store on a tiny expert.
    // This is expert-output error testing, with no full-model/token-rank gate.
    constexpr size_t dim = 256;
    using namespace quantization;
    std::array<std::vector<uint8_t>, 3> weights, scales;
    NativeExpert native;
    CompactExpert incumbent;
    std::mt19937 random(495);
    for (int part = 0; part < 3; ++part) {
        weights[part].resize(dim * dim / 2);
        scales[part].resize(dim * dim / 32, 121);
        for (auto &value : weights[part]) value = uint8_t(random());
        native[part] = {dim, dim, weights[part], scales[part]};
        incumbent[part] = CompactProjection(part == 2 ? 10 : 16, dim, dim);
        incumbent[part].payload.resize(dim * incumbent[part].row_bytes());
    }
    char directory[] = "/tmp/ds41-observed-candidate-XXXXXX";
    assert(mkdtemp(directory));
    struct Cleanup {
        const char *directory;
        ~Cleanup() { std::filesystem::remove_all(directory); }
    } cleanup{directory};
    auto state = std::make_shared<IdleState>();
    state->foreground = 1;
    std::atomic<bool> accepted{false};
    SampleWorker worker(state);
    worker.set_evaluator([&](const SampleBatch &batch, const IdleLease &lease) {
        std::vector<WeightedSample> train, current, older;
        for (const auto &sample : batch.samples) {
            WeightedSample converted;
            converted.request_hash = std::to_string(sample.request_hash);
            converted.routing = sample.routing;
            converted.input.assign(sample.values, sample.values + dim);
            if (sample.request_hash == 10 || sample.request_hash == 15)
                older.push_back(std::move(converted));
            else if (sample.split == SampleSplit::validation)
                current.push_back(std::move(converted));
            else
                train.push_back(std::move(converted));
        }
        if (train.size() < 2 || current.size() < 2 || older.size() < 2) return false;
        auto alive = [&] { return !lease.cancelled(); };
        auto candidate = build_candidate(native, incumbent, train, current, older, 10, alive);
        assert(candidate.accepted);
        assert(candidate.current.candidate.nmse() < candidate.current.incumbent.nmse());
        assert(candidate.older.candidate.nmse() < candidate.older.incumbent.nmse());
        Provenance provenance;
        provenance.layer = batch.layer;
        provenance.expert = batch.expert;
        provenance.generation = batch.generation;
        provenance.source_identity = std::string(64, 'a');
        provenance.calibration_hash = candidate.calibration_hash;
        provenance.current_hash = candidate.current_hash;
        provenance.older_hash = candidate.older_hash;
        provenance.official_component_hashes.fill(std::string(64, 'e'));
        provenance.incumbent_component_hashes.fill(std::string(64, 'f'));
        const auto id = save_candidate(directory, candidate, provenance, alive);
        const auto discovered = discover_candidates(directory, provenance, alive);
        assert(discovered.size() == 1 && discovered[0].id == id);
        const auto restored = load_candidate(directory, id, provenance, alive);
        for (int part = 0; part < 3; ++part)
            assert(restored.weights[part].payload == candidate.weights[part].payload);
        accepted.store(true);
        return true;
    });
    SampleJournalCursor actual_cursor;
    for (uint64_t request : {10, 15, 1, 2, 20, 25}) {
        ds41_sample_tail observed{};
        observed.magic = DS41_SAMPLE_MAGIC;
        observed.request_hash = request;
        observed.counter = 1;
        observed.base_position = 65536;
        auto &record = observed.records[0];
        record.sequence = 1;
        record.request_hash = request;
        record.position = 65536;
        for (int route = 0; route < DS41_SAMPLE_ROUTES; ++route) record.ids[route] = -1;
        record.ids[0] = 0;
        record.routing[0] = .2f;
        for (size_t value = 0; value < DS41_SAMPLE_WIDTH; ++value)
            record.values[value] = std::sin(float(value * 13 + request)) * .5f;
        consume_sample_records(observed, false, request, request, actual_cursor,
            [&](uint64_t generation, const ds41_sample_record &sample) {
                // Producer is intentionally lossy under contention. A CPU test
                // can retry its synthetic record; inference never retries.
                while (!worker.offer(0, generation, sample)) std::this_thread::yield();
            });
    }
    state->foreground = 0;
    ++state->generation;
    worker.wake();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!accepted.load() && !worker.failed() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(accepted.load());
    assert(worker.offered() == 6);
    assert(worker.evaluation_errors() == 0 && !worker.failed());
}
