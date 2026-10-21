#pragma once

#include "common/official_fp4_index.h"
#include "deepseek4/expert_candidate_store.h"
#include "deepseek4/expert_restart_attempts.h"
#include "deepseek4/expert_sample_candidate.h"
#include <cassert>
#include <cmath>
#include <fstream>
#include <random>
#include <unistd.h>

namespace ds41_fixture {
namespace quant = luce::deepseek4::quantization;
namespace maintenance = luce::deepseek4::maintenance;

struct CandidateRestartFixture {
    static constexpr size_t dim = 256;
    std::array<std::vector<uint8_t>, 3> packed, scales;
    quant::NativeExpert official;
    quant::CompactExpert baseline;
    quant::Provenance source;

    CandidateRestartFixture() {
        std::mt19937 random(495);
        source.layer = 0;
        source.expert = 0;
        std::string identity;
        for (size_t part = 0; part < 3; ++part) {
            packed[part].resize(dim * dim / 2);
            scales[part].resize(dim * dim / 32, 121);
            for (auto &value : packed[part]) value = uint8_t(random());
            official[part] = {dim, dim, packed[part], scales[part]};
            baseline[part] = quant::CompactProjection(part == 2 ? 10 : 16, dim, dim);
            baseline[part].payload.resize(dim * baseline[part].row_bytes());
            source.official_component_hashes[part] =
                ds41_official::detail::sha256(packed[part].data(), packed[part].size());
            source.official_component_hashes[part + 3] =
                ds41_official::detail::sha256(scales[part].data(), scales[part].size());
            source.incumbent_component_hashes[part] = ds41_official::detail::sha256(
                baseline[part].payload.data(), baseline[part].payload.size());
        }
        for (const auto &hash : source.official_component_hashes) identity += hash;
        source.source_identity = ds41_official::detail::sha256(identity.data(), identity.size());
    }
    static maintenance::Sample sample(uint64_t request) {
        auto input = std::make_shared<std::vector<float>>(dim);
        for (size_t i = 0; i < dim; ++i)
            (*input)[i] = std::sin(float(i * 13 + request)) * .5f;
        maintenance::Sample result;
        result.layer = result.expert = 0;
        result.request_hash = request;
        result.position = request * 2;
        result.precision_epoch = 1;
        result.split = maintenance::request_split(request);
        result.routing = .2f;
        result.values = input->data();
        result.width = dim;
        result.backing = std::move(input);
        return result;
    }
    static std::pair<maintenance::SampleBatch, maintenance::SampleBatch> cohorts(bool fresh) {
        const uint64_t base = fresh ? 100 : 0;
        maintenance::SampleBatch current{0, 0, fresh ? 4u : 2u, {}},
                                 older{0, 0, fresh ? 3u : 1u, {}};
        for (uint64_t request : {base + 1, base + 2, base + 5, base + 10})
            current.samples.push_back(sample(request));
        for (uint64_t request : {base + 15, base + 20}) older.samples.push_back(sample(request));
        return {std::move(current), std::move(older)};
    }
};

struct RestartRecord {
    pid_t producer = 0;
    uint64_t generation = 0;
    std::string id, calibration, current, older;
    static RestartRecord read(const std::filesystem::path &directory) {
        RestartRecord result;
        std::ifstream input(directory / "producer.txt");
        input >> result.producer >> result.generation >> result.id >> result.calibration
              >> result.current >> result.older;
        assert(input && result.id.size() == 64);
        return result;
    }
    void write(const std::filesystem::path &directory) const {
        std::ofstream output(directory / "producer.txt");
        output << producer << ' ' << generation << ' ' << id << ' ' << calibration << ' '
               << current << ' ' << older << '\n';
        assert(output.good());
    }
};

inline RestartRecord produce_restart_candidate(const std::filesystem::path &directory) {
    CandidateRestartFixture fixture;
    auto state = std::make_shared<maintenance::IdleState>();
    state->generation = uint64_t(getpid());
    const maintenance::IdleLease idle(state, state->generation.load());
    auto [current, older] = fixture.cohorts(false);
    auto candidate = quant::evaluate_samples(fixture.official, fixture.baseline, current, older, idle);
    assert(candidate && candidate->accepted);
    auto provenance = fixture.source;
    provenance.generation = idle.generation();
    provenance.calibration_hash = candidate->calibration_hash;
    provenance.current_hash = candidate->current_hash;
    provenance.older_hash = candidate->older_hash;
    const auto id = quant::save_candidate(directory, *candidate, provenance, [] { return true; });
    RestartRecord record{getpid(), idle.generation(), id, candidate->calibration_hash,
                         candidate->current_hash, candidate->older_hash};
    record.write(directory);
    return record;
}
} // namespace ds41_fixture
