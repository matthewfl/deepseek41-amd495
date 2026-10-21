#include "expert_sample_candidate.h"
#include "expert_candidate_store.h"
#include <algorithm>
#include <set>
#include <stdexcept>

namespace luce::deepseek4::quantization {
std::optional<Candidate> evaluate_samples(const NativeExpert &w, const CompactExpert &incumbent,
                                          const maintenance::SampleBatch &current,
                                          const maintenance::SampleBatch &older,
                                          const maintenance::IdleLease &idle, float clamp,
                                          std::pmr::memory_resource *resource, Candidate *stored) {
    idle.checkpoint();
    if (current.layer < 0 || current.layer >= 40 || current.expert < 0 || current.expert >= 384 ||
        older.layer != current.layer || older.expert != current.expert ||
        older.generation >= current.generation)
        throw std::invalid_argument("frozen older expert cohort required");
    std::vector<WeightedSample> training, validation, old_validation;
    std::array<std::set<uint64_t>, 3> requests;
    auto collect = [&](const maintenance::SampleBatch &batch, bool old) {
        for (const auto &s : batch.samples) {
            idle.checkpoint();
            if (s.layer != batch.layer || s.expert != batch.expert || !s.backing || !s.values ||
                s.width != w[0].cols || s.split != maintenance::request_split(s.request_hash))
                throw std::invalid_argument("immutable sample provenance/split mismatch");
            if (old && s.split != maintenance::SampleSplit::validation)
                continue;
            const int group = old ? 2 : (s.split == maintenance::SampleSplit::train ? 0 : 1);
            auto &dest = old ? old_validation : (group == 0 ? training : validation);
            // Hard snapshot bound: references remain pinned upstream; these
            // worker-owned F32 copies are at most192×5120×4 (~3.75MiB).
            if (dest.size() >= 64)
                continue;
            requests[group].insert(s.request_hash);
            dest.push_back({{s.values, s.values + s.width},
                            s.routing,
                            std::to_string(s.request_hash),
                            s.position,
                            s.precision_epoch});
        }
    };
    collect(current, false);
    collect(older, true);
    // Duplicate activation bytes do not become independent evidence merely
    // because a repeated prompt received a new opaque request id. Give frozen
    // validation precedence, then current validation, and calibration last.
    std::set<std::string> activations;
    requests = {};
    auto unique = [&](std::vector<WeightedSample> &samples, int group) {
        samples.erase(std::remove_if(samples.begin(), samples.end(),
                                     [&](const auto &s) {
                                         if (!activations.insert(activation_digest(s.input)).second)
                                             return true;
                                         requests[group].insert(std::stoull(s.request_hash));
                                         return false;
                                     }),
                      samples.end());
    };
    unique(old_validation, 2);
    unique(validation, 1);
    unique(training, 0);
    for (const auto &r : requests)
        if (r.size() < 2)
            return std::nullopt;
    for (auto r : requests[0])
        if (requests[1].count(r) || requests[2].count(r))
            throw std::invalid_argument("calibration heldout leakage");
    for (auto r : requests[1])
        if (requests[2].count(r))
            throw std::invalid_argument("older heldout cohort is not independent");
    if (stored) {
        const Checkpoint alive = [&] { return !idle.cancelled(); };
        stored->current = evaluate(w, incumbent, stored->weights, validation, clamp, alive);
        stored->older = evaluate(w, incumbent, stored->weights, old_validation, clamp, alive);
        stored->current_prefill = evaluate(w, incumbent, stored->weights, validation, clamp, alive,
                                           CompactArithmetic::prefill_bf16_mmb);
        stored->older_prefill = evaluate(w, incumbent, stored->weights, old_validation, clamp,
                                         alive, CompactArithmetic::prefill_bf16_mmb);
        // Preserve the calibration identity that actually produced these bytes.
        stored->current_hash = sample_digest(validation);
        stored->older_hash = sample_digest(old_validation);
        stored->accepted = improves(stored->current, stored->older);
        return std::move(*stored);
    }
    return build_candidate(
        w, incumbent, training, validation, old_validation, clamp,
        [&] { return !idle.cancelled(); }, 2, resource);
}
std::optional<Candidate> revalidate_stored_candidate(
    const std::filesystem::path &directory, const StoredCandidate &saved,
    const Provenance &current_source, const NativeExpert &official, const CompactExpert &incumbent,
    const maintenance::SampleBatch &current, const maintenance::SampleBatch &older,
    const maintenance::IdleLease &idle, float clamp, std::pmr::memory_resource *resource) {
    idle.checkpoint();
    const auto &p = saved.provenance;
    if (p.layer != current.layer || p.expert != current.expert || p.layer != current_source.layer ||
        p.expert != current_source.expert || p.source_identity != current_source.source_identity ||
        p.official_component_hashes != current_source.official_component_hashes ||
        (!saved.historical_restore &&
         p.incumbent_component_hashes != current_source.incumbent_component_hashes))
        throw std::runtime_error("restart current source/incumbent mismatch");
    auto restored = saved.historical_restore ? load_historical_candidate(
                                                   directory, saved.id, current_source,
                                                   [&] { return !idle.cancelled(); }, resource)
                                             : load_candidate(
                                                   directory, saved.id, saved.provenance,
                                                   [&] { return !idle.cancelled(); }, resource);
    if (restored.accepted)
        throw std::logic_error("restored bytes carry stale approval");
    for (size_t p = 0; p < 3; ++p)
        if (restored.weights[p].type != incumbent[p].type ||
            restored.weights[p].rows != incumbent[p].rows ||
            restored.weights[p].cols != incumbent[p].cols)
            throw std::runtime_error("restart candidate geometry mismatch");
    return evaluate_samples(official, incumbent, current, older, idle, clamp, resource, &restored);
}
} // namespace luce::deepseek4::quantization
