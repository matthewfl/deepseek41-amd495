#pragma once
#include "expert_candidate_eval.h"
#include "expert_maintenance.h"
#include <optional>
#include <filesystem>

namespace luce::deepseek4::quantization {
// Invoked only by the idle worker after source/incumbent byte admission. The
// older heldout batch must be a previously frozen generation, not calibration.
std::optional<Candidate>
evaluate_samples(const NativeExpert &official, const CompactExpert &incumbent,
                 const maintenance::SampleBatch &current, const maintenance::SampleBatch &older,
                 const maintenance::IdleLease &idle, float clamp = 10.f,
                 std::pmr::memory_resource *resource = std::pmr::get_default_resource(),
                 Candidate *stored = nullptr);
struct StoredCandidate;
struct Provenance;
// Production restart path: authenticated historical bytes are proposals only.
// Always recompute current-run/older-anchor metrics through evaluate_samples.
std::optional<Candidate>
revalidate_stored_candidate(const std::filesystem::path &directory, const StoredCandidate &,
                            const Provenance &current_source, const NativeExpert &official,
                            const CompactExpert &incumbent, const maintenance::SampleBatch &current,
                            const maintenance::SampleBatch &older,
                            const maintenance::IdleLease &idle, float clamp = 10.f,
                            std::pmr::memory_resource *resource = std::pmr::get_default_resource());
} // namespace luce::deepseek4::quantization
