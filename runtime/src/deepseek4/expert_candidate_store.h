#pragma once
#include "expert_candidate_eval.h"
#include <filesystem>

namespace luce::deepseek4::quantization {
struct Provenance {
    int layer = -1, expert = -1;
    uint64_t generation = 0;
    std::string source_identity, calibration_hash, current_hash, older_hash;
    std::array<std::string, 6> official_component_hashes;
    std::array<std::string, 3> incumbent_component_hashes;
};
// Worker-only atomic immutable sidecars. Hash binds ALL official components,
// incumbent payloads, calibration and independent evaluation cohort identities.
std::string save_candidate(const std::filesystem::path &root, const Candidate &, const Provenance &,
                           const Checkpoint &, uint64_t max_store_bytes = uint64_t(8) << 30);
// Returns authenticated bytes with accepted=false, regardless of old evidence.
// Only current-run revalidation may restore local acceptance.
Candidate load_candidate(const std::filesystem::path &root, const std::string &id,
                         const Provenance &expected, const Checkpoint &,
                         std::pmr::memory_resource *resource = std::pmr::get_default_resource());
struct StoredCandidate {
    std::string id;
    Provenance provenance;
};
// Metadata-only discovery visits at most1024 directory entries (filesystem
// order). Ordering is deterministic ONLY within that visited subset; no global
// recency/determinism claim above the scan bound. Pending/mismatched ignored.
std::vector<StoredCandidate> discover_candidates(const std::filesystem::path &,
                                                 const Provenance &source_and_incumbent,
                                                 const Checkpoint &, size_t maximum = 8);
std::string sample_digest(std::span<const WeightedSample>);
std::string activation_digest(std::span<const float>);
} // namespace luce::deepseek4::quantization
