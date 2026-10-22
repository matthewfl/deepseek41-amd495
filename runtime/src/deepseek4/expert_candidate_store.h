#pragma once
#include "expert_candidate_eval.h"
#include <filesystem>
#include <optional>
#include <functional>
#include "expert_rollback.h"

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
    bool historical_restore = false; // Only authenticated rollback selection.
};
// Metadata-only discovery is bounded to1024 filesystem entries per slice.
// Ordering is deterministic within each visited subset, not globally recent.
// Pending/mismatched entries are ignored; production retains a cursor to resume.
using RollbackRecoveryObserver = std::function<void(int layer, int expert,
                                                     const RollbackRecoveryInfo &)>;
struct CandidateDiscoverySlice;
// One admitted maintenance owner retains this cursor across bounded slices.
// It owns directory iteration metadata only, never candidate payloads.
class CandidateDiscoveryCursor {
    std::filesystem::directory_iterator next_;
    std::filesystem::path root_;
    Provenance binding_;
    bool started_ = false;
    friend CandidateDiscoverySlice discover_candidate_slice(
        CandidateDiscoveryCursor &, const std::filesystem::path &, const Provenance &,
        const Checkpoint &, size_t, const RollbackRecoveryObserver &);
public:
    CandidateDiscoveryCursor() = default;
    CandidateDiscoveryCursor(CandidateDiscoveryCursor &&) = default;
    CandidateDiscoveryCursor &operator=(CandidateDiscoveryCursor &&) = default;
    CandidateDiscoveryCursor(const CandidateDiscoveryCursor &) = delete;
    CandidateDiscoveryCursor &operator=(const CandidateDiscoveryCursor &) = delete;
};
struct CandidateDiscoverySlice {
    std::vector<StoredCandidate> candidates;
    size_t entries_scanned = 0;
    bool scan_complete = false;
    std::string error;
};
// At most1024 entries per call. Source changes restart the scan; reaching the
// actual end completes a sweep. The next call begins a new sweep, so artifacts
// published while scanning become visible without an unbounded directory walk.
CandidateDiscoverySlice discover_candidate_slice(
    CandidateDiscoveryCursor &, const std::filesystem::path &, const Provenance &,
    const Checkpoint &, size_t maximum = 8, const RollbackRecoveryObserver & = {});
// Compatibility one-shot slice. Long-lived maintenance uses the resumable API.
std::vector<StoredCandidate> discover_candidates(const std::filesystem::path &,
                                                 const Provenance &source_and_incumbent,
                                                 const Checkpoint &, size_t maximum = 8,
                                                 const RollbackRecoveryObserver & = {});
// Historical restore authenticates original manifest evidence and official source,
// but deliberately does not grant fresh local quality approval.
Candidate load_historical_candidate(const std::filesystem::path &, const std::string &,
                                    const Provenance &source_binding, const Checkpoint &,
                                    std::pmr::memory_resource * = std::pmr::get_default_resource());
void write_rollback_selection(const std::filesystem::path &, int layer, int expert,
                              uint64_t generation, const std::string &source,
                              const std::string &current, const std::string &target, bool committed,
                              const Checkpoint &, bool aborted = false);
std::optional<std::string> rollback_selected_candidate(const std::filesystem::path &, int layer,
                                                       int expert, const std::string &source,
                                                       const Checkpoint &);
bool candidate_quarantined(const std::filesystem::path &, const std::string &id, int layer,
                           int expert, const std::string &source, const Checkpoint &,
                           const RollbackRecoveryObserver & = {});
std::string sample_digest(std::span<const WeightedSample>);
std::string activation_digest(std::span<const float>);
} // namespace luce::deepseek4::quantization
