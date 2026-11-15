#include "expert_maintenance_bridge.h"
#include "expert_sample_export.h"
#ifndef DS41_MAINTENANCE_REGISTRY_HEADER
#define DS41_MAINTENANCE_REGISTRY_HEADER "adaptive_mixed_registry.h"
#endif
#include DS41_MAINTENANCE_REGISTRY_HEADER
#include "expert_quantizer_source.h"
#include "expert_restart_attempts.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>

namespace luce::deepseek4::maintenance {
namespace {
struct Frozen {
    SampleBatch batch;
    uint64_t use = 0;
    quantization::CandidateDiscoveryCursor discovery;
    std::string discovery_error;
};
struct WorkerBridge {
    AdaptiveMixedRegistry &registry;
    std::shared_ptr<const ds41_official::Index> index;
    IncumbentProvider provider;
    std::string directory;
    float clamp;
    std::map<std::pair<int, int>, Frozen> older;
    uint64_t clock = 0;
    quantization::RestartQuarantine restart_quarantine{};
    std::shared_ptr<std::mutex> job_mutex = std::make_shared<std::mutex>();
    bool evaluate(const SampleBatch &batch, const IdleLease &lease) {
        std::unique_lock<std::mutex> job_lock(*job_mutex, std::try_to_lock);
        if (!job_lock)
            return false;
        lease.checkpoint();
        export_calibration_samples(batch, lease);
        const auto key = std::make_pair(batch.layer, batch.expert);
        auto found = older.find(key);
        if (found == older.end()) {
            std::set<uint64_t> requests;
            std::set<std::string> activations;
            SampleBatch frozen;
            frozen.layer = batch.layer;
            frozen.expert = batch.expert;
            frozen.generation = batch.generation;
            for (const auto &s : batch.samples)
                if (s.split == SampleSplit::validation) {
                    if (s.split != request_split(s.request_hash) || !s.backing || !s.values)
                        throw std::invalid_argument("frozen sample provenance");
                    if (!requests.count(s.request_hash) && requests.size() >= 2)
                        continue;
                    if (!activations.insert(quantization::activation_digest({s.values, s.width}))
                             .second)
                        continue;
                    requests.insert(s.request_hash);
                    if (frozen.samples.size() < 4)
                        frozen.samples.push_back(s);
                }
            if (requests.size() < 2) {
                registry.record_maintenance_verdict(batch.layer, batch.expert,
                                                    "waiting_older_validation");
                std::fprintf(stderr,
                             "[ds41-requantize] layer=%d expert=%d waiting "
                             "older_validation_requests=%zu required=2 samples=%zu\n",
                             batch.layer, batch.expert, requests.size(), batch.samples.size());
                return false;
            }
            if (older.size() >= 8) {
                auto victim =
                    std::min_element(older.begin(), older.end(), [](const auto &a, const auto &b) {
                        return a.second.use < b.second.use;
                    });
                older.erase(victim);
            }
            older.emplace(key, Frozen{std::move(frozen), ++clock, {}, {}});
            registry.record_maintenance_verdict(batch.layer, batch.expert, "older_cohort_frozen");
            std::fprintf(stderr,
                         "[ds41-requantize] layer=%d expert=%d froze independent "
                         "older validation cohort\n",
                         batch.layer, batch.expert);
            return false;
        }
        auto &old = found->second;
        old.use = ++clock;
        std::set<uint64_t> old_requests, train_requests, new_validation;
        for (const auto &s : old.batch.samples)
            old_requests.insert(s.request_hash);
        SampleBatch current;
        current.layer = batch.layer;
        current.expert = batch.expert;
        current.generation = batch.generation;
        for (const auto &s : batch.samples) {
            if (old_requests.count(s.request_hash))
                continue;
            if (s.split == SampleSplit::train)
                train_requests.insert(s.request_hash);
            else
                new_validation.insert(s.request_hash);
            current.samples.push_back(s);
        }
        if (current.generation <= old.batch.generation || train_requests.size() < 2 ||
            new_validation.size() < 2) {
            registry.record_maintenance_verdict(batch.layer, batch.expert, "waiting_fresh_cohorts");
            std::fprintf(stderr,
                         "[ds41-requantize] layer=%d expert=%d waiting train_requests=%zu "
                         "validation_requests=%zu required_each=2 generation=%llu "
                         "older_generation=%llu samples=%zu\n",
                         batch.layer, batch.expert, train_requests.size(), new_validation.size(),
                         static_cast<unsigned long long>(current.generation),
                         static_cast<unsigned long long>(old.batch.generation),
                         current.samples.size());
            return false;
        }
        lease.checkpoint();
        // Provider must lease before copying, including fragmented VMM groups.
        IncumbentLease incumbent;
        try {
            incumbent = provider(batch.layer, batch.expert);
        } catch (const AdaptiveMixedRegistry::CapacityDeferred &error) {
            // IQ1/native tiers and sources without a CPU/FD lease cannot use
            // this IQ2/Q2 evaluator. Do not retain the bounded focus bank while
            // no supported incumbent is available.
            std::fprintf(stderr, "[ds41-requantize] layer=%d expert=%d focus deferred: %s\n",
                         batch.layer, batch.expert, error.what());
            return true;
        }
        if (!incumbent.owner)
            throw std::runtime_error("maintenance incumbent strong lease missing");
        std::array<quantization::IncumbentView, 3> views;
        for (int p = 0; p < 3; ++p) {
            const auto &s = incumbent.parts[p];
            if ((!s.data && !s.read) || !s.bytes)
                throw std::invalid_argument("maintenance incumbent bytes missing");
            views[p] = {
                s.type,
                s.rows,
                s.cols,
                s.read ? std::span<const uint8_t>{}
                       : std::span<const uint8_t>{static_cast<const uint8_t *>(s.data), s.bytes},
                s.read,
                s.bytes};
        }
        const auto workspace = lease.workspace_bank();
        if (!workspace)
            throw IdleCancelled();
        auto job = quantization::prepare_source(
            *index, batch.layer, batch.expert, views, [&] { return !lease.cancelled(); },
            workspace);
        // Source key deliberately excludes historical cohort IDs. Quarantine is
        // process-local and changes when official or incumbent bytes change.
        std::string source_bytes = job->provenance.source_identity;
        source_bytes += std::to_string(batch.layer) + ":" + std::to_string(batch.expert) + ":";
        for (const auto &hash : job->provenance.official_component_hashes)
            source_bytes += hash;
        for (const auto &hash : job->provenance.incumbent_component_hashes)
            source_bytes += hash;
        const auto source_key =
            ds41_official::detail::sha256(source_bytes.data(), source_bytes.size());
        auto discovery = quantization::discover_candidate_slice(
            old.discovery,
            directory, job->provenance, [&] { return !lease.cancelled(); }, 8,
            [&](int layer, int expert, const RollbackRecoveryInfo &evidence) {
                registry.record_rollback_recovery(layer, expert, evidence);
            });
        if (!discovery.error.empty()) {
            if (old.discovery_error != discovery.error)
                std::fprintf(stderr, "[ds41-requantize] layer=%d expert=%d discovery_error=%s\n",
                             batch.layer, batch.expert, discovery.error.c_str());
            old.discovery_error = discovery.error;
            registry.record_maintenance_verdict(batch.layer, batch.expert, "restart_discovery_error");
            return false;
        }
        old.discovery_error.clear();
        auto saved = std::move(discovery.candidates);
        const auto selected=quantization::rollback_selected_candidate(directory,batch.layer,batch.expert,
            index->source_identity,[&]{return !lease.cancelled();});
        if(selected && !selected->empty()) {
            saved.erase(std::remove_if(saved.begin(),saved.end(),[&](const auto &entry){return entry.id==*selected;}),saved.end());
            saved.insert(saved.begin(),quantization::StoredCandidate{*selected,job->provenance,true});
            if(saved.size()>8)saved.resize(8);
        }
        auto choice = quantization::try_restart_proposals(
            saved, source_key, restart_quarantine,
            [&](const quantization::StoredCandidate &proposal) {
                return quantization::revalidate_stored_candidate(
                    directory, proposal, job->provenance, job->official, job->incumbent, current,
                    old.batch, lease, clamp, job->arena->resource());
            },
            [&] {
                // The attempt helper has destroyed the rejected candidate first.
                // Keep the original strong IncumbentLease, never two64MiB arenas.
                job.reset();
                lease.checkpoint();
                job = quantization::prepare_source(
                    *index, batch.layer, batch.expert, views, [&] { return !lease.cancelled(); },
                    workspace);
            },
            [&](const quantization::StoredCandidate &proposal, const std::exception &error) {
                registry.record_maintenance_verdict(batch.layer, batch.expert,
                                                    "restart_sidecar_rejected");
                std::fprintf(stderr,
                             "[ds41-requantize] restart=%s quarantined source=%s error=%s\n",
                             proposal.id.c_str(), source_key.c_str(), error.what());
            });
        if (choice.waiting_for_samples)
            return false;
        if (!choice.candidate && !discovery.scan_complete) {
            registry.record_maintenance_verdict(batch.layer, batch.expert, "restart_discovery_pending");
            throw IdleContinuation(); // Unwind scratch, then schedule a bounded idle retry.
        }
        std::string reused_id = std::move(choice.id);
        std::optional<quantization::Candidate> candidate = std::move(choice.candidate);
        if (candidate)
            candidate->resource_owner = job->arena;
        else
            candidate = quantization::evaluate_job(*job, current, old.batch, lease, clamp);
        if (!reused_id.empty() && candidate)
            std::fprintf(stderr,
                         "[ds41-requantize] restart=%s calibration=%s new_current=%s "
                         "new_older=%s\n",
                         reused_id.c_str(), candidate->calibration_hash.c_str(),
                         candidate->current_hash.c_str(), candidate->older_hash.c_str());
        if (!reused_id.empty())
            registry.record_maintenance_verdict(
                batch.layer, batch.expert,
                candidate && candidate->accepted ? "restart_revalidated" : "restart_rejected");
        if (!candidate)
            return false;
        // Conservative error across both independent heldout cohorts.
        registry.record_compact_error(batch.layer, batch.expert, incumbent.version,
            std::max(candidate->current.incumbent.nmse(), candidate->older.incumbent.nmse()));
        registry.record_maintenance_verdict(
            batch.layer, batch.expert, candidate->accepted ? "accepted_local" : "rejected_local",
            candidate->current.incumbent.nmse(), candidate->current.candidate.nmse(),
            candidate->older.incumbent.nmse(), candidate->older.candidate.nmse());
        std::fprintf(stderr,
                     "[ds41-requantize] layer=%d expert=%d accepted=%d "
                     "current_incumbent_nmse=%.9g current_candidate_nmse=%.9g "
                     "older_incumbent_nmse=%.9g older_candidate_nmse=%.9g "
                     "quality_approved=0\n",
                     batch.layer, batch.expert, int(candidate->accepted),
                     candidate->current.incumbent.nmse(), candidate->current.candidate.nmse(),
                     candidate->older.incumbent.nmse(), candidate->older.candidate.nmse());
        std::fprintf(stderr,
                     "[ds41-requantize] layer=%d expert=%d prefill_bf16_diagnostic "
                     "current_incumbent_nmse=%.9g current_candidate_nmse=%.9g "
                     "older_incumbent_nmse=%.9g older_candidate_nmse=%.9g "
                     "native_kernel_oracle_pending=1\n",
                     batch.layer, batch.expert, candidate->current_prefill.incumbent.nmse(),
                     candidate->current_prefill.candidate.nmse(),
                     candidate->older_prefill.incumbent.nmse(),
                     candidate->older_prefill.candidate.nmse());
        if (!candidate->accepted)
            return true;
        lease.checkpoint();
        const auto id = reused_id.empty()
                            ? quantization::save_candidate(directory, *candidate, job->provenance,
                                                           [&] { return !lease.cancelled(); })
                            : reused_id;
        lease.checkpoint();
        std::array<size_t, 3> bytes{};
        for (int p = 0; p < 3; ++p)
            bytes[p] = candidate->weights[p].payload.size();
        const auto charged = common::PinnedExpertStorage::charged_size(bytes);
        if (!registry.request_compact_capacity(batch.layer, batch.expert, incumbent.version,
                                               charged)) {
            registry.record_maintenance_verdict(batch.layer, batch.expert, "capacity_deferred");
            std::fprintf(stderr,
                         "[ds41-requantize] layer=%d expert=%d sidecar=%s capacity_deferred=%zu "
                         "(baseline retained; owner retirement pending)\n",
                         batch.layer, batch.expert, id.c_str(), charged);
            return false; // Keep focus; persisted proposal is revalidated on retry.
        }
        std::shared_ptr<common::PinnedExpertStorage> storage;
        try {
            storage = common::PinnedExpertStorage::allocate_and_fill(
                registry.candidate_budget(), bytes,
                [&](size_t part, void *destination, size_t count) {
                    lease.checkpoint();
                    std::memcpy(destination, candidate->weights[part].payload.data(), count);
                });
        } catch (const common::PinnedExpertBudget::CapacityDeferred &) {
            registry.record_maintenance_verdict(batch.layer, batch.expert, "capacity_deferred");
            return false; // Concurrent native allocation: no overflow or poison.
        } catch (...) {
            registry.complete_compact_capacity(batch.layer, batch.expert, incumbent.version);
            throw;
        }
        registry.complete_compact_capacity(batch.layer, batch.expert, incumbent.version);
        lease.checkpoint();
        const bool queued = registry.submit_compact_candidate(
            batch.layer, batch.expert, std::move(storage), incumbent.version, id,
            std::max(candidate->current.candidate.nmse(), candidate->older.candidate.nmse()));
        registry.record_maintenance_verdict(
            batch.layer, batch.expert, queued ? "candidate_queued" : "queue_deferred",
            candidate->current.incumbent.nmse(), candidate->current.candidate.nmse(),
            candidate->older.incumbent.nmse(), candidate->older.candidate.nmse());
        std::fprintf(stderr,
                     "[ds41-requantize] layer=%d expert=%d sidecar=%s queued=%d "
                     "(owner publication pending)\n",
                     batch.layer, batch.expert, id.c_str(), int(queued));
        return queued;
    }
};
} // namespace
void configure_expert_maintenance(AdaptiveMixedRegistry &registry,
                                  std::shared_ptr<const ds41_official::Index> index,
                                  IncumbentProvider provider, std::string directory, float clamp) {
    if (!index || !provider || directory.empty() || !std::isfinite(clamp) || clamp <= 0)
        throw std::invalid_argument("maintenance source/provider/directory/clamp");
    auto state = std::make_shared<WorkerBridge>(WorkerBridge{
        registry, std::move(index), std::move(provider), std::move(directory), clamp, {}});
    registry.configure_rollback_services(
        [state](int layer, int expert, const std::string &id, const IdleLease &lease) {
            lease.checkpoint();
            std::unique_lock<std::mutex> job_lock(*state->job_mutex, std::try_to_lock);
            if (!job_lock)
                throw AdaptiveMixedRegistry::CapacityDeferred("quantization arena is busy");
            auto arena = std::make_shared<quantization::PinnedQuantArena>(lease.workspace_bank());
            quantization::Provenance binding;
            binding.layer = layer;
            binding.expert = expert;
            binding.source_identity = state->index->source_identity;
            const auto &ranges = state->index->lookup(layer, expert);
            // Authenticate official component contents in the same admitted arena;
            // retain hashes only for this operation, not per expert.
            for (int part = 0; part < 6; ++part) {
                lease.checkpoint();
                std::pmr::vector<uint8_t> bytes(arena->resource());
                bytes.resize(ranges.parts[part].bytes);
                ds41_official::OpenRange source(ranges.parts[part]);
                binding.official_component_hashes[part] =
                    source.read_into(bytes.data(), bytes.size());
            }
            auto candidate = quantization::load_historical_candidate(
                state->directory, id, binding, [&] { return !lease.cancelled(); },
                arena->resource());
            std::array<size_t, 3> bytes{};
            for (int part = 0; part < 3; ++part)
                bytes[part] = candidate.weights[part].payload.size();
            return common::PinnedExpertStorage::allocate_and_fill(
                state->registry.candidate_budget(), bytes,
                [&](size_t part, void *out, size_t count) {
                    lease.checkpoint();
                    std::memcpy(out, candidate.weights[part].payload.data(), count);
                });
        },
        [state](const RollbackStatus &status, const std::string &current, bool committed,
                bool aborted, const IdleLease &lease) {
            quantization::write_rollback_selection(
                state->directory, status.layer, status.expert, status.expected_version,
                state->index->source_identity, current, status.target_id, committed,
                [&] { return !lease.cancelled(); }, aborted);
        });
    registry.set_maintenance_evaluator([state](const SampleBatch &batch, const IdleLease &lease) {
        try {
            return state->evaluate(batch, lease);
        } catch (const IdleCancelled &) {
            state->registry.record_maintenance_verdict(batch.layer, batch.expert, "cancelled");
            throw;
        } catch (const quantization::Cancelled &) {
            state->registry.record_maintenance_verdict(batch.layer, batch.expert, "cancelled");
            // The codec has its own cancellation type. Normalize at this
            // boundary so SampleWorker counts foreground preemption, not errors.
            throw IdleCancelled();
        } catch (const AdaptiveMixedRegistry::CapacityDeferred &error) {
            state->registry.record_maintenance_verdict(batch.layer, batch.expert,
                                                       "capacity_deferred");
            std::fprintf(stderr, "[ds41-requantize] layer=%d expert=%d capacity_deferred=%s\n",
                         batch.layer, batch.expert, error.what());
            return false;
        } catch (const std::exception &error) {
            state->registry.record_maintenance_verdict(batch.layer, batch.expert,
                                                       "maintenance_error");
            std::fprintf(stderr, "[ds41-requantize] layer=%d expert=%d error=%s\n", batch.layer,
                         batch.expert, error.what());
            throw;
        }
    });
}
} // namespace luce::deepseek4::maintenance
