#include "adaptive_mixed_registry.h"
#include <cstring>
namespace luce::deepseek4 {
namespace {
bool terminal(RollbackState s) {
    return s == RollbackState::published || s == RollbackState::cancelled ||
           s == RollbackState::stale || s == RollbackState::failed;
}
} // namespace
void AdaptiveMixedRegistry::configure_rollback_services(
    std::function<std::shared_ptr<Storage>(int, int, const std::string &,
                                           const maintenance::IdleLease &)>
        loader,
    std::function<void(const RollbackStatus &, const std::string &, bool, bool,
                       const maintenance::IdleLease &)>
        writer) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || maintenance_state_->stopping.load())
        throw std::logic_error("rollback services are stopping");
    rollback_loader_ = std::move(loader);
    rollback_writer_ = std::move(writer);
}
ExpertRollbackInfo AdaptiveMixedRegistry::expert_rollback_info(int layer, int expert) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto i = layers_.find(layer);
    if (i == layers_.end() || expert < 0 || expert >= experts_)
        throw std::invalid_argument("rollback expert out of range");
    const auto &h = i->second->rollback_history[expert];
    ExpertRollbackInfo out{i->second->versions[expert], h.available,
                           rollback_artifact_text(h.current), rollback_artifact_text(h.previous), {}, {}};
    if (const auto *record = rollback_recovery_.find(layer, expert)) {
        out.rollback_recovery = RollbackRecoveryInfo{
            rollback_artifact_text(record->source), rollback_artifact_text(record->selected),
            rollback_artifact_text(record->quarantined), record->committed,
            record->selected == h.current, record->discovery_skips,
            record->selected_was_current_at_discovery, record->observed_version};
    }
    const auto &usage = i->second->usage[expert];
    const auto &measurement = usage.promotion;
    out.promotion_policy = ExpertPromotionInfo{
        usage.frequency, promotion_score_locked({layer, expert}),
        promotion_references_.error, promotion_references_.load_ns,
        usage.last_window, measurement.error_version, measurement.load_ns,
        measurement.load_bytes, measurement.compact_error};
    return out;
}
void AdaptiveMixedRegistry::record_rollback_recovery(
        int layer, int expert, const RollbackRecoveryInfo &evidence) {
    if (evidence.source_identity.empty() || evidence.quarantined_id.empty())
        throw std::invalid_argument("rollback discovery identity missing");
    RollbackRecoveryRecord next{layer, expert, rollback_artifact_id(evidence.source_identity),
        rollback_artifact_id(evidence.selected_id), rollback_artifact_id(evidence.quarantined_id),
        evidence.committed, 1};
    if (next.selected == next.quarantined)
        throw std::invalid_argument("recovered rollback selection is quarantined");
    std::lock_guard<std::mutex> lock(mutex_);
    if (layers_.find(layer) == layers_.end() || expert < 0 || expert >= experts_)
        throw std::invalid_argument("rollback discovery expert out of range");
    if (stopping_)
        return;
    const auto &owner = *layers_.at(layer);
    next.observe_current(owner.rollback_history[expert].current, owner.versions[expert]);
    rollback_recovery_.observe(next);
}

std::optional<RollbackStatus> AdaptiveMixedRegistry::expert_rollback_status(uint64_t id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto &op : rollback_operations_)
        if (op.status.operation == id && id)
            return op.status;
    return {};
}
RollbackStatus AdaptiveMixedRegistry::request_expert_rollback(int layer, int expert,
                                                              uint64_t expected) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || maintenance_state_->stopping.load())
        throw std::logic_error("rollback services are stopping");
    auto i = layers_.find(layer);
    if (i == layers_.end() || expert < 0 || expert >= experts_)
        throw std::invalid_argument("rollback expert out of range");
    auto &h = i->second->rollback_history[expert];
    RollbackStatus request;
    request.layer = layer;
    request.expert = expert;
    request.expected_version = expected;
    if (i->second->versions[expert] != expected) {
        request.state = RollbackState::stale;
        return request;
    }
    if (!h.available)
        throw std::invalid_argument("expert has no previous accepted version");
    if (!rollback_loader_ || !rollback_writer_)
        throw std::logic_error("rollback services unavailable");
    for (const auto &op : rollback_operations_)
        if (op.status.operation && (!terminal(op.status.state) || op.abort || op.commit) &&
            op.status.layer == layer && op.status.expert == expert)
            return op.status;
    RollbackOperation *slot = nullptr;
    for (auto &op : rollback_operations_) {
        if (!op.status.operation) {
            slot = &op;
            break;
        }
        if (terminal(op.status.state) && !op.abort && !op.commit &&
            (!slot || op.status.operation < slot->status.operation))
            slot = &op;
    }
    if (!slot)
        throw RollbackQueueFull();
    request.operation = ++rollback_serial_;
    request.target_id = rollback_artifact_text(h.previous);
    *slot = {request, rollback_artifact_text(h.current), false, false};
    wake_.notify_one();
    return request;
}
void AdaptiveMixedRegistry::set_rollback_failure(uint64_t id, RollbackState state,
                                                 const std::string &error) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &op : rollback_operations_)
        if (op.status.operation == id) {
            op.status.state = state;
            op.status.error = error.substr(0, 256);
            if (op.intent && (state == RollbackState::stale || state == RollbackState::cancelled ||
                              state == RollbackState::failed)) {
                op.abort = true;
                op.completion = state;
                op.status.state = RollbackState::persisting;
            }
        }
}
bool AdaptiveMixedRegistry::process_rollback_worker() {
    RollbackOperation job;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ || maintenance_state_->foreground.load() ||
            maintenance_state_->pressure.load())
            return false;
        auto i = std::find_if(
            rollback_operations_.begin(), rollback_operations_.end(), [](const auto &op) {
                return op.status.operation &&
                       (op.commit || op.abort || op.status.state == RollbackState::queued ||
                        op.status.state == RollbackState::capacity_deferred);
            });
        if (i == rollback_operations_.end())
            return false;
        job = *i;
        i->status.state = RollbackState::loading;
    }
    const auto id = job.status.operation;
    maintenance::IdleLease lease(maintenance_state_, maintenance_state_->generation.load());
    try {
        maintenance::IdleEvaluation evaluation(*maintenance_state_);
        lease.checkpoint();
        if (job.commit || job.abort) {
            rollback_writer_(job.status, job.current_id, job.commit, job.abort, lease);
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto &op : rollback_operations_)
                if (op.status.operation == id) {
                    op.commit = false;
                    op.abort = false;
                    op.status.state = job.abort ? job.completion : RollbackState::published;
                    op.status.error.clear();
                }
            return true;
        }
        const auto info = expert_rollback_info(job.status.layer, job.status.expert);
        if (info.version != job.status.expected_version || !info.rollback_available ||
            info.previous_id != job.status.target_id) {
            set_rollback_failure(id, RollbackState::stale, "incumbent changed before restore");
            return true;
        }
        if (!job.intent_durable) {
            // A writer may throw AFTER rename/fsync has made some intent
            // visible. Record that possibility before IO so failure always
            // schedules a durable abort; cancellation retries until confirmed.
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto &op : rollback_operations_)
                    if (op.status.operation == id)
                        op.intent = true;
            }
            rollback_writer_(job.status, job.current_id, false, false, lease);
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto &op : rollback_operations_)
                if (op.status.operation == id)
                    op.intent_durable = true;
        }
        auto canonical = canonical_file_;
        if (!canonical)
            throw std::runtime_error("canonical rollback geometry unavailable");
        const auto bytes = canonical->projection_bytes(job.status.layer, job.status.expert);
        const size_t charge = Storage::charged_size(bytes);
        if (!request_compact_capacity(job.status.layer, job.status.expert,
                                      job.status.expected_version, charge)) {
            set_rollback_failure(id, RollbackState::capacity_deferred, "");
            return false;
        }
        struct CapacityRelease {
            AdaptiveMixedRegistry &registry;
            const RollbackStatus &status;
            ~CapacityRelease() {
                registry.complete_compact_capacity(status.layer, status.expert,
                                                   status.expected_version);
            }
        } capacity_release{*this, job.status};
        std::shared_ptr<Storage> storage;
        if (job.status.target_id.empty()) {
            auto source = canonical_file_;
            if (!source)
                throw std::runtime_error("canonical rollback source unavailable");
            storage =
                Storage::allocate_and_fill(budget_, bytes, [&](size_t part, void *out, size_t n) {
                    lease.checkpoint();
                    source->read(job.status.layer, job.status.expert, part, out, n);
                });
        } else
            storage =
                rollback_loader_(job.status.layer, job.status.expert, job.status.target_id, lease);
        lease.checkpoint();
        Version version;
        version.format = layers_.at(job.status.layer)->baseline[job.status.expert].format;
        version.storage = std::move(storage);
        if (!job.status.target_id.empty()) {
            auto evidence = sequence_quality::bind_evidence_payload(
                owner_pool_, version.storage, sequence_quality::content_id(job.status.target_id));
            version.evidence_id = evidence.identity;
            version.storage = std::move(evidence.payload);
        }
        for (int p = 0; p < 3; ++p)
            version.pointers[p] = reinterpret_cast<uintptr_t>(version.storage->projection(p));
        validate(version);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (ready_.size() >= 8 || outstanding_.count({job.status.layer, job.status.expert})) {
                releases_.push_back(std::move(version.storage));
                for (auto &op : rollback_operations_)
                    if (op.status.operation == id)
                        op.status.state = RollbackState::capacity_deferred;
                return false;
            }
            outstanding_.insert({job.status.layer, job.status.expert});
            try {
                ready_.push_back({{job.status.layer, job.status.expert},
                                  std::move(version),
                                  job.status.expected_version,
                                  id});
            } catch (...) {
                outstanding_.erase({job.status.layer, job.status.expert});
                throw;
            }
            for (auto &op : rollback_operations_)
                if (op.status.operation == id)
                    op.status.state = RollbackState::ready;
        }
        complete_compact_capacity(job.status.layer, job.status.expert, job.status.expected_version);
    } catch (const maintenance::IdleCancelled &) {
        set_rollback_failure(id, RollbackState::capacity_deferred,
                             "foreground or pressure preempted restore");
        return false;
    } catch (const common::PinnedExpertBudget::CapacityDeferred &) {
        set_rollback_failure(id, RollbackState::capacity_deferred, "optional capacity deferred");
        return false;
    } catch (const CapacityDeferred &) {
        set_rollback_failure(id, RollbackState::capacity_deferred, "optional capacity deferred");
        return false;
    } catch (const std::exception &e) {
        if (job.commit || job.abort) {
            // Runtime publication already happened. The durable intent remains
            // conservative across a crash; retry its commit without undoing it.
            set_rollback_failure(id, RollbackState::persisting, e.what());
            return false;
        }
        if (lease.cancelled()) {
            set_rollback_failure(id, RollbackState::capacity_deferred,
                                 "foreground or pressure preempted restore");
            return false;
        }
        set_rollback_failure(id, RollbackState::failed, e.what());
    }
    return true;
}
} // namespace luce::deepseek4
