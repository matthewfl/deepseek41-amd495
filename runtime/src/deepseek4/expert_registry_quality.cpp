// Expert registry implementation: quality.
#include "adaptive_mixed_registry.h"

namespace luce::deepseek4 {

void AdaptiveMixedRegistry::publish_global_quality_metrics(bool confirmed, bool rolled_back) {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    metrics_.sequence_quality_enabled = global_quality_enabled_;
    metrics_.sequence_baseline_ready = global_quality_baseline_ready_;
    metrics_.sequence_pending_id = global_quality_pending_.id;
    metrics_.sequence_retained_bytes = global_quality_retained_bytes_;
    metrics_.sequence_confirmed += confirmed;
    metrics_.sequence_rolled_back += rolled_back;
}

void AdaptiveMixedRegistry::mark_global_quality_baseline_ready(bool ready) {
    if (owner_ != std::this_thread::get_id())
        throw std::logic_error("quality baseline completion is owner-only");
    global_quality_baseline_ready_ = ready;
    publish_global_quality_metrics();
}

AdaptiveMixedRegistry::PendingGlobalQuality AdaptiveMixedRegistry::pending_global_quality() const {
    if (owner_ != std::this_thread::get_id())
        throw std::logic_error("pending quality is owner-only");
    return global_quality_pending_;
}

bool AdaptiveMixedRegistry::expose_global_quality_candidate(hipStream_t stream, uint64_t id) {
    owner(stream);
    require_baseline_ready();
    if (owner_freeze_)
        throw std::logic_error("expose candidate before owner freeze");
    if (!id || global_quality_pending_.id != id)
        throw std::logic_error("stale quality candidate exposure");
    const auto &pending = global_quality_pending_;
    auto &layer = *layers_.at(pending.layer);
    if (layer.versions[pending.expert] != pending.published_version)
        throw std::logic_error("quality candidate changed before exposure");
    const auto &active = layer.active[pending.expert];
    const auto &preferred = layer.preferred[pending.expert];
    // Single-tier native serving aliases the same preferred version. An
    // identity match must not reinstall it and stale the pending check.
    if (active.format == preferred.format && active.pointers == preferred.pointers &&
        active.storage == preferred.storage)
        return true;
    if (active.format == 4)
        return install({pending.layer, pending.expert}, preferred, true);
    throw std::logic_error("quality candidate not active after exposure");
}

std::string AdaptiveMixedRegistry::frozen_roster_fingerprint() const {
    if (owner_ != std::this_thread::get_id() || !owner_freeze_)
        throw std::logic_error("roster evidence requires frozen owner");
    sequence_quality::RosterFingerprint fingerprint;
    for (const auto &item : layers_)
        for (int e = 0; e < experts_; ++e) {
            const auto &layer = *item.second;
            const Version *versions[] = {&layer.preferred[e], &layer.active[e]};
            for (const auto *v : versions)
                fingerprint.entry(item.first, e, v->format, bool(v->storage),
                                  v->evidence_id ? *v->evidence_id : sequence_quality::ContentId{},
                                  layer.versions[e]);
        }
    return fingerprint.finish();
}

void AdaptiveMixedRegistry::confirm_global_quality(uint64_t id) {
    if (owner_ != std::this_thread::get_id() || !id || global_quality_pending_.id != id)
        throw std::logic_error("stale/non-owner global quality confirmation");
    // Queue release before clearing state: metadata exhaustion leaves the
    // previous version retained and the publication gate safely closed.
    if (global_quality_previous_.storage)
        release_on_worker(global_quality_previous_.storage);
    global_quality_previous_ = {};
    global_quality_canonical_lease_.reset();
    global_quality_retained_bytes_ = 0;
    global_quality_pending_ = {};
    publish_global_quality_metrics(true, false);
}

bool AdaptiveMixedRegistry::rollback_global_quality(hipStream_t stream, uint64_t id) {
    owner(stream);
    if (!id || global_quality_pending_.id != id)
        throw std::logic_error("stale global quality rollback");
    if (owner_freeze_)
        return false; // Drop diagnostic token before table mutation.
    const auto pending = global_quality_pending_;
    auto &layer = *layers_.at(pending.layer);
    if (layer.versions[pending.expert] != pending.published_version)
        throw std::logic_error("quality pending preferred version changed unexpectedly");
    if (!install({pending.layer, pending.expert}, global_quality_previous_, false, true))
        return false;
    global_quality_previous_ = {};
    global_quality_canonical_lease_.reset();
    global_quality_retained_bytes_ = 0;
    global_quality_pending_ = {};
    publish_global_quality_metrics(false, true);
    return true;
}

} // namespace luce::deepseek4
