// Expert registry implementation: policy.
// Behavior moved from adaptive_mixed_registry.h without changing execution order.
#include "adaptive_mixed_registry.h"

namespace luce::deepseek4 {

double AdaptiveMixedRegistry::promotion_score_locked(const Key &key) const {
    const auto &layer = *layers_.at(key.layer);
    const auto &usage = layer.usage.at(size_t(key.expert));
    return expert_promotion_score(usage.frequency, layer.versions[key.expert],
                                  usage.promotion, promotion_references_);
}

double AdaptiveMixedRegistry::promotion_score(const Key &key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return promotion_score_locked(key);
}

void AdaptiveMixedRegistry::consume_journal() {
    if (!sampling_)
        return;
    const auto state = hipEventQuery(sampled_);
    if (state == hipErrorNotReady)
        return;
    check(state);
    sampling_ = false;
    if (auto sampler = std::atomic_load(&sample_worker_))
        for (auto &entry : layers_) {
            const auto *tail = reinterpret_cast<const ds41_sample_tail *>(
                snapshot_ + size_t(entry.first) * journal_stride_ + 2 * experts_);
            maintenance::consume_sample_records(
                *tail, paged_journal_mode_, snapshot_request_, snapshot_generation_,
                entry.second->sample_cursor,
                [&](uint64_t generation, const ds41_sample_record &record) {
                    sampler->offer(entry.first, generation, record);
                });
        }
    struct Candidate {
        Key key;
        double score;
    };
    std::pmr::vector<Candidate> candidates(owner_pool_->resource());
    routed_total_ = hot_total_ = window_routes_ = window_hot_ = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto &entry : layers_) {
            auto &layer = *entry.second;
            for (int expert = 0; expert < experts_; ++expert) {
                auto &usage = layer.usage[expert];
                const uint64_t count = snapshot_[size_t(entry.first) * journal_stride_ + expert];
                const uint64_t hot =
                    snapshot_[size_t(entry.first) * journal_stride_ + experts_ + expert];
                const auto delta = count >= usage.count ? count - usage.count : 0;
                window_routes_ += delta;
                window_hot_ += hot >= usage.hot_count ? hot - usage.hot_count : 0;
                routed_total_ += count;
                hot_total_ += hot;
                usage.count = count;
                usage.hot_count = hot;
                usage.frequency = .8 * usage.frequency + double(delta);
                if (delta)
                    usage.last_window = snapshot_sequence_;
                if (delta >= 2 && layer.active[expert].format != 4)
                    candidates.push_back(
                        {{entry.first, expert}, promotion_score_locked({entry.first, expert})});
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
    for (const auto &candidate : candidates)
        wanted_[candidate.key] = candidate.score;
}

void AdaptiveMixedRegistry::schedule_compact_capacity() {
    std::lock_guard<std::mutex> lock(mutex_);
    compact_capacity_.expire(std::chrono::steady_clock::now());
    if (!compact_capacity_.bytes)
        return;
    auto &target = *layers_.at(compact_capacity_.key.layer);
    if (target.versions[compact_capacity_.key.expert] != compact_capacity_.version ||
        target.preferred[compact_capacity_.key.expert].format != 16) {
        compact_capacity_.clear();
        return;
    }
    if (!compact_replacement_allowed_locked())
        return;
    const size_t physical = budget_.stats()[0];
    if (physical <= hot_cap_ && compact_capacity_.bytes <= hot_cap_ - physical &&
        pending_reserved_ <= hot_cap_ - physical - compact_capacity_.bytes)
        return;
    if (!outstanding_.empty() || pending_reserved_ || !pending_demotions_.empty() ||
        physical > active_owned_bytes_ + fallback_hidden_bytes_ + global_quality_retained_bytes_)
        return;
    Key weakest{-1, -1};
    double frequency = 0;
    for (const auto &key : active_hot_keys_) {
        const auto &layer = *layers_.at(key.layer);
        if (layer.active[key.expert].format != 4)
            continue;
        const double score = promotion_score_locked(key);
        if (weakest.layer < 0 || score < frequency || (score == frequency && key < weakest)) {
            weakest = key;
            frequency = score;
        }
    }
    if (weakest.layer >= 0)
        pending_demotions_.insert(weakest);
}

void AdaptiveMixedRegistry::schedule_wanted() {
    std::pmr::set<Key> retry(owner_pool_->resource());
    {
        std::lock_guard<std::mutex> lock(mutex_);
        retry.swap(retry_pending_);
    }
    for (const auto &key : retry)
        wanted_[key] = promotion_score(key);
    refresh_pending_priorities(wanted_, [&](const Key &key) {
        return promotion_score(key);
    });
    const auto now = std::chrono::steady_clock::now();
    std::pmr::set<Key> blocked(owner_pool_->resource());
    {
        std::lock_guard<std::mutex> lock(mutex_);
        blocked = outstanding_;
        for (const auto &retry : retry_until_)
            if (now < retry.second)
                blocked.insert(retry.first);
    }
    const auto wanted = rank_upgrade_candidates(
        wanted_, 64, [&](const Key &key) { return !blocked.count(key); }, owner_pool_->resource());
    const auto victims = rank_hot_versions(
        active_hot_keys_, pending_demotions_,
        [&](const Key &key) { return promotion_score(key); },
        owner_pool_->resource());
    size_t victim_index = 0;
    for (const auto &candidate : wanted) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (paused_ || outstanding_.size() >= 8)
                break;
            if (outstanding_.count(candidate.first))
                continue;
            auto retry = retry_until_.find(candidate.first);
            if (retry != retry_until_.end() && now < retry->second)
                continue;
        }
        auto &target = *layers_.at(candidate.first.layer);
        if (target.active[candidate.first.expert].format == 4) {
            wanted_.erase(candidate.first);
            continue;
        }
        size_t reserved = 0, outstanding = 0, compact_reserved = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            reserved = pending_reserved_;
            compact_reserved = compact_capacity_.bytes;
            outstanding = outstanding_.size();
        }
        const auto physical = budget_.stats()[0];
        if (physical + reserved + compact_reserved + version_bytes_ > hot_cap_) {
            // A ready/retryable compact proposal owns priority over speculative
            // native promotions. Its dedicated owner policy handles displacement.
            if (compact_reserved)
                break;
            // Pending loads/READY versions and retired generations already own
            // future capacity. Never demote additional hot experts to pay twice
            // for one replacement. The in-flight allocation is conservatively
            // counted in both physical and pending until the worker hands it off.
            if (outstanding || reserved || !pending_demotions_.empty() ||
                physical >
                    active_owned_bytes_ + fallback_hidden_bytes_ + global_quality_retained_bytes_)
                break;
            if (victim_index == victims.size())
                break; // no later lower-priority candidate can free a slot
            const Key victim = victims[victim_index];
            const auto weakest = promotion_score(victim);
            if (candidate.second <= weakest * 1.2)
                break;
            pending_demotions_.insert(victim);
            ++victim_index;
            break; // one replacement intent; wait for actual retirement/refund
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (outstanding_.insert(candidate.first).second) {
            requests_.push_back(candidate.first);
            pending_reserved_ += version_bytes_;
        }
        wanted_.erase(candidate.first);
        wake_.notify_one();
    }
}

void AdaptiveMixedRegistry::consume_pressure() {
    common::LinuxPressureDecision decision;
    bool pending = false;
    common::ExpertMemoryAllowance allowance;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pending = pressure_pending_;
        if (pending) {
            decision = pressure_;
            pressure_pending_ = false;
            allowance = reserve_only_replacement_.active()
                ? common::ExpertMemoryAllowance{reserve_only_replacement_.ceiling(), 0}
                : common::expert_memory_allowance(budget_.stats()[0], decision);
            hot_cap_.store(size_t(allowance.limit));
            budget_.set_limit(size_t(allowance.limit));
            maintenance_state_->pressure.store(common::blocks_admitted_maintenance(decision) ||
                                                   mtp_transition_.load(),
                                               std::memory_order_seq_cst);
            if (common::blocks_admitted_maintenance(decision))
                maintenance_state_->generation.fetch_add(1, std::memory_order_acq_rel);
            paused_ = mtp_transition_.load() || decision.pause_promotions || decision.severe ||
                      metadata_failed_.load(std::memory_order_relaxed);
        }
    }
    if (!pending)
        return;
    wake_.notify_one();
    if (!allowance.reclaim)
        return;
    struct Candidate {
        Key key;
        double frequency;
        uint64_t last;
    };
    std::pmr::vector<Candidate> candidates(owner_pool_->resource());
    for (auto &entry : layers_)
        for (int expert = 0; expert < experts_; ++expert)
            if (entry.second->active[expert].storage) {
                const auto &use = entry.second->usage[expert];
                candidates.push_back({{entry.first, expert}, use.frequency, use.last_window});
            }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
        return a.frequency < b.frequency || (a.frequency == b.frequency && a.last < b.last);
    });
    size_t selected = 0;
    for (const auto &candidate : candidates) {
        const auto &active = layers_.at(candidate.key.layer)->active[candidate.key.expert];
        if (pending_demotions_.insert(candidate.key).second)
            selected += active.storage->charged_bytes();
        if (selected >= allowance.reclaim)
            break;
    }
    // Pending intent survives a layer's in-flight publication staging event.
}

void AdaptiveMixedRegistry::apply_demotions() {
    for (auto it = pending_demotions_.begin(); it != pending_demotions_.end();) {
        auto &layer = *layers_.at(it->layer);
        if (!layer.active[it->expert].storage) {
            it = pending_demotions_.erase(it);
            continue;
        }
        if (install(*it,
                    layer.active[it->expert].format == 4 ? layer.preferred[it->expert]
                                                         : layer.baseline[it->expert],
                    true))
            it = pending_demotions_.erase(it);
        else
            ++it;
    }
}

} // namespace luce::deepseek4
