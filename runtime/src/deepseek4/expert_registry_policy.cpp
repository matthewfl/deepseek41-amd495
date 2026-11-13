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
            double observed_routes=0;
            bool layer_counter_reset=false;
            if(normalized_route_frequency_)
                for(int expert=0;expert<experts_;++expert) {
                    const uint64_t current=snapshot_[size_t(entry.first)*journal_stride_+expert];
                    layer_counter_reset=layer_counter_reset || current<layer.usage[expert].count;
                    observed_routes+=double(observed_expert_routes(current,layer.usage[expert].count));
                }
            for (int expert = 0; expert < experts_; ++expert) {
                auto &usage = layer.usage[expert];
                const uint64_t count = snapshot_[size_t(entry.first) * journal_stride_ + expert];
                const uint64_t hot =
                    snapshot_[size_t(entry.first) * journal_stride_ + experts_ + expert];
                const auto delta = observed_expert_routes(count,usage.count);
                window_routes_ += delta;
                window_hot_ += hot >= usage.hot_count ? hot - usage.hot_count : 0;
                routed_total_ += count;
                hot_total_ += hot;
                usage.count = count;
                usage.hot_count = hot;
                usage.frequency = normalized_route_frequency_
                    ? normalized_expert_route_frequency(usage.frequency,delta,observed_routes,layer_counter_reset)
                    : .8 * usage.frequency + double(delta);
                if (delta && !layer_counter_reset)
                    usage.last_window = snapshot_sequence_;
                if (delta >= 2 && !layer_counter_reset && layer.active[expert].format != 4)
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
        physical > active_owned_bytes_ + fallback_hidden_bytes_ + global_quality_retained_bytes_ + fast_cached_bytes_)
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

// Serialized opt-in replacement, never growth. All physical retirement and
// credit checks precede queueing. Ordinary pressure pause remains in force.
void AdaptiveMixedRegistry::schedule_native_replacement() {
    const char *enabled=std::getenv("LUCE_DS41_RESERVE_NATIVE_REPLACEMENT");
    if(!enabled || std::strcmp(enabled,"1"))return;
    std::lock_guard<std::mutex> lock(mutex_);
    if(native_replacement_.id()) {
        if(!native_replacement_valid_locked(native_candidate_,native_replacement_.id())) {
            native_replacement_.cancel();cancel_pending_upgrades_locked(true);return;
        }
        if(native_replacement_.stage()!=common::NativeReplacementReceipt::Stage::waiting)return;
        auto &victim=*layers_.at(native_victim_.layer);
        if(!native_victim_demoted_ || victim.versions[native_victim_.expert]!=native_victim_version_ || victim.active[native_victim_.expert].format==4)return;
        if(!outstanding_.empty()||pending_reserved_||!pending_demotions_.empty())return;
        if(!native_replacement_.claim(reserve_only_replacement_.generation(),budget_.stats()[0],0,version_bytes_,true,true,compact_capacity_.bytes!=0))return;
        try {
            outstanding_.insert(native_candidate_);
            requests_.push_back({native_candidate_,native_replacement_.id()});
            pending_reserved_+=version_bytes_;
        } catch(...) {outstanding_.erase(native_candidate_);native_replacement_.cancel();throw;}
        wanted_.erase(native_candidate_);wake_.notify_one();return;
    }
    if(!paused_||!reserve_only_replacement_.active()||!compact_replacement_allowed_locked()||
       compact_capacity_.bytes||!outstanding_.empty()||pending_reserved_||!pending_demotions_.empty())return;
    Key candidate{-1,-1},victim{-1,-1};double best=0,worst=0;
    for(const auto &entry:wanted_) {
        const auto &layer=*layers_.at(entry.first.layer);
        if(layer.active[entry.first.expert].format==4)continue;
        const auto retry=retry_until_.find(entry.first);
        if(retry!=retry_until_.end() && std::chrono::steady_clock::now()<retry->second)continue;
        const double score=promotion_score_locked(entry.first);
        if(score>best){best=score;candidate=entry.first;}
    }
    for(const auto &key:active_hot_keys_) {
        const auto &layer=*layers_.at(key.layer);
        if(layer.active[key.expert].format!=4||!layer.active[key.expert].storage)continue;
        const double score=promotion_score_locked(key);
        if(victim.layer<0||score<worst||(score==worst&&key<victim)){victim=key;worst=score;}
    }
    if(candidate.layer<0||victim.layer<0||best<=worst*1.2)return;
    auto &source=*layers_.at(victim.layer);
    auto fence=common::pinned_shared_owner<std::atomic<bool>>(owner_pool_,false);
    auto retired=source.active[victim.expert].storage->observe_physical_retirement(std::move(fence));
    if(!native_replacement_.begin(reserve_only_replacement_.generation(),reserve_only_replacement_.ceiling(),
          source.active[victim.expert].storage->charged_bytes(),std::move(retired)))return;
    native_candidate_=candidate;native_victim_=victim;
    native_candidate_version_=layers_.at(candidate.layer)->versions[candidate.expert];
    native_victim_version_=source.versions[victim.expert];
    native_victim_storage_=source.active[victim.expert].storage;
    native_victim_demoted_=false;
    native_replacement_until_=std::chrono::steady_clock::now()+std::chrono::seconds(10);
    pending_demotions_.insert(victim);
}

void AdaptiveMixedRegistry::schedule_wanted() {
    { std::lock_guard<std::mutex> lock(mutex_);
      if(native_replacement_.id() && !native_replacement_valid_locked(native_candidate_,native_replacement_.id())) {native_replacement_.cancel();cancel_pending_upgrades_locked(true);}
    }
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
    bool paused;{std::lock_guard<std::mutex> lock(mutex_);paused=paused_;}
    if(paused) {schedule_native_replacement();return;}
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
        size_t reserved = 0, outstanding = 0, compact_reserved = 0, fast_reserved = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            reserved = pending_reserved_;
            compact_reserved = compact_capacity_.bytes;
            outstanding = outstanding_.size();
            if(!fast_outstanding_.empty())fast_reserved=fast_preparation_bytes();
        }
        const auto physical = budget_.stats()[0];
        if (physical + reserved + compact_reserved + fast_reserved + version_bytes_ > hot_cap_) {
            // A ready/retryable compact proposal owns priority over speculative
            // native promotions. Its dedicated owner policy handles displacement.
            if (compact_reserved || fast_reserved)
                break;
            // Pending loads/READY versions and retired generations already own
            // future capacity. Never demote additional hot experts to pay twice
            // for one replacement. The in-flight allocation is conservatively
            // counted in both physical and pending until the worker hands it off.
            if (outstanding || reserved || !pending_demotions_.empty() ||
                physical >
                    active_owned_bytes_ + fallback_hidden_bytes_ + global_quality_retained_bytes_ + fast_cached_bytes_)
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
            requests_.push_back({candidate.first,0});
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
    const size_t fast_reclaim=maintain_fast_experts(pending?allowance.reclaim:0);
    allowance.reclaim-=std::min<size_t>(allowance.reclaim,fast_reclaim);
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

void AdaptiveMixedRegistry::inject_test_expert_churn() {
    if (!test_churn_.enabled || owner_freeze_ || !test_churn_.due(sequence_)) return;
    // Pick a native overlay uniformly without building an unbounded candidate
    // vector. The normal publication path retains old GPU leases/events.
    size_t count = 0;
    Key selected{};
    for (const auto &entry : layers_) {
        for (int expert = 0; expert < experts_; ++expert) {
            const auto &active = entry.second->active[expert];
            if (active.format != 4 || !active.storage) continue;
            if (test_churn_.pick(++count) == 0) selected = {entry.first, expert};
        }
    }
    if (!count) {
        // Exercise the normal asynchronous loader, never load on this owner.
        auto entry = layers_.begin();
        if (entry == layers_.end()) return;
        std::advance(entry, test_churn_.pick(layers_.size()));
        request_upgrade(entry->first, int(test_churn_.pick(experts_)));
        ++test_churn_.upgrade_requests;
        return;
    }
    auto &layer = *layers_.at(selected.layer);
    const auto fallback = layer.preferred[selected.expert];
    if (fallback.format != 16) return;
    // Never evict the last usable representation. group_lease() is a
    // non-loading lookup; no request_resident()/NVMe wait is permitted here.
    auto catalog = std::atomic_load(&baseline_catalog_);
    auto resident = (!fallback.storage && catalog)
        ? catalog->group_lease(selected.layer, size_t(selected.expert) / baseline_group_experts_)
        : nullptr;
    if (!expert_churn_can_demote(layer.active[selected.expert].format, fallback.format,
            bool(fallback.storage) || (resident && resident->resident()))) return;
    const size_t bytes = layer.active[selected.expert].storage->charged_bytes();
    if (install(selected, fallback, true)) {
        ++test_churn_.demotions;
        test_churn_.retired_bytes += bytes;
        request_upgrade(selected.layer, selected.expert);
        ++test_churn_.upgrade_requests;
    }
}

void AdaptiveMixedRegistry::apply_demotions() {
    inject_test_expert_churn();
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
