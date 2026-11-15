// Expert registry implementation: policy.
// Behavior moved from adaptive_mixed_registry.h without changing execution order.
#include "adaptive_mixed_registry.h"
#include "ggml.h"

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
        usage_snapshot_sequence_ = snapshot_sequence_;
        usage_snapshot_at_ = std::chrono::steady_clock::now();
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
                usage.observed_format = layer.active[expert].format;
                usage.observed_version = layer.versions[expert];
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
        // Refresh the immutable HTTP owner snapshot whenever completed
        // counters advance, even if no tier publication occurs this turn.
        (void)publish_owner_stats_locked();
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
    if (weakest.layer >= 0) {
        pressure_demotions_.erase(weakest);
        pending_demotions_.insert(weakest);
    }
}

// Serialized opt-in replacement, never growth. All physical retirement and
// credit checks precede queueing. Ordinary pressure pause remains in force.
void AdaptiveMixedRegistry::schedule_native_replacement() {
    const char *enabled=std::getenv("LUCE_DS41_RESERVE_NATIVE_REPLACEMENT");
    if(!enabled || std::strcmp(enabled,"1"))return;
    throw std::logic_error("reserve native overlay replacement is incompatible with single-resident expert tiers");
}

// Evict original groups only as complete cold pairs: replacing one sibling
// cannot release their shared VMM allocation. The next bounded pair waits for
// measured retirement, using the existing preparation peak without future credit.
void AdaptiveMixedRegistry::schedule_cold_pairs() {
    auto catalog=std::atomic_load(&baseline_catalog_);
    if(baseline_group_experts_!=2 || !catalog)return;
    const auto status=catalog->poll_status();
    std::lock_guard<std::mutex> lock(mutex_);
    if(cold_pair_bytes_) {
        if(!cold_pair_original_.expired() || status.replacement_reclaimed_bytes<
                cold_pair_reclaimed_before_+cold_pair_bytes_)return;
        cold_pair_bytes_=0;
        cold_pair_key_={-1,-1};
    }
    if(!usage_snapshot_sequence_ ||
       !fast_work_allowed_locked() || !pending_demotions_.empty() || !cold_demotions_.empty() ||
       !outstanding_.empty() || pending_reserved_ || !fast_outstanding_.empty())return;
    const auto physical=budget_.stats()[0];
    const auto cap=std::max<uint64_t>(hot_cap_.load(),cold_transition_limit_locked());
    const size_t part=size_t(dim_)*inter_/256*ggml_type_size(GGML_TYPE_IQ1_S);
    const auto output=Storage::charged_size(std::array<size_t,3>{part,part,part});
    const auto peak=fast_preparation_bytes();
    const bool pooled=cold_pool_allowed_locked();
    if(!pooled && (physical>cap || peak>cap-physical))return;
    Key pair{-1,-1};ColdPairPriority best;
    for(const auto &entry:layers_)for(int first=0;first+1<experts_;first+=2) {
        const auto &layer=*entry.second;
        std::array<ColdPairMember,2> members;
        for(int e=first;e<first+2;++e) {
            const auto &active=layer.active[e];const auto &usage=layer.usage[e];
            members[e-first]={bool(active.storage),active.format,usage.frequency,usage.last_window};
        }
        const auto priority=cold_pair_priority(members,usage_snapshot_sequence_);
        if(!priority || (!pooled && priority->preparations==2 && output>cap-physical-peak))continue;
        // Completing a partly replaced group reclaims the same original with
        // one preparation. It takes priority over preparing two cold siblings.
        if(pair.layer<0 || prefer_cold_pair(*priority,best)) {
            pair={entry.first,first};best=*priority;
        }
    }
    if(pair.layer<0)return;
    auto original=catalog->group_lease(pair.layer,size_t(pair.expert)/2);
    if(!original || !original->resident())return;
    for(int expert=pair.expert;expert<pair.expert+2;++expert)
        if(!layers_.at(pair.layer)->active[expert].storage)
            pending_demotions_.insert({pair.layer,expert});
    cold_pair_key_=pair;
    cold_pair_original_=original;
    cold_pair_bytes_=original->charged_bytes();
    cold_pair_reclaimed_before_=status.replacement_reclaimed_bytes;
}

void AdaptiveMixedRegistry::schedule_wanted() {
    { std::lock_guard<std::mutex> lock(mutex_);
      if(native_replacement_.id() && !native_replacement_valid_locked(native_candidate_,native_replacement_.id())) {native_replacement_.cancel();cancel_pending_upgrades_locked(true);}
    }
    schedule_cold_pairs();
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
            if(!fast_outstanding_.empty() && !cold_pool_allowed_locked())fast_reserved=fast_preparation_bytes();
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
            pressure_demotions_.erase(victim);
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

void AdaptiveMixedRegistry::cancel_pressure_demotion_locked(const Key &key) {
    pending_demotions_.erase(key);
    cold_demotions_.erase(key); // Running work fails its expected-version gate.
    const auto before=fast_requests_.size();
    fast_requests_.erase(std::remove(fast_requests_.begin(),fast_requests_.end(),key),fast_requests_.end());
    bool removed=before!=fast_requests_.size();
    fast_retry_until_.erase(key);
    for(auto it=fast_ready_.begin();it!=fast_ready_.end();) {
        if(it->key==key && it->expected_version!=UINT64_MAX) {
            releases_.push_back(std::move(it->version.storage));it=fast_ready_.erase(it);removed=true;
        } else ++it;
    }
    // An in-flight worker retains its outstanding marker until cancellation
    // retires, so a new hint cannot race that worker's final key cleanup.
    if(removed)fast_outstanding_.erase(key);
}

void AdaptiveMixedRegistry::cancel_recovered_pressure_demotions_locked() {
    cancel_recovered_pressure_demotions(pressure_demotions_,[&](const Key &key) {
        return key.layer==cold_pair_key_.layer &&
            (key.expert==cold_pair_key_.expert || key.expert==cold_pair_key_.expert+1);
    },[&](const Key &key) {cancel_pressure_demotion_locked(key);});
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
            budget_.set_limit(size_t(std::max<uint64_t>(allowance.limit,cold_transition_limit_locked())));
            maintenance_state_->pressure.store(common::blocks_admitted_maintenance(decision) ||
                                                   mtp_transition_.load(),
                                               std::memory_order_seq_cst);
            if (common::blocks_admitted_maintenance(decision))
                maintenance_state_->generation.fetch_add(1, std::memory_order_acq_rel);
            paused_ = mtp_transition_.load() || decision.pause_promotions || decision.severe ||
                      metadata_failed_.load(std::memory_order_relaxed);
        }
    }
    // The same reserve-only pressure machinery prepares single-copy IQ1
    // replacements for a future prompt. Intent and GPU-held retirement are
    // deducted below, but never authorize bank growth: commit samples actual
    // physical room again. Do not create a parallel victim/encoder policy.
    if (baseline_growth_->future_workspace.load()) {
        const auto forecast_reclaim=baseline_growth_->workspace_forecast_reclaim(
            budget_.stats()[0],baseline_growth_->physical_room().deficit);
        allowance.reclaim=std::max<uint64_t>(allowance.reclaim,forecast_reclaim);
        pending=pending || forecast_reclaim!=0;
    }
    const size_t fast_reclaim=maintain_fast_experts(pending?allowance.reclaim:0);
    allowance.reclaim-=std::min<size_t>(allowance.reclaim,fast_reclaim);
    if (!pending)
        return;
    wake_.notify_one();
    const auto retiring=pending_pressure_retirement_bytes(pressure_retirements_);
    if (!allowance.reclaim) {
        std::lock_guard<std::mutex> lock(mutex_);
        cancel_recovered_pressure_demotions_locked();
        return;
    }
    const size_t part=size_t(dim_)*inter_/256*ggml_type_size(GGML_TYPE_IQ1_S);
    const auto low=Storage::charged_size(std::array<size_t,3>{part,part,part});
    uint64_t queued=0;
    for(const auto &key:pending_demotions_) {
        const auto &layer=*layers_.at(key.layer);const auto &active=layer.active[key.expert];
        if(!active.storage || active.format==1)continue;
        if(auto pressure=pressure_demotions_.find(key);pressure!=pressure_demotions_.end() &&
            pressure->second!=layer.versions[key.expert])continue;
        if(auto cold=cold_demotions_.find(key);cold!=cold_demotions_.end() &&
            cold->second!=layer.versions[key.expert])continue;
        const auto old=active.storage->charged_bytes();
        queued=pressure_reclaim_add(queued,old>low?old-low:0);
    }
    allowance.reclaim=pressure_reclaim_gap(allowance.reclaim,queued,
        retiring);
    if(!allowance.reclaim)return;
    struct Candidate {
        Key key;
        double frequency;
        uint64_t last;
    };
    std::pmr::vector<Candidate> candidates(owner_pool_->resource());
    for (auto &entry : layers_)
        for (int expert = 0; expert < experts_; ++expert)
            if (entry.second->active[expert].storage && entry.second->active[expert].format!=1) {
                const auto &use = entry.second->usage[expert];
                candidates.push_back({{entry.first, expert}, use.frequency, use.last_window});
            }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
        return a.frequency < b.frequency || (a.frequency == b.frequency && a.last < b.last);
    });
    size_t selected = 0;
    for (const auto &candidate : candidates) {
        const auto &active = layers_.at(candidate.key.layer)->active[candidate.key.expert];
        if (pending_demotions_.insert(candidate.key).second) {
            pressure_demotions_[candidate.key]=layers_.at(candidate.key.layer)->versions[candidate.key.expert];
            const auto old=active.storage->charged_bytes();
            selected += old>low?old-low:0; // Intent only; credit follows physical retirement.
        }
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
    const auto &active=layers_.at(selected.layer)->active[selected.expert];
    const size_t bytes=active.storage->charged_bytes();
    pressure_demotions_.erase(selected);
    if(lower_tier(selected)) {
        ++test_churn_.demotions;
        test_churn_.retired_bytes += bytes;
        request_upgrade(selected.layer,selected.expert);
        ++test_churn_.upgrade_requests;
    }
}

void AdaptiveMixedRegistry::apply_demotions() {
    inject_test_expert_churn();
    // Reserve bounded intent/queue slots for the admitted pair before the
    // sorted pressure victims can fill them. The worker uses the same pair.
    if(cold_pair_key_.layer>=0)for(int offset=0;offset<2;++offset) {
        const Key key{cold_pair_key_.layer,cold_pair_key_.expert+offset};
        const auto pending=pending_demotions_.find(key);
        const auto pressure=pressure_demotions_.find(key);
        const bool stale=pressure!=pressure_demotions_.end() &&
            pressure->second!=layers_.at(key.layer)->versions[key.expert];
        if(pending!=pending_demotions_.end() && !stale && lower_tier(key)) {
            pressure_demotions_.erase(key);pending_demotions_.erase(pending);
        }
    }
    for (auto it = pending_demotions_.begin(); it != pending_demotions_.end();) {
        const auto pressure=pressure_demotions_.find(*it);
        const bool stale=pressure!=pressure_demotions_.end() &&
            pressure->second!=layers_.at(it->layer)->versions[it->expert];
        if(stale) {
            const auto key=*it++;
            std::lock_guard<std::mutex> lock(mutex_);
            cancel_pressure_demotion_locked(key);pressure_demotions_.erase(key);
        } else if(lower_tier(*it)) {
            pressure_demotions_.erase(*it);it=pending_demotions_.erase(it);
        } else ++it;
    }
}

} // namespace luce::deepseek4
