// IQ1 preparation shares the existing source loader, payload budget and worker.
// Only the inference owner publishes descriptors; source I/O/encoding/freeing
// stay on the background worker. Full-model promotion statistics are separate.
#include "adaptive_mixed_registry.h"
#include "expert_quantizer.h"
#include "common/native_payload_admission.h"
#include "ggml.h"
#include "ggml-quants.h"
#include <memory_resource>

namespace luce::deepseek4 {
bool AdaptiveMixedRegistry::request_fast_expert(int layer,int expert) {
    std::unique_lock<std::mutex> lock(mutex_,std::try_to_lock);
    if(!lock.owns_lock())return false;
    const Key key{layer,expert};
    if(stopping_ || expert<0 || expert>=experts_ || !layers_.count(layer))return false;
    ++fast_counters_.hints;
    if(layers_.at(layer)->active[expert].format==1)return true;
    if(auto found=fast_versions_.find(key);found!=fast_versions_.end()) {
        found->second.last_use=++fast_clock_;++found->second.count;return true;
    }
    const bool cold_capacity=cold_demotions_.count(key) && (cold_pool_allowed_locked() ||
        (cold_transition_allowed_locked() && cold_transition_limit_locked()!=0));
    // Reserve bounded queue capacity for the sole control dependency. Other
    // intents remain intact and can retry after the owner transaction ends.
    if(owner_control_cold_allowed_locked(key) && !fast_outstanding_.count(key) && fast_requests_.size()>=32) {
        fast_outstanding_.erase(fast_requests_.back());fast_requests_.pop_back();++fast_counters_.dropped;
    }
    if((mtp_transition_.load() && !owner_control_cold_allowed_locked(key)) || !fast_work_allowed_locked() || (!hot_cap_.load() && !cold_capacity) || fast_requests_.size()>=32 || fast_outstanding_.count(key))return false;
    if(auto retry=fast_retry_until_.find(key);retry!=fast_retry_until_.end() &&
       retry->second>std::chrono::steady_clock::now())return false;
    try {
        fast_outstanding_.insert(key);
        fast_requests_.push_back(key);
    } catch(const std::bad_alloc &) {
        fast_outstanding_.erase(key);++fast_counters_.dropped;return false;
    }
    wake_.notify_one();return true;
}
// Owner boundary only. Source reads and IQ1 encoding remain on the existing
// worker. A true result is terminal (published/already cold, or stale intent
// cancelled); callers still measure physical retirement before granting credit.
bool AdaptiveMixedRegistry::lower_tier(const Key &key) {
    auto &layer=*layers_.at(key.layer);
    pending_demotions_.insert(key);
    Version ready;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if(layer.active[key.expert].format==1) {
            cold_demotions_.erase(key);
            return true;
        }
        const bool selected=mtp_transition_.load() && mtp_owner_control_tid_.load() &&
            key.layer==owner_control_cold_key_.layer && key.expert==owner_control_cold_key_.expert &&
            layer.versions[key.expert]==owner_control_cold_version_;
        // One reserved control dependency may coexist with the ordinary32.
        if(!cold_demotions_.count(key) && cold_demotions_.size()>=(selected?33u:32u))return false;
        auto intent=cold_demotions_.try_emplace(key,layer.versions[key.expert]).first;
        if(intent->second!=layer.versions[key.expert]) {
            cold_demotions_.erase(intent); // Never overwrite a newer hot decision.
            fast_requests_.erase(std::remove(fast_requests_.begin(),fast_requests_.end(),key),fast_requests_.end());
            fast_outstanding_.erase(key);
            for(auto it=fast_ready_.begin();it!=fast_ready_.end();) {
                if(it->key==key) {
                    releases_.push_back(std::move(it->version.storage));
                    it=fast_ready_.erase(it);fast_outstanding_.erase(key);
                } else ++it;
            }
            wake_.notify_one();
            return true;
        }
        if(auto found=fast_versions_.find(key);found!=fast_versions_.end())
            ready=found->second.version;
        else for(const auto &candidate:fast_ready_)if(candidate.key==key) {
            ready=candidate.version;break;
        }
    }
    if(!ready.storage) {
        request_fast_expert(key.layer,key.expert);
        return false;
    }
    const auto previous=layer.active[key.expert].storage;
    const auto old_bytes=previous?previous->charged_bytes():0;
    const auto expected=old_bytes>ready.storage->charged_bytes()?old_bytes-ready.storage->charged_bytes():0;
    std::shared_ptr<const std::atomic<bool>> retirement;
    if(expected && previous && !previous->transition_pool_backed()) {
        retirement=previous->observe_physical_retirement(common::pinned_shared_owner<std::atomic<bool>>(owner_pool_,false));
        if(pressure_retirements_.size()==pressure_retirements_.capacity())
            pressure_retirements_.reserve(std::max<size_t>(16,2*pressure_retirements_.capacity()));
    }
    if(!install(key,ready,true))return false;
    if(retirement)pressure_retirements_.push_back({std::move(retirement),expected});
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // Transfer the existing allocation into active residency; a cache map
        // must not retain a second accounting claim on that same payload.
        if(auto found=fast_versions_.find(key);found!=fast_versions_.end() &&
                found->second.version.storage==ready.storage) {
            fast_cached_bytes_-=ready.storage->charged_bytes();fast_versions_.erase(found);
        }
        for(auto it=fast_ready_.begin();it!=fast_ready_.end();) {
            if(it->key==key && it->version.storage==ready.storage)it=fast_ready_.erase(it);
            else ++it;
        }
        cold_demotions_.erase(key);fast_outstanding_.erase(key);
    }
    return true;
}

AdaptiveMixedRegistry::FastStats AdaptiveMixedRegistry::fast_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto result=fast_counters_;
    result.queued=fast_requests_.size();result.ready=fast_ready_.size();
    result.cached=fast_versions_.size();result.cached_bytes=fast_cached_bytes_;
    return result;
}

std::shared_ptr<const void> AdaptiveMixedRegistry::ready_fast_expert_owner(int layer,int expert) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found=fast_versions_.find({layer,expert});
    if(found!=fast_versions_.end())return found->second.version.storage;
    const auto selected=layers_.find(layer);
    if(selected!=layers_.end() && expert>=0 && expert<experts_ && selected->second->active[expert].format==1)
        return selected->second->active[expert].storage;
    return {};
}

size_t AdaptiveMixedRegistry::fast_preparation_bytes() const {
    const size_t part=size_t(dim_)*inter_/256*ggml_type_size(GGML_TYPE_IQ1_S);
    return version_bytes_+Storage::charged_size(std::array<size_t,3>{part,part,part})+
        Storage::charged_size(std::array<size_t,1>{part+quantization::iq1_row_scratch_bytes(std::max(dim_,inter_))});
}

bool AdaptiveMixedRegistry::process_fast_worker() {
    Key key{};
    uint64_t cold_version=UINT64_MAX;
    std::shared_ptr<common::PinnedTransitionPool> transition_pool;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // Full-model loads and physical retirement have priority. One worker
        // also bounds concurrent source/encoder scratch ownership.
        if(stopping_ || !fast_work_allowed_locked() || !requests_.empty() || !releases_.empty() ||
           !fast_work_due_locked())return false;
        auto index=common::cold_pair_queue_index(fast_requests_,cold_pair_key_.layer,cold_pair_key_.expert);
        if(mtp_transition_.load()) {
            index=0;
            while(index<fast_requests_.size() && !owner_control_cold_allowed_locked(fast_requests_[index]))++index;
            if(index==fast_requests_.size())return false;
        }
        key=fast_requests_[index];fast_requests_.erase(fast_requests_.begin()+index);
        if(auto intent=cold_demotions_.find(key);intent!=cold_demotions_.end()) {
            cold_version=intent->second;
            if(cold_pool_allowed_locked())transition_pool=cold_transition_pool_;
        }
    }
    auto alive=[this,key,cold_version,transition_pool] {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto intent=cold_demotions_.find(key);
        const bool current=cold_version==UINT64_MAX || (intent!=cold_demotions_.end() &&
            intent->second==cold_version && layers_.at(key.layer)->versions[key.expert]==cold_version);
        return current && !stopping_ && fast_work_allowed_locked() &&
            (!transition_pool || cold_pool_allowed_locked()) &&
            (!mtp_transition_.load() || (transition_pool && owner_control_cold_allowed_locked(key))) && requests_.empty();
    };
    struct LoadFence {std::atomic<bool> &flag;~LoadFence(){flag.store(false);}} fence{fast_loading_};
    const auto preparation_started=std::chrono::steady_clock::now();
    struct AdmissionDiagnostic {
        uint64_t peak=0,physical=0,limit=0,hot_cap=0,cold_cap=0,available=0,
            reserve=0,room=0,cold_reserve=0,cold_room=0,quota=0;
        bool sampled=false,cold=false,replacement=false,paused=false;
    } diagnostic;
    try {
        // Production initializes the codec before HTTP readiness. Keep this
        // idempotent call for standalone registry users and test fixtures.
        // No physical load fence is held during first-time codec construction.
        const size_t minimum_peak=fast_preparation_bytes();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto cap=cold_demotions_.count(key) && cold_transition_allowed_locked()
                ? std::max<uint64_t>(hot_cap_.load(),cold_transition_limit_locked()) : hot_cap_.load();
            diagnostic.peak=minimum_peak;diagnostic.limit=cap;
            diagnostic.physical=budget_.stats()[0];diagnostic.hot_cap=hot_cap_.load();
            diagnostic.cold_cap=cold_transition_limit_locked();diagnostic.paused=paused_;
            if(!transition_pool && cap<minimum_peak)throw CapacityDeferred("IQ1 source and scratch cannot fit the current cap");
        }
        ggml_quantize_init(GGML_TYPE_IQ1_S);
        quantization::checkpoint(alive);
        const size_t part=size_t(dim_)*inter_/256*sizeof(block_iq1_s);
        const std::array<size_t,3> sizes{part,part,part};
        const std::array<size_t,1> scratch_sizes{part+quantization::iq1_row_scratch_bytes(std::max(dim_,inter_))};
        const size_t peak=version_bytes_+Storage::charged_size(sizes)+Storage::charged_size(scratch_sizes);
        const auto workspace_before=unallocated_execution_reserve();
        const auto sample=common::LinuxPressureProbe{}.sample();
        const uint64_t available=std::min(sample.available,sample.cgroup_headroom);
        const auto workspace_after=unallocated_execution_reserve();
        const uint64_t reserve=host_reserve+future_resource_reserve()+
            std::max(workspace_before,workspace_after);
        const uint64_t room=available>reserve?available-reserve:0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            // A reserve-only pause permits replacement inside its immutable
            // entry footprint, after actual victims have physically retired.
            // It does not turn unused workspace promises into growth credit.
            const bool replacement=paused_ && fast_work_allowed_locked() && pressure_sample_valid_ &&
                std::chrono::steady_clock::now()-pressure_sample_at_<std::chrono::seconds(2) &&
                common::native_replacement_sample_allowed(sample,pressure_sample_,host_reserve);
            const bool cold=cold_demotions_.count(key) && cold_transition_allowed_locked() &&
                common::native_replacement_sample_allowed(sample,pressure_sample_,host_reserve);
            const uint64_t own_quota=std::min(future_resource_reserve(),baseline_growth_->future_transition.load());
            const uint64_t cold_reserve=host_reserve+future_resource_reserve()-own_quota+
                std::max(workspace_before,workspace_after);
            const uint64_t cold_room=available>cold_reserve?available-cold_reserve:0;
            const auto limit=cold && (peak<=cold_room)
                ? std::optional<uint64_t>(std::min<uint64_t>(cold_transition_limit_locked(),
                    budget_.stats()[0]+std::min<uint64_t>(cold_room,UINT64_MAX-budget_.stats()[0])))
                : replacement
                    ? std::optional<uint64_t>(std::min<uint64_t>(hot_cap_.load(),reserve_only_replacement_.ceiling()))
                    : common::native_payload_limit(paused_||mtp_transition_.load(),stopping_,hot_cap_.load(),budget_.stats()[0],room);
            diagnostic.peak=peak;diagnostic.physical=budget_.stats()[0];
            diagnostic.limit=limit.value_or(0);diagnostic.hot_cap=hot_cap_.load();
            diagnostic.cold_cap=cold_transition_limit_locked();diagnostic.available=available;
            diagnostic.reserve=reserve;diagnostic.room=room;diagnostic.cold_reserve=cold_reserve;
            diagnostic.cold_room=cold_room;diagnostic.quota=own_quota;
            diagnostic.sampled=true;diagnostic.cold=cold;diagnostic.replacement=replacement;
            diagnostic.paused=paused_;
            if(!transition_pool && !limit)throw CapacityDeferred("IQ1 preparation paused");
            if(!transition_pool)budget_.set_limit(size_t(*limit));
            const auto stats=budget_.stats();
            if(!transition_pool && (stats[0]>stats[1] || peak>stats[1]-stats[0])) {
                const size_t free=stats[0]<stats[1]?stats[1]-stats[0]:0;
                fast_capacity_need_=std::max(fast_capacity_need_,peak-free);
                throw CapacityDeferred("IQ1 source and scratch exceed available payload capacity");
            }
            fast_capacity_need_=0;
            fast_loading_.store(true);
        }
        quantization::checkpoint(alive);
        if(transition_pool) {
            std::unique_lock<std::mutex> funding(transition_funding_mutex_);
            observe_transition_reclaim_credit();
            if(!transition_pool->free_outputs()) {
                // Borrowing prepaid storage can ignore another promise's room
                // deficit. A refill allocates: first reject fresh severe/events.
                const auto refill_sample=common::LinuxPressureProbe{}.sample();
                bool refill_allowed;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    refill_allowed=cold_pool_allowed_locked() && pressure_sample_valid_ &&
                        std::chrono::steady_clock::now()-pressure_sample_at_<std::chrono::seconds(2) &&
                        common::native_replacement_sample_allowed(refill_sample,pressure_sample_,host_reserve);
                }
                (void)transition_pool->replenish_consumed_outputs(refill_allowed);
                // Bounded earmarked credit may fund just one output. Use that
                // actual slot; never require a second unprotected allocation.
                if(!transition_pool->free_outputs())
                    throw CapacityDeferred("IQ1 transition outputs awaiting actual reclaim or healthy sample");
            }
            refresh_transition_pool_reserve();
        }
        auto scoped_budget=transition_pool?budget_.with_transition_pool(transition_pool):budget_;
        const auto source_started=std::chrono::steady_clock::now();
        auto source=load_(key.layer,key.expert,scoped_budget); // authenticated official FP4/E8M0 loader
        if(!source)throw std::runtime_error("IQ1 source loader returned no expert");
        const auto source_finished=std::chrono::steady_clock::now();
        quantization::checkpoint(alive);
        std::array<quantization::NativeProjection,3> projections;
        for(int p=0;p<3;++p) {
            projections[p]={size_t(p==2?dim_:inter_),size_t(p==2?inter_:dim_),
                {static_cast<const uint8_t*>(source->projection(p)),source->payload_bytes(p)},
                {static_cast<const uint8_t*>(source->projection(p+3)),source->payload_bytes(p+3)}};
            projections[p].validate();
        }
        auto scratch=Storage::allocate_and_fill(scoped_budget,scratch_sizes,[](size_t,void*,size_t){});
        std::pmr::monotonic_buffer_resource arena(const_cast<void*>(scratch->projection(0)),scratch_sizes[0],
                                                 std::pmr::null_memory_resource());
        const auto encode_started=std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> output_funding(transition_funding_mutex_,std::defer_lock);
        if(transition_pool) {
            output_funding.lock();
            // Never grant old releases against the higher post-borrow need.
            observe_transition_reclaim_credit();
            refresh_transition_pool_reserve(true);
        }
        auto packed=Storage::allocate_and_fill(scoped_budget,sizes,[&](size_t p,void *dest,size_t bytes) {
            std::vector<float> importance(projections[p].cols,1.f);
            {
                // Shared-package measurements show CPU preparation competes
                // with GPU inference. Keep preparing asynchronously, but give
                // active inference most of the CPU/GPU package budget.
                const auto workers=projections[p].rows<32 ? 1u : quantization::iq1_row_worker_limit(
                    quantization::configured_iq1_row_workers(),
                    maintenance_state_->inference.load(std::memory_order_relaxed)!=0);
                auto encoded=quantization::encode(projections[p],GGML_TYPE_IQ1_S,importance,alive,&arena,workers);
                if(encoded.payload.size()!=bytes)throw std::logic_error("IQ1 projection extent mismatch");
                std::memcpy(dest,encoded.payload.data(),bytes);
            }
            arena.release();
        });
        if(output_funding.owns_lock())output_funding.unlock();
        const auto encode_finished=std::chrono::steady_clock::now();
        quantization::checkpoint(alive);
        Version version;version.format=1;version.storage=std::move(packed);
        for(int p=0;p<3;++p)version.pointers[p]=reinterpret_cast<uintptr_t>(version.storage->projection(p));
        // Destroy source/scratch outside the policy mutex, on this worker.
        scratch.reset();source.reset();
        const auto preparation_finished=std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(mutex_);
        std::fprintf(stderr,"[ds41-iq1-prepare] layer=%d expert=%d dim=%d inter=%d resident_demotion=%d source_ms=%.3f encode_ms=%.3f total_ms=%.3f payload_bytes=%zu transient_peak=%zu\n",
            key.layer,key.expert,dim_,inter_,int(cold_demotions_.count(key)),
            std::chrono::duration<double,std::milli>(source_finished-source_started).count(),
            std::chrono::duration<double,std::milli>(encode_finished-encode_started).count(),
            std::chrono::duration<double,std::milli>(preparation_finished-preparation_started).count(),
            version.storage->charged_bytes(),peak);
        const auto intent=cold_demotions_.find(key);
        const bool current=cold_version==UINT64_MAX || (intent!=cold_demotions_.end() &&
            intent->second==cold_version && layers_.at(key.layer)->versions[key.expert]==cold_version);
        if(!current || stopping_ || !fast_work_allowed_locked() || !requests_.empty() ||
           (mtp_transition_.load() && (!transition_pool || !owner_control_cold_allowed_locked(key)))) {
            releases_.push_back(std::move(version.storage));fast_outstanding_.erase(key);++fast_counters_.deferrals;
        } else {
            fast_ready_.emplace_back();fast_ready_.back().key=key;
            fast_ready_.back().expected_version=cold_version;
            fast_ready_.back().version=std::move(version);fast_retry_until_.erase(key);++fast_counters_.prepared;
        }
    } catch(const std::exception &error) {
        if(transition_pool) {
            std::lock_guard<std::mutex> funding(transition_funding_mutex_);
            refresh_transition_pool_reserve();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        fast_outstanding_.erase(key);
        const bool deferred=dynamic_cast<const CapacityDeferred*>(&error) ||
            dynamic_cast<const common::PinnedExpertBudget::CapacityDeferred*>(&error) ||
            dynamic_cast<const quantization::Cancelled*>(&error) || dynamic_cast<const std::bad_alloc*>(&error);
        try {fast_retry_until_[key]=std::chrono::steady_clock::now()+
            (deferred?std::chrono::milliseconds(250):std::chrono::milliseconds(5000));}
        catch(const std::bad_alloc &){++fast_counters_.dropped;}
        const auto intent=cold_demotions_.find(key);
        const bool current=cold_version==UINT64_MAX || (intent!=cold_demotions_.end() &&
            intent->second==cold_version && layers_.at(key.layer)->versions[key.expert]==cold_version);
        if(current && deferred && fast_capacity_need_ && fast_work_allowed_locked() && !stopping_ && fast_requests_.size()<32) {
            try {fast_outstanding_.insert(key);fast_requests_.push_front(key);}
            catch(const std::bad_alloc &){fast_outstanding_.erase(key);++fast_counters_.dropped;}
        }
        if(deferred) {
            ++fast_counters_.deferrals;
            // One worker owns this thread. Bound repeated failure telemetry
            // across every expert, rather than emitting one line per retry.
            static thread_local auto last_admission_log=std::chrono::steady_clock::time_point{};
            const auto now=std::chrono::steady_clock::now();
            if(now-last_admission_log>=std::chrono::seconds(5)) {
                last_admission_log=now;
                std::fprintf(stderr,"[ds41-iq1-deferred] layer=%d expert=%d reason=\"%s\" expected_version=%llu current_version=%llu cold_intent=%d current=%d paused=%d sampled=%d cold_allowed=%d replacement=%d peak=%llu physical=%llu limit=%llu hot_cap=%llu cold_cap=%llu available=%llu reserve=%llu room=%llu cold_reserve=%llu cold_room=%llu quota=%llu queued=%zu cold_intents=%zu\n",
                    key.layer,key.expert,error.what(),(unsigned long long)cold_version,
                    (unsigned long long)layers_.at(key.layer)->versions[key.expert],
                    int(intent!=cold_demotions_.end()),int(current),int(diagnostic.paused),int(diagnostic.sampled),
                    int(diagnostic.cold),int(diagnostic.replacement),(unsigned long long)diagnostic.peak,
                    (unsigned long long)diagnostic.physical,(unsigned long long)diagnostic.limit,
                    (unsigned long long)diagnostic.hot_cap,(unsigned long long)diagnostic.cold_cap,
                    (unsigned long long)diagnostic.available,(unsigned long long)diagnostic.reserve,
                    (unsigned long long)diagnostic.room,(unsigned long long)diagnostic.cold_reserve,
                    (unsigned long long)diagnostic.cold_room,(unsigned long long)diagnostic.quota,
                    fast_requests_.size(),cold_demotions_.size());
            }
        }
        else {
            ++fast_counters_.failures;
            std::fprintf(stderr,"[ds41-fast-worker] layer=%d expert=%d retained current resident tier: %s\n",key.layer,key.expert,error.what());
        }
    }
    return true;
}

// Caller holds mutex_; all descriptor transfers are owner-stream ordered.
bool AdaptiveMixedRegistry::publish_fast_version(const Key &key,Version version,bool evict) {
    auto &layer=*layers_.at(key.layer);
    const auto status=hipEventQuery(layer.copied);
    if(status==hipErrorNotReady)return false;
    check(status);
    if(!evict) {
        const size_t part=size_t(dim_)*inter_/256*sizeof(block_iq1_s);
        if(version.format!=1 || !version.storage)throw std::invalid_argument("IQ1 owner required");
        for(int p=0;p<3;++p)if(!version.pointers[p] || version.storage->payload_bytes(p)!=part)
            throw std::invalid_argument("IQ1 geometry mismatch");
    }
    auto found=fast_versions_.find(key);
    if(evict && found==fast_versions_.end())return true;
    // Allocate all host metadata before copying a new descriptor.
    retired_.reserve(retired_.size()+1);
    const bool inserted=!evict && found==fast_versions_.end();
    if(inserted)found=fast_versions_.emplace(key,FastEntry{}).first;
    const Version &selected=evict?layer.preferred[key.expert]:version;
    const size_t count=size_t(3)*experts_;
    auto *pointers=static_cast<uintptr_t*>(layer.profile_staging);
    auto *formats=reinterpret_cast<uint8_t*>(pointers+6*count);
    for(int p=0;p<6;++p)pointers[p*count+experts_+key.expert]=selected.pointers[p];
    formats[experts_+key.expert]=selected.format;
    hipEvent_t done=nullptr;
    try {
        check(hipEventCreateWithFlags(&done,hipEventDisableTiming));
        check(hipMemcpyAsync(layer.profile_pointers,pointers,6*count*sizeof(uintptr_t),hipMemcpyHostToDevice,stream_));
        check(hipMemcpyAsync(layer.profile_formats,formats,count,hipMemcpyHostToDevice,stream_));
        check(hipEventRecord(done,stream_));check(hipEventRecord(layer.copied,stream_));
    } catch(...) {
        failed_=true;(void)hipStreamSynchronize(stream_);
        if(done)(void)hipEventDestroy(done);
        if(inserted)fast_versions_.erase(found);
        throw;
    }
    auto previous=std::move(found->second.version.storage);
    if(previous)fast_cached_bytes_-=previous->charged_bytes();
    if(evict) {fast_versions_.erase(found);++fast_counters_.evicted;}
    else {
        found->second.version=std::move(version);found->second.last_use=++fast_clock_;
        fast_cached_bytes_+=found->second.version.storage->charged_bytes();++fast_counters_.published;
    }
    ++layer.profile_epoch;
    retired_.push_back({std::move(previous),done});
    return true;
}
size_t AdaptiveMixedRegistry::maintain_fast_experts(size_t reclaim) {
    if(owner_freeze_ && owner_freeze_->purpose==TransactionPurpose::inspection)return 0;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto budget=budget_.stats();
    const size_t room=budget[0]<budget[1]?budget[1]-budget[0]:0;
    const size_t priority_bytes=pending_reserved_+compact_capacity_.bytes;
    const size_t priority_need=priority_bytes>room?priority_bytes-room:size_t(0);
    const bool priority=!fast_work_allowed_locked() || reclaim || priority_need || pressure_.severe;
    // READY payloads already own physical bytes. Publish before considering
    // more preparation credit, or those bytes look like pending retirement
    // and capacity retries can permanently prevent their publication.
    if(!priority) {
        for(int published=0;published<2 && !fast_ready_.empty();++published) {
            auto &ready=fast_ready_.front();
            if(ready.expected_version!=UINT64_MAX &&
               (!cold_demotions_.count(ready.key) || layers_.at(ready.key.layer)->versions[ready.key.expert]!=ready.expected_version)) {
                fast_outstanding_.erase(ready.key);releases_.push_back(std::move(ready.version.storage));
                fast_ready_.pop_front();++fast_counters_.deferrals;continue;
            }
            if(cold_demotions_.count(ready.key))break; // Resident publication owns this READY allocation.
            if(layers_.at(ready.key.layer)->active[ready.key.expert].format==1) {
                fast_outstanding_.erase(ready.key);releases_.push_back(std::move(ready.version.storage));
                fast_ready_.pop_front();++fast_counters_.deferrals;continue;
            }
            if(!publish_fast_version(ready.key,ready.version))break;
            fast_outstanding_.erase(ready.key);fast_ready_.pop_front();
        }
    }
    // A worker retry may be delayed while retirement credit already arrived.
    // Recompute the live deficit so repeated owner ticks cannot keep evicting
    // overlays against the original, now-stale capacity request.
    if(!priority && fast_capacity_need_) {
        const auto peak=fast_preparation_bytes();
        fast_capacity_need_=peak>room?peak-room:0;
    }
    const size_t fast_need=fast_capacity_need_;
    size_t wanted=std::max({reclaim,priority_need,fast_need});
    if(pressure_.severe)wanted=SIZE_MAX;
    const auto needed_for_resident=[&](const Key &key) {
        const auto &active=layers_.at(key.layer)->active[key.expert];
        return cold_demotions_.count(key) || pending_demotions_.count(key) ||
            (priority && active.storage && active.format!=1);
    };
    size_t retired=0;
    if(priority || wanted) {
      if(priority) {
        for(auto &ready:fast_ready_) {
            if(needed_for_resident(ready.key))continue;
            fast_outstanding_.erase(ready.key);releases_.push_back(std::move(ready.version.storage));
            ++fast_counters_.deferrals;
        }
        fast_ready_.erase(std::remove_if(fast_ready_.begin(),fast_ready_.end(),
            [&](const Ready &ready){return !needed_for_resident(ready.key);}),fast_ready_.end());
        for(auto it=fast_requests_.begin();it!=fast_requests_.end();) {
            if(cold_demotions_.count(*it)){++it;continue;}
            fast_outstanding_.erase(*it);it=fast_requests_.erase(it);
        }
      }
        // New compact demand should grow its working set rather than churn
        // its sole prepared expert while stale native overlays occupy room.
        // Retire one cold overlay at a time, keeping resident IQ2 available. Wait for leases/retirement before selecting another.
        const size_t physical=budget_.stats()[0];
        if(!priority && fast_need) {
            if(!pending_demotions_.empty() || !outstanding_.empty() || pending_reserved_ ||
               physical>active_owned_bytes_+fallback_hidden_bytes_+
                        global_quality_retained_bytes_+fast_cached_bytes_) {
                wake_.notify_one();return 0;
            }
            Key victim{-1,-1};double score=0;
            for(const auto &key:active_hot_keys_) {
                const auto &layer=*layers_.at(key.layer);
                if(layer.active[key.expert].format!=4)continue;
                const double candidate=promotion_score_locked(key);
                if(victim.layer<0 || candidate<score || (candidate==score && key<victim)) {
                    victim=key;score=candidate;
                }
            }
            if(victim.layer>=0) {
                pressure_demotions_.erase(victim);
                pending_demotions_.insert(victim);
                wake_.notify_one();return 0;
            }
        }
        while(retired<wanted && !fast_versions_.empty()) {
            auto cold=fast_versions_.end();
            for(auto it=fast_versions_.begin();it!=fast_versions_.end();++it) {
                if(needed_for_resident(it->first))continue;
                if(cold==fast_versions_.end() || it->second.last_use<cold->second.last_use)cold=it;
            }
            if(cold==fast_versions_.end())break;
            const auto bytes=cold->second.version.storage->charged_bytes();
            if(!publish_fast_version(cold->first,{},true))break;
            retired+=bytes;
        }
        // Only an actual successful admission clears the deficit: descriptor
        // retirement alone does not mean physical payload credit was refunded.
        if(priority)fast_capacity_need_=0;
        wake_.notify_one();return retired;
    }
    wake_.notify_one();
    return retired;
}
} // namespace luce::deepseek4
