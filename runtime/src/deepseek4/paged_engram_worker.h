#pragma once
#include "deepseek4_cpu_roctx.h"
#include "common/pinned_graph_metadata.h"
#include "deepseek4_engram.h"
#include "paged_mtp_cohort_journal.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

namespace luce::common {
// One serialized job, using the gathered graph's existing admitted key payload
// and reader scratch. Only control state and five history snapshots live here.
class PagedEngramWorker {
    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread thread_;
    bool pending_ = false, active_ = false, done_ = true, stopping_ = false, ok_ = false;
    std::shared_ptr<const DeepSeek4EngramRuntime> runtime_;
    std::shared_ptr<PinnedGraphMetadata> owner_;
    std::shared_ptr<DeepSeek4EngramReadScratch> reader_;
    std::array<DeepSeek4EngramTokens, 5> contexts_;
    std::array<int32_t, PagedMtpCohortRows::max_rows> tokens_{}, slots_{};
    std::array<int64_t, PagedMtpCohortRows::max_rows> positions_{};
    size_t lanes_ = 0, context_count_ = 0, floats_ = 0;
    float *keys_ = nullptr;
    uint64_t read_us_ = 0;
    size_t read_calls_ = 0;
    bool seeded_ = false;
    int64_t work_id_ = 0;
    InferencePhase phase_ = InferencePhase::Unspecified;
    std::string error_;
    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            cv_.wait(lock, [&] { return pending_ || stopping_; });
            if (stopping_)
                return;
            pending_ = false;
            lock.unlock();
            const auto begin = std::chrono::steady_clock::now();
            bool ok = true;
            try {
                DeepSeek4RoctxPhaseScope phase(phase_);
                DeepSeek4CpuRoctxRange read_range("ds4.engram.worker_read",
                    deepseek4_cpu_roctx_metadata(-1, -1, int64_t(floats_ * sizeof(float)), work_id_));
                // start() initializes the admitted payload before publishing this job.
                const size_t width = runtime_->key_floats();
                // A speculative cohort is one chronological sequence. Hash all
                // its tokens per table and submit the rows in one I/O batch.
                // Heterogeneous/passive lanes retain the per-lane path below.
                bool consecutive = slots_[0] >= 0 && lanes_ <= reader_->max_tokens;
                for (size_t lane = 1; lane < lanes_; ++lane)
                    consecutive = consecutive && slots_[lane] == slots_[0] &&
                        positions_[lane] == positions_[0] + int64_t(lane);
                if (consecutive) {
                    auto &context = contexts_[size_t(slots_[0])];
                    const size_t first = seeded_ ? 1 : 0;
                    if (seeded_) context.put(int(positions_[0]),tokens_[0]);
                    for (int layer = 0; layer < runtime_->n_layers() && ok && first < lanes_; ++layer) {
                        ++read_calls_;
                        ok = runtime_->read_layer(context, tokens_.data()+first, int(positions_[0])+int(first), lanes_-first, layer,
                            keys_ + (size_t(layer) * lanes_ + first) * width, &error_, reader_.get());
                    }
                    if (ok) for (size_t lane = 0; lane < lanes_; ++lane)
                        context.put(int(positions_[lane]), tokens_[lane]);
                } else {
                    for (size_t lane = 0; lane < lanes_ && ok; ++lane) {
                        if (slots_[lane] < 0) continue;
                        auto &context = contexts_[size_t(slots_[lane])];
                        for (int layer = 0; layer < runtime_->n_layers(); ++layer) {
                            ++read_calls_;
                            if (!runtime_->read_layer(context, &tokens_[lane], int(positions_[lane]), 1,
                                    layer, keys_ + (size_t(layer) * lanes_ + lane) * width,
                                    &error_, reader_.get())) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) context.put(int(positions_[lane]), tokens_[lane]);
                    }
                }
            } catch (const std::exception &error) {
                ok = false;
                error_ = error.what();
            } catch (...) {
                ok = false;
                error_ = "unknown gathered Engram read failure";
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - begin)
                                     .count();
            lock.lock();
            ok_ = ok;
            read_us_ = uint64_t(elapsed);
            done_ = true;
            cv_.notify_all();
        }
    }

  public:
    PagedEngramWorker() = default;
    PagedEngramWorker(const PagedEngramWorker &) = delete;
    PagedEngramWorker &operator=(const PagedEngramWorker &) = delete;
    ~PagedEngramWorker() {
        finish();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable())
            thread_.join();
    }
    bool start(std::shared_ptr<const DeepSeek4EngramRuntime> runtime,
               std::shared_ptr<PinnedGraphMetadata> owner,
               std::shared_ptr<DeepSeek4EngramReadScratch> reader, float *keys, size_t floats,
               const DeepSeek4EngramTokens *contexts, size_t context_count, const int32_t *tokens,
               const int64_t *positions, const int32_t *slots, size_t lanes,
               const float *seed_keys = nullptr, const PagedMtpCohortRows *cohort = nullptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_ || !runtime || !owner || !reader || !keys || !contexts || !tokens ||
            !positions || !slots || runtime->n_layers() < 1 || !lanes || lanes > (cohort?PagedMtpCohortRows::max_rows:5) ||
            !context_count || context_count > 5 ||
            floats != size_t(runtime->n_layers()) * lanes * runtime->key_floats())
            return false;
        if(cohort) {
            if(cohort->rows!=lanes || cohort->slots>4 || seed_keys)return false;
            for(size_t row=0;row<lanes;++row)
                if(slots[row]!=cohort->row_slots[row] || positions[row]!=int64_t(cohort->identities[row].position))return false;
        }
        for (size_t lane = 0; lane < lanes; ++lane)
            if (slots[lane] >= 0 && (size_t(slots[lane]) >= context_count || positions[lane] < 0 ||
                                     positions[lane] > INT32_MAX))
                return false;
        const auto base = reinterpret_cast<uintptr_t>(owner->data()),
                   address = reinterpret_cast<uintptr_t>(keys);
        if (address < base || floats > owner->size() / sizeof(float) ||
            address - base > owner->size() - floats * sizeof(float))
            return false;
        std::array<int64_t, 5> last_positions;
        last_positions.fill(-1);
        for (size_t lane = 0; lane < lanes; ++lane) {
            if (slots[lane] < 0)
                continue;
            auto &last = last_positions[size_t(slots[lane])];
            if (last >= 0 && positions[lane] != last + 1)
                return false;
            last = positions[lane];
        }
        if(seed_keys) {
            if(slots[0]<0)return false;
            for(size_t lane=1;lane<lanes;++lane)
                if(slots[lane]!=slots[0] || positions[lane]!=positions[0]+int64_t(lane))return false;
        }
        if (!thread_.joinable())
            thread_ = std::thread([this] { run(); });
        runtime_ = std::move(runtime);
        owner_ = std::move(owner);
        reader_ = std::move(reader);
        keys_ = keys;
        floats_ = floats;
        std::fill_n(keys_,floats_,0.f);
        seeded_=seed_keys!=nullptr;
        if(seed_keys)for(int layer=0;layer<runtime_->n_layers();++layer)
            std::copy_n(seed_keys+size_t(layer)*runtime_->key_floats(),runtime_->key_floats(),
                keys_+size_t(layer)*lanes*runtime_->key_floats());
        lanes_ = lanes;
        context_count_ = context_count;
        std::copy_n(contexts, context_count, contexts_.begin());
        std::copy_n(tokens, lanes, tokens_.begin());
        std::copy_n(positions, lanes, positions_.begin());
        std::copy_n(slots, lanes, slots_.begin());
        error_.clear();
        read_calls_ = 0;
        phase_ = deepseek4_roctx_current_phase();
        if (work_id_ < INT64_MAX) ++work_id_;
        active_ = true;
        done_ = false;
        pending_ = true;
        cv_.notify_all();
        return true;
    }
    // Null contexts drain without publishing history (early return/cancel).
    bool finish(DeepSeek4EngramTokens *contexts = nullptr, size_t count = 0,
                uint64_t *read_us = nullptr, uint64_t *wait_us = nullptr,
                std::string *error = nullptr) {
        const auto begin = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(mutex_);
        if (!active_)
            return true;
        {
            DeepSeek4CpuRoctxRange wait_range("ds4.engram.consumer_wait",
                deepseek4_cpu_roctx_metadata(-1, -1, int64_t(floats_ * sizeof(float)), work_id_));
            cv_.wait(lock, [&] { return done_; });
        }
        const bool ok = ok_ && (!contexts || count == context_count_);
        if (ok && contexts)
            std::copy_n(contexts_.begin(), count, contexts);
        if (read_us)
            *read_us += read_us_;
        if (wait_us)
            *wait_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - begin)
                                     .count());
        if (error)
            *error = error_;
        active_ = false;
        runtime_.reset();
        owner_.reset();
        reader_.reset();
        keys_ = nullptr;
        return ok;
    }
    // Read only after finish has joined the job through its mutex boundary.
    size_t completed_read_calls() const { return read_calls_; }
    std::thread::id thread_id() const {
        return thread_.get_id();
    }
    class Drain {
        PagedEngramWorker *worker_;

      public:
        explicit Drain(PagedEngramWorker *worker) : worker_(worker) {}
        ~Drain() {
            if (worker_)
                worker_->finish();
        }
    };
};
// One optional known-token read, separate from graph input storage. The same
// serialized worker is reused for the subsequent complete verification cohort.
class PagedEngramSeedRead {
    std::shared_ptr<PagedEngramWorker> worker_;
    std::shared_ptr<PinnedGraphMetadata> owner_;
    std::shared_ptr<DeepSeek4EngramReadScratch> reader_;
    std::shared_ptr<const DeepSeek4EngramRuntime> runtime_;
    DeepSeek4EngramTokens before_;
    float *keys_;
    int32_t token_ = -1;
    int position_ = -1, slot_ = -1;
    bool active_ = false, cohort_ = false;
    std::array<int32_t,5> cohort_tokens_{};
    size_t cohort_count_=0;
    uint64_t pending_read_us_=0,pending_wait_us_=0;
    uint64_t cohort_started_=0,cohort_reused_=0,seed_join_wait_us_=0;
    uint64_t started_=0,reused_=0,mismatches_=0,failed_=0,cancelled_=0;
public:
    PagedEngramSeedRead(std::shared_ptr<PagedEngramWorker> worker,
        std::shared_ptr<PinnedGraphMetadata> owner,
        std::shared_ptr<DeepSeek4EngramReadScratch> reader,float *keys)
        :worker_(std::move(worker)),owner_(std::move(owner)),reader_(std::move(reader)),keys_(keys){}
    ~PagedEngramSeedRead(){cancel();if(started_)std::fprintf(stderr,
        "[ds41-engram-seed-summary] started=%llu reused=%llu mismatches=%llu failed=%llu cancelled=%llu cohort_started=%llu cohort_reused=%llu cohort_seed_join_wait_us=%llu\n",
        (unsigned long long)started_,(unsigned long long)reused_,(unsigned long long)mismatches_,
        (unsigned long long)failed_,(unsigned long long)cancelled_,
        (unsigned long long)cohort_started_,(unsigned long long)cohort_reused_,(unsigned long long)seed_join_wait_us_);}
    uint64_t reused()const{return reused_;}
    bool start(std::shared_ptr<const DeepSeek4EngramRuntime> runtime,
        const DeepSeek4EngramTokens &before,int32_t token,int position,int slot) {
        cancel();
        if(!runtime||slot<0||token<0||position<0)return false;
        before_=before;runtime_=std::move(runtime);token_=token;position_=position;slot_=slot;
        const int32_t local_slot=0;const int64_t p=position;
        active_=worker_->start(runtime_,owner_,reader_,keys_,
            size_t(runtime_->n_layers())*runtime_->key_floats(),&before_,1,&token_,&p,&local_slot,1);
        if(!active_)runtime_.reset();else ++started_;
        return active_;
    }
    // Joins before inspecting/copying payload. Neither success nor failure
    // publishes the seed worker's speculative history to the caller.
    const float *take(const DeepSeek4EngramRuntime *runtime,
        const DeepSeek4EngramTokens &before,int32_t token,int position,int slot,
        uint64_t *read_us=nullptr,uint64_t *wait_us=nullptr) {
        if(cohort_){cancel();return nullptr;}
        if(!active_)return nullptr;
        const bool same=runtime_.get()==runtime&&token_==token&&position_==position&&slot_==slot&&
            std::memcmp(&before_,&before,sizeof(before))==0;
        const bool ok=worker_->finish(nullptr,0,read_us,wait_us);
        active_=false;runtime_.reset();
        if(!ok)++failed_;else if(!same)++mismatches_;else ++reused_;
        return same&&ok?keys_:nullptr;
    }
    bool matches_cohort(const DeepSeek4EngramRuntime *runtime,
        const DeepSeek4EngramTokens &before,const int32_t *tokens,size_t count,int position,int slot) const {
        return active_&&cohort_&&runtime_.get()==runtime&&position_==position&&slot_==slot&&
            count==cohort_count_&&tokens&&std::equal(tokens,tokens+count,cohort_tokens_.begin())&&
            std::memcmp(&before_,&before,sizeof(before))==0;
    }
    bool start_cohort(std::shared_ptr<const DeepSeek4EngramRuntime> runtime,
        const DeepSeek4EngramTokens &before,const int32_t *tokens,size_t count,int position,int slot) {
        if(!runtime||!tokens||!count||count>5||reader_->max_tokens<count||slot<0||position<0||
           position>INT_MAX-int(count-1))return false;
        uint64_t seed_read=0,seed_wait=0;
        const float *first=take(runtime.get(),before,tokens[0],position,slot,&seed_read,&seed_wait);
        pending_read_us_=seed_read;pending_wait_us_=0;
        // This wait occurs before full_set. Keep its own aggregate so the
        // existing full_set-minus-consumer-wait timing remains meaningful.
        seed_join_wait_us_+=seed_wait;
        before_=before;runtime_=std::move(runtime);position_=position;slot_=slot;
        std::copy_n(tokens,count,cohort_tokens_.begin());cohort_count_=count;
        std::array<int64_t,5>positions{};std::array<int32_t,5>slots{};
        for(size_t i=0;i<count;++i)positions[i]=position+int(i);
        // First span retains the completed seed; initialization cannot overwrite it.
        float *payload=keys_+size_t(runtime_->n_layers())*runtime_->key_floats();
        active_=worker_->start(runtime_,owner_,reader_,payload,
            size_t(runtime_->n_layers())*count*runtime_->key_floats(),&before_,1,
            cohort_tokens_.data(),positions.data(),slots.data(),count,first);
        cohort_=active_;if(active_)++cohort_started_;else runtime_.reset();
        return active_;
    }
    bool finish_cohort(DeepSeek4EngramTokens &history,float *destination,size_t floats,
        uint64_t *read_us=nullptr,uint64_t *wait_us=nullptr,std::string *error=nullptr) {
        if(!active_||!cohort_||!destination||
           floats!=size_t(runtime_->n_layers())*cohort_count_*runtime_->key_floats())return false;
        DeepSeek4EngramTokens after;
        const bool ok=worker_->finish(&after,1,&pending_read_us_,&pending_wait_us_,error);
        if(read_us)*read_us+=pending_read_us_;
        if(wait_us)*wait_us+=pending_wait_us_;
        if(ok){std::copy_n(keys_+size_t(runtime_->n_layers())*runtime_->key_floats(),floats,destination);
            history=after;++cohort_reused_;}
        active_=cohort_=false;runtime_.reset();pending_read_us_=pending_wait_us_=0;
        return ok;
    }
    void cancel() noexcept {
        if(active_){++cancelled_;try{worker_->finish();}catch(...){std::terminate();}}
        active_=cohort_=false;runtime_.reset();pending_read_us_=pending_wait_us_=0;
    }
};
} // namespace luce::common
