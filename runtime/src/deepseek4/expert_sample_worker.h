#pragma once
#include "expert_maintenance.h"
#include "expert_sample_focus.h"
#include "../common/pinned_owner_pool.h"
#include "../common/pinned_shared_owner.h"
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-layout.h"
#include <array>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <set>

namespace luce::deepseek4::maintenance {
// Fixed pinned records are allocated at admission. The producer uses try_lock
// and drops on contention/fullness. No IO, wait, heap allocation or GPU call is
// performed by offer(). Evaluators run only on the maintenance thread.
class SampleWorker {
  public:
    using Evaluator = std::function<bool(const SampleBatch &, const IdleLease &)>;

  private:
    struct Record {
        int layer = -1;
        uint64_t generation = 0;
        ds41_sample_record data{};
    };
    static constexpr size_t capacity = 256;
    std::shared_ptr<common::PinnedOwnerPool> pool_;
    std::shared_ptr<IdleState> state_;
    std::array<std::shared_ptr<Record>, capacity> records_;
    std::shared_ptr<SampleFocusHistory> focus_;
    std::array<size_t, capacity> queue_{};
    size_t head_ = 0, size_ = 0, next_ = 0;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    Evaluator evaluator_;
    std::thread thread_;
    std::atomic<uint64_t> offered_{0}, dropped_{0}, evaluated_{0};
    std::atomic<uint64_t> cancelled_{0}, evaluation_errors_{0}, dwell_resets_{0};
    std::atomic<uint64_t> train_request_transitions_{0}, validation_request_transitions_{0};
    std::atomic<uint64_t> processed_{0}, request_transitions_{0}, focus_dropped_{0},
        focus_replaced_{0}, duplicate_dropped_{0}, request_cap_dropped_{0};
    std::atomic<bool> failed_{false};
    void work_impl() {
        std::map<std::pair<int, int>, SampleBatch> banks;
        std::map<std::pair<int, int>, uint64_t> cooldown;
        std::set<std::pair<int, int>> continuations;
        bool continuation_only = false;
        uint64_t last_generation = state_->generation.load();
        auto idle_since = std::chrono::steady_clock::now();
        uint64_t last_observed_request = 0;
        for (;;) {
            std::shared_ptr<Record> record;
            Evaluator evaluator;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait_for(lock, std::chrono::milliseconds(50),
                               [&] { return stopping_ || size_; });
                if (stopping_)
                    return;
                if (size_) {
                    record = records_[queue_[head_]];
                    head_ = (head_ + 1) % capacity;
                    --size_;
                }
                evaluator = evaluator_;
            }
            if (record) {
                ++processed_;
                focus_->next_record(record->data.request_hash);
                if (record->data.request_hash != last_observed_request) {
                    ++request_transitions_;
                    if (request_split(record->data.request_hash) == SampleSplit::train)
                        ++train_request_transitions_;
                    else
                        ++validation_request_transitions_;
                    last_observed_request = record->data.request_hash;
                }
                for (int route = 0; route < DS41_SAMPLE_ROUTES; ++route) {
                    const int expert = record->data.ids[route];
                    if (!SampleFocusHistory::valid(record->layer, expert) ||
                        !std::isfinite(record->data.routing[route]) ||
                        record->data.routing[route] <= 0)
                        continue;
                    focus_->observe(record->layer, expert, record->data.request_hash,
                                    record->data.position);
                    auto key = std::make_pair(record->layer, expert);
                    auto held = cooldown.find(key);
                    if (held != cooldown.end() && record->generation < held->second)
                        continue;
                    if (!banks.count(key) && banks.size() >= 8) {
                        auto victim = focus_->victim(banks, key.first, key.second);
                        if (victim == banks.end()) {
                            ++focus_dropped_;
                            continue;
                        }
                        // Frozen older cohorts retain their own Sample.backing leases.
                        // Erasing this bank cannot recycle those immutable pinned records.
                        banks.erase(victim);
                        ++focus_replaced_;
                    }
                    if (!banks.count(key))
                        focus_->admitted(key.first, key.second);
                    auto &batch = banks[key];
                    batch.layer = key.first;
                    batch.expert = key.second;
                    batch.generation = record->generation;

                    bool duplicate = false;
                    size_t request_samples = 0;
                    for (const auto &sample : batch.samples) {
                        if (sample.request_hash == record->data.request_hash)
                            ++request_samples;
                        if (sample.request_hash == record->data.request_hash &&
                            sample.position == record->data.position)
                            duplicate = true;
                    }
                    if (duplicate) {
                        ++duplicate_dropped_;
                        continue;
                    }
                    if (request_samples >= 2) {
                        ++request_cap_dropped_;
                        continue;
                    }
                    // Keep heldout evidence when a long training-only burst arrives.
                    // Both strata rotate independently; total remains <=24 records.
                    const auto split = request_split(record->data.request_hash);
                    const size_t split_limit = split == SampleSplit::train ? 16 : 8;
                    size_t split_count = 0;
                    for (const auto &held : batch.samples)
                        split_count += held.split == split;
                    if (split_count >= split_limit) {
                        auto oldest =
                            std::find_if(batch.samples.begin(), batch.samples.end(),
                                         [&](const Sample &held) { return held.split == split; });
                        batch.samples.erase(oldest);
                    }
                    Sample sample;
                    sample.layer = key.first;
                    sample.expert = key.second;
                    sample.request_hash = record->data.request_hash;
                    sample.position = record->data.position;
                    sample.precision_epoch = record->data.precision_epoch;
                    sample.routing = record->data.routing[route];
                    sample.split = split;
                    sample.values = record->data.values;
                    sample.width = DS41_SAMPLE_WIDTH;
                    sample.backing = record;
                    batch.samples.push_back(std::move(sample));
                }
            }
            const auto generation = state_->generation.load(std::memory_order_acquire);
            // Actual foreground entry AND exit bump generation. A transient idle
            // owner holds foreground for exclusion but must not restart this clock.
            // IdleLease still prohibits evaluation during either kind of activity.
            if (generation != last_generation || state_->pressure.load()) {
                ++dwell_resets_;
                continuations.clear();
                continuation_only = false;
                last_generation = generation;
                idle_since = std::chrono::steady_clock::now();
                continue;
            }
            if (!evaluator || idle_since == std::chrono::steady_clock::time_point::max() ||
                std::chrono::steady_clock::now() - idle_since < std::chrono::seconds(2))
                continue;
            IdleLease lease(state_, generation);
            bool interrupted = false;
            std::set<std::pair<int, int>> next_continuations;
            for (auto it = banks.begin(); it != banks.end();) {
                if (lease.cancelled()) {
                    ++cancelled_;
                    interrupted = true;
                    break;
                }
                if ((continuation_only && !continuations.count(it->first)) ||
                    it->second.samples.empty()) {
                    ++it;
                    continue;
                }
                bool retire = false;
                try {
                    IdleEvaluation active(*state_);
                    lease.checkpoint(); // Increment BEFORE rechecking pressure: transition sees us
                                        // or we see cancellation.
                    const auto &bank = it->second;
                    std::array<uint64_t, 24> train{}, validation{};
                    size_t nt = 0, nv = 0;
                    for (const auto &sample : bank.samples) {
                        auto &ids = sample.split == SampleSplit::train ? train : validation;
                        auto &count = sample.split == SampleSplit::train ? nt : nv;
                        bool seen = false;
                        for (size_t j = 0; j < count; ++j)
                            seen |= ids[j] == sample.request_hash;
                        if (!seen && count < ids.size())
                            ids[count++] = sample.request_hash;
                    }
                    std::fprintf(stderr,
                                 "[ds41-sample-focus] layer=%d expert=%d rows=%zu "
                                 "train_requests=%zu validation_requests=%zu first_request=%llu "
                                 "last_request=%llu generation=%llu observed_train_transitions=%u "
                                 "observed_validation_transitions=%u\n",
                                 bank.layer, bank.expert, bank.samples.size(), nt, nv,
                                 (unsigned long long)bank.samples.front().request_hash,
                                 (unsigned long long)bank.samples.back().request_hash,
                                 (unsigned long long)bank.generation,
                                 focus_->train_transitions(bank.layer, bank.expert),
                                 focus_->validation_transitions(bank.layer, bank.expert));
                    retire = evaluator(it->second, lease);
                    ++evaluated_;
                } catch (const IdleContinuation &) {
                    next_continuations.insert(it->first);
                    ++evaluated_; // Bounded progress, not a numerical-quality verdict.
                } catch (const IdleCancelled &) {
                    ++cancelled_;
                    interrupted = true;
                    break;
                } catch (const std::exception &) {
                    ++evaluation_errors_; /* Keep samples; never publish failed work. */
                }
                // Evaluator freezes any older validation it needs before releasing
                // this focus slot; subsequent captures may select another expert.
                if (retire) {
                    if (cooldown.size() >= 64)
                        cooldown.erase(cooldown.begin());
                    cooldown[it->first] = generation + 16;
                    it = banks.erase(it);
                } else
                    ++it;
            }
            // One ordinary pass per foreground epoch; only explicit bounded
            // continuations schedule another pass without new observations.
            // A transient idle-owner guard does not change request generation. It
            // must retry after release instead of permanently parking at max(). Real
            // foreground/pressure is still caught above and restarts the idle dwell.
            continuations = std::move(next_continuations);
            continuation_only = !interrupted && !continuations.empty();
            // Discovery alone may continue without new traffic, but only its
            // requested banks and after another idle dwell (never a busy loop).
            idle_since = interrupted ? std::chrono::steady_clock::now() - std::chrono::seconds(2)
                : continuation_only ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point::max();
        }
    }
    void work() noexcept {
        try {
            work_impl();
        } catch (...) {
            failed_ = true;
            state_->pressure.store(true, std::memory_order_release);
            state_->generation.fetch_add(1, std::memory_order_acq_rel);
        }
    }

  public:
    explicit SampleWorker(std::shared_ptr<IdleState> state)
        : pool_(common::PinnedOwnerPool::create()), state_(std::move(state)) {
        for (auto &record : records_) {
            record = common::pinned_shared_owner<Record>(pool_);
        }
        focus_ = common::pinned_shared_owner<SampleFocusHistory>(pool_);
        thread_ = std::thread([this] { work(); });
    }
    void shutdown() noexcept {
        state_->stopping.store(true, std::memory_order_release);
        state_->generation.fetch_add(1, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_)
                return;
            stopping_ = true;
        }
        wake_.notify_all();
        if (thread_.joinable())
            thread_.join();
    }
    ~SampleWorker() { shutdown(); }
    void set_evaluator(Evaluator evaluator) {
        std::lock_guard<std::mutex> lock(mutex_);
        evaluator_ = std::move(evaluator);
        wake_.notify_all();
    }
    void wake() noexcept { wake_.notify_all(); }
    bool offer(int layer, uint64_t generation, const ds41_sample_record &sample) noexcept {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock || size_ == capacity || state_->pressure.load()) {
            ++dropped_;
            return false;
        }
        for (size_t n = 0; n < capacity; ++n) {
            const size_t index = (next_ + n) % capacity;
            // The records_ owner plus any queued/banked lease protect immutable data.
            bool queued = false;
            for (size_t j = 0; j < size_; ++j)
                if (queue_[(head_ + j) % capacity] == index) {
                    queued = true;
                    break;
                }
            if (queued || records_[index].use_count() != 1)
                continue;
            auto &record = *records_[index];
            record.layer = layer;
            record.generation = generation;
            record.data = sample;
            queue_[(head_ + size_) % capacity] = index;
            ++size_;
            next_ = (index + 1) % capacity;
            ++offered_;
            wake_.notify_one();
            return true;
        }
        ++dropped_;
        return false;
    }
    bool failed() const { return failed_.load(); }
    uint64_t offered() const { return offered_.load(); }
    uint64_t dropped() const { return dropped_.load(); }
    uint64_t evaluated() const { return evaluated_.load(); }
    uint64_t train_request_transitions() const { return train_request_transitions_.load(); }
    uint64_t validation_request_transitions() const {
        return validation_request_transitions_.load();
    }
    uint64_t records_processed() const { return processed_.load(); }
    uint64_t request_transitions() const { return request_transitions_.load(); }
    uint64_t focus_dropped() const { return focus_dropped_.load(); }
    uint64_t focus_replaced() const { return focus_replaced_.load(); }
    uint64_t duplicate_dropped() const { return duplicate_dropped_.load(); }
    uint64_t request_cap_dropped() const { return request_cap_dropped_.load(); }
    uint64_t cancelled_evaluations() const { return cancelled_.load(); }
    uint64_t evaluation_errors() const { return evaluation_errors_.load(); }
    uint64_t dwell_resets() const { return dwell_resets_.load(); }
};
} // namespace luce::deepseek4::maintenance
