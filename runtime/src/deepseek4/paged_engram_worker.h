#pragma once
#include "deepseek4_cpu_roctx.h"
#include "common/pinned_graph_metadata.h"
#include "deepseek4_engram.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <condition_variable>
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
    std::array<int32_t, 5> tokens_{}, slots_{};
    std::array<int64_t, 5> positions_{};
    size_t lanes_ = 0, context_count_ = 0, floats_ = 0;
    float *keys_ = nullptr;
    uint64_t read_us_ = 0;
    size_t read_calls_ = 0;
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
                std::fill_n(keys_, floats_, 0.f);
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
                    for (int layer = 0; layer < runtime_->n_layers() && ok; ++layer) {
                        ++read_calls_;
                        ok = runtime_->read_layer(context, tokens_.data(), int(positions_[0]), lanes_, layer,
                            keys_ + size_t(layer) * lanes_ * width, &error_, reader_.get());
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
               const int64_t *positions, const int32_t *slots, size_t lanes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_ || !runtime || !owner || !reader || !keys || !contexts || !tokens ||
            !positions || !slots || runtime->n_layers() < 1 || !lanes || lanes > 5 ||
            !context_count || context_count > 5 ||
            floats != size_t(runtime->n_layers()) * lanes * runtime->key_floats())
            return false;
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
        if (!thread_.joinable())
            thread_ = std::thread([this] { run(); });
        runtime_ = std::move(runtime);
        owner_ = std::move(owner);
        reader_ = std::move(reader);
        keys_ = keys;
        floats_ = floats;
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
} // namespace luce::common
