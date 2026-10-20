#pragma once
// Same-process owner/worker boundary for the experimental resident decode graph.
// No file reads, waits for disk, or pointer publication occur on inference calls.
#include "../common/pinned_expert_storage.h"
#include "../common/linux_memory_pressure.h"
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <algorithm>
#include <thread>

namespace luce::deepseek4 {
class AdaptiveExpertRegistry {
  public:
    struct Version {
        std::array<const void *, 3> projection{}; // gate, up, down
        std::shared_ptr<void> owner;
        uint8_t format = 107;
        size_t charged_bytes = 0;
    };
    struct Usage {
        uint64_t count = 0, last_sequence = 0;
    };
    using Publish =
        std::function<bool(const void *const *, const void *const *, int, uint64_t, hipStream_t)>;
    struct Stats {
        size_t pending, ready, failures, published, retired;
    };

  private:
    struct Layer {
        std::array<const void *, 3> bases{};
        std::vector<Version> baseline, active;
        std::vector<Usage> usage;
        uint64_t epoch = 0;
        uintptr_t *staging_host = nullptr;
        uintptr_t *staging_device = nullptr;
        hipEvent_t staged = nullptr;
        ~Layer() {
            if (staged) {
                (void)hipEventSynchronize(staged);
                (void)hipEventDestroy(staged);
            }
            if (staging_device)
                (void)hipFree(staging_device);
            if (staging_host)
                (void)hipHostFree(staging_host);
        }
    };
    struct Request {
        int layer, expert;
        std::array<common::PinnedExpertRange, 3> ranges;
    };
    struct Ready {
        int layer, expert;
        Version version;
    };
    struct Retired {
        std::shared_ptr<void> owner;
        hipEvent_t event;
    };
    common::PinnedExpertBudget &budget_;
    Publish publish_;
    int device_;
    hipStream_t owner_stream_ = nullptr;
    bool failed_ = false;
    std::thread::id owner_thread_ = std::this_thread::get_id();
    std::map<int, std::unique_ptr<Layer>> layers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Request> requests_;
    std::deque<Ready> ready_;
    std::set<std::pair<int, int>> outstanding_;
    hipEvent_t last_use_ = nullptr;
    std::vector<Retired> retired_;
    std::thread worker_;
    bool stopping_ = false, paused_ = false;
    size_t failures_ = 0, published_ = 0;
    static void check(hipError_t error) {
        if (error != hipSuccess)
            throw std::runtime_error(hipGetErrorString(error));
    }
    void owner() const {
        if (owner_thread_ != std::this_thread::get_id())
            throw std::logic_error("adaptive publication requires inference owner thread");
    }
    void stream_owner(hipStream_t stream) {
        owner();
        if (failed_)
            throw std::runtime_error("adaptive registry publication failed; recreate runtime");
        int current = -1;
        check(hipGetDevice(&current));
        if (current != device_ || !stream)
            throw std::invalid_argument("adaptive owner device/stream mismatch");
        if (owner_stream_ && owner_stream_ != stream)
            throw std::invalid_argument("adaptive registry requires one inference stream");
        owner_stream_ = stream;
    }
    void work() {
        if (hipSetDevice(device_) != hipSuccess) {
            std::lock_guard<std::mutex> lock(mutex_);
            ++failures_;
            return;
        }
        for (;;) {
            Request request;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stopping_ || (!paused_ && !requests_.empty()); });
                if (stopping_)
                    return;
                request = std::move(requests_.front());
                requests_.pop_front();
            }
            try {
                // This is the ONLY filesystem operation; it runs on the worker.
                auto storage = common::PinnedExpertStorage::load(budget_, request.ranges);
                Version version;
                for (size_t j = 0; j < 3; ++j)
                    version.projection[j] = storage->projection(j);
                version.owner = storage;
                version.charged_bytes = storage->charged_bytes();
                std::lock_guard<std::mutex> lock(mutex_);
                if (!stopping_ && ready_.size() < 64)
                    ready_.push_back({request.layer, request.expert, std::move(version)});
                else
                    outstanding_.erase({request.layer, request.expert});
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                ++failures_;
                outstanding_.erase({request.layer, request.expert});
                // Failure preserves the resident baseline; inference never waits.
            }
        }
    }
    bool install(int layer_id, int expert, Version version, hipStream_t stream) {
        stream_owner(stream);
        if (version.format != 107 || !version.owner || !version.projection[0] ||
            !version.projection[1] || !version.projection[2])
            throw std::invalid_argument("only complete same-format107 versions supported");
        auto &layer = *layers_.at(layer_id);
        const auto state = hipEventQuery(layer.staged);
        if (state == hipErrorNotReady)
            return false;
        check(state);
        const size_t count = layer.active.size();
        for (size_t e = 0; e < count; ++e)
            for (size_t j = 0; j < 3; ++j)
                layer.staging_host[j * count + e] = reinterpret_cast<uintptr_t>(
                    e == size_t(expert) ? version.projection[j] : layer.active[e].projection[j]);
        // Allocate completion metadata before enqueuing any mutation. A failed
        // callback can have scheduled copies; fail closed and drain this stream
        // before stack owners/staging can be reused or destroyed.
        retired_.reserve(retired_.size() + 1);
        hipEvent_t done = nullptr;
        check(hipEventCreateWithFlags(&done, hipEventDisableTiming));
        try {
            check(hipMemcpyAsync(layer.staging_device, layer.staging_host,
                                 3 * count * sizeof(uintptr_t), hipMemcpyHostToDevice, stream));
            const void *tables[3] = {layer.staging_device, layer.staging_device + count,
                                     layer.staging_device + 2 * count};
            if (!publish_(layer.bases.data(), tables, int(count), layer.epoch, stream))
                throw std::runtime_error("adaptive triple publication rejected");
            check(hipEventRecord(done, stream));
            check(hipEventRecord(layer.staged, stream));
        } catch (...) {
            failed_ = true;
            (void)hipStreamSynchronize(stream);
            (void)hipEventDestroy(done);
            throw;
        }
        auto old = std::move(layer.active[size_t(expert)]);
        layer.active[size_t(expert)] = std::move(version);
        ++layer.epoch;
        retired_.push_back({std::move(old.owner), done});
        ++published_;
        return true;
    }

  public:
    AdaptiveExpertRegistry(common::PinnedExpertBudget &budget, Publish publish, int device)
        : budget_(budget), publish_(std::move(publish)), device_(device) {
        if (!publish_)
            throw std::invalid_argument("adaptive publication callback required");
        check(hipEventCreateWithFlags(&last_use_, hipEventDisableTiming));
        worker_ = std::thread([this] { work(); });
    }
    ~AdaptiveExpertRegistry() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_all();
        worker_.join();
        if (last_use_) {
            (void)hipEventSynchronize(last_use_);
            (void)hipEventDestroy(last_use_);
        }
        for (auto &retired : retired_) {
            (void)hipEventSynchronize(retired.event);
            (void)hipEventDestroy(retired.event);
        }
        // Layer destructors wait for their last publication before freeing staging.
    }
    void bind_layer(int id, std::array<const void *, 3> bases, std::vector<Version> baseline) {
        owner();
        if (layers_.count(id) || baseline.empty() || baseline.size() > 4096)
            throw std::invalid_argument("invalid adaptive layer baseline");
        for (const auto &version : baseline)
            if (!version.owner || version.format != 107 || !version.projection[0] ||
                !version.projection[1] || !version.projection[2])
                throw std::invalid_argument("every expert requires an owned ready baseline");
        for (size_t j = 0; j < 3; ++j)
            if (!bases[j])
                throw std::invalid_argument("null projection base");
        auto layer = std::make_unique<Layer>();
        layer->bases = bases;
        layer->baseline = baseline;
        layer->active = std::move(baseline);
        layer->usage.resize(layer->active.size());
        const size_t bytes = 3 * layer->active.size() * sizeof(uintptr_t);
        check(hipHostMalloc((void **)&layer->staging_host, bytes, hipHostMallocDefault));
        check(hipMalloc((void **)&layer->staging_device, bytes));
        check(hipEventCreateWithFlags(&layer->staged, hipEventDisableTiming));
        layers_.emplace(id, std::move(layer));
    }
    bool request_load(int layer, int expert, std::array<common::PinnedExpertRange, 3> ranges) {
        owner();
        auto &entry = *layers_.at(layer);
        if (expert < 0 || size_t(expert) >= entry.active.size())
            throw std::out_of_range("unknown adaptive expert");
        std::lock_guard<std::mutex> lock(mutex_);
        if (paused_ || requests_.size() + ready_.size() >= 64)
            return false;
        if (!outstanding_.insert({layer, expert}).second)
            return false;
        requests_.push_back({layer, expert, std::move(ranges)});
        wake_.notify_one();
        return true;
    }
    size_t publish_ready(hipStream_t stream, bool transaction_active = false) {
        owner();
        if (!stream)
            throw std::invalid_argument("explicit adaptive inference stream required");
        if (transaction_active)
            return 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (paused_)
                return 0;
        }
        size_t count = 0;
        std::deque<Ready> ready;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ready.swap(ready_);
        }
        for (auto &item : ready) {
            if (install(item.layer, item.expert, item.version, stream)) {
                ++count;
                std::lock_guard<std::mutex> lock(mutex_);
                outstanding_.erase({item.layer, item.expert});
            } else {
                std::lock_guard<std::mutex> lock(mutex_);
                ready_.push_back(std::move(item));
            }
        }
        collect();
        return count;
    }
    // Consume only completed asynchronous usage journals; never fetch routes or
    // wait for a device event here. The journal producer belongs to the graph.
    void observe_use(int layer, int expert, uint64_t count, uint64_t sequence) {
        owner();
        auto &usage = layers_.at(layer)->usage.at(size_t(expert));
        usage.count += count;
        if (count)
            usage.last_sequence = std::max(usage.last_sequence, sequence);
    }
    void pause_promotions(bool value) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            paused_ = value;
        }
        wake_.notify_all();
    }
    bool demote(int layer, int expert, hipStream_t stream, bool transaction_active = false) {
        owner();
        if (transaction_active)
            return false;
        auto &entry = *layers_.at(layer);
        return install(layer, expert, entry.baseline.at(size_t(expert)), stream);
    }
    // Called after each complete graph; retains active versions through shutdown.
    void record_use(hipStream_t stream) {
        stream_owner(stream);
        const auto status = hipEventRecord(last_use_, stream);
        if (status != hipSuccess) {
            failed_ = true;
            (void)hipStreamSynchronize(stream);
            check(status);
        }
    }
    // Consume a coalesced background pressure decision only at an owner boundary.
    // Ordinary pressure pauses admission. Severe pressure demotes rarely/least
    // recently used upgrades first; complete baseline unload is a separate policy.
    size_t apply_pressure(const common::LinuxPressureDecision &decision, hipStream_t stream,
                          bool transaction_active = false) {
        owner();
        pause_promotions(decision.pause_promotions);
        if (!decision.severe || transaction_active || !decision.reclaim_bytes)
            return 0;
        struct Candidate {
            int layer, expert;
            Usage usage;
            size_t bytes;
        };
        std::vector<Candidate> choices;
        for (const auto &pair : layers_) {
            const auto &layer = *pair.second;
            for (size_t expert = 0; expert < layer.active.size(); ++expert)
                if (layer.active[expert].owner != layer.baseline[expert].owner)
                    choices.push_back({pair.first, int(expert), layer.usage[expert],
                                       layer.active[expert].charged_bytes});
        }
        std::sort(choices.begin(), choices.end(), [](const Candidate &a, const Candidate &b) {
            if (a.usage.count != b.usage.count)
                return a.usage.count < b.usage.count;
            return a.usage.last_sequence < b.usage.last_sequence;
        });
        size_t scheduled = 0;
        for (const auto &candidate : choices) {
            if (demote(candidate.layer, candidate.expert, stream))
                scheduled += candidate.bytes;
            if (scheduled >= decision.reclaim_bytes)
                break;
        }
        // Scheduled bytes can remain held until completion events retire; never
        // report them as already reclaimed physical memory.
        return scheduled;
    }
    void collect() {
        owner();
        for (auto it = retired_.begin(); it != retired_.end();) {
            const auto status = hipEventQuery(it->event);
            if (status == hipErrorNotReady) {
                ++it;
                continue;
            }
            check(status);
            check(hipEventDestroy(it->event));
            it = retired_.erase(it);
        }
    }
    Stats stats() {
        owner();
        std::lock_guard<std::mutex> lock(mutex_);
        return {requests_.size(), ready_.size(), failures_, published_, retired_.size()};
    }
};
} // namespace luce::deepseek4
