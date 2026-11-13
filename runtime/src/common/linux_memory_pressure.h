// Background-only Linux telemetry. No proc/cgroup IO on the inference thread.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace luce::common {
struct LinuxPressureSample {
    uint64_t available = 0;
    uint64_t cgroup_headroom = UINT64_MAX;
    uint64_t cgroup_high_events = 0, cgroup_oom_events = 0;
    uint64_t process_locked = 0, process_swap = 0;
    uint64_t additional_reserve = 0;
    double some_avg10 = 0, full_avg10 = 0;
};
enum class PressureReason { quiet, moderate, severe, recovery, unavailable };
struct LinuxPressureDecision {
    bool pause_promotions = true;
    bool severe = false;
    uint64_t reclaim_bytes = 0;
    PressureReason reason = PressureReason::unavailable;
    // Spendable physical headroom after host and not-yet-materialized reserves.
    // Updated by the background probe; UINT64_MAX means no usable sample.
    uint64_t optional_headroom = UINT64_MAX;
    // Only an unmaterialized execution promise caused the pause. Work that
    // owns a ticket inside that promise need not request extra physical room.
    bool reserve_only = false;
};

// Idle KV is optional resident state. A future reservation alone must not
// churn it. Once live inference is trying to materialize that reservation,
// cold checkpoints may yield room so admission cannot deadlock behind them.
inline bool pressure_requires_idle_cache_spill(const LinuxPressureDecision &decision,
                                              bool valid,uint64_t age_ms,
                                              bool materializing_workspace=false) noexcept {
    return valid&&age_ms<=2000&&(!decision.reserve_only||materializing_workspace)&&
        (decision.reason==PressureReason::moderate||decision.reason==PressureReason::severe);
}

class LinuxPressureProbe {
    std::filesystem::path proc_, cgroup_;
    static std::string read(const std::filesystem::path & path, bool required = false) {
        std::ifstream file(path);
        if (!file && required) throw std::runtime_error("memory telemetry unavailable");
        std::ostringstream text; text << file.rdbuf(); return text.str();
    }
    static uint64_t bytes_field(const std::string & text, const std::string & wanted) {
        std::istringstream lines(text); std::string line;
        while (std::getline(lines,line)) {
            std::istringstream fields(line); std::string key; uint64_t value;
            if (fields >> key >> value && key == wanted) {
                if (value > UINT64_MAX / 1024) throw std::runtime_error("memory field overflow");
                return value * 1024;
            }
        }
        return UINT64_MAX;
    }
    static void pressure(const std::string & text, LinuxPressureSample & sample) {
        std::istringstream lines(text); std::string line;
        while (std::getline(lines,line)) {
            std::istringstream fields(line); std::string kind, field;
            fields >> kind;
            while (fields >> field) if (field.rfind("avg10=",0) == 0) {
                double value = std::stod(field.substr(6));
                if (!(value >= 0 && value <= 100)) throw std::runtime_error("invalid memory PSI");
                if (kind == "some") sample.some_avg10 = std::max(sample.some_avg10,value);
                if (kind == "full") sample.full_avg10 = std::max(sample.full_avg10,value);
            }
        }
    }
public:
    explicit LinuxPressureProbe(std::filesystem::path proc = "/proc",
                               std::filesystem::path cgroup = "/sys/fs/cgroup")
        : proc_(std::move(proc)), cgroup_(std::move(cgroup)) {}
    LinuxPressureSample sample() const {
        LinuxPressureSample result;
        result.available = bytes_field(read(proc_/"meminfo",true), "MemAvailable:");
        if (result.available == UINT64_MAX) throw std::runtime_error("MemAvailable missing");
        const auto status = read(proc_/"self/status");
        const auto locked = bytes_field(status,"VmLck:");
        const auto swap = bytes_field(status,"VmSwap:");
        result.process_locked = locked == UINT64_MAX ? 0 : locked;
        result.process_swap = swap == UINT64_MAX ? 0 : swap;
        pressure(read(proc_/"pressure/memory"),result);
        std::istringstream membership(read(proc_/"self/cgroup")); std::string line;
        while (std::getline(membership,line)) if (line.rfind("0::",0) == 0) {
            const auto relative = std::filesystem::path(line.substr(3)).relative_path();
            for (const auto & part : relative) if (part == "..")
                throw std::runtime_error("unsafe cgroup path");
            const auto root = cgroup_.lexically_normal();
            auto current = (root/relative).lexically_normal();
            while (true) {
                pressure(read(current/"memory.pressure"),result);
                const auto usage = read(current/"memory.current");
                if (!usage.empty()) {
                    const auto used = std::stoull(usage);
                    for (auto name : {"memory.max","memory.high"}) {
                        const auto value = read(current/name);
                        if (!value.empty() && value.rfind("max",0) != 0) {
                            const auto limit = std::stoull(value);
                            result.cgroup_headroom = std::min(result.cgroup_headroom,
                                uint64_t(limit > used ? limit-used : 0));
                        }
                    }
                }
                std::istringstream events(read(current/"memory.events"));
                std::string name; uint64_t count;
                while (events >> name >> count) {
                    if (name == "high") result.cgroup_high_events += count;
                    if (name == "oom" || name == "oom_kill") result.cgroup_oom_events += count;
                }
                if (current == root) break;
                auto parent = current.parent_path();
                if (parent == current) throw std::runtime_error("cgroup ancestor traversal failed");
                current = parent;
            }
            break;
        }
        return result;
    }
};

inline bool blocks_admitted_maintenance(const LinuxPressureDecision &decision) noexcept {
    return decision.severe || (decision.pause_promotions && !decision.reserve_only);
}
inline uint64_t unallocated_workspace_bytes(uint64_t capacity, uint64_t physical) noexcept {
    return capacity > physical ? capacity - physical : 0;
}
inline const char *pressure_reason_name(PressureReason reason) noexcept {
    switch (reason) {
    case PressureReason::quiet:
        return "quiet";
    case PressureReason::moderate:
        return "moderate";
    case PressureReason::severe:
        return "severe";
    case PressureReason::recovery:
        return "recovery";
    case PressureReason::unavailable:
        return "unavailable";
    }
    return "unknown";
}
class LinuxPressurePolicy {
    uint64_t reserve_, future_reserve_ = 0, last_high_ = 0, last_oom_ = 0;
    bool initialized_ = false, last_reserve_only_ = false;
    std::chrono::steady_clock::time_point last_pressure_{};
    std::chrono::milliseconds recovery_;
public:
    explicit LinuxPressurePolicy(uint64_t reserve = 8ull<<30,
                                 std::chrono::milliseconds recovery = std::chrono::seconds(30))
        : reserve_(reserve), recovery_(recovery) {
        if (recovery.count() < 0) throw std::invalid_argument("negative recovery hold");
    }
    void set_future_reserve(uint64_t bytes) { future_reserve_ = bytes; }
    LinuxPressureDecision unavailable() {
        last_pressure_ = std::chrono::steady_clock::now();
        last_reserve_only_ = false;
        return {};
    }
    LinuxPressureDecision decide(const LinuxPressureSample & sample,
            std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) {
        const bool high = initialized_ && sample.cgroup_high_events > last_high_;
        const bool oom = initialized_ && sample.cgroup_oom_events > last_oom_;
        initialized_ = true; last_high_ = sample.cgroup_high_events; last_oom_ = sample.cgroup_oom_events;
        const auto headroom = std::min(sample.available,sample.cgroup_headroom);
        const bool severe = headroom < reserve_ || sample.full_avg10 >= 1 || oom ||
                            sample.process_swap != 0;
        const uint64_t future = std::max(future_reserve_, sample.additional_reserve);
        const uint64_t admission = future > UINT64_MAX - reserve_ ? UINT64_MAX : reserve_ + future;
        const bool actual_pressure = severe || sample.some_avg10 >= 5 || high;
        const bool moderate = actual_pressure || headroom < admission;
        if (moderate) {
            last_pressure_ = now;
            last_reserve_only_ = !actual_pressure;
            // Only physical deficits prescribe a byte target. PSI/event-only
            // pressure signals urgency; the owner chooses optional eviction.
            return {true,
                    severe,
                    headroom < reserve_ ? reserve_ - headroom : 0,
                    severe ? PressureReason::severe : PressureReason::moderate,
                    headroom > admission ? headroom - admission : 0,
                    last_reserve_only_};
        }
        if (last_pressure_ != std::chrono::steady_clock::time_point{} && now-last_pressure_ < recovery_)
            return {true,
                    false,
                    0,
                    PressureReason::recovery,
                    headroom > admission ? headroom - admission : 0,
                    last_reserve_only_};
        return {false,false,0,PressureReason::quiet,headroom-admission};
    }
};

// Optional expert capacity is a moving admission window, not a configured cache
// size. Physical samples already include currently pinned owners, so add only
// genuinely free headroom. A bounded allocation runway prevents a quiet sample
// from authorizing a burst consuming all spare memory before the next poll.
struct ExpertMemoryAllowance {
    uint64_t limit = 0;
    uint64_t reclaim = 0;
};
inline ExpertMemoryAllowance expert_memory_allowance(
        uint64_t owned, const LinuxPressureDecision &decision) {
    constexpr uint64_t runway = 1ull << 30;
    constexpr uint64_t pressure_step = 64ull << 20;
    if (decision.reason == PressureReason::unavailable)
        return {owned, 0}; // Telemetry failure freezes new allocation, not inference.
    if (decision.pause_promotions || decision.severe) {
        // Recovery hysteresis pauses allocation without repeatedly draining a
        // healthy resident set. Active PSI/events with no byte deficit still
        // require optional reclamation to relieve pressure.
        uint64_t reclaim = decision.reclaim_bytes;
        if (decision.reason == PressureReason::moderate ||
            decision.reason == PressureReason::severe)
            reclaim = std::max(reclaim, std::min(runway, std::max(pressure_step, owned / 8)));
        reclaim = std::min(owned, reclaim);
        return {owned-reclaim, reclaim};
    }
    const uint64_t growth = decision.optional_headroom == UINT64_MAX ? 0 :
        std::min(runway, decision.optional_headroom);
    return {owned > UINT64_MAX-growth ? UINT64_MAX : owned+growth, 0};
}

// Callback runs on this worker and must only enqueue/store a pending decision.
// Never mutate GPU pointers, launch graphs, or destroy this sampler in callback.
// The inference owner consumes the pending signal between graphs and applies
// optional eviction first; baseline eviction requires decision.severe explicitly.
class LinuxPressureMonitor {
    std::function<LinuxPressureSample()> probe_;
    std::function<void(const LinuxPressureDecision &)> callback_;
    LinuxPressurePolicy policy_;
    std::atomic<uint64_t> future_reserve_{0};
    std::chrono::milliseconds interval_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stop_ = false;
    std::thread thread_;
    void run() noexcept {
        for (;;) {
            LinuxPressureDecision decision;
            try { policy_.set_future_reserve(future_reserve_.load()); decision = policy_.decide(probe_()); }
            catch (...) { decision = policy_.unavailable(); }
            try { callback_(decision); } catch (...) { /* Keep monitoring alive. */ }
            std::unique_lock<std::mutex> lock(mutex_);
            if (wake_.wait_for(lock,interval_,[this]{return stop_;})) break;
        }
    }
public:
    LinuxPressureMonitor(std::function<LinuxPressureSample()> probe,
                         std::function<void(const LinuxPressureDecision &)> callback,
                         LinuxPressurePolicy policy = LinuxPressurePolicy{},
                         std::chrono::milliseconds interval = std::chrono::seconds(1),
                         uint64_t future_reserve = 0)
        : probe_(std::move(probe)),callback_(std::move(callback)),policy_(std::move(policy)),future_reserve_(future_reserve),interval_(interval) {
        if (!probe_ || !callback_ || interval < std::chrono::milliseconds(100) || interval > std::chrono::seconds(60))
            throw std::invalid_argument("invalid pressure monitor configuration");
        thread_ = std::thread([this]{run();});
    }
    LinuxPressureMonitor(const LinuxPressureMonitor &) = delete;
    LinuxPressureMonitor & operator=(const LinuxPressureMonitor &) = delete;
    ~LinuxPressureMonitor() { stop(); }
    void set_future_reserve(uint64_t bytes) noexcept { future_reserve_.store(bytes); }
    // Call from the owning/control thread, never from its callback.
    void stop() {
        { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        wake_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
};
} // namespace luce::common
