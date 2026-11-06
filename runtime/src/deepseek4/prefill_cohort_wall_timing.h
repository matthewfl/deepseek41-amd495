#pragma once
#include <array>
#include <chrono>
#include <cstdint>

namespace luce::common {
// Owner-thread CPU-wall accounting only. No backend calls or asynchronous sinks.
struct PrefillCohortWallTiming {
    enum Phase : unsigned { Prepare, Build, Allocate, Compute, Finish, Retire, Advance, PhaseCount };
    enum Operation { None, Begin, Step };
    bool enabled = false, live = false, complete = false;
    uint32_t members = 0, cancelled = 0;
    uint64_t started = 0, operation_started = 0;
    Operation operation = None;
    uint64_t begin_ns = 0, step_ns = 0, cleanup_ns = 0, wall_ns = 0;
    uint64_t steps = 0, not_ready_yields = 0, prepared_rows = 0, packed_rows = 0;
    std::array<uint64_t, PhaseCount> ns{}, calls{};
    static uint64_t now() noexcept {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }
    void start(bool on, uint32_t count, uint64_t t) noexcept {
        *this = {}; enabled = on; live = on; members = count; started = t;
        if (on) { operation = Begin; operation_started = t; }
    }
    void close_operation(uint64_t t) noexcept {
        if (!live || operation == None) return;
        const uint64_t elapsed = t - operation_started;
        if (operation == Begin) begin_ns += elapsed;
        else { step_ns += elapsed; ++steps; }
        operation = None;
    }
    void start_step(uint64_t t) noexcept {
        if (live) { operation = Step; operation_started = t; }
    }
    void add(Phase p, uint64_t elapsed) noexcept { if (live) { ns[p] += elapsed; ++calls[p]; } }
    uint64_t classified_ns() const noexcept { uint64_t n=0; for (auto v:ns) n+=v; return n; }
    uint64_t control_ns() const noexcept { const auto n=classified_ns(); return step_ns>=n?step_ns-n:0; }
    uint64_t gap_ns() const noexcept {
        const auto n=begin_ns+step_ns+cleanup_ns; return wall_ns>=n?wall_ns-n:0;
    }
    bool closes() const noexcept { return step_ns>=classified_ns() && wall_ns>=begin_ns+step_ns+cleanup_ns; }
    struct PhaseScope {
        PrefillCohortWallTiming &t; Phase phase; uint64_t first;
        PhaseScope(PrefillCohortWallTiming &v, Phase p) noexcept : t(v),phase(p),first(v.live?now():0) {}
        ~PhaseScope() { if(t.live)t.add(phase,now()-first); }
    };
    struct OperationScope {
        PrefillCohortWallTiming &t;
        explicit OperationScope(PrefillCohortWallTiming &v) noexcept : t(v) {}
        ~OperationScope() { if(t.live)t.close_operation(now()); }
    };
};
} // namespace luce::common
