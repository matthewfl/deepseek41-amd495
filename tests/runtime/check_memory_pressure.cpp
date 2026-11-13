#include "common/linux_memory_pressure.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace luce::common;
constexpr uint64_t GiB = 1ull << 30;

int main() {
    // Materializing an already promised workspace lowers MemAvailable and its
    // unallocated reserve equally: never count the same physical bytes twice.
    assert(unallocated_workspace_bytes(16*GiB,5*GiB)==11*GiB);
    assert(unallocated_workspace_bytes(16*GiB,17*GiB)==0);
    LinuxPressurePolicy ledger(8*GiB,std::chrono::seconds(0));
    LinuxPressureSample ledger_sample;ledger_sample.available=20*GiB;
    ledger_sample.additional_reserve=unallocated_workspace_bytes(16*GiB,5*GiB);
    const auto before=ledger.decide(ledger_sample);
    ledger_sample.available-=GiB;
    ledger_sample.additional_reserve=unallocated_workspace_bytes(16*GiB,6*GiB);
    const auto after=ledger.decide(ledger_sample);
    assert(!before.pause_promotions&&!after.pause_promotions&&before.optional_headroom==after.optional_headroom);
    assert(std::string(pressure_reason_name(after.reason))=="quiet");

    LinuxPressurePolicy policy(8*GiB, std::chrono::seconds(30));
    LinuxPressureSample sample;
    sample.available = 64*GiB;
    auto now = std::chrono::steady_clock::now();
    auto quiet = policy.decide(sample, now);
    assert(!quiet.pause_promotions && quiet.optional_headroom == 56*GiB);
    // Owned bytes are already absent from MemAvailable, not deducted twice.
    auto allowance = expert_memory_allowance(4*GiB, quiet);
    assert(allowance.limit == 5*GiB && !allowance.reclaim);
    sample.cgroup_headroom = 9*GiB;
    sample.additional_reserve = 2*GiB;
    auto pressure = policy.decide(sample, now);
    assert(pressure.pause_promotions && !pressure.severe && !pressure.optional_headroom);
    assert(pressure.reserve_only&&!pressure_requires_idle_cache_spill(pressure,true,0));
    // A future promise alone must not churn KV. But a live transition that
    // cannot materialize is real demand and may reclaim cold checkpoints.
    assert(pressure_requires_idle_cache_spill(pressure,true,0,true));
    assert(!pressure_requires_idle_cache_spill(pressure,false,0,true));
    assert(!pressure_requires_idle_cache_spill(pressure,true,2001,true));
    allowance = expert_memory_allowance(4*GiB, pressure);
    assert(allowance.reclaim == GiB/2 && allowance.limit == 7*GiB/2);
    sample.cgroup_headroom = 6*GiB;
    pressure = policy.decide(sample, now);
    assert(pressure.severe && pressure.reclaim_bytes == 2*GiB);
    assert(pressure_requires_idle_cache_spill(pressure,true,2000));
    assert(!pressure_requires_idle_cache_spill(pressure,false,0));
    assert(!pressure_requires_idle_cache_spill(pressure,true,2001));
    allowance = expert_memory_allowance(GiB, pressure);
    assert(allowance.limit == 0 && allowance.reclaim == GiB);
    sample.cgroup_headroom = UINT64_MAX;
    sample.additional_reserve = 0;
    sample.some_avg10 = 8;
    pressure = policy.decide(sample, now);
    assert(pressure.pause_promotions && !pressure.severe && !pressure.reclaim_bytes);
    assert(pressure_requires_idle_cache_spill(pressure,true,100));
    assert(expert_memory_allowance(4*GiB, pressure).reclaim == GiB/2);
    sample.some_avg10 = 0;
    auto recovering = policy.decide(sample, now+std::chrono::seconds(1));
    assert(recovering.reason == PressureReason::recovery);
    assert(!pressure_requires_idle_cache_spill(recovering,true,0));
    assert(expert_memory_allowance(4*GiB, recovering).limit == 4*GiB);
    quiet = policy.decide(sample, now+std::chrono::seconds(31));
    assert(!quiet.pause_promotions);
    sample.process_swap = 4096;
    assert(policy.decide(sample, now+std::chrono::seconds(32)).severe);
    assert(expert_memory_allowance(4*GiB, policy.unavailable()).limit == 4*GiB);

    // The narrowest ancestor cgroup constrains physical headroom; both root
    // and leaf pressure/events are observed. All reads stay background-only.
    const auto root = std::filesystem::temp_directory_path()/
        ("ds41-memory-probe-"+std::to_string(getpid()));
    struct Cleanup { std::filesystem::path root; ~Cleanup(){std::filesystem::remove_all(root);} } cleanup{root};
    const auto proc = root/"proc", cg = root/"cgroup";
    auto write = [](const auto &path, const char *text) {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path) << text;
    };
    write(proc/"meminfo", "MemAvailable: 67108864 kB\n");
    write(proc/"self/cgroup", "0::/service\n");
    write(proc/"self/status", "VmLck: 1024 kB\nVmSwap: 0 kB\n");
    write(cg/"memory.current", "10737418240\n");
    write(cg/"memory.max", "21474836480\n");
    write(cg/"memory.high", "max\n");
    write(cg/"service/memory.current", "1073741824\n");
    write(cg/"service/memory.max", "34359738368\n");
    write(cg/"service/memory.high", "max\n");
    write(cg/"memory.pressure", "some avg10=6.25 avg60=1 total=1\n");
    write(cg/"service/memory.events", "high 2\noom 1\noom_kill 0\n");
    const auto observed = LinuxPressureProbe(proc, cg).sample();
    assert(observed.available == 64*GiB && observed.cgroup_headroom == 10*GiB);
    assert(observed.process_locked == 1ull<<20 && observed.some_avg10 == 6.25);
    assert(observed.cgroup_high_events == 2 && observed.cgroup_oom_events == 1);
    std::cout << "PASS automatic expert allowance, PSI recovery, swap and ancestor cgroup telemetry\n";
}
