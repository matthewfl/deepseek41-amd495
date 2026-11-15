#include "common/linux_memory_pressure.h"
#include "deepseek4/expert_foreground_activity.h"
#include "deepseek4/expert_quantizer_source.h"
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <thread>
using namespace luce::common;
using namespace luce::deepseek4::maintenance;
using luce::deepseek4::quantization::PinnedQuantArena;
int main() {
    constexpr uint64_t GiB = 1ull << 30;
    LinuxPressurePolicy policy(8 * GiB, std::chrono::seconds(0));
    LinuxPressureSample sample;
    sample.available = 20 * GiB;
    sample.additional_reserve = 16 * GiB;
    auto decision = policy.decide(sample);
    assert(decision.pause_promotions && decision.reserve_only &&
           !blocks_admitted_maintenance(decision));
    auto pool = PinnedOwnerPool::create(1u << 20);
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, PinnedQuantArena::reservation);
    auto state = std::make_shared<IdleState>();
    {
        IdleOwnerActivity idle(state, [] {});
        assert(idle && state->foreground==1 && state->inference==0);
    }
    {
        ForegroundActivity outer(state, [] {});
        assert(state->foreground==1 && state->inference==1);
        {
            ForegroundActivity nested(state, [] {});
            assert(state->foreground==2 && state->inference==2);
            IdleOwnerActivity denied(state, [] {});
            assert(!denied && state->inference==2);
        }
        assert(state->foreground==1 && state->inference==1);
    }
    assert(state->foreground==0 && state->inference==0);
    try {
        ForegroundActivity exceptional(state, [] { throw std::runtime_error("wake failure"); });
        assert(state->inference==1);
        throw std::runtime_error("scope unwind");
    } catch (const std::runtime_error &) {}
    assert(state->foreground==0 && state->inference==0);
    std::atomic_store(&state->workspace, bank);
    state->pressure = blocks_admitted_maintenance(decision);
    std::mutex mutex;
    std::condition_variable ready_cv;
    bool ready = false;
    std::atomic<bool> retired{false};
    auto run = [&] {
        IdleEvaluation active(*state);
        IdleLease lease(state, state->generation.load());
        lease.checkpoint();
        {
            PinnedQuantArena arena(lease.workspace_bank());
            assert(bank->snapshot().physical == PinnedQuantArena::reservation);
            {
                std::lock_guard<std::mutex> lock(mutex);
                ready = true;
            }
            ready_cv.notify_all();
            while (!lease.cancelled())
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        retired = true;
    };
    std::thread worker(run);
    {
        std::unique_lock<std::mutex> lock(mutex);
        assert(ready_cv.wait_for(lock, std::chrono::seconds(3), [&] { return ready; }));
    }
    {
        ForegroundActivity foreground(state, [] {});
        // Constructor cannot return before the idle job physically unmaps,
        // so inference can immediately spend the entire mandatory allowance.
        assert(retired && state->evaluators == 0 && bank->snapshot().physical == 0);
        assert(bank->snapshot().used == 0 && !bank->snapshot().poisoned);
    }
    worker.join();
    ready = false;
    retired = false;
    std::thread psi_worker(run);
    {
        std::unique_lock<std::mutex> lock(mutex);
        assert(ready_cv.wait_for(lock, std::chrono::seconds(3), [&] { return ready; }));
    }
    sample.full_avg10 = 2;
    decision = policy.decide(sample);
    assert(decision.severe && !decision.reserve_only && blocks_admitted_maintenance(decision));
    state->pressure = blocks_admitted_maintenance(decision);
    psi_worker.join();
    assert(retired && state->evaluators == 0 && bank->snapshot().physical == 0 &&
           bank->snapshot().used == 0);
    sample.full_avg10 = 0;
    sample.available = 7 * GiB;
    assert(blocks_admitted_maintenance(policy.decide(sample)));
    assert(blocks_admitted_maintenance(policy.unavailable()));
    auto too_small =
        MandatoryWorkspaceBank::create_pinned(pool, PinnedQuantArena::reservation - 4096);
    bool denied = false;
    try {
        PinnedQuantArena arena(too_small);
    } catch (const IdleCancelled &) {
        denied = true;
    }
    assert(denied && too_small->snapshot().used == 0 && !too_small->snapshot().poisoned);
    std::puts("PASS reserve-only idle quantization uses mandatory bank; foreground waits for "
              "actual64MiB retirement; PSI/host pressure cancel; denied admission refunds");
}
