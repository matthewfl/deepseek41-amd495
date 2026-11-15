#include "deepseek4/startup_physical_readmission.h"
#include <cassert>
#include <cstdint>
using luce::deepseek4::startup_physical_workspace_fits;
int main() {
    using luce::deepseek4::startup_execution_floor_with_pool;
    // Live1280-row fallback discarded51.2MB of a previously proved pool,
    // permanently excluding2048-row execution even after memory was freed.
    constexpr uint64_t narrow_floor=7814066176,narrow_pool=415973376,wide_pool=467173376;
    const auto retained=startup_execution_floor_with_pool(narrow_floor,narrow_pool,wide_pool);
    assert(retained==narrow_floor+51200000);
    assert(startup_execution_floor_with_pool(narrow_floor,wide_pool,narrow_pool)==narrow_floor);
    assert(!startup_physical_workspace_fits(narrow_floor,0,retained,0,0));
    assert(startup_physical_workspace_fits(retained,0,retained,0,0));
    // A wide row class is not a history envelope: measured8K startup scratch
    // was30,941,184B short of its128K proof. Charge only that pool delta, not
    // the long-history cache or arenas, before physical tier admission.
    constexpr uint64_t warm_floor=20ull<<30,warm_pool=674160640,long_pool=705101824;
    const auto history_floor=startup_execution_floor_with_pool(warm_floor,warm_pool,long_pool);
    assert(history_floor==warm_floor+30941184);
    assert(!startup_physical_workspace_fits(warm_floor,0,history_floor,0,0));
    assert(startup_physical_workspace_fits(history_floor,0,history_floor,0,0));
    assert(startup_execution_floor_with_pool(history_floor,long_pool,long_pool)==history_floor);
    bool invalid=false,overflow=false;
    try { (void)startup_execution_floor_with_pool(1,2,3); }
    catch (const std::invalid_argument &) { invalid=true; }
    try { (void)startup_execution_floor_with_pool(UINT64_MAX,1,2); }
    catch (const std::overflow_error &) { overflow=true; }
    assert(invalid && overflow);
    constexpr uint64_t bank = 13034389504, execution = 12334473216;
    constexpr uint64_t fixed = bank - execution, draft = 7949975552, host = 8589934592;
    using luce::deepseek4::select_startup_execution_tier;
    const std::array<uint64_t, 3> floors{300, 200, 100};
    constexpr uint64_t fixed_tier = 20, future_tier = 30, guard_tier = 40;
    for (size_t i = 0; i < floors.size(); ++i) {
        const auto edge = fixed_tier + future_tier + guard_tier + floors[i];
        assert(select_startup_execution_tier(edge, fixed_tier, floors, future_tier, guard_tier) == i);
        assert(select_startup_execution_tier(edge - 1, fixed_tier, floors, future_tier, guard_tier)
            == (i + 1 < floors.size() ? i + 1 : i));
        // Fixed future owners and the host guard never earn execution credit.
        assert(select_startup_execution_tier(edge, fixed_tier, floors, future_tier + 1, guard_tier)
            == (i + 1 < floors.size() ? i + 1 : i));
    }
    // Pressure can release expert owners while sizing metadata. Even ample
    // newly available memory must select the smallest tier without coverage.
    assert(select_startup_execution_tier(UINT64_MAX, fixed_tier, floors,
                                        future_tier, guard_tier, false) == 2);
    assert(select_startup_execution_tier(0, fixed_tier, floors, future_tier, guard_tier) == 2);
    assert(select_startup_execution_tier(UINT64_MAX, UINT64_MAX, floors, 0, 0) == 2);
    // Observed post-KV MTP deficit, replayed before KV materializes. The
    // observed 485756928-byte bank physical owner earns no double reservation.
    constexpr uint64_t before_kv = 28656910336 + 485756928;
    assert(!startup_physical_workspace_fits(before_kv, fixed, execution, draft, host));
    assert(startup_physical_workspace_fits(before_kv, fixed, execution - (1ull << 30), draft, host));
    // The same topology remains unchanged on the successful profile's host.
    assert(startup_physical_workspace_fits(30084870144 + 485756928,
                                          fixed, execution, draft, host));
    const uint64_t boundary = fixed + execution + draft + host;
    assert(startup_physical_workspace_fits(boundary, fixed, execution, draft, host));
    assert(!startup_physical_workspace_fits(boundary - 1, fixed, execution, draft, host));
    // Every fixed future owner remains charged, even if the execution shrinks.
    assert(!startup_physical_workspace_fits(boundary, fixed, execution, draft + 1, host));
    assert(!startup_physical_workspace_fits(UINT64_MAX, UINT64_MAX, 1, 0, 0));
    assert(!startup_physical_workspace_fits(host - 1, 0, 0, 0, host));
}
