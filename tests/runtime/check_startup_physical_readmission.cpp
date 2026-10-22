#include "deepseek4/startup_physical_readmission.h"
#include <cassert>
#include <cstdint>
using luce::deepseek4::startup_physical_workspace_fits;
int main() {
    constexpr uint64_t bank = 13034389504, execution = 12334473216;
    constexpr uint64_t fixed = bank - execution, draft = 7949975552, host = 8589934592;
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
