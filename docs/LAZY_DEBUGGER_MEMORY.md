# Lazy debugger symbols preserve inference headroom

Before changing any model reservation, we measured debugger-owned memory at a breakpoint at `main`, before the server initializes the HIP device or loads weights. Both runs used the same preserved server executable and matching library environment. The inferior was killed at the breakpoint; no model or GPU kernel ran.

| GDB shared-library symbols | RSS KiB | Anonymous KiB | File-backed KiB |
|---|---:|---:|---:|
| Automatic loading on | 1,389,356 | 763,088 | 626,268 |
| Automatic loading off | 83,156 | 45,088 | 38,068 |

Disabling automatic shared-library symbol loading saves718,000KiB anonymous memory (0.6847GiB), plus file-backed resident pages. The1.2457GiB total RSS difference must **not** be treated as equal physical admission credit: clean file-backed pages may already be reclaimable. The anonymous saving alone exceeds the observed~0.51GiB bare64K admission deficit. It does not solve every additional monitor/session quota requirement.

The manual server launcher still runs under GDB and preserves the child exit status. It now sets `auto-solib-add off` before starting the child. If execution stops abnormally with a live inferior, it explicitly loads shared-library symbols and prints all native thread backtraces. Normal exits avoid this cost. Model precision, allocation policy, kernels, host reserve and guard thresholds are unchanged.

CPU-only launcher tests verify normal exit7 remains7 without loading symbols, and a deliberate native SIGSEGV loads symbols and records the named native stack. A fake server and temporary model/lock directory are used, so these tests neither start inference nor contend for the real GPU lock.

Reproduce the before-main measurement with `experiments/probe_gdb_symbol_memory.py --binary PATH --library-path MATCHING_LIBRARY_PATH`. The exact original commands and output are in `records/gdb-memory-before-main/`. Any comparison must retain the matching immutable executable and libraries.
