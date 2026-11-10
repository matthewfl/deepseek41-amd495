# One invocation for UMC calibration and component profiles

`tools/run_umc_profile.py` is prepared for review. It has not been executed with
privileges. It programs only documented UMC controls and delegates every GPU
operation to an ordinary `llm-server` child. Calibration must pass before any
component-profile child starts. This avoids repeated root requests while retaining
a clear boundary between calibration and interpretation.

A frozen plan contains `pins`, `gate_source`, `total_timeout_s` and a `jobs` list.
The first job is named `calibration`. Each job supplies its absolute executable
and arguments, fixed environment, binary/runtime pins, startup/exit deadlines,
an ordered phase list, and a nonempty `required_pass` map of final numerical or
ownership checks. The runner, both MSR helper sources and pure calibration gate
must themselves be SHA256-pinned. The plan is reviewed before a root command is
provided; this document does not authorize running an unreviewed plan.

## Privilege and counter ownership

The parent takes the existing project GPU lock, nonblocking, and holds it through
restoration, verification and child cleanup. It inspects all64 documented UMC
controls and refuses writes if any counter is already enabled. It saves48slots:
slots0,1,2 of each of16UMCs. Slot3 remains untouched.

Counter/control addresses are fixed in source: `0xC0010801+2*i` and
`0xC0010800+2*i`, with *i*=4*UMC+mode. The whitelist contains only those48pairs.
Control values are exactly `0x8000000a` (all CAS), `0x8000010a` (reads only,
mask writes), and `0x8000020a` (writes only, mask reads). No HWCR operation,
reserved enable, sysctl change or device-permission change is included.

GPU child processes are executed directly with UID/GID1001 and only the existing
`llm-server` supplementary groups, preserving video/render access. They never
run GPU code as root. The parent closes inherited descriptors at exec and checks
`/proc/PID/status`: all UID/GID fields must be1001, supplementary groups must
match, effective/permitted/ambient capabilities must be zero, and no inherited
MSR descriptor may be present. Credentials are checked before the first GO.
No privileged daemon or broadly accessible MSR device is installed.

A job can additionally require `required_maps`, a map from exact expected DSO
realpaths to SHA256 hashes. Before its first GO, the runner reads the child's
actual `/proc/PID/maps`, requires every expected path, checks inode/device identity
against that file, and hashes the actual expected file bytes. Missing paths, hash
mismatches, deleted/replaced mappings or an alternate mapped version of the same
library are rejected. The raw maps and verified mapping records are retained. No
nearby directory or matching basename substitutes for the required realpath. Every
required map must also be present in the job's frozen file pins.


## Exact phase protocol

Child stdout carries JSON lines only; ordinary diagnostic output goes to a
separate stderr log. Each phase follows this order:

1. Child emits `READY` with its exact phase name, after allocation, initialization
   and any initial numerical checks. Counters are disabled during that work.
2. Parent resets/enables the48fixed slots and reads a start snapshot, then sends
   `GO` with the matching phase name.
3. Child completes its bounded operation, synchronizes GPU events, and emits
   `DONE` with event milliseconds and any logical-work metadata.
4. Parent reads the end snapshot **before** disabling counters or fsyncing stop
   writes. It disables counting, then sends `ACK`.
5. Child performs validation outside the counter window and either emits the next
   READY or a final PASS. Final PASS fields must match the frozen `required_pass`
   map exactly, and the child must exit0.

Startup, phase, exit and overall watchdogs are finite. Unexpected phase names,
nonfinite event times, malformed output, premature exit or excess protocol output
are terminal failures. The complete job must pass before its measurements are
accepted. The calibration gate is pure reviewed, pinned Python code; its failure
prevents later component jobs from launching.

## Raw receipt and interpretation

Each phase preserves complete READY/DONE objects and48start/end register records:
UMC, mode, slot, address, raw count, and before/after monotonic read timestamps.
The receipt also retains deltas, outer window bounds and the shorter common
interval between the end of all start reads and beginning of all end reads.
Counters are not read simultaneously. Parent-child IPC and background activity
are included; GPU event time is preserved as a separate denominator.

There is no counter-byte conversion in the runner. Known large read/write streams,
bracketing idle windows, scale/linearity, all16UMCs, mask closure and a cache-reuse
control must qualify the conversion first. Root owns the separate calibration
analysis. Component traffic remains specific to each fixture's allocations,
cache history, routing and numerical precision; it is not automatically the
traffic of the full serving process.

## Failure ordering

Every write intent is journaled before the attempted operation. Attempted slots
are tracked before a possible partial write. On any error, timeout or handled
signal, the parent first stops/restores/verifies all attempted counter slots,
continuing across individual restoration failures. **Only then** does it terminate
and reap the unprivileged child. The project lock remains held throughout.
SIGINT/SIGTERM/SIGALRM are blocked during restoration and cleanup. A failed disk
journal cannot prevent hardware restoration; emergency records go to stderr.
Failed restoration or failed child cleanup prevents a success status.

SIGKILL, power loss and failed MSR hardware writes cannot be repaired reliably by
user-space code. Do not forcibly kill the runner during restoration. Preserve the
result JSON, write journal, child stderr logs, frozen plan and pins for review.

CPU-only tests, with no MSR access or real subprocess/GPU launch:

```sh
python3 -m unittest discover -s tests -p test_umc_profile_runner.py -v
```

The suite checks all64 busy-counter cases, fixed48-slot programming, partial
writes, signal handling, failed restoration, snapshot failures, nonmonotonic
counts, credentials/descriptors, exact mapped-DSO checks, early constructor
failures, protocol/watchdogs, abnormal exit and complete
main-flow restoration-before-cleanup. A failing mocked calibration also proves
that later jobs do not start.
