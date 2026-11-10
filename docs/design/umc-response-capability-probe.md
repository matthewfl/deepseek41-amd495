# Bounded UMC response gate: prepared for review

The first read-only probe succeeded but returned zeros at all four endpoints.
That establishes readable MSRs, not implemented counters. The next capability
gate tests whether documented CAS controls respond to a CPU memory read workload.
It does **not** calibrate bytes per count, physical DRAM traffic or GPU coverage.
This source has not been run with privileges or against real MSRs.

After code review and a quiet maintenance window, the proposed command is:

```sh
sudo python3 /home/llm-server/ds41-adaptive-runtime/tools/probe_umc_response.py --run --output /home/llm-server/ds41-adaptive-runtime/state/umc-response.json
```

It requires the existing `state/umc-msr-readonly.json` successful four-endpoint
receipt (`--read-receipt` can select an explicit replacement), and rechecks the
CPU0 vendor/family/model and online status. The JSON and sibling `.writes.jsonl`
paths must be new. No module loading, device permission change or helper daemon
is included. The root command should not run while inference or another profiler
is active. It takes the existing project GPU flock nonblocking and holds it until
counter restoration and readback verification have finished.

## Exact write contract

The tool first reads **all64 documented control slots** and refuses every write
if any slot is enabled. It saves controls and counters for slot0 of each of16UMCs:
slot indices0,4,8,…,60. No other slot is programmed. For slot index*i*, controls
are `0xC0010800+2*i`; counters are `0xC0010801+2*i`.

It initializes a256MiB byte buffer before counter programming. For each selected
slot it sets the free counter to zero, then writes exactly `0x8000000a` to its
control: documented Enable bit31 and CAS event0x0a, with both reads and writes
included. Every other bit is zero. **HWCR is never read or written.**

The workload reads the entire buffer twice with Python's standard-library byte
sum, checking the exact checksum. It reports536870912logical bytes read, not
physical bytes. Allocation and initialization are outside counting. The response
window is bounded by a9second deadline and SIGALRM; restoration is allowed to
finish after that bound. One byte-sum pass may delay Python signal handling until
it returns. No guessed counter-width unwrapping is performed.

All-zero deltas cause terminal failure and restoration, without retries or a
reserved enable bit. Any nonzero response is recorded per UMC and means only
that at least one selected counter responds; it does not qualify all16UMCs.
Background traffic can also contribute to the result.

## Restoration and failure handling

Write intent is flushed and fsynced to JSONL **before** each possible hardware
write. An attempted slot is tracked before the write, since even a failed write
could have a side effect. On partial setup failure, only attempted slots are
restored; untouched slots are not written.

On normal completion, exception, SIGINT, SIGTERM or SIGALRM, the tool disables
all attempted slots, restores each saved counter and then its saved control,
and reads both back exactly. Restoration continues over every attempted slot
even after one restoration error. Further handled signals are blocked during
this process. A restoration failure is prominently reported and never treated
as success. If disk journaling fails, setup stops; restoration still attempts
hardware writes and emits emergency write records on stderr. Preserve terminal
output along with both receipt files.

SIGKILL, power loss, kernel failures and failed MSR writes cannot be made
recoverable by a user-space `finally` block. Do not use a timeout that forcibly
kills this helper during restoration. No long-running child process is launched.
The tool does not change system power, memory or scheduling configuration.

## Qualification after a response

Even a successful response must be reviewed before GPU or known-byte calibration.
CAS event0x0a and a64B/count conversion have direct Strix Halo research provenance,
but this test intentionally does not assume that conversion. The next separately
reviewed gate would compare known large reads/writes, direction masks, multiple
transfer sizes and cache reuse, counting all relevant UMCs with quiet-background
controls. A zero response closes this documented-control route for now.

CPU-only verification:

```sh
python3 -m unittest discover -s tests -p test_umc_response_probe.py -v
```

Mocks cover all64 busy slots, initial and post-programming read errors, partial
write effects, no response, timeout, checksum failure, real SIGINT/SIGTERM/SIGALRM
delivery to the test process, restoration errors, failed journaling, target/online
guards and exact restoration of saved state. They open no MSR device and allocate
no real workload buffer. Actual counter availability remains untested.
