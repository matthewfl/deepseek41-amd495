# Transaction-owned Engram overlap (source candidate)

This candidate enqueues the original allocated verifier graph's independent
prefix, joins the existing two-table worker, uploads its completed keys, then
executes the suffix. It does not split AR/prefill, add readers, or rerun target
math. The dependency cut is cached in the original graph owner. Its analysis
uses at most 65,544 bytes of stack scratch; no retained metadata owner is added.
A separate owner preparation retires only the previous graph activation memos,
and only after stream0 completion is proven by a successful nonblocking stream
query outside capture/concurrent execution. This moves normal graph-entry
LIFO memo cleanup earlier; it does not ignore arbitrary live scratch owners.
It runs once before both read-only preflights, never between slices.
Both complete scratch plans are checked before prefix mutation on the actual
owner backend, including stream 0, no concurrent events/capture, matching
admitted provider and arena mode. The fixed arena backing is allocated at the
entire admitted cap, so region-plan changes reuse addresses without growth.
Sizing remains two per-round walks initially; its CPU cost is unmeasured.

One typed resident lease survives prefix, worker wait and suffix completion.
Original gallocr allocations and tensor identities remain owned by the full
cached graph. Stack graph views contain only borrowed node-array headers;
GraphExec ownership uses the original tensor/scratch addresses. An exceptional
or failed-I/O path drains queued prefix work before releasing the lease; the
existing transaction owner then restores its bounded target rollback and
cancels observations. Fallback is allowed only before prefix submission.

The production test selector is `DS41_ENGRAM_PREFIX_TEST=1` in the existing
paged target executable, exposed as CTest `ds41-gpu-paged-engram-prefix`. It
creates real VMM groups copied from the exact encoded random target experts,
a resident catalog, and real two-table/24-column Engram I/O. Only layer 1
consumes Engram in the two-layer target; table 14 still performs its reads.
This preserves actual layer-0 KV/HC/journal writes before the cut. A completed
seed followed by truncating the real table forces cohort failure. q2/q3/q4/q5
success, cancellation and failure must all assert actual prefix submission,
then run existing state, retained-logit/feature and accepted-journal checks.
q1 must remain unsplit. The scaled mechanics fixture now uses the production dependency-cut helper.

Validation completed with assertions enabled and an isolated HIP backend
plus fixture overlay linked against existing native objects. GDB
`--return-child-result` exited 0; inferior PID1853018 exited normally.
The committed raw log is `evidence/final-gdb.log`.

| q | Original prefix nodes | Suffix nodes | Canceled-round captures / replays |
|---|---:|---:|---:|
| 2 | 183 | 220 | 1 / 1 |
| 3 | 225 | 262 | 1 / 1 |
| 4 | 299 | 336 | 1 / 1 |
| 5 | 369 | 410 | 1 / 1 |

Each width passed success, three canceled rounds and actual truncated-table
failure after prefix submission (20 asserted prefix submissions in total).
q1 asserted no prefix submission. Independent q1 retained logits/features were
bit-exact. Cancellation/failure passed whole journal byte equality, including
sample counters/records, prefix state (including Engram history), matching
raw/compressed plane comparisons and manager position/staged-token checks.
The fixture has real transaction ownership and original gallocr allocations;
these results are stronger than merely accepting an eager fallback.

The initial runs exposed three setup requirements without weakening guards:

* Previous completed activation memos must retire before preflight. The explicit
  completion-checked API now performs exactly the ordinary graph-entry cleanup.
* Synthetic HC F16 [20480,24] matrices are outside the production dense arena
  branch. Their exact values are expanded losslessly to F32 only in this fixture;
  both full/q1 and split oracles use the same resulting weights.
* The monitor-disabled registry intentionally defaults to unavailable pressure.
  This admitted fixture explicitly supplies quiet with **zero optional headroom**.

The strict journal comparison also identified expected first-admission cadence
initialization: only the two tail+6 words changed 0→32 before transaction backup.
An empty ordinary admission/discard now primes the baseline, asserting no other
word changes, then full equality remains mandatory on all actual cancellations.
A mismatched raw/compressed comparison-list edit was corrected before the final
run. Temporary production and registry debug instrumentation was removed; the
final executable uses the ordinary registry implementation.

Reproduction, from this checkout (no model weights or shared build mutations):

```sh
flock /home/llm-server/.cache/ds41-gpu.lock python3 docs/measurements/engram-prefix-production/build_overlay.py
flock /home/llm-server/.cache/ds41-gpu.lock timeout 120s python3 docs/measurements/engram-prefix-production/run_overlay.py
```

`DS41_NATIVE_ROOT` selects the read-only native build source (default
`/home/llm-server/ds41-adaptive-runtime`). The build uses two compiler jobs and
writes only this checkout's `build/prefix`. After native integration the maintained
command is `ctest --test-dir build/server -R '^ds41-gpu-paged-engram-prefix$' --output-on-failure`;
its runner owns the shared lock itself, so do not nest an external flock.

This is a two-layer D5120/H2304 random target at short context, not a real 64K
performance measurement. No latency or TPS gain is claimed. Both per-round sizing
walk cost and the real prefix overlap duration remain to be measured.


## Integrated native validation

The main native build at source `88be9cc` succeeded with 32 build threads after
integration with the independently validated F16 mask assembly. Three real GPU
CTest cases passed without skips: `ds41-gpu-paged-attention-batch` (11.39 s),
`ds41-gpu-paged-engram-prefix` (3.24 s), and
`ds41-gpu-paged-mtp-target-64k` (1.14 s). The prefix test log records actual
q2/q3/q4/q5 prefix sizes 183/225/299/369 nodes, and its strict execution,
suffix replay, independent q1 output and rollback assertions remained enabled.
The integrated test log is retained at
`~/.cache/ds41-runs/engram-prefix-integrated-tests.log`; the complete native
CTest output is in `build/server/Testing/Temporary/LastTest.log` and may be
replaced by later tests. These are correctness results, not throughput evidence.
The build log is `~/.cache/ds41-runs/engram-prefix-integrated-build.log`.
