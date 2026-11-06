# Follow-up thread trace: waits removed, no material net throughput gain

Session40681 completed0 under the shared GPU lock. This is the exact repaired raw32-scale binary from the preceding correctness/ABBA receipt, with no rebuild or production change. Trace selection targets candidate148's first uniform dispatch on SE0/CU1/SIMD0,16MiB buffer. Baseline-only override is absent. The decoder reports81,920 WMMA hits, matching16 observed waves ×5120/wave. Raw trace, code objects and decoded per-wave timelines are machine-local; summary.json records paths/hashes.

The prominent baseline pre-WMMA packet-completion waits are absent in the candidate's actual trace, consistent with generated code. Its leading instruction-stall entries now include0x53f3ec LDS completion wait (250,832 aggregate decoder units/5120 hits) and WMMA sites such as0x53f458 (217,452/5120) and0x53f608 (212,932/5120). The leading barrier latencies are0x53f620 and0x53f03c; barrier latency and stall are distinct columns. The old two ~million-unit VMEM waits no longer dominate this sampled trace.

This confirms that the code change addressed the identified dependency. It does **not** establish a comparable reduction in device-idle time or whole-kernel duration. Per-wave waits can overlap work on other waves. Baseline and candidate traces were taken in separate processes, at different dispatch ordinals/cache histories, without fixed clocks; raw aggregates are not an inter-capture causal speedup measurement. The independent warm same-binary ABBA result remains the throughput evidence: uniform1.0177×, hot0.9925×. One actual register spill is included in those results. No production integration follows.

The next architectural investigation therefore targets decoding and operand-instruction work per useful matrix operation, not merely removal of a conspicuous wait from one wave. A wider expert query tile can amortize decoding, but must be tested with enough routed rows and charge gather/staging costs and register pressure.

## Offline spill audit: not a hidden per-K scratch tax

The [fixed-artifact analyzer](../../../bench/audit_raw32_sroa_spill.py) now checks
the actual retained candidate ISA, decoded instruction sequence and concurrent
wave timelines. [Receipt](spill-audit/analysis.json). No GPU, build or source
variant was run. Captured complete`.text` and`.note` match the frozen SROA
`gfx1151.hsaco` exactly. All16 observed waves enter/exit the target function,
execute5120WMMA, and match all32 recorded target-WGP1/SIMD0 occupancy events;
CSV hit totals agree. JSON/state/time definitions use the qualified cached
[schema audit](../iq2-weight-only-runtime-arm/README.md#offline-timeline-sampled-issue-gaps-not-global-hardware-idle),
including its source-version and duplicated-stitch-metadata caveats. Realtime
frequency remains0, so all intervals below retain raw shader-clock units.

There are exactly **two static scratch instructions**, not scratch traffic in
the80-stage K loop:

|PC|Instruction|Observed hits|
|---|---|---:|
|`0x53ee14`|`scratch_store_b32 off,v17,off`|16|
|`0x540d18`|`scratch_load_b32 v131,off,off`|16|
|`0x540d2c`|Reload's `s_waitcnt vmcnt(0)`|16|

Each wave stores once **before its first WMMA**, then reloads once **after its
last WMMA**. The spilled value is an epilogue geometry value: `0x53dff0` extracts
`(threadIdx.x>>5)&3`; `0x53e064` shifts that by5 into v17. Thus v17 is
`wm*WTM=wm*32`. After the reload, `0x540d30` adds m0 to form the output tile's
M-row base. It is neither a raw32 scale nor an operand reloaded each K64 step.
Private frame metadata is8B, but the actual spill stores/loads one32-bit word
per lane. No claim is made that these source-request bytes equal physical DDR.

The scratch instructions themselves have zero observed preissue stall. The
reload completion wait has7818 **summed wave decoder stall units**; that sum is
not elapsed device time. Correct common-clock interval unions give:

|Observed simultaneous condition|Shader ticks|
|---|---:|
|At least one wave in scratch-reload preissue wait|3,422|
|Every currently resident wave in that scratch wait|525|
|Every currently resident wave in other explicit VMEM waits|59,624|
|Every currently resident wave in LGKM/WMMA preissue stalls|44,222|

The all-resident scratch condition occurs in only two intervals,189 and336ticks.
The observed wave envelope is3,989,817ticks. These are trace-local predicates,
not percentages of warm-kernel latency or predictions for serving. The longest
sampled issue-free interval,56,249ticks, lies around activation/global and raw
weight/flat loads (`0x53f2c4` and`0x53f1f8`) plus inter-instruction gaps, not the
scratch reload. The old trace also contains one cached-schema thread-trace
stall begin/end pair and489DIDT stall begin/end pairs; these further limit
cross-capture explanations. No hardware-cause attribution follows from the
instruction at which a wave waits.

Fixture/history differences matter: this is the first uniform candidate148
numerical call after one baseline call, with varying synthetic IQ2 weights and
BF16 hidden output. The recent paired weight-bypass trace uses repeated-K64
weights, F32 output and one runtime-arm diagnostic entrypoint; it is not a
matched baseline for this old candidate. The earlier baseline-only ATT uses
another binary/process and different ordinal/cache history. Buffer budgets
also differ,16MiB versus64MiB, and clocks were not fixed. Cross-run stall
reductions therefore cannot explain a wall-time speedup.

**Decision:** there is no evidence that the single prologue/epilogue spill
masked a large per-K prefetch gain. Removing it could remove modest work, but
this receipt does not justify a new no-spill liveness repair or another GPU
variant. The actual matched warm result—uniform1.0177x/hot0.9925x, including
this spill—remains the performance evidence. The existing negative control
stays closed.
