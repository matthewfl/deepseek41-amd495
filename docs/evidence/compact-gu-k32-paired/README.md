# Paired K32 one-bank GU: resource advantage, timing regression

This fixed candidate targets the current expert gate/up stage's packet-delivery/frontier stalls. It halves the per-stage K extent while retaining fused gate/up computation, shared activation fragments, the original ascending K16 arithmetic and final DS4 activation/BF16 hidden edge. A single bank of three BF16[128,40] planes uses **30,720 bytes LDS**, versus the current 55,296 bytes. No global intermediate, second projection pass, producer role, cache owner or altered expert policy is introduced.

This is distinct from the old paired K32 **double-bank** kernel (61,440 bytes and severe spills), and from the tested **sequential** K32 GATE+UP pair (two input traversals plus a global F32 gate plane). Their negative results remain valid but do not measure this one-bank paired organization. The tradeoff is explicit: stage barriers/control double from 80 to 160 stages; extra residency might hide packet latency, but need not overcome those costs. This is one resource-driven layout, not a tile sweep.

## Current resource result

An append-only private translation unit compiled in 47.93 seconds without running a kernel. The candidate uses **247 VGPRs, 40 SGPRs, zero spills/private bytes and 30,720 bytes LDS**. The current cached-selector baseline uses 253 VGPRs and 55,296 bytes LDS. A bounded GDB module query returns **two versus one** predicted active 256-thread blocks. This is an API resource advantage, not measured achieved residency or a performance gain. No root change, power change or model load was needed.

CPU geometry checks establish unique A/U/B packet writers, 16-byte alignment, safe epilogue scratch, correct eight-slice K256 addressing/scale refresh and unchanged ascending K16 order. The decoder reuses the already-qualified K32 selector arithmetic. GPU outputs remain unqualified at this checkpoint.

## Numerical and performance gates fixed before execution

First run q128 and q341 numerical-only controls. Retain all inherited full F32/BF16 bit-exact comparisons to current cached-selector, canonical and independently CPU-decoded BF16 operands; all 188,743,680 decoded weight words; 32 FP64 spots; finite/poison checks; input/pointer/format immutability. The module-only host additionally guards every allocation with 256-byte canaries. No threshold is relaxed. Only if both cases pass may the identical binary run three-second warmups and two ABBA rounds of >=one-second event windows.

Require **at least 1.25× complete paired-GU gain at both sizes**, with both round directions positive, before considering a complete mixed-FFN test. Timing includes all candidate stages/activation/output work. No whole-server benchmark or integration follows from resource metadata alone.

The current traced compact BIG GU budget is about 154.7 seconds out of 1,043.5 seconds. Even a transferable 1.5× improvement there would save only about 51.6 seconds, not the entire 1000-TPS gap; eligibility/coverage and the unchanged remainder still matter. The broader target remains active and requires coupled gains.

Reproduce the device compile with `python3 bench/prepare_compact_k32_paired.py --compile --output NEW_DIRECTORY`. The present host preparation/runner deliberately pin this frozen device artifact and the exact current c382 baseline; commands and pins are recorded in their plans. The small host compile uses current headers after fixing obsolete historical include paths; no GPU work occurred during that preparation.

## Completed numerical and complete-GU result

Both numerical-only cases pass first (1.54 and 1.44 seconds), followed by both fixed timed cases (15.45 and 15.64 seconds). All four GDB inferiors exit normally, source/module/library pins remain unchanged and actual runtime maps pass. Full F32 and BF16-hidden outputs match the current cached-selector, canonical and CPU-decoded operand references bit for bit. All 188,743,680 reference BF16 weight words match independent CPU row decoding in each process; all 32 FP64 checks pass. Every guarded allocation, original input, pointer array and format remains intact. There is no model load or new quality tolerance.

| Routes/expert | Current paired K64 GU | One-bank paired K32 GU | Baseline/candidate |
|---:|---:|---:|---:|
|128|2.2311 ms|2.4408 ms|0.9141×|
|341|6.1186 ms|6.8762 ms|0.8898×|

Both ABBA rounds regress at both sizes. The predeclared 1.25× gate fails. Complete-operation useful dot rates are approximately 21.66→19.80 TF/s and 21.04→18.74 TF/s; activation, dispatch and output work are included in their durations. Edge-censored, host-marker-associated telemetry gives q128 mean clocks 1,931→1,941 MHz and q341 1,789→1,770 MHz, with approximately 54 W socket power in both arms. These are firmware-filtered window means, not exact active-cycle normalization. Power mode did not change.

No production or full-FFN integration is justified. A single unchanged-kernel instruction capture checks the remaining structural question—sampled wave overlap and the cost of the doubled staging schedule—rather than trying another geometry. The first capture attempt used a mangled-name filter where the SDK expects demangled names, so it produced kernel records but **no instruction trace**. That terminal attempt is retained; a separate corrected-filter capture uses the same frozen host/kernel. Neither instrumented run is a new performance sample.

## Completed staging trace and current instruction census

The corrected capture closes on exact matching ordinal 258 and the frozen candidate code-object hash. All **16 observed waves** pass independent entry/end/module/timestamp checks with **5,120 WMMA and 337 barriers** each; no waves are excluded. Peak overlapping recorded waves is six. The earlier qualified c382 q128 baseline capture recorded four; these are selected-SIMD observations, not physical CTA counts or a globally paired occupancy measurement.

The current candidate's K32-frontier median is 2,711 raw ticks across 159 boundaries/wave. The older c382 baseline had 79 K64-frontiers/wave with median 5,163 ticks: shorter individual frontiers are paid roughly twice as often. Different warmup/output modes and uncalibrated trace clocks prohibit translating this comparison into wall savings.

The first-through-last-WMMA instruction scope is more directly comparable:

| Entries per wave | Current c382 K64 | Paired one-bank K32 |
|---|---:|---:|
|WMMA|5,120|5,120|
|Other vector instructions|24,314|24,457|
|Scalar/control|20,152|22,295|
|Global loads|2,352|2,296|
|LDS instructions|6,056|6,062|
|Wait instructions|9,154|8,025|
|Barriers|158|318|

The resource change did not eliminate the main vector/matrix workload; it added control and staging frequency. Instruction counts and overlapping waits are not exclusive elapsed-time costs. Together with the independent complete-operation regression, this closes the fixed candidate without further variants or a full-model run.

The census also reconciles an important historical baseline: **current cached-selector c382 has 27,130 other vector instructions / 5,120 WMMA = 5.299 per WMMA over the whole function**, not the old canonical decoder's 12.591. Its core-only ratio is 4.749. The register-only mixed-arithmetic control compared against that historical canonical count; it must not be represented as the current engine's instruction mix. Historical gate records remain unchanged and are explicitly distinguished from this current census.
