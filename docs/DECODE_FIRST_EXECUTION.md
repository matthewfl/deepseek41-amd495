# Decode-first execution and team contract

The latest user direction supersedes the earlier native-only streaming benchmark policy. Work resumed after report review. Decode must reach at least10TPS at64K before prefill optimization resumes; only then target at least500prefillTPS. Existing report numbers remain historical diagnostics, not acceptance of the intended runtime.

## Latest measured status

Combined immutable engine `693305c` passes two fresh-server runs at
**513.511 / 520.292 prefill TPS** and **11.7718 / 11.9289 strict decode TPS**,
with 65,553 uncached prompt tokens and 512 / 128 outputs. Both runs sampled zero
process swap, preserved the memory guard and terminated cleanly. See [target results and remaining limitations](DECODE_PREFILL_TARGET_RESULTS.md).
The paragraphs below preserve the immediately preceding measurement and analysis.


### Previous measurements and diagnosis

All rows below use a fresh 65,553-token prompt with zero cached tokens. Decode counts
actual forward steps, excluding the first token sampled from prefill logits.

| Configuration | Outputs | Strict decode TPS | Prefill TPS |
| --- | ---: | ---: | ---: |
| Resident compact baseline, engine `63e1511` | 128 | 11.725 | 406.50 |
| Live native FP4 upgrades + scoped down MMB, engine `a1fb578` | 512 | 9.356 | 431.51 |
| Indexed live upgrade policy, engine `a82a616` | 512 | 11.668 | 445.82 |
| Existing MMB with IQ2/Q2 packed prefetch, engine `64899d5` | 512 | **11.765** | **484.56** |

The preceding `64899d5` live run clears the decode speed gate: 511 forwards in 43.435 s.
Prefill takes 135.2849 s, down 11.7529 s from the policy run. The 500 TPS budget
is 131.106 s, requiring another **4.1789 s** reduction. Neither speed gate
establishes broad model quality or completion of the adaptive runtime.

That preceding run locks the CPU embedding tensor, reserves helper memory and MTP,
and bounds additive native FP4 storage to 256 MiB. Its independent memory guard
observed at least 16.052 GiB available and sent no signals. The separate sampler
caught a shorter 15.781 GiB minimum, still above the 15.4 GiB guard threshold.
It also observed 23,848 KiB of process swap; a smaps snapshot confines swap to
the C++ heap, without identifying its objects. No swapped pinned weight mapping
was identified. Critical CPU registry/policy containers are still pageable and
are being moved into separately admitted pinned storage. The previous policy
run had zero sampled process swap; that claim must not be applied to this run.
Direct launch (`DS41_DEBUGGER=none`) remains explicit. All owned
server/request/sampler/guard processes terminated cleanly.

At the last periodic snapshot (496 of 511 forwards), the prefetch run had 38
publications, 24 demotions, zero load failures, 14 live native versions, and
4,328 hot routes out of 115,177 observed routes. These lagged counters are not
final totals. All experts retain a runnable resident compact baseline; native
loads run on the worker, and inference selects only ready versions.

The previous live regression was dominated by scheduling that repeatedly
scanned all 15,360 experts per waiting candidate. The indexed policy considers
bounded eligible candidates and ranks only active hot victims. Its accumulated
policy time was 38.565 ms across 496 steps. An identical-work allocation/free
fixture had shown only about 2% overhead, so allocation pooling was not pursued
as the main solution. Source-only follow-up `d41a1a4` corrects pending frequency
decay and will enter the next qualified immutable binary.

Latest evidence: `records/decode-first-prefetch-*`; prior policy evidence is
`records/decode-first-policy-*`. The earlier failed live run
remains under `records/decode-first-async-mmb-direct-*`. The static first row
predates corrected embedding accounting and did not activate native upgrades.
Full baseline expert allocations are still monolithic and cannot yet be
individually physically reclaimed. MTP remains reserved but unexecuted; inherited
dense prefill is approximate, and broad checkpoint quality is unqualified.

### Prefill investigation after the live decode pass

The full64K profile shows 97.75% kernel-busy time. See
[PREFILL_POLICY_64K_PROFILE.md](PREFILL_POLICY_64K_PROFILE.md) for correlated
layer/band attribution and raw evidence. Current bounded decisions:

| Path | Decision / next gate |
| --- | --- |
| Dense Q8 to existing vendor F16/BF16 GEMM | Rejected: complete output-A path is much slower; earlier output-B/qB negatives preserved. See DENSE_Q8_VENDOR_GATE.md. |
| AITER sparse Triton fallback | Compiles and passes a small oracle, but representative default is ~6x slower. One alternate configuration also loses, with substantial register spilling. See AITER_SPARSE_ATTENTION_FEASIBILITY.md. |
| Direct KV loads / shared head-group barriers | Exact-output component tests pass, but gains are absent or small. Isolated source `7a361c7` stays outside the measured engine. |
| Existing MMB codec slice / raw-weight prefetch | Qualified IQ2/Q2 prefetch reuses the existing WMMA kernel. Whole FFN improves16.4% uniform /28.0% seeded skew; actual64K prefill reaches484.56TPS. IQ2 switches activation arithmetic from Q8_1 MMQ to the existing BF16 MMB path; no broad quality approval. |
| Attention with waves owning complete score tiles | Rejected: register spills and slower representative timings. Isolated source cf2e828 stays outside the measured engine. |

GPU fixtures remain serialized by the shared flock; source reviews run in
parallel. No full-model run is justified by a tiny component improvement.

## Required runtime invariants

- Normal operation admits inference only after every main routed expert has an executable resident representation. Missing preferred FP4 must select the resident lower tier without waiting for NVMe. Loading a better representation is background work; publish only after its transfer completes.
- Resident inference weights must be genuinely non-swappable. HIP device/registered allocation guarantees and explicit OS locks must be measured/accounted, rather than inferring residency from a virtual mapping. Failed pinning/admission is an error, not an unreported pageable fallback. Never indiscriminately pin the whole Python process.
- Preserve host headroom and react to kernel memory PSI/cgroup pressure. Stop promotions and reclaim optional upgrades/derived workspaces before sacrificing baseline coverage. Fully unloaded experts are an explicit severe-pressure degraded mode, chosen using usage frequency, recency and observed sequence locality. Do not silently treat ordinary LRU misses as normal behavior.
- Precision snapshots and immutable representation leases must survive speculative verification/rollback. Ready-only selection occurs before the owner freezes precision; do not substitute an expert format in the middle of an MTP transaction.
- Memory accounting includes target dense weights, native MTP, KV, staging, graph workspaces, driver/host reserve and expert tiers. RAM and GPU-addressable allocations share physical memory. The existing158.2GiBcompact base cannot simply be added to arbitrary reservations or padded with FP4 promotions without a complete admission calculation.
- Numerical changes require measured justification and explicit quality scope. A fast uniform external checkpoint is a reference, not completion of adaptive behavior. Do not invent FP1 support or silently relax failed quality thresholds.

## Parallel ownership

| Worktree / branch | Responsibility | Gate |
| --- | --- | --- |
| `~/ds41-resident-experts` / `resident-experts` | All-expert baseline coverage, ready-only precision snapshots, async promotion and frequency/recency eviction | No disk waits with usable fallback; coverage and snapshot leases tested; actual byte fit proven |
| `~/ds41-pinned-pressure` / `pinned-pressure` | Pinning lifetime/admission, process/cgroup telemetry, moderate/severe pressure behavior | Real locked-memory evidence; lock failures fail closed; moderate pressure preserves coverage |
| `~/ds41-decode-engine` / `decode-engine` | High-leverage decode executor/kernels, reuse of qualified Lucebox graph and kernels | Operator gains move an identified large budget; then integrated real decode; no endless2% tuning |
| `~/ds41-adaptive-runtime` / `decode-first` | Manager: interface contracts, integration, system gates and reporting | Fresh current real-model decode with pinning/coverage/IO evidence |

Shared GPU/IO lock: `/home/llm-server/llm-lab/run/suite.lock`. Thirty-two CPU threads; inference benchmarks at most600seconds. Start with random resident operator tests. Cache/dependency links may be shared for reading; each worktree must use uniquely named new binaries, never overwrite a loaded/shared `.so`. Manual launch only.

The preserved fast engine is `~/llm-lab/src/ds41-review/lucebox`, revision5da14bb, with launcher `~/llm-lab/bin/ds41-1017-fast64k-start.sh`. Its reported11.4–11.6TPS is strict decode, without assuming MTP acceptance. The critical reference is its device-only whole-model verification schedule, grouped output, workspace reuse and resident compact model; it is not proof that isolated kernels alone close the current gap.

## Acceptance sequence

1. Prove complete runnable resident coverage fits the declared pinned physical/placement budget. Validate async upgrade keeps serving old resident bytes and ordinary pressure preserves the baseline. Record any deliberately degraded severe-pressure behavior.
2. Qualify the selected decode arithmetic and stable state/MTP replay with short tests. Use synthetic64KKV to isolate kernel/schedule cost, with no claim that this is full model TPS.
3. Measure real-model decode after a64Kprefix,128outputs, strict forwards excluding the prefill-supplied token, and separately accepted MTP outputs/cycle cost when enabled. Report expert-demand waits/bytes, resident coverage and pressure/swap evidence. Confirm on a fresh server before declaring the10TPSgatepassed.
4. Only after decode passes, resume prefill optimization and its500TPSgate. HTTP concurrency, cancellation, adaptive quality/idle refinement and pressure acceptance remain required for the overall runtime.

Existing unfinished suffix/shape-compiler experiments were preserved in4197235before creating the worktrees. They are not the current performance priority and do not supply new completed decode rates.

## First integration checkpoint

- Main2298dab integrates explicit mapped-page locks and PSI/cgroup/process telemetry. The real small lock test shows VmLck0→69,632→0bytes, DLPack lifetime retention, and fail-closed memlock failure. No claim that all previous swap belonged to expert weights.
- Main8f90118 integrates optional complete resident baseline coverage, ready-only precision snapshots with upgrade leases, frequency/recency tracking and severe-only baseline eviction. Four CPU coverage tests and eight policy tests pass.
- `records/decode-first-memory-controller.log` passes an existing real-allocation pressure-controller integration test after merging both components. It is a small allocation/control test, not full-model pressure/TPS proof.
- Fast-executor work is in a separate Lucebox worktree `~/ds41-lucebox-decode`, branch`ds41-adaptive-decode`, starting from preserved5da14bb. Static per-expert pointer indirection is under HIP-graph fixture qualification before mixed-format dispatch.
- Storage work is in `~/ds41-lucebox-storage`, branch`ds41-pinned-storage`. Independently owned per-expert pinned allocations are needed: the old whole-tensor expert buffer cannot physically release individual cold experts.
- Existing IQ1_S support gives an approximately98.88GiB main-expert candidate (unapproved quality), compared with158.2GiB currentFP2S. Codec bridges and actual reservations remain necessary; do not treat projected fit or pointer-only indirection as a complete mixed-format server.

No new whole-model decode measurement or target pass is claimed at this checkpoint. Prefill work remains deferred.

## Native executor component gates

- Lucebox decode branch commit35db97f qualifies stable per-expert payload-pointer indirection under actual HIP graph replay: six random q=1/3/5 up/down cases are bit-exact, including separate allocations and shuffled ready payloads. Four existing fused-gate/up cases pass; a second-GPU case is skipped. This is same-codec scheduling qualification, not mixed-tier serving.
- Lucebox storage branch commit462a605 supplies independently releasable pinned expert/tier owners with aligned component reservations, shared leases and per-stream completion events. GPU fixtures cover exact bytes, retained leases, admission rejection and failure refunds. Whole-tensor loader migration is still required; retaining both old and new storage would double-count real memory.
- Mainc526b37 adds a bridge using original GGML IQ1_S GPU dot products. Six small routed projection cases pass against CPU decoded/Q8-correction oracles, with maximum absolute error about2.7e-5. The actual payload calculation is6,912,000bytes/expert,98.87695GiB for15,360main experts. This proves a codec execution/size option, not its global quality or model TPS.
- Integration review separates actual host pressure from GPU placement shortage and prospective workspace reservations. GPU exhaustion or an oversized proposed request must deny admission/promotion, not authorize fully unloading baseline experts. Nine CPU policy tests pass, including these distinctions (`records/decode-first-pressure-admission.log`).

Current next gate is one same-process background loader/registry joined to the fast executor: stage privately, publish all projection descriptors atomically at an owner boundary, keep old versions through GPU completion, and resolve every ordinary expert from resident bytes. No current full-model10TPS pass is claimed.

## Checkpoint type audit controls executor selection

`records/decode-first-base-type-audit.json` was read directly from local GGUF
headers, without loading weight payloads. All120main expert tensors in the
winning checkpoint are type107 (158.203125GiBmainpayload). The first type106
pointer fixture is not the winning model path; integration has moved to actual
type107decode. It remains isolated scheduling evidence only.

The already-downloaded bootstrap model contains80type16IQ2_XXSgate/up tensors
and40type10Q2_Kdown tensors, totaling142.3828125GiBmainpayload. This is a real
alternative to investigate without full conversion/download, not quality or
capacity approval. Dense, MTP, KV, graph/IOworkspaces, pinned overhead and host
reserve still have to fit. Root confirmed these types/sizes before more engine
work proceeded; arbitrary payload pointers must never be interpreted under the
wrong codec or old side-codebooks.

The native FP4 hot-tier bridge is integrated in266a44a: six mixed-route synthetic
FFNs and an actual official layer36/expert76 match the existing native BF16
operator, including routing before down-projection quantization; actual HIP
graph replay is exact. Output is already route-weighted and must not be
weighted a second time by the engine. It remains an operator bridge until
connected to the typed fast executor.

## Actual107 cold-context run stopped for insufficient headroom

A unique full engine4bf9632built successfully and its loader registered all120
actualtype107expert projection tables. The manual server received the frozen
65,553-token HTTP prompt with cachedprefix0. During context construction the
inherited158.2GiBprofile dropped hostMemAvailable below2GiB; the request was
interrupted and no modelTPSis claimed. ExplicitSIGTERM did not terminate its
activecompute within20seconds, so only the ownedserverPID was killed; server,
HTTPrequest andmemorysampler then all exited.

Evidence: `records/decode-first-engine-{manifest,cutoff}.json`, server/request
logs and per-second memory/faultsamples. Linux-visible locked memory was about
23GiB for hostspill, while device allocations are accounted separately. Small
VmSwapvalues do not identify expert payload pages; the rejection is inadequate
headroom, not an assertion that pinned weights swapped.

The mixedbootstrapbuild now requires preallocation physical admission from
actualweights +7.4GiBMTPreservation +16GiBworkspace/IO +8GiBhost headroom, limited
by both MemAvailable and cgroup headroom. It must fail closed if that cannot fit.
Manual launcher `scripts/start-lucebox-decode.sh` defaults to the smaller
bootstrap-mixed profile and separatebuild; it never starts automatically. The
reference107profile is diagnostic and does not override admission rules.

The functional mixedFFN operator7dba34b combines coldIQ2_XXS/Q2_K with nativeFP4
onGPU and returns already-weighted route outputs. Zero/one/sixhot and duplicate
route fixtures pass, including graphreplay; measured fullgeometry layerFFN
medians0.463/0.609/0.907ms. These exclude router/shared/attention and are not TPS.

## First real mixed-cold 64K decode pass

Engine `63e1511`, the manual bootstrap-mixed profile and a fresh 65,553-token
prompt (zero cached tokens) completed 128 output tokens. Strict decode counts
127 actual forward steps over 10.8312 seconds: **11.7254 TPS**. Prefill took
161.2611 seconds: **406.50 TPS**. The complete request took 172.18 seconds,
below the ten-minute cap. The earlier 999-token sanity check gave 11.956 strict
TPS; it does not establish performance at 64K context.

Sampled available host memory stayed above 16.052 GiB and process swap stayed
at zero. Explicitly locked host-spill memory was 7.46 GiB; HIP device allocations
are accounted separately. The server stopped cleanly and released the shared
GPU lock. Evidence is in `records/decode-first-mixed-64k-result.json`, its
manifest, server/request logs and memory samples/summary.

This is a first speed pass, with important remaining limitations:

- Every expert has a resident IQ2_XXS gate/up and Q2_K down baseline. This
  checkpoint has not passed a broad quality evaluation.
- Native FP4 upgrades were not active in this run.
- Admission reserves memory for MTP, but MTP was not executed.
- Individual baseline experts still cannot be physically reclaimed from the
  current whole-model allocation.
- The inherited `--ds4-prefill dense` mode warns that it is approximate. This
  speed result does not establish equivalence to exact attention.

A fresh confirmation is required after live upgrade integration. Prefill work
can now proceed because the first decode target passed.

### Remaining prefill budget and IO distinction

At 65,553 tokens, the 500 TPS budget is 131.106 seconds. We need to remove
30.155 seconds from the current 161.261 seconds. Instrumented scopes include:

| Scope | Seconds |
| --- | ---: |
| FFN compute | 86.063 |
| Attention compute | 55.237 |
| HC pre | 7.000 |
| HC post | 2.217 |
| Engram apply | 4.162 |

Some scopes contain or overlap IO. Engram read log durations must not be added
as a separate cost. Prioritize substantial matrix, attention scheduling or IO
coverage improvements rather than small decode kernel gains.

Expert weights were resident, but the existing Engram path still reports
519.9 ms of synchronous reads across 127 decode steps. This is not a claim that
all host IO has left inference. Native expert loads must stay on the background
worker; broader Engram pipeline work remains separately visible.

The complete 15,360-expert official FP4 source index was exported without reading
payloads into ignored `cache/official-fp4-hot-index.json`. Provenance and bounded
reads are integrated in `6b44eaf`. Five source-index, nine pressure-policy and
four resident-coverage CPU tests pass on the integration branch. These validate
controls, rather than whole-model quality.

### Small-test decisions after the first pass

The scoped Q2_K down-projection MMB candidate reduces the representative 8K
projection from 175.79 to 131.43 ms (25.2%). It changes activation arithmetic
from Q8_1 to BF16, with lower error against the component reference; full-model
quality and throughput still require validation. IQ2 gate/up remains on MMQ.
An exact IQ2 sign-unpacking change gave no speedup and stays disabled. Larger
batches and tile changes were also rejected as insufficient. Details and raw
results are in `docs/PREFILL_EXISTING_KERNEL_REVIEW.md`.

The proposed Engram IO pipeline already exists. Its blocked-wait counter is
connected and reports 0.0 ms for this prefill: the approximately 26 seconds of
worker reads are already hidden. No duplicate worker or window-tuning campaign
will be added. See `docs/ENGRAM_READ_AHEAD_AUDIT.md`, preserved from engine audit
commit `c8e7efb`.

The independent baseline pointer hook passed ordinary and persistent MMQ
fixtures at engine commit `91bebaa`. This qualifies address selection and graph
replay; it does not yet change the loader's monolithic allocation ownership.
