# Decode-first execution and team contract

The latest user direction supersedes the earlier native-only streaming benchmark policy. Work resumed after report review. Decode must reach at least10TPS at64K before prefill optimization resumes; only then target at least500prefillTPS. Existing report numbers remain historical diagnostics, not acceptance of the intended runtime.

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

Engine63e1511, the manual bootstrap-mixed profile and a fresh65,553-token prompt
(no prefix/cache hit) completed128output tokens. Strict decode is127actual
forward steps /10.8312s = **11.7254TPS**. Context construction was161.2611s,
**406.50prefillTPS**. The earlier999-token sanity gave11.956strictTPS but is
not the64Kgate. Whole64Krequest elapsed172.18s, below the600s cap.

Sampled hostMemAvailable stayed above16.052GiB and processVmSwap stayed0.
Explicit Linux locked hostspill was7.46GiB; device allocations are separately
accounted. The server stopped cleanly after the request and the sharedGPUlock
was released. See `records/decode-first-mixed-64k-result.json`, the manifest,
server/request logs and memory samples/summary.

This is a first speed-gate pass, not complete adaptive-runtime qualification.
The run uses a runnable residentIQ2_XXSgate/up +Q2_Kdown baseline for all experts,
not globally quality-approved. NativeFP4hot promotion is not yet enabled; MTPis
reserved but not executed; independent severe-pressure baseline reclaim remains
unfinished. A fresh confirmation is required after live registry integration.
Prefill optimization is now eligible because the first decode gate has passed;
the current406.5TPS remains below500TPS.

### Remaining prefill budget and IO distinction

At65,553tokens the500TPSbudget is131.106s, requiring30.155s off the current
161.261s. Instrumented scopes include86.063sFFNcompute and55.237sattentioncompute,
then7.000sHCpre,2.217sHCpost and4.162sEngramapply. Scope nesting/overlap means
Engramreadlogdurations must not be added as a separate cost. The priority is
large expert-MMQ/attention scheduling or IO-overlap improvements, not2%decode
kernel tuning. The inherited `--ds4-prefill dense` mode warns that it is
approximate; speed qualification does not establish exact-attention equivalence.

Expert weights were resident during this run, but the existing Engram path still
reports519.9ms of synchronous reads across127decode steps. Thus this is not a
claim that all hostIOhas left inference. Native hot loads must remain on the
worker; broader Engram async/pipeline work remains separately visible.

The complete15,360-expert officialFP4source-range index was exported metadata-only
into ignored `cache/official-fp4-hot-index.json`. Provenance and bounded reads are
integrated in6b44eaf;5source-index,9pressure-policy and4resident-coverageCPUtests
pass on the integration branch. This verifies controls, not whole-model quality.
