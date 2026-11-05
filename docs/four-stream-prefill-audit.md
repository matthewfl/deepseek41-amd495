# Four fresh 128K prefills: source and existing-measurement audit

## Latest serving evidence

The first completed current four-by-128K run measured **401.849 aggregate TPS /1304.689s**, zero cached tokens, swap or expert demand waits. Target1600 requires a further**3.982×** gain. [Full-context receipt](evidence/four-stream-two-pass2048-128k/README.md).

The corrected canonical-arena2048 serving screen completed four fresh16K prompts at **443.188 aggregate TPS /147.874s**, with one four-member2048-row cohort. No cached prompt tokens, demand expert waits or process swap. This is not128K qualification and not a controlled isolated chunk-size comparison with the previous408.749TPS screen. Full401408/four-slot capacity and the8GiB host guard remain charged. [Measurement receipt](evidence/four-stream-canonical2048-screen-16k/README.md).

The1600TPS target remains unachieved. The2048 two-pass attention operator is integrated after local numerical/ownership and complete scratch qualification; it measured1.354× operator speedup, with74.4MB additional pool. This does not establish a full-engine A/B gain. Both tested installedCK BF16 WMMA pipelines were slower than rocBLAS, and the exact predecoded-BF16 hot-expert control was slower than compact IQ2 even excluding decoding. See [CK evidence](evidence/ck-wmma-dense/README.md) and [codec control](evidence/iq2-bf16-gu-control/README.md). The next diagnostic attributes the actual2048 path using kernel timestamps and coarse host ranges, with calibrated clocks. Logical FFN macrobands are deferred because existing incremental8192-to16384 results do not justify that scheduling rewrite. See [the scheduling assessment](design/prefill-ffn-macrobands-attention-tiles.md) and [the exact BF16 codec control](design/compact-ffn-exact-bf16-hot-tile-control.md).

2026-11-04; source audit, completed baseline and bounded component experiments.
Capacity and model precision remain unchanged.
Target: 524,288 fresh input tokens / shared interval from first request start
to last first token >=1,600 tokens/s, hence <=327.68 seconds. Four slots and
401,408 tokens per slot remain configured.

## Current status

The source now includes an owned two-pass attention path for the qualified
1024-row indexed geometry. Actual captured-operator timing against production
HG2/PAD8 was **21.565 → 16.842 ms (1.280×)**, including selection and RoPE work.
Both query layouts, changed-input capture/replay, partial selections and
FP64 checks passed. The request is 240.25 MiB and its charged full operator
pool is 258.08 MiB. The production rebuild passed. Actual stager dispatch,
ownership and journal checks also completed; five full attention contexts had
paired NMSE at most 8.183e-10. Both variants retain the same 14 existing
whole-stager serial-versus-packed numerical failures, and later states diverge
after nonlinear propagation. This is targeted attention qualification, not
whole-model quality approval. See [stager evidence](evidence/prefill-two-pass-stager/README.md).
Fresh serving admission and end-to-end measurement of the new path remain pending. The frozen 2048-row retry passed startup admission but failed
post-load physical readmission by 737,382,400 bytes; no requests ran and no TPS
was measured. See [physical admission evidence](evidence/cohort2048-physical-readmission-rejection/README.md).
See [integration evidence](evidence/prefill-two-pass-integration/README.md).

The smaller compact BIG gate/up tile genuinely doubled theoretical occupancy
but did not improve the matched full FFN pipeline; it is not enabled.
See [measured rejection](evidence/compact-big-gu-bm32-measured/README.md).

Exhaustive installed-library screens found no material improvement over the
current dense GEMM choices. All supported default hipBLASLt algorithms and all
45 exact-shape rocBLAS solutions were checked on output-B and packed shared-GU
geometries. Warm paired rocBLAS changes ranged from 1.4% faster to 5.7% slower;
no production selection changed. See [Lt](evidence/lt-all-bf16-results/README.md)
and [rocBLAS](evidence/rocblas-all-bf16-results/README.md) evidence.

The 1600 TPS target remains unverified. The latest unprofiled four-by-16K PAD8 screen reached **408.75 aggregate TPS / 160.33 seconds**, with one four-member cohort and zero cached tokens or process swap. This remains a short diagnostic, not 128K qualification or a controlled gain over the instrumented prior run. See [screen evidence](evidence/four-stream-pad8-screen-16k/README.md).

The newer one-member synchronized
1024-row path completed a fresh 128K prompt at **331.04 TPS / 395.94 seconds**,
with configured capacity and all four slots retained. This is the current
isolated reference; it is not a chunk-only ablation against the older path.
A subsequent instrumented four-member cohort completed four fresh 16K prompts
at **347.28 aggregate TPS / 188.71 seconds**. That short profile establishes
component costs, not four-by-128K qualification. Routed FFN consumed 75.90s,
dense GEMMs 34.87s, attention 33.13s, other GPU work 26.73s and time outside
kernel intervals 18.09s. See the [current component profile and target budget](evidence/four-stream-prefill-metadata-profile-16k/README.md).

The earlier matched-context baseline on the older path remains useful: A matched fresh-context pair on the
frozen shared-arena implementation measured **285.17 TPS at 128K** and
**287.47 TPS at 64K**, both using the ordinary 512-row path. The 0.8% difference
does not show a large context penalty in that configuration. The historical
506 TPS suite used larger chunks and is not a matched context comparison.

The subsequent same-server four-stream 128K screen did not finish within
790 seconds. Live observations establish an **upper bound of 664.93 aggregate
TPS**, not a completed rate. This is below the user's 60% retention threshold
of 684.40 TPS for that isolated baseline. Cancellation retired all requests;
process swap and expert demand-I/O waits were zero. See
[matched measurements and screening evidence](evidence/single-context-baseline/README.md).

New source now allows one to four requests through synchronized prefill and
packs shared-expert dense projections across their columns. Small actual
coordinator tests passed initial counts one to three; isolated shared-projection
MXFP8 operator tests passed all counts at 512 and 2048 rows per member, including
replay. The broader serial-versus-packed coordinator numerical gate still
fails; metadata-owner equivalence passes byte for byte independently. These
different qualification scopes must not be conflated.
The fresh 8,211-graph memory proof preserves 401408 capacity and four slots.
These changes have **not yet been credited with a full-model TPS gain**.
See [shared-projection qualification](packed-shared-prefill-ffn.md).

Two bounded investigations did not reveal the required large gain: changing
only bulk-FFN scratch placement changed operator time by roughly 0–3%; the
wider BN256 candidate was bitwise correct but improved packed time by 13%,
0% and 7% across the three tested routing distributions. Neither is enabled
as a serving optimization. A grouped MXFP8 output-projection candidate was
slower at 512 rows and 24% faster at 2048 rows, with substantially more scratch.
It remains private; these operator timings are not serving gains.

A sustained BF16 GEMM probe measured 24.40 TFLOP/s in its best case and roughly
19.5–23.5 TFLOP/s in larger/representative cases. The completed per-layer audit
requires **29.47 useful TFLOP/s at 1600 TPS**, before non-dot work. That requires
about 21% above the best tested library rate, not just better weight sharing.
Both early Engram layers and actual causal band rounding are included. See the
[exact model arithmetic budget](prefill-dot-budget.md) and
[sustained compute evidence](evidence/bf16-compute-roofline-2026-11-04/README.md).
These measurements are not a universal hardware ceiling.

The INT8 library reference reached 22.7–24.4 TOP/s with exact integer checks,
so it does not demonstrate a doubled compute roof. AMD's
[RDNA3/3.5 WMMA reference](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html#instruction-throughput)
lists the same 32-cycle issue cost for BF16, FP16 and INT8 matrix operations;
INT4 is listed at 16 cycles. The subsequent raw instruction test reached
45.14 TFLOP/s for BF16, 47.59 TOP/s for INT8 and 88.03 TOP/s for INT4, with
eight independent accumulators and exact full-output checks. This excludes
memory movement, decoding and dispatch; it is not full GEMM throughput. It
shows substantial room between tested library GEMMs and register-only issue
rates, so precision-preserving data movement and scheduling remain worth testing.
See [raw WMMA evidence](evidence/raw-wmma-issue-2026-11-04/README.md).
INT4 would require compatible operands and quality validation; it is not an
automatic replacement for the current codecs or activation precision.

## Existing evidence and its limits

V6 cold four-stream results have zero cached input and native request prefill
intervals 1883.3164,1883.3354,1883.3211,1883.3261 seconds. These intervals
include queueing behind the one bulk stager: do not sum them or multiply an
individual rate by four as independent execution. Their common completion
interval gives approximately278.38 aggregate fresh tokens/s; the exact new
shared-client interval must be extracted from timestamps. Reaching1600 needs
about5.75x that rate. Source: ds41-benchmarks/four-stream-128k/cohort-target-v6/
cold/summary.json. The completed V7 baseline below supersedes this preliminary
comparison: 275.904 aggregate fresh tokens/s, requiring a 5.799x improvement.

The qualified sequential64K suite pooled506.3383 tokens/s, defined as262144
input tokens divided by summed native prefill seconds. That metric/profile is
not synchronized four-stream throughput. See docs/performance/
blockwalk-diverse64k-qualified-evidence.md and docs/qualification-diverse64k.md.

An existing instrumented real64K prefill used4096-row bulk operators, not the
current512-row stager. Its phase envelope is148.5561s,143.2445s GPU work:

| Category | Seconds | Fraction of wall |
|---|---:|---:|
| Bulk expert FFN |58.1419|39.14%|
| MUL_MAT dense projections |38.1843|25.70%|
| FLASH_ATTN_EXT |28.5934|19.25%|
| Exact index scores |3.5334|2.38%|
| TOP_K |0.9795|0.66%|
| Hyperconnections |4.9660|3.34%|
| RMS normalization |3.2899|2.21%|
| GPU-uncovered interval |5.3116|3.58%|

Uncovered hipMalloc2.358s, hipFree0.555s, Engram reads0.956s and kernel-launch
API0.098s are overlapping attribution scopes, not additive new savings.
Source: ~/.cache/ds41-runs/decode17-normal-direct-q3-profile/analysis.json,
case cold64k_prefill_envelope; prefill-gap-audit-verify17.json. Instrumentation
and older implementation prohibit treating this as the current cost budget.
Even deleting all index/selection work would save only about3% of that older
profile. Attention alone cannot supply a3–6x whole-prefill gain.

## Actual causal work, not full decode work

Model:40layers, width5120, six routed experts, expert intermediate2304,
raw window128; ratios0,0, eighteen ratio2 layers, twenty ratio1 layers.
Physical KV sources2,8,14,20. The existing exact dependency cone computes full
prefix FFN/attention only in layers0..19; layer20 stores KV only outside its
required suffix. Layers21..39 compute their retained causal suffixes.

Using the actual deepseek4_prefill_plan.h formulas for131071-prefix rows,
512-row bands and source cutoff20 gives2,651,224 full FFN token-layer
executions, or20.2274 equivalent full layers, plus128000 KV-only layer20 rows.
Retained late-layer suffixes range2559 down to255 rows. The dependency cone is
larger than the final128-row feature window. A final single-token step and
checkpoint endpoints add separate work.

Useful expert dots therefore average8.590GFLOP per input token, requiring
13.744TFLOP/s at1600TPS. Uniform main dense roles are roughly half the decode
13.949GFLOP/token proxy; nonuniform Engram/compressor roles need exact per-layer
accounting. Attention is roughly1.54GFLOP/token over the20 early full layers,
plus suffix corrections. The three early ratio2 index scorers average about
0.805GFLOP/token over a0→128K history, plus late-layer suffix scoring. These
suggest roughly29TFLOP/s useful main dot arithmetic at1600, not the~60TFLOP/s
obtained by incorrectly charging all40decode layers. Codec, top-k, softmax,
activation, HC and transport work remain additional. This is an arithmetic
requirement, not proof the existing kernels can deliver it.

Main FFN/dense/selected-attention work grows approximately linearly with prompt
length. Full exact index scanning grows quadratically in total prompt length
until candidate restrictions intervene; doubling64K→128K roughly quadruples
that term's total work. Query width amortizes fixed weight/dequant/launch work;
it does not eliminate arithmetic or independent stream histories.

## Existing attention/indexer implementation

- deepseek4_graph.cpp:2138 builds exact QAT index queries, F32 head weighting,
  score reduction and top-k;512-row queries exceed the existing256-query F16
  materialization threshold. Source QAT values are exactly representable F16.
- ggml-cuda/ds4-indexer.cu:168 already tiles16queries against128history keys,
  staging a key tile once across16queries. Cross-stream histories remain
  independent. Larger query batches add tiles; a fourfold key reuse over an
  already-full tile cannot be assumed.
- deepseek4_graph.cpp:3189 builds indexed maskless-causal prefill where eligible;
  shared-index V4.1 selects on every compressed layer despite the profile name
  `dense`. It does not imply dense131K attention at each layer.
- ggml-cuda/fattn.cu:2197 streaming D512 WMMA assigns one query/workgroup,
 16key rows/tile, two headgroups and16waves under the maintained profile.
  Shared attention KV is reused across heads; different queries still have
  independent selected row lists/softmax. Four streams cannot share their KV.

Previously measured attention headgroup/wave variants did not produce>=20%
whole-operation gains. Existing2/16 took24.74–24.78ms at1023rows and61.33–61.39ms
at3072rows;2/8 improved the former~10.5% but slightly regressed the latter.
At4096rows2/16 measured83.56ms and2/8~82.71ms. Sources:
~/.cache/ds41-runs/attention-prefill-variants/audit.md and results.json;
attention-prefill-4096/results.json. Synthetic inputs and old backend: screening
evidence, not current production timing. Do not repeat this as a high-impact
new tuning proposal. A genuine query-tiled attention kernel would need to
handle distinct selected lists and causal rows; no ready fourfold win exists.

## Current dispatch/ownership implications

adaptive_prefill_stager.cpp:64 release_chunk fences, destroys graphs borrowing
journal headers, then releases transport/pinned/key/scratch owners. Each new
512-row band rebuilds them. step():540 fences after each evaluated layer.
With four131K inputs there are roughly1024bands. Thus the older3.58% uncovered
fraction does not establish that current512-row rebuild/dispatch cost is small.
Graph retention requires stable authenticated journal/input owners and explicit
epoch refresh; keeping graphs after freeing their borrowed headers is invalid.

DeepSeek4SeqEngine::advance_adaptive_bulk chooses one pending image and runs its
stager until a checkpoint/completion. Merely round-robin scheduling four
separate512-row graphs improves fairness, not shared projection/expert reuse.
A synchronized macro-batch can share dense/FFN over4×512=2048columns, with four
separate attention/cache/journal domains. It needs typed routing and per-slot
canonical state; concatenating four prompts into one causal sequence is wrong.

Highest-impact candidates to measure first:

1. Larger proven single-stream bands (1024/2048/4096), or synchronized4×512
   dense/FFN macro-bands with separate attention cores. Both improve route
   occupancy and amortize graph/dequant/weight work. Independent uniform routing
   gives about8expert queries per512-row band versus32per2048-row band; actual
   roster histograms decide the available reuse and tile utilization.
2. Stable admitted band owners and graph/arena reuse, retaining correct journal
   epochs and canonical KV. Target current rebuild costs before investing.
3. Only if current trace assigns material time to attention/indexer: targeted
   kernel changes with operation-specific bandwidth and arithmetic evidence.

The frozen V7 configuration retains7.404GiB immutable drafter weights which do no prefill work.
A prefill-first profile without the unused drafter could legitimately redirect
that physical budget to larger proven prefill workspaces, keeping capacity,
slots, host guard and precision. This is an option requiring user/task policy
alignment and full metadata admission, not an unrecorded memory credit. Existing
physical proof covers only128/256/512 bands; no2048/4096 fit claim is established.

## Minimum next profiling, after the completed baseline

No new framework is needed. Collect current real512-row bands near early,
64K and128K positions using existing ds4.layer_range/ggml.dispatch markers and
kernel tracing. The stager currently passes no DeepSeek4StepTelemetry sink;
a bounded diagnostic can wire the existing struct through its layer call to
split graph build, attention, HC, FFN and Engram times. Compare GPU union to
host wall, separate prefill-only windows, and retain actual row/layer/cone and
operator-shape metadata. Avoid interpreting asynchronous API time as GPU work.

Then compare only512/2048/4096 representative native attention/indexer operators
and FFN/dense stages under the same prepared weights and qualified precision.
Run complete metadata-only owner+kernel sizing before any larger serving band.
The required outcome is a measured whole-prefill budget <=327.68s, not four
individual rates summed or a kernel-only speedup multiplied across the model.

## Active acceptance target and measurement

The active goal is at least 1,600 aggregate fresh-prefill tokens/s with four
concurrent prompts up to 131,072 tokens each. Keep the configured 401,408-token
capacity and four serving slots. Four full prompts contain 524,288 fresh tokens,
so their shared prefill window must be no longer than 327.68 seconds.

`tools/benchmark_concurrent.py --prefill-only --streams 4 --context-tokens 131072
--workload diverse --deadline 3600 --output /path/to/new-run` requests one output
token per stream and reports fresh tokens over earliest request start to latest
first token. Queueing and scheduling remain included. Cached-prefix reuse cannot
qualify; use a fresh server/cache and retain exact prompt artifacts. Smaller
contexts are iteration screens, not substitutes for the four full-context gate.
Seven timing/accounting tests pass, including cache rejection and shared-clock
aggregation without requiring any decode interval.

The V7 sequential 512-row run is the initial prefill baseline.
Its outer driver was intentionally terminated before cached replay; the cold
benchmark has completed and the native server has been stopped. No additional decode campaign is
planned. Subsequent first experiments use the existing kernels with larger
admitted bands, potentially without loading the unused MTP drafter. This is a
configuration experiment, not removal of MTP support. Wider sequential bands
measure available kernel throughput; they do not by themselves fix the current
whole-prompt scheduling limitation. A structured multi-stream prefill path must
retain separate sequence state, causal masks, journals and request ownership.

Send `~/notify-matthew.sh` only after the complete 1,600 TPS goal is verified.

## Completed initial baseline

V7 completed all four fresh 131,072-token prompts with **275.904 aggregate
prefill TPS**, using a shared 1,900.255-second request-to-last-first-token
window. The target needs **5.799× more throughput**. No prompt tokens came
from cache; all7,680 compact baseline groups remained resident, with zero
demand waits and process swap. Configuration was401,408 capacity, four slots,
512-row chunks, MTP loaded, balanced power mode. The server was stopped after
the cold run; the scheduled cached-decode phase was intentionally skipped when
the user changed the goal. See [baseline receipt](evidence/four-stream-prefill/sequential512-baseline.json).
## Bounded diagnostic decision: use actual16K×4, not seeded decode

A source feasibility pass found no public seed/resume API for the actual
AdaptivePrefillStager. `begin` always resets its private state, acquires the
stager permit, allocates a fresh contiguous cache, sets position0, copies the
full prefix tokens, and starts its first band. Its cache is exposed only after
a checkpoint/completion. The paged synthetic-decode seed is a different cache
and lifetime domain. Changing just position/counters would not establish shared
index-selection, partial compressor, raw chronology, Engram token history,
feature endpoints or journal provenance. A200-line benchmark using that
shortcut would not profile the actual stager. No such benchmark was added.

Choose the existing actual short control instead, after the V7 baseline and
explicit GPU release. Keep the serving config at401408×4 and admitted512bands.
Use a fresh request/cache domain, or require the harness to reject any restored
prefix. Once normal readiness/full-baseline admission passes, invoke:

```
python3 tools/benchmark_concurrent.py --url http://127.0.0.1:8142 \
  --streams 4 --context-tokens 16384 --output-tokens 1 --prefill-only \
  --workload diverse --deadline 900 --output /tmp/ds41-prefill16k4-profile/client
```

This performs65536 actual fresh prompt tokens and includes the real
stager ownership, per-layer journals, Engram reader, dependency cone and final
first-token path. It does not establish128K history performance or1600TPS.
Use the matching unprofiled16K control to quantify instrumentation overhead.

Wrap the same maintained immutable server command/environment in the existing
SDK, keeping the runtime library snapshot first in LD_LIBRARY_PATH. Example
SDK prefix (application command and lifetime remain owned by the normal
launcher):

```
/usr/bin/python3 /home/llm-server/.cache/ds41-sdk-attach-7.14/bin/rocprofv3 \
  --rocm-root /home/llm-server/.cache/ds41-sdk-attach-7.14 \
  --kernel-trace --hip-trace --disable-signal-handlers true \
  --output-format csv --output-directory /tmp/ds41-prefill16k4-profile/sdk \
  --output-file prefill16k4 -- <same-immutable-server-command>
```

Set `LUCE_DS4_ROCTX=0` and `LUCE_DS41_PROFILE_DECODE_ONLY=0`; derive the other
environment values with `ServerConfig.environment(...,profile=False)` or the
validated frozen recipe. Do not use the launcher's `--profile`. Do not pass SDK
`--selected-regions true`: the existing application's selected-region calls
cover only decode beginning at>=65536, so a16K prefill would produce no selected
trace. Trace startup as well, then clip offline to the harness's monotonic
first-request→last-first-token interval. Retain full trace/manifest for audit.
Terminate only the diagnostic server through its owning launcher after clients
finish; hold the existing exclusive GPU lease over its full lifetime.

The reason to disable application ROCTX is concrete:
deepseek4_roctx.cpp configured_callbacks installs ggml CUDA per-node callbacks;
ggml-cuda.cu:8348 treats those installed callbacks as replay-ineligible. SDK
kernel/HIP tracing alone does not install those callbacks. SDK tracing can still
perturb timing, so neither profiled throughput nor callback-free configuration
proves replay occurred; preserve actual replay counters before/after.

Without per-node markers, classify kernels by their source names: bulk routed
FFN, dense BLAS/MMQ and dequantization, D512 attention, index-score and top-k,
HC/norm/copy. Use GPU interval union rather than sums of API/kernel durations
for utilization, and group host gaps/allocations separately. Dense-vs-Engram
projection attribution is less exact without op metadata and must be labeled
accordingly. Existing StepTelemetry is an optional later bounded diagnostic,
not part of this first no-source-change control.

For history scaling after the control, either profile a real long fresh run or
add a separately reviewed authenticated stager history import API. The short
control cannot distinguish128K scorer cost. Likewise2048bands require a complete
physical metadata proof; changing config.chunk while admitted ceiling remains
512 does not cause the stager to execute2048rows.

## Actual 2048-row physical admission result

The frozen AR2048 build at `4ede180` passed payload-free startup sizing but
failed physical readmission after materializing the full resident baseline.
The server never became ready, and no prefill request ran. Its startup sample
reported 182.622 GiB available versus 181.344 GiB required; that preliminary
margin is not proof of the later physical fit. The original final error did
not report the sampled available bytes or baseline readiness. A follow-up
diagnostic records those components without changing admission policy.
See [rejection receipt](evidence/four-stream-prefill/ar-2048-runtime-rejection.json).

Do not report a throughput result for this configuration. Next actual profiling
uses the smaller admitted 512-row path; the proposed cohort separately batches
FFN while retaining smaller per-stream attention arenas.


## Synchronized cohort qualification, November 4

The coordinator is implemented, rather than merely proposed. It holds one
exclusive staging generation, keeps four histories separate, and joins their
FFN inputs for shared weight processing. The ordinary serial fallback retains
its 512-row full-history admission. Dedicated cohort widths are 512, 1024,
and 2048 rows per member; they are separately sized and physically readmitted.

Actual GPU tests passed against independent serial execution for the 512-row
compact, mixed native/compact, asynchronous Engram, and causal/KV-only paths.
The 2048-row mixed test also passed, including cancellation and generation
retirement. These are small synthetic model correctness tests, not quality or
full-model throughput claims. See [coordinator receipts](evidence/prefill-cohort-coordinator/receipt.json).

The [2048 metadata proof](evidence/four-stream-prefill/cohort-owner-2048-proof.log)
passed all 8,211 allocation graphs, covering uniform widths 6–2048 and one to
four surviving members. Its execution floor is 14,853,398,528 bytes; with the
unchanged 5,235,064,832-byte fixed allocation, the bank is 20,088,463,360 bytes.
Including the 8 GiB host guard requires 28,678,397,952 bytes after resident
weights. This is a metadata bound, **not evidence of physical baseline fit**;
the full server must still pass readmission with current available memory.

The last full four-by-128K result remains 275.904 aggregate TPS. Neither the
component FFN gains nor the coordinator tests establish the 1,600 TPS goal.
The next server run uses a frozen runtime without profiler overhead, followed
by a fresh long-context measurement only after the short run is sound.
