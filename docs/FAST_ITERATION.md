# Fast performance iteration

Use synthetic component tests as the normal optimization loop. Do not load the
full checkpoint or prefill64K tokens just to benchmark an operator at64K context.
Compilation/tuning, input preparation, warm GPU timing and end-to-end serving are
separate measurements. Preserve each comparison's precision, geometry and kernel
inputs. Prefer existing kernels/compilers over writing replacements from scratch.

## Random64K KV and late prefill

From the repository root:

```sh
scripts/bench-kernels-64k.sh
# Decode only:
scripts/bench-kernels-64k.sh --queries 1 --repeats 3 --report records/synthetic-decode-64k.json
# A1K-token chunk after an existing64K prefix:
scripts/bench-kernels-64k.sh --queries 1024 --report records/synthetic-late-prefill-64k.json
```

This generates resident BF16 random KV/index state and query tensors, then runs
one sparse-attention operator and one fused index-score/top-k path. It loads no
checkpoint and does not execute the first64K tokens. Geometry is64attention heads
of512,32index heads of128,128raw-window entries plus512selected compressed keys.
The late chunk's key indices are causal. A few query rows are checked against
reference equations instead of executing/timing a long eager reference.

Report `records/synthetic-context-64k.json` separates preparation, first-call/JIT,
warm GPU latency and wall latency. Its query rates are **component rates**, not
model TPS. Random inputs do not establish model quality, expert locality, disk
behavior, memory pressure from resident weights, full-layer cost or serving speed.
Use captured real tensors for a second numerical check of a promising candidate.

The first successful run used roughly118–207MiB of live Torch allocation across
cases and generated its inputs in14–166ms per case. Warm wall times:

| Queries | Attention ms | Index score + top-k ms |
| ---: | ---: | ---: |
|1|0.142|0.711|
|128|3.427|8.649|
|1024|26.161|73.272|

Attention sampled-reference NMSE was≤2.98e-9; the sampled index selections matched.
Each case used3warm measurements. First calls/JIT are outside these medians.

## Other fast checks

- `experiments/check_routed_ffn.py --small-batches`: synthetic native/FP2S/mixed
  experts at real dimensions and2/5query rows; no model load. Keep historical
  prefill results separate from the small-batch result file.
- `experiments/check_hc_parallel.py`: compare F32 projection candidates on saved
  tensors; no model load. Nonordered candidates still require model validation.
- `experiments/check_hc_split.py`: exact tested HC coefficient outputs and timing
  on random/saved tensors, including65536rows.
- `experiments/check_index_topk.py`: compiled stable selector, including64K keys.
- `experiments/check_fused_indexer_score.py`: fused score equations and selection
  at actual32-head/64K-key geometry.

Run GPU tests serially through the suite lock and native launcher (GDB default).
Normal warm microbenchmarks should take seconds. Allow compilation/autotuning
longer when needed; increase `DS41_KERNEL_TIMEOUT` explicitly for such a job.
Do not repeat a full model run for every small tuning choice. Use small actual
expert/cache tests for lifetime correctness, and short model comparisons only
when arithmetic/scheduling changes require them. Run full64K acceptance after
component and numerical evidence supports a substantial improvement. It must
still measure actual prefill and decode, including loading/dispatch effects;
synthetic rates cannot replace the final500/10TPS targets.

## Representative expert and dense probes

`experiments/benchmark_synthetic_moe.py` uses32random experts and5462tokens/top6,
about1024routes per expert as in64K/top6/384experts. It generates packed weights
on the GPU in~0.32s and keeps only~354MB ofFP2S weights. The complete FFN region
measured145ms (~15.98BF16TFLOP/s counting multiply/add separately). Tile64was
slower than128, so the default stays128. Both tiles produce identical tested
BF16 outputs. This approximates route occupancy, not the entire model's memory
working set or NVMe behavior. The rate is GPU BF16 FLOP/s, not combined GPU/NPU
marketing TOPS.

`experiments/benchmark_synthetic_dense.py` compares native FP8 projection kernels
with losslessly expanded BF16 compute weights and existing native/vendor/Inductor
operators, one matrix at a time. Its projection-only timings exclude input QAT;
use `experiments/check_grouped_decode.py` for the complete grouped adapter,
including QAT and dispatch. The latter tests random official-format weights and
1/5/16rows, with exact source fallback for prefill/disabled/overflow cases.
`experiments/check_grouped_decode_real.py` loads just one real matrix (~32MB)
and uses captured attention-shaped activations for a second operator check. It
reconstructs neither the full model nor the original positional projection input.

The grouped adapter can time native, vendor batched matmul and Inductor itself,
reuse the selected mode per geometry, and retain native execution unless there
is at least15% improvement. First-call compilation/tuning is excluded from warm
measurements. Operator NMSE checks during tuning are not model-quality approval.
The manual serving opt-in is `--grouped-decode-cache-mib 3072` plus `--grouped-decode-mode autotune`; default cache size is zero. Official
FP8 weights remain authoritative; validated BF16 compute copies occupy the bounded
cache. Pressure and missing-telemetry handling reclaim it and stop new admissions.

## Combined attention/output probe

`experiments/check_attention_output_chain.py` connects fused index scores, stable
top-k, sparse attention, the grouped output adapter and the final FP8 output
projection using random resident64K KV. Run it with the same suite lock and native
launcher as other GPU probes. It loads no checkpoint. The first run caught and
fixed a missing group-flatten operation in the new harness before timing.

`records/attention-output-chain.json` records interleaved warm comparisons:

| Query rows | Original chain ms | Autotuned chain ms | Speedup |
| ---: | ---: | ---: | ---: |
|1|3.061|2.214|1.38x|
|5|7.697|4.830|1.59x|

Final BF16 outputs matched exactly for these random inputs. Autotuning first
calls took0.16/0.12seconds with existing compiler caches. These are warm wall
medians, not full-model TPS or model-quality approval. The probe excludes query
projections, RoPE, cache writes, HC, experts and disk behavior. It batches the
attention queries; the current multi-token runtime updates/attends ring-cache
entries in sequence, so this is a connected-operator probe rather than a complete
production attention-block benchmark. Individual grouped-projection checks
remain necessary because the final projection's activation quantization can
hide small intermediate differences.

## Dense decode candidate admission

`experiments/check_dense_decode_candidates.py` reuses the grouped adapter with
one group to test whole FP8 dense projections, including activation QAT and
dispatch. It now exercises `NativeLinear`'s production adapter without loading
the model. Native fallbacks remain available for each geometry. The earlier
direct-adapter screen (before production binding) measured:

| Projection |1row decision/speedup|5row decision/speedup|
| --- | --- | --- |
|wq_a1280x5120|native|compiled2.20x|
|wq_b32768x1280|native|vendor BMM4.06x|
|wkv512x5120|native|native|
|wo_b5120x8192|compiled1.33x|vendor BMM3.25x|

The first probe exposed a GPU-only tuning mistake: a selected single-row wq_a
kernel delivered no warm wall gain. Tuning now measures candidate validation,
cache lookup, QAT and dispatch, records wall and GPU medians, and requires at
least15% gain in both. It retains native for that geometry. Provisional tuning
decisions are removed even on exceptions and probe calls do not count as served
traffic. Fallback dispatch still has small overhead; this experiment does not
justify enabling the adapter universally. Tuning now averages three calls per
timed burst to reduce single-call scheduling noise. Data from the current
production-dispatch probe is in `records/dense-decode-candidates.json`; do not
treat the historical table as a guarantee of its selected geometry modes.

Manual serving opt-in: add `--dense-decode` to a launch with
`--grouped-decode-cache-mib 3072 --grouped-decode-mode autotune`. This binds only
FP8 `wq_a`, `wq_b`, and `wo_b` modules, including matching MTP projections. It
shares the grouped cache's one budget, LRU, admission and pressure reclamation;
it does not allocate a second weight budget. The default remains disabled.
Long prefill rows fall back to the existing path (including its optional vendor
cache). Small dense candidates still preserve native FP8 QAT and use only
losslessly validated BF16 weight copies. Prefill and pressure fallbacks are
checked exactly in the probe. CPU tests cover selective bindings/detach and
fingerprint changes. Model numerical/quality and full64K performance approval
remain pending. A small budget may churn derived matrices across40layers;
cache hit/build/eviction and pressure statistics must accompany model results.

## Graph replay screen: working, small gain on this chain

Run `experiments/check_attention_output_chain.py --graph-native --report
records/attention-output-chain-graph.json` under the suite lock/native launcher.
The stream-owned score/derived-cache objects are created, used and closed on
one nondefault stream; capture does not bypass their ownership checks. The
initial harness run caught a teardown on the wrong stream, which was corrected
before the final successful run. Success is recorded after cache cleanup.

Graph replay of the unchanged native chain measured3.107to3.001ms at1row
(1.035x), and7.507to7.226ms at5rows (1.039x). Graph output is cloned into
independent storage and that copy is included in timing. Original inputs and
changed query/index inputs both match eager execution exactly. Capture itself
took~2ms with warm compiler caches. The grouped compute adapter measured
1.40x/1.57x in the same run, a more useful gain.

This is a negative prioritization result: do not add native-chain graph replay
to production merely because capture works. It removes little of this chain's
cost. It does not test graphing the adapter, expert loading, changing logical
positions, ring writes, variable context, concurrent requests or the whole model.
The full-model decode trace available for inspection predates HC split/index
fusions; its thousands of eager HC sum/div launches are not evidence of today's
launch count. A larger combined-block test should use the current fused paths
before choosing the next host-overhead target.

## Production attention block and selected KV gathering

`experiments/check_synthetic_attention_block.py --profile` creates one released-
dimension ratio1 KV/index-source attention block with random native weights and
random resident64K caches. It includes query/output projections, normalization,
RoPE, compressor/index updates and sequential ring updates for continued chunks.
Only mutable ring/tail rows are restored between samples. No checkpoint tensor
is loaded and no initial64K prefill is run. Preparation took1.26seconds and live
allocation before derived-cache tuning was~228MiB. HC, experts, candidate-block
filtering, other layers and model quality are outside this test.

The final warm wall medians (`records/synthetic-attention-block.json`):

|Query rows|Native projections / full KV copy ms|Grouped+dense adapters ms|Adapters + selected KV ms|
|---:|---:|---:|---:|
|1|6.163|5.016|4.265|
|5|24.690|18.947|16.856|

The combined changes give1.45x/1.46x over native here. Selected gathering alone
gives1.18x/1.12x over the adapters in this run; earlier screens varied with clocks
and host scheduling. All tested mutable cache values remain exact. The gather
variant's complete output is bit-identical to the adapter-only output. That is
separate from the adapter's nonzero5row NMSE versus the original projection.
These are block latencies, never model TPS or quality approval.

The bottleneck found was concatenating128window rows with the entire64K compressed
bank for every decoded token, only to use640rows in attention. `GatheredKVAttention`
uses existing Inductor advanced indexing to gather those selected rows from the
two banks, remaps local IDs and calls the unchanged sparse-attention kernel.
No new GPU kernel was handwritten. Its conservative temporary budget is32MiB;
more than16query rows, an empty compressed bank or insufficient configured
workspace use the original concatenated path. Initial chunked prefill keeps one
combined bank shared by all query tiles; it must not recopy the prefix per tile.

Manual serving opt-in: `--selected-kv --fused-sparse-attention`, alongside the
desired existing model/adapter options. Default is off. The runtime reports its
calls/fallbacks/workspace and includes its implementation/configuration identity
in calibration fingerprints. No autostart was added.

`experiments/check_selected_kv.py` checks exact outputs with multiple batches,
noncontiguous queries/banks/IDs, masked IDs, a partial64-key tile, changed inputs,
empty compressed KV and workspace fallback; source banks remain unchanged.
CPU dispatch tests additionally guard one-bank reuse across initial-prefill tiles.
The final block profiles are `records/synthetic-attention-block-{1,5}-trace.json.gz`.
They contain214/965GPU kernels. The five-row trace's largest single kernel family
is now index scoring (~2.49ms across5calls), with no full-prefix KV-copy kernel.
This suggests batching the independent late-query index projections/scoring as a
next candidate, while retaining causal masks, ring ordering and state rollback.
Full-model acceptance, pressure/concurrency stress and final500/10TPS remain open.

## Batch late-chunk index work

`--batched-chunk-index` is an opt-in serving setting requiring
`--fused-index-scores --stable-index-ties` and their bounded index workspace.
It batches independent ratio1 compressor/key/query projections and causal score
selection for2..16rows after an established prefix. Window writes and attention
still execute in position order. It publishes each row's selected IDs and
candidate mask into the existing chunk states; each mask retains that position's
logical width. Ratio2, short prefixes, missing/shared-cache mismatches and
unqualified index-projection adapters retain the original path. Single-token
decode does not enter this path. Initial prefill is unchanged.

The final full-sized random block probe at64K measured:

|5query rows|Warm wall ms|
|---|---:|
|Original native block|25.100|
|Grouped/dense adapters + selected KV|14.916|
|Those changes + batched index|6.636|

That is2.25x from the new batching and3.78x versus the original block in this
run. Outputs are bit-identical to the selected-KV variant and all tested cache
values remain exact. The new trace has282GPU kernels, versus965in the preceding
selected-KV block profile. Index scoring is one~0.54ms kernel rather than five
separate calls. Profiles are diagnostic runs; their summed GPU times are not
the warm wall timings or model TPS. Source files and results:
`experiments/check_synthetic_attention_block.py`,
`records/synthetic-attention-chunk-index.{json,log}` and its compressed traces.

`experiments/check_chunk_index_candidates.py` additionally checks actual-sized
random candidate-source and candidate-consuming indexers at64K/5rows. Selected
IDs, causal bounds, appended key/KV values and per-position candidate masks
match sequential execution exactly. CPU tests cover failure restoration of
shared state, successful publication, cache-alias admission and projection
fallback. Runtime counters and calibration fingerprints record this mode.

The dense-cache binding was also restricted to the tested main/draft attention
projections: indexer `wq_b` is excluded. The earlier name-based binding could
include it even though the dense probe had not qualified it. Keeping native
index projections avoids introducing a second rounding change into batching;
an explicitly attached index-projection adapter makes batching fall back.
The exclusion is covered by the selective-binding regression test.

These checks do not establish full-model quality, accepted MTP-token rate,
checkpoint/rollback integration, pressure/concurrency behavior or500/10model TPS.
The large gain warrants the next short integrated correctness gate before a
final64K acceptance run; it does not warrant converting block rates into model TPS.

## Fast target/MTP transaction integration

`experiments/check_chunk_mtp_transactions.py` uses the official small Transformer
with random resident native-format weights and actual `TargetRuntime` forward,
draft, transaction, context-switch and greedy-verification methods. The fixture
is in `experiments/small_mtp_fixture.py`. It bypasses the released-weight loader
and streamed expert pool; no checkpoint tensors are read. Shapes are three128dim
target layers, one draft layer, a24token prefix, candidate-source/consumer
indexers and a third layer that reuses their state. This is control integration,
not released-model quality, constructor/shutdown qualification or throughput.

`records/chunk-mtp-transactions.json` records successful exact comparisons for:

- Five-position chunk versus sequential logits, target features and all mutable
  target/draft cache bytes; draft computation is replayed after rollback.
- Constructed all-match, first/third rejection, two-token output limit and first
  EOS cases through both actual greedy verifiers. Constructed proposals control
  branch coverage; five accepted proposals is not a trained acceptance rate.
- An error injected after consumer index writes, requiring complete target/draft
  restoration, request failure recovery, transaction cleanup and chunk-state unwind.
- Two interleaved request contexts, using an actual random-model draft on the
  second request; inactive cache bytes stay untouched and the second request's
  result matches its sequential verification reference.

The probe takes roughly4–5seconds, with32KiB of mutable state per context, and
ends with no outstanding checkpoints/transactions. Both batched source and
consumer paths execute. This supplies a quick regression before a larger gate.
The next released-weight integration probe can also start from synthetic resident
KV past a512token prefix instead of performing an initial prefill: it can check
actual projection/expert/MTP loading and rollback while clearly excluding text
quality and full-prefill TPS. A full real-prompt64K gate remains necessary later.

## Released-weight synthetic-state gate and Engram rounding fix

`experiments/check_released_chunk_synthetic_kv.py` loads released native dense
weights, streams only the main experts used by five test positions, and loads
all three real MTP stages. It seeds512synthetic KV/ngram positions and a random
draft-feature tail instead of executing initial prefill. Inference is bounded
to240seconds by default (maximum600); model loading is reported separately.
No compact experts, dense adapters or grouped expert WMMA are used in this gate.
The default report is `records/released-chunk-synthetic-kv.json`.

This caught a real integration defect missed by the small model. Both the new
batched-index path and the original chunk path diverged first in layer1Engram:
five BF16 output values differed from token-by-token execution (NMSE2.32e-13).
Those tiny differences crossed later quantization boundaries; final logit NMSE
was0.185and decisions changed. This was not a new-index-kernel discrepancy.
The failed run and per-operator diagnostic are preserved as
`records/released-chunk-synthetic-kv-first-failure.*` and
`records/released-chunk-synthetic-kv-diagnostic.*`.

Verification chunks now execute Engram per token, alongside the existing
per-token HC mixes in `attention_chunk`. Hash computation remains causal and
initial prefill keeps its existing execution. The method override is restored
on success/error; no persistent class patch or extra model copy is introduced.
Index batching and selected-KV gathering remain enabled. The chunk-control
version/source identity is included in runtime stats and calibration fingerprints.

The fixed released-weight gate passes with exact logits, decisions, features,
all target/draft cache bytes and MTP draft replay after rollback. Both new and
original index paths have no nonexact captured operators in the diagnostic;
see `records/released-chunk-synthetic-kv-engram-fixed.*`. The final uninstrumented
run also passes, exercises five batched indexers, and closes cleanly. It loaded
in12.4seconds; the reference included cold expert loads, whereas the chunk had
zero new expert loads. Its2.34second five-position latency is a synthetic-state
diagnostic, not accepted-token TPS or a fair speedup over that cold reference.

For the next fast regression, `experiments/check_engram_row_control.py` isolates
the actual Engram F32 gate equations with identity embed/projection and random
projected KV. It loads no weights, reproduces27nonexact BF16 values across eight
unwrapped cases, and confirms exact sequential outputs with the chunk wrapper,
including token masks. CPU tests also cover row dispatch and exception cleanup;
the small MTP transaction/context probe is rerun after the fix.

This establishes bounded released-weight state/numerical integration at a
synthetic512prefix. It does not establish text quality, learned MTP acceptance,
64K latency/full prefill TPS, concurrent serving performance or qualification of
the faster grouped expert/dense adapters. Those gates remain open.

## Routed-expert consistency and warm profiles

The released-weight synthetic512probe now supports `--warm-reference`,
`--routed-wmma --routed-small-batches`, `--routed-decode {gemv,wmma}` and
`--profile`. Warm timings include target execution and draft seeding, exclude
checkpoint rollback outside the region, and report expert loads. Three warm
chunk samples separate first-call compilation/setup from steady execution.
Profiles are collected afterwards, outside benchmark timing.

The mixed GEMV-single-token / WMMA-chunk profile failed: sequential replay was
stable, but chunk decisions/features/caches differed, with logit NMSE~0.995.
Its chunk also loaded327new experts after divergence, so its timing is not a
valid performance comparison. Evidence: `records/released-chunk-synthetic-kv-routed.*`.
Keeping WMMA for both single-token and chunk execution passed exact logits,
features, caches and draft rollback in this workload. No weight format changed.

Final warm results for the uniform WMMA profile, at a synthetic512prefix:

|Region|Wall seconds|New expert loads|
|---|---:|---:|
|Five sequential positions + draft seeding|1.797|0|
|Five-position chunk + draft seeding, median of3|1.041|0|

This is1.73x within the same execution profile. It is not a comparison with a
warmed legacy scalar profile, a64K measurement or accepted-output TPS. Chunk
samples were1.041/1.026/1.043seconds; the first invocation took longer. Numerical
and timing data are in `records/released-chunk-synthetic-kv-wmma-warm.json`.

Manual serving selection: add `--routed-wmma --routed-small-batches
--routed-decode wmma`. Python API: `enable_routed_wmma(decode=False,
small_batches=True)`. The existing default GEMV option remains available for
non-batched execution. The CLI and batched verifier reject the demonstrated
mixed GEMV/WMMA MTP combination before starting work; the sequential verifier
continues to support GEMV. Runtime/calibration identities include the selected
routed mode and loaded kernel-library hashes. All modes remain experimental.

The warm one/five-position Perfetto traces have custom projection scopes such
as `native.fp8.M5.N32768.K1280` and capture Torch input shapes. Recorded native
matrix geometries accompany the summaries. Kernel totals are derived from
Chrome events with `cat=kernel`; ROCm GPU user-annotation ranges also appear as
CUDA profiler events and must be excluded to avoid double-counting. The initial
summary was corrected directly from the preserved raw traces.

|Positions|Actual kernels|Summed kernel ms|Routed FP4 WMMA ms|Dense FP8 vector/tiled ms|
|---:|---:|---:|---:|---:|
|1|8617|269.61|72.11|114.05|
|5|15977|863.91|270.01|377.18|

These diagnostic kernel sums exclude host time and are not hardware TOPS.
The traces are `records/released-chunk-synthetic-kv-wmma-warm-{1,5}-trace.json.gz`.
Expert projection and dense FP8 kernels are the largest measured GPU costs;
this supports testing existing smaller routed tiles and vendor dense kernels
with small matched-precision probes before another full model run. MTP accepted
rate, quality, pressure-induced fallback, concurrent requests and the500/10TPS
real64K gates remain unqualified.

## Small routed tiles and fixed-shape dense BMM

The existing routed tile64was tested with random native FP4 experts at1/5tokens,
without loading a checkpoint (`records/synthetic-moe-native-small{1,5}.*`).
It was~8%slower at1token and~13%faster at5tokens, with exact outputs. That is
not a large enough overall gain to change the128default or warrant another
full-model run for this choice. The synthetic MoE harness now accepts small
token counts; these are explicitly separate from its1024routes/expert prefill case.

`GroupedDecode` now accepts optional `compute_rows` for an experimental fixed
vendor-BMM shape. It requires BMM and `max_rows<=compute_rows<=16`; the default
remains zero/variable shape. Padding1..5logical rows to the same5-row physical
matrix keeps the vendor algorithm/geometry fixed. Original FP8 weights and native
FP8 activation QAT are preserved; validated BF16 copies change accumulation
order versus native projections, not stored weight values.

`experiments/check_fixed_dense_batch.py` tests complete adapter costs and all
prefixes1..5of a common input. The tested prefixes are bit-identical to the
corresponding5-row result. Native-projection NMSE remains below1e-6; prefill and
pressure-disable fallback are exact. Warm component speedups:

|Projection|1row|5rows|
|---|---:|---:|
|Grouped wo_a|0.80x|3.30x|
|wq_b|0.69x|3.97x|
|wo_b|0.85x|3.23x|
|Shared gate/up shape|0.60x|2.00x|
|Shared down shape|0.65x|2.33x|

Padding trades single-token speed for chunk reuse/consistency. The large5-row
gains justified a released-weight check, rather than more small-tile tuning.
`check_released_chunk_synthetic_kv.py --fixed-dense` binds this candidate before
any execution, for attention wo_a/wq_b/wo_b and shared-expert w1/w3/w2, including
MTP. It excludes indexers and wq_a. This is a **probe-only binding**, not a new
ordinary serving profile. It uses a16GiB derived-cache budget.

`records/released-chunk-fixed-dense.json` passes exact sequential/chunk logits,
features, cache bytes and draft rollback on the released-weight synthetic512
workload. It used12.24GiB of lossless BF16 compute copies (258matrices), with
no evictions, rejections or warm expert loads. Five sequential positions plus
draft seeding took1.904seconds; the chunk median was0.807seconds across
0.817/0.807/0.807samples, a2.36x within-profile improvement. Single-token steps
were slightly slower than the preceding uniform-WMMA profile. The earlier
1.041second chunk measurement was a separate execution profile/run; proposals
and routing were not frozen across those reports, so it is not a strict paired
causal comparison. Future probe runs now record input token IDs for this purpose.

No accepted-output TPS, full64K rate or broad model quality is established here.
Before exposing this profile in serving, pressure/admission/fallback must preserve
verification math consistently; this fixed-budget test does not prove that.
The additional12.24GiB also competes with expert precision/residency, so it is a
tradeoff rather than a universally preferable configuration. Existing default
grouped decode regression checks pass after the optional fixed-shape extension.

### 2026-10-19: bounded screens and reusable failure inputs

Iteration order is now: random resident operator screen; captured real operator
replay where random data misses an issue; small actual-Transformer transaction
regression; short synthetic resident-64K integration; full prompt only after a
material, numerically qualified improvement. Do not repeatedly load the model to
investigate one operator. Setup, compilation and inference times are distinct.

The fixed-dense synthetic-64K case passed exact logits/features/cache/MTP replay,
with a warm five-position chunk median of 0.819s and zero warm expert loads.
This is synthetic past state, not 64K prefill or accepted decoding throughput.
A new isolated RNG reset and frozen teacher-forced inputs exposed a different
case that fails uniform-WMMA sequential/chunk equivalence. Both index paths fail;
the first captured output difference is layer 11 FFN RMSNorm (four BF16 values),
then downstream errors amplify. Earlier passing cases do not broadly qualify
this execution profile. Preserve the failed reports; do not relax the gate.

A 32-case random RMSNorm screen takes 0.29s GPU-inclusive body time, excluding
Python/GDB startup, but did not reproduce the real mismatch. Diagnosis now saves
the first divergent FFN norm's sequential/chunk inputs, outputs, weight and eps
as a small `.norm.pt` artifact, enabling checkpoint-free replay with:

```
scripts/native-python.sh experiments/check_rmsnorm_batch.py --capture PATH.norm.pt --report records/norm-replay.json
```

This capture capability is implemented and syntax checked; no capture artifact
has yet been generated by another released-model run. The mismatch is unresolved.
The fixed-dense screen additionally checks each individual token at physical row
zero against its corresponding batch row, rather than only comparing prefixes.
All five projection geometries pass that stronger random-data check.

A bounded five-token native-FP4 MoE screen measured existing repeated fused GEMV
at 6.70ms wall versus WMMA-128 8.83ms and WMMA-64 8.14ms; NMSE 6.19e-9.
Routing sort and descriptors were precomputed and excluded, as was the shared
expert matmul for all candidates. This supports investigating a bulk GEMV path;
it does not establish a runtime speedup or exact MTP equivalence. No new bulk
kernel or serving default was introduced.

### Captured RMSNorm rounding fix

The next instrumented run saved `records/released-wmma-norm-capture.norm.pt`
(214 KiB). Checkpoint-free replay confirms identical norm inputs, reproduces both
recorded outputs exactly, and reproduces four BF16 differences between sequential
and batched source RMSNorm. The capture resolves the previously unproven root
cause: this is the norm itself, not a hidden input difference from HC mixing.
Random screens alone missed it. Replay plus the random screen takes 0.30s.

`attention_chunk` now applies source RMSNorm per token during target verification,
as it already does for HC mixes and Engram. It restores the source method after
normal exit/errors; ordinary prefill and single-token execution stay outside this
scope. The chunk-control identity is version 3 and includes the source hash.
Four CPU context tests pass, including norm row shapes and exception cleanup.
The isolated captured case passes exact output comparison with row control.

The formerly failing released-weight synthetic64K case now passes exact logits,
token decisions, features, every target/draft cache byte and MTP draft replay,
with no first differing diagnostic operator. This remains a bounded synthetic
past integration test, not actual64K prefill, accepted-output TPS or broad quality.
Evidence: `records/released-wmma-rms-fixed-64k.{json,log}`. Diagnosis now omits the
redundant old-index rerun unless `--diagnose-original-index` is explicit.

### Uniform fused GEMV for verification chunks

The selected-expert fused GEMV now has a route-major multi-token entry point.
The existing kernel arithmetic, packed decoding and projection fold are reused;
only the input stride differs. Quantized token inputs are expanded to their
routes. No new quantization, projection algorithm or automatic kernel tuning is
introduced. Original single-token ABI remains supported. Small-batch selection
is explicit through `enable_routed_wmma(small_batches=True, small_gemv=True)`;
normal serving CLI/defaults are unchanged.

The cache acquires one immutable lease per unique selected expert, repeats only
bounded pointer registrations in token-major/ascending-expert route order,
and retains the same shared completion event through all GPU uses. Mixed FP2/FP4
masks must cover every route exactly once. The batched greedy verifier admits
this uniform GEMV path only through16positions; the old mismatched single-token
GEMV/chunk-WMMA combination remains rejected. This is not pressure/fallback or
broad quality qualification.

Random full-geometry native-FP4 five-token screen:
WMMA128 9.00ms, WMMA64 7.86ms, sequential fused GEMV 6.58ms,
batched fused GEMV 6.33ms wall. Batched GEMV exactly matches sequential GEMV;
GEMV versus WMMA NMSE is6.19e-9, not exact. Sorting/descriptors are precomputed
and shared matmul is excluded in this component screen. The4% gain over repeated
GEMV is not the main reason for this path: consistent chunk GEMV allows replacing
the slower WMMA path without mixing arithmetic between verification and replay.

Twenty-four bounded random cases cover FP4, FP2, mixed precision, repeated
experts,1/2/5/16tokens, clamp on/off, missing coverage, wrong route counts and
native stride rejection. The test body takes~4s with no model initialization.
Five CPU verifier-admission checks and five runtime selection checks pass.
Evidence: `records/routed-gemv-rows.{json,log}` and
`records/synthetic-moe-batched-gemv-fp4.{json,log}`.

Both native-weight synthetic64K integration profiles pass exact logits,
decisions, features, target/draft cache bytes and draft replay:
`records/released-uniform-gemv-64k.json` and
`records/released-uniform-gemv-fixed-dense-64k.json`. The second profile's warm
five-position chunk median is0.7683s (0.7698/0.7683/0.7664), versus1.6253s warm
sequential execution, with zero warm expert loads. It uses the same probe-only
12.24GiB derived BF16 cache. This is evaluated target positions plus draft seeding,
not learned accepted-token TPS, initial64K prefill or full acceptance. Profiles
have different expert accumulation math; do not claim cross-profile model quality
from within-profile replay. The input tokens and initial-state hashes are frozen.

### Packed FP4 decoding for larger prefills

A separate native-FP4 occupancy screen uses32resident random experts and5462
input tokens/top6, approximately1024routes per expert. Original128-route FFN
costs202ms wall (~11.5 effective BF16 TFLOP/s). A256-route variant reduces weight
reload/decode repetitions and costs175–176ms, but does not remain the best choice
with the new decoder. No full-model TPS is inferred by multiplying this result.

The optional `pair` decoder reuses the existing FP2 `amdgcn_perm` lookup technique
for FP4. It builds eight scaled BF16 magnitudes once per32-value block, selects
two values per packed byte, and applies signs. Original scalar handling remains
for the exceptional NaN scale. This preserves codes, scales, signed zeros,
rounding and storage; it introduces no quantization or persistent weight copy.
The original scalar decoder remains available through an independent native
entry point. ABI and serving defaults remain unchanged.

Exhaustive GPU checking covers all65536byte/scale combinations bit for bit against
the original decoder, plus61440cases against the independent existing FP4/BF16
expansion kernel. Its body takes0.234s. Forty-eight small routed FFN cases cover
FP4/FP2/mixed formats,1/5/129/513tokens, inactive experts, route tails and both128/
256tiles. Outputs match the old128/scalar path exactly; body time3.43s.
Evidence: `records/fp4-pair-decode.{json,log}` and
`records/wmma-layout-variants.{json,log}`.

On the same random full-sized prefill input:

| Decoder | Route tile | Warm FFN wall ms | Effective BF16 TFLOP/s |
| --- | --- | ---: | ---: |
| scalar | 128 | 201.68 | 11.51 |
| scalar | 256 | 176.41 | 13.16 |
| pair | 128 | 150.27 | 15.44 |
| pair | 256 | 152.06 | 15.26 |

All outputs are exact in this screen. The1.34x faster128/pair candidate keeps the
existing default tile size; choosing a larger tile alone would miss the larger
decoding improvement. FLOPs count the BF16 expert matrix operations only, not
advertised INT4/INT8/NPU TOPS. Timings include routing/activation quantization/
combination, exclude shared matmul, checkpoint IO and model execution. Source
weights are native FP4; this is not an FP2 quality tradeoff. Evidence:
`records/synthetic-moe-native-prefill-pair.{json,log}`. The32-expert pool does not
simulate the full384-expert memory working set or cold NVMe traffic.

Released native weights with the128/pair WMMA path also pass synthetic64K
sequential/chunk exact logits, decisions, features, cache bytes and draft replay.
Warm five-position chunk median is0.9704s versus1.7138s sequential, with no warm
expert loads. This profile has no fixed-dense BF16 copies and is distinct from
the faster0.768s GEMV/fixed-dense candidate. The result checks integration, not
initial prefill throughput or accepted decoding TPS. Artifact:
`records/released-pair-wmma-64k.{json,log}`.

Manual serving now accepts the additional experimental flags
`--routed-fp4-decode pair` (requires `--routed-wmma`) and
`--routed-small-gemv` (requires routed WMMA, small batches and GEMV decode).
Execution/calibration identities record decoder selection. Normal defaults and
autostart behavior are unchanged. Native-environment help/invalid-option checks,
16CPU serving checks, four calibration policy checks and the small actual-model
MTP/context transaction regression pass. CPU-only reference Python lacks the
HTTP dependencies; CLI checks use the existing qualified native environment.

Portable lessons: first capture an actual failing operator when random data does
not reproduce a rounding issue; reuse that small artifact for development. Packed
weight decoding can materially limit a matrix-core GEMM even when weights have
not changed. Test decoding separately and exhaustively, then compare complete
operator timings at realistic expert occupancy. Larger tiles can trade decoding
reuse against register/LDS pressure; a tile winner may change after the decoder
improves. These findings do not establish final adaptive-runtime acceptance.

### Prefill route occupancy and admission reservations

The production grouped expert path splits long prompts at8192rows by default.
At384experts/top6 this gives roughly128routes per expert, rather than the1024
routes/expert in the prior bounded screen. Comparing identical resident32-expert
inputs at matched occupancies (683/2731/5462tokens per call) gives204.67/155.10/
157.24ms for the same5462tokens. Outputs are exact across chunk choices. This
supports explicitly testing the existing32768-row configuration; the full batch
adds little here. It is not a new global prefill rate. Artifact:
`records/synthetic-moe-native-prefill-chunks.{json,log}`.

Larger chunks retain more intermediates. A separate32768-token random resident
screen measured first-call Torch allocation deltas of1,015,813,120bytes for8192
chunks and3,056,613,376bytes for one32768chunk. Both stay below the conservative
planned reservations and match outputs exactly. This screen's32-expert occupancy
is higher than the real384-expert model; it validates tensor memory and chunk
consistency, not full-model performance or total driver physical memory.
Artifact: `records/synthetic-moe-large-chunk-memory.{json,log}`.

`ds41_routed_workspace` estimates the compiled FFN's live phases, route/sort
scratch, shared-expert pointwise work, retained output chunks and vendor scratch.
Request admission reserves the greater of this estimate and the existing generic
workspace reserve before allowing the expert cache to grow. With64Kcontext the
8192configuration estimates1.684GiB (below the existing2GiB), while32768estimates
4.109GiB. Larger workspaces are not permanently reserved during later decode.
Four CPU tests cover admission forwarding, the disabled path, scaling and native
indexing limits; seven pressure-policy tests pass. This is reservation planning,
not an allocator guarantee or complete long-prefill/concurrency pressure proof.
Defaults remain8192; larger batches stay explicit.

The native initial-prefill pilot now accepts the packed decoder and a shorter
inference deadline, plus optional per-module CPU submission and GPU stream-span
measurements. Stream spans include host/IO idle and must not be labeled kernel
busy time. Direct suffix attention calls are outside those module hooks; HC/norm
are also outside the regions. Profiling now sums only Chrome kernel records.
An offline audit of the preserved old decode trace corrects18658/268.468ms to
18457/267.781ms actual kernels; original evidence is preserved. See
`records/decode-profile-aggregation-audit.json`. No old inference was rerun.

The first real native-precision64Kpilot with pair decoding,32768expert chunks,
2048dense/attention tiles and fused control was stopped early via SIGALRM at
126.64seconds. It had submitted layers0..8 and entered layer9, so it clearly did
not justify waiting for a full benchmark. There is no completed TPS result.
The configured180second deadline was not reached; its handler's text is generic,
and the report records the explicit operator cutoff. Cleanup completed normally
under GDB. This is a native-FP4 pilot, not directly comparable to the old external
FP2S result. Evidence: `records/native-initial-65536-pair-large-chunks.{json,log}`.

The interruption stack is in grouped attention output's per-group vendor adapter.
That stack alone does not establish its total fraction. Attention currently
loops8groups and synchronizes activation-scale checks for each chunk; this gives
a concrete bounded operator candidate to compare against one grouped BMM. The
first pilot's module measurements were collected only at successful prefill end,
so they were lost at interruption. The harness now retains completed CPU regions
as it goes; this fixes a diagnostic gap rather than inventing missing attribution.

### Isolated real streamed expert-layer timing

`benchmark_streamed_moe.py` runs one real384-expert native layer on random64K
inputs through the actual cache/upload/registration/FFN path. It loads no model,
KV, attention, router, shared expert or Engram. Pool residency is8GiB and CPU
cache256MiB. The first call includes first-use tracing/cache setup; it is not a
pure storage benchmark. Host phase counters measure submission/waits, not GPU
kernel busy time.

With4workers/window8, the first observed call took7.341s:3.858s acquisition,
0.131s descriptors and3.037s dispatch submission. Process read_bytes increased
by6,432,911,360bytes. Resident replay took1.955s with zero expert loads and zero
disk reads, and outputs match exactly. With the OS page cache warm, a fresh
4-worker pool took4.374s (1.004s acquisition);32workers/window8 took4.179s
(0.807s acquisition). Resident runs stay~1.95s. This does not support a large
worker-count speedup; comparing the original cold4-worker run directly to warm
32workers would confound page-cache state. All original artifacts are preserved
under `records/streamed-moe-*`.

The initial32worker/window32 trial failed because count-only prefetch tried to
reserve more native payload bytes than the256MiB CPU cache could hold. Optional
lookahead now accounts for pending payload bytes before requesting more and
stops on the native cache's specific capacity errors. Integrity/read errors still
propagate; demand execution is never skipped. Repeated keys are not double
charged. Six CPU tests cover bounds, existing pending/GPU hits, duplicate keys,
capacity races and integrity-error propagation. The actual32/window32 case now
loads all384experts and exactly replays resident output, while recording budget
skips. Prefetch defaults have not been increased. Failure and fixed reports are
separate: `streamed-moe-workers32-window32-{failure,fixed}.{json,log}`.

### Grouped prefill output-projection candidate

A bounded grouped BMM candidate borrows the existing dense weight cache and
native FP8 activation decoder. It checks cache admission, workspace, physical
headroom, viewability and overflow before returning output, and does not create
a second persistent weight cache. It remains isolated from model serving while
more consequential bottlenecks are investigated.

At the real8192x4096/8group shape,128rows improve from3.47to2.11ms and2048rows
from22.47to17.98ms in the first screen. Strided input and pressure/zero-budget
fallback checks pass; observed numerical NMSE is0..6.66e-10 rather than exact at
larger sizes, reflecting vendor accumulation changes. Both interleaved and
contiguous batch-major activation layouts were then measured. At2048rows they
take~17.3–18.4ms; the explicit transpose/copy does not produce a large additional
gain under the128MiB scratch cap. This is an operator candidate, not a new runtime
or quality approval. Artifacts: `records/grouped-prefill-{probe,layout-probe}`.
A single interruption stack is insufficient to claim this projection dominates
full prefill; the next attribution must distinguish compute, first-use work and
actual storage stalls.

A further cold-data screen compared32workers/window32 on layer20 with4workers/
window8 on layer21. Both incurred6.5–6.7GBactual disk reads. Acquisition measured
2.254s versus3.817s, respectively; whole first calls5.709s versus7.307s and warm
calls1.931s versus1.885s. These are different layers in the same geometry, not a
strict same-payload/disk-state A/B, but support an explicit higher-concurrency
configuration. They do not establish model TPS or a pure NVMe bandwidth number.
Artifacts: `records/streamed-moe-workers32-layer20` and
`records/streamed-moe-workers4-layer21`.

Runtime/manual serving and the initial-prefill harness now expose
`--expert-io-workers 32 --expert-prefetch 32`. The prefetch byte guard keeps that
window within the actual CPU cache budget. Defaults remain4workers/window8;
no service is started automatically. IO worker counts appear in pool stats.
Native-environment help and the real-allocation injected-pressure regression pass.
Broader concurrent/adaptive pressure and complete500/10TPS acceptance remain open.

### Real Engram lookup isolation and request-scoped prefetch

`benchmark_engram_lookup.py` builds the official hash state/token map for the
frozen64Kprefix without loading the model/core weights. Layer14 has651227unique
rows. Its first lookup takes18.157s versus1.263s warm, with exact805306368-byte
BF16 output replay. Native row spans sum~17.24s on the first call; weight and scale
reads account for~2.82/2.89GBphysical IO, while useful raw payload is~172MB.
This establishes substantial storage amplification/stall cost, not raw SSD
bandwidth or full-model TPS. Artifact: `records/engram-lookup-64k.{json,log}`.
The derived actual hash IDs are in `cache/engram-real-prefix-65536.pt` (not Git).

`PreparedEngramRows` now reads only the request's selected native FP8/E8M0 rows
into bounded CPU owners before the foreground embedding is reached. The reader
thread never touches the GPU; consumption uses the unchanged BF16 decoder. It
owns its lookup permit through draining/consumption, validates the foreground
IDs, propagates source/scale errors and releases all owners. Interrupted close
waits for native reads to finish before freeing buffers/permits. No full Engram
table, new quantization, or persistent selected-row cache is introduced.

`EngramPrefetch` hooks the actual hash module inside one serialized initial
forward. Its single reader queue prioritizes the first Engram layer, then the
second; nonzero-position and small forwards bypass it. All bindings/read owners
are cleaned on normal/error exit, and request/context transitions cannot reuse
old IDs. The default512MiB total admission budget charges raw bytes, CPU IDs and
metadata. The64Kcomponent needs433628312planned bytes for both row sets. Current
required rows remain valid if optional admission is paused. Memory admission
reserves the CPU budget in addition to routed GPU workspace; IO-only/memory
pressure and missing telemetry pause new prefetch. The generic foreground dense
cache remains available under IO-only pressure.

Eleven CPU component/scope tests pass in~0.02s, covering masks, duplicates, byte
denial, wrong IDs, source/scale failures, interrupted close, nested/active owners,
forward errors, request isolation and paused fallback. Five workspace-admission
checks pass. Actual GPU lookups match direct results exactly for masked rows and
65540consecutive rows across the native batch boundary, with no foreground
reread. The legacy shutdown regression still passes. Evidence:
`records/prepared-engram-gpu.{json,log}` and
`records/engram-prefetch-legacy-shutdown.log`.

A warm-filesystem ABBA test holds synthetic GEMM lead work identical and verifies
both actual Engram outputs exactly: serial3.432/3.426s versus prefetch2.499/2.383s.
Foreground lookup portions fall from2.354/2.309s to1.041/0.981s; both jobs are
already ready when consumed. Timed disk reads are zero in all cases. This proves
warm component overlap, not cold NVMe mixed-load behavior or model TPS. GPU lead
work is synthetic and explicitly not an actual Transformer block. Artifact:
`records/engram-overlap-64k.{json,log}`. Cold mixed IO can contend with expert
streaming and must be measured before assuming an end-to-end speedup.

A short actual released40-layer target check enables/disables the prefetch API
at clean boundaries. Token decisions, F32 logits and every cache byte match the
unprefetched baseline exactly; both layer1/14 jobs are consumed and released.
This uses two input positions and no MTP, so it does not qualify long-context
throughput, learned MTP acceptance or broad model quality. Evidence:
`records/engram-prefetch-runtime.{json,log}`. Real-allocation pressure regression
also verifies IO/memory/telemetry pause, recovery and consumption of already
prepared required rows: `records/memory-controller-engram-prefetch.log`.
Sixteen serving regressions and seven pressure-policy tests pass.

Manual serving and the initial-prefill pilot accept `--engram-prefetch-mib 512`
with batched Engram IO; default0 retains existing execution. Runtime exposes
`set_engram_prefetch(bytes, min_tokens=1024)`. No service/autostart is enabled.
Final500/10TPS, cold mixed-IO benefit and broad adaptive acceptance remain open.

A capability-only follow-up finds installed liburing2.15 and an enabled kernel
io_uring interface. An unprivileged eight-entry queue opens/closes successfully;
no root change or new package is needed. This probe reads no checkpoint data and
establishes no IO performance. Artifact: `records/io-uring-capability.json`.
Batched submission is a candidate for reducing the~1.3million small read calls
per cold Engram lookup; it must retain source validation, ordered rows, bounded
memory and completion/drain lifetime before integration. Cold mixed-IO testing
must also account for contention with exact expert streaming rather than
extrapolating the warm synthetic-lead result.

### Bounded io_uring follow-up (read-only, not integrated)

`experiments/benchmark_engram_uring.py` compares the validated32-worker reader
against a dedicated C++ liburing probe on65,536 real layer14 lookup rows. Both
full-batch queues and rolling queues (refill after at least depth/4 completions)
were checked at depths32/128/256. Every completed case matches the validated
reader's SHA256 exactly. No model or model weights are loaded into the GPU.
The harness refuses existing report destinations; `--report` selects a new file.

Warm weight reads including output hashing take21–26ms threaded versus42–49ms
with rolling queues. Cold hints apply only to the selected tensor's row span,
with actual physical read counts recorded. Cold weight timings vary too much
to establish a reliable gain: rolling128/256 take1.35/1.38s, bracketed by
threaded1.43/1.85s; earlier full-batch256 takes2.17/4.41s versus threaded
1.64/0.61s. Cold scale reads favor rolling256 (0.117s versus0.290/0.292s),
but warm scale results are mixed and weight reads dominate. These are component
results, not model TPS or isolated SSD bandwidth measurements.

Keep the production threaded reader. A scale-only async reader remains a
possible later candidate, conditional on mixed-load evidence; these measurements
do not justify a general replacement. The probe has bounded buffers and validates
completion tags on the rolling path, but terminates its dedicated process on
submission/read errors. It does not implement the production header-validation,
cancellation/drain and request ownership contracts.

Evidence: `records/engram-uring-{warm,cold,cold-sweep,rolling-warm,rolling-cold}.json`
and corresponding logs. The first cold harness attempt failed on missing IO
telemetry initialization; its failure is preserved separately. The original cold
JSON was recovered from its complete stdout case records after a sweep report
path collision; its artifact note records this. No failed result is used as a
performance success. New reports refuse overwrite to prevent recurrence.

### Cold Engram overlap with competing expert reads

`benchmark_engram_overlap.py` now accepts `--cold --competing-experts 64` and
`--staged-lookups`. It slices the existing frozen official64K hash capture for
small trials, rather than loading the model or regenerating a prefix. Cold
hints target only the chosen source tensors via read-only file descriptors.
Expert data uses the validated native reader and checks all384 tensor digests
across repeats, releasing each returned slice immediately. This is sequential
expert IO, not routed FFN execution, GPU uploads or a complete Transformer.
Reports refuse overwrite. Each test has a300s internal deadline.

For8192 positions and16 fixed lead GEMMs, a serial/prefetch/prefetch/serial
comparison reads about3.25GB physically per case. Total times are10.945,
10.374,8.470,13.652s; every Engram output and expert digest matches. Expert IO
alone rises from1.994/2.191s serial to5.545/3.309s with background Engram reads.
Thus storage contention consumes a substantial part of the apparent overlap.
The variation and simplified dependency schedule do not establish a fixed
speedup or actual model TPS. Artifact:
`records/engram-overlap-cold-expert-8k.{json,log}`.

The staged variant consumes layer1 before the expert-read lead and layer14
afterward; `early_lookup_seconds` and `late_lookup_seconds` separate its waits.
Its legacy `lead_seconds` includes the early lookup, so it must not be interpreted
as independent GEMM/IO time. `expert_read_seconds` remains separately measured.
The staged8192-position ABBA trial completes in11.790/10.632/9.355/13.345s,
with all outputs/digests exact. Later lookup waits fall from4.282/4.557s to
0.052/0.144s, while expert reads increase from2.278/2.799s to5.709/3.815s.
Peak prepared-row reservation is79,041,800bytes, both jobs close after each
case, and physical reads remain about3.23–3.26GB. Artifact:
`records/engram-overlap-cold-staged-8k.{json,log}`. This supports the bounded
overlap mechanism but does not qualify a serving default or either64K TPS gate.

Next storage hypothesis: small sorted row reads may trigger excessive filesystem
read-ahead. Test per-descriptor random-access advice in isolation before changing
the shared native store descriptor; expert sequential reads must retain their own
policy. The io_uring result alone does not distinguish read-ahead amplification
from queueing and storage latency.

### Native bounded row-span coalescing

Random-access advice on a private descriptor was rejected: cold scale reads
fall from roughly464–481MB physically to207MB, but latency rises from0.317–0.407s
to0.970–1.203s. Fewer physical bytes alone do not establish a faster reader.
No file access-policy change is applied to the serving descriptor.

The native `ExpertStore::read_rows` now plans contiguous spans for sorted batches
of at least256 rows with row widths at most4096bytes. Spans bridge at most64KiB
and read at most1MiB each. Plans must cut requests by at least8× and request no
more than3× the estimated distinct page bytes of independent reads. Unsorted
rows and unprofitable sparse plans retain the original path. Both paths preserve
row order/duplicates, source/header/stat validation, cancellation, ownership,
post-read checks and output hashing. This changes IO only, not weight precision
or BF16 decoding. Sequential expert reads retain their original descriptor policy.

A single65,536-row cold scale sample takes~0.128s coalesced versus~0.283s with
the original32-worker probe. Warm coalesced/probe times are comparable in this
sample. More importantly, the actual validated old/new reader ABBA comparison
over **all651,227 scale rows from the real64K prefix** takes1.9495/0.9516/0.9518/
1.8803s. Every batch's SHA256 matches. Physical reads remain3.04–3.07GB, while
read-call counts fall from~651,250 to~2,950. This is about2× faster for the scale
component; it is not an end-to-end model TPS measurement.

Scratch is bounded by32readers×1MiB. Prepared Engram admission reserves this
extra32MiB per sufficiently large job. The real8192-position staged contention
test reserves146,150,664bytes, closes both jobs, and remains exactly equal.
That smaller prompt is sparse enough that the planner declines coalescing;
its unchanged~473,848read calls demonstrate the fallback, and its timing is
not credited as a coalescing gain. The prior full64K job charge would increase
from433,628,312 to500,737,176bytes, still within the512MiB configured budget.

Validation:13 host-ABI tests,11 prefetch lifecycle tests, and actual GPU BF16
lookup checks (masked/duplicate rows and a65,540-row batch tail). Host tests
cover unsorted fallback, duplicates, unaligned source offsets, spans crossing
1MiB and changed-source rejection. Two initial synthetic fixture definitions
were rejected by catalog validation; their failed logs are preserved separately
from the corrected passing run. Native builds use an isolated directory; the
installed library was replaced by rename, preserving any old inode mappings.

Evidence: `records/engram-random-advice-cold`, `engram-coalesced-scale-{cold,warm}`,
`engram-coalesced-native-cold`, `engram-scale-reader-full64k`,
`prepared-engram-gpu-coalesced`, `engram-overlap-cold-staged-coalesced-8k`, and
`row-coalesce-{tests,prefetch-tests}` (JSON/log as applicable). The full-scale
harness accepts `--old-library` and `--new-library` for rebuilt baselines and
records both binary hashes. All64K model quality/performance gates remain open.

### Four-expert vendor GEMM opportunity screen

`experiments/benchmark_vendor_expert_batch.py` uses four random original-format
FP4/E8 expert FFNs at released5120/2304 dimensions, native FP8 activation
quantization/decoding, and the same compiled clamp/SwiGLU/routing operation as
packed WMMA. Inputs are contiguous by expert with one route each. It isolates
expert compute rather than implementing general top6 routing, source IO or
serving admission. No checkpoint/model load is needed. Derived BF16 weights
preserve the packed values; they are temporary compute representations.

GPU milliseconds at1024 routed rows per expert (each row is a separate run;
compare modes within a row because the packed control varies between runs):

| Configuration | Packed WMMA | Vendor resident | Vendor including expansion |
|---|---:|---:|---:|
| Default BMM |23.05|19.15|28.09|
| Per-expert `linear` loop |22.52|21.81|32.64|
| Requested hipBLASLt via `cublaslt` preference |30.14|23.12|32.92|
| Inductor ATEN/TRITON autotune |24.75|18.56|28.54|
| Forced Triton-only autotune |24.80|36.70|45.33|

At128rows/expert the default result is3.84/3.71/13.93ms, so expansion is even
less attractive for the smaller occupancy of an8192-token/384-expert chunk.
Resident expanded weights for these four experts cost270MiB. Transient
additional Torch peak is~238MiB in the1024-row sample, excluding the packed
inputs, expected output and resident comparison baseline. This is not a total
serving-memory qualification. Full BF16 accumulation and deterministic BLAS are
requested; per-mode repeat outputs are exact. Sample output NMSE versus packed
WMMA is0..4.68e-9, which does not establish model quality or strict MTP replay.

Compilation was verified beyond its flag: generated wrappers and GPU traces
show ATEN/TRITON autotune selecting `extern_kernels.bmm`, backed by the measured
Tensile kernels. A separate forced-TRITON run executes actual
`triton_tem_fused_bmm_transpose_0` GPU kernels, matches the packed sample outputs
exactly, and is slower. The original forced-run source list also contains
autotune candidate modules with empty selected-call lists; only the executed
wrapper calls and runtime trace prove selection. The harness now omits empty
candidate entries from that summary. The hipBLASLt preference run records its
selected enum and startup warnings; preference alone is not kernel attribution.

In the compiled mixed-backend trace, packed projection kernels sum~17.9ms;
resident vendor GEMMs~15.1ms. Transient expansion adds~6.2ms and stacking copies
~3.0ms. First compile/setup timing is separate from warmed three-repeat
inference medians. Profiling is a separate untimed invocation with input shapes,
kernel counts/durations and compressed Chrome traces. It is not used for TPS.
The effective BF16 operation rate for the resident compiled region is~15.6TFLOP/s,
versus~11.7TFLOP/s for its four-expert packed control; these counts include FFN
overheads and exclude the NPU, IO and other model work.

Retain packed WMMA; there is no large end-to-end replacement win here. A future
derived-weight path would need to remove expansion/stacking costs or show reuse
that pays their memory cost. For the packed path, the next larger hypothesis is
sharing input tiles between gate/up and fusing their output activation, rather
than assuming another BLAS configuration alone closes the gap. That hypothesis
still requires bounded correctness/performance tests.

Evidence: `records/vendor-expert-batch{,-loop,-hipblaslt,-compiled,-compiled-trace,
-triton-only}.{json,log}` plus the six compressed per-mode traces. The compiled
trials allow a longer kernel-generation deadline; warmed inference takes
milliseconds, and no full-model benchmark was started. Final500/10TPS remains
unqualified.

### Shared-input gate/up packed WMMA screen

`experiments/routed_gate_up.hip` retains a separate research copy of the packed
kernel, adding gate/up accumulators that share each input LDS tile and input
WMMA fragment. It still produces two independent BF16 outputs; SwiGLU/down
are not fused in this experiment. The candidate is **not selected by serving**,
and `src/hip/routed_wmma.hip` is unchanged. Build it explicitly with
`cmake --build build --target routed-gate-up-probe -j32` (GPU probes enabled).

`check_routed_gate_up.py` compares against the unchanged serving library on
random native FP4/E8 weights and native-QAT inputs with arbitrary top6 routes.
Both outputs match exactly for1/17/129-position small tests and1366positions
over eight experts at released2304×5120 projection dimensions (~1024routes per
expert). Output canaries remain intact; the copied original specializations also
match the original library. No model or checkpoint weights are loaded.

Separate/shared/shared/separate GPU medians at the large shape, milliseconds:

| Output tile | Route tile | Separate first/last | Shared first/second |
|---:|---:|---:|---:|
|128|64|30.81 /30.00|32.42 /32.08|
|128|128|23.31 /22.71|24.47 /24.30|
|64|64|30.82 /30.12|33.44 /32.94|
|64|128|23.33 /22.99|25.16 /24.85|

The smaller output tile halves the workgroup from256 to128threads and reduces
static LDS for route128 from55,296 to36,864bytes, but it does not reverse the
loss. Doubling live projection accumulators and the changed resource/scheduling
balance are possible explanations, not measured stall attribution. Sharing input
work alone is not a demonstrated speedup in these configurations; this does not
rule out all gate/up or activation fusion designs. Keep it isolated and prioritize
larger streaming/dispatch costs rather than adopt the slower candidate.

Evidence: `records/routed-gate-up.{json,log}`, `routed-gate-up-tile64.{json,log}`,
the direct build logs, and `routed-gate-up-cmake-{build.log,smoke.json,smoke.log}`.
The final CMake target gets a17-position ABI/correctness smoke after relocation
to the experiments directory. The smoke is not a new performance result. All
timed inference regions are short component calls; no full-model benchmark was
started. This contributes no new accepted model TPS or quality result.

A separate released-dimension1/5-position screen avoids extrapolating the tiny
ABI fixture to decode. All four cases remain exact. At five positions, route128
takes~1.49–1.51ms shared versus1.67–1.69ms separate, but route64 is slower;
one-position results are mixed. This comparison is against two WMMA projections,
not the already fused small-GEMV path, and the absolute gain is small relative
to whole verification. It does not justify selecting this kernel for decode.
Evidence: `records/routed-gate-up-small-released.{json,log}`. Any later adoption
must include the full FFN, the existing small-GEMV control, pressure behavior and
strict MTP replay, rather than promoting a favorable projection-only timing.

### Lazy expert-group FFN scheduling foundation

Inspection of `GpuExpertPool.execute_routed_versions` confirms that it acquires
all selected expert leases before submitting any routed FFN projections. The
next architectural candidate is to overlap loading later groups with gate/up
work for already admitted groups, rather than only change their kernels.

`RoutedWmma.ffn_stream` now accepts a lazy iterator of admitted projection groups.
It prepares routes/native-QAT input once, submits each group's original gate/up
projections before advancing the iterator, verifies complete selected-expert
coverage, then runs the unchanged activation, hidden QAT, down projections and
ordered reduction. It owns no weight cache and performs no IO. Existing serving
dispatch still calls the original path. Callers must admit workspace and retain
immutable weight leases through every queued operation, including iterator
errors; this backend alone does not provide pool lifetime/pressure management.

`records/streamed-ffn.{json,log}` verifies exact FFN/repeat output against complete
resident groups on random native FP4 and mixed FP2/FP4 fixtures. Cases include
1/5/33/129 positions at small dimensions and1366positions at released5120/2304
dimensions, eight experts/top6. An instrumented iterator verifies that gate/up
is submitted before the next group is requested. Empty/missing/duplicate coverage
is rejected; an injected load error after the first group propagates, and the
shared-expert callback is not called on failed transactions. Fixtures retain all
weights and explicitly drain GPU work after errors. No model weights are loaded.

The next test must use actual native expert reads in a fresh bounded GPU pool,
with matching token/chunk geometry and controlled file-specific cold hints.
Compare acquire-all and streamed loading with exact same-weight outputs and
actual disk counts. Pool integration must retain every submitted lease to a
completion event on both success and failure, keep existing budget admission,
and avoid silently restarting a partly submitted path as an ordinary fallback.
This is scheduling groundwork, not a measured overlap benefit or new model TPS.

### Opt-in native pool loading/compute overlap

`GpuExpertPool.enable_routed_wmma(stream_groups=8)` now overlaps loading later
native expert groups with the first chunk's gate/up projections. The normal
required-payload budget check is preserved, and all expert weights remain pinned
through queued work. Later chunks rebuild complete descriptors and use the
existing path. Cached calls, decode/small verification, mixed compact/native
references and duplicate-reference inputs retain existing dispatch. Default0
disables streaming. This is not a reduced-residency expert paging policy: the
selected payload must still fit the existing GPU expert budget.

A real native layer experiment uses384 experts,32,768random input positions,
top6, identical chunk geometry, eight-expert loading groups,32IO workers and the
existing256MiB CPU cache/8GiB GPU pool. Every fresh case receives file-specific
cold hints; physical reads are~7.06GB. Against the preserved pre-change pool
source (commit9c6b5d2), integrated ABBA times are **3.629/2.786/2.789/3.455s**.
All FFN outputs match exactly. The final control versus streamed repeats shows
about19% lower component wall time (~1.24× rate), not a model TPS result.
Untimed warm replays load no experts, remain exact and bypass streaming.

The earlier prototype ABBA is4.361/2.754/2.673/3.273s. Its first control includes
extra compilation and must not be used to claim the largest ratio. In the first
integrated artifact, `host_phases` was captured after the separate warm replay;
its artifact note explicitly forbids interpreting those values as the cold-phase
breakdown. Cold `seconds`/IO deltas exclude warm replay. The harness now captures
the cold phases before replay. No result is claimed from that metadata mistake.

Lifecycle qualification compares against the pre-change pool on129positions
split64/64/1, including cached replay, and separately checks one/five-position
GEMV after descriptor-helper extraction. All outputs match exactly. An injected
MemoryError after the first group has submitted gate/up propagates without
sequential fallback or shared callback; completion events are attached, pins and
reservations are released, and completed weights can be reclaimed. An undersized
GPU budget declines before loading/submission. These are eight-expert component
checks, not full-model pressure/concurrency/MTP acceptance.

The runtime API forwards `stream_groups` only at existing clean context
boundaries and includes nonzero selection in execution identity. Six CPU control
tests pass. Manual serving and the initial-prefill pilot accept
`--routed-wmma --routed-stream-groups 8`; zero remains the default. CLI help and
invalid-range checks pass without launching a server or loading the model.
No automatic launch is enabled. Whole-model64K fidelity, cold Engram contention,
full HTTP/adaptive acceptance and500/10TPS remain open.

Evidence: `records/streamed-expert-groups-{cold,pool}.{json,log}`,
`streamed-pool-lifecycle{,-decode}.{json,log}`, `streamed-runtime-selection.log`,
and `streamed-{cli-help,cli-invalid,prefill-help}.log`. Rebuild the independent
control with `git show 9c6b5d2:python/ds41_gpu_experts.py` saved to a cache file;
the benchmark accepts `--baseline-source` and records its SHA256. The source
reader/checkpoint encodings and all kernels are unchanged by this scheduling
feature. These short one-layer tests do not substitute for actual64K acceptance.

### Router projection: fixed vendor geometry and F32 output

The deterministic router uses native BF16-stored weights, F32 inputs/output and
a per-row FMA reduction even for large prefill batches. A random384×5120router
screen finds8192-row native latency~130–131ms versus~20–21ms for ordinary vendor
F32 GEMM. Source BF16 weights widen losslessly to a transient7.5MiB F32 matrix;
F32 activations are not downcast. All sampled top6 decisions agree, with score
NMSE~1.7e-12. Summation order differs, so this is not exact native arithmetic.

Keeping a fixed128row GEMM geometry, including zero-padded short calls, takes
~27.6ms at8192rows and~0.355ms at128rows. Fixed32 is slower (~57.9ms at8192).
The fixed128 projection replays the first five rows exactly when each is evaluated
separately. This is the proposed mechanism for avoiding batch-dependent rounding
in a future speculative router configuration; whole-model MTP is not yet tested.

`FixedF32Projection` is a bounded, owner-stream operator with fixed geometry,
full F32 inputs/output and transient lossless weight expansion. It retains no
derived-weight cache and raises on insufficient scratch or changed precision/
BLAS configuration instead of silently changing arithmetic. Returned output is
admitted separately; scratch includes an explicit4MiB allocator allowance and
excludes vendor/driver workspace. Unusual allocator settings require qualification.
This operator is not bound into the serving runtime yet.

Real router weights/biases from layers0/20/39, random BF16-representable inputs,
both text/image bias selection, and1/5/129/2048positions pass local tests. All
sampled top6 rows agree with the current router; within the candidate, selected
IDs and normalized routing weights replay exactly across single-row evaluation.
The real layer39 operator takes~25.8ms for8192rows. Actual extra Torch allocation
is23,527,424bytes, below its27,459,584byte scratch-plus-output charge. The first
test failed because a tensor-byte-only bound underestimated the allocator peak
by256KiB; that failed artifact is preserved, and the corrected allowance is
charged rather than hidden by relaxing the measured peak. Zero budget rejects
before allocation; wrong dtype, stream and changed precision are rejected.

An additional source-preserving opportunity uses actual BF16 activations/weights
directly in a fixed128row BMM with F32 output and full F32 accumulation. The
reference receives an exact F32 widening of those same BF16 values; this test
does not justify rounding arbitrary F32 activations to BF16. With one actual
layer0 router, eager BMM takes~22.0ms versus~132.0ms native at8192rows, with all
sampled routes agreeing and exact row replay within the new geometry.

Inductor ATEN/TRITON autotune selects `extern_kernels.bmm_dtype`; its trace
executes the vendor `BSS_BH_MT64x32x8...FMA...` kernel. Forced Triton-only uses an
actual `triton_tem_fused_bmm_permute_unsqueeze_0` kernel and takes **9.56ms versus
137.60ms** for its native control. This is~14× projection-only speedup, not model
TPS. Score NMSE is~6.0e-11 and8191/8192top6 rows match the old router; row replay
within the candidate is exact. Generated code and separate untimed Chrome traces
prove selection. The mixed-backend chooser did not select this faster measured
path, which deserves investigation before relying on the default tuner.

Next: verify actual runtime router input dtypes, qualify the BF16/F32-output
candidate on more real activations/MTP shapes, and add a clean-boundary optional
runtime configuration with execution identity. Genuine F32 operands must keep
their precision. The bounded F32 operator is also a fallback candidate for true
F32 control paths, not evidence that those paths have already been qualified.
No router serving default has changed, and broad quality/MTP/500/10TPS remain open.

Evidence: `records/router-f32-{projection,fixed-projection}.{json,log}`,
`fixed-f32-real-router{,-bounded}.{json,log}`,
`router-bf16-f32-output{,-compiled,-triton}.{json,log}` and the two compressed
kernel traces. These tests load only selected small router tensors, not the model.

### BF16-only compiled router projection qualification

`FixedF32Projection(mode="bf16_triton")` adds an explicit already-BF16 operand
path with fixed geometry and F32 output/accumulation. It uses existing Inductor
Triton BMM templates with ATEN fallback disabled. It does not widen/store F32
weights or round F32 operands to BF16. `NativeGate(..., fixed_projection=op)`
passes original BF16 activations directly; genuine F32 operands are rejected by
this mode. The default gate has no fixed projection and keeps its old behavior.
This is an operator/adapter API, not an enabled serving configuration.

The dtype claim has concrete but limited runtime evidence: the existing
`cache/gate36-replay-case.pt` contains three released-runtime captures,18rows
each, with BF16 router inputs and matching official source identity. Its SHA256
is recorded in the new artifacts. Native RMS preserves input dtype, but neither
that source inspection nor one captured layer proves all runtime configurations
produce BF16 inputs. The operator's strict dtype guard remains necessary.

Real target router matrices0/20/39 and all three128-expert MTP routers are checked
at1/5/129/2048positions, with their actual top6/top3 settings and available text/
image biases. Candidate selected IDs and normalized weights replay exactly at
sampled physical-row/tile boundaries (including15/16,31/32,63/64,127/128 and the
last row) when evaluated one row at a time. All54 captured input rows also replay
exactly and keep the current router's selected experts. The random fixtures keep
the same selected IDs on13,095/13,098rows; three rows change relative to the old
FMA reduction. Worst score NMSE is~6.53e-11. Weight errors on matching routes are
recorded separately from comparisons where the selected expert IDs differ.
These local tests do not approve whole-model quality or MTP cache replay.

The warmed bounded operator takes **9.47ms for8192rows** with real layer39 weights.
Extra Torch allocation is14,090,240bytes versus18,284,544bytes admitted scratch
plus output. Scratch charge is5,701,632bytes, including the existing4MiB allocator
allowance; no derived-weight cache is retained. Compilation/autotune and vendor/
driver allocations remain outside that warmed scratch accounting. BF16/F32
mode, owner-stream, precision and workspace guards remain explicit.

The existing F32 mode passes its updated real-weight/captured-input regression,
and the original native router test passes after the optional adapter hook was
added. No server flag/default or runtime binding is changed. Before exposing a
runtime option, warm the actual model parameter geometries, include the selected
compiled-kernel identities in runtime/calibration provenance, and run actual
whole-target sequential/speculative replay and quality screens. A constructor
mode name alone is insufficient provenance for an autotuned kernel choice.

Evidence: `records/fixed-bf16-{real-router,captured-router,router-edge-replay}.json`
and logs, `fixed-f32-router-mode-regression.{json,log}` and
`fixed-router-default-regression.log`. No full-model load/benchmark was needed
for these operator tests. Actual64K500/10TPS and the full adaptive goal remain open.

### Fixed router runtime binding and short synthetic-KV integration

The fixed router is now an opt-in runtime setting and manual server/prefill flag,
`--router-projection {f32,bf16_triton}`. Prepare the actual model parameter
geometries before binding; seal subsequent geometry admission and include the
selected generated Triton kernel/launch hashes, source gate identity and math
mode in calibration provenance. Binding is atomic, requires clean contexts and
separate host control, and leaves existing bindings intact on preparation failure.
No default changes. Compiler preparation is outside inference timing.

A first integration attempt failed closed because shape matching used a set:
128-row tiles and 128 MTP experts require two identical operand shapes, not one.
Matching now preserves multiplicity; CPU fixtures cover this ambiguity, identical
wrapper deduplication and missing/distinct choices. The failure artifact remains
in `released-router-manifest-geometry-error`. CLI checking also caught an invalid
reference to a nonexistent deterministic-math option; the router and existing HC
split guards now use the actual stable-routing/ordered-HC options.

Released-weight checks with synthetic KV at512 and65,536 positions pass exact
sequential/chunk logits, token IDs, features and cache replay, including draft
replay. All566 observed router calls in each run receive BF16 inputs. The64K
check reuses the prior frozen KV state (same SHA), rather than spending time
prefilling it. Its warm five-position evaluation plus draft seeding median is
0.764742s versus0.768286s previously: essentially unchanged. These are evaluated
positions, not accepted output tokens or actual text prefill TPS. The fixed-dense
probe configuration retains its earlier derived-weight/pressure limitations.

The important baseline lesson is that these actual runtime checks already used
source/vendor F32 router GEMMs. The earlier roughly14x operator gain compared
against the slower native deterministic reduction, not this runtime's existing
projection. Against vendor F32, the large-row projection gain is roughly2x, and
no material whole-model decode gain is established. Do not extrapolate operator
speedups across different baseline math paths. Full-model quality and actual
uncached64K500/10TPS acceptance remain open.

Evidence: `released-router-fixed-{512,64k}.{json,log}`, router runtime selection
(8 tests), manifest (3), calibration (4) and serving (16) regression logs. CLI
help succeeds; invalid combinations must fail before loading weights. Continue
with random-data/operator screens and short bounded integration checks; prioritize
large measured bottlenecks over further small router improvements.

### 64K chunk screen without full-model startup

`benchmark_routed_chunk_geometry.py` builds random resident native-FP4 weights
for384 experts, dimension5120/intermediate2304/top6 and65,536 input positions.
It compares two32K chunks with one64K chunk, including all routed gate/up,
activation, input quantization, down and reduction work. Warmed three-sample
medians are1.82984s and1.72243s respectively; results match bit-for-bit. Additional
Torch peaks (including output concatenation) are3,392,162,816 and6,113,491,968
bytes. These measurements exclude disk, attention, shared expert and router work;
they establish only a modest resident compute gain, not model TPS. The ordered
comparison is a screen rather than a frequency-controlled final benchmark.

The existing streamed-layer experiment now allows a research-only64K chunk
attribute override after constructing the unchanged bounded pool. The serving
API still caps chunks at32K. Real native source layer0,384 experts, group8,
fresh8GiB payload pools and file-specific cold hints give ABBA acquire-all /
streamed / streamed / acquire-all times **4.49473 /3.31312 /3.40834 /4.00085s**.
Each case reads about7.06GB, matches exact outputs, retires all pins/reservations,
and passes warm replay with no expert loads or accidental hot-path streaming.
Use the terminal4.00s control for a conservative comparison; setup/compilation
and storage variability can inflate the first control. Streaming helps but these
figures do not establish a large additional gain from64K versus32K geometry.

Evidence: `records/routed-chunk-64k-screen.{json,log}` and
`records/streamed-expert-groups-64k.{json,log}`. Both jobs exited normally, under
the suite lock and600s cap, without a full model load. Do not expose larger
serving chunks until workspace/pressure admission and matched whole-layer
comparisons justify the extra memory. The remaining target requires more than
this small geometry gain; attention/dense work and actual model cache residency
still need their own attribution. Full64K performance/quality acceptance is open.

### CPU physical-residency model of accepted routes

`tools/replay_native_cache.py` reuses the actual pool `_trim` routine with fake
payload owners and no GPU, disk or model startup. It processes a bulk prefill's
unique references per layer, then each decode position's40layer/top6 groups,
holding each group's leases until all members are acquired. Retention updates
use only accepted rows at forward boundaries. It validates the complete native
capture before replay; the preserved artifact's capture was also independently
validated (18,240 rows). Uniform native expert bytes are18,800,640.

At96GiB, LRU and request-balanced preferences produce identical results: the
entire observed per-request expert union fits (math66.68GiB, code89.77GiB,
story88.77GiB). Total modeled misses times payload size equal final residency,
so there were no evictions. Decode misses are first uses absent from the short
prefill:276 across10math positions,1340 across127code positions,1739 across127
story positions. Mean requested payload per decode position is518.9MB,198.4MB
and257.4MB respectively. Last32code/story positions request91.1/194.5MB per
position. Increasing this model's budget to120/140GiB does not reduce those
cold misses. These larger budgets are scenarios, not admitted serving budgets.

This invalidates another eviction-only optimization as the next priority for
these traces. Future work should target preloading across requests/anticipating
first uses, quality-qualified compact fallbacks while native versions load,
transaction-safe MTP and the remaining resident compute costs. Do not convert
these bytes into reported TPS or infer64K locality. The capture uses old reference
kernels and64token prompts, contains only accepted target routes and excludes
provisional MTP, CPU/OS caches, real asynchronous prefetch/events, other models
and all actual IO timing. It models cold per-request pools, not persistent warm
serving across requests. A resident synthetic-KV decode measurement intentionally
excludes this miss cost, so cannot establish cold real-serving throughput.

Evidence: `records/native-cache-logical-replay.{json,log}` and
`records/native-cache-capture-validation.log`. Existing real8GiB retention
benchmarks already show modest load reduction; they are not repeated here.

### Actual-expert importance fitting: negative quality screen

`check_real_expert_importance.py` runs two actual layer36 experts (76/181) with
the real native/FP2 GPU modules and CPU codec. The runtime's calibration helper
provides native-QAT activation values; gate/up importance includes squared
routing weights and down importance uses the native routed hidden activation.
Four training rows and five different validation rows come from capture0 of one
saved request. The test explicitly rejects exact training/validation overlap.
There are too few rows/requests for publication approval, even if error passed.

Validation complete-FFN NMSE, uniform -> runtime importance:

| Expert | Uniform | Importance |
| --- | ---: | ---: |
| 76 | 0.227392 | 0.224217 |
| 181 | 0.237325 | 0.245984 |

Each compact payload is11,059,200bytes; preparation is~0.32–0.36s per expert
including transfers and CPU fitting. These are local preparation timings, not
idle-server interference/latency guarantees or model TPS. Both candidates remain
unapproved and far above the0.05 local FFN error gate. Importance weighting with
this tiny sample does not rescue the current codec; do not enable the fallback
or relax quality thresholds to manufacture a throughput gain. Larger independent
request coverage and better quantization remain needed.

The initial experiment split three saved captures into training and validation,
but capture2 exactly repeats capture0. An explicit overlap audit caught this:
`real-expert-importance-overlap-invalid` is marked invalid for held-out quality,
not accepted evidence. A corrected raw-input importance screen is retained
separately; the final `real-expert-importance-screen` uses the actual runtime
importance method. This supplements the earlier decoded-projection codec screen
with real native/compact execution, without a full-model load. All jobs exited
normally and no precision manifest or serving defaults were changed.

### Small route tile: exact, but slower (not selected)

The isolated `experiments/routed_small_tile.hip` extends the existing WMMA
projection to a16-route tile. Eight waves each produce16 output channels with
one accumulator fragment rather than pairing waves across a minimum64-route
tile. Native packed decoding, K=64 staging, BF16 matrix operations, F32
accumulation and BF16 output are reused. Only128threads stage the smaller input
tile; all256 still cooperatively stage the128weight rows. The baseline source
and attribution remain recorded. This is a new geometry experiment, not a port
of a different mathematical operator.

`check_routed_small_tile.py` uses random native-FP4 weights at real5120/2304
shapes,24experts/top6 and1/5/16positions. Complete FFN outputs match the old WMMA
bit-for-bit in both runs. Five-position medians are5.22ms old versus5.73–5.82ms
candidate. The follow-up CUDA/HIP-event window around20 preallocated gate
projection calls confirms a GPU loss:2.139ms versus2.578ms at5positions;
0.859/1.053ms at1 and2.336/3.049ms at16. These windows include launch gaps,
not exclusive kernel duration, but each uses the identical adapter loop.
The candidate is not a beneficial small-batch replacement. The initial16-row
full-FFN timing was noisy; its apparent win disappears in the follow-up.

For context, the existing selected GEMV takes~1.35ms for1position and6.43ms for
5 on these random routes. Its16-position FFN differs slightly from WMMA
(NMSE2.31e-9), reaffirming that switching arithmetic by batch size needs replay
qualification even when local error is tiny. Random-weight equality in other
cases does not qualify mixed arithmetic on the released model.

No default/serving WMMA binary was overwritten. Production native source remains
unchanged; optional Python16-row geometry requires an explicit experimental
library. The CMake target `routed-small-tile-probe` builds a separate library;
pass its path through `--library`. Original tested build command:

```
mkdir -p build-small-tile
/opt/rocm/bin/hipcc -std=c++20 -O3 --offload-arch=gfx1151 -shared -fPIC \
  -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee \
  -Isrc/hip experiments/routed_small_tile.hip \
  -o build-small-tile/libds41_routed_wmma_probe.so
```

Evidence: `routed-small-tile-build.log`, `routed-small-tile-screen.{json,log}`,
and `routed-small-tile-events.{json,log}`. Both GPU jobs completed normally under
the suite lock/600s cap. No model load, actual context or disk IO was necessary.
FP2/other tilings in the copied library are not newly qualified by this screen.
Keep this candidate isolated; no full-model run is warranted for this loss.

### Actual64K first-three-layer attribution

The initial-prefill harness now supports `--stop-after-layers 1..40` without
suffix mode. It exits through explicit diagnostic cleanup, persists completed
module event spans, partial IO/load statistics and memory, and never emits model
prefill/decode TPS for an incomplete model. Existing report paths are rejected.
A timing-hook local previously shadowed the expert-load baseline; this bookkeeping
bug is fixed for both full and partial reports. The first failed reporting attempt
is preserved as `native-64k-first-three-layers-reporting-error` with explicit status.

The verified repeat uses the frozen65,536-token prompt, native source weights,
32expert IO workers/prefetch32,512MiB Engram lookahead,32K routed chunks/group8,
FP4 pair decoding,256MiB index workspace, stable ties/fused scores,2048-row
dense/attention chunks and fused/native-split HC. It stops after layer2 and
completes in29.542s (partial forward only, not load/cleanup/model TPS).

| Layer/operator | CPU submission s | GPU stream span s |
| --- | ---: | ---: |
| 0 attention | 2.917 | 2.859 |
| 0 FFN | 4.278 | 4.224 |
| 1 Engram | 2.038 | 2.167 |
| 1 attention | 2.366 | 1.905 |
| 1 FFN | 3.461 | 3.128 |
| 2 attention | 7.930 | 7.597 |
| 2 FFN | 3.497 | 3.138 |

Spans include host/IO idle and overlap; they are not summed kernel busy times.
Engram executes in a pre-hook before the layer-entry callback, so some gaps
between layer callbacks are real Engram work rather than uninstrumented overhead.
Compilation/OS page cache are uncontrolled. The first attempt's Engram took7.35s
versus2.04s on repeat; do not call the repeat a cold-NVMe measurement.

The indexed attention at layer2 is a clear priority. Its fused scorer and stable
selector each run1821times. The query tiler still charges a three-head-tensor
workspace despite the fused scorer eliminating those head intermediates; at32K
keys this limits queries to36rows, with only2,359,296bytes of actual score output
and9,437,184bytes of priority output per tile. Investigate a separately verified
fused-path workspace charge before further expert tile tuning. Engram lookahead
was ready at consume (~7us wait); its two reads took0.786/0.517s, so the repeated
layer1 Engram span also includes substantial post-read processing.

Evidence: `records/native-64k-first-three-layers.{json,log}`. The process exited0,
with diagnostic status `layer_probe_complete`; actual64K500/10TPS remains open.

### Fused indexer workspace and compiled QAT

The query tiler now distinguishes unfused head intermediates from fused score
output. Unfused accounting is unchanged. Fused accounting charges32bytes/key
for score/priority/selection/masks, contiguous per-query inputs,32bytes/top-k
output and4MiB allocator allowance. Full-sequence queries/results/candidates and
compiler/driver allocations remain outside this tile budget. Runtime statistics
name the workspace model and its scope. Default max query rows remains128.

A pinned `cc97960` query-loop ABBA uses8192 late queries at64K,32heads/128head
dim and32K FP4-QAT keys, without model weights or disk. Workspace correction
reduces228tiles to64 and time0.372/0.288/0.284/0.354s; selected indices match
exactly. Measured tile allocation rises12.41MB ->44.05MB, below the new141.57MB
charge and256MiB budget. An initial assertion against whole-call memory exposed
a separate full-query QAT peak (1.234GB), not a tile overflow; the corrected test
measures both phases separately. Its invalid whole-call assertion and an initial
fixture dtype setup failure remain preserved as failure artifacts.

Compiling the existing `fp4_act_quant` equations with fullgraph/static shapes
matches BF16 bits on all65,280 finite BF16 encodings in homogeneous32-value blocks,
a permutation of those values, and random8192x32x128 queries. Signed zero is
compared as integer bits. The8K query QAT median is37.72ms eager ->2.23ms compiled,
with extra Torch allocation1,167,098,368 ->171,966,976bytes. This is compilation
of existing equations, not a new codec or changed storage precision. Dynamic
compilation initially failed with an Inductor symbolic split error; fixed shapes
succeed, and failures propagate rather than silently falling back.

`QueryTiledIndexer` accepts an optional activation-quantizer callable, leaving
reference behavior unchanged by default. The prefill harness's experimental
`--compiled-fp4-indexer` injects the compiled function only into indexers and
prepares full query/key shapes outside inference timing. It is not a new server
default or approval of all quantizer modes. Seven CPU control tests pass,
including explicit quantizer delegation without a global monkeypatch. Combined
workspace+compiled-QAT ABBA is0.366/0.261/0.258/0.342s with exact indices; its
pre-tile allocation drops1.234GB ->239.08MB and tile allocation stays44.05MB.

The actual native64K first-three-layer check completes in28.841s versus29.542s
previously, but layer2 attention is7.836s versus7.597s: **no demonstrated attention
or model speedup**. Indexer tiles drop1821 ->512 as intended. Compilation/OS
cache/other phases are uncontrolled; this single partial comparison cannot
attribute a global gain. The tested QAT preparation took10.73s outside inference;
new shapes or changed execution context may still compile later. Future probes
record Dynamo compiler counters before/after prefill and nested indexer spans
inside attention; do not sum the nested spans. Preparation now uses the runtime's
CUDA default-device context to reduce avoidable guard changes. Those diagnostics
do not retrospectively explain the saved run. Whole-model quality, arithmetic
replay and actual64K500/10TPS acceptance remain open.

Evidence: `fused-indexer-workspace*`, `compiled-fp4-activation*`,
`fused-workspace-{control,custom-quantizer}-regression.log`, and
`native-64k-indexer-workspace-compiled.{json,log}`. All successful GPU/CPU jobs
exited0; inference tests stayed under600s and suite locking. Next priority is
separating indexed attention from sparse attention/dense projections, not assuming
that a17x isolated QAT improvement translates to17x model throughput.

### Indexed-attention attribution and score reuse candidates

The next actual64K three-layer probe completes in27.997s. Layer2 attention's GPU
stream span is7.128s, with a nested indexer span1.599s (CPU submission3.458s).
Dynamo stats grow from3 to9unique graphs during inference. This proves the probe
contains first-use graph capture/compilation activity, not that all six graphs
belong to the indexer. Nested spans include stream idle/host effects and must not
be summed with their parent. Evidence: `native-64k-indexer-attribution.{json,log}`.

The existing TileLang attention computes the full QK/softmax twice, once for each
256-dimensional output half. `attention_full_output.py` reuses these scores for
two independent F32 output accumulators, preserving64-key online softmax order,
BF16 probabilities and sink normalization. Initial unrolled code is exact but
slower:8192queries/top640 takes252.62ms versus202.25ms. Compiler metadata reports
256VGPRs and336scratch bytes/lane versus the cached split kernel's150VGPRs/no
scratch. This is compiler resource data, not measured runtime occupancy; dynamic
LDS is not included in its reported LDS field.

Serializing the QK part loop makes this two-half candidate faster despite some
remaining spills. It matches every BF16 output bit in1/top640,17/top129,
8192/top128 and8192/top640 random-data cases. Sample rows0/16/8191 (where present)
also match separate single-row replay exactly. Timings:

| Resident query case | Existing split output | Serial two-half output |
| --- | ---: | ---: |
| 8192 queries,128keys | 46.50ms | 40.21ms |
| 8192 queries,640keys | 204.14ms | 179.97ms |

Single-row timings are launch sensitive and the two-half candidate is slower in
that case; no decode replacement is proposed from this screen.

A second `attention_full_output_quad.py` variant uses16heads/128keys/four128-wide
outputs but still updates online softmax in64-key steps. A16head/64key tile first
failed warp-layout inference. The larger-key variant needed explicit shared score
exchange and shared online state: direct fragment slicing first conflicted in
layout inference, then failed numerically. Those failures remain preserved. A
loop variable named `half` also conflicted with the HIP type name and was renamed.
With correct exchange/state, unrolling is slower; serial part loops reduce the
compiler result to117VGPRs/no spills and improve8192/top640 from201.35 to175.87ms
(and8192/top128 from46.30 to39.31ms). Its output differs slightly from the old
kernel (NMSE~9.2e-11..1.0e-10), unlike the two-half candidate, and its cross-row
replay has not been checked. Prefer the exact two-half candidate for the next
released-model replay before considering that small additional timing difference.

These are isolated random resident-kernel screens with65536KV positions, not
model TPS, target quality, full KV lifecycle or MTP acceptance. Only experiment
files were added; the serving attention source/binary/default remains unchanged.
The next integration must compare real prefix states/logits and speculative
replay, then check warmed attention spans rather than extrapolating12% kernel
speedup to12% model speedup. The actual64K500/10TPS target remains open.

New TileLang compilation initially could not find rocWMMA headers even though
cached kernels ran. Existing headers are available in the user's source tree;
no root install was needed. Reproduce under the suite lock with the native Python
wrapper and600s cap, setting:

```
CPLUS_INCLUDE_PATH=/home/llm-server/llm-lab/src/ds41-review/rocWMMA/library/include
```

`check_attention_full_output.py --report NEW.json` tests the current serial
two-half candidate; `--variant quad --head-tile 16` tests the serial quarter
candidate. Replace its `T.serial` part loops with `T.unroll` only to reproduce the
earlier unrolled screens. Evidence: `attention-full-output*.{json,log}` and
`attention-output-resource-snapshot.json`. Resource records retain generated
source digests/cache keys; the test records also fingerprint experiment sources.
All successful tests exited0 in seconds; no full model was loaded for kernel
iteration. Failed candidates were neither published nor substituted silently.

### Real64K attention replay, including every tile in layer2

`attention_replay_probe.py` attaches only in the diagnostic prefill harness via
`--attention-replay-probe`, requiring65,536tokens,2048query chunks and a stop after
at least3layers. Candidate compilation is prepared outside inference timing.
The first check replays the last compressed-attention tile; the strengthened
version checks every one of layer2's32tiles and refuses successful diagnostic
completion if the capture point was not reached. Baseline outputs continue into
the model, so replay overhead must not be presented as model TPS or natural
attention latency.

Both jobs exit0. The full-layer check verifies65,536queries bit-for-bit against
the current attention kernel, with actual native-source model inputs, all masks,
selected indices and source KV. The last tile has Q `[1,2048,64,512]`, combined
window/compressed KV `[1,98304,512]`, and indices `[1,2048,640]`; the98304bank rows
are the combined representation of this64K prefix, not a98K input context.
Last-tile single-row replay at0/1024/2047 is exact too.

Last-tile ABBA (existing /candidate /candidate /existing):
**34.758 /31.864 /31.767 /35.013ms**. The earlier tail-only check is consistent:
34.766 /31.913 /31.730 /35.001ms. This is an8–9% real kernel improvement, not
an8–9% whole-model gain. Both candidates use generated kernel source digest
`fdffb51ec78edd2f31ac0242dd1027b39fcc3bee644994b460e45be7137acc77`.
The strengthened partial-forward time28.703s includes extra comparisons/replays
and cannot be compared as a speed result to the27.519s tail-only diagnostic.

Evidence: `native-64k-attention-replay.{json,log}` and
`native-64k-attention-all-tiles-replay.{json,log}`. Each stops after layer2; there
is no full40-layer logits/quality/MTP or500/10TPS acceptance yet. Next expose a
bounded, opt-in prefill runtime selection and qualify whole-target replay before
choosing a default. Small decode keeps its current kernel unless separately
justified. This one-load layer probe avoids a full prefix pass and token decoding
while testing all actual query tiles rather than extrapolating random-data tests.

### Opt-in score-reuse runtime path and small-model state replay

The exact two-half kernel now lives in `python/ds41_attention_full_output.py`.
`TargetRuntime.set_attention_score_reuse(True)` prepares the64head/512dimension
kernel and publishes source/generated-code identity only after successful
preparation. Clean owner context, no live checkpoint/transaction, fused attention
and separate host control are required. Changing compiled regions while enabled
is rejected. Calibration fingerprints include this execution identity.

`FusedSparseAttention` selects the candidate only for its qualified prefill
geometry: batch1/64heads,128..8192query rows, at most98304combined KV rows,
top128or640 and the prepared scale. Other valid cases—including small decode—
continue through the original fused kernel. Existing reference validation remains
in place. Statistics report actual score-reuse call count and selection identity.
No exception/compilation failure silently selects different arithmetic. Default
is still disabled; no server was started or auto-launch configured.

Manual foreground serving can add `--fused-sparse-attention
--attention-score-reuse` to the existing `scripts/serve.sh` invocation. Invalid
combinations fail before model loading (verified exit2). The bounded prefill
harness also accepts `--attention-score-reuse`, mutually exclusive with its
baseline comparison probe. Uncached TileLang compilation still needs the existing
user-tree rocWMMA include path recorded above; no root installation is needed.

Four CPU selection/lifecycle tests cover default/eligible/other geometry and scale,
disable, atomic preparation failure, dirty-context rejection, provenance and the
compiled-region guard. A random resident3-layer Transformer fixture now has an
optional wide-attention geometry (64heads/512wide, window128, index top512,
512token prefix). Its baseline and enabled runs match prefix logits/features,
draft outputs, prefix cache bytes and three strict decode steps exactly. The
strengthened run also compares a batched MTP verification transaction and final
cache bytes exactly; it exercises rejection/correction (zero accepted draft
proposals), not an all-accept test. Score-reuse counters are0/3 as expected;
small decode and MTP verification retain the old attention path.

These fixture checks load no released model tensors and are not model quality,
64K cache-pressure/concurrency or serving TPS acceptance. The earlier real64K
all-tile comparison remains the source-input kernel evidence; released whole-target
logits/quality/MTP and actual500/10TPS gates remain open. Next investigate the
larger residual projection/attention costs rather than treating an8–9% kernel
improvement as an8–9% model improvement.

Evidence: `attention-score-reuse-selection{,-final}.log`,
`attention-score-reuse-cli-invalid.log`,
`attention-score-reuse-transformer{,-mtp}.{json,log}`, plus calibration/serving
regression logs. The small Transformer GPU jobs exited0 under suite locking/600s
caps; no long prefix pass was needed for control/state qualification.

### Dense projection attribution and a larger compressor opportunity

`benchmark_dense_attention_gemm.py` screens resident BF16 BMM shapes matching
2048-row attention projections: Q `[1,2048,1280] x [1,32768,1280]`, final output
`[1,2048,8192] x [1,5120,8192]`, and8 grouped outputs with M2048/N1024/K4096.
Vendor full-accumulation settings outperform forced Inductor/Triton by roughly
2–4x. The verified repeat inspects selected wrapper launches/kernel source hashes
and rejects external GEMMs; it is not an eager-versus-compiled labeling guess.
Vendor effective rates are roughly15–19TFLOP/s (grouped timing varies13–16);
these are2*B*M*N*K/time BF16 GEMM rates, not advertised INT8 TOPS or model speed.
No vendor replacement is justified by this screen. Inputs/outputs are BF16;
source FP8 expansion/QAT and layout preparation are outside this raw comparison.

The prefill harness adds `--attention-projection-timing` under operator timing.
Nested module records include input shapes, dense-cache builds and stream spans.
An actual native64K first-three-layer probe with the new score-reuse option exits0
in27.194s, with96/96 eligible calls selecting it. Layer2 spans:

| Region | GPU stream span s |
| --- | ---: |
| Attention parent | 6.976 |
| Indexer (nested) | 1.591 |
| Q low-rank projection | 0.098 |
| Q norm | 0.014 |
| Window KV projection/norm | 0.077 |
| Full Q projection,32calls | 0.263 |
| Grouped output,32calls | 0.688 |
| Final output,32calls | 0.362 |

Projection/norm children total about1.50s; this does not account for the whole
parent. Do not sum nested regions with their parent or treat stream spans as
exclusive kernel time. First-use compiler graphs still appear; this is attribution,
not a warmed model TPS result. No500/10 acceptance is claimed.

Source inspection identifies another path: ratio>1 compressor projections use
BF16-stored checkpoint weights but F32 inputs/outputs for pooling. Their current
`Bf16Dense` adapter executes native independent-row dot kernels, not the large
vendor GEMMs screened above. CPU reading confirms both actual layer2 wkv/wgate
weights are BF16 `[512,5120]` (not genuine F32 weights that can be casually rounded).
The official compressor first receives BF16 hidden values and widens them to
F32; a structured adapter can preserve that BF16 origin without losing values,
while retaining F32 projection outputs/pooling. Arbitrary F32 inputs must never
be silently rounded to fit the optimized operator.

`check_compressor_projection.py` uses those two real matrices and8192random
BF16-origin rows. Native F32-input/F32-output projection versus existing fixed
128-row Triton BF16-input/F32-output operator:

| Projection | Native | Tiled candidate | Output NMSE |
| --- | ---: | ---: | ---: |
| wkv | 173.315ms | 10.878ms | 5.48e-11 |
| wgate | 168.207ms | 10.547ms | 6.08e-11 |

Candidate single-row replay at0/127/128/8191 is exact relative to its batched
output. F32 outputs are preserved; different accumulation order means this is
not bitwise old/new equality or a quality approval. This roughly16x operator
opportunity is a better priority than further tiny raw GEMM tuning. Next build
a compressor adapter preserving original BF16 input, F32 pooling and cache-tail
semantics; use the same fixed projection arithmetic across prefill/decode to
avoid MTP batch-dependent state. Qualify pooled/quantized KV, target and rollback
replay before selecting a default. No compressor runtime change is made yet.

Evidence: `dense-attention-gemm-{screen,verified}.{json,log}`,
`native-64k-projection-attribution.{json,log}`,
`compressor-source-bf16-representability.log`, and
`compressor-projection-screen.{json,log}`. Raw GEMM/compiler and compressor tests
use random inputs and no full-model load; only the single three-layer attribution
probe loads the model. All completed successfully under the suite lock/600s cap.


### Compressor projection checkpoint and project review

An opt-in `--compressor-projection bf16_triton` adapter now retains source BF16
weights and F32 pooling/output where required, preserves source state owners,
and selects only at clean context boundaries. Calibration records its identity;
compiled-math selection is mutually exclusive. Default remains off.

Actual-weight state/continuation tests pass; small ratio2 Transformer MTP
accept/reject/rollback and two-context isolation pass. Three selection tests,
four calibration regressions and sixteen serving regressions pass. Preserved
fixture/harness failures are not passing evidence. Quantized-output comparison
is not bit exact (NMSE up to about7.5e-6 in the tested large case), and no
global quality approval follows.

`records/native-64k-fixed-compressor.json` completes only the first3layers:
24.654s versus27.194s previously; layer2attention4.496s versus6.976s. First-use
compilation remains in these measurements; no full-model TPS or peak-memory
improvement is claimed. See `PROJECT_REVIEW.md` for the decision checkpoint:
freeze further narrow optimization and establish one current end-to-end baseline.


### Current suffix admission clears the old repeat limitation

After the complete benchmark/profile checkpoint, existing suffix execution was
retested before further kernel work. `records/suffix-current-stable-small.json`
passes exact full/suffix/full-repeat features, logits, buffers, MTP seed/draft and
three continuation positions using random native-format weights, stable priority
selection and fused index scores. This is a small component test, not released
model quality or throughput.

The current released native1024-token full/suffix/full-confirm comparison also
passes its provisional numerical screen: suffix TV0.00001618/0.00010701/0.00031468
at prefill plus two teacher-forced decode positions; full confirmation is exactly
TV0 at all three. Non-window request buffers remain exact. This clears the old
repeat failure for this tested configuration; it does not isolate one causal fix
or prove long-context/task quality. Current HC, packed routed execution, score
reuse and compressor modes are enabled; compiled indexer QAT is deliberately
excluded to isolate scheduling. Per-mode timings have unequal cache loads and
are not controlled speedups. The former failed evidence remains intact.

A matched current64K suffix diagnostic is now justified, bounded to600s and
explicitly distinct from full quality/MTP/multi-stream acceptance.
