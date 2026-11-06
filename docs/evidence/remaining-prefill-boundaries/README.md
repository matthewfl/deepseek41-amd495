# Remaining prefill launch/materialization boundaries

Source and offline trace audit only; no kernel/runtime changes, build or GPU run. This does not revisit the integrated output-A strided conversion or closed dense-library controls.

## Scope and ceiling

The requested `four128k-reuse-diagnostic-v1/analysis.json` brackets1166.460148s, GPU union1072.650024s and uncovered93.810124s. `docs/prefill-stage-ledger.md` uses the subsequently finalized1164.114s/450.375TPS window. Keep these slightly different clips separate. The attached census uses the exact requested JSON bounds and hashes both JSON and kernel CSV. Its event durations are active-kernel sums, not physical bandwidth or critical-path attribution.

Conversion~65s, HC~40s, normalization~28s, copy/fill~30s: these are real computations and transfers, not all redundant. Even deleting the entire ledger other-GPU185.377s plus uncovered92.936s would only reach~592TPS, and is impossible because necessary work remains. No materialization proposal here closes the639.8s gap to1000TPS.

## Largest exact fusion opportunity: HC post → collapse + next HC-input normalization

This independently confirms the existing `hc-f32-pipeline-audit`; it is a concrete transaction-boundary proposal, not a new claim that the old small-token HC kernel solves bulk prefill. Current actual symbols:

|Operation|Calls|Rows from actual gridY|Kernel seconds|
|---|---:|---:|---:|
|HCpost vec4|10440|21217984|16.974783|
|HCcollapse|10768|21726208|10.501216|
|HCpre working mix|10688|21725888|9.589194|
|All unweighted RMS1024|11282|not all HC|19.902438|

```mermaid
flowchart LR
 R[Canonical F32 HC input R] --> N[RMS R: unchanged reduction]
 N --> M[True F32 fn GEMM: 20480 to24]
 M --> S[Sinkhorn and split24]
 R --> P[HC post with block output and split]
 S --> P
 P --> RP[Canonical F32 R next: four planes]
 RP --> C[Collapse using PREVIOUS pre coefficients]
 RP --> NN[Next HC RMS over20480 columns]
 C --> PN[Projection RMS and existing BF16 or FP8 input conversion]
 NN --> NM[Next true F32 coefficient GEMM]
```

Actual sites: `ds4_define_prefill_hc_pre` in graph.cpp~8260 builds RMS→F32fn GEMM→HCpre, while staggered hidden input uses a separate collapse with previous coefficients. `ds4_hc_post_vec4_kernel` in ds4-hc.cu398 writes all four canonical F32 planes. `ds4_hc_collapse_kernel` at631 separately reads them; its exact noncontracted product/add tree is `(v0+v2)+(v1+v3)`. Next RMS reads those planes again. `deepseek4_finish_adaptive_prefill_layer` separates post completion/canonical publication from the next prepare graph, so the optimizer cannot currently fuse across this owner boundary.

A fused producer can preserve and write each separately rounded post F32 value, compute the same collapse, then perform the next HC RMS with exactly the original1024-thread `col=tid+j*1024` accumulation and block reduction order. It must materialize F32 multiplication results before following conversions/FMA. Keep trueF32fn GEMM intact; moving RMS scale outside its dot changes elementwise rounding. Keep canonicalR: other HC consumers and state snapshots require it. Leave BF16/FP8 activation/hidden edges unchanged. The existing six-operation small-token fused kernel requires F16fn/MMVF and is NOT interchangeable with the actualF32/T2048 coefficient GEMM.

Per2048-token boundary, F32R is167.772160MB and block/collapse vector41.943040MB. Baseline post readsR+block and writesR; collapse rereadsR; HC RMS rereadsR twice and writes normalizedR. Reusing computed post values could avoid at most threeRread passes =503.316480MB/boundary. Applied only as a source upper model to the21217984 actualpost rows, this is5.214TB logical reads, NOT measured DDR bytes or guaranteed time savings. Different row counts prevent treating every collapse/norm as a matched boundary.

Absolute active-time envelope post+collapse+ALL unweightedRMS is47.378438s. It includes non-HC RMS and necessary arithmetic, so total elimination is impossible. Illustrative2×of this entire envelope plus deleting proven dead workingmix9.589194s saves33.278413s: only~463TPS under this JSON clip. Actual gain will be smaller unless owner/API savings are separately demonstrated.

### Required small gate before changing transactions

Build one real-shape2048-row post→collapse→RMS→F32mix→split pipeline, reference versus one fused producer; compare canonicalR, collapse, normalizedR,24F32mix values and split FULL bitwise, not just logits tolerance. Include extreme nontrivialF32 inputs, previous-vs-own coefficient distinction, in-place/borrowed aliases, tails and canaries. Check actual resources and complete pipeline time including owner/copies. If useful, review one explicit interface: retained exact normalizedR/collapse memo, or a typed pending-post transaction consumed by next prepare. Four retained normalizedR planes cost671.089MB; not free and must fit the same phase ledger. A pending post must retain oldR/block/split until all consumers, flush before cache import/cancel/snapshot, and cannot falsely publish canonicalR early. No replay/recomputation of attention/FFN.

The independent audit already proves pre_mix working5120 output is dead in staggered bulk paths; split24 remains live. Eliding just that pass can save at most9.589s (~0.82%wall) and about2.225TB logical reads+writes here. Keep explicit use/output/alias guards and unchanged fallback. It is a modest elimination candidate, not a reason to change HC math.

## Newly quantified launch boundary: raw SWA ring append

`build_mla_attention` graph.cpp~2910–2930 snapshots the chronological prior raw window first. Attention consumes that snapshot plus current chunk directly. Persisting only finalSWA128 rows is correct, but the graph emits a separate F32→F16 cast and F16copy per row. Source/destination coordinates are known, and a circular ring tail maps to at most TWO contiguous spans.

Existing `ggml_cpy` backend already supports F32→F16 conversion. A two-span direct F32source→F16ring operation can preserve the exact same F16 rounding once while removing temporary casts/copies and up to256 launch nodes per attention graph. Snapshot-before-overwrite graph order must remain; ring wrap, nonzero floor, chunks<128 and no-write/deferral/paged cases require guards/fallback. This is a storage batching/elision, not a new attention kernel. Proposed first gate: model-free exact raw-ring state and subsequent attention output, wrap positions0/127/128 and clipped suffixes, with source canaries and existing F16 rounding test. No implementation authorized here.

Actual HTTP-clipped trace has705788 `cpy_scalar_contiguous<float,__half>` dispatches/1.189460s and731926 grid512copyBuffer dispatches/2.472154s. Sorted by actual kernel start time,700094 half→copy512 adjacencies account2.264724s of globally uncovered gaps;694378 reverse adjacencies account2.239020s. The source pattern and trace strongly support repeated tiny row boundaries, but name/adjacency is not tensor/API correlation: other casts/copies exist. Do NOT infer every call is the raw ring or count the whole93.8s as their overhead.

A loose, deliberately overinclusive elimination envelope for these two entire classes plus their adjacent uncovered gaps is8.165357s (<0.71%wall), not a hundreds-second win. A source per-row byte model isF32read2048+temporaryF16write1024+F16read1024+ringwrite1024=5120B versus directF32read2048+ringwrite1024=3072B, saving256KiB per128-row append. These are logical bytes. The main attraction is reducing~million launch nodes/host graph construction, whose wall effect needs actual combined graph measurement, not multiplying a nominal launch latency by count.

## Other boundaries and remaining uncovered time

The64.97s conversion class includes MXFP8weight→BF16~18.106s andBF16→F32~15.142s plus multiple activation casts. A layer/version-scoped BF16 weight owner reused across four member prepare graphs has a loose fourfold-decoding ceiling13.58s, not all65s. Canonical dimensions make an attention decoded layer~253MB plus~315MB on Engram layers; admission/lifetime/mapped cache context matters. Do not replace current activation precision, infer same-input identity from equal shapes, or resurrect stale26TF/s first-burst dense ceilings. Existing exact-shadow proposal and negative matched native/mapped controls remain applicable.

From `band-analysis.json` host-exclusive phase wall minus GPU union: prepare_member52.274s, packed_compute23.675s, finish_member7.119s; other scopes close the remaining10.74s. These intervals include synchronization/DMA/SDK submission effects and are not proven CPU work. Packed build/allocate/retire together are<0.87s: eliminating graph construction there cannot explain94s. The largest unassigned causal question is prepare submission/retirement and repeated per-node launches, not generic scalar arithmetic tuning. Next already-planned scoped trace should correlate actual HIP/API operations with these boundaries; no additional full model startup or broad dashboard is justified by this audit alone.

## Reproduce

`python3 tools/analysis/prefill_boundary_census.py --run /home/llm-server/ds41-benchmarks/prefill1000/four128k-reuse-diagnostic-v1 --output /tmp/boundary-census.json`; compare with `census.json`. Analysis explicitly clips the requested HTTP window and sorts kernel starts before assigning uncovered gaps. It does not assume CSV dispatch order equals execution order, does not include weight-loading startup, and does not relabel gaps as physical idle/CPU bottlenecks.
