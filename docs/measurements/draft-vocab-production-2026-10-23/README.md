# Production MTP biased-shortlist qualification

Later scalar-confidence compatibility is documented in [the confidence follow-up](../shortlist-confidence-2026-10-24/README.md); the exclusions and fallback measurements below describe the original qualification.

Opt-in `LUCE_DS41_DRAFT_VOCAB_CANDIDATES=1024` or4096; default0. It shares the
target's existing immutable packed vocabulary and original BF16 head. No new
checkpoint, weight owner, target arithmetic, verifier acceptance threshold or
sampling distribution is introduced. Packed-table absence/unsupported backend or
shape falls back to the full draft head. Call-site policy explicitly excludes
sampling, approximate acceptance, acceptance audit, confidence, margins and full
logit requests. CPU policy fixture passed all64 exclusion combinations in root's
native build. Cache identity includes the packed tensor and candidate count.

The optional bias participates in both binary shortlist selection and original
BF16 reranking. A narrow `ggml-ds41-vocab.h` declaration avoids changing core
ggml.h. Scratch remains graph-owned. Startup MTP sizing enumerates both candidate
counts alongside full-head variants; packed weights are external model storage.

## Native component validation

Root built the production backend, then an isolated `dspark_head.cpp` object with
the final CONT fix was linked against those exact libraries for the screen. All
builds and GPU runs used exclusive ds41-gpu.lock; no full model was loaded. A
single GGML weight owner contains the original head, W1/W2 and packed table.
The small standalone owner reads Markov tensors from their GGUF ranges rather
than constructing a model backend.

Production `dspark_markov_correct_greedy_chain_fused`, including MMVF reduction,
Markov dependencies, pinned staging and ID readback, supplies both oracle and
shortlist results. The real capture's seed5 and hidden rows0..3 yield identical
q5 chains `[5,23249,12873,271,666]` for OFF,1024 and4096; q2/q3 prefixes match.
Only one captured block/four unique proposal depths was tested. This does not
establish broad proposal recall or end-to-end accepted tokens/TPS.

Synthetic q2/3/5 uses a strict base-score loser promoted by Markov bias and an
alternating chain `[3,4095,17,4095,17]`. This catches omitted bias in either stage
and out-of-order typed ID transport. Same-mode cache reuse,1024→4096→OFF toggles,
confidence-output fallback (all0.5) and margin fallback match the full head.

The first multi-depth screen exposed scratch-backed ID view corruption
(0x7f7f7f7f at q3). Each ID now crosses an explicit four-byte GGML CONT node before
its scratch can be reused. Updated synthetic and real screens both exited0.
The common runtime/sizing graph builder includes this materialization in admission.
No global allocator change or retention of whole scratch outputs was needed.

| Production q3 fused component | Mean wall ms,20 warm calls |
|---|---:|
| Full BF16 head |6.371366|
|1024 candidates |2.084901|
|4096 candidates |2.534696|

Controlled savings are4.286465ms (3.056x) and3.836670ms, respectively. Timings
include Markov bias, host staging and readback, unlike the earlier kernel-only
screen. They exclude initial weight loading, packing and graph warmup. This is a
component result; final greedy quality relies on unchanged strict target
verification, and full-model acceptance/performance remains to be measured.

Reproduce after native build:

```
flock /home/llm-server/.cache/ds41-gpu.lock build/server/ds41-bench-draft-vocab
flock /home/llm-server/.cache/ds41-gpu.lock build/server/ds41-bench-draft-vocab \
 /home/llm-server/llm-lab/cache/hnsw-vocab/capture-v1/head5120.bf16 \
 /home/llm-server/.cache/ds41-runs/speculation64k-draft-capture/hidden.f32 \
 state/prepared/e5dfeb3dfd5d252fd28da07ca39023f6f27dd1baf8a9d6a7c70f72e80ad8b22e/ds41-mtp-native-v1/model.gguf 5
```

Raw terminal logs and exact isolated build scripts are retained in
`~/.cache/ds41-runs/draft-vocab-production/`; successful results are copied here.

## One-loaded multi-capture conditional screen

The same benchmark now accepts a multi-capture manifest without reloading weights:

```
build/server/ds41-bench-draft-vocab HEAD.bf16 MTP.gguf --batch CAPTURES/cases/manifest.json
```

Run only under the shared exclusive GPU lock after active qualification terminates.
One complete original BF16 head, BOTH full Markov matrices (W1 and W2,66.19MB each)
and one packed table stay loaded across all cases. Any in-graph alternate chain
therefore accesses initialized W1 rows. No per-case checkpoint/model loads occur.

For each observed proposal depth, the previous ID is the actual recorded seed or
preceding proposal from that capture's verification line. Hidden shape, success,
manifest position, first recorded proposal and noise/seed alignment are validated.
The primary conditional recall never recursively substitutes a new full-head
teacher path. A q3 run records two proposal IDs;32 such captures therefore yield
64 observed-depth samples (32 each at depths0/1), not128. Unobserved hidden rows
are excluded from primary recall.

The production fused full-head oracle is cross-checked against a second graph
using the same GGML head/Markov operations and shared immutable weights. The latter
reads full corrected logits to compute each shortlist proposal's exact full-head
rank, with lowest-ID tie breaking. JSONL reports conditional top1 matches for1024
and4096 and whether1024 reproduces the actually recorded proposal. Summaries group
by candidate count/depth. One separate20-call timing sample per mode uses the last
complete captured block; no20-repetition timing loop runs per recall case.

## Recorded 32-case screen

Terminal exit0 under exclusive flock, with32 completed cases from
`decode17-normal-split5-draft1024-q3/captures/cases/manifest.json`. Both complete
Markov tables and the original head/packed table stayed resident once throughout.

| Candidates | Depth0 | Depth1 | All observed proposals |
|---|---:|---:|---:|
|1024|32/32|32/32|64/64|
|4096|32/32|32/32|64/64|

The1024 path reproduced all64 actually recorded proposals. Every returned
shortlist proposal ranked1 under full production BF16+Markov logits; no failure
ranks occurred. The independent full-logit graph agreed with the fused full-head
oracle on every observed depth. These are conditional proposal-recall samples
from32 related continuation captures (nine distinct previous IDs and16 distinct
full-head winners, positions65745–66308), not a broad distribution guarantee and not
an end-to-end quality result. No unobserved depths enter the counts.

One separate20-warm-call sample on the last full captured block measured q3 fused
component wall6.386257ms OFF,2.139142ms with1024 (4.247115ms saved,2.985x), and
2.546522ms with4096 (3.839735ms saved). No timings were repeated20times per case.
Raw results are `recall-32-cases.jsonl`; terminal logs remain in
`~/.cache/ds41-runs/proposal-recall-batch`.

## q4 counterfactual without a target run

A q3 verification already computes `tgt_am[2]`: the exact next-token bonus after
`[seed,p1,p2]`. On cases where both recorded proposals match, the third MTP query
(hidden row2, actual previous ID p2) can be compared against that observed bonus.
The new proposal was not generated during the recorded q3 run; this is an exact
conditional counterfactual, not an observed q4 throughput/acceptance measurement.

Across32 related captures, q3 matched-prefix histogram is0:1,1:2,2:29. Both1024
and4096 third-proposal candidates match the existing target bonus27/29 times on
eligible cases. Hence the local mean output count would change2.875→3.71875;
q4 breaks even if its complete round costs less than1.293478x q3. Primary q3
conditional recall/reproduction still passes64/64. One bounded batch rerun exited0;
no target model/backend was loaded. Raw conditional rows are in
`q4-counterfactual.jsonl`.

This continuation cohort is much easier than the measured cold workload. Earlier
real width-grid outputs/round were2.032(q3),2.333(q4),2.423(q5), corresponding to
only14.8%/19.2% more output than q3. q5's fourth target result is absent from the
q3 verification log, so the available captures cannot qualify its extra depth.

Existing current split5 attention fixture at64K averages roughly0.1375ms/layer
for q3,0.190ms q4,0.215ms q5: about2.1/3.1ms extra over40 layers. The FFN pipeline
fixture measures q3=1.015989ms and q5=1.635657ms per layer for disjoint compact
routes; a linear q4 interpolation adds12.4ms over40 layers, explicitly an estimate,
not a q4 measurement. Query-B's existing q3/q4 timings0.191/0.224ms add another
1.32ms over40 layers on that matrix alone. Other dense matrices and one extra
shortlist column also cost time. Current q4 therefore merits an actual normal
trial; these bounds do not establish17TPS and do not justify preferring q5.

## Follow-up feature-contract source audit

No new conditioning defect was identified. Fused target capture takes mean HC
streams after layers36/37/38 and concatenates them in token-major capture-layer
order. These are the official pre-layer37/38/39 boundaries; no Engram update
intervenes there. Request progress pushes only committed seed/prefix columns,
leaving the corrective/bonus token pending. The projected128-row context cache
appends accepted features with positions `committed-n_new..committed-1`.

The seed-plus-mask block, first hidden row predicting proposal1, and previous
proposal IDs indexing Markov W1 agree with supplied `inference/model.py`.
Confidence consumes pre-output-normalization HC collapse; vocabulary consumes
its normalized state. Current REFERENCE_LINEAR=1 and INPUT_RMS=0 match the earlier
qualified profile. REFERENCE_QAT=0 does not suppress attention QAT when reference
linears are enabled: the source uses an OR gate.

Earlier independent official-reference evidence already matched325/325 greedy
predictions on65 captured windows and62/64 first target predictions for both
native and reference. This audit does not rerun that numerical comparison or
extend it to cold low-acceptance rounds. Documented residual expert activation
arithmetic differences remain. The32 easy continuation captures and their64
head-recall samples cannot identify the cause of cold~56% acceptance. A useful
next correctness diagnostic would capture an actually low-acceptance cold round
and replay its identical features/noise through the existing official-reference
screen, rather than modifying feature boundaries or numerical flags speculatively.
