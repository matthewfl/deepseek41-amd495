# Production MTP biased-shortlist qualification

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
