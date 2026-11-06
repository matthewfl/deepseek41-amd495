# Projection/indexer/attention edge fusion: no qualifying large new proposal

CPU/source audit only: no build, GPU, prototype or production edit. The current
untraced preparation graph executes for368.804s, but its timer includes dense
projections, indexer, cache writes, conversions and attention. It is not an
isolated attention service budget. The1000TPS gap is396.110s; the examined edge
elisions do not supply an evidence-backed large architecture toward that gap.

**Decision: no new proposal meeting the requested substantial (~30s or larger)
credible whole-run opportunity.** A larger rewrite cannot be justified by
adding broad conversion classes to unrelated kernel time.

## No repeated shared projection to delete

`deepseek4_graph.cpp:2478–2513` produces Q_A and its RMS once. Its
`normalized_q_lora` is reused as `qr` at2814 and passed to the indexer builder
at3156. The model's Q_B and indexer query matrices are different projections:
32768 versus4096 output dimensions, and indexer query then undergoes its own
RoPE/Hadamard/FP4-QAT decision path (`deepseek4_build_indexer_topk:2195+`). A
single concatenated GEMM could share reading qr but does not eliminate dots;
indexer work occurs only on designated source layers and clipped rows. It
cannot be treated as40identical full-query projections.

The shared selection carrier already passes selected history between consumer
layers. The narrow score->CONT->top-k copy was removed and independently
qualified in `indexer-direct-topk`. Candidate-only exact scoring is a different
component path, but the corrected actual causal plan limits its deletion to
about4.5% of indexer dots, not half of the entire model. Reopening that source
union experiment is not a new large projection-edge opportunity.

The current fused64 consumer already performs QK/softmax/PV from one staged KV
row without materializing global scores or probabilities. A proposal to remove
those intermediates would describe the obsolete two-pass reference. Different
queries have different scores and softmax weights: combining their exact
attention into one shared sum would change semantics, not eliminate an
accidentally repeated projection.

## Strongest distinct narrow edge: Q_B storage roundtrip

The wide MXFP8 backend (`ggml-cuda/ggml-cuda.cu:2663–2715`) computes BF16-input,
F32-accumulation, BF16-output GEMM and promotes its output into graph F32 storage.
For Q_B, fused attention then calls `pack_q` (`fattn.cu:3947`): read F32, apply
optional forward RoPE in F32, round to F16 and transpose into consumer layout
(`fattn-ds41-two-pass.cuh:13–20`). DS4.1 has no extra Q-head RMS between those
operations. A typed BF16 producer->pack edge could preserve every numerical
rounding while skipping the F32 promotion/materialization. This precise edge
was not found as a completed prior control; that alone does not make it large.

At2048queries×32768dimensions, existing promotion plus pack names:

| Source-level main tensor movement | MB, decimal |
|---|---:|
| BF16 read + F32 write from promotion | 402.653184 |
| F32 read + F16 write from pack | 402.653184 |
| Total current bridge | 805.306368 |
| Direct BF16 read + F16 write, keeping RoPE/layout work | 268.435456 |
| Logical traffic removed | 536.870912 |

These are requested source tensor bytes, not DDR bytes, cache misses or a
latency prediction. The direct pack must still implement the existing F32 RoPE
and F16 rounding/layout. Alternatively folding it into a vendor GEMM would
need a supported custom epilogue or replacement GEMM, for which there is no
retained positive performance evidence.

In the completed older497.182TPS trace, **all** Q-pack calls cost15.034132s and
**all model BF16->F32 promotions** cost14.878395s. Even pretending both classes
vanish gives29.912527s. That bound overcharges the proposed edge: many promotions
belong to output projections/shared FFN/Engram and cannot be deleted by changing
Q_B, and the pack's RoPE/layout work remains. It therefore does not establish a
new >=30s saving, much less a major share of396s. These older seconds are not
rescaled onto the latest untraced368.804s graph timer.

## Other tempting bridges do not establish a larger shared pass

- Output-A->output-B (`deepseek4_graph.cpp:2576–2607`) has eight different
  weight groups followed by a different low-rank matrix and an intervening BF16
  rounding boundary. Multiplying weight matrices offline would remove that
  boundary and alter arithmetic. A typed BF16 intermediate could remove
  promotion/reconversion and an F32 permute/CONT, but does not delete GEMMs.
  The2048×8192 intermediate's cast roundtrip names201.326592MB outside GEMM;
  eliminating it is a specific potential byte saving, not the whole44.406s
  output-A GEMM budget. Actual role-scoped conversion seconds are not retained.
- The existing output-A strided BF16 converter already removes eight pitched
  packing copies per operator; its full numerical/API control and integration
  are recorded in `ggml-output-a-strided` and `output-a-strided-convert`.
  Proposing that same packing removal again would duplicate completed work.
- Attention-output F32->output-A BF16 staging is another materialization edge,
  but preserving F32 normalization/inverse-RoPE then BF16 rounding still needs
  its computation. The existing inverse-RoPE consumer epilogue passed numerical
  checks and failed the primary2048 performance comparison. A new dtype-only
  bridge has no measured role-specific ceiling; assigning all consumer80.618s
  to its output stores is unsupported. Current profiles show internal matrix,
  LDS and barrier work too.
- Entire generic+vector F32->BF16 conversion population is26.894s and all
  BF16 promotions14.878s in the old trace. Their41.772s sum includes unrelated
  router/shared/Engram/HC-adjacent callers and required normalization edges;
  it is not the removable cost of one coherent projection/attention chain.
  Likewise the whole copy/fill class29.043s is not output-A CONT service.

Persistent dense-weight conversion and HC boundary fusion have their own
completed audits/controls and are explicitly outside this proposal. Ordinary
projection packing, new producer rings and Q_B/GU stream overlap are closed.

## Smallest evidence needed if an edge is revisited later

Before investing in a typed multi-operation owner/optimizer rewrite, attribute
**actual conversion/copy dispatches to the eligible producer/consumer edge**
using an existing retained graph/profile or one bounded diagnostic. Capture
operation identity, dtype, shape, stride, consumers and owner lifetime—not
another fullmodel run. The cost must include the surviving RoPE/layout/rounding,
required F32 readers and replacement scratch. Only a complete chain control
can decide whether avoided stores change runtime; logical bytes alone cannot.
Until such evidence proves a large enough component, this audit recommends
no implementation, test or new graph ownership mechanism.

Sources: `latest-dense-role-census`, `fused64-traffic-current`,
`four128k-prefetch-copies-profile/conversion-breakdown.json`,
`exact-attention-indexer-reuse-source-gate`, `ds41-fused64-epilogue`, and current
source anchors above. Those traced populations and the latest untraced wall
partition remain distinct throughout this decision.
