# CPU-only audit: four independent speculative triples

No GPU execution or kernel changes. Source audit against c3afa47, 2026-11-04.

For four independent streams with three rows each, six repeated experts per
stream and disjoint expert sets across streams, the group histogram is 24
experts x3 routes, totaling72 routes. The favorable previous full-overlapq12
case is six experts x12 routes. The former therefore needs four times as many
expert pipelines/weight decodes as the latter, despite identical route count.
Multiplying full-overlap bulk2.13ms by4 gives8.52ms as a rough scaling estimate,
not a measurement; it does not support replacing the ~4.5ms wide route GEMV.
Actual routing reuse must be measured rather than assumed from same-stream
adjacency.

Current exact path: ds41_batched_mixed_ffn.cuh launch_batched_impl dispatches
compact_gate_up with grid.y=route and route_q2_k_four_rows likewise. The latter's
four rows are output coordinates, not four query tokens. Repeated expert IDs
have independent packed weight traversals; hardware cache reuse is possible.

Current bulk: mmb-ds41-bulk.cuh189 groups routes on GPU,198 builds expert
column descriptors,212 runs compact paired gate/up on BN64 tiles,227 runs Q2
down on BN64. Weight tiles are already shared across each expert's three rows.
mmb.cu's jact skips inactive16-column fragments. Accordingly BN64→16 does not
remove the native WMMA minimum16: useful occupancy is3/16 for realistic triples,
versus12/16 in full-overlapq12. Prior BN16/32 fixtures rejected these alternatives
and already used the production prefetch/K16/short-A flags.

There is no existing drop-in IQ2/Q2 exact three-column reuse kernel without
matrix padding. Grouped MMVQ's type policy (mmvq.cu590) excludes both formats;
its explicit weight-reuse specialization (1057) is FP4FAST only. Neither admits
adaptive mixed pointer/format payloads simply by changing a dispatch flag.
Previously tested scalar BN2/4/8 grouping preserves Q8_1 edges but regressed
even the favorable full-overlap case; re-running that design for triples is
not a credible2x candidate. Hybrid GEMV-for-small/MMB-for-large occupancy can
avoid sparse-bulk regressions, but all groups of size3 remain on GEMV: it cannot
supply a new gain for this topology.

## One distinct existing-engine experiment, with material limits

The existing integer-WMMA MMQ engine is different from the rejected BF16 MMB
engine. mmq.cuh4318 routes IQ2_XXS through load_tiles_iq2_xxs and
vec_dot_q8_0_q8_1_mma;4278 routes Q2_K through its integer MMA implementation
(AMD WMMA branch2569). Canonical independent expert pointers are already
supported at4392/5014 via mmq_args.expert_pointers, with production wiring in
mmq.cu466. The host dispatcher includes a16-column instantiation at5339;
this is also the minimum WMMA granularity. Thus this experiment STILL pads3
columns to16; the potential benefit is integer tensor-core arithmetic plus
weight sharing, not elimination of padding.

A bounded candidate fixture could use existing GPU grouped IDs/bounds and
mixed-format masks; call existing MMQ16 for compact IQ2 gate and up, apply
SwiGLU, then existing Q2 MMQ16 down; native routes retain the current exact
kernel. Test precisely24experts x3 with independent per-stream activations,
including grouping/quantization/combine costs, against current72routeGEMV and
production bulk. A single fixed tile and this topology are enough for a first
rejection; no parameter sweep or production dispatch change is justified yet.

Raw MMQ is NOT edge-exact: IQ2 uses D4 float scales whereas existing Q8_1 uses
half scales; Q2 uses D2S6 with64values/scale rather than32. IQ2's integer-scale
placement and reduction order differ too. Repacking existing IQ2 Q8_1 into D4
could preserve quantized inputs/scales but does not prove arithmetic identity;
Q2 cannot use its existing D2S6 loader unchanged while preserving all Q8_1
edges. Full per-token NMSE/maximum error and downstream model quality would
therefore be required. This is an unmeasured feasibility candidate, not evidence
of a substantial gain or a production-ready exact replacement.

The bandwidth ceiling from sharing all three queries is about3x in the ideal
case (72 independent traversals→24); GU-only reuse cannot deliver2x whole FFN:
compact payload is ~61% gate/up,~39% down, giving an optimistic1.68x whole
pipeline bound if GU alone becomes3x faster. A major2x result needs both dominant
projections to benefit. No audited existing exact path currently establishes it.
