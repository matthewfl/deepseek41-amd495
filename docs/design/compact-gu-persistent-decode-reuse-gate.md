# Persistent compact GU decode reuse: source gate

CPU/source/retained-evidence only. No implementation, compile or GPU job. There is no supported new ≥2× component proposal from a persistent grouped schedule alone.

The canonical fused helper is `runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu`, `mmb_tile_gemm_glu` (around551 onward): BM128/BN128/BK64, two128-channel weight planes, eight waves and128 F32 accumulator words per consumer. Each decoded K tile already serves128 routed query rows. A fresh output-column CTA repeats the codec; keeping that CTA alive does not retain its full-K weights. Gate/up alternation and next raw-packet prefetch are already present. Retained ATT establishes decoder/operand dependencies, not their additive wall-time shares.

## What persistent reuse must retain

For one128-channel G/U panel at K5120, original IQ2 storage is `2*128*(5120/256)*66 = 337,920B`; canonical decoded BF16 is `2*128*5120*2 = 2,621,440B`. Neither fits64KiB workgroup LDS. The current K64 weight tile uses36,864B including stride72; current B tile adds18,432B. A persistent CTA can therefore retain a K tile or its output accumulators, not both the full weight panel and arbitrary query outputs.

There are three concrete loop/ownership choices:

|Schedule|Removed repeated work|New necessary cost|
|---|---|---|
|N-major persistent CTA, finish one output tile at a time|Launch/descriptor overhead only|Same K reread/decode for every N tile; no substantial codec saving|
|Keep two N tiles' accumulators live while sharing each decoded K tile|About half codec for paired full tiles|256 accumulator words per fused-GU thread before operands/addresses, or redistribute across twice as many waves; this is the wider-BN resource tradeoff|
|K-major CTA, visit multiple N tiles and save partial sums|Potential once-per-panel K decode|Store/reload F32 gate/up accumulator planes between K steps, extra synchronization/ownership and much larger instruction/traffic population|

For the third choice, each128×128 tile has131,072B of F32 G/U state. With80 K64 stages,79 interstage save/reload boundaries add `79*2*131072 = 20,709,376B` per output tile. At four N tiles, saving three encoded-panel reads removes only1,013,760B while adding82,837,504B of partial-state traffic. These are logical transfers, not DDR. Cache residency does not remove their instructions, dependencies or preserved ascending-K accumulation requirement. K splitting/reductions would change that numerical contract.

Decoded global staging avoids partial sums but writes/reads the2.62MB BF16 panel and needs a coherent owner/producer-consumer schedule. That is expanded-weight materialization, not free LDS reuse. A small cache-resident global ring bounds capacity but does not eliminate those transfers or protocol/decode capacity; see [split-kernel budget](iq2-split-kernel-tile-ring-gate.md). Cross-workgroup LDS sharing is not provided by this workgroup-local protocol. Keeping a CTA resident is not a portable scheduling guarantee for a separately queued producer.

## Existing controls cover the apparent escape routes

* [BM256/BK32 source gate](compact-gu-bm256-bk32-gate.md) shares B over more output channels; it does not amortize a weight decode over more N tiles. Matrix/codec work persists and stage barriers double. No timing rejection of that exact unbuilt geometry is claimed.
* [BN256/NT512 gate](compact-gu-bn256-nt512-bk32-assessment.md) redistributes larger N across more waves, retaining128 accumulators per wave. It needs new descriptor ownership and does not establish higher residency. [Measured wide GU](../evidence/iq2-wide-gu/README.md) reduced codec VALU substantially but gained only about1.12–1.15× in its specific control.
* [Consumer-B ATT](../evidence/iq2-consumer-b-att/README.md) and [single-projection ring](../evidence/iq2-single-projection-ring/README.md) already test cross-wave decoder/matrix separation with shared activations. Correct low-register single projection still loses fair complete GU timing4.98885→5.64480ms, including both projections and the canonical activation edge. These are not evidence that every persistent algorithm fails; they rule out presenting the same handoff or reduced accumulator idea as untested.
* [Matched vendor expansion](compact-gu-post-calibration-decision.md#vendor-bf16-expansion-is-also-already-tested-coverage-correction) charges canonical expansion/gather and original activation edge; at Q1024 even excluding expansion/gather the library pair does not beat compact. Merely grouping channel panels does not remove expanded bytes.

## Opportunity bound, with scopes preserved

The85 selected route histograms contain24,744 compact BIG128 tiles across10,137 expert observations. Ideal once-per-expert codec reuse removes59.03% of those repeated tile decodes; pairing removes38.22%. This is selected-band coverage, not a full-run time census. It is not59% removable kernel time.

The parent-reported same-kernel bypass removes about92% of otherVALU yet only30.31% of kernel wall in its matched diagnostic. Even total deletion of that measured bypass cost would correspond to1/(1-.3031)=1.435× there; scaling the cost by the59.03% repetition fraction gives an optimistic illustrative1.218× before new ownership/traffic/control. This multiplication is a conditional model, not an empirical upper bound: different schedules can change overlap, clock and resource pressure. It nevertheless supplies no positive ≥2× budget. Raw WMMA34TF or earlier varying-operand45TF receipts have different operand/clock scopes and cannot fill the missing causal budget.

Decision: close persistent-CTA-only reuse as a justified next prototype. The concrete missing evidence would be a schedule that retains multiple N outputs or decoded panels with a measured resource/traffic cost below the above alternatives and removes a demonstrated complete-operation cost large enough to matter. Existing wave wait counts, ideal cache residence and raw WMMA peaks do not establish that. No new kernel, wider chronological cohort or expanded resident model owner is recommended.
