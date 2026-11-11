# Current cached-scale production IQ2 GU ATT

One approved host-only derivative/capture, no device-code rebuild or variant. Hostcompile73383 normal0 in24.67s; SDKcapture61005 normal0 in7.25s; sharedflock released, no further GPU jobs. Artifact `/home/llm-server/.cache/ds41-runs/current-gu-big-production-att-v1`. Generator `bench/prepare_current_gu_big_att.py`; offline analyzers `bench/analyze_current_gu_big_att.py` and `bench/analyze_current_gu_readiness.py` reproduce receipts. Initial generator-path typo stopped source preparation before compilation/GPU; empty source-failure artifact is retained.

Actual production cached-scale selector GPU kernel on synthetic compact IQ2 weights, activations and routes. Native payloads in the full fixture are authentic but do not make the selected compact operands model-derived. Full external1.905GB canonical reference, poison/output comparisons, replay, missing-expert/format guards, immutable weights, restored descriptors/hidden/output and refund all PASS. No precision or tolerance change. Original captured graph/executable/kernel argument storage survive targeted launches and retire before owners. Metadata upload/restore uses the backend stream explicitly.

## Identity and observed scope

Exactly18 matching `mmb_iq2_selector_routed_glu_kernel<128,128,32,64,48,true>` dispatches; selected732 is ordinal18, warm731 is17. Ten retained guard launches explain the difference from the Q2 ordinal8. Same original18×769 CTA grid/block256; traceglobalX4608 is threads. Expert53 has378routes; two full128 descriptors produce36 realCTAs, others sentinel. Sparse-grid event duration is not serving performance.

Object14 SHA256 `c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420` equals the frozen whole object (thus text+notes). Exact selector metadata253VGPR/46SGPR,private0/spill0,LDS55296,wave32,WGP1. SDK reports256VGPR/128SGPR separately. RawATT1,528,096B below64MiB, no overflow/drop/truncation/unknown warnings. Four real observed waves each have5120WMMA,982sentinel waves have0; all begin at exact entry and end normally. All recorded CU1/SIMD0 occupancy events match observed lifetimes. This is not full-device coverage or full-serving residency.

## Current dominant chains

Largest real-wave individual preissue stalls include LDSwait0x518fd4 (`lgkmcnt(3)`), WMMA0x519040, and address increments0x518f7c/80. The latter alone does not prove an address-computation bottleneck: its preissue delay may reflect register/operand dependencies or scheduling. SDK producer frontier for0x518fd4 includes previous executed `ds_load_b128` operand loads at0x5190ac/b4/c8/d0/e4; static address ordering crosses the loop backedge. Do not interpret them as future-time producers.

Current mixedweight wait0x519b30 precedes `flat_load_d16_b16` and a second mixedwait/`flat_load_d16_hi_b16`. Stage-end chain is `s_waitcnt vmcnt(0) lgkmcnt(0)` at0x519200, `s_barrier` at0x519204, `buffer_gl0_inv` at0x519208, then grid/sign extraction/lookups and cached-scale decoder work. This proves the chain is present, not that invalidate or barrier independently consumes the full frontier gap. No new fence/prefetch variant is authorized or justified by these observations alone.

Successful WMMA issue uses emitted time+stall. Per-wave gap p50/p90: within16WMMA51/170ticks; K16transition466.5/603.2; K64transition3728.5/4900. Four-wave same-stage predicates use actual ordinal/64, not inferred time alignment. During410268ticks all four observed real waves are inside the same K64 first-to-last-WMMA core: simultaneous explicitVMEMwait0ticks, simultaneousLGKM-or-WMMA preissue5964. That predicate intentionally excludes cross-stage decoder frontiers. Across775385ticks with all four inside their WMMA cores (possibly different K stages), simultaneousVMEM25558 andLGKM/WMMA13144ticks. No-successful-decoded-issue does not mean previously issued execution/memory is inactive.

Largest pooled gap with all four real lifetimes present is5358ticks. All four nextWMMA ordinals are3008/mod64=0/stage47; next successful instructions are stage-end branch or`buffer_gl0_inv`. Full per-wave context and other gaps are in readiness.json. This establishes current stage-frontier synchronization on the sampled SIMD, not all-WGP starvation. Sentinels/sparse scheduling and only four observed real waves bias extrapolation; old captures have different populations, geometry/context and code. Raw17tick operand-ring cadence and this per-wave51tick median have different scopes and cannot supply a hardware-utilization ratio.

## Decision

The current bottleneck is not established by stale pre-cache ATT: this exact capture supplies the updated frontier. It supports separating K64 decoder/handoff frontiers from LDS/WMMA-core delivery in any future diagnostic. It does **not** isolate a new independently removable large population. Earlier exact prefetch/wait-removal, local-fence rings, wide-query reuse and operand-delivery negatives remain relevant; do not repeat them from these waits. Next causal measurement, only if prioritized, would need an unchanged-current-kernel control that removes one named frontier obligation while preserving math/resources/coherent synchronization and measures complete GU. No such safe substantial mechanism is established here. Stop after this capture; no speculative kernel follows.

All times above are raw shader ticks: frequency0 is not calibratedcycles/ns. Wave stall sums overlap and are never wall fractions, DDR bandwidth or globalidle estimates.

## Exclusive phase partition (2026-11-11)

The [phase partition](phase-partition.json) separates each complete real wave
at successful WMMA issue timestamps: entry, each K64 first-to-last WMMA core,
the 79 interstage frontiers, and exit. All 5120 WMMA/wave, lifetime sums and
the disjoint selected-SIMD union close. It reuses the original four-wave
capture, without another GPU run.

| Phase | Sum of real-wave lifetime | Fraction |
|---|---:|---:|
| Entry |62,937 ticks|1.90%|
| Matrix cores, including their operand/control work |1,865,398 ticks|56.21%|
| Interstage frontiers |1,240,612 ticks|37.38%|
| Exit |149,610 ticks|4.51%|

The exclusive selected-SIMD union is 829,654 ticks: all resident real waves
are in matrix cores for 49.44%, all in frontiers for 31.58%, mixed core/frontier
for 12.44%, and an entry/exit is present for 6.54%. A frontier is not a measured
idle interval: decode, LDS publication, synchronization and issued work can
be active there. Matrix cores are also not pure arithmetic utilization.

This is a concrete discriminator for proposed overlap architectures: addressing
frontiers alone leaves the larger matrix-core population intact. Even an
illustrative deletion of all per-wave frontier time gives only 1.597x on that
wave-time accounting, before any replacement cost; this is not a device-wall
upper bound because a new schedule can change residency and instruction overlap.
It supplies no supported 2x whole-FFN forecast. A subsequent proposal must
explain both operand/control delivery within cores and stage handoff, rather
than reuse the largest wait as if it represented the whole gap.

Reproduce offline:

```sh
python3 bench/analyze_gu_phase_partition.py ~/.cache/ds41-runs/current-gu-big-production-att-v1/capture/ui_output_agent_64924_dispatch_732
```

## Fence-chain refinement (current trace, not ring inference)

[Boundary receipt](stage-fence-frontier.json), reproduced by `bench/analyze_current_gu_fence_frontier.py`, restricts316real-wave transitions to instructions between consecutive K64 stages. At pre-overwrite0x519200 (`vmcnt0/lgkm0`) accumulated decoder preissue stall is only632units/316hits;0x519204 barrier has0 and0x519208 invalidate105. This does **not** establish a large outstanding nextpacket VMEM drain here. Post-decode LDS drain0x518ba4 contributes24967; subsequent barrier field5/invalidate164. Barrier rendezvous can delay the following instruction without appearing in the barrier's own stall field: stage47wave51 barrier successfully issues562091 but following invalidate issues562566. Its nextWMMA is569334. The frontier contains synchronization, actual decode/LDS instructions, delivery and scheduling; no independent allocation of these7305ticks follows. Presence of a global fence and invalidate is a legality/audit question, not proof of a large removable cost. No ring-local-fence result is transferred to this canonical path.
