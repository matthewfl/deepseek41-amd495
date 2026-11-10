# Fresh attention/indexer architectural gate — 10 November 2026

CPU-only source/evidence audit; no build, device discovery, GPU execution or
runtime change. Sources were read from the main worktree at `33b0fbc9`;
this document is committed separately in the sizing worktree. **No remaining
substantial architecture is justified by these receipts.** This is an exhausted
evidence assessment, not a hardware roof or proof of optimal kernels.

## Actual current budget

The [fresh receipt](current-four128k-20261110/receipt.json) covers four independent
fresh 131072-token prompts, 1043.475909 s instrumented HTTP wall. Its serial
family partitions close; historical untraced 569.632 TPS remains separate.

|Current component|Kernel-union seconds|HTTP wall|
|---|---:|---:|
|Fused attention consumer|81.089956|7.77%|
|Attention Q pack|14.933201|1.43%|
|Attention inverse RoPE|9.477970|0.91%|
|Other/fallback attention|13.609911|1.30%|
|Indexer scoring|43.150237|4.14%|
|Selection|16.223894|1.55%|
|Total|178.485169|17.10%|

Erasing both families entirely would save at most178.485 s, giving1.2063x on
this trace. Halving both saves89.243 s/8.55%, giving1.0935x. Doubling only the
fused consumer and scorer saves62.120 s/5.95%, giving1.0633x. Even the unrealistic
combination of deleting all Q pack/inverse RoPE AND doubling consumer/scorer
saves86.531 s/8.29%, giving1.0904x. These are subtraction scenarios under this
nearly serial trace, not forecasts for the untraced engine. There is no measured
positive new complete-path gain here from which to form a realistic cumulative
speedup forecast; the supported incremental gain is presently zero.

## Attention: remaining costs are real, proposed removals already tested

Current `fattn-ds41-fused64.cuh` owns one query/all64heads per512-thread CTA,
four simultaneous16-head groups, four D128 partial waves/group. One staged
latent KV row feeds both QK and PV. F16 Q/KV/probabilities and F32 score partials,
softmax/output are retained. No global score/probability planes remain to fuse.

The [exact production ATT](current-production-fused64-att/README.md) authenticates
188 logical VGPR/57632B LDS/private0, 408 complete sampled waves,640WMMA and120
barriers/wave for the full640-key case. Cross-wave F32 score-reduction dependencies
and just-in-time K/V LDS fragments remain. Sampled waits cannot be added into
wall fractions or interpreted as whole-device starvation.

* Duplicate selected-ID lookup/premature packet drain was genuinely removed at
  unchanged resources; [complete operation](fused64-id-hoist/README.md) remained
 20.228→20.240ms. It is closed, not a missing prefetch opportunity.
* [Emitted K/V LDS lookahead](fused64-lds-lookahead/README.md) increased188→197VGPR,
  with unchanged API1-block occupancy and exact outputs; the amended complete
  operation test lost17.9% latency. The earlier192-register gate alone did not
  establish occupancy loss. Do not repeat a QK-only scheduling subset as a new
  major architecture.
* [Actual neighboring-query union](ds41-union-key-first/README.md) has1.2235/1.6118
  dot amplification in measured low/high cases, with only1.069x/0.836x results.
  [Lt compute-only](attention-union-lt-bound/results/README.md) also supplied no
  substantial gain before adapters. Only12 historical64K captures exist; the
  missing128K windows are not assumed identical. Another union experiment is
  unsupported by the evidence presently available.
* [Inverse-RoPE store fusion](ds41-fused64-epilogue/README.md) passed numerics but
  failed primary2048 timing. Splitting four16-head CTAs preserves the41KiB fixed
  K/V staging perCTA and duplicates payload/transpose work fourfold; the
  [source resource gate](../design/fused64-sixteen-head-cta-source-gate.md) rejects
  its proposed residency benefit. Prior complete FFN/attention overlap and
  before-down placement controls likewise do not justify a concurrency rewrite.

The13.610s fallback remainder has no demonstrated removable dominant mechanism;
do not assign fused-body instruction or traffic models to it. Even total removal
would be1.30% of this HTTP window.

## Indexer: one untested local dataflow, insufficient evidence for a campaign

Current `ds4-indexer.cu:727` prefill scorer shares128 keys across32 queries and
caches eight B fragments across all32 heads. Its ascending head loop stages Q
in LDS, performs eight K16 source WMMA steps, stores each wave's32x16 F32 tile to
`c_sh`, then reloads it into a persistent16-score/lane accumulator after ReLU and
signed head weighting. Head ordering and ReLU placement prohibit collapsing
heads into one ordinary linear GEMM.

The [current ATT](current-indexer-att/README.md) was cut off: only772 complete
prefix waves are accepted, not a complete dispatch. Their median native-WMMA
successor interval is241 within-head versus8258 between heads. The strongest
vmcnt wait links to F32 query pair delivery; score/weight LDS waits are much
smaller locally. Neither interval is a causal wall-time share. Cached-B already
cut downstream read requests32.7x for only~20% scorer improvement; that history
does not establish physical DDR saturation. The calibrated UMC suite measured
FFN/dense, not this scorer or attention.

The [existing exact F16 query transport](current-prep-indexer-f16q/README.md)
kept CACHE_B enabled and passed full state/output checks but failed the1.10x
complete-PREP gate (0.9871x). Repeating that flag or enabling cached keys again
would duplicate closed controls. Direct score→top-k already removed the redundant
CONT. Candidate-reader restriction can nominally delete only4.4953% of actual
causal-plan indexer rectangle pairs, not the hypothetical47–54% full-layer work:
an equal-service illustration transfers to~1.94s here, **not a measured time
bound**. See [exact reuse audit](../design/exact-attention-indexer-reuse-source-gate.md).

One implementable concept not found as a prior control is **native-fragment
score accumulation across heads**: keep persistent scores in the WMMA output
register layout, apply the same ReLU/signed-weight operation in ascending head
order, and scatter the canonical score layout once after the final head. This
could remove32 per-head `store_matrix_sync`→`c_sh`→reload roundtrips and their
wave-private synchronization, plus the16384B `c_sh` owner. It does not eliminate
Q staging, Q/global waits, WMMA dots, head weighting, or full-CTA query handoff.
No removed-instruction count, compiled register budget or speedup is established.

This is different from F16 transport and CACHE_B, but **not presently a justified
substantial test**: sampled score-LDS waits are small beside query delivery, and
the entire scorer ceiling is only43.150s. A20% reduction would save8.630s/0.83%
wall. Any future proposal first needs an exact rocWMMA output-element mapping,
signed-weight/head-order/finite-sentinel proof and CPU source/ISA budget showing
net instruction elimination without added shuffles, spills or larger register
allocation. Full score-word and selected-ID equality must precede performance;
any eventual timing must include existing top-k and all setup. No prototype,
compile or GPU test is proposed in this audit.

## Pins and recommendation

Read-only main-source SHA256:

* Fresh receipt: `fe7a584bf0d1c063ca8b8de501f8d052e93647676d5a857f9291b31266af5944`.
* `ds4-indexer.cu`: `349453c7b864ab3688a7b6b250b7dcc4a7ce349c34203ee041617f45914cecdc`.
* `fattn-ds41-fused64.cuh`: `93e6a14eef0d2814b3986a54ea5978828820547edfb28c8a94675f1fe911ac15`.

No known dependency supplies an untested, demonstrated large removable cost.
Defer further attention/indexer implementation for the1000-TPS campaign rather
than converting real sampled waits into another unfounded whole-path prediction.
The register-layout indexer concept is retained as an explicit limited option,
not promoted into a substantial architecture recommendation.
