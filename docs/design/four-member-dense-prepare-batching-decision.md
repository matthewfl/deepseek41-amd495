# Four-member dense preparation batching: source decision

Read-only architecture audit,2026-11-06. No source/runtime changes, build, GPU run or new control. **The current serial member order prevents joint dense projection calls, but no new supported batching boundary promises1.2× overall.** Whole four-member preparation batching remains unimplemented and untested, not universally disproven. It is already the subject of [the precise projection-packing audit](../evidence/current-four-member-projection-packing/README.md); this report reconciles that option with the newer wall ledger rather than reopening it as new work.

## Exact current call graph and dependency boundary

`runtime/src/deepseek4/adaptive_prefill_stager.cpp:979–981`: coordinator's member loop calls `m.step_impl(false,...,&boundary,snapshot.lease,snapshot.epoch)` once for each live member. Each call prepares its own real causal slice; a member can instead be KV-only or have no active rows. `step_impl:580–606` binds that member's selection offsets, previous-HC coefficients, split plane and tentative journal, then invokes `deepseek4_prepare_adaptive_prefill_layer`; it synchronizes the backend and retires that member's temporary graphs before returning. `deepseek4_graph.cpp:15917–15938` enters `ds4_step_layer_range_impl` for exactly one layer and member. That includes Engram application where present, HC attention prelude, attention/projection graph, attention HC postlude and FFN prelude. It does not merely enqueue an independent GEMM.

Only after all preparations does coordinator `stager.cpp:1005–1027` construct/allocate/execute the packed routed/shared FFN graph. Its four segments have separate inputs, row offsets and journals, with one retained expert version snapshot. `1029–1054` finishes every member before graph retirement and any member advancement/reuse. Existing packed FFN therefore provides no earlier Q/KV/context batching automatically.

The dense dependency chain is explicit in `deepseek4_graph.cpp:2478–2516` and `2540–2595`:

`member residual + previous HC pre → collapsed normalized input → Q_A → weighted F32 RMS → Q_B → member RoPE/QAT/indexer/cache/attention → member context → eight output-A groups → output-B → HCpost + FFNpre → packed FFN`.

KV projection branches from collapsed input, followed by its norm/RoPE/cache writes. Outputs and KV states are not interchangeable across members. Composing projection weights or dropping intermediate BF16 rounding changes the numerical contract and is not ordinary batching.

## Full2048-row member shapes and useful work

Rows below use GEMM(M output channels,N tokens,K input channels),2MNK FLOPs. Four full members would use N8192 and exactly four times the useful work. Suffixes require actual segment offsets/counts, not unconditional8192 padding.

| Role | M | K | GFLOP/member |
|---|---:|---:|---:|
| Q_A |1280|5120|26.843546|
| Q_B |32768|1280|171.798692|
| KV |512|5120|10.737418|
| output-A, eight different weight groups |8×1024|4096|137.438953|
| output-B |5120|8192|171.798692|
| Engram WKV, only applicable layers |25600|6144|644.245094|

Production large dense adapter uses original MXFP8 weights, transient BF16 operands, F32 accumulation, BF16 result and F32 graph storage. Shared model tensors permit immutable weight decode reuse; no inter-member activation, KV or selection reuse is legal. BF16/F32 boundaries, learned expert policy and all context capacity remain unchanged.

## One coherent batching seam—and why it is not currently justified

A real same-weight boundary would split preparation into cohort phases: all members through HCpre; concatenate Q_A inputs and execute Q_A once; normalize each member and execute joint Q_B; split into member-local attention; gather completed contexts for joint output-A/output-B; split into original HCpost/FFNpre and existing packed FFN. This is the same previously audited architecture, not four calls to today's prepare wrapper. A narrower output-B-only seam is easier but has the weakest measured upside.

This requires retaining phase outputs across members, rather than recycling today's single-member graph arena. Q_B F32 outputs total1GiB at8192 rows, with512MiB BF16 staging and80MiB decoded weights before restore. Contexts total1GiB; output-A lowrank F32 results256MiB; output-B F32 results160MiB. These are lifetime candidates, not an additive peak proof. Joint Engram requires192MiB key inputs and800MiB F32 WKV outputs plus staging; readiness must preserve each member's async key/source leases. New exact phase sizing, allocation-union admission and capture identity are required before claiming the same401408-token/four-slot capacity.

Every cache, raw ring, compressor/index state, selection carrier, absolute position, previous-HC coefficients, tentative journal and boundary owner remains member-local. Dense weights are immutable and separate from the retained expert snapshot; preserve both GPU-read lifetimes. Cancellation must fence joint users before releasing any member view/owner, discard that member's tentative commits and preserve surviving members' segments. All joints must finish before next-layer residual reuse. None of these obligations disappears by concatenating columns.

## Separate timing populations and materiality

**Latest untraced selector run:** [current wall receipt](../evidence/four128k-selector-prepare-timing/README.md), HTTP920.398079s, prepare520.418751s, packed compute364.012457s, finish25.255182s. Within prepare, attention-graph execution368.804166s includes projections, indexer, attention, conversions and cache work; build/allocation0.665992s is small. There is no per-projection kernel census in this run. A1.2× overall result requires153.399680s saved. If the execution bucket alone changed, it would need to fall to215.404486s (1.71215×); serial-order removal does not delete its useful dots. Graph construction cannot supply this budget.

**Older detailed fused64 profile:** [role census](../evidence/current-four-member-projection-packing/README.md), wall1128.678s. Named prepare GEMMs total165.764304s: Q_A6.954233, Q_B43.724553, eight-group output-A44.273054, output-B51.506817, Engram WKV19.305648. Prepare MXFP8 decode16.647231s is separate; batching four calls can at best remove three repeated copies where actual scopes align, an optimistic12.485423s proxy. These are old kernel sums, not components of the latest920s wall.

That older population requires188.113s saved for1.2×. Even the impossible deletion of every named GEMM plus ALL prepare MXFP8 decode totals182.411536s, below that requirement. This narrowly bounds these named kernel classes only: it excludes other projections, conversion/launch effects and hypothetical improvements outside the seam, so it is not a universal architectural impossibility proof. No older seconds are rescaled into the latest run.

Existing exact-shape N2048→8192 same-precision rocBLAS controls show Q_B essentially flat23.67→23.65TF/s and output-B19.61→20.78TF/s (~6%). They do not test an entire joint graph, but directly weaken its two largest simple compute-gain assumptions. The old output-A strided-batched whole-operation1.24× control uses a different grouping axis and has already been studied; its conversion fix is integrated. Untested Q_A+Engram GEMMs total only26.259881s in that old population. Repeated immutable weight decoding, even optimistically amortized, is too small by itself. No new load/wait algorithm here changes the surviving matrix work.

**Decision:** close this as an unsupported large architecture option, not a proven impossible schedule. Serial preparation is real, and the batching seam is coherent, but current measurements and exact-shape controls do not justify a new engine rewrite or another batching experiment at the1.2× overall gate. Revisit only with a distinct operator/data-delivery mechanism whose measured budget exceeds the retained bounds. No coexecution, tile/power/CPU-spin variant, precision change or new tensor owner is proposed.

## Attribution freshness: the concrete remaining measurement gap

There is **no per-kernel attribution of the latest920.398s run's368.804s attention-graph execution bucket**. Its artifact `/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1` deliberately contains no SDK/gprofng trace; the cohort wall and prepare subphase logs are the relevant measurements. Native sparse process samples cannot recover per-operation costs.

Full-server kernel detail instead comes from older populations: `/home/llm-server/ds41-benchmarks/prefill1000/four128k-prefetch-copies-marker-profile-v1` (1054.519920s; [latest-dense-role-census](../evidence/latest-dense-role-census/README.md)) and `/home/llm-server/ds41-benchmarks/prefill1000/four128k-fused64-marker-profile-v1` (1128.678s; [projection-packing census](../evidence/current-four-member-projection-packing/README.md)). Their marker/kernel CSVs describe those executions only. They establish role shapes and measured historical costs, not a hidden decomposition of the latest368.804s.

A short current-policy late128K PREP trace already exists: `~/.cache/ds41-runs/current-prep-packet-v4`, [qualified receipt](../evidence/current-prep-packet-v4/README.md), reproduced by `bench/analyze_current_prep_packet.py`. It covers complete2048-row packets at position129024, context131072, ratio2 source-layer8 and consumer9, with correct shared-cache/source maps and64512 initial compressed history. SDK markers plus HIP correlation IDs cover HC as well as attention-graph kernels; the attention observer alone does not cover HC. Source8/consumer9 attention-graph kernel sums196.881/63.338ms are **synthetic packet observations**, not full-server stage allocations. Source8 scorer92.703ms/top-k26.392ms is deliberately absent in consumer9 through carrier reuse. No fallback dense-mask mismatch remains in v4.

This packet does **not** cover all production operations/shapes: no Engram, no FFN, only ratio2 layers8/9, full2048 rows rather than the actual clipped/KV-only/zero-row mixture, synthetic histories/weights and six expert owners rather than the actual model roster. It cannot census all ratios/index-source transitions, layer-specific Engram work or the dynamic whole-run weighting. Subsequent HC and F16-query controls do not fill those gaps; their candidate paths are not current production defaults.

If a new preparation architecture is reconsidered, the next useful evidence is a bounded current-source trace of the missing representative PREP families (with metadata/dispatch and full-state gates), not another projection-packing theory or an unnecessary full-model128K run. Reuse the validated layer8/9 evidence rather than blindly recapturing it; select additional families only for a stated uncovered question. Such sampling can refresh mechanism attribution but still cannot manufacture a per-kernel sum for the already-completed920s run. No new trace is launched or authorized by this report.
