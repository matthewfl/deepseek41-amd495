# Fresh current-build four-stream profile — 10 November 2026

This is attribution evidence, not a new untraced speed record. All four independent
131072-token prompts were fresh: 524288 fresh tokens, zero cached prefix tokens.
The instrumented HTTP request window was **1043.476 s / 502.444 aggregate TPS**.
The last qualified untraced result remains **569.632 TPS**. Instrumentation,
clock history and adaptive residency prevent treating their difference as a
runtime regression or optimization.

The server and four GGML dependencies were frozen before execution; before/after
pins agree. Launcher, request controller, sampler and analyzer all exited zero.
All 663893 kernels correlate uniquely to their HIP launches. Temporal partitions
close exactly; summed family overlap is only 4550 ns. Raw SDK CSVs, HTTP results,
clock/pressure/residency telemetry and process receipts remain in
`~/ds41-benchmarks/prefill1000/profile-driven-20261110-v1/`.
The [compact receipt](receipt.json) retains attribution and artifact hashes.

## Critical path

|Component|Kernel-union seconds|Fraction of HTTP wall|
|---|---:|---:|
|Dense matrices|255.979|24.53%|
|Expert gate/up|218.764|20.96%|
|Expert down|138.495|13.27%|
|Attention, including transport|119.111|11.41%|
|Indexer and selection|59.374|5.69%|
|Conversions|63.525|6.09%|
|HC and normalization|66.385|6.36%|
|Copy/fill|29.075|2.79%|
|Routing, native preparation, combine|32.377|3.10%|
|RoPE and unclassified|8.682|0.83%|
|Outside recorded kernel union|51.709|4.96%|

Recorded GPU kernels cover 95.04% of the request window and execute almost
entirely serially. Outside-union time is not automatically GPU-global idle;
API waits overlap kernel execution and must not be added to this table.
Prepare-phase kernels consume 525.755 s, packed expert-phase kernels 449.372 s,
finish-phase kernels 16.396 s, with 0.244 s elsewhere. These phases cut across
component families and are not additional work to sum into the table.

Within the HTTP window, 69 sysfs observations report median GPU frequency
1.512 GHz (range 1.335–1.610), power 54.001 W (53.352–54.044) and busy 99%
(84–99). Those are sparse observations, not instruction issue utilization.
No baseline-missing expert, demand-load wait, reclaim or reload was observed;
process swap stayed zero. Thus synchronous expert demand I/O is not the current
explanation for this profile. Full pressure/residency history remains in the
artifact; a different adaptive trajectory can still change matrix-family time.

## Consequences for the 1000-TPS target

The target permits 524.288 s for this workload. Eliminating the entire
51.709 s outside-union interval would improve this instrumented window only
1.052x. Expert gate/up plus down consume 357.259 s (34.24%); dense matrices
consume another 24.53%. A scheduling-only change or a small kernel patch cannot
close the gap. Even halving every expert matrix would save only 178.629 s in
this instrumented run. Several major paths must improve together.

These are current instrumented budgets, not predictions of untraced target
speed. Do not scale every family by the ratio of traced/untraced throughput:
instrumentation overhead need not be uniform.

## Decisions and discriminators

1. The coherent ROCm 7.14 comparison passed numerical and mapped-library gates.
   Its initial heuristic screen improves selected dense roles, but does not
   establish a large enough complete-engine gain. A new all-eligible-algorithm
   check on that library population is justified; the corresponding old-library
   sweep was already completed and will not be repeated.
2. Task-specific 131200-token capacity saves 3.221 GiB fixed planes and about
   4.876 GiB total mandatory workspace at the existing 2048-row size. This is
   potential room for a dataflow change, not a speed result. The larger 4096-row
   family is blocked by the current scratch estimator; a private diagnostic
   must complete before any production admission change.
3. Current compact GU/down instruction traces already show operand-delivery,
   scale-byte completion and LDS dependencies. Local barriers, wave64, simple
   prefetch and raw-load variants were previously tested. Repeating them is not
   an architectural strategy. Cache/DDR overlap claims require measured traffic
   at the right boundary, not logical-byte rates relabeled physical bandwidth.
4. A Strix Halo specific UMC-counter implementation exists despite zero CPUID
   UMC enumeration. Its use of a reserved HWCR bit is inappropriate to copy.
   No MSR access or privileged change has been attempted. Physical-DRAM
   counters remain an observability lead, not evidence of a bandwidth bottleneck.

No runtime optimization or inference-policy change was introduced by this trace.

## Dense roles in this same trace

A CPU-only grid/phase census closes exactly to all 87647 dense kernels and
255.978716 s above. It uses the current frozen source, source-specific kernel
grids and complete same-host-thread execution phases. Output-B and shared-down
are separated only by fully containing prepare/packed phases; unresolved tiny
calls remain unassigned. See [dense role receipt](dense-roles.json).

|Role|Kernel seconds|
|---|---:|
|output_B|51.587623|
|output_A_8groups|45.071002|
|Q_B|44.116204|
|HC_true_F32|34.864960|
|shared_gate_up|25.619140|
|Engram_KV|19.503561|
|shared_down|11.785006|
|Q_A|7.652323|
|attention_KV_and_compressors|6.262811|
|indexer_query_BF16_to_F32|5.994916|
|router|3.242129|
|indexer_key_and_scalar_projection|0.278813|
|tiny_trueF32_unresolved|0.000229|

Output-B is 4.94% of this instrumented wall, rather than the whole 24.53%
dense family. Applying the separately measured 13.89% Lt GEMM duration reduction
to all its 51.588 s would save about 7.17 s, or 0.69% of this window. That is a
conditional scope estimate, not an engine benchmark or guaranteed transfer
across clocks, libraries and real model operands. It explains why this positive
library result is not being presented as the principal 1000-TPS strategy.

The fixed external WMMA output-B test preserved F32 accumulation and the
canonical BF16 result boundary. It reached 24.60 useful TF/s in raw GEMM, but
required transport made its complete operation 8.697 ms versus best Lt's
8.570 ms. It is closed without production integration or a follow-on tile sweep.

## Expert symbol scope for the counter fixtures

The [same-window symbol census](ffn-symbols.json) closes exactly to each of
the four expert matrix families above. Each listed dispatch class occurs1305
times. The selected BIG-only counter fixtures cover compact GU/down with
128 query columns and native GU/down with 128 query columns; their measured traffic must not be assigned to the
SMALL class or multiplied into a complete-engine traffic claim.

|Class|Seconds|
|---|---:|
|mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>|117.274016|
|mmb_routed_glu_kernel<64, 64, 16, 32, 48, true>|37.424642|
|ds41_bulk_native_gate_up<64, 16, 32>|0.243247|
|ds41_bulk_native_gate_up<128, 32, 32>|63.821792|
|mmb_routed_kernel<128, 128, 32, 64, 42, false>|77.455774|
|mmb_routed_kernel<128, 64, 32, 32, 42, false>|22.174237|
|ds41_bulk_native_project<2, 128, 32, 32>|38.623611|
|ds41_bulk_native_project<2, 64, 16, 32>|0.241421|

The route histogram, valid descriptor counts, sentinel capacity and useful
versus padded dot counts remain separate. Counter tests will also distinguish
ordinary native allocations from the actual pinned noncoherent expert-storage
owner; equal DDR hardware does not prove equal GPU cache behavior.
