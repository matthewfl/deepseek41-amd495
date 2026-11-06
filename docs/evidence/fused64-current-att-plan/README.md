# Current production fused64 ATT gap and prepared next capture

**Source/evidence only while the full ring-spans run is live. No GPU, backend initialization, build or profiling was performed here.**

The qualified current full-run attention stage is118.605988s: consumer81.631125s, Qpack14.718549s, separate inverse-RoPE9.455207s and other attention12.801107s. Its consumer resource receipt is188VGPR/28SGPR/57,632B LDS/private0; native F16 WMMA, F32 score partials/max/den/accumulator/output, F16 Q/KV/P. Existing source-level kernel resource numbers must not be equated with allocated VGPR or measured occupancy.

## What ATT already exists

`docs/evidence/ds41-single-query64/att` and `~/.cache/ds41-runs/ds41-single-query64/att` retain the qualified **prototype** trace40701: dispatch7 symbol `ds41_fused_union_probe`,196VGPR/57,600B LDS versus the integrated consumer's188/57,632.104 complete sampled waves each execute640WMMA/120barriers; selected CU1/SIMD0/SE0 max observed residence8waves. Packet wait0x8e2c≈1157.8 sampled stall/hit, selected-ID wait0x8d84≈318.9, LDS-fragment wait0x8ff8≈164.9, publication drain0x8cec≈122.3. All stitching/endpgm checks passed. These are meaningful prototype mechanisms, **not current188VGPR production-body PC attribution, whole-device utilization or wall fractions**. Old two-pass QK/PV ATT and the rejected inverse-RoPE store control likewise do not fill that gap. No current integrated consumer ATT was found.

## Exact no-build post-run recipe

Prepared `bench/capture_current_fused64_att.py` uses the existing actualGGML2048 fixture binary `~/.cache/ds41-runs/ds41-fused64-integration/operator-2048/check` with the **current ring-run immutable production DSOs** first in LD_LIBRARY_PATH. It does not rebuild a manual kernel or use the rejected epilogue DSO. Existing symbol/counter and full output/FP64/layout/partial/owned replay oracles run normally; no GDB is nested inside the profiler. First selected dispatch is its head-major Q/raw128/full512 case, T2048,H64,D512,ratio2,query start129024,compressed backing65536. Forward-Q RoPE and inverse-output RoPE remain actual backend operations. Its deterministic causal synthetic IDs occupy a valid subset of backing; they are not actual model-selected IDs or a claim about the44 expected windows.

After authoritative parent release only:

```sh
python3 bench/capture_current_fused64_att.py --run-after-parent-release
```

The driver refuses until launcher/controller terminal0 and the authenticated native PID no longer exists. It then uses flock-w60, SDK7.14/private working ATT decoder+AQL provider, CU1/SIMD0/SE0,64MiB buffer, first exact `^ds41_prefill_fused64::kernel\(` dispatch and kernel trace, timeout120. Artifacts go into a fresh `~/.cache/ds41-runs/current-production-fused64-att`. Runtime snapshot identity, host binary hash and exact command are recorded. Parent must authorize the window; terminal receipts alone are not permission to compete with another assigned GPU job.

Required acceptance: actual loaded module/code-object matches the frozen production DSO; demangled symbol matches the integrated10-argument consumer (not prototype/epilogue11argument); grid2048/workgroup512, expected native kernel resources/private0; decoded code `.text`/symbol identity; output oracle normal0; selected dispatch actually first consumer; no truncation/unknown PC, full wave stitching/endpgm. Full640-valid sampled consumer waves should issue640WMMA each; partial sampled waves need separate accounting. Report per-wave/per-stage barriers, memory issue→wait placement and matrix/LDS dependency leaders, not summed-stall wall percentages. Compare current PC dependencies before considering any new schedule. Kernel-trace duration is perturbed and does not replace matched unprofiled timing.

## Neighbor-query reuse: measured, tested, and missing

Only **12 actual64K capture pairs** exist in `four128k-reuse-diagnostic-v1/selections`:4streams×sources2/8/14,512queries/window,ratio2,compressed frontier32768. Planned44 is NOT44 measured samples. All32 late128K windows were missed because bulk prefill endpoint131071 did not contain the original hook's131072-exclusive window; the hook was fixed later and has not been recollected. Do not invent128K reuse from the plan.

`attention-union-64k` CPU evidence measured sliding adjacent groups. Group2 mean compressed union812.270; adding analytic raw union129 gives941.270;64-rounded972.660, arithmetic amplification1.520 versus640/query and ideal payload fetch reuse1.380. Per-file mean amplification1.409–1.642. Group4 total union1450.115/rounded1481.566 gives2.315 amplification despite1.796 ideal reuse. Raw windows were not dumped;128+g-1 is chronological union geometry, distinct from compressed IDs. Independent per-query membership/causal masks are required.

This was not merely a paper plan. The existing bounded Lt control uses **fixed disjoint256 query pairs**, each file's actual union bucket histogram, ≤8 supported heuristics with timing selection, F16 operands/F32 accumulation+output. Across12 cases, adapter-free QK+PV mean6.005880ms (5.402280–6.642200),10.6115TF/s; actual chosen matrix-family kernel trace confirms no unexpected scalar fallback. The historical5.653485ms512-query QK/PV proxy is explicitly nonmatched. Gather/union/membership/softmax/scatter/pack are excluded, so no gain or integration follows. The custom fused group-two union controls were also measured negative/high-union slow; the successful single-query64 design subsequently removed that redundant union work. No repeat union measurement, new capture, variant or full-model startup is justified before the current consumer ATT.
