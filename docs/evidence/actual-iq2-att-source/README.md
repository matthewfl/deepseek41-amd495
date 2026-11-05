# Matched expert29 actual-roster ATT hook: source checkpoint

Host-only source prep; no compile or GPU. `bench/prepare_actual_iq2_att.py` consumes the frozen qualified AoSoA source and generated host harness, writes a NEW artifact, and inserts a diagnostic branch AFTER all primitive, canonical actual-weight, inverse packing, full hidden and final checks but BEFORE all timing. Device source and kernel instantiations are unchanged. Subsequent compilation must prove complete device `.text` byte identity with the frozen AoSoA codeobject before execution; this is still outstanding.

`DS41_IQ2_ATT_ARM=original|aosoa` selects exactly one existing kernel. Optional `DS41_IQ2_ATT_EXPERT` must equal29. Invalid values fail explicitly. Host code filters the original427 BIG descriptor positions: all are UINT32_MAX except the22 existing descriptors for expert29. It does not compact the grid or change tile indices. CPU source-only snapshot check verifies427 capacity,22 descriptors,2778 expert routes. The18 M tiles give396 real CTAs in a7686-CTA grid; sentinel-return cost remains matched. The one1708B descriptor allocation/upload happens outside the targeted calls and is identical in both arms. Existing snapshot/inputs/weights/owners/map/packed data remain unchanged.

The hook executes one warm targeted GU, fences, prints the selected phase, executes one selected targeted GU, fences, then returns before ALL timings. Original arm invokes the exact existing `mmb_routed_glu_kernel<128,128,32,64,48,true>` with filtered descriptors; AoSoA invokes the existing `nibble_gu` with the same descriptors. No descriptor construction/repacking is introduced INSIDE this profiling branch because full correctness already built/verified the same payload; this is a matched kernel diagnostic, not performance evidence or an amortization claim.

Before the hook, the exact original BIG kernel has2 dispatches (full baseline + candidate fallback) and the exact AoSoA kernel has1. Therefore the one-warm selected calls should be original ordinal4 and AoSoA ordinal3. Hook logs these expectations and phase labels; the complete kernel trace MUST confirm them before using ATT results. ATT buffer eligibility and sampled CU/SIMD coverage are not inferred from real-CTA counts, and no global-idle/timing claim follows from the trace.

```sh
python bench/prepare_actual_iq2_att.py \
 --baseline "$HOME/.cache/ds41-runs/actual-iq2-bf16table-aosoa" \
 --output "$HOME/.cache/ds41-runs/actual-iq2-bf16table-aosoa-att"
```

New artifact contains `att-actual.cu`, `att-host.inc`, exact inherited compile/link argument arrays and source/host hashes. Frozen prior variant directories were not changed. Build and profiling await parent coordination/review.


## Host-only compile gate

Authorized compile/link15206 completed0 under exclusive flock with180s/45s bounds; no GPU execution by this agent. Complete ALL-kernel device `.text` is byte-identical to frozen AoSoA:4,968,560B, SHA256 `8fc3a0070162d4fa73cf0d43f417f8fddf71ffd69e11940c4ec06489696d88ef`. This is not just a two-kernel comparison. Frozen variant files remain unchanged. The new binary `att-actual` and copied immutable library pair are ready in the ATT artifact directory. Parent-owned runtime/full-kernel-trace ordinal validation and64MiB ATT collection remain outstanding. Existing numeric/timing results are not reinterpreted by this host-only gate.


## Offline capture integrity and scope

Parent trace19915 completed0. `bench/audit_actual_iq2_att.py` audits saved files only (no profiler/build/GPU); receipt included. Dispatch189 is the intended matching original ordinal4 / AoSoA ordinal3; both grids are18×427 CTAs,256 threads. Raw buffers15,204,448B original /12,449,248B AoSoA are below64MiB capacity. Driver logs contain no truncation/dropped/overflow/unknown/corruption warning patterns. Every observed wave has complete instruction stitching, ends at s_endpgm, stays within wave time bounds, and contains no unknown PC/instruction. Wave instruction and WMMA counts exactly agree with decoded instruction CSV hit totals. This supports integrity of OBSERVED waves, not proof of all unobserved activity.

| Scope | Original | AoSoA |
|---|---:|---:|
| Observed CU1/SIMD0 waves |116|108|
| Sentinel-return waves |76 (15instructions each)|68 (12instructions each)|
| Full real waves,5120WMMA each |40|38|
| Tail real waves,2560WMMA each |0|2|
| Total observed WMMA |204,800|199,680|
| Total observed instruction hits |4,302,860|3,390,290|

Each full wave issues320 K16 steps×16WMMA=5120. Expert29's2778 routes are21full BN128 tiles plus90 rows; the latter leaves two of four16-column fragments active in wn1, explaining2560WMMA tail waves. All other observed real waves have expected5120 counts. Whole selected dispatch has396real CTAs and16,035,840 expected WMMA instructions across all waves. Captures observe about1.277% /1.245% of that expected matrix work, not whole-device coverage. A full-count wave does not establish whether it came from a full tile or the fully active half of a tail tile; CTA identities are not reconstructed here.

Original and AoSoA therefore sample DIFFERENT sentinel/tail populations: AoSoA has2.5% fewer observed WMMA. Raw aggregate PC counts/stalls must separate sentinel/real populations and normalize executed work before interpretation; matched kernel inputs do not guarantee identical sampled wave assignment. `other_simd` event streams are not complete instruction/idle traces. No global-idle, global-matrix-busy or absolute inter-capture causal claim is supported.

Captured codeobject1 in BOTH arms has complete `.text` identical to the frozen AoSoA (4,968,560B SHA256 `8fc3a0070162d4fa73cf0d43f417f8fddf71ffd69e11940c4ec06489696d88ef`) and complete `.note` metadata identical (485,236B SHA256 `fb1caabe73ccea7b26e8800ae3c6b215acdb1f9cb08c3fb1d20b69a2f7c31974`). Full ELF container hashes differ from extracted hsaco, so whole-file equality is deliberately not claimed. Kernel trace rounds register allocation to256; unchanged static metadata retains253 logical original/256 AoSoA. Scratch is0 in metadata and both trace rows. Graph agent owns PC/stall analysis; no new format or tuning follows from this audit.
