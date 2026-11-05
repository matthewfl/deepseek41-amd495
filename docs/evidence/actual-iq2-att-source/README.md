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
