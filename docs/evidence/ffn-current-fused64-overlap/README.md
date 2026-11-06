# Complete packed FFN plus current fused64 attention: bounded overlap control

Build61345 and GDB12828 exited0. Source is exact frozen bfbfe642, all5runtime hashes verified. Copied CPU archives31c025ca/97382 have no existing-header ABI changes; linker map excludes archive graph.cpp.o because the fixture compiles the exact frozen producer. Artifact/cache path: ~/.cache/ds41-runs/ffn-current-fused64-overlap. No serving code changed.

The FFN is the actual maintained4×2048→8192 builder: BF16 learned router, RMS, packing, all3MXFP8 shared projections/SwiGLU,336compact/48official-native expert owners, GU/down/reduction and4independent journals. Bulk-only/zero-shared fixtures are not substituted. Four attention owners use current frozen fused64 dispatch, distinctQ/KV/topIDs/sinks/output buffers,2048queries,128Kposition/ratio2,65536compressed backing and raw128. Exact fused64 dispatch counters checked.

Two real backend nonblocking streams, one shared provider/bank, ordinary async dispatch. Both generic graphs and owned eager replay disabled. Server blocking wait configured/verified actualflags4 before contexts; join events also block. No power/clock changes.

One-attention ABBA event means328.207→321.305ms (~1.0215×), noisy/overlapping. Four-attention ABBA402.215→377.782ms (1.0647×), ~24.434ms saved. Every window≥150ms;2windows/arm only, no confidence interval. Wall timings agree closely. Independent streams/enqueue are proved; actual kernel interval intersection and hardware co-residency are NOT established without trace. Do not confuse WGP128KiBLDS capacity with64KiB/workgroup; no occupancy exclusion is claimed.

All fullFFN/shared/norm/route/journal and4attention outputs match serial bitwise, allF32references finite/nonzero;128independentFP64attention spots pass (NMSE2.4e-8..6.3e-8). Full source weight/Q/KV/FFN-input bytes unchanged. Per-member capture statuses/histograms/identities pass. All physical charges refunded. Peakbooked15,055,470,592B includes1GiBopaque, pinnedreference snapshots, conservative2MiB-rounded directweighttickets, unused compact payloads for48native slots and both concurrent pools. This is diagnostic allocation accounting, NOT a production13GiB/401408capacity admission proof.

**Scope limit:** four current attention operators are NOT full PREP: dense projections,indexer,HC,Engram and state chronology are excluded. The synthetic learned routes have9425/49152native routes(19.18%), not the real26.9%roster; official native payloads are not an authentication of current learned versions. This modest pair result neither justifies a serving wavefront rewrite nor rules out full-PREP overlap. No fullmodel loaded. Prior old two-pass+Q_B1.005× control is a different pair.

Initial macro self-shadow compile error and invalid32MiB metadata-pool setup failure are preserved. Supported16MiB metadata pool and16GiBnumeric bank were used in the qualified run. No tuning sweep, new kernel or precision change.
