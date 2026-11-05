# Exact Q_B rocBLAS thread trace

Existing CK v3 binary, no rebuild/tuning. Session71554 exited0; all four fixture geometries completed numerical checks. Source `bench/check_ck_wmma_dense.cpp:65–83` establishes first operation is ordinary hipBLAS/rocBLAS Q_B: M32768 N2048 K1280, BF16 operands/output and F32 accumulation. CPU generates BF16 operands before H2D; no GPU conversion precedes dispatch1.

ATT captured dispatch1 and, unexpectedly, first instances of two later distinct rocBLAS symbols (155/348): iteration1 filters per distinct symbol. This analysis uses ONLY dispatch1. No additional GPU run was performed. Raw traces/codeobjects remain at paths and hashes in summary.json.

Dispatch1 reports VGPR256, SGPR128, LDS51200B, scratch0, workgroup128; grid[32768,16,1]. Captured duration6.234166ms is instrumented, not the sustained performance reference. No occupancy count is inferred from those resources alone.

The largest observed-wave stall site is codeobject3 PC0x1e00a4 `s_waitcnt vmcnt(7)`: 3,838 hits, 4,032,440 aggregate stall units (~1051/hit). It directly precedes `ds_store_b128` of a global-load packet and the next WMMA block. Another vmcnt(7) at0x1dfd9c contributes611392 stall units. Thus this real dense library kernel also waits on operand delivery despite prefetch/double buffering; raw-register WMMA throughput excludes that path. This does not distinguish external DDR from cache/load-service latency or insufficient overlap.

The largest Idle entries are two `ds_load_b128` PCs (0x1e0134 and0x1dfe2c), ~699k each; WMMA instructions also show ~93k aggregate stall at several sites. Idle, Stall and Latency are distinct decoder fields, not additive exclusive GPU-wall fractions. Barrier latency is large with nearly zero Stall. These are selected CU1/SIMD0 observed-wave statistics, not whole-device bottleneck percentages.

Decoder emitted one 'Wave incomplete: trace cutoff' warning without dispatch attribution. Do not claim universal trace completeness, particularly the later 16.5MB trace near the16MiB buffer. First trace is10.0MB; that alone cannot prove no incomplete wave. Preserve this limitation.

No production changes, precision changes or new candidate kernel. Next useful source audit would examine the global-load→LDS-store overlap around the measured vmcnt PCs; this trace alone does not establish a safe optimization.
