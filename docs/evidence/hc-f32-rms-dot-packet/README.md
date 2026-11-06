# F32 HC coefficient packet: compile gate only

The single candidate caches all 24 coefficient values for each K256 stage before the eight ascending K32 iterations. Geometry, arithmetic association per accumulator, X staging, barriers, outputs, and ownership remain unchanged. The qualified source is included unchanged.

The isolated build completed normally in 0.89 seconds under the shared flock; no GPU executed. Artifact: `~/.cache/ds41-runs/hc-f32-rms-dot-packet-v1`. Command, run from that frozen source directory:

```
flock ~/.cache/ds41-gpu.lock /opt/rocm/llvm/bin/clang++ -O3 -std=c++17 --offload-arch=gfx1151 -fPIC --save-temps -x hip -c hc_f32_rms_dot_packet.cu -o hc_f32_rms_dot_packet.o
```

The candidate uses 77 logical VGPRs, 8192 LDS bytes, zero private memory/spills, and compiler occupancy16 (capacity, not measured residency). The retained partial and finish assembly bodies equal the qualified v5 bodies exactly.

All24 independent coefficient loads issue before the inner loop, without an intervening VMEM wait. No global loads remain inside that loop. Its `vmcnt(0)` is still executed eight times, but only the first has coefficient VMEM outstanding; later seven have no intervening VMEM operation. Dynamic coefficient indexing costs three `v_movrels_b32` per iteration. FMA pairing also changes: 23 encoded entries/32 operations versus31/32, with more VOPD. Thus a future measurement would compare readiness plus compiler scheduling, not isolate memory batching alone. Per-accumulator K order is preserved. The20 stage barriers and global invalidations remain; the ATT association of cache fences with delivery waits is uncertain.

No numerical or performance qualification is claimed. Root review is required before the bounded existing numerical/capture/timing harness runs.

## Bounded paired numerical and timing qualification

A minimal public-GGML-API host fixture replaces the graph.cpp include. It uses guarded `ggml_ds4_hc_collapse` with the same previous-pre semantics and keeps `GGML_PREC_DEFAULT` for the actual F32-weight gold reference. V2 host compilation failed on an internal op-params accessor; v3 mechanically reads the public tensor metadata with memcpy and reuses the identical successful device object. Failed v2 remains preserved. The added packet launcher leaves all three device assembly bodies byte-for-byte equal as assembly text to the compile-only gate.

Frozen v3: `~/.cache/ds41-runs/hc-f32-rms-dot-packet-v3`. Original run handle20693 completed0; GDB inferior603380 exited normally. Source, runtime, actual-weight and artifact pins are equal before/after. No runtime serving source changed.

For amplitudes1,1e-6,1e8, all409600 old/new partials and49152 mix words are bitwise equal, as are the unchanged Sinkhorn/split and previous-pre collapse outputs. The unchanged full GGML-reference thresholds, FP64 spots, poison/guard checks, input immutability, two poisoned graph replays, post-timing checks and zero-refund assertions pass. Actual checkpoint F32 weights and all numerical limits are retained from the qualified control.

Timing uses32 calls/window, ABBA twice separately for stage-only and complete HC pre; events and CPU wall cover the same batch through final synchronization. Arm1 is the old qualified private kernel, arm2 the packet kernel. Median stage time2.84589839→1.42178637ms gives2.00164×; paired rounds1.99383×/2.02295×. Complete HC pre4.789191725→3.204815985ms gives1.49437×; rounds1.48961×/1.49924×. CPU means agree closely. Thus both predeclared retention thresholds pass (1.2× stage OR1.1× complete HC).

These are short actual-weight component measurements with synthetic residuals, not a full PREP or model gain. The changed VOPD pairing and register indexing are part of the measured candidate; batching alone is not isolated. No additional GPU trace or geometry variant was run.
