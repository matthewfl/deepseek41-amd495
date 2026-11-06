# F32 HC coefficient packet: compile gate only

The single candidate caches all 24 coefficient values for each K256 stage before the eight ascending K32 iterations. Geometry, arithmetic association per accumulator, X staging, barriers, outputs, and ownership remain unchanged. The qualified source is included unchanged.

The isolated build completed normally in 0.89 seconds under the shared flock; no GPU executed. Artifact: `~/.cache/ds41-runs/hc-f32-rms-dot-packet-v1`. Command, run from that frozen source directory:

```
flock ~/.cache/ds41-gpu.lock /opt/rocm/llvm/bin/clang++ -O3 -std=c++17 --offload-arch=gfx1151 -fPIC --save-temps -x hip -c hc_f32_rms_dot_packet.cu -o hc_f32_rms_dot_packet.o
```

The candidate uses 77 logical VGPRs, 8192 LDS bytes, zero private memory/spills, and compiler occupancy16 (capacity, not measured residency). The retained partial and finish assembly bodies equal the qualified v5 bodies exactly.

All24 independent coefficient loads issue before the inner loop, without an intervening VMEM wait. No global loads remain inside that loop. Its `vmcnt(0)` is still executed eight times, but only the first has coefficient VMEM outstanding; later seven have no intervening VMEM operation. Dynamic coefficient indexing costs three `v_movrels_b32` per iteration. FMA pairing also changes: 23 encoded entries/32 operations versus31/32, with more VOPD. Thus a future measurement would compare readiness plus compiler scheduling, not isolate memory batching alone. Per-accumulator K order is preserved. The20 stage barriers and global invalidations remain; the ATT association of cache fences with delivery waits is uncertain.

No numerical or performance qualification is claimed. Root review is required before the bounded existing numerical/capture/timing harness runs.
