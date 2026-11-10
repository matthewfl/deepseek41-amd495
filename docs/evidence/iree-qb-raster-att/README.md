# Paired Q_B raster ATT capture

Both captures completed normally under GDB, with full numerical/CPU-reference/64FP64/guard/immutable checks before and after, immutable host/kernel/library pins, and actual native-runtime mapping verification. Baseline took6.59s; mapped6.10s. Each process loaded only its own unchanged LLVM23 module, issued one numerical target call,256 warm target calls, captured matchingordinal258, then performed post-numerical targetcall259. Exact-symbol CSV count259 and selected dispatch273 close the ordinal selection. No host/kernel mutation occurred between arms.

One WGP1/SIMD0 trace per arm,64MiB allocation; raw trace files remained below capacity. SDK/provider identities match the previously qualified setup. These instrumented times are execution evidence, not performance measurements.

Independent complete-wave/function/codeobject/entry-end/1280WMMA/80barrier/timestamp validation is pending. No wait or occupancy conclusion is admitted yet. The old LLVM24 packet PC assumptions must not be reused: current LLVM23 steady next-packet loads are0x1c24..0x1c64; first steady readiness gate0x1eb8 follows the32-WMMA region and post-MMAbarrier0x1eac. Seed gate0x1b78 is separate.

Maintained host/controller: bench/check_iree_qb_raster_att.cpp and bench/capture_iree_qb_raster_att.py. Full artifacts remain under ~/.cache/ds41-runs/iree-qb-late-raster-v1/att-{baseline,mapped}-v1. No production change or GPU job remains.
