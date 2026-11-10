# Paired Q_B raster ATT capture

Both captures completed normally under GDB, with full numerical/CPU-reference/64FP64/guard/immutable checks before and after, immutable host/kernel/library pins, and actual native-runtime mapping verification. Baseline took6.59s; mapped6.10s. Each process loaded only its own unchanged LLVM23 module, issued one numerical target call,256 warm target calls, captured matchingordinal258, then performed post-numerical targetcall259. Exact-symbol CSV count259 and selected dispatch273 close the ordinal selection. No host/kernel mutation occurred between arms.

One WGP1/SIMD0 trace per arm,64MiB allocation; raw trace files remained below capacity. SDK/provider identities match the previously qualified setup. These instrumented times are execution evidence, not performance measurements.

Independent complete-wave/function/codeobject/entry-end/1280WMMA/80barrier/timestamp validation is pending. No wait or occupancy conclusion is admitted yet. The old LLVM24 packet PC assumptions must not be reused: current LLVM23 steady next-packet loads are0x1c24..0x1c64; first steady readiness gate0x1eb8 follows the32-WMMA region and post-MMAbarrier0x1eac. Seed gate0x1b78 is separate.

Maintained host/controller: bench/check_iree_qb_raster_att.cpp and bench/capture_iree_qb_raster_att.py. Full artifacts remain under ~/.cache/ds41-runs/iree-qb-late-raster-v1/att-{baseline,mapped}-v1. No production change or GPU job remains.

## Accepted-wave packet result

Independent integrity passes206baseline/205mapped full waves, zero excluded/warnings. The accepted-wave-only extractor enforces39steady packets per wave and32WMMA plus two barriers between each load and its associated readiness gate. The first shared X/W gate mean preissue wait falls3145.97→727.04 rawticks while the X1c40 load's issue-to-wait-attempt lead falls4561.39→4065.64. Later gates1ec4/1ee0/1eec/1f00 mean waits34.2/199.8/86.7/85.5→19.6/18.0/15.3/16.3ticks. All eight load/store obligations are retained in packet-frontiers.json; the same shared gate is intentionally repeated for several obligations and must not be summed repeatedly.

This supports a request-locality/staging-readiness explanation for the1.32× within-compiler gain. It does not identify DRAM versus another cache/fabric path, nor make the shared first gate uniquely a weight or activation wait. Decoder wait fields are per-wave overlapping intervals, not removable exclusive system walltime. Seed-only gate1b78 is excluded from steady analysis. Independent architecture review recomputed all8034baseline/7995mapped first-gate records and confirmed exact means plus sampled timestamps.
