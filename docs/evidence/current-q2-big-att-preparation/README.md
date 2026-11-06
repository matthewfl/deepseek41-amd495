# Current production Q2 BIG capture preparation

Host-only derivative of the pinned selector production qualification fixture. See [capture protocol](../../design/current-q2-big-att-plan.md) and [compile receipt](compile-gate.json). No GPU execution has occurred in this preparation.

`bench/prepare_current_q2_big_att.py --output DIRECTORY` verifies the original source, libraries and archives, then writes the host fixture and exact compile/link/profile arguments. Artifact: `/home/llm-server/.cache/ds41-runs/current-q2-big-production-att-v1`.

Compile session 9615 completed normally in 24.99 seconds under the shared GPU/build flock. The host object contains no embedded device object. All four loaded GGML libraries and archive pins remained unchanged; HIP DSO SHA256 is `d42af260b1ecea6d3c99787dcbe033967b2a4bd728daffbe7fb65cfe4bd0bef3`. This qualifies build provenance only, not the numerical hook or dispatch ordinal.

The derivative retains the original graph, executable and kernel argument buffers through the targeted launches. It checks captured dimensions and workspace pointers, selects at most eight complete 128-row descriptors from one actual format-16 expert, and uploads/restores metadata on the backend-owned stream with explicit ordering. Full original qualification and restored-output checks remain enabled. Other descriptor slots remain sentinels; launch capacity stays unchanged. Graphs retire before payload owners.

GPU execution awaits parent review. An eventual trace must verify matching ordinal 8 and the exact current Q2 BIG code object; ordinal 8 is currently a launch-count expectation, not observed evidence. The filtered sample cannot measure full-server throughput or whole-device idle.
