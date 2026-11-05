# Named raw LUT-packet lifetime candidate: source only

Generate with `python3 bench/prepare_bf16table_raw_packets.py --baseline ~/.cache/ds41-runs/actual-iq2-bf16table-aosoa --output UNIQUE_PRIVATE_OUTPUT`. The frozen input SHA is asserted; all referenced fixture includes are hashed. No build or execution is performed.

Measured AoSoA ATT stalls at0x9c564/9c61c/9c6d4/9c78c occur after global LUT/code requests and before current WMMA: returned LUT tuple components are copied into persistent extvector registers before the temporary tuple is reused for addresses. This candidate retains eight explicitly named raw uint2 gate/up LUT packets and eight named code scalars across the matrix loop, extracting components only inside the unchanged nibble_store8 after matrix completion. It expands the existing four row groups at generation time to avoid runtime array indexing/return-component reconstruction. Guards and zero-invalid initialization remain; no full-M specialization, pointer policy, AoSoA layout, selector arithmetic, barriers, WMMA/K order, fallback, or host fixture changes.

This is a compiler-lifetime hypothesis, NOT a promise that uint2 suppresses early copies. Required gate: inspect actual code object for packet loads before current WMMA and absence of result-consuming component copies/early waits across each row group. Report registers, occupancy, scratch/private bytes and all remaining drains. Required waits must not simply be removed: a read of a pending result requires completion. No inline-assembly asynchronous-copy assumptions are used. Then full baseline/candidate hidden/final/oracle checks and matched timing are needed; source generation is not qualification.

## Actual compiler gate

Parent compile39751 exited0. Offline extraction found256VGPR,38SGPR,55,296B LDS,0private/0spills and no scratch instructions. Frozen AoSoA likewise uses256VGPR/55,296B LDS, so no improved allocation occupancy is claimed.

Gate **PASS**: steady-state code/LUT requests0x9c528..0x9c740 write directly to persistent code registers and LUT pairs v193:v208. All eight LUT b64 plus eight code b32 requests precede current matrix work, whose first WMMA is0x9c90c. No vmcnt drain or LUT-result component copy appears between these loads and current WMMA. Unlike prior AoSoA's0x9c564/9c61c/9c6d4/9c78c waits, the outstanding-payload drain is deferred until0x9cad8, AFTER the K16 matrix-loop backedge0x9cad0 and immediately before the postmatrix barrier/next-tile decode. The stage backedge0x9d0c4 returns to0x9c480, so this is the repeated steady-state path rather than initialization-only scheduling. Existing LDS fragment waits remain.

Source/codeobject/resource hashes and window counts are in `isa-gate.json`. This establishes the requested machine scheduling change; numerical tests and performance remain **UNRUN**. No GPU was used for this gate.


## Numerical and warm timing qualification

GDB53543 completed normally. Every actual packed BF16 word and inverse code/table check, full hidden output and routed final output passes unchanged. The candidate includes transient repacking on every invocation. Raw paired windows and medians are retained in timing-summary.json; complete FFN does not establish a material win despite successful deferral of the measured early waits. This is not a production integration or new HTTP throughput result. The next action must profile the remaining packet/decode/WMMA dependencies rather than assume the ISA scheduling improvement solves the bottleneck.
