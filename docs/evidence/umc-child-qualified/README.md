# Qualified unprivileged memory and paired expert-backing stage children

Original controller3052 exits0; GDB memory inferior999629 and paired-FFN inferior999669 exit normally. Shared GPU lock released after both children. Total user-only qualification74.560s. All frozen source/library/input/payload pins match before and after. No MSR access, root execution or physical counter measurement occurred; these are fixture/protocol/numerical qualifications, not calibrated DDR results.

Final source chain: preparationb41c0d02, paired backing/controller3863d948, and this qualification receipt. Source files are `bench/umc_phase_protocol.h`, `umc_memory_child.cu`, `umc_ffn_stage_phases.inc`, `umc_payload_backings.inc`, `prepare_umc_children.py`, `qualify_umc_children_protocol.py`. Frozen `/home/llm-server/.cache/ds41-runs/umc-children-v1/jobs.json` is copied here. Its PREPARED status records when it was frozen; this separate receipt establishes successful subsequent qualification with exactly those binaries/pins. Both children execute UID/EUID1001 with unlimited existing memlock; only the separately reviewed root coordinator may bracket counters.

## Memory child

All nine phases complete exact JSON READY/GO/DONE/ACK, followed by final numerical/guard PASS and exit0. Initial/final idle are1.1s. Read512MiB/1GiB/2GiB and write512MiB/1GiB/2GiB each execute1024 passes (512GiB/1TiB/2TiB logical payload), captured16 nodes per bundle. Read times2.278/4.570/9.191s; write2.459/4.928/9.829s. These are GPU event intervals only; no hardware traffic count exists here. Cache8MiB executes77056 passes in1.103s using256-node bundles. Exact child wall_ns and logical input/output payload counts are in the raw JSON log.

Original validated read kernel/checksum is reused. Every read checksum matches the independent n(n-1)/2 result before/after; all varied write words match the CPU formula before/after;128-byte prefix and footprint-end guards pass. Each captured write node has distinct seed17+j. All validation and setup occur outside the GO/DONE windows. GPU completion does not force final dirty MALL lines to DRAM; no tail flush is inserted. Final PASS numerical_pass/guards_pass=true; immutable_pass=null because writes intentionally mutate their buffer.

## Expert payload backing and ownership

The native arm uses original per-component hipMalloc payloads. The mapped arm uses the ACTUAL production `PinnedExpertStorage::allocate_and_fill`: one expert owner,256-byte component alignment, page-rounded budget, hipHostMallocNonCoherent, same host/device VA assertion and mlock. It does not emulate only the flag.

All384 compact3-component owners and48 authentic native6-component owners have byte-identical mapped mirrors. Every component is copied through CPU storage and compared byte-exact at publication; GPU-read payload checksums match the original bank and remain unchanged after all phases. Both banks remain resident simultaneously. Mapped physical charge is4,724,490,240B. Native pointer attributes report type2/device, unmanaged, flags0; mapped attributes type1/host, sameVA, flags2147483648 (NonCoherent). Scratch remains the ordinary fixture's local GGML device buffer, type2. This reproduces EXPERT backing, not the server's entire workspace/ownership/pressure context. Both resident banks alter warm capacity compared with serving.

Inputs/routing/shared data use the same fixed RNG seed and historical IDs across backing arms. All83,865,600 final F32 words compare bitexact across arms. After all graph/session users retire and synchronize, mapped owners are cleared and real PinnedExpertBudget used/physical counters return0. Original hipMalloc owners are freed only after final checks. Final FFN PASS numerical_pass/immutable_pass/guards_pass=true.

## Four BIG stages per arm

Order is native_payload_{compactGU_BIG,compactDOWN_BIG,nativeGU_BIG,nativeDOWN_BIG}, then mapped_payload_ same four roles. Current02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c HIP DSO is unchanged. Capture actual production kernel parameters; verify exact BIG templates/grid/block; clone producer prefixes to obtain canonical output-region oracles; repeat one-node graphs with the same owners. Each phase has>=1.1s GPU work, and DONE reports exact calls/valid routes/useful FLOPs/issued16 work plus semantic byte domains. Logical total request bytes stay null rather than converting lane references or encoded weights into physical DDR.

Compact BIG valid routes35668, issued16 rows36912; native BIG routes9751, issued16 rows9808. Sentinel/format-filter capacity is excluded from useful work. Full BF16 hidden region226,492,416B or F32 routed region1,006,632,960B matches its prefix oracle after every phase. The original complete graph then reproduces all83,865,600 final words. Source tensors/tables, full compact/native payloads, poisoned captured replay and16 output guard rows pass.

| Stage | Native calls /mean ms | Mapped calls /mean ms |
|---|---:|---:|
| Compact GU BIG |13 /85.458|13 /90.711|
| Compact down BIG |20 /57.383|19 /60.892|
| Native GU BIG |43 /26.137|40 /27.756|
| Native down BIG |74 /15.053|73 /15.139|

These sequential-arm qualification timings are NOT a paired ABBA backing-performance test or an architectural win. This is warm fixed-histogram BIG-only traffic with synthetic finite compact payloads/activations and authentic native payload mapping; neither cold production-layer traffic nor server TPS is claimed. Root must pass its separate idle/linearity/read-write/cache/64B-CAS calibration gate before interpreting any future counter values as physical bytes.

The parent now may assemble ONE reviewed privileged counter coordinator command with these qualified nonroot children and the separately qualified dense jobs. This document does not execute or authorize additional root commands itself. No child GPU work is queued after qualification release.
