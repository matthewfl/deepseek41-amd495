# Exact-shape BF16-output hipBLASLt ALL screen

Private fixture commits 0215582/7a1e88d. Session83293 compiled/query-only; session37015 completed all four production-shape experiments under exclusive nonblocking `~/.cache/ds41-gpu.lock`. No production backend or power configuration changed. Installed Lt version100202. Frozen paired library hashes and exact compile/link command: build-plan.json. Raw GDB logs include normal inferior exits.

| Role | M,N,K | ALL / supported | rocBLAS TF/s | best Lt TF/s |
|---|---|---|---|---|
| output B |5120,1024,8192|128 /64|20.524|16.290|
| output B |5120,2048,8192|128 /57|19.891|16.604|
| shared gate OR up |2304,4096,5120|128 /57|23.967|17.178|
| shared gate OR up |2304,8192,5120|128 /55|24.265|17.438|

BF16 inputs/output, F32 accumulation, TN column-major, batch1, 256MiB workspace cap. Each ALL algorithm was checked against the exact descriptor with matmulIsAlgoSupported; no supported algorithm exceeded the cap. Every supported default-configuration algorithm received a warm call and median-three event screen; all screens completed before the20s/case cap. Top3 received >=600ms sustained reranking; final winner and rocBLAS received alternating >=600ms each, median three approximately250ms windows. No splitK/WGM tuning. Thus complete refers to returned algorithms at their default configuration, not all possible tuning knobs/library versions.

All four winners were global algorithm6834, already in the original16 heuristics. No better off-the-shelf ALL default algorithm was found; rocBLAS remained faster. These are GEMM-only achievable measurements, not a universal hardware roof or end-to-end runtime prediction. Shared GU is one matrix, not fused gate/up/activation; output B N1024/2048 is per-member while shared N4096/8192 is packed.

Selected winner full outputs were finite. Full NMSE versus rocBLAS2.18e-9 to3.38e-9;64 independent FP64 dot samples/case yielded2.05e-6 to3.01e-6 NMSE for both libraries, including BF16 output rounding. Other screened algorithms were API/runtime screened, not independently numerically qualified. This experiment does not validate changing model activation precision.

An earlier synthetic output-B4096 timing attempt was deliberately interrupted when parent corrected scope; it is excluded. Query-only counts additionally exist in the cache for wider synthetic shapes, not performance evidence. No new test follows this result.
