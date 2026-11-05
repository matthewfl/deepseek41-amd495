# Scoped grouped MXFP8 batched BLAS: measured, no production integration

Private branch `perf/grouped-output-batched`, worktree `/home/llm-server/ds41-grouped-output-batched`, based9fe9b0f. Source modifies only the matching gfx1151 output-A geometry: MXFP8[4096,1024,8,1] × F32[4096,N,8,1], N EXACTLY512 or2048, default precision, contiguous weights/output, actual permuted input strides[4,131072,16384,4096*8*N*4], local device or CUDA_Host buffers. Other widths/geometries/precision/split/remote paths unchanged. These restrictions are checked identically by execution and metadata sizing (metadata may admit unbound tensor descriptors).

Current MXFP8 dispatch takes the generic matrix loop, submitting eight distinct-weight GEMMs. Candidate decodes all weights into transient BF16, uses the existing noncontiguous F32→BF16 converter once, existing strided batched GEMM with BF16 input/output and F32 accumulation, then converts output once. No custom GEMM, persistent weight cache, model/loader change or precision-policy change. Both paths decode the same total weight bytes. Launch/packing amortization is the proposed benefit, not8xless weight traffic.

|N|baseline ms|candidate ms|baseline/candidate|baseline cold pool charge|candidate cold pool charge|
|---|---:|---:|---:|---:|---:|
|512|3.07807708|3.64924097|0.8435x|23,130,112B|114,511,872B|
|2048|14.9568415|12.0360031|1.2427x|66,068,480B|246,632,448B|

One fixed candidate, paired immutable libraries, actual GGML operator, synthetic deterministic MXFP8 weights/F32 inputs. PerN baseline then candidate under gdb, in alternating baseline/candidate processes; three warmups, seven captured-event repeats, discard two, median five. No full model. All gdb processes exit normally. Full candidate versus baseline reference BEFORE timing reports NMSE/maxabs0; direct bytecmp confirms identical entire output files at bothN. Sixty-four sampled CPU independent dequantizer+FP64 dots with BF16 input/weight/output edges have NMSE/maxabs0 for both paths. Captured replay equals uncaptured output; every output is finite and has the expected BF16→F32 boundary. This is not a full-model quality claim.

Pool sizing is a shared checked request helper: W=2*K*M*G, X=2*K*N*G, Y=2*M*N*G, all live concurrently. No F32 packing request in the candidate; existing NC converter consumes original strides directly. N512 raw109,051,904B, N2048 raw234,881,024B; separately rounded cold charges exactly match actual backend metadata above. Existing serial path additionally retains one F32 matrix pack and only one group's BF16 temporaries. The source CPU request-size test gains assertions for these exact counts/charges; standalone CPU test target was not executed during this window (actual backend compiled and metadata matched). Whole startup/native-owner admission has NOT been rerun; existing global466MB capacity must not be assumed sufficient merely because246MB is smaller. No production enabling.

Result: N512 regresses; N2048 gives a modest1.24x component gain, not the requested2x major path. Save source/evidence for review, no production integration or further tuning authorized.

Initial private backend compile failed before GPU because main include roots mixed #pragma-once identities with private headers. Builder now remaps ALL GGML include roots while verifying shared ABI header equality. Bounded retry9461 compiled and ran all four gdb cases, terminal0; lock release reported immediately. Raw commands/build source hashes and logs adjacent. No main source/library mutations. Immutable output binaries remain in cache, not Git.

The implementation remains on `perf/grouped-output-batched`, commit71fe83d,
with its private builder and benchmark. Main retains only evidence and the
reviewable candidate patch; its production backend is unchanged. The two
library processes ran baseline then candidate for each size; they were not
interleaved across libraries. Treat these modest timing differences as a
bounded screen, with possible order/thermal bias, rather than a serving gain.
No further tuning or integration follows automatically.
