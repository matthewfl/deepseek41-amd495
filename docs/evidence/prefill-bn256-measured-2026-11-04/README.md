# BN256 measured: exact, modest distribution-dependent gain

This follows the earlier DEFERRED resource concern. The candidate with five compact-GU register spills is a valid kernel and was tested, not discarded based on spills. One fixed geometry, no tuning sweep or production integration. Sourcecandidate9e7800e; maintained driver2cbdfa3 plus public-header snapshot closure fix in this evidence commit.

Actual E384/D5120/H2304/R6, four4096 owners versus packed16384.48authenticnative format4 plus336deterministiccompact format16; identical weights, activations, routing and shared inputs. Uniform256routes/expert, hot112–684, disjoint stream96. Both libraries are immutable paired74938da snapshots; public ABI headers pinned to that revision. One executable uses explicit LD_LIBRARY_PATH baseline then candidate. Gdb exits normally; five alternating event repeats, discard two, median three. Whole actual GGML pipeline includes input/ID/routing/shared packing, grouping, GU+activation+down, combine and outputscatter under HIP capture/replay. One exclusiveGPUflock covers benchmark compilation and both processes. No other heavy work overlaps timings.

|routing|baseline split4x4096 ms|candidate split ms|baseline packed16384 ms|candidate packed ms|packed gain|
|---|---:|---:|---:|---:|---:|
|uniform|668.267944|639.024902|500.828674|443.283234|1.130x|
|common hot skew|877.238831|796.759216|610.409241|610.217712|1.000x|
|disjoint stream96|482.297760|456.625519|512.686890|480.461334|1.067x|

Every full split/packed and capture/replay comparison is bitwise exact,NMSE/maxabs0. Direct cross-library fulloutput comparison1,006,632,960bytes is exact; SHA256`f800d855d3dee3f4e29920612d329b204c46ffd01cead15c0cc7eea03d2fc3ab`. Raw debugger logs, complete commands/headers/resources/source hashes and library hashes adjacent. No model/logit/serving throughput claim.

Candidate resources remain compactGU256VGPR/55,296BLDS/24private/5VGPRspills; compactdown193/46,080/12private/0spills; nativeGU179/46,080/0; nativedown178/46,080/0. The spills did not prevent correctness or modest speed gains. They were not grounds for a performance rejection. Measured whole-pipeline gain misses the requested>=1.5x improvement, is distribution-dependent and does not justify integration under the current goal. No further geometry tuning is authorized.

A first fixture compile failed before GPU execution because a partial frozen public-header set allowed `ggml-alloc.h` to pull a second `#pragma once` identity of `ggml.h`. The driver now snapshots ALL public headers from the paired revision; bounded retry compiled and ran normally. Kernel candidate was not changed. Session22819 terminal0 and lock release immediately reported to parent. No additional GPU work queued.

Reproduce only in an authorized GPU-free window:

```sh
python3 bench/qualify_prefill_bn256.py --frozen-root /home/llm-server/.cache/ds41-runs/prefill-bn256 --payload-dir /home/llm-server/.cache/ds41-runs/prefill-native-big-payloads --output /home/llm-server/.cache/ds41-runs/prefill-bn256-qualification --run
```
