# Same-device owner scope and exact 1MiB floor gate

Source now resolves absent view ownership through view_src (bounded64hops), then requires src0/src1/dst buffer types equal the cached ordinary CUDA buffer type for ctx.device. Null, foreign, peer-device and unknown types retain original dispatch. Standalone CUDA-host buft is conservatively excluded because the tested mapped owners use the ordinary local CUDA buft; there is no need to broaden owner scope to preserve that positive result. No HIP pointer polling or scratch/new numeric allocation. Existing gfx1151/contiguous/dim/alignment/1MiB guards remain unchanged.

Private one-TU build60428 terminal0. Final corrected host build/run36865 terminal0. No live jobs or locks retained; no main/backend rebuild or model run.

One exact single concat: F32[1024,128]+F32[1024,128]→F32[1024,256], 1MiB total. Same real native-provider vs locked normal-spill mapped owners as the large control. ABBA4processes per owner,5windows of100 synchronized graphs after3warmups; fullbyteoracle and all bank-used/physical refunds pass.

| Owner | Baseline pooled µs/graph | Candidate pooled µs/graph | Speedup |
|---|---:|---:|---:|
| Native | 11.53815 | 9.98290 | 1.15579× |
| Locked mapped | 14.60645 | 12.68765 | 1.15123× |

This single lower-bound size did not regress; retain1MiB floor without a geometry sweep. Raw windows retained; no sustained bandwidth/thermal/model claim.

Large graph recheck proves three GPU concat launches and zero D2D APIs after owner qualification, both native and mapped. Full41.94Moutput bitwise and3whole-graph capture replays pass. Pointer receipts explicitly show native HIPtype2 and mapped HIPtype1/sameVAhost/device while **both buft=ROCm0**. Thus the mapped owner remains eligible under the actual buffer-type guard. All ten original typed/fallback tests pass once more.

The first floor baseline's byteoracle/timing passed but its test cleanup asserted used0 before calling provider.context_destroyed(), leaving only the reserved opaque allowance logically booked. Failure retained separately. Corrected HOST-only teardown follows the existing stager pattern: free tensors/context/backend, declare provider context destroyed, then check complete bankused0. Same cleanup improvement applied to the large test helper. No production behavior, timing body, numerical thresholds or owner policy changed to pass it.
