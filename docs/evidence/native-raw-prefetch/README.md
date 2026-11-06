# Native raw packet/exponent prefetch discriminator

Source preparation follows the [current postpacket ATT](../native-packet-current1024-att/README.md). This isolates load placement, not a new decoder or geometry. Generate with `python3 bench/prepare_native_raw_prefetch.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output ~/.cache/ds41-runs/native-raw-prefetch`.

Only qualified BM64 native GU changes. Each256-thread CTA covers64weight rows with two row groups/thread; four named uint2 values retain gate/up packet+raw exponent for both groups, eight nominal payload VGPR. They load in existing `load_regs(nextK64)` before current WMMA; the exact levels/sign/scale/BF16-rounding decoder consumes them in later LDS publication. Activation loads, BM64/BN128/WTM32/WTN32, accumulator order and36,864B LDS remain unchanged. Current164VGPR allocation plus payload/address/control overhead is expected around176–192, but actual compiler allocation decides. Original alignment/dimension/full-M guards and original loader fallback remain.

Required gates before GPU: scratch/private0; actual raw packet/exponent loads before current WMMA without an immediate dependent drain; decode and canonical LDS stores after current matrix; record allocation/residency changes without clamps. Only if supported: full canonical outputs/FP64 spots and current fixture fullpipeline uniform/hot/disjoint/Q1024 ABBA. No performance claim from source preparation.

## Isolated BIG gate and setup correction

The initial generator also enabled the same load-placement change in nativeSMALL; its setup run is **unqualified**. During attempted clean early stop the wrapper/child transition raced and left an orphan GDB/inferior after flock release. Parent detected overlap with another correctness-only fixture. Both known orphans were terminated and verified nonrunning; no timing from that run is used. Failure logs remain in `native-raw-prefetch`. The runner now tracks descendants and their possibly distinct PGIDs continuously, kills/reaps every known group/PID on timeout/exception, verifies nonrunning descendants, and supports STOP between children while holding the enclosing flock.

Corrected artifact: `~/.cache/ds41-runs/native-raw-prefetch-big-only`. Explicit predicate now requires BM64 **and BN128**. Compile normal0. BIG190VGPR/68SGPR/36,864B LDS/private0/spills0; SMALL returns to baseline102VGPR/60SGPR/27,648B LDS/private0. Across257 non-BIG functions254 are byte-identical. The remaining SMALL GU and two native-down functions differ only in PC-relative constant-address adds: the audit verifies every changed instruction follows `s_getpc_b64` and resolves to the identical constant target. All other instructions and function lengths are identical.

Steady BIG raw loads issue at0x525fa0..0x526034 into v148..155; the first current-stage WMMA is0x5261b8. No vmcnt drain lies between this load batch and matrix issue. Payload decode remains after the matrix group. This satisfies the scheduling discriminator; increased allocation164→190 remains a real resource cost, not assumed equal residency. No hardware/workgroup barrier or arithmetic order changed.

## Qualified measurements

BIG-only Native1 eight-process and Native48 four-process GDB runs all exited normally. Every scenario preserves split/packed/replay checks and cross-library **complete BF16 hidden + complete F32 final output hashes**. Independent16 native hidden spots reconstruct deterministic input, canonical FP4/BF16 weights and FP8/BF16 activation boundary, perform FP64 dots, then preserve BF16 G/U and SwiGLU/routing boundaries: NMSE0/maxabs0 for these spots. This spot reference is independent reduction arithmetic, not a general claim of GPU/CPU bit identity.

The authentic48-native fixture uses the original288 six-address payload files, synthetic activations/routes and383/336 synthetic compact expert controls respectively. It is not replay of authenticated selected runtime versions. Native1 Q1024 remains a minority-route diagnostic, not a decisive whole-pipeline performance sample.

| Native48 roster | Baseline packed ms | Candidate packed ms | Ratio |
|---|---:|---:|---:|
| uniform |229.176|216.726|1.0574×|
| common hot skew |284.954|271.437|1.0498×|
| disjoint96/stream |242.860|240.045|1.0117×|

These are medians of two process medians/arm in ABBA order; each process uses7event repetitions, discarding2warmups. Disjoint candidate processes differ230.004 vs250.085ms, so its small result is inconclusive. Native1 Q1024 uniform226.061→223.605ms; its other rosters~0.4–0.9% differences likewise do not establish a material whole-op effect. Full raw process numbers are retained in qualified/summary.json.

Separate same-binary SDK marker-scoped nativeBIG observations: uniform21.635→17.630ms, hot57.952→50.546ms, disjoint20.975→17.705ms (~18.5/12.8/15.6% reductions). Each is one instrumented packed dispatch; **not unprofiled stage timing or a server forecast**. Exact linked candidate MMB text/hash, DSO resolution/hash, complete-wave source gate, finalized trace hashes and normal completion receipts are retained. All jobs terminal; no production changes yet. Reproduce via run_native_raw_prefetch.py, check_native_raw_prefetch_spots.py, trace_native_raw_prefetch.py and analyze_native_raw_prefetch_results.py.

This supports the intended raw-load overlap mechanism locally, with a real164→190 register allocation cost. It does not project the~5% synthetic whole-pipeline result onto serving. The latest nativeGU67.563s stage and all other system costs still bound end-to-end benefit; the1000TPS goal remains unmet.
