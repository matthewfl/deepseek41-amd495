# Coherent ROCm 7.14 BF16 ALL algorithms and warm selected controls

This is a bounded model-free test, not an engine change. Existing earlier ALL
screens covered Lt100202 (system7.2), outputB/sharedGU and128 returned solutions.
The new wheel supplies Lt100401 and676 solutions, making this a genuinely new
library-version comparison. No splitK, WGM, opaque algorithm mutation or source
tile sweep was attempted. Power mode and numerical precision remain unchanged.

## Coverage and numerical contracts

Both tests use exactly the frozen deterministic payload generator (seed17421),
MXFP8-to-BF16 and F32-to-BF16 converters, T/N leading dimensions K/K/M, BF16 A/B
and BF16 output with F32 accumulation. Three batch1 serving shapes only:
Q_B32768×2048×1280, outputB5120×2048×8192, shared gate OR up2304×8192×5120.
The last is one projection, not fused gate/up, activation or a complete FFN.

Every returned solution is checked against the exact descriptor with
matmulIsAlgoSupported and a256MiB workspace cap. All eligible algorithms receive
an untimed poison fill and64 independent FP64 dot checks on the actual converted
BF16 operands before median-three GPU-event timing. Each sample must be finite
and sampled NMSE<=1e-5. These sampled checks are not full numerical validation
of every algorithm or a proof against all possible out-of-bounds writes.

Top three short-screen candidates receive sustained reranking. Each selected
winner additionally passes full output finiteness/NMSE versus rocBLAS and64FP64
spots, with the existing1e-5NMSE gate unchanged. No model quality claim follows.

The source/module converters, frozen executable assets, raw logs and runtime
maps are pinned in artifact-pins.json. Actual inferior maps contain coherent
7.14 hipBLAS, Lt, rocBLAS, HIP and HSA, without system/old copies of those DSOs.
The wheel assets remain in their preserved container overlay; nothing was
installed, copied into system paths or enabled for the server.

## Complete default-algorithm discovery

All676 returned algorithms were examined; none supported exceeded256MiB. The
120s/case screen cap did not truncate any case. All eligible timed algorithms
passed their sampled numerical checks.

| Role | Eligible/timed | Winner global ID | In original16 heuristics? | Short rocBLAS TF/s | Short Lt TF/s |
|---|---:|---:|---|---:|---:|
| Q_B |340/340|1078|yes|22.794|21.199|
| outputB |341/341|898|no|20.074|23.518|
| shared gate/up |340/340|1098|yes|25.408|26.077|

The outputB winner is a real off-heuristic improvement; a16-candidate screen
missed it. It still does not approach30TF/s. Short results are shortlist
selection evidence, not long-run serving operating points.

## Thirty-second operating-point follow-up

Each shape repeats only its selected algorithm, using a separate host binary
with unchanged payloads/converters. Thirty seconds of alternating rocBLAS/Lt
replay precede sustained reranking and six final alternating windows/library.
Each window's repeat count targets600ms from a calibration launch; actual totals
are reported, since drift can undershoot the600ms target. No profiler workers
are active. GDB normal exit, maps and full winner checks are required.

Read-only sysfs clock/power samples occur every50ms, time-aligned to host-observed
warmup-end and final-window markers. These are filtered telemetry, not exact
kernel-active clock counters. Power1_input and power1_average report the same
sensor and must not be treated as independent measurements. No throughput is
normalized by these clocks or transferred to full-server measurements.

| Role | rocBLAS ms / TF/s | Lt ms / TF/s | rocBLAS/Lt duration | Filtered median clock | Median power |
|---|---:|---:|---:|---:|---:|
|q_b-2048|6.978 / 24.621|7.322 / 23.463|0.953×|1.784GHz|53.999W|
|out_b-2048|8.292 / 20.719|7.140 / 24.062|1.161×|1.989GHz|54.002W|
|shared_gu-8192|7.715 / 25.051|7.557 / 25.574|1.021×|1.851GHz|54.001W|

## Decision and scope

No selected default Lt algorithm reaches30TF/s. Q_B remains faster with rocBLAS;
outputB gains about16% GEMM throughput from the off-heuristic solution; shared
gate/up is not a large new throughput class. This closes the proposed default-
algorithm search as a route to a large dense-engine gain. No production
integration or subsequent tuning sweep was performed.

GEMM arithmetic excludes conversions, allocations and complete graph costs.
The warm replay retains operands in ordinary device allocations; it does not
reproduce long-context cache or full-server CPU/DDR contention. No claim that
these rates form the full server's sustained roof is justified.

The current profile's outputB role is52.592 instrumented seconds. A roughly14%
GEMM duration reduction there corresponds to only about7.3seconds in that
profile under an additive, unchanged-others assumption. This is not an untraced
throughput prediction, nor enough to justify a major engine rewrite. Any future
integration needs complete-operation costs, memory/capture admission and a
fresh four-stream serving qualification.

Artifacts:

- `~/.cache/ds41-runs/rocm714-all-v1`: complete per-algorithm discovery, original66841.
- `~/.cache/ds41-runs/rocm714-steady-v1`: warm selected controls, original5920.
- `results.json`: compact every-algorithm status, sampled numerics, times and
  selected identities; full names are retained in the pinned raw logs.
- Reproduce CPU analysis with `bench/analyze_rocm714_algos.py`.
- Execution entrypoints are `bench/run_rocm714_all_algos.py` and
  `bench/run_rocm714_steady.py`, both explicit-run/shared-flock/GDB/bounded.
