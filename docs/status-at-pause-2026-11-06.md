# Status at the requested stop — 6 November 2026

Work stopped at the user's request at approximately 15:53 Eastern (20:53 UTC).
The 1000 aggregate prefill tokens/s goal is **not achieved**. Do not restart
benchmarks or optimization until the user asks to resume.

## Validated server performance

The latest validated untraced run is **569.632 aggregate tokens/s**, processing
four independent fresh 131072-token streams (524288 tokens) in 920.398 seconds,
with zero cached prompt tokens. The previous best was 573.333 tokens/s. Power
mode, activation precision and adaptive expert policy were unchanged.

The target requires 524.288 seconds, so the latest run needs 396.110 seconds
less elapsed time, approximately 43%. None of the recent experiments changed
production defaults or established a new server throughput result.

The complete current results, stage fractions, limitations and evidence links
are in [the current profile report](current-four-stream-profile.md).
The [stage ledger](prefill-stage-ledger.md) records prior decisions.

## Work completed most recently

- The full-server HIP profile completed and was attributed by API correlation:
  dense GEMMs 273.941 seconds; routed expert GEMMs 359.514 seconds; attention
  and its packing/inverse-RoPE work 118.886 seconds. Its instrumented throughput
  is not comparable to the untraced headline as a regression test.
- The default IREE-generated BF16 Q_B kernel passed numerical checks but took
  11.799 ms versus rocBLAS at 7.097 ms. Its complete instruction trace did not
  justify a simple earlier-prefetch or barrier-removal fix. It is not integrated.
- The packed native decoder passed numerical checks but improved mixed-roster
  complete FFN by only roughly 0–2%. It is not integrated.
- Current-module expert-kernel counter captures completed, using a retained
  late-context route histogram, reconstructed token assignments and synthetic
  inputs. Numerical, replay, immutable-input, native-library and dispatch-scope
  checks passed. All six remaining-stage captures exited normally.

| Representative BIG expert kernel | Duration ms | Useful TFLOP/s | Read request GB | Write request GB |
|---|---:|---:|---:|---:|
| Compact gate/up | 93.827 | 17.94 | 6.1327 | 0.1872 |
| Compact down | 57.899 | 14.53 | 5.6040 | 0.7299 |
| Native gate/up | 33.186 | 13.86 | 4.4522 | 0.0470 |
| Native down | 16.758 | 13.73 | 0.6399 | 0.1992 |

These rows are separate instrumented dispatches, not one full-FFN critical path.
GCEA request bytes are not independently proven physical DDR bytes. The fixture
is not an exact replay or census of the latest server run. The corresponding
[GU receipt](evidence/current-hist-selector-gu-counters/README.md) and
[remaining-stage receipt](evidence/current-hist-remaining-ffn-counters/README.md)
retain exact work denominators, balanced controls and reproducible analysis.
Current down-projection writes match their output payload; the older write
amplification issue is absent.

## Unfinished experiment, preserved without running

The proposed next discriminator was a matched native-expert gate/up comparison
against **rocBLAS** at 1219 rows. The earlier complete vendor comparison used
hipBLASLt only, whereas existing pure-BF16 controls measured rocBLAS faster.
A useful comparison must include weight expansion, input gathering, the existing
native input/hidden precision conversions and complete output checks.

The small host compiled successfully, but **no GPU execution, numerical
qualification, timing result or integration exists** for this new experiment.
Independent host/ABI review and runner preparation are unfinished. Do not treat
this as a runnable qualified benchmark.

Preserved WIP:

- Worktree: `/home/llm-server/ds41-prep-packet`
- Branch: `bench/current-prep-packet`
- WIP commit: `fe0a18ac`
- Files: `bench/check_native_rocblas_gu_module.cpp` and
  `bench/run_native_rocblas_gu_module.py`
- Local artifact: `~/.cache/ds41-runs/native-rocblas-gu-q1219-v1/`
- Compile receipt: original tool result `70a9f9`, terminal exit 0; no device-code
  compilation occurred. Frozen helper HSACO and the host binary are preserved.

An offline equivalence check found that the old vendor fixture's native GU
instructions differ from the current production module. Reusing its old baseline
unchanged would be invalid. The WIP host therefore launches the current module
and reuses only the earlier helper kernels; that ABI still needs review.
The equivalence receipt is at
`~/.cache/ds41-runs/native-hot-vendor-current-equivalence/receipt.json`.

## Repository and process state

The maintained worktree is `/home/llm-server/ds41-adaptive-runtime`, branch
`perf/four-stream-prefill`. All completed current-stage profiling work is merged
through `d124b02e`; this status document is committed afterward. The unreviewed
rocBLAS WIP is deliberately kept on its experiment branch.

The active agents were interrupted. A process and lock check at the stop found
no running benchmark, profiler, GDB, compiler or inference server belonging to
this work, and no held GPU/suite/model-quality lock. Completed capture handles
3971 and 32551 are terminal with exit 0. No new tests were launched during wrap-up.
Historical worktrees and artifacts were retained; this stop did not authorize
removing potentially useful evidence or unfinished work.

If the user resumes, first review this status and the existing receipts. The
next pending action is to review the preserved native-rocBLAS host, not to repeat
IREE, the completed stage profiles or already-rejected local kernel controls.
