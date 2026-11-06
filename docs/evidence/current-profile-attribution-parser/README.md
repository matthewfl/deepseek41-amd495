# Terminal-only current profile attribution parser

`bench/analyze_correlated_prefill_profile.py` minimally extends existing interval analysis: imports `analyze_prefill_bands` partitions/unions, `analyze_cohort_phase_markers` innermost ranges and `analyze_cpu_hip_gaps` API classes. No runtime feature, GPU/build or bandwidth estimate. It additionally recognizes the current cached-selector GU symbol and separates native GU/down/preparation, retaining UNKNOWN symbols explicitly.

Before touching SDK CSV it requires successful launcher/controller terminal receipts, four accepted fresh requests at the declared actual context (default131072), zero cached tokens, unique matching request identities, count closure, and controller native PID matching unique cohort-marker PID. It then clips exactly earliest HTTP request start→latest request start+TTFT using measured monotonic/BOOTTIME offset, reporting boundary uncertainty. It refuses growing CSV inputs (size/mtime check) and preserves file hashes.

Two distinct outputs avoid ownership confusion:

- `.temporal.json`: existing disk-backed disjoint cohort wall/phase/band/layer interval report, with actual marker counts and closure. Parents and nested phases are not added as independent budgets.
- Main JSON: unique native-PID HIP Correlation_Id joins kernels to API and innermost existing ROCTX scope. APIs crossing stage/clock boundaries, non-owner threads, absent or ambiguous correlations stay explicit. Dispatch calls are counted once in each grouping. Reports kernel duration sums and interval unions separately, families, launch phases, band/layer/member, most-specific range, unknown symbols and HIP API counts/unions. Family/launch-phase unions can overlap; fractions use whole HTTP wall. Most-specific child labels are separate from parent budgets, not summed with them.

No kernel interval or wave/API label is hardware busy, critical path, physical DDR or removable CPU time. Kernel absence excludes SDMA. Launch ownership may differ from the temporal execution phase; that mismatch is counted. A kernel CSV lacking Process_Id is joined only within the controller-authenticated unique marker PID. GPU family names do not identify every dense projection's model role.

## Completed CPU validation

Original94875 and guarded66474 both returned0, single CPU thread/nice19. Only finalized `four16k-cpu-hip-profile-v1` was parsed, with explicit `--control control16k --context-tokens16384`; no live v4 CSV was opened. Reviewed result: four actual16384-token prompts,65536fresh/0cached, accepted=true;291574 kernels,291574 unique HIP correlations. Kernel sum143.238880407s versus union143.238868776s. HTTP partition, phase union and band union closures are zero. Family overlaps remain separately reported. Full output is in `~/.cache/ds41-runs/current-profile-attribution-validation-v1/attribution-reviewed{,.temporal}.json`; concise reproducibility inputs/results are committed.

Independent semantic anchors confirm more than mechanical count closure:

- Prepare dispatch988 / correlation957711: `__amd_rocclr_copyBuffer` ← `hipMemcpyAsync`, fully inside `ds4.cohort.prepare_member`, band0/layer0/member0.
- Packed dispatch2496 / correlation965096: `rms_norm_f32<1024,true,false,false>` ← `hipLaunchKernel`, fully inside `ds4.cohort.packed_compute`, band0/layer0.

Exact rows/timestamps are in `semantic-anchors.json`. These were extracted with bounded early-stop scans after temporary join DB deletion, not another full analysis or GPU measurement.

## v4 execution plan — after authoritative terminal only

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/analyze_correlated_prefill_profile.py \
  /home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-hip-profile-v4 \
  --output /home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-hip-profile-v4/correlated-analysis.json
```

Default requires4×131072 actual prompt tokens and accepted zero-cache receipt. It does not interpolate missing bands/layers/members or rescale older times. Attribution is instrumented-current-run only;1000TPS target implies524.288s for524288fresh tokens, but no old-profile fractions or profiler slowdown are converted into forecasts. Monitor owner will signal all terminal handles/pins before this command is run. Current v4 analysis has NOT been executed in this preparation task.
