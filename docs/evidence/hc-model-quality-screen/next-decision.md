# HC follow-up decision: stop qualification

The existing failed predeclared quality screen remains failed. Identical greedy winners do not waive its six numerical failures. Keep the fusion default OFF and the proposed integrated benchmark unlaunched. No additional GPU/model runs or FP64 reference arm were performed or are planned by this decision.

## Read-only actual-model trace attribution

`eligible-HC-cost-audit.json` retains every selected kernel's dispatch ID, HIP correlation ID, API interval, enclosing exact GGML node marker, kernel timestamps, and input CSV SHA256. Reproduce with `python bench/audit_hc_model_quality_cost.py ~/.cache/ds41-runs/hc-model-quality-v3/run-v3 --output /tmp/hc-cost.json`. Selection joins the kernel correlation ID to its HIP API and requires that API's complete interval inside exactly one eligible RMS or coefficient-MUL_MAT dispatch marker. Kernel execution must also be inside its full-prefill marker. Thus host enqueue markers are not mistaken for GPU execution intervals.

| Case/arm | Full-prefill ROCTX wall ms | Eligible stage kernel sum ms | Selected kernels |
|---|---:|---:|---:|
| systems2049 OFF | 9067.016890 | 0 | 0 |
| systems2049 ON | 9099.576289 | 0 | 0 |
| science4097 OFF | 12722.437201 | 205.190640 | 84 |
| science4097 ON | 12883.446116 | 52.614558 | 84 |

Science OFF comprises 42 RMS kernels (71.843720 ms) and 42 SGEMMs (133.346920 ms). ON comprises 42 partial kernels (52.138360 ms) and 42 finish kernels (0.476198 ms). The eligible-stage reduction is 152.576082 ms, 1.1993% of OFF prefill marker wall; eliminating that entire OFF stage would remove at most 1.6128% of that measured envelope, assuming the remaining schedule unchanged. These are scope bounds, not measured whole-prefill savings: ON's profiled whole-prefill wall is larger. Single profiled runs, differing contexts and remaining work forbid a performance conclusion. Startup/load time is excluded by these markers. This normal monolithic diagnostic uses a frozen initial expert roster; it is not the concurrent paged serving path. **Do not rescale either percentage to 128K, aggregate TPS, or full-server gain.**

## Why systems2049 is fallback-only

`runtime/src/deepseek4/deepseek4_backend.cpp:5006` invokes `ds4_plan_prompt_bands` for the enabled monolithic multi-band path. `runtime/src/deepseek4/deepseek4_prefill_plan.h:35` forms bounded bands and merges a final undersized/small tail when it fits. With chunk2048 the 2049-token prompt becomes one 2049-row band, whereas 4097 becomes [2048,2049]. The qualified fusion matcher in the candidate `ggml-cuda.cu:6391` explicitly requires F32 input/norm [20480,2048] and mix [24,2048]. Consequently the first case never qualifies. In the second, trace proves two HC operations at layers0–20 on the first2048 band; later causal-cone suffix slicing (`deepseek4_graph.cpp:16243–16259`) reduces/removes it. All other observed rows are ineligible. The trace—not prompt length alone—defines exercised coverage: 16 active heldout positions, with the other16 fallback-only and bitwise equal.

## Bounded alternatives considered, not authorized

An independent HC-only FP64 trajectory would evaluate RMS sums and coefficient dots in FP64 from exact F32 inputs/weights, cast the resulting mix to F32, and preserve Sinkhorn and all other model dtypes/policy. It could compare OFF/ON closeness to an independent arithmetic reference, but cannot itself establish semantic quality. No ready full-model reference arm exists. At the observed42 eligible operations, dots cost about84.56 GFLOP, plus about7.05 GB activation readback for a CPU reference; actual CPU/transfer cost is unmeasured. It requires a new carefully qualified interception/reference implementation and another roughly4.5-minute model startup, with additional bounded reference overhead. This investment is not justified by the present benefit bound.

A smaller implementation alternative is four new independent4097-token prompts with64 fixed teacher-forced continuation tokens each, same frozen roster and native runtime. Existing machinery can collect these without a new API. Two arms would require roughly9 minutes startup plus a few minutes inference (estimate, not a guarantee). Paired heldout NLL and uncertainty would need predeclaring before data. This would offer direct predictive-loss evidence, but256 correlated positions remain only a local screen; it cannot erase the existing failed numerical screen or justify general nonregression.

Decision: stop HC qualification for now. A stronger serving-level benefit justification would be needed before investing in either option. No postfit thresholds, new kernel, FP64 arm, heldout suite, integrated benchmark, or default change follows from this receipt.
