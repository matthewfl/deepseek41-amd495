# Paged streaming WMMA split-KV prototype

`GGML_CUDA_MLA_STREAM_WMMA_SPLITS=4` or `5` opts small-q paged streaming WMMA into contiguous16-key-tile partitions. Default1 retains existing scheduling. The prototype applies only to headgroup1,waves16,q<=5. Other configurations retain the old kernel. No K/V caching, selection approximation, or precision reduction is introduced: Q/K/probabilities retain the existing F16 boundary; output accumulators, maxima, denominators and stable LSE merge remain F32. Each partition handles the original chronological row sequence and exact map/mask; the sink contributes once in partition0, and inverse RoPE follows the merged output. A guarded denominator makes entirely empty/all-masked no-sink results zero.

Numerical outputs may differ: a partition has its own running maximum before rounding probabilities to F16, and the final F32 reduction is regrouped. Thus this requires meaningful numerical and actual target-quality validation before promotion. Bitwise reproduction is not expected. This file records a prototype, not evidence of qualified model quality or performance.

At q3,64heads,640selected+SWA rows, useful QK+PV is~0.252GFLOP/layer, and headgroup1 reads~7.5MiB latent values across12CTAs. EachCTA serially walks40tiles with6block barriers/tile and16-thread softmax phases. Splitting exposes48/60CTAs, reducing each critical path to10/8tiles while preserving aggregate row work. This makes a>=1.5x speedup plausible; it must be measured including merge.

Scratch is one stream-local existing-pool allocation of `q*heads*parts*514*sizeof(float)`: q3/head64/5parts=1,973,760bytes, q5=3,289,600bytes. The same RAII lifetime as existing split attention keeps it through the queued merge; it does not survive the operator. Admission explicitly reserves max5 for eligible paged small-q nodes even while OFF, allowing quiescent opt-in changes within the admitted envelope. Gathered graph cache keys include the normalized split count, so changed capture configuration cannot reuse an old graph entry. No extra CPU/GPU synchronization is introduced.

Bounded reproducer, caller holds GPU/build lock:

```
flock /home/llm-server/.cache/ds41-gpu.lock python3 tools/check_paged_attention_split.py --reference-build /home/llm-server/ds41-adaptive-runtime/build/server --output build/attention-split
```

The fixture compiles the actual modified HIP TU, verifies dispatch via an internal thread-local counter, and tests q1/2/3/5,ratios1/2,disjoint/shared selections,normal/high scores,sink-dominated and RoPE cases. It compares split1/4/5 against unsplit WMMA and an independent double dot/softmax/PV oracle over the same F16 Q/K boundary (8heads/token,allvisible640rows; oracle cases omit RoPE). Future compressed/raw NaNs must not alter earlier visible outputs. Tiny0/1/16/17/31row cases test empty partitions and sinks absent/present/dominant. Event/wall measurements include graph assembly and merge. No GPU build/run has occurred as of this prototype commit; results will be recorded separately.

## Model-free screen result

The actual-TU fixture built successfully and completed64 full-geometry cases (q1/2/3/5 ×ratios1/2 ×selection overlap0/100 ×ordinary/high-score/sink-dominated/RoPE), each tested with split1/4/5. All dispatch-counter checks and exact future-NaN isolation passed. Thirty additional split4/5 tiny0/1/16/17/31-row cases with sinks absent/present/dominant passed finite output checks, including entirely empty no-sink attention.

| q | Unsplit graph ms | Split4 graph ms | Split5 graph ms | Split4 speedup | Split5 speedup |
|---|---:|---:|---:|---:|---:|
|1|0.28865|0.12937|0.11812|2.23x|2.44x|
|2|0.29208|0.14403|0.14028|2.03x|2.08x|
|3|0.30601|0.16022|0.15913|1.91x|1.92x|
|5|0.31299|0.23642|0.23698|1.32x|1.32x|

These are means over three ten-iteration complete-graph event samples per case, including raw assembly, dispatch gaps and merge; warm model-free timings do not predict whole-model throughput. Split4/5 maximum NMSE against unsplit was7.37e-8/6.85e-8; maximum absolute deviation3.40e-5/2.34e-5. Against the independent double oracle (ordinary/high-score/sink-dominated cases, eight sampled heads/token,allvisiblekeys), split4/5 maximum NMSE5.77e-8/5.79e-8, compared with unsplit5.80e-8. Oracle maximum absolute deviation was3.65e-5. RoPE-case “oracle” columns in the raw log compare against sampled unsplit heads, not an independent RoPE oracle; exclude those rows when quoting independent-oracle statistics.

Raw measurements: `docs/evidence/paged-attention-split-gfx1151.txt`. The gate supports actual target-quality and whole-model performance qualification for q1–3, with split5 a reasonable first candidate. q5 is below the1.5x attention threshold. The feature remains OFF by default and no full-model quality or throughput approval is claimed. GPU lock released at terminal exit0; no further GPU tasks queued.

## Native integration checks before loading full weights

Integrate prototype2c380ec, evidence1092e47, helper correction746a54f, and the maintained-fixture selector follow-up. Build the normal native target under the shared lock after the FFN floor slot. The helper supports `--print-command`; its generated argv was compared byte-for-argument with the successful actual-TU compile command, including the correct split fixture source. Native integration then uses existing model-free fixtures:

- Attention map/batching fixture: `DS41_ATTENTION_SPLIT_VALIDATION=5`. This explicitly selects HEAD1,waves16 and split5. Default fixture and scheduling sweep force HEAD2, which would bypass the candidate; do not use the scheduling-sweep mode for this check. Serialq1 and batched paths both use split5, so exact mapping/state comparisons remain intact; do not weaken them to compare different algorithms. The new standalone split fixture provides the separate unsplit/double-oracle numerical check.
- Paged MTP engine: `DS41_ENGINE_FIXTURE_CASE=wmma DS41_ENGINE_FIXTURE_WMMA_SPLITS=5`. The DS41-prefixed selector survives the GPU test runner's GGML environment sanitization and selects candidate HEAD1/waves16 for both candidate verification and q1 reference. Retain existing exact KV/features, acceptance/rejection, rollback, completion, concurrency, retirement and continuation assertions.
- Existing target64K, metadata/admission and workspace fixtures should pass with max5 reserved. Verify the native candidate path actually dispatches before making a quality claim. Small-context engine tests alone do not qualify full64K token quality.

After native fixtures, use the parent's actual-checkpoint same-prefix token/logit/state comparison and normal HTTP qualification with `--paged-attention-splits 5`; keep acceptance ratio1, near-tie OFF and existing quality settings. A full-model speed claim requires that measurement, not micro extrapolation. No extra full-model load was performed by this agent.

## Integrated native precheck audit (master55c3c85)

CPU source review of the integrated maintained fixtures confirms that `DS41_ATTENTION_SPLIT_VALIDATION=5` selects scoped paged HEAD1 for both serial-q1/cropped controls and the batched candidate. `run()` resets the scoped reference selection before both reference compute and reference timing, and sets candidate HEAD1 before batched compute/future checks/timing. The initial scoped HEAD2 before backend initialization does not bypass the test: kernel selection reads the environment on each dispatch, after those resets. Scheduling-sweep mode is explicitly forbidden for split validation. Global HEAD2 remains unchanged for contiguous kernels. Exact serial-candidate vs batched-candidate comparisons and bounded cropped references retain their existing tolerances.

The MTP fixture's DS41-prefixed split selector sets global HEAD1,waves16,split5 after the GPU runner sanitizes inherited LUCE/GGML variables and installs executor defaults. The runner has no default scoped paged override, so the fixture's HEAD1 reaches paged dispatch. Verification and q1 reference share the candidate algorithm; exact committed KV/features, rollback and continuation checks are retained. The integrated MTP log reports the exact q1-reference cases and mapped matrix-attention execution, with terminal success in4.93seconds. The parent reports the144-case attention fixture passed in8.23seconds; its named copied log currently contains only CTest start/end markers, so the CPU audit does not independently attest detailed case stdout from that file.

The parent has started normal q2/split5 full-model HTTP qualification in `decode17-normal-split5-q2`. No kernel changes or further GPU/build tasks were performed during that run. Native fixture success and this source audit are prechecks; full64K quality, normal-owner behavior and the17decode/500prefill goal remain contingent on that qualification result.
