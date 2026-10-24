# Scalar confidence alongside the draft shortlist

The existing1K/4K greedy draft shortlist can now emit the existing confidence classifier without restoring the full BF16 vocabulary projection. Confidence-off execution is unchanged. Sampling, approximate acceptance, acceptance audit, logit margins and full-logit requirements retain their previous exclusions/fallback. No adaptive-width thresholds, width choices, target kernels, model weights or public configuration were changed.

The three confidence-only exclusions were policy guards, not mathematical dependencies. A classifier depends on raw hidden and the previous token's existing Markov-W1 row; both already exist in the fused graph. It now runs beside shortlist selection/reranking, returning its scalars through the same pinned staging and **single existing synchronize** as proposal IDs. No extra GPU/CPU roundtrip, weight owner or CPU weight-view API was added. Startup MTP sizing explicitly enumerates confidence combined with both shortlist sizes rather than assuming an old bound covers the newly reachable graphs. No admission cap is increased.

The maintained `ds41-gpu-draft-shortlist-confidence` fixture exercises the actual production fused API with5120-dimensional inputs, BF16 confidence coefficients and256-rank Markov rows. A backend trace callback counts actual `DS41_VOCAB_TOP1` dispatches and requires exactly one per proposal, proving scalar output did not silently force the full head. It compares every finite probability against an independent F64 CPU dot/sigmoid using **the IDs returned by that same proposal chain**. Q2/q3/q5,1K/4K cache toggles and confidence on/off are covered. Matching full/shortlist proposal chains have identical confidence.

A second case intentionally produces a genuine coarse/full-head disagreement using normally packed weights: a single large BF16 spike wins the full head while row-mean sign scoring excludes it from1K. A unique ordinary winning row avoids depending on approximate boundary-tie membership. The full first token is129279, versus shortlist17. Their second-depth probabilities differ0.5312094 versus0.7981868, each matching the CPU classifier using its own actual previous ID. Confidence on/off keeps this deterministic shortlist chain unchanged.

Row alignment is explicit: capture files contain unpadded core rows. The serving call first copies them behind a dummy row, and the public head stage skips that dummy. Thus proposal depth0 uses **captured row0**, and depth1 uses captured row1. The fixture reproduces this padding and indexes its independent CPU oracle by unpadded capture row. The earlier offline CPU confidence analysis had the correct alignment.

## Bounded timings

Two-proposal1K head, three untimed warmups per mode block,15 measured calls per block in OFF/ON/ON/OFF order. The trace callback proving dispatch is installed in both modes. Walltime includes existing uploads, readbacks and wait.

| Vocabulary | Confidence off | Confidence on | Increment |
|---|---:|---:|---:|
|4096|see raw log|see raw log|under0.2ms|
|129280|2.1383ms|2.2113ms|0.0731ms|

The larger test uses the actual vocabulary/head geometry with synthetic BF16 weights (1.324GB), not a full model. The first complete bounded run measured0.0923ms increment at the same shape. These are component measurements with a lightweight observer and no confidence interval, not end-to-end TPS or a confidence-policy quality claim. Cold held-out calibration is still required before selecting a policy.

The64-combination CPU eligibility test passes. Both small and full-vocabulary GPU fixture runs pass, including actual dispatch proof, graph sizing, independent classifier, matching and divergent chains. All builds/GPU work used exclusive `ds41-gpu.lock`; root libraries were linked read-only with an isolated updated `dspark_head.cpp` object. An initial overlay accidentally inherited benchmark `NDEBUG`, eliding assertion-wrapped test calls; the helper was fixed and the fixture now refuses an assertions-disabled build. The final results are in `results.log`.

Root can rebuild the maintained targets and run:

```sh
build/server/ds41-dspark-draft-vocab-policy
python3 tools/run_gpu_test.py build/server/ds41-gpu-draft-shortlist-confidence
# Optional same-source full geometry screen, under the shared lock:
flock /home/llm-server/.cache/ds41-gpu.lock \
 build/server/ds41-gpu-draft-shortlist-confidence --full-vocab
```
