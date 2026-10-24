# Native B3 / adaptive qcap4 same-state screen

The bounded native-only diagnostic completed in 30.828 seconds, exit0. No
full target weights or target forward were loaded. Two chronological passes
per phase/block used the real saved feature windows; B2 hidden, confidence
hidden and proposal chains matched all78 original captures exactly. B3 adds
one official mask row by copying saved mask embedding row1 after checking
checkpoint `dspark_noise_token_id`; checkpoint block5 stays immutable.

| Uncensored phase | B2 two-proposal prefix | B3 three-proposal prefix | Known d3 reached / correct | Mean extra core+head ms |
|---|---:|---:|---:|---:|
| Cold,51 states |75|94–95|30 /21|1.115|
| Continued,25 states |36|53–57|16 /15|2.836|

Third gold comes ONLY from the original accepted-two branch's target bonus,
and is used only when the new first two proposals match that branch. Unknown
branches remain bounds (cold013; continued002/003). Final rounds are censored.
These are teacher-forced saved states, not new serving trajectories or task
quality measurements. B3 changes proposal numerics; strict unchanged target
verification preserves the target acceptance contract.

Core cost uses chronological pass1; the head has one synchronized sample per
state. Paired median core+head increases are1.783/1.818ms. Means include their
cold and shape overheads. Target q4 compute, new replay-cache churn and wider
Engram costs are NOT included, so these numbers are not a serving TPS forecast.

Actual maintained public-session selector also passed exit0:

```sh
DS41_DRAFT_BLOCK_VALIDATION=3 DS41_DRAFT_CONFIDENCE_VALIDATION=1 \
DS41_DRAFT_QCAP_VALIDATION=4 python3 tools/run_gpu_test.py \
  build/q4/ds41-gpu-paged-dspark-session
```

It checks real effective3/qcap4 forwards, q4 execution, append4 continuation,
allaccept/reject/fallback/cancel and isolated/interleaved exact token, feature,
state and journal outcomes. The retirement report uses40 outputs with
(4,1,3)×5 so q4 receives five real samples, passing the existing four-sample
cost warmup without modifying controller thresholds. Both normal HTTP-style
retirement and legacy finish report measured q4 cost. An earlier three-step
version failed the stronger cost assertion as expected; it was not a passing
qualification. CTest: `ds41-gpu-paged-dspark-q4-block3`.

Evidence: [summary](evidence/mtp-qcap4-b3/summary.json),
[driver](evidence/mtp-qcap4-b3/driver.log),
[actual session](evidence/mtp-qcap4-b3/session-q4-final.log).
Input: `~/.cache/ds41-runs/mtp-q4-phase-screen.json`, derived from
`decode17-q3-seed-block2-confidence-capture-v1`. Source leaves e01e57a,
f878b2a,6ce4282,5590fe6. Isolated binaries link existing root native libraries
read-only; all compilation/GPU execution used the shared lock. Native normal
64K qualification remains required before promoting this profile.
