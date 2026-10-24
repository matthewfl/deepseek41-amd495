# Causal confidence-width evidence: no deployable gain established

Do not enable another confidence/adaptive-width qualification from these data. On two existing real captured cohorts, thresholds fitted to the earlier half produce **no held-out advantage**: the later halves are all full-acceptance and select q3 throughout. A separate causal previous-round acceptance policy fitted to the512-token width grid regresses on held-out states. No GPU, build, full-model load or runtime change was performed.

`bench/confidence_width_cpu.py` reads GGUF metadata, the official BF16 confidence weight, F32 bias and only the needed BF16 Markov-W1 rows. It evaluates the existing confidence formula on recorded raw pre-output-norm `confidence_hidden`: `sigmoid(W*[hidden;W1(previous_token)]+b)`. Previous IDs are the actual recorded seed and first proposal. These are observable before target verification; labels are used only to fit the training half and score the held-out half. F64 CPU dot products are a diagnostic reference, not a claim of bit-identical GPU confidence or calibrated probabilities.

Both cohorts have authoritative QAT0/reference-linear1/input-RMS0 provenance: the32-case normal split5/draft1K run and the64-case reference screen documented in `speculation64k-reference-fixed3-20261023.json`. They are related continuation requests, not independent cold-context coverage. Threshold candidates use training confidence values only. The policy chooses q2 below the fitted second-depth confidence and q3 otherwise; measured frozen-grid q2/q3 mean costs supply its optimistic conditional cost model.

| Captures | Training / held-out | Fitted p2 threshold | Held-out q2 / q3 | Held-out improvement |
|---|---:|---:|---:|---:|
|32|16 /16|0.43153|0 /16|0%|
|64|32 /32|0.87164|0 /32|0%|

The confidence signal separates some early failures, but neither held-out half contains failures to exploit. Subtracting a hypothetical7ms from both width costs changes neither decision nor conclusion. This sensitivity is not a measurement of present seed-overlap width costs.

The512-output matching HEAD1 grid provides245 fixed-q3 rounds with acceptance/timing, but **no pre-verification confidence or logit margins**. A first-order causal policy can still use previous-round accepted count. Fit on the first122 rounds using training-only measured q2/q3 costs, it chooses q2 after previous acceptance0, and q3 after1 or2. Across the held-out123 recorded q3 states it chooses q2 on41, reducing outputs255→235. Conditional output/cost regresses1.76%, or1.44% after the hypothetical shared7ms cost subtraction. The test does not choose widths using future acceptance. It is teacher-forced one-step analysis: changing width changes future round start positions, so this is not an executable mixed-width trajectory or a TPS result. Switching/replay churn is omitted, making this comparison optimistic.

Existing production confidence width also has costs omitted by that optimistic model: its policy gate disables the1K draft shortlist and uses the full BF16 draft head. Earlier component/round evidence is approximately5.5ms versus2.2ms. Confidence is computed after the full MTP block and offered head chain, so a later narrow choice does not avoid that MTP work. The existing adaptive minimum width is2; q1 is only the external fallback/request cap. A q1 confidence policy would require a new control-flow choice and measured q1 cost, neither justified by these all-accepted held-out halves.

No universal rejection of confidence prediction is claimed. A credible next dataset would capture actual difficult cold rounds, including their raw confidence hidden, actual proposal previous IDs and strict target-prefix labels, and hold out a separate request/context. Existing continuation-selected captures and the hindsight17.03TPS oracle do not supply that evidence.

Reproduce with the existing NumPy environment (metadata and a few MB of capture reads only):

```sh
OPENBLAS_NUM_THREADS=1 /home/llm-server/llm-lab/envs/hnsw-vocab/bin/python \
 bench/confidence_width_cpu.py --root /home/llm-server/ds41-adaptive-runtime \
 --output /home/llm-server/.cache/ds41-runs/confidence-width-heldout-repro
```

The script reads no target head, MTP expert weights or model payload. Python compilation and the actual CPU script run pass. `summary.json` records every confidence/label, training threshold and held-out count.
