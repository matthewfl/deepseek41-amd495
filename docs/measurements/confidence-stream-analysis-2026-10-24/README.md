# Cold-stream confidence analysis (CPU only)

`bench/confidence_stream_cpu.py` joins a **selected native request ID**, not merely a context position, to the watcher manifest. Timed cold and diagnostic cold requests can share positions. It validates complete fixed-q3 token traces against their terminal summary, reconstructs positions from emitted token counts, checks available comparison lines, and checks each noninitial capture seed against the preceding bonus. The final round is always censored because output limits/EOS can shorten it. Failed/stopped requests and incomplete traces are rejected. Use only strict-greedy, fixed-q3 diagnostics with no thinking-budget token substitutions; the CLI requires an explicit assertion of that condition.

A normal round emits `1 + accepted_proposals` tokens. At its observed target-conditioned state, hypothetical q1/q2/q3 yields are therefore `1`, `1+min(accepted,1)`, and `1+accepted`. This is a conditional **one-step** comparison. Changing widths changes subsequent positions/features; neither this score nor its hindsight oracle is a deployable trajectory TPS prediction.

The official BF16 classifier is evaluated from captured unpadded core rows 0/1 and the actual previous token's Markov row. Serving adds then skips a dummy row, so no additional capture-row shift is appropriate. Depth-one probability is available from the seed for every capture. Depth-two probability requires actual proposal1. Accepted proposal1 is in the token trace; rejected proposal1 is available only in early comparison lines unless an independent head replay supplies it. Later first-rejection cases retain a missing depth-two probability and conservatively select q3 unless the trained depth-one q1 gate fires. Missingness is explicitly counted; dropping those difficult cases would bias the result.

Thresholds are selected using the first chronological half only, then frozen for the second half. Separate q2/q3 and q1/q2/q3 policies are reported. Costs are explicit scenarios, never inferred from labels. Initially price q1 the same as q2, then rerun with stated sensitivity assumptions. Current q1 runtime eligibility and B2 adaptive/confidence guards have not been changed. The oracle ceiling uses held-out labels and is deliberately noncausal. The policy does not.

Example (replace request, paths, and q2 cost with authoritative diagnostic inputs):

```sh
OPENBLAS_NUM_THREADS=1 /home/llm-server/llm-lab/envs/hnsw-vocab/bin/python \
  bench/confidence_stream_cpu.py \
  --manifest /path/to/captures/manifest.json --log /path/to/gdb.log \
  --model /path/to/native-mtp/model.gguf --request 123 \
  --cost-ms 120 120 140.56 --budget-disabled --output /tmp/cold-confidence.json
```

Analyze cold and continued requests separately; do not pool them and inadvertently train on easier continuation states before scoring cold. Costs should include the policy's chosen availability boundary; selecting width after a complete draft/head cannot claim skipped drafting work. The new shortlist-plus-confidence fixture measured ~0.073 ms additional scalar-classifier pipeline cost, but this is a component measurement, not an online policy cost proof.

Validation: three CPU tests cover explicit request separation, exact positions/seed/terminal censoring, rejection of inconsistent/truncated traces, and unchanged fitted thresholds when held-out labels change. No model payload load or GPU execution was used to prepare this tool. Actual captured-cohort results are pending.

## Head-only reconstruction

The existing `ds41-bench-draft-vocab` adds a diagnostic mode:

```sh
build/server/ds41-bench-draft-vocab \
  /home/llm-server/llm-lab/cache/hnsw-vocab/capture-v1/head5120.bf16 \
  /path/to/native-mtp/model.gguf --stream-batch /path/to/manifest.json \
  > /path/to/head-replay.jsonl
```

Run GPU work under the shared flock after capture completes. This loads only the tied BF16 head, its shared packed transform, complete Markov W1/W2 and classifier coefficients; it never loads the model body/target. Blocks 2–5 are supported, with two proposal positions reconstructed recursively from the actual shortlist previous ID. JSONL emits `kind=stream_head_replay`, case/capture/case-ID, seed/position/block, paths, IDs (including seed), and actual production confidence. It supplies **no target labels**. Keep model/head SHA256 and the binary/source revision alongside the artifact externally.

Pass `--head-replay /path/to/head-replay.jsonl` to the CPU tool. It crosschecks capture provenance and all observed proposal IDs (early comparison lines and accepted prefixes), fills otherwise unknown first proposals, and independently computes the classifier on those reconstructed previous IDs. Its output reports CPU/production probability differences. Policy fitting uses the independent CPU formula consistently; production probabilities remain separately labelled for numerical validation.

Until head reconstruction supplies all missing previous IDs, `policy_evidence_complete=false`: the fallback is **label-dependent missingness**, so this is only an incomplete-data scenario, not deployable policy evidence. The conditional oracle is an exact aggregate ratio optimum via finite Dinkelbach iterations, not a sum of per-state best ratios. A counterexample test with acceptance `[1,2]` and costs `[1,1.9,2]` verifies oracle widths `[1,3]` achieve `4/3`, exceeding the local-ratio heuristic's `5/3.9`.

Source validation now comprises five CPU tests. Bench compilation and actual stream reconstruction remain pending root's serialized build/GPU slot. The legacy nonbatch confidence assertion now compares shortlist+confidence IDs with shortlist IDs, while margin/full-logit fallback still compares full-head IDs.

## Hard-cohort proposal precision comparison

`--stream-batch MANIFEST [0|1024|4096]` now accepts an optional candidate count (default1024). `0` uses the existing full BF16 draft head;4096 uses the existing larger shortlist. Each record includes its mode and one component wall sample (including first-use graph setup where applicable); these samples are not steady-state performance proof. Run separate bounded invocations with the same head/MTP/capture inputs after the shared lock is available.

`bench/draft_head_phase_compare.py --screen ~/.cache/ds41-runs/mtp-current-phase-screen.json --replay REPLAY... --output RESULT` joins replay cases by exact path/position/caseID, censors final-round labels, and verifies1K reproduction. First-target recall is exact. After a corrected first proposal differs from the recorded first ID, the old second target row is invalid; accepted-prefix yield is then an interval, never invented gold. Reported mechanical cost scenarios default to144ms baseline round, +4ms full-head or+.45ms4K overhead and are CLI-adjustable. Those conditional rate bounds are not mixed-trajectory forecasts.

Four pure CPU tests cover corrected-first invalidation, unchanged-prefix second-row validity, first mismatch, and missing-label intervals. Existing1K artifacts reproduce cold51 states with75 accepted proposals and43/51 first-target hits; continued25 states have36 accepted and20/25 first hits. New full/4K executions remain pending; no GPU/build was performed for this source leaf.
