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
