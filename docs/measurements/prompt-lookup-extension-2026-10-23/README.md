# Bounded causal prompt-lookup extension

The extended evidence does not change the prior rejection: prompt lookup has too little useful coverage to be a material lever on these streams. No production proposer was implemented. Source review found no generic prompt/output-ngram proposer in the engine; the existing Engram tables are neural model components with a different purpose.

The previous64/128-token audit is extended to the current512-token settings grid, plus15 reconstructed short windows from five terminal exact-indexer runs (warmup/cold/continued). These are multiple runs of the same systems-notebook/warmup family, **not independent diverse workloads**. No code/copy-heavy real workload with exact token IDs was available, so no claim is made about such workloads.

The512-token grid has two distinct target streams: legacy HEAD2 and the shared HEAD1 stream used by all five current scheduling modes. They are reported separately, never counted as six independent outputs. The exact native-rendered65,672 prompt IDs come from the existing input fixture, whose hash matches the completed strict-greedy grid record. No text was retokenized.

## Current HEAD1 512-token stream

At511 teacher-forced decision positions, a fixed suffix length n with latest prior occurrence and q3 (up to two copied candidates) gives:

| n | Positions with a proposal | Accepted candidate-prefix sum / offered | Zero-accept hits |
|---:|---:|---:|---:|
|2 |60 |32/119 |38 |
|3 |23 |16/45 |12 |
|4 |10 |8/20 |5 |
|5 |5 |4/10 |2 |
|6 |3 |1/6 |2 |
|7 |1 |0/2 |1 |
|8 |0 |0/0 |0 |

The policy chooses suffix lengths longest-first and always selects the latest already-seen occurrence. It never chooses a match based on the future target. Future output is used solely to measure accepted prefix. Candidate copying is bounded to already-seen history, including the current known pending seed. Output-budget handling retains the existing audit's seed/candidate/bonus convention.

At actual recorded MTP round starts:

| Mode | Total rounds | Latest-longest n3..8 hits | Lookup accepted / MTP accepted on hits | Hits with lower acceptance |
|---|---:|---:|---:|---:|
|q2 |305 |9 |6/7 |2 |
|q3 |245 |8 |7/8 |2 |
|q4 |221 |5 |7/9 |3 |
|q5 |215 |6 |5/9 |3 |
|adaptive cap5 |276 |6 |7/9 |2 |

Adaptive comparisons cap copied candidates at each observed round's actual proposed count. These are same-start comparisons, not an online hybrid simulation: replacing a proposal changes later round boundaries. At q3, even granting a deliberately generous hypothetical20ms saved for each of eight skipped MTP calls gives160ms/36.511s, less than.44%, before lower acceptance, lookup CPU work or feature-cache catch-up. This is smaller than the earlier short-stream coverage bound.

Dropping the minimum suffix to2 increases q3 coverage to28/245 rounds, but copied prefixes accept only13 candidates versus MTP's27 on those starts, with11 worse-hit rounds. Longer q5 lookup offers do not rescue precision: latest-longest n3..8 accepts20 prefixes over89 offered candidates at all eligible positions, with12 of23 hits accepting zero. There is no credible route to the required~20% overall improvement here.

## Reconstruction and leakage limits

Normal `[ds4-spec-cmp]` logging covers only the first eight rounds. Reconstruction checks step/position continuity and retained candidates against target winners; it appends only accepted candidates and the first rejection/bonus winner. Later target rows after a rejected proposal are invalid for the committed history and are ignored. The first seed is not logged, so it is represented by an excluded sentinel, not invented. Windows lacking enough observed target horizon are excluded rather than pretending the log end is the request budget. q5 full-accept records with an unlogged bonus cannot be reconstructed and are rejected.

Cold windows receive the first65,536 native prompt IDs only when their raw `request_messages` equal the input fixture's original cold HTTP messages. Continued/warmup windows use **observed-output history only**, because their exact full prompt IDs are unavailable. In particular, the future65,672-token continuation prompt is never used as cold context. Short output-only windows are lower-coverage observations, not evidence that full-prompt lookup has zero hits.

The standalone CPU script self-tests rejection/bonus reconstruction, ignores poisoned uncommitted target rows, rejects position gaps, and verifies that changing future labels changes scoring without changing the selected match. It reuses the previous causal lookup implementation and records artifact hashes. Run `python3 docs/measurements/prompt-lookup-extension-2026-10-23/audit.py` to reproduce. No active run, GPU operation, model payload or runtime build was accessed.

The earlier source feasibility finding still holds: an internal proposal provider could feed existing strict target verification and skip MTP work on hits, with bounded target-feature context catch-up when MTP resumes. That integration remains unjustified by current hit rates. Preserving exact target verification would preserve final greedy quality; that alone does not establish a speed benefit.
