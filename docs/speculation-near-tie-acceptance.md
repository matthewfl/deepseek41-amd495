# Optional near-tie speculative acceptance

## Purpose and contract

A greedy draft can be a plausible second choice even when it fails exact top-1
verification. This experiment permits those choices explicitly, while leaving
exact greedy acceptance as the default. It changes generated output and is not
lossless speculative decoding.

Set this in the manual server configuration:

```toml
[model]
# Keep the other existing checkpoint/model settings here.
mtp = true
speculation_min_probability_ratio = 0.95
```

The default is `1.0`, which requires the exact greedy token ID, even for equal
logits. Values must be finite numbers in `(0, 1]`; values below one require MTP.
This applies only to greedy requests. Sampled requests retain their existing
probability-preserving verifier and ignore this relaxation.

For a draft token d and target winner b, accept when
`logit(b) - logit(d) <= -log(minimum_ratio)`. This equals the ratio of their
softmax probabilities at temperature one without calculating a softmax. It is
not a ratio of raw logits and is invariant to a shared logit offset. At 0.95,
an accepted alternate has at least 95% of the winner's probability at that
position. This is a local plausibility test, not a guarantee of equal answer
quality: once an alternate is emitted, later predictions see a different history.

Verification still walks the draft prefix in order, stops at the first rejected
candidate, and keeps exactly that accepted prefix in the target KV, compressed
state, feature history and observation journal. The existing commit/rollback
machinery owns these updates. There is no accepting a later proposal after an
earlier rejection. Bonus tokens still come from the target.

## Implementation and measurement limits

The initial implementation reuses the existing admitted, pinned full-logit
verification path. This disables the binary vocabulary shortlist on those
verification rows and reads their complete logits back to the CPU. No new GPU
kernels or memory-allocation policy are introduced. The default non-audited
exact-greedy path keeps its current fast vocabulary lookup. A speed comparison
must account for this cost, rather than assuming that accepting more candidates
necessarily improves end-to-end TPS.

`tools/qualify_speculation.py --minimum-probability-ratio ...` evaluates the
setting under GDB and the shared GPU lock. `--acceptance-audit` additionally
records the rank, logit gap, relative probability and decision for each mismatch
actually reached in the prefix walk. Later rows following a rejection are not
counted as independent usable proposals. Audit overhead is included when that
flag is enabled. The runtime's extra-kept summary counts only retained alternate
candidates after output-length/EOS handling.

## Exploratory full-logit trials: confounded

The first completed control uses fixed width three (seed plus two candidates),
corrected reference draft arithmetic, exact indexer, binary vocabulary enabled
for eligible consumers, two configured slots and one active stream. Full-logit
verification bypasses that vocabulary approximation for target verification.
The prompt contains 65,536 tokens; outputs are 128 cold and 64 on continuation.
Sustained rates exclude the first output supplied by prompt processing.

This control achieved **11.29 TPS cold and 11.21 TPS on continuation**, with
68.22% and 67.92% draft acceptance. It completed under GDB with exit status zero.
All audit work is included in these timings.

Across the two measured decode requests there were 35 reached mismatches:

| Target rank of rejected proposal | Count |
|---|---:|
| 2 | 14 |
| 3–5 | 12 |
| 6–10 | 2 |
| 11–100 | 6 |
| >100 | 1 |

None had at least 95% of the target winner's probability; one had at least 90%,
three at least 80%, and five at least 50%. A token can rank second while having
much lower probability than the winner. A 95% threshold would rescue none of
these reached mismatches. These counts are diagnostics on the strict stream,
not a forecast of another threshold's total accepted tokens or throughput:
accepting an alternate changes subsequent history and can expose another draft
row that strict acceptance never reaches.

The exploratory 80% run measured 12.09 TPS cold and 12.91 TPS on continuation,
retaining three alternate tokens cold and none on continuation. Its apparent
7.1%/15.2% improvement is **not an isolated measurement of this policy**:
its adaptive owner published 138 expert versions, versus zero in the strict
control, and generated text already differs before the first near-tie decision.
Do not attribute that difference to acceptance. A 50% run was stopped before
measurement once this confound was identified; it supplies no performance data.

The matched comparison uses `--freeze-experts`, which explicitly sets existing
`LUCE_DS41_AUTOPROMOTE=0` control in the test process. Sample collection
remains enabled; zero ordinary/compact publications must be verified empirically. The report analyzer verifies zero ordinary/compact expert publications.
An initial attempt to also disable sample collection exposed an existing
startup prefix-journal shape assertion before model loading; that failed run
is not a performance sample. The assertion is outside this acceptance change,
and the comparison keeps the supported sample-enabled journal geometry.
Normal serving remains adaptive; this test-only control isolates the acceptance
policy rather than changing product defaults. Frozen results are pending.
