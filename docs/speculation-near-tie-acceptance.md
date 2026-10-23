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

Measurements and conclusions will be added after the bounded 64K trials finish.
