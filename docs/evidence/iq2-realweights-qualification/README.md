# Exact IQ2 lookup: qualification with prepared checkpoint weights

The frozen universal-table candidate is numerically correct on the sampled real
weights but fails the materiality gate. No production change or full-server run
follows. The last qualified untraced four-stream baseline remains **569.632 TPS**.

| Complete gate/up consumer | Current selector, ms | Universal table, ms | Speedup |
| --- | ---: | ---: | ---: |
| 128 queries | 2.30560 | 2.25429 | 1.02276x |
| 341 queries | 6.06004 | 6.03109 | 1.00480x |

These are two sustained ABBA rounds per size under GDB and the shared GPU lock.
The smaller case improves in both rounds; the larger case has one regression.
Both fail the predeclared 1.25x gate. The existing bounded cold-spill exception is
retained, rather than relabeled a passed zero-spill gate. Balanced mode and
production libraries remain unchanged.

## Why test real weights?

The earlier synthetic payload uses at most 72 half-scale patterns and 1,152
lookup entries (9,216 logical payload bytes). A read-only sample of experts
48–55 at layers 0, 4, 8 and 16, for both gate and up, contains 1,925 half-scale
patterns and 19,936 entries (159,488 logical payload bytes). This is about 17x
the synthetic address inventory. All sampled scales are finite, normal and
nonzero. These counts span multiple calls; they are neither live cache residency
nor measured cache-hit rates or physical DDR traffic.

The bounded audit reads 194,641,920 weight bytes, not the full 366.68-GB GGUF.
The GPU fixture then reads only the two 24,330,240-byte layer-8 expert slices.
Their hashes are checked against the audit and before/after each test process.
The prepared GGUF is a real checkpoint-derived source, **not proof of the active
adaptive expert versions**. Activations and routes remain synthetic. Neither
absolute kernel time nor this ratio establishes whole-model performance.

Both sizes pass full poisoned F32 and BF16 output comparisons against the
current selector and canonical implementation, 188,743,680 independently decoded
weight-word comparisons, FP64 spots, input immutability and allocation guards.
The universal finite-domain checks remain enabled. All four processes exit zero.

## Decision and reproducibility

Do not integrate this candidate or tune a smaller table based on this result.
The mechanism does not supply the substantial gain needed for 1000 TPS.
The useful outcome is correcting the overly narrow synthetic scale distribution
before making a performance claim. Existing profile evidence and the coupled
component budget remain the basis for selecting the next architectural change.

Maintained drivers: `bench/audit_iq2_scale_workingset.py` and
`bench/prepare_iq2_universal_realweights.py`. Raw artifacts are under
`~/.cache/ds41-runs/iq2-real-scale-working-set-v1/` and
`~/.cache/ds41-runs/iq2-universal-realweights-host-v1/`.
Receipts here retain source offsets, hashes, resource exception and timings;
model weights and binaries are not committed.
