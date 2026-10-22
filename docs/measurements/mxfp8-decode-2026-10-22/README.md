# Five-column MXFP8 projection experiment

These are component measurements, not new end-to-end TPS numbers. All GPU work
used `/home/llm-server/.cache/ds41-gpu.lock` and no model was loaded in full.
The single selected official prepared tensor was read by
`ds41-dense-precision-probe`; default precision, F32 activations/output and exact
native E4M3/E8M0 weight decoding remain unchanged.

A standalone synthetic launch/unroll sweep first compared 2/4/8/16 rows per block
and one/two/four weight-block loop unrolling, for 1–8 activation columns at model
shapes. Four-row/two-block remains the best or close to best for the dominant
2/3-column query expansion. Query B moves 43.25 MB per call in about 0.191 ms:
roughly 226 GB/s, already close to the machine's nominal 256 GB/s bandwidth.
A twofold speedup of that isolated operation needs fewer bytes or more reuse;
launch tuning alone cannot provide it.

Five-column large projections behave differently: one-block scheduling and two
rows/block reduce instruction/register pressure without changing each column's
FMA or reduction order. `official-ab.jsonl` contains two alternating baseline /
modified runs, each with two warmups and 20 measured graph executions. Modified
code was compiled separately and its exported dispatch function interposed with
`LD_PRELOAD`, keeping the remaining production backend identical.

| Official tensor | Shape input→output | Baseline ms | Modified ms | Speedup |
| --- | --- | ---: | ---: | ---: |
| Query B | 1280→32768 | 0.3263 | 0.2206 | 1.48× |
| Output B | 8192→5120 | 0.3459 | 0.2482 | 1.39× |
| Grouped output A | 8×(4096→1024) | 0.2839 | 0.1539 | 1.84× |

The initial sweep also changed small shared-FFN schedules. Those changes are
**not included**: shared-down regressed slightly and these paths are a smaller
opportunity. The final code keeps the original four-row/two-block specialization
for small five-column matrices. Widths 1/2/3/4/6/7/8 are unchanged.

`correctness.log` records the real GGML output fixture with widths
1/2/3/4/5/8/9/33/513, odd output rows, grouped/gapped activations, explicit F32
and default precision, output guards, constrained workspace, and two additional
large odd-row five-column cases which exercise the new launch. An independent
decoded F64 oracle is used. Narrow output NMSE is about 4e-15; the changed
specialization has no BF16 rounding boundary or new persistent allocation.

The checked-in raw A/B data precedes the final restriction that restores small
five-column FFNs to the original specialization; only the three large rows
above are claims for the final change. Full-model throughput impact remains to
be measured after integration. The trace's dominant target verification width
is three; the five-column gains apply to the smaller draft workload, so they
must not be extrapolated to a 1.4–1.8× server speedup.
