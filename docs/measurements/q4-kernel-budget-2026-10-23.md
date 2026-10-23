Fresh q4 kernel-only budget
===========================

Source artifact: `~/.cache/ds41-runs/decode17-q4-arena-kernel-profile/kernel-analysis.json`.
SDK run, not headline qualification. Native summaries are successful, cancellation
unknown. Their CLOCK_MONOTONIC envelopes include initialization/retirement.
The historical SDK bracketing check verifies the clock choice, not a fresh probe.

| Native envelope | cold64k | continued64k |
| --- | ---: | ---: |
| Exact rounds | 49 | 30 |
| Generated after initial output | 127 | 63 |
| Accepted / proposed | 78 / 141 | 33 / 88 |
| Native wall ms/round | 210.60 | 213.30 |
| Kernel union ms/round | 163.06 | 163.77 |
| GPU-uncovered wall ms/round | 47.54 | 49.53 |
| MoE FFN ms/round | 53.06 | 54.56 |
| Other linear ms/round | 50.63 | 50.89 |
| Attention ms/round | 11.68 | 11.50 |
| Routing/indexing ms/round | 8.16 | 8.30 |
| Copy/fill ms/round | 7.03 | 7.16 |
| Elementwise ms/round | 5.69 | 5.70 |
| Unknown by source-name rules ms/round | 25.96 | 24.81 |

There is no kernel overlap in these envelopes, so summed kernel time equals
union. Source-name families cannot separate target and draft. Unknown is not
idle time: the largest cold members are vocab scan 3.70 ms, two routed conversion
kernels 6.57 ms combined, sample capture 2.10 ms, HC pre/post 2.27 ms combined,
repeat 1.22 ms and concat_dim0 1.07 ms per round.

The dominant individual cold kernels are MXFP8 `<4,4>` 38.12 ms/round,
compact_gate_up 27.41 ms, Q2_K four-row down 23.13 ms and split5 attention
10.86 ms. The first two FFN entries together cost 50.54 ms; dense MXFP8 is
already shared across the four columns. Prior native/predecode FFN and dense
partition/vendor screens did not establish material improvements, so these
numbers do not justify repeating those bounded failures.

Against normal, untraced q4 13.5328 cold / 18.0082 continued TPS and 490.774
prefill TPS, cold requires 25.62% more throughput (20.40% less latency at fixed
yield); prefill requires another 1.88%. The traced continuation achieves only
10.01 TPS and has much lower acceptance than its traced cold case. Its nearly
identical per-round GPU cost does not explain the normal continuation's 18.01
TPS by kernel speed. Different acceptance/output paths and profiler overhead
prevent transferring that headline contrast into a component speedup claim.

At the traced cold yield 127/49 = 2.592 outputs/round, 17 TPS requires 152.46
ms/round. The measured GPU union alone costs 163.06 ms: removing every uncovered
gap would still give only 15.90 TPS. Even a hypothetical 2x attention saves only
5.84 ms/round, and deleting sample capture would remove 2.10 ms while violating
the requested active-adaptation workload. Neither closes the cold gap. At fixed
yield, achieving 17 from this traced envelope needs 58.14 ms/round; at normal
cold rate the comparable relative saving is 20.40%, not a measured absolute
component budget. No causal CPU critical path is inferred from GPU-uncovered
wall.

The largest plausible existing quality-preserving next lever is **avoiding
unsuccessful speculative work through current width selection**, rather than
another tiny kernel. Cold spends roughly 104 ms/round in linear+FFN; extra
rejected rows retain most of that cost and add draft work. The current run is
fixed q4, confidence off and adaptive off. The uncertainty-preserving cost-memory
fix is available, but this trace does not test its decisions. Conversely, simply
increasing to q5 cannot be justified from the easier 29-case q4 counterfactual
cohort: it adds expert/draft work and needs a sufficient extra accepted prefix.

Concrete bounded next action: reuse the existing one-loaded checkpoint harness
with current arena/split5/draft1K kernels for fixed q2/q3/q4/q5 plus existing
adaptive-no-confidence. Use the same 64K checkpoint and continuation, strict
verification, actual per-round costs/accepted prefixes, and freeze only for the
comparison. Run a longer output budget (at least enough rounds for existing
cost warmup/trust/probes) to compare live choices against measured fixed-width
cost/yield, then normal adaptive HTTP qualification of the winning existing
policy. This requires no new model format, numerical approximation, thresholds
or graph API. It is an experiment, not evidence that 17 TPS is attainable.
The previous width matrix predates split5, draft1K and retained arenas and is
insufficient to select the current width. If this matrix gives no material cold
gain, the remaining budget is a genuinely substantial linear/FFN algorithm or
acceptance improvement; the present trace supplies no verified such shortcut.

CPU-only inspection; no GPU run or build performed for this report.
