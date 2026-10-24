# Performance budget beyond the qualified baseline

The current [four-sequence result](benchmarks.md) is 17.024515 pooled decode
tokens/s and 506.338307 prefill tokens/s. Every individual prefill exceeds 500.
This satisfies the measured 17/500 baseline; 750/20 remains an aspiration.

| Fixed-suite work | Current rate | Target rate | Current total time | Required total time | More throughput needed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 262,144 prefill tokens | 506.34 TPS | 750 TPS | 517.7250 s | 349.5253 s | 48.12% |
| 1,020 post-prefill outputs | 17.0245 TPS | 20 TPS | 59.9136 s | 51.0000 s | 17.48% |

The 502 decode rounds committed 2.0319 outputs per round. At that same yield,
20 TPS requires the average round to fall from **119.35 to 101.59 ms**, saving
**17.76 ms**. This assumption must be explicit: acceptance and width mix can
change independently of kernel latency. Reducing round time does not guarantee
an equal percentage improvement in committed-token rate.

Earlier profiles separate dense projections, expert FFN, history indexing,
attention, HC mixing, vocabulary work, state assembly, I/O and dispatch. Those
profiles predate some maintained changes, and instrumented system tracing can
force eager execution. They cannot be scaled into a current per-component budget.
A fresh profile must verify actual replay and timestamp alignment before assigning
removable host overhead or updated component targets.

The maintained changes and their rationale are in [optimizations](optimizations.md).
Historical component tables and rejected investigations are preserved on
`develop`, including the original document at this same path. Use
`git show develop:docs/performance-750-20-analysis.md` to inspect it. The
[roadmap](roadmap.md) describes candidates without claiming unmeasured gains.
