# Live expert-churn qualification, November 12, 2026

**Passed.** The real pi client edited Python files, invoked tools and ran unit tests
through ten continued coding prompts during a 637.87-second measured soak.

| Measurement | Result |
| --- | ---: |
| Actual FP4-to-compact demotions | 914 |
| Native-precision route observations | 16,122 |
| Asynchronously loaded expert bytes | 19,233,054,720 |
| Physically reclaimed optional expert bytes | 19,233,054,720 |
| Expert disk-load waits / wait ns | 0 / 0 |
| Missing resident fallback groups | 0 / 7,680 |
| Loader failures / process swap bytes | 0 / 0 |
| Output tokens / measured decode seconds | 4,235 / 183.708 |
| Pooled decode throughput | 23.053 tokens/s |
| Per-turn decode throughput range | 22.64–23.41 tokens/s |

| Coding turn | Wall seconds (including prefill/tools) | Output tokens | Decode tokens/s |
| --- | ---: | ---: | ---: |
| 1 | 59.86 | 438 | 23.02 |
| 2 | 82.47 | 843 | 22.87 |
| 3 | 109.00 | 621 | 22.91 |
| 4 | 50.23 | 335 | 22.64 |
| 5 | 50.73 | 331 | 23.36 |
| 6 | 53.04 | 333 | 23.22 |
| 7 | 55.01 | 335 | 23.37 |
| 8 | 56.99 | 335 | 23.41 |
| 9 | 58.94 | 333 | 22.97 |
| 10 | 60.70 | 331 | 23.19 |

The configured geometry stayed at four slots and 460800 tokens, with MTP and
vision enabled. The test used one continued interactive conversation; decode
request starts ranged from 5893 to 15460 tokens. This is not a full-context or
four-concurrent-request throughput measurement. Power mode stayed unchanged.

Native fallbacks remained resident while asynchronous higher-precision copies
were unloaded and replaced. The monitor sampled every half second and required
zero increases in both expert-wait counters. This observed run cannot prove
that all possible workloads will never block; future regressions fail the test.

Temporary workspace shrank at idle and grew from 8k to 16k history as requests
continued, retaining canonical context capacity and fallback coverage. Later
suffixes still use gathered prefill; wall times above include that work and tool
execution, rather than representing pure decode speed. No disk cache/swap or
precision reduction was used to hide an expert-load wait.

Machine-readable evidence: soak report (archived: `docs/evidence/serving-recovery-20261112/churn-operating-history-2/report.json`) and
pi coding report (archived: `docs/evidence/serving-recovery-20261112/churn-operating-history-2/pi/report.json`). Raw server logs, pi events, edited workspace
and sampled metrics are retained locally in this directory.
