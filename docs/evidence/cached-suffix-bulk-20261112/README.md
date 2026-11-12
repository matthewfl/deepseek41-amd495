# Cached suffix bulk-prefill fix — November 12, 2026

Cached text continuations with at least 64 new prompt tokens now restore their
resident paged KV into the bulk-prefill cache and compute only the new suffix.
The transfer preserves compressed/indexer history, the raw SWA rings, rolling
compressor buffers, compression counts and Engram state. Overlapping committed
MTP features seed a short suffix's final feature window. Only newly computed
compressed rows are published back to the paged slot; existing prefix pages stay
shared and retained. A resume failure is reported, rather than silently running
a large suffix token by token. Smaller suffixes retain gathered execution.

The metadata allocation proofs for the initial and adjacent history classes are
prepared at startup. History growth keeps the currently admitted row ceiling
instead of retrying the larger startup ceiling. This removes repeated sizing
from the common 8k-to-16k continuation. Later unprepared history classes still
require their first-use allocation proof.

## Real pi result

Three coding tasks passed independent function checks and generated unit tests,
cache-reuse/bulk-path checks, a 50 prefill TPS gate for suffixes of 256+ tokens,
and the existing 17 decode TPS gate. The unchanged configuration had four slots,
460800-token capacity, MTP and vision enabled. The actual conversation grew from
about 5.9k to 9.2k prompt tokens, exercising the 8k-to-16k working-history change.
The ordinary systemd service remains running with fault injection disabled.

| Task | Wall seconds, including tools | Prefill seconds | Decode seconds | Decode TPS |
| --- | ---: | ---: | ---: | ---: |
| 1 | 49.85 | 30.076 | 19.147 | 22.72 |
| 2 | 41.67 | 10.247 | 30.718 | 23.05 |
| 3 | 45.88 | 20.148 | 24.832 | 22.79 |

Earlier coding-turn wall times were approximately 59.86, 82.47 and 109.00 seconds.
The prompts/tasks match, but model outputs and adaptive residency vary, so those
are workload comparisons rather than identical-token replay timings.

Examples of measured cached-suffix processing, including the final gathered token:

| Cached prefix | New prompt tokens | Prefill seconds | Prefill TPS |
| ---: | ---: | ---: | ---: |
| 6502 | 178 | 2.372 | 75.04 |
| 7589 | 268 | 2.886 | 92.86 |
| 8117 | 365 | 6.656 | 54.84 |
| 8905 | 324 | 5.987 | 54.12 |

The first two cases used larger admitted chunks; the latter cases used 128-row
chunks selected by adaptive memory admission. Further performance headroom
remains. Small suffixes still contribute several seconds of gathered prefill.
The historical 494-token suffix took 36.283 seconds through token-wise prefill.

All 7680 expert fallback groups remained resident. Expert disk-loaded bytes,
wait count, wait nanoseconds and swap stayed zero; ordinary native upgrades and
background refinement remained enabled. The prior ten-minute expert-churn soak
predates this change; this run is the cached-continuation regression, and the
churn harness inherits its new prefill gates for future runs.

## Fast correctness tests

The CPU transfer fixture covers permuted physical pages, compression/page
boundaries, untouched rows, raw and compressor planes, Engram state and invalid
slot/table inputs. Synthetic two-layer GPU fixtures for ratios 1 and 2 resume a
new request from a paged checkpoint and compare every KV/compressor plane and
MTP feature against uninterrupted 32+32-token prefill, exactly. They also assert
that execution begins at the restored position and runs only one suffix chunk.
No model weights or NVMe reads are required for these component tests.

Ten pi-harness unit tests check missing bulk execution, lost cache reuse, slow
prefill and existing decode/functional safeguards. The first live run correctly
failed its new latency gate because 8k-to-16k growth spent about 11.4 seconds
sizing the old larger profile and the current one. Startup proof warming and
current-row growth fixed that measured failure; the final live run passed.

Evidence: pi report (archived: `docs/evidence/cached-suffix-bulk-20261112/pi-2/report.json`), final runtime metrics (archived: `docs/evidence/cached-suffix-bulk-20261112/final-metrics.json`),
ratio-1 GPU fixture (archived: `docs/evidence/cached-suffix-bulk-20261112/gpu-ratio1.log`), ratio-2 GPU fixture (archived: `docs/evidence/cached-suffix-bulk-20261112/gpu-ratio2.log`).
Raw pi sessions, tool events, source edits and per-turn journal logs remain local.
