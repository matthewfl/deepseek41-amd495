# Pi monitoring: workspace admission above 128k context

On November 13, a live Pi run exposed a workspace-admission stall after a
conversation grew from 130,052 to 133,738 prompt tokens. Other requests continued
decoding, so an active server and frequent progress logs did not establish that
every request was progressing.

## Evidence and cause

Request `resp_0000000000000031` started at 02:25:03 Eastern. It did not reach
its bulk-prefill start before the test was stopped. A read-only GDB breakpoint
on `DeepSeek4Backend::ensure_workspace_history` observed the actual 133,738-token
requirement and a false return. Repeated phase handoffs continued in the logs.
The process had no swapped memory. The memory receipt reported approximately
21.0 GB available, a 14.9 GB workspace reservation, and 12.7 GB of that reservation
not physically materialized. These are decimal GB, not additional usable RAM.

The admission policy only sized geometrically doubled history: a request just
over 131,072 required a profile for 262,144 tokens. It could repeatedly decline
admission even when a profile sized closer to the real request could fit.
Reducing prefill rows did not reduce this unnecessary history allowance.
Furthermore, the existing two-second row retry stopped at 128 rows, so an
optimistic optional-memory credit could leave the final oversized history
profile waiting indefinitely.

Pi PID 1249423 was verified as the current user's Pi process and terminated with
SIGTERM after this issue was identified. The server was stopped for deployment.
Raw logs, memory receipts and the failed regression are retained under
`state/qualification/pi-workspace-boundary-20261113/` (ignored by Git).

## Change

Workspace growth still prefers geometric capacity and its cached allocation
proofs. If no row profile can admit that capacity, it tries the actual required
history rounded upward to an 8,192-token boundary. The observed request therefore
also considers 139,264 rather than requiring 262,144. Every candidate still goes
through the real workspace sizing and admission checks; expert baseline coverage,
host reserves and physical ownership accounting are preserved.

If optional-memory materialization remains unavailable after two seconds at the
minimum row profile, admission also drops the extra geometric history allowance.
The retry retains its tighter history ceiling until the transition completes.
Actual memory exhaustion can still require waiting; this change removes waiting
solely for unnecessary speculative history capacity.

Tighter profiles are cached after sizing. Unlike the usual geometric profiles,
a previously unseen tight profile may need allocation-metadata sizing on its
first use. This is a remaining latency limitation, not disk weight loading or
permission to bypass memory accounting.

## Regression coverage

`tests/runtime/check_workspace_history_admission.cpp` reproduces the observed
133,738-token boundary with an admission limit that accepts the necessary history
but rejects doubled capacity. It failed before the fix. It also covers bounded
row/history retries, exact boundaries, context-limit rejection and 10,000 seeded
random context geometries. It is part of the normal CPU suite.

The CPU suite passed all 127 checks. The synthetic capacity limit in the CPU
regression deliberately exercises constrained admission independently of changing
host memory availability.

## Native deployment validation

The deployed server (PID 1278304, source `fca28e60`) reproduced the constrained
admission path with a real 133,738-token HTTP request:

- Preferred history 262,144 could not fit. The server selected history 139,264
  with 512 rows, then bounded its materialization wait to two seconds and retried
  at 256 rows. The admitted workspace was 14.944 GB.
- The entire cold prefill and generation completed: prefill 588.825 seconds,
  approximately 227 tokens/s, four generated tokens, no inference error.
- A follow-up request reused 133,741 cached tokens and prefilled only eight new
  tokens. First output arrived in 0.792 seconds; total request time was 1.013
  seconds. This verifies continued use of the long context after admission.
- The final memory receipt reported zero swapped server bytes.

These four-output-token runs validate lifecycle and cache behavior; they are not
representative decode-throughput measurements. The cold prefill timing includes
first-use metadata sizing (about 40 seconds before bulk work began). That sizing
latency remains a separate issue.

Repeat on an otherwise idle server with:

```sh
python3 tools/qualify_workspace_boundary.py --output state/qualification/new-boundary.json
```

This is an explicit long native test with a 30-minute whole-run deadline. Regular
`scripts/check.sh` runs only its fast, model-free CPU regression. Native results,
server logs and binary identity are in the raw receipt directory above.
