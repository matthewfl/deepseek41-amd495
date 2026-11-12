# Interactive expert-churn regression test

This opt-in soak runs the actual pi coding client against a dedicated DS41
server with seeded fault injection. It keeps the configured model, precision
policy, context and concurrency. It does not modify the normal service settings
or install a remotely accessible fault-control endpoint.

Build the server first, stop the normal GPU service, then run:

```sh
systemctl --user stop ds41-server
python3 tools/qualify_expert_churn.py --output /tmp/ds41-churn-$(date +%s)
systemctl --user start ds41-server
```

Restart the normal service after the test even if qualification fails. The
output directory must be new. The pi provider must point to the configured
local port (8142 by default). The test holds the shared GPU lock and terminates
its dedicated server on exit. `--attach` supports an already fault-enabled
service for diagnostics; an ordinary service cannot pass fault coverage.

## What gets changed

Only the qualification launcher sets `LUCE_DS41_TEST_EXPERT_CHURN_SEED`. Leaving
it unset disables the fault policy. At unfrozen execution-owner boundaries,
after committed-token progress, it randomly selects a resident native FP4
expert copy and switches to its resident compact fallback through the normal
publication, epoch, GPU-event and lease machinery. The higher-precision copy
is retired through the ordinary asynchronous release path. It requests an
asynchronous reload through the normal loader so the test can exercise repeated
precision changes. If no native copy exists, it requests a random upgrade.
Memory admission and quality checks remain active: the injector cannot force
an inadmissible promotion to manufacture coverage.

It refuses to unload the last usable representation. A baseline-only expert
must remain available; a disk wait is a failure, not the expected outcome of
this test. Background expert disk reads are allowed. The fault policy itself
performs no expert disk read or resident-load wait.

## Pass conditions

The defaults require at least ten minutes of interactive coding, at least six
prompts in one continued pi session, and at least twenty actual FP4-to-compact
demotions. Subsequent prompts keep adding uniquely named unit tests to the
same project. Every turn must edit a source file, pass independent function
checks and discovered unit tests, and achieve **17 decode tokens/s** excluding
prefill and tool time. Each prompt also has a 300-second wall-time limit.

The monitor samples `/metrics` every half second. It fails immediately if
resident fallback coverage is lost, an expert is missing, or either baseline
expert disk-wait counter increases—even if average TPS still looks acceptable.
Final coverage also requires actual native expert routing, asynchronously
loaded expert bytes, retirement intent and physically reclaimed optional bytes.
A disabled injector, insufficient demotions, failed loader or a run where
nothing was actually unloaded cannot pass.

`--seed`, `--seconds`, `--min-demotions`, `--min-decode-tps` and
`--turn-timeout` are explicit test controls. A ten-minute measured run excludes
server startup. Logs, pi sessions, edited files, per-turn throughput, repeated
metrics snapshots and a final JSON report remain in the output directory.
The test creates arbitrary code through pi as the current user, using an
isolated working directory rather than a security sandbox.

## Current qualification status

The [November 12 live run](evidence/serving-recovery-20261112/churn-operating-history-2/README.md)
passed ten coding turns over 637.87 seconds with 914 actual demotions,
22.64–23.41 decode TPS per turn, zero expert disk waits, complete fallback
coverage, zero loader failures and zero swap. It exercised one continued
conversation from about 5.9k to 15.5k context, with four slots and 460800-token
capacity configured. It is not a full-capacity concurrency benchmark.

The test first exposed partial fallback admission, an oversized static workspace
promise, a conflicting legacy device reserve, and a longer-history reservation
stall. Runtime fixes and fast accounting regressions accompany the live result.
Other hardware, precisions and configurations need their own qualification.

After the soak, the normal systemd service was restored without fault injection.
The original `pi --model ds41 --provider local-ds41 -p 'say hi'` command answered
in **21.40 seconds** with complete fallback coverage, zero expert waits and zero
swap. Normal-service smoke report (archived: `docs/evidence/serving-recovery-20261112/normal-service-smoke/report.json`).
