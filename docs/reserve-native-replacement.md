# Same-ceiling native replacement (opt-in)

`LUCE_DS41_RESERVE_NATIVE_REPLACEMENT=1` permits one serialized native-expert
replacement during an otherwise healthy reserve-only pause. Default remains off.
It does not raise native capacity or spend future mandatory-workspace promises.
The existing EMA/error/load-cost promotion score and1.2x victim hysteresis select
both experts; no future-route roster is installed.

An intent binds the reserve-only episode, target preferred version, original
victim Storage identity, victim preferred version and native charged size. Owner
publication demotes only that original native victim through the existing
compact preferred descriptor/event path. Native demotion does not increment the
preferred version; its explicit acknowledgment checks the original Storage.
A later native-to-native identity change therefore cannot silently satisfy it.

The victim Storage signals its observer only after all event/lease owners have
retired, hipHostFree succeeds, and the payload budget refunds its charge. An
expired weak pointer, demotion request, retired queue entry, or unrelated budget
reduction is not credit. Exactly one target reservation may consume the fence,
only after physical/booked charges plus other pending reservations fit the
original episode-entry physical ceiling. Compact proposals retain priority.

The typed intent ID travels through paused worker dequeue, admission, successful
load/READY creation and final owner publication. Severe/real pressure, unknown
telemetry, stale samples, transitions, shutdown/poison, target/victim changes,
compact priority, episode changes and10-second expiry invalidate permission.
The worker samples physical health before allocation; final replacement install
samples again and serializes its final checks and small descriptor publication
against policy cancellation. Ordinary installation retains its existing locking.
No global pause gate is removed. Failed/stale payloads retire on the worker;
failure leaves the existing compact floor and a vacant optional slot.

Registry owner stats expose bounded aggregate intent/demotion/refund/load/
publication/cancellation counts. A refund count means the specific physical
fence was observed and the allocation reservation claimed; load means READY,
not mere file-open intent. Publication counts only a committed native install.

## Validation so far

- Fast CPU receipt test passes100 repetitions: explicit demotion, external
  victim lease delays refund, unrelated frees cannot pay, failed retirement,
  pending-capacity exclusion, single use, compact priority, stale target/READY,
  episode changes, cancellation and fresh physical-pressure guards.
- Existing reserve-only replacement CPU test passes unchanged.
- Six production translation units pass syntax-only compilation with the native
  build's actual compile definitions/includes; no root build was modified.
- Actual registry HIP lifecycle fixture and full native build remain required
  before production qualification. The pure CPU test does not prove HIP free,
  descriptor publication, or serving acceptance.

Existing route captures suggest a first4/last4 frequency-ranked80-expert roster
could cover19.41% of heldout slots versus about6% observed native coverage, at the
same native byte count. These correlated request samples do not establish the
online policy's achieved coverage or acceptance benefit. More native routes also
increase weight traffic (roughly3.6ms/round extra payload time under the previous
bandwidth assumptions). This is a bounded quality/acceptance experiment, not a
claim that native formats improve raw FFN decode speed or meet17TPS.

## Integrated validation

Root integrated the change as `82397a2`, with owner metrics in `d907e3c` and
public-registry tests in `9efe25b`. The full native server build and integrated
CPU receipt test passed. The actual GPU public-registry fixture passed all three
cases: normal replacement, severe pressure before victim refund, and severe
pressure while the candidate loader already holds a new allocation. A held
external storage lease prevents refund and a second load; after release the
normal case publishes exactly one replacement. Observed physical ceiling is
106,496 bytes in the small fixture and is never exceeded. This is lifecycle
validation, not serving throughput or an acceptance-quality result.

Build and execution logs: `~/.cache/ds41-runs/native-replacement-build.log` and
`~/.cache/ds41-runs/native-replacement-registry.log`. Reproduce with
`python3 tools/run_gpu_test.py build/server/ds41-gpu-native-replacement-registry`.
The fixture explicitly enables the candidate internally; normal serving remains
default-off. HTTP owner metrics expose the six aggregate counters only when an
owner snapshot is valid, so absence at readiness is not evidence of zero work.

The immutable queued-receipt follow-up `c5a0932` closes a reviewed transition
hole: a cancelled tagged request may never become an ordinary growth request
when pressure returns to quiet. The production worker admission helper now
rejects stale nonzero receipt IDs. After this fix, the full server build, CPU
receipt test and all three actual registry GPU cases passed again. Logs:
`native-replacement-tagged-build.log` and`native-replacement-tagged-registry.log`
in the same run-artifact directory. Full-model replacement remains disabled for
the next seed-only qualification.
