# Guarded effective MTP proposal block

`LUCE_DS41_DRAFT_BLOCK_SIZE=0` (default) preserves checkpoint block5. Explicit
2/3/4 may shorten only a local paged, strict greedy reference drafter with qcap3.
The width policy may be fixed q3 or the existing paired adaptive+confidence
controller, which selects q2/q3. Learned-only adaptive width, sampling,
approximate acceptance, cluster, full snapshots, sequential verification and
draft overlap/reuse are excluded.
Reference-linear must be enabled; reference-QAT and input-RMS must be disabled.
Unsupported combinations retain checkpoint width with a session diagnostic.
Explicit5 also preserves checkpoint behavior.

The selected effective block is immutable session state, chosen after existing
qcap policy but before noise/hidden/confidence/padded buffers. It is passed
explicitly through the synchronous forward API into graph definition, tensor
extents, output readback and existing cache block key. The original drafter
object/address and checkpoint metadata never change. Asynchronous and split
cluster paths preserve checkpoint width and are excluded by the override guard.
Original block5 workspace admission/sizing remains conservative and unchanged.

Only proposal generation changes. Target qcap, target verify, accepted-prefix
commit, rollback, compressor maps, journals and adaptive version semantics retain
their existing code. Bidirectional block3/4 is deliberately a proposal
approximation; strict target verification remains responsible for correctness.
The32-real-input support screen found identical first-two proposals and roughly
2.54ms block3 /1.82ms block4 forward-plus-head saving; this is not an all-input
identity or serving-throughput guarantee.

`[ds4-draft-block]` records requested/checkpoint/effective selection. The owning
session's `[ds4-draft-block-summary]` records successful actual forward count,
including retirement without a legacy finish handoff. No GPU callback or
per-forward log is added.

Validation prepared:

- CPU policy test passes all supported choices and each independent fallback
  guard, including incompatible qcap and checkpoint sizes.
- Native graph, session and maintained paged-session fixture translation units
  pass syntax-only checks against actual native build flags. Existing unrelated
  unused-variable warning in fused verify remains.
- Maintained paged-session fixture now tests immutable-drafter cache transitions
  2→3→4→5→2, actual hidden/confidence extents and repeated2 determinism. With the
  private runner selector present it fixes qcap3/reference flags, then preserves
  existing all-accept/reject, q1 fallback, cancellation, slot reuse, state and
  journal comparisons. Execute selectors0/2/3/4/5 after the coordinated native
  rebuild; actual HIP runs are still required before qualification.

No shared drafter mutation or target-model load occurred while implementing this
leaf. The offline screen is documented separately in
`docs/mtp-truncated-block-screen.md`.

## Integrated validation

The full native server build and integrated CPU policy test passed at`0026d5c`.
The actual paged serving-session fixture passed with requested block0,3,4 and5
in four separate processes. Smaller-block logs confirm checkpoint5/effective3
(or4), q_cap3, qualified1 and nonzero completed forward counts. The original A/B/A graph
shape test verified3→4→5→3 output extents, finite values, repeat determinism and
unchanged checkpoint metadata. Existing acceptance/rejection, q1 fallback,
continuation, cancellation and interleaved-slot checks also passed.

Logs are in`~/.cache/ds41-runs/draft-block-integrated/session-{0,3,4,5}.log` and
`draft-block-integrated-build.log`. These are correctness/lifecycle evidence;
the smaller block still needs normal full-model throughput qualification.
The next qualification uses block3 with seed read-ahead and shared maps, while
native replacement and route normalization remain off.

The minimum q3 block is2: the head skips its padded dummy row, then consumes
core rows0and1 for two proposals. This changes only the existing strict-q3
guard bound from block>=qcap to block>=qcap-1; no additional mode qualifies.

## Integrated two-state validation (2026-10-24)

At aab06a2 the coordinated server build, CPU guard test, and actual HIP paged
session with requested2 passed. The maintained fixture checks cache transitions
2→3→4→5→2, repeated2 determinism and unchanged checkpoint5 metadata.
Session logs contain qualified checkpoint5/effective2/qcap3 configuration and
nonzero actual forward summaries, including normal lifecycle and fallback tests.
Logs: `~/.cache/ds41-runs/block2-integrated-session.log` and
`block2-head-integrated-build.log`. The integrated shortlist-confidence GPU
fixture also passed (`head-confidence-integrated.log`); this does not enable
adaptive/confidence width in the smaller-block guard.

The next full-model run captures actual cold/continued draft states and token
traces. It is diagnostic-only, excluded from headline throughput qualification.
OS power profile is user-confirmed balanced; chassis P-MODE is unknown and
unchanged. Both settings must remain unchanged for comparisons.

## Integrated paired-controller validation (2026-10-24)

The normal fixed-B2 run passed prefill and continuation but failed cold decode;
see the [normal evidence](performance/draft-block2-normal-evidence.md). No
serving default was promoted. The existing paired confidence controller is
therefore being evaluated as a separate candidate, without a new controller,
q1 policy or target precision change.

At6e11d99, the native build and CPU policy test passed. The maintained actual
HIP session passed with `DS41_DRAFT_BLOCK_VALIDATION=2` and
`DS41_DRAFT_CONFIDENCE_VALIDATION=1`; its logs show the confidence controller,
both q2 and q3 rounds, effectiveB2/qcap3 and positive forward counts. Existing
state, acceptance/rejection, cancellation, continuation, journal and slot
isolation checks remained active. The separate real-vocabulary head replay
already checks shortlist+confidence against independent CPU arithmetic.

Evidence: `~/.cache/ds41-runs/block2-confidence-integrated-build.log` and
`block2-confidence-integrated-session.log`. These are correctness evidence,
not whole-server throughput qualification.
