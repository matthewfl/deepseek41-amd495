# Guarded effective MTP proposal block

`LUCE_DS41_DRAFT_BLOCK_SIZE=0` (default) preserves checkpoint block5. Explicit
2/3/4 may shorten only a local paged, strict greedy, fixed-q3 reference drafter
session: adaptive/confidence width, sampling, approximate acceptance, cluster,
full snapshots, sequential verification and draft overlap/reuse are excluded.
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
(or4), q_cap3, qualified1 and nonzero completed forward counts. The A/B/A graph
shape test verifies2→3→4→5→2 output extents, finite values, repeat determinism and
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
