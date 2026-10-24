# Preserve FP8 activation origin in diagnostic dense MTP conversions

Converting native MXFP8 weights to Q4_K/Q8_0 previously changed TWO variables:
weight representation and reference input preparation. The reference helper
recognized only current MXFP8/MXFP4 types, so converted dense weights silently
lost their source FP8 activation simulation. Earlier unmarked integer-weight
proposal/latency screens therefore do not isolate weight quantization alone.
This correction does not establish improved proposal accuracy; new numerical
screens are required.

The diagnostic converter now writes one metadata string array:
`ds41.draft.fp8_activation_origins`. Its entries are the EXACT names of the dense
MXFP8 tensors converted in that invocation. Existing metadata values and
unconverted payload bytes remain unchanged. A source already carrying this key
is refused, preventing ambiguous repeated conversion. The converter still
accepts only Q4_K/Q8_0 destinations.

Both metadata-descriptor and actual runtime loaders parse the array before
payload allocation. DSparkDrafter owns the validated name set. The existing
once-per-load diagnostic prints `fp8_activation_origins` (zero for native or
unmarked artifacts), so numerical runs can prove the marked policy was loaded. Wrong field or
element types, duplicates, empty/overlong names, missing tensors, non-dense
shapes and destination types other than Q4_K/Q8_0 fail closed. Shared gate/up
input policies must agree because their graph intentionally prepares one input
for both projections. This validation rejects selective marked/unmarked pairs
that would silently inherit the wrong side's contract.

MTP-only linear, attention, reference FFN and cached/uncached context helpers
receive the owning drafter explicitly. In reference mode, input preparation
still BF16-rounds first, then applies FP8 simulation for native MXFP8/MXFP4 OR
a marked converted source name. Ordinary view ancestry preserves the source
name for weight slices. No TLS state, pointer registry, generic target-weight
changes or per-sequence precision history is added. Grouped attention output-A
already receives the explicit reference attention QAT and remains unchanged.

Native artifacts without this key preserve their existing graph behavior.
Old UNMARKED Q4_K/Q8_0 artifacts also keep their old behavior for reproducibility;
regenerate from the native artifact before fair integer-weight comparisons.
A marked integer backend may still add its own activation representation after
simulation; restoring the source contract does not prove whole-network bitwise
parity or target-quality equivalence.

Validation: the CPU converter fixture passed for Q4_K and Q8_0, independently
checking weight reconstruction error, original metadata, byte-identical untouched
payloads, exact origin list, native/unmarked/marked/view policy selection and
malformed-loader metadata. It additionally checks shared-pair mismatch rejection
and matching/native-partner acceptance. Native compiler syntax checks passed for
both graph and loader TUs (only the existing unused lane_kv_start warning).
Checks ran under the shared lock, linking existing libraries read-only; no
shared native build or GPU execution occurred for this leaf. Raw output is in
[evidence/mtp-origin-policy/cpu-syntax.log](evidence/mtp-origin-policy/cpu-syntax.log).

## Integrated validation and measured outcome

The coordinated 32-thread build passed for the server, replay/head tools,
converter and selected fixtures. The converter/policy regression, replay
manifest test, prepared descriptor test and paired-B2 paged-session GPU test
all exited 0. Logs are in `~/.cache/ds41-runs/mtp-origin-integrated-build.log`,
`mtp-origin-paged-fixture.log` and `mtp-dense-q8-marked-v1/`.

A freshly generated Q8_0 artifact loaded all 25 origins. Independent validation
confirmed all original metadata values/types, 79 tensor shapes/names and 54
untouched tensor payload hashes; the new string-array field is intentional.
Chronological replay then reproduced all 78 native hidden AND confidence
captures byte-for-byte, including the earlier cold-042 discrepancy. Every
whole-phase repeat matched exactly. This is stronger native-path evidence than
independent full-context replay, which used a different projection history.

Corrected marked Q8_0 still loses cold proposal yield and is slightly slower in
incremental core execution. It is not promoted and does not justify a full-model
qualification. See [the complete measured comparison](measurements/chronological-draft-replay-2026-10-24/results/README.md).
The source-contract fix remains useful for making future encoding experiments
numerically controlled; it is not a throughput improvement for the native server.
