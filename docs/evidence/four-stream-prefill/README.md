# Wider AR prefill: source and owner proof

CPU-only actual-model metadata screen, 2026-11-04. Fresh-prefill goal is1600
aggregate tokens/s across four prompts up to131072 each, while401408-token
capacity and four slots remain configured. No throughput result is claimed.

The maintained `tools/server.py` configuration uses `model.mtp=false`,
`cohort_mxfp8_hilo="native_only"`, exact indexer, context401408, concurrency4,
and chunk2048 or4096. Reuse the existing prepared target/catalog/expert owners;
no draft is required. Root owns actual configurations and server launches.
`amd495_defaults.py` retains `CAUSAL_DECODER_TAIL`, `KV_ONLY_SOURCE_PREFIX`,
F16 KV, GPU HC and device residual independently of MTP. Stager computes its
cutoff from KV sources, not draft presence. No precision change is proposed.

## Admission finding

The existing AR startup path reports `prefill_rows=4096`, but derives only
its **inner kernel pool**, not a new execution floor. It retains the legacy
16GiB execution allowance. This is insufficient evidence that4096-row native
graph owners fit. The full source-based screen below confirms they do not.

| Owner bytes |2048|4096|
|---|---:|---:|
| Prefill native |11072184320|20253392896|
| Prefill host |305632768|398136832|
| Prefill metadata |196579328|263688192|
| Shared HC, charged once |315265024|315265024|
| Full AR fallback excluding its pool |3817172992|3817172992|
| Shared kernel pool |493252608|995311616|
| Immutable Engram control |520192|520192|
| Platform + replay opaque |1342177280|1342177280|
| Conservative simultaneous execution sum |17542787072|27385667584|
| Legacy execution allowance |17179869184|17179869184|

Canonical paged KV5159092224, checkpoint state64831488, five-row transport
2752512 and signature slab8388608 are **additional fixed owners**, totaling
5235064832. Legacy bank capacity is22414934016. Add these fixed owners to an
execution floor, not again to each executor. Quality workspace is zero under
this recorded configuration; other quality policies require their own charge.

2048 exceeds the conservative simultaneous sum by362917888 bytes;4096
exceeds it by10205798400. This deliberately retains the full existing
q1..5/concurrent-four fallback family, even when a narrower AR scheduler could
prove some combinations unreachable. The screen does not authorize increasing
or shrinking the bank and does not replace physical baseline admission.

A validated phase-exclusive policy could replace some simultaneous terms by
maxima, but ownership retirement and scheduling must enforce that policy.
`decoders=true` limits NEW stager chunks to512; this alone does not prove that
an already active larger chunk cannot coexist with a newly decoded short peer.
4096 native owners alone exceed16GiB, so exclusion alone cannot make the full
401408-history4096 family fit that allowance.

A separate option is4096 only for prefixes<=131072 and2048 fallback beyond
that, retaining401408 capacity. That requires an explicit enforced history
ceiling and proof separating full-sized cache ownership from bounded-history
graph temporaries. A131072-context envelope by itself would undercharge the
401408-context staging cache. This option is not implemented here.

## Reproduction and scope

Build existing target `ds41-prefill-owner-sizing`, then run each cap through
the shared lock with the recorded environment:

```
flock ~/.cache/ds41-gpu.lock build/server/ds41-prefill-owner-sizing \
  PREPARED_TARGET.gguf state/checkpoint.sqlite --four-ar-envelope 2048
flock ~/.cache/ds41-gpu.lock build/server/ds41-prefill-owner-sizing \
  PREPARED_TARGET.gguf state/checkpoint.sqlite --four-ar-envelope 4096
```

`ar-envelope-environment.json` records the actual maintained AR environment.
The fixture uses actual HIP allocator/device metadata but never initializes a
backend or allocates tensor payloads; every prepared weight remains null.
Both cases cover16320 source-defined topology cases. `ar-envelopes.json` and
raw logs retain exact counts. Private source compiled/linked against the
copied paired production archive; no main build or GPU execution was changed.

## Minimum true batching structure

Existing `DeepSeek4PrefillPass` shares HC/FFN over sequences with separate
attention caches. `build_moe_ffn` already chooses `ggml_ds41_bulk_ffn` when
adaptive bindings exist. It is not an admitted drop-in stager: journals,
Engram reads, feature capture, ownership and canonical device handoff differ.

The smallest coordinator would own ONE stager permit, keep per-stream cache,
position and feature authority, execute attention separately, combine FFN
rows, then run existing prefill-capture operators on per-stream views with
separate journals/hash/positions. No flattened single-request journal is
valid. Four independent stagers cannot acquire the singleton permit; four
full-context cache copies cannot be added without an explicit physical plan.
Wider existing bands should be measured before building that coordinator.

## Complete AR integration checkpoint

The subsequent production patch replaces the loader's kernel-only AR result
with `size_startup_ar_execution_working_set`. Its conservative sum is the one
above, without phase-exclusion credit. `TargetLoadPlan` now carries the user's
requested chunk; startup and materialized readmission use that same supported
width, without promoting2048 to4096. Critical native device-only/HC/F16 KV,
causal-tail and Engram policy gates are checked by the producer; envelopes
are rebuilt under the current process flags rather than imported from this
receipt. Physical stager profile gates remain active.

The AR readmission branch requires no draft artifact. Canonical/fixed owners
remain separate; opaque platform/replay allowances and the8GiB host guard are
unchanged. Startup refuses partial-baseline admission for this complete AR
family; materialized readmission fails if the full resident baseline plus
future owners/guard cannot fit. The4096 family is sized honestly at its larger
floor; it receives no permission to fit a16GiB bank by omission.

Private checks: all changed runtime translation units compile; CPU
`ds41-startup-workspace` checks the2048 floor+fixed capacity22777851904 and
rejects4096 when given only the full-baseline2048 physical budget. Actual
prepared-model producer check passed:

```
AR_ADMISSION_PRODUCER complete=1 requested=2048 rows=2048 floor=17542787072 pool=493252608
```

Reproduce through the same fixture/environment using `--four-ar-admission
2048`. Full loader/physical admission and numerical serving still require a
new paired server build and real execution; this CPU receipt does not claim
those have passed. `TargetLoadPlan` layout changed, so rebuild all dependents;
do not link new loader/backend objects with old plan constructors.
