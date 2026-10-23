# Adaptive FFN block swizzle: prototype plan

The initial CPU-only design was followed by the controlled GPU screen reported below. Production integration remains rejected. Local prototype: `build/blockswizzle/adaptive_probe.cuh`. It preserves existing format eligibility: native=4, compact=16; codec0 in the CSV is the all-native population, not a runtime format byte.

A single32-thread CTA consumes current GPU route IDs and immutable expert-format table. Each lane owns one of at most30 routes, checks expert bounds before reading format, and compares its ID with earlier lanes using uniform shuffles. It counts active routes A and unique experts U independently for each codec. Saved weight-stream fraction is `(A-U)/A`, with empty populations disabled. It writes exactly two U32 flags in caller-owned transient workspace. No host route read, extra accumulator, weight repack, persistent cache, or new synchronization is needed. Unknown/invalid formats are ignored, retaining current pipeline output handling.

Conservative initial screening thresholds from `ffn-blockswizzle-gfx1151.csv`:

| Codec | Candidate trigger | Evidence |
|---|---|---|
| Native4 | q>=2 and saved fraction>=25% | Single-codec partial overlap saves25/33/40% at q2/3/5 and gains8.6/9.1/10.6%; full overlap is faster still. |
| Compact16 | q>=2 and saved fraction>=50% | Full overlap saves50/67/80% at q2/3/5 and gains10/13/14%; partial-overlap gains1–4% do not justify a launch. |

These are hypotheses, not established break-even curves. Existing data jointly swizzled both codecs; it cannot prove mixed-codec independent flag benefit. Test native-only, compact-only and both flags, plus prepass cost. Disjoint routes yield zero saved fraction and retain original block mapping; they still pay the prepass launch, so q1 should bypass both the prepass and adaptive kernels entirely. q>=2 disjoint overhead must be measured, not described as zero.

Launch the prepass on the same stream before either expert compute stage. Fixed-capacity scratch belongs to each in-flight FFN workspace, never a shared process global. Both flags are overwritten every invocation and retained through all four consumers. Compact gate/up and Q2 down read compact flag; native FP4 gate/up and down read native flag. Each consumer uses the existing2D grid and uniformly chooses either the unchanged `(tile=x,route=y)` or the bijective swizzle. No arithmetic or output addresses change. Capture records prepass and consumers together; replay recomputes flags from refreshed IDs/formats. Provider leases must keep format and pointers stable through all consumers exactly as today. Early error before prepass/compute cannot reuse stale flags; allocate stable two-word backing before capture, and fail normally if unavailable.

Before integration inspect actual40-layer captures by q, codec-active count and saved fraction, including layer and format distribution. Project only independently measured configurations. Bounded follow-up fixture: q1/2/3/5 ×3 codecs ×disjoint/partial/full, plus all-invalid/empty-one-codec, <=30 bounds, repeated IDs inside one token, changing IDs/formats between invocations and graph replay. Compare every output byte and include prepass in total pipeline timings, preferably interleaved baseline/adaptive trials. Require a material weighted gain with negligible disjoint cost; otherwise reject. No production toggle is added now.

## Controlled actual-route result: rejected

The bounded gfx1151 screen completed356 cases: all36 synthetic cases plus every layer from8 captured q3 verification rounds (320 actual cases). Source came from `decode17-normal-direct-q3-routes/routes/archive/000..007`. Captured expert IDs were remapped bijectively into at most30 model-free expert payloads while preserving identities, runtime formats and routing weights; activations and matrix contents were synthetic. All three variants were compiled into separate namespaces in one executable. Trials rotated baseline/unconditional/conditional order over5 repetitions of5 pipeline invocations. Conditional timing includes the probe launch. Every output bit matched baseline and GPU flags matched CPU unique counts in every case.

The actual320 cases contain native349 active routes/229 unique and compact5411 active/4600 unique. The native flag triggers81 cases and compact flag only1. Aggregate sum of per-case median pipeline times: baseline342.739ms; unconditional367.915ms (6.84% slower); conditional341.637ms (0.32% faster). Across each40-layer frame, conditional gains range0.01–0.75%. This is negligible and not an actionable performance gain. Reject production promotion and further swizzle tuning. Raw356-case measurements are in `docs/evidence/ffn-adaptive-swizzle-real-routes-gfx1151.txt`. This is an FFN microfixture using actual route structure, not full-model performance or actual checkpoint activation replay.

Controlled sources/header copies and reproducer remain local at `build/blockswizzle/whole-adaptive-real.cu`, `captured-cases.inc`, `prepare-adaptive.py`, `prepare-real.py`, and `run-adaptive-real.sh`. GPU lock released at terminal exit0. Production remains unchanged.
