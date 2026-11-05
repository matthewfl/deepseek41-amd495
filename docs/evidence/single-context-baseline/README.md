# Isolated context scaling baseline: completed matched pair

User priority: measure fresh isolated128K prefill, followed by matched64K,
before further optimization. Both use the same frozen shared-arena code,
balanced hardware mode,401408 configured capacity and four configured slots,
with one active stream and the existing ordinary512-row path. They use the
systems corpus with distinct diagnostic tags to prevent cache reuse; actual
input counts and zero cached tokens must independently pass the HTTP benchmark.

The first launch (requested future-cohort width2048) failed before readiness:
available memory was110,735,360bytes short of the unchanged physical baseline,
workspace and8GiB guard requirement. No rate exists for that attempt. The retry
uses512 as the future-cohort width, reducing inactive concurrency reservation;
the isolated execution path was512 in both configurations. It is not a direct
same-configuration parallel-efficiency comparison against the prior2048-member
four-stream run. No guard bypass or model-precision switch was introduced.

Current machine-local run: ~/ds41-benchmarks/prefill1600/single-context-baseline-v2.
The128K request runs first,64K second. Adaptive expert promotion can change
resident formats; capture before/after counters with each rate rather than
attributing all variation to context length. The historical506TPS64K suite
used8192-row chunks and is a different configuration.

After actual measurements, report S128,S64 and their ratio. Concurrent scaling
will be measured as T4/(4*S128), with user-desired efficiency>=0.60. The separate
absolute1600aggregateTPSgoal remains unverified and active. Neither a single
stream rate nor the earlier16K concurrent results establish128K concurrency.


## Interpreting the concurrency target

Define E4 = T4/(4*S128), where T4 is aggregate fresh128K throughput and S128
is isolated fresh128K throughput. A60% efficiency target means T4>=2.4*S128.
At S128=500TPS this is1200aggregateTPS;1600aggregateTPS is80% efficiency.
These are target conversions, not measured128K rates.

An idealized model divides single-stream time into shareable cost b and
per-token cost a. Perfectly sharing b across four streams gives
T4/S1=(a+b)/(a+b/4), and E4=(a+b)/(4*a+b). Under this model,60% retention
requires at least77.8% of the original single-stream cost to be shareable;
80% requires91.7%. This is an illustrative model, not a hardware upper bound:
batch-dependent kernel efficiency, launch overhead and different expert
rosters can change the result.

Large prefill batches already amortize weight reads across many tokens within
one request. Their arithmetic and private KV work still grow with the number
of requests. Concurrency therefore does not automatically multiply prefill
throughput the way weight reuse can help bandwidth-bound single-token decode.
We need the matched context measurements before deciding how much of the gap
is context growth, runtime configuration, or actual concurrent execution.


## Completed measurement

| Fresh prompt | First-token wall seconds | TPS | Cached tokens | Native route observations |
|---|---:|---:|---:|---:|
|131072 tokens|459.632130|285.167184|0|40.91%|
|65536 tokens|227.977087|287.467485|0|42.45%|

HTTP counters establish one isolated generation request for each measurement;
both produced one output token and final process swap was zero. OSbalanced was
observed during128K.128K ran first;64K followed with the same6.148GB resident
hot overlays, and adaptive promotion remained enabled. This is one systems
corpus pair, not proof of universal or purely causal context scaling.

Throughput at128K was99.20% of64K (0.80% lower), and time was2.0161x.
Thus this pair does not show a large context penalty. The historical506TPS
measurement used another configuration and cannot diagnose a context penalty.
The current60% four-stream retention threshold is684.401aggregateTPS. The
absolute1600TPSgoal would be140.27% per-stream retention against this isolated
512-row baseline; it remains a separate, stronger, unverified requirement.

A same-server/four-slot512-row four-by128K screening run follows. Its deadline
is790seconds, slightly beyond the766.054second budget for60% retention. If it
cannot finish, report only a verified threshold failure/throughput bound from
live telemetry, not a fabricated completed TPS result. This is deliberately
separate from prior2048-member concurrent measurements.

## Matched four-stream screen: threshold failure

The same frozen server then formed one four-member cohort with four distinct,
exact131072-token prompts, prefixes131071 and member width512. The client
stopped at its790-second deadline; no request completed. This is **not a
completed throughput measurement**. The observed interval from all four active
and prefilling at1.148638s to all four still prefilling at789.637637s is a
788.489-second lower bound on the shared completion interval. Therefore this
run's eventual aggregate throughput is bounded above by664.927TPS, or58.293%
per-stream retention against the isolated128K baseline. It misses both the60%
criterion (684.401TPS) and1600TPS. It does not establish a universal engine limit.

The completed-request counter remained2 throughout (the preceding isolated
pair). Cohort admission/formation requires fresh prefixes with no restored
checkpoint; formation is retained in the receipt. Final client cancellation
retired all requests (`active_requests=0`), then the authenticated native server
was stopped and its launcher exited0. Selected live observations show no process
swap or expert demand-I/O waits. Raw telemetry and launch/runtime logs remain
machine-local with SHA256 receipts. See `screen-bound.json`,
`four128k-screen-summary.json`, `four128k-screen-observations.json` and
`four128k-screen-receipt.json`.

Next work focuses on structural batching: one-to-four-member synchronized
execution for a matched faster isolated baseline, shared dense FFN projections,
and the serial grouped MXFP8 output projection. These source changes require
numerical, allocation and timing qualification; they are not credited as gains.

## Larger isolated chunk: source audit before measurement

The historical506.338307TPS pooled64K result is not a matched baseline for the
current four-slot401408-capacity server. Its recorded source was b10fc57 and
launch arguments were `--max-ctx 73728 --chunk 8192 --max-concurrency 2`, with
one live request and an MTP draft. The four65536-token cases ran sequentially.
Authoritative launch: machine-local
`~/.cache/ds41-runs/decode17-b2-blockwalk-diverse64k-v1/provenance.json`;
summary: `docs/performance/blockwalk-diverse64k-qualified-evidence.json`.
Changing the current server to that historical capacity/slot configuration
would invalidate the requested matched401408/four-slot comparison.

A clean current isolated baseline can first request existing admitted4096-row
AR execution (`--chunk 4096`, unchanged401408 capacity/four slots), using the
same frozen numerical policy and runtime as the512-row control. This is a
planned comparison, not a measured gain. Full startup and post-upload physical
readmission must both succeed; requesting4096 does not authorize ignoring an
allocation or host-headroom rejection. No numerical precision change is needed.

Current source seams:

- `runtime/src/deepseek4/deepseek4_loader.cpp` dispatches requested512/1024/2048
  to the cohort sizing producer and other widths to the AR sizing producer.
- `startup_execution_working_set.cpp`, `size_startup_ar_execution_working_set`,
  permits128/256/512/2048/3072/4096 with exact401408/four-slot provenance. It
  does not permit8192. The same sizing producer is rerun by
  `DeepSeek4Backend::readmit_materialized_workspace` after actual weights load.
- `adaptive_prefill_stager.cpp` takes its ordinary maximum from
  `w.admitted_prefill_max_rows`; cohort generation instead takes its separately
  admitted member ceiling. `adaptive_prefill_policy.h` caps ordinary chunks at
  the admitted ceiling, or512 while foreground decoders are active.
- Underlying `deepseek4_size_prefill_owner_envelope` accepts ceilings through
 8192. Thus a future8192 experiment requires explicit AR profile extension and
  actual producer-derived allocation proof, not an environment override or
  changing only the stager limit. No such extension is included in this audit.

Existing full401408-history metadata illustrates the memory cost, not an exact
receipt for the latest frozen binary: `../four-stream-prefill/ar-envelopes.json`
records native prefill owners11,072,184,320B at2048 versus20,253,392,896B at4096;
complete execution floors17,542,787,072B versus27,385,667,584B, plus fixed
canonical owners5,235,064,832B. Native attention/FFN arena alone increases
8,635,129,856B. These older conservative simultaneous owner receipts cannot be
relabelled as current shared-arena or8192 measurements. An8192 floor has not
been produced here; linear extrapolation is not admission. Keeping configured
capacity401408 and four slots while executing only one128K request still
requires the configured fallback/cache ownership contract, or an explicit new
bounded-history execution proof preserving that fallback. First test the
existing admitted4096 profile; defer8192 extension until that result is known.

This audit performed source/JSON reads only: no build, GPU work, launch, admission
bypass, or production behavior change.

## Current one-member cohort1024 baseline

The current compiled runtime completed one fresh131072-token request in
395.937955s request-to-first-token: **331.041766TPS**, cached0, one output.
Configured capacity401408 and four slots are unchanged; MTP is off. This is
16.09% faster than the frozen ordinary512 baseline, but source path, chunk
geometry and adaptive expert residency differ, so it is not a chunk-only
causal experiment. See `single128k-cohort1024.json` and its hashed build scope.
The larger4096 and2048 launch attempts failed memory admission before readiness;
no rate exists for either. The1024 attempt passed the original host guard.

At this isolated rate,60% four-stream retention requires794.500239 aggregate
TPS.1600TPS remains a stronger independent target. A short four-stream16K run
and a400-second four-by128K screen follow on the same loaded server; they are
not yet credited as completed performance results.

The current four-client16K screen completed65536 fresh tokens in190.680326s,
**343.695658 aggregateTPS**, cached0. Native logs show cohorts of THREE then
ONE: the fourth request arrived after the20ms idle admission window. This is
a valid end-to-end four-client result but does not measure one four-member
cohort, nor128K scaling. The following128K screen independently logged a
four-member cohort; its outcome remains pending. See
`four16k-cohort1024-three-plus-one.json`.

The1024 four-by128K screen was subsequently interrupted after52seconds:
stopping its parent follow-up controller terminated the child benchmark
clients too. All requests drained, and the authenticated native server was
then stopped normally (launcher exit0). **No completed TPS or target bound is
claimed for this aborted run.** Its four-member formation log is diagnostic
only. This supersedes the pending-screen statements above; the completed
isolated128K and four-client16K measurements remain valid. See
`cohort1024-interrupted-screen.json`. Kernel qualification is the next action
before another long full-model run.
