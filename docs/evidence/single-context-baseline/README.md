# Isolated context scaling baseline: in progress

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
