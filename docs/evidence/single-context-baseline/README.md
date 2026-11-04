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
