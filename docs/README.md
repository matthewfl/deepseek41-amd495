# Documentation

- [Live expert churn](expert-churn-test.md): seeded precision demotions, real pi coding and TPS/no-expert-wait gates.
- [User service](systemd.md): manual `ds41-server` lifecycle and journal commands.
- [Disk cleanup](disk-cleanup-2026-11-10.md): retained models, removed copies and recovered space.

- [Performance handoff](performance-handoff.md): current results, closed experiments and how to resume.
- [Image inputs](vision.md): HTTP usage, on-demand encoder residency, measured results and limits.
- [Vision preparation archive](vision-integration-handoff.md): historical pre-implementation handoff.
- [Repository cleanup](repository-cleanup-2026-11-09.md): active branches, archived experiments and recovery.

- [Setup](setup.md): supported platform, packages, official checkpoint download, memory locking and manual launch.
- [Configuration](configuration.md): public settings and defaults.
- [Benchmarks](benchmarks.md): qualified results, measurement formula and precision/workload limits.
- [Four-stream 400K capacity](context400k-four-streams.md): cold prefill, concurrent continued decode, memory observations and reproduction.
- [Design](design.md): adaptive model, component responsibilities and memory policy.
- [Architecture](ARCHITECTURE.md): source map, ownership boundaries and preparation.
- [Optimizations](optimizations.md): maintained execution paths and correctness boundaries.
- [Roadmap](roadmap.md): remaining work and supported scope.
- [Current status](STATUS.md): implemented behavior and qualification limits.
- [Qualified four-sequence audit](performance/blockwalk-diverse64k-qualified-evidence.md): original evidence and hashes.
- [License](../LICENSE) and [notices](../NOTICE).

Benchmarks cover fixed workloads and configurations, not guarantees for every prompt, concurrent stream or full-precision model quality. Model weights and generated artifacts are local data, not source dependencies. Experimental diagnostics are not required for ordinary startup.
