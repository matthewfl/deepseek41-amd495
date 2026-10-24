# Documentation

Start with the [repository README](../README.md) for build and manual launch.
This project targets DS4.1 Flash on AMD495/gfx1151; model weights and generated
artifacts are machine-local data, not source dependencies.

## Current system

| Document | Purpose |
| --- | --- |
| [Design](design.md) | Intended behavior, component boundaries and why the adaptive model makes sense. |
| [Current status](STATUS.md) | Implemented features, measured 64K performance, qualification evidence and limits. |
| [Binary vocabulary lookup](vocab-lookup.md) | Packed binary shortlist, original BF16 reranking, consumer boundaries and manual qualification. |
| [Binary indexer](binary-indexer.md) | Native shortlist/rerank implementation and manual selection. |
| [Indexer 64K results](binary-indexer-results.md) | Full-server rates, real-input recall, kernel costs and interpretation. |
| [Architecture](ARCHITECTURE.md) | Source map, preparation, memory and serving ownership. |
| [Optional near-tie speculative acceptance](speculation-near-tie-acceptance.md) | Configurable approximate greedy acceptance and its end-to-end cost. |
| [Speculation reference and 64K results](dspark-reference-parity.md) | Reference fixes, 65-window quality screen, verified MTP settings and measured decode rates. |
| [Concurrent serving and MTP](concurrent-mtp.md) | Current request isolation, speculation, configuration and functional checks. |
| [Expert rollback API](expert-rollback-api.md) | Loopback administration, asynchronous rollback and diagnostics. |

## Performance and memory

- [Qualified four-sequence 64K results](performance/blockwalk-diverse64k-qualified-evidence.md):
  17.0245 TPS pooled decode, 506.34 TPS prefill, complete audit and workload limits.
- [Current profile and 750/20 TPS analysis](performance-750-20-analysis.md): measured
  current serving rates, historical component/kernel costs and proposed budgets.
- [Original full profile and 500/10 target qualification](performance-profile.md):
  earlier trace, subsequent improvements and the completed performance goal.
- [Expert matmul experiments](expert-matmul-microbenchmarks.md): compact gate/up
  fusion, unchanged precision, and rejected native FP4/library alternatives.
- [Execution workspace sizing](execution-workspace-sizing.md),
  [prefill graph sizing](prefill-graph-sizing.md) and
  [verifier working owners](paged-verifier-working-owners.md): physical ownership
  bounds and their validation, with dated intermediate results.
- [Prefill dependency cone](paged-prefill-cone.md),
  [mapped paged history](paged-history-mapped.md) and
  [bulk FFN tile experiments](performance-bulk-tiles.md): focused implementation
  rationale and measured positive/negative results.
- [Dense projection audit](native-dense-dispatch-audit.md) and
  [q1 attention precision diagnostic](q1-attention-precision.md): numerical and
  dispatch investigations, not alternate launch configurations.

## Qualification and maintenance

[Concurrent acceptance](concurrent-serving-acceptance.md) and
[memory-pressure qualification](memory-pressure-qualification.md) describe
repeatable test procedures. Their historical result sections are not substitutes
for [current status](STATUS.md). [Cleanup and recovery](CLEANUP.md) records source
consolidation and the retired branch/worktree archive.

## Historical records

Superseded plans and detailed progress records are kept under [archive/](archive/README.md).
They retain failed and successful evidence without making the current launch path
or remaining work ambiguous. Git preserves the complete implementation history.
