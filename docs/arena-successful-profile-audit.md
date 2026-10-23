Successful q4 arena profile allocation audit

The successful kernel-only run `~/.cache/ds41-runs/decode17-q4-arena-kernel-profile/` shows the arena actually operating and retaining one backing allocation throughout warmup, cold64K and continuation. This audit reads current master f6a9faf and the completed trace; it does not run GPU work.

There is exactly one `[cuda-admitted-arena] materialized_backing` record: gdb.log175, graph1, backing467173376 bytes and cap467173376 bytes. Twenty qualification samples run from graph1 through graph2432. Every later sample reports that same physical467173376 bytes, including repeated large-prefill envelopes T380948480 and the final sampled decode envelope T5017600. There are zero allocation failures and zero union-over-cap fallback records. The samples all report M0.

Repeated retirement/rematerialization is therefore not occurring in the admitted primary pool in this run. In source, unsupported coverage retires backing through `release_arena`; the next scratch allocation would necessarily emit another materialization record. None appears after the first warmup allocation. This also rules out the proposed per-round F16-draft fallback churn as an explanation for the measured decode gap. It does not establish that every possible graph is supported: a terminal unsupported graph without later scratch could retire backing without a new allocation, and sampled qualification logs are not a complete node trace.

`configure_mandatory_workspace()` installs the eager budget on the main backend. DSpark defaults `draft_backend=backend_` unless placement or separate-stream configuration requests another context; this run has no separate DSpark-backend announcement. A hypothetical separately configured draft context would not inherit the main context's arena budget. That case must not be credited as arena coverage merely because the process flag is set.

The profile records only kernel and agent CSVs, not HIP API or memory-allocation events. Thus it cannot directly give an all-process hipMalloc/hipFree count or a controlled allocation speedup versus the older API-traced baseline. The narrower conclusion is strong: the admitted pool physically allocated its467MB backing once, and graph scratch reused it. Other graph buffers, libraries and any unbudgeted contexts remain outside this observation.

The remaining diagnostic native-session envelope is large despite stable backing:

| Case | Rounds | Wall ms/round | Kernel union ms/round | Uncovered ms/round |
| --- | ---: | ---: | ---: | ---: |
| Cold64K |49|210.595|163.055|47.540|
| Continued64K |30|213.303|163.774|49.530|

Kernel union is occupied wall rather than a causal utilization measurement. The uncovered time includes launches, copies and host work; it is not attributable to allocation without API traces. Stable arena backing removes the proposed allocator-churn explanation but does not remove this dispatch overhead. No further arena allocation optimization is justified by this run. Its stable addresses may support separately validated graph replay work, while the substantial kernel cost still requires attention. This diagnostic profile is not a new headline throughput qualification.

Machine-readable counts, line locations and timings are committed in `docs/evidence/arena17/successful-profile-arena-audit.json`.
