# Replay resource and eviction observability

Read-only terminal counters leave2entries,8192nodes/graph,16384aggregate captured HIP nodes,8MiB aggregate signature capacity and128MiB opaque permit unchanged. The existing cudaGraphGetNodes result supplies last/max observed actual HIP node count; no extra GPU query, hashing or per-invocation print is introduced. Current/peak aggregate captured nodes, live executables, signature bytes/capacity are refreshed on cache mutation, not replay hits. Fields are atomic for concurrent readers; multi-field snapshots need not be transactionally consistent during mutation. Terminal summaries are taken after stream drain, before final context teardown.

Eviction counters distinguish occupied signatures from executable handles, partitioned into miss-selected replacement (`lru`), conservative range invalidation, arena retirement, provider change and other cleanup. Empty clears count neither. `lru` identifies the selected replacement path, not proof that width alone caused the miss. A warmed signature may be evicted without ever capturing an executable. Optional qualifier parsing preserves the old mandatory terminal fields and records new fields when present.

Executed standalone overlay fixture under the campaign flock, linking stable native libraries read-only: new third-variant eviction assertions and two-entry range-clear resource-zero assertions pass. Existing actual q1..5 dynamic compact/native-pointer/format and journal comparisons remain bitexact. The7000-operation fixture reports actual HIP nodes7000per captured graph, aggregate14000/liveexec2 and exact aggregate signature size/capacity994304bytes. Held metadata11,895,488 plus all active state totals12,902,832bytes within16,777,216. Terminal reason counts: miss replacement6signatures/6execs; range29/29; arena1signature/0exec. This illustrates why aggregate eviction counts cannot be interpreted as captured executables destroyed.

Artifacts: `/home/llm-server/.cache/ds41-runs/replay-stats17/{build.log,run.log,build.py}`. Initial compile succeeded; standalone link initially lacked direct HIPBLAS dependencies and was corrected before execution. No production binary was changed by the screen. Maintained reproduction: build `ds41-gpu-eager-replay`, then run it through `tools/run_gpu_test.py` under the shared flock. Three CPU optional-reporting tests also pass.

No production full-model node/signature counts are established by this synthetic fixture. No cache-capacity increase or performance claim is made. Any larger cache must preserve existing aggregate bounds or explicitly price additional replay ownership before changing them.

## Integrated validation

The coordinated native build at `dc17d45` rebuilt the server and all selected
statistics consumers. The maintained replay GPU fixture passed, including real
7,000-node captures, exact resource counts, changed inputs, mixed codecs and
journals, third-variant LRU eviction, range invalidation and clean teardown.
The two-graph production-scale case held 11,895,488 metadata bytes and used
12,894,096 of the 16,777,216-byte capacity. Peak captured HIP nodes were 14,000;
terminal current nodes and signatures returned to zero. Deliberately denied
fixture paths account for its two expected fallbacks. These are synthetic
fixture figures, not actual full-model graph sizes.

The maintained paged DSpark session also passed for both fixed B2 and paired
confidence B2. It checks once-only width/cost reporting after both HTTP-style
retirement and legacy finish, alongside acceptance/rejection, continuation,
cancellation and slot isolation. No capacity, numerical policy or default
serving profile changed in this diagnostics build.

Logs are under `~/.cache/ds41-runs/`:
`replay-stats-width-integrated-build.log`, `replay-stats-integrated.log`,
`width-retirement-fixed-integrated.log` and
`width-retirement-paired-integrated.log`.

The next capacity experiment must explicitly price any larger replay quota.
The existing 1 GiB platform opaque reservation is retained for its original
consumers; it is not evidence of unused memory available to expand this cache.
