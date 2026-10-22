# Current state

Updated 2026-10-21 (local time). The intended system is described in [design.md](design.md).
This is a current review, not a chronological work log; earlier details remain
in Git. Component correctness and full-model qualification are distinguished below.

## Current qualification boundary

The latest normal-policy run, native source `bd42032` (selection-owner fix
`c9bd3f5`), completed every benchmark and lifecycle case in
`~/.cache/ds41-runs/selection-sizing/server/`. Actual cold 65,536-token prefill
used 4,096-row batches and took **133.582 seconds (490.605 TPS)**. Its 128 committed
outputs decoded at **11.936 TPS**; 64 continuation outputs decoded at **14.338 TPS**.
Acceptance was 0.7553 and 0.9524; continuation reused 65,663 tokens and computed
nine. Two serving slots were configured, one active for these rates. Excluding
the first prefill-produced output still gives 11.843 and 14.114 decode TPS.

All seven cases passed: warmup, cold/continued 64K, cold/continued concurrent
requests, cancellation/recovery and a fresh tail prompt. All baseline groups
remained resident, with zero demand loads/waits, reclamation and swap. GDB exited
normally and strict teardown passed. Binary SHA-256:
`00fd604687b6212097cd499a06864362f9dad9a6180543d7f7acc0d0ed409404`.
Prefill still misses the 500 TPS target by **2.510 seconds** per cold 64K prompt;
the goal remains active and no goal-achieved notification has been sent.

The preceding normal-policy run, native source `a1a7721`, completed all checks in
`~/.cache/ds41-runs/engram-sharing/server/`. Actual cold 65,536-token prefill took
143.0422 seconds (**458.159 TPS**); 128 committed outputs decoded at **10.814 TPS**.
Continuation reused 65,663 prompt tokens, computed nine more, and decoded 64
outputs at **14.518 TPS**. Speculative acceptance was 0.7053 and 0.9535 respectively.
Counting only post-prefill outputs gives 10.730 and 14.291 TPS. Internal prefill
used 3,072 rows, with two serving slots configured and one active for these rates.

Cold/continued two-stream screens, cancellation followed by a fresh request,
a subsequent tail prompt and strict shutdown all passed in that same process.
All 7,680 compact baseline groups stayed resident after every case; demand loads,
waits, baseline reclamation and process swap stayed zero. The native process exited
normally under GDB. Binary SHA-256:
`10160762b04fb1947661f5c668035f9d58a6add24ed5117ad35c80ac3e2f12fe`.
Shared Engram scratch, pinned metadata and largest-fit tier selection therefore
have integrated lifecycle evidence. Prefill remains below target by **11.9702
seconds** per cold 64K prompt. No performance-goal notification has been sent.

**Feature implementation, functional qualification and the requested profiling
report are complete.** Performance work is underway; see
[performance-profile.md](performance-profile.md) for measured component times,
limitations and proposed target budgets. The 64K throughput targets remain unmet
together in the normal production configuration. Current changes and their
qualification boundary are recorded below. Shared-map work remains parked.

The final `ba4460f` native build (docs-only HEAD `91afe33`) passed the real
Engram worker/retention fixture, DSpark TLS shutdown and paged MTP checks. Its
full-server run passed cold and continued two-stream behavioral screens,
continued prefix reuse with two actual decoders, cancellation followed by a
fresh request, and strict shutdown. All 7,680 baseline groups remained resident;
there were zero demand loads/waits, maintenance errors and swap. Evidence:
`~/.cache/ds41-runs/feature-engram/{results.json,server/}`. That normal-policy
process is stopped. Feature completion was delivered through
`~/notify-matthew.sh` (receipt `feature-engram/notification.json`); this is not
a claim that throughput targets or full-model quantization equivalence are met.

The `feature-completion/` evidence directory records all nine passing focused
checks (promotion, artifact discovery, pinned owner pool, immutable workspaces,
rollback, HTTP lifecycle, HC mirrors, weight shutdown, and paged MTP). Its normal
full-server process (PID 1123681, native source `33f9e87`) passed both cold and
continued two-stream `work-order-v1` behavioral screens; continuation witnessed
two actual decoders. Cancellation followed by a fresh request also passed.

Observed-input learning published expert 0/35 candidate
`9723bda7daf6ed1feafb2a2a4cf087e854f2746c0a9d5162ce243887feae3c66`.
Current/older held-out NMSE improved 0.137134076 → 0.130229382 and
0.116267651 → 0.104117330. The GET response confirms version 1, its bound error
0.130229382, and a finite promotion score; expert 1/85 separately exposes its
measured 83,686,540 ns native-load cost. These are expert-local quality results,
not whole-model agreement. The first 32-request cohort was inconclusive because
fresh validation inputs were missing. One additional bounded 32-request tranche
plus an owner probe established publication; both original records are retained.
There was zero swap. Shutdown completed, but detach diagnosed exactly **five
GraphBuffer owners / 4,820,992 bytes**; scratch, staging, PoolPhysical,
HostPhysical and HostGraphBuffer were zero. That process is stopped. This was the diagnostic used to isolate the lifecycle
defect fixed and qualified below; normal process exit alone was not counted as
clean detach.

A follow-up scheduling audit found another discovery boundary: a cursor's next
slice must resume during idle time without needing more foreground traffic.
`8499ce3` adds explicit bounded idle continuation, preserving the two-second idle
dwell and retrying only banks that requested another scan slice. The actual-worker
CPU regression covers discovery beyond 1,024 entries without new traffic,
foreground interruption/resumption, missing-cohort parking and prompt shutdown.
The coherent root build at `bdaa245` passed candidate/idle scheduling, actual TLS
shutdown, HC mirror, weight shutdown and paged MTP checks. `bdaa245` fixes the
full-server diagnostic's likely cause: DSpark TLS raw allocators lacked destructors,
so main-thread reset reached different owners from the worker's. The regression
reproduces five leaked GraphBuffers before the fix and strict detach after it.
A fresh normal full-server check at native source `bdaa245` passed cold/continued
two-stream behavior, cancellation followed by a fresh request, and strict shutdown
with **no detach rejection or outstanding-owner diagnostic**. Evidence:
`feature-final/server/{results.json,server-gdb.log,pair/,continued/,cancel.json}`.
This closes the five-GraphBuffer teardown defect; the process is stopped.

The disk-I/O design audit also identified a concrete asynchronous-loading gap:
`deepseek4_graph.cpp`'s gathered paged path calls `engram.read_layer()` directly
on the execution thread and can wait for io_uring completions there. Resident
expert access has its fast no-disk path, and bulk/fused paths retain reader
workers, but that does not make paged Engram access asynchronous at the host
execution boundary. `ba4460f` implements one bounded worker for this supported path, reusing existing
pinned key payload and reader scratch. It overlaps reads with CPU map preparation,
retains payload leases, and commits chronological slot history only on success;
early returns drain without publishing history. The actual-reader CPU regression
covers 200 one-to-five-lane jobs, repeated slots, passive lanes, busy rejection,
abandonment, truncated-file failure and final lease retirement. The coherent build and integrated serving verification now pass, as recorded
above. Do not claim inference has no dependency waits:
Engram consumer waits and emergency expert demand loads remain separately
measurable; `engram_wait_us` distinguishes consumer waiting from read elapsed time.
These are functional checks, not new 64K throughput measurements. The profiling report notification was delivered through `~/notify-matthew.sh`
(message ID `Inirg9Z1hL6I`). Follow-up audit traced initial holes to MTP startup
handoff, not direct moderate-pressure eviction. Physical re-admission of a
producer-derived smaller prefill working set is implemented and undergoing
integrated qualification; it grants no unmeasured opaque credit and preserves
the host margin.

A CPU-only actual expert-index probe found 218,124 KiB anonymous RSS after
parsing with only 41,635,888 bytes of live malloc allocations. Releasing unused
libc pages reduced anonymous RSS to 40,884 KiB while retaining all 15,360 expert
records (`~/.cache/ds41-runs/capacity-index-probe/result.txt`). MTP physical
admission now releases unused host heap pages after maintenance quiescence;
this grants no synthetic memory credit and changes no live model allocation.
The native translation unit and standalone helper smoke compiled/passed.
An integrated residency/throughput result is still required.

Post-profile changes are now in the production branch: unused preparation heap
pages are returned at quiescent admission boundaries, startup can derive the
existing 2,048-row topology before giving up compact expert coverage, and bulk
FFN uses one BN128 tile for 65–127 routed rows instead of two BN64 tiles.
The new topology retains all fixed KV/checkpoint/MTP buckets and the 8 GiB host
guard. It is a real smaller staged graph, not a reduced accounting allowance.

Qualification so far: full dependent server rebuild passed; actual authenticated
HIP metadata sizing passed (3,072-row execution floor 12,334,473,216 bytes;
2,048-row floor 10,568,921,088 bytes); nine focused CPU memory/admission tests
passed; production-width native/compact/mixed FFN GPU checks passed under GDB.
See [performance-bulk-tiles.md](performance-bulk-tiles.md) for synthetic timing
results. Normal native source `b341ee0` completed the real 64K qualification in
`~/.cache/ds41-runs/readmission-qualification/server/`, with two streams configured
and one active, 32 threads, MTP, normal memory policy and a 73,728 context limit:

| Request | Computed / cached prompt | Outputs | Prefill | Native decode | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold 64K | 65,536 / 0 | 128 | 152.3304 s, **430.223 TPS** | **11.163 TPS** | 0.828 |
| Continuation | 9 / 65,663 | 64 | 1.0437 s incremental | **13.110 TPS** | 0.886 |

Counting only the outputs after the first prefill output gives conservative
11.076/12.906 decode TPS. Both exceed 10; cold prefill still needs 21.2584 seconds
less wall time to reach 500 TPS. All 7,680 baseline groups stayed resident, with
zero expert demand loads/waits/reclamation and zero process swap throughout all
three scored cases. Startup selected the real 2,048-row topology and
11,268,837,376-byte bank, with no MTP handoff deficit. Normal shutdown exited zero
without outstanding-owner/detach diagnostics. This is a successful resident
single-stream qualification, not a new concurrent-stream or pressure screen.
The continuation's `performance_sample_complete=false` reflects its deliberately
non-cold prefill; `decode_sample_complete=true` qualifies its decode timing.

The run combines memory-policy and tile changes and has different speculative
acceptance from earlier results; it does not isolate causal speedups per change.
An earlier trim-only attempt ended at its too-short cold-start observation
deadline before any request and supplies no inference timing.

The feature-complete and report-ready notifications have been sent. Performance
optimization has resumed from the measured profile.

- **Current normal 64K result:** native product `a29af4c` includes batched
  q2/q3 attention, four-checkpoint paged retention, width-cost persistence on
  paged session retirement, and the lifecycle diagnostics/fixes below. Normal
  two-slot HIP/MTP admission retains the derived **12,334,473,216-byte** floor,
  3,072-row internal prefill ceiling and unchanged host margin. One active
  request, concurrency 2 configured, context limit 73,728, 32 threads:

  | Request | Prompt tokens | Computed / cached | Outputs | Prefill seconds | Decode TPS |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Short smoke | 1,024 | 1,024 / 0 | 32 | 5.716 | 13.251 |
  | Cold 64K | 65,536 | 65,536 / 0 | 256 | 146.334 | 10.989 |
  | Continuation | 65,800 | 9 / 65,791 | 128 | 1.060 | 9.582 |
  | Fresh short | 112 | 112 / 0 | 40 | 2.167 | 14.207 |

  Cold prefill is **447.851 TPS**. **Continuation and prefill remain below
  target**; decode remains the priority. All four requests retained all
  **7,680 baseline groups**, with zero expert demand loads/waits/reclaims and
  zero swap. Cold/continued MTP acceptance was 0.69072 / 0.58947. At cold
  completion the owner reported 37 native-FP4 publications, 714,424,320 booked
  bytes and the same separately measured physical optional bytes.

  The prior `d0f303e` run measured 453.360 prefill / 10.066 cold decode /
  9.309 continued decode TPS, with acceptance 0.63452 / 0.59551 and different
  optional expert versions. The older `bb2ddcc` normal run measured
  452.832 / 9.649 / 9.360 TPS. Adaptive precision, routing and acceptance vary,
  so these whole-model comparisons do not isolate the width-persistence or
  attention change. Output was coherent engineering prose; that is a narrow
  behavioral observation, not whole-model quality proof.

  Evidence: `~/.cache/ds41-runs/paged-attention-batch/cost-persistence/` contains
  the clean-build manifest, exact PID/start identity, config, four request JSON
  and matching metrics, and GDB log. Its six coherent-build lifecycle controls
  are in `lifecycle-integrated/cost-persistence/`. There is no timing overlay or
  diagnostic execution-memory override. The same process is being reused for
  lifecycle checks before another native relink. Cold committed rollback and
  the scoped active severe-pressure test have now passed. The process is stopped.
  Full shutdown still reports outstanding workspace tickets; the earlier upload
  staging fix was insufficient, despite its smaller regression passing.
- **Subsequent bounded lifecycle checks:** The normal run completed a 32-request
  learning cohort plus its owner probe. It published and saved an improved compact
  candidate for layer 0/expert 237: current held-out NMSE improved from
  0.111891876 to 0.101354864 and older held-out NMSE from 0.122751275 to
  0.115529514. The candidate ID is
  `1e3448fb22822b1e22ba3e15ffbbb0a75208630a5727b85da30c9421075893ed`.
  The bounded run did **not** establish fresh validation/publication of an artifact
  present before process startup; this restart requirement remains inconclusive.
  Its predecessor was deliberately excluded by the durable rollback quarantine;
  the new candidate is not quarantined and is eligible for the next process.
  These are expert-local approximation measurements, not full-model quality.
  The server was stopped after recording final metrics; the qualifier is no
  longer running. Evidence: `paged-wmma/production-floor/learning-cold-reuse.json`.

  Short two-stream cold requests passed their runtime and behavioral screen.
  One continued pair witnessed two actual decoders, retained both prefixes and
  completed both 64-token outputs, but one stream refused the synthetic key
  request. The behavioral screen therefore failed; refusal is not proof of KV
  corruption or cross-stream leakage. A separate direct-prompt pair exposed a
  real checkpoint retention defect: completion publication evicted the other
  conversation with a two-entry cache. Paged launch now uses the already-admitted
  four-checkpoint capacity; serial launch retains one entry. All 18 launcher CPU
  tests pass, including MTP at concurrency 1 through 4. Actual HTTP qualification
  of that fix passed in the newer integrated run: both continued streams cached
  their completion prefixes (1,050 / 1,049 tokens), computed only 84 new prompt
  tokens each, witnessed two actual decoders, and emitted 64 tokens each. Rates
  were 5.682 / 6.026 TPS per stream. One key-recall refusal still fails the
  behavioral screen; the full concurrent acceptance is therefore not claimed.
  Evidence: `paged-attention-batch/integrated/pair-1k{,-continued}/`. Earlier failed
  screens remain in
  `paged-wmma/production-floor/pair-{1k,1k-continued,direct-1k,direct-1k-continued}/`.
- **Batched mapped attention, operator qualification:** The existing WMMA
  implementation now admits consecutive q2/q3 queries. Forty-eight synthetic
  32K/64K cases cover both compression ratios, selected-row overlap, query scales,
  independent original q1 windows and poisoned future rows. Outputs were exact
  in these cases. Warm complete operator timing, including raw-row assembly,
  improved by median **1.93× for q2 / 2.87× for q3**. Controls contain all q1 nodes
  in one graph; this is not a comparison against separate backend calls.
  These results do **not** establish cold-cache or whole-model gains. Production
  graph batching is integrated in `d0f303e`. It snapshots the raw union before
  ring writes, captures each query/indexer selection chronologically, and defers
  only attention. A coherent root build passed seven checks: 64K target prefix
  acceptance/cancellation, its disabled-policy reference, production/metadata
  topology agreement, the operator matrix, wide verification, WMMA engine, and
  official combined sizing. The 12,334,473,216-byte floor is unchanged. The
  backend's existing gfx1151 streaming-top-k default is now explicit in the
  private AMD launch policy so execution and metadata select the same graph.
  The normal full-model measurements are recorded above. Evidence: `paged-attention-batch/{oracle-gdb.log,results.json,integrated/}`.
- **Production workspace admission implemented:** `d537c45` derives a complete
  supported-profile execution floor from authenticated target/draft descriptors.
  The official header-only query reports **14,116,667,392 bytes** of execution
  floor, including **467,173,376 bytes** for the bounded kernel pool, with an
  internal 4,096-row prefill ceiling. Canonical paged KV, checkpoints and MTP
  request owners remain separately accounted. All 14 coherent-build checks pass:
  admission/workspace policy, actual pool eviction, cropped attention, long TOP_K,
  owner/descriptors, engine lifecycle/completion/bulk/wide/WMMA, and official
  combined sizing. The production launch admits **all 142.383 GiB of baseline
  experts**, selects 15,085,643,776 execution bytes from available memory, and
  retains the unchanged 8 GiB host reserve. **The subsequent full-model smoke
  failed the intended residency behavior:** MTP materialization reclaimed
  1,094,860,800 baseline bytes (55 groups), despite full initial admission.
  The 1,024/32 request then loaded 925 groups (18,413,568,000 bytes) and spent
  59.374 seconds waiting. It measured only **15.970 prefill / 9.422 decode TPS**.
  The following cold 64K request was deliberately stopped early because this
  setup was already clearly unsuitable; its incomplete output is not a sample.
  Initial admission had consumed all remaining memory with optional execution
  capacity. Removing that surplus explains 968,976,384 bytes of the later
  1,088,243,712-byte materialization deficit; **119,267,328 bytes remain
  unattributed**. The next change must preserve genuine materialization
  headroom and qualify a smaller chunk's derived floor, rather than reducing
  the host guard or claiming unmeasured opaque bytes as physical credit.
  These are admission/component results and a failed smoke, not new 64K TPS.
  Evidence: `~/.cache/ds41-runs/workspace-sizing/production-execution/`
  (`results.json`, `official-execution.log`, `pool.log`) and
  `~/.cache/ds41-runs/paged-wmma/production-execution/`
  (`server-gdb.log`, `ready-metrics.json`, `smoke-1024-32.json`, matching metrics).
  The first launch was stopped before readiness because automatic GDB shared
  symbols consumed approximately 1.3 GiB and caused partial admission. The new
  launch disables automatic shared-library symbols (GDB RSS about 79 MiB),
  loading HIP symbols after a stop if needed for a trace. The aborted launch is
  recorded separately and supplies no performance sample.
- **64K throughput targets achieved in the tested configuration:** current
  product code `e7dd64b`, with diagnostic `bfb901a` changing only the execution
  allowance from 16 to 12 GiB, completed a completely uncached 65,536-token
  prompt and all 256 outputs at **510.325 prefill TPS / 10.368 decode TPS**.
  Prefill took 128.420 s; decode took 24.691 s. MTP acceptance was 0.7670.
  All 7,680 baseline groups remained resident, with **zero demand loads,
  zero waits and zero swap**. The generated text exactly matched the prior
  12 GiB run. Decode improved **32.75%** over 7.810 TPS; the prior prefill was
  518.413 TPS. Both runs use one active request with concurrency 2 configured,
  context limit 73,728, chunk 8,192 and 32 threads. Main experts remain
  IQ2_XXS gate/up plus Q2_K down; no optional native FP4 upgrades were
  resident. Other tensors retain the official-preserving BF16/FP8 policy and
  native MTP; canonical compressed KV remains F16. No
  instrumented timing overlay was loaded in the new performance run.
  The following fresh 112/40 request completed at **14.928 decode TPS**,
  with healthy readiness and no demand or swap. The 1K/32 smoke measured
  184.196 prefill / 12.343 decode TPS.
  A subsequent 65,800-token continuation generated all 128 outputs at
  **9.630 decode TPS**, acceptance 0.6786. It reused 65,535 prompt tokens but
  recomputed 265 tokens in 28.723 s. Thus the cold benchmark clears both goals,
  while the continued workload remains below the decode target. That
  benchmark binary discarded generated KV on retirement and published prompt
  checkpoints only; the completion-prefix fix below now has component
  qualification with consumed/delivered-token validation. Evidence: `continued-64k-128.json`.
  Evidence: `~/.cache/ds41-runs/paged-wmma/mtp-prefix-commit/`
  (`cold-64k-256.json`, matching metrics, `post-64k-short.json`,
  `build-evidence.json`, `server-gdb.log`). Binary SHA256:
  `f5e56d44053fc94b6f5df7d34213430aad64d8990b427b26de30c972020517d5`.
  This is a measured performance milestone, **not completion of the design**:
  the smaller allowance remains diagnostic rather than a universally sized
  production policy; generated-token KV reuse, full adaptive restart/recovery,
  optional-before-baseline pressure ordering and broader quality qualification
  still have their separate outstanding evidence. See
  [execution-workspace-sizing.md](execution-workspace-sizing.md).
- **Completion reuse / q4 full-model follow-up:** product `99c86bb` with the
  same 12 GiB diagnostic allowance and an explicit `LUCE_DS4_SPEC_Q=4` completed
  cold 65,536/256 at **498.811 prefill / 9.984 decode TPS**, acceptance 0.7243.
  The 65,800/128 continuation reused **65,791 tokens**, computing only **9**
  in 1.0065 s, versus 265 in 28.723 s before completion-prefix capture. It
  generated all 128 outputs at **8.725 decode TPS**, acceptance 0.6344.
  A fresh 112/40 request then completed at 14.880 decode TPS. All baseline
  groups remained resident, demand loads/waits and swap stayed zero, and no
  timing overlay was loaded. These measurements qualify actual HTTP completion
  reuse, but do **not** establish a q4 throughput improvement or meet either
  cold target in this run. Different acceptance prevents attributing the rate
  change solely to the projection kernel. The q4 cap remains an experiment;
  the normal default is unchanged. Binary SHA256:
  `e81b817eea2a870fa57f945faa3770afe37b24f6c8d76aec3da020730c0d3f60`.
  Evidence: `~/.cache/ds41-runs/paged-wmma/mtp-completion-q4/` (request JSON,
  corresponding metrics, build manifest and GDB log).
- **Shared verification sizing:** `b530f99` sizes the actual fused verifier
  without allocating model payload, using explicit external tensor roots and
  validated backend/adaptive/Engram/hash facts. The independent HIP fixture
  builds production and metadata graphs separately: all 15 q1–5 / ratio 1,2,128
  cases match node structure, operation parameters and actual arena size, with
  the mapped path asserted active. The 30-case CPU accounting oracle and
  missing-fact/unsupported-F16-raw guards pass. This covers the supported
  F32-raw/F16-compressed profile, not optional legacy F16-raw verification.
  Admission is unchanged: prefill, phase overlap, kernel-pool bounds and
  full simultaneous-owner accounting remain necessary. Prepared target and draft
  descriptors are now integrated below. The coherent `21204f3` build
  passed metadata/topology plus completion/wide/WMMA controls under GDB.
  Evidence: `~/.cache/ds41-runs/workspace-sizing/integrated-21204f3/`.
- **Fresh-process candidate component:** `5f62683` / `bc6a0f7` exercise real
  quantization, authentication, restart selection and fresh independent held-outs
  across executed processes. Authenticated bytes alone and insufficient samples
  leave the baseline unchanged; source mismatch/corruption fall back safely.
  The native fixture then publishes the same artifact ID through the real
  registry, advances owner version 0→1 and checks every resident payload byte.
  Queueing alone does not publish. It uses a synthetic zero-output incumbent
  (error near 1), not a zero-error reference. CPU acceptance and native
  publication pass; this is component qualification, not a full-model traffic
  restart. Evidence: `~/.cache/ds41-runs/candidate-restart/` and the integrated
  GDB batch above.
- **Draft and projection sizing:** `e8c9541` / `d704735` share the exact serving
  draft graph definition with a payload-free arena estimator. Twelve cases on
  CPU and twelve on HIP match independently built materialized graphs, actual
  arena bytes, metadata and staging requirements; invalid width/split/debug-tap
  profiles reject explicitly. `PinnedStage`'s 1 MiB minimum is included.
  The coherent main-tree batch also passed verification topology and exact
  completion/wide/WMMA engine controls under GDB. `a7911d7` similarly adds
  context-projection sizing: 18 CPU and 18 HIP shapes pass in the isolated
  fixture. Eight retained projection graph slots and one shared stage must be
  counted alongside the draft graph, not replaced with their maximum.
  These are arena slices, not a complete MTP or execution-bank bound.
  Evidence: `~/.cache/ds41-runs/workspace-sizing/draft-graph/` and
  `context-projection/`.
- **Prepared target descriptors:** `698a8a6` shares physical-loader metadata
  parsing, tensor binding and cache definitions with an authenticated header-only
  factory. The sparse artifact fixture covers provenance, required tensors,
  truncation and consumption by verifier sizing. The actual 40-layer prepared
  header/catalog probe passed in 22 ms without weight or GPU allocation.
  The factory is integrated, and both actual target (40 layers) and draft
  (3 layers) headers passed the coherent header/catalog-only probes. The sparse
  draft fixture now declares its actual single layer; loader validation was
  preserved. Admission remains unchanged. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/combined-2a7ba43/`
  (`official-header-results.json`, `draft-fixture-test.log`).
- **Scratch estimates connected to serving graph definitions:** `93220f7`
  and `c1253c2` query the exact verification, prefill, draft, projection and
  head graphs before their metadata retires. Unsupported estimates remain
  unusable; omitted phases are explicitly complete-zero. The coherent
  `87e2f6f` build passes ten affected CPU fixtures (0.42 s) and six HIP/GDB
  graph/lifecycle checks. The actual MTP header probe covers all 128 projection
  widths and reports 170,999,808 bytes of kernel scratch, separately from
  344,330,844 graph/host bytes. Evaluation memos retire between graphs;
  persistent MMB branches remain unsupported. Whole-prefill family coverage
  still has unresolved query cases, so admission is unchanged. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/scratch-consumers-integrated/` and
  `~/.cache/ds41-runs/mtp-graph-scratch/`.
- **Long-history top-k coverage:** `16b3a63` replaces the scratch query's
  artificial 65,536-column limit with checked integer indexing bounds. Actual
  verifier histories include the current row and reach 65,537/73,729 columns.
  Four such tiled-selection cases plus six existing CUB cases pass exact
  numerical and cold-pool checks; the largest new case uses 236,544 bytes
  against a 237,568-byte bound. All 14 official verifier metadata shapes now
  report complete scratch estimates. This changes sizing coverage, not the
  selection kernel or a measured TPS. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/long-history-topk/` and
  `~/.cache/ds41-runs/verifier-owner-inventory/official-topk-fixed.log`.
- **Cropped attention mask removed:** `d5dc66b` admits chronological cropped
  prefixes to the existing indexed analytic-causal kernel. It validates the
  retained floor and compressed frontier and leaves dense attention admission
  unchanged. All 18 small GPU cases (ratios 1/2/4, prior rows 0/64/128, F16/F32
  KV, sinks and fused RoPE) are bit-exact against the explicit-mask path.
  CPU bounds, engine lifecycle, completion and WMMA controls pass. The real
  header-only 64K schedule now reports **396,613,648 host bytes**, down from
  1,091,745,792; final-chunk staging is 81,936 bytes rather than 697,313,280.
  Native peak remains 8,582,646,112 bytes because another phase dominates.
  This removes the large pageable mask; it does not prove all remaining host
  staging is pinned or establish a new full-model TPS. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/scratch-cropped-integrated/`
  (`cropped-attention.log`, `official-header-gdb.log`, `results.json`).
- **Kernel scratch queries qualified on small operators:** `94f8fb7`,
  `ebc833c`, `20a9ebb` and `f523d20` derive checked pool requests from the
  same size helpers as execution. Unknown operators/branches remain explicitly
  incomplete. Real MXFP8 matrix-pack peak matches its 3,792,896-byte bound;
  six k2048 CUB selection cases produce exact outputs and remain within their
  independently rounded bounds. Querying metadata creates no pool payload.
  The coherent GDB batch also passed the attention and engine controls above.
  This is operator evidence, not complete model/phase coverage; graph sizing
  consumers and final pool-capacity admission remain in progress. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/scratch-cropped-integrated/`.
- **Concrete prefill owners:** `7a05e7f` shares physical chunk tensor/layout
  definitions with the owner planner. The actual 64K cold schedule (eight 8K
  chunks, 187 layer intervals) reports 8,582,646,112 native bytes,
  1,091,745,792 host bytes and 331,550,720 metadata bytes. These are conservative
  sums of retained owner-class maxima for that schedule, not a measured live
  peak or a universal envelope. Shared HC mirrors and active target/MTP owners
  are separate. The coherent build passed the CPU owner fixture, actual-header
  probe under GDB, HIP phase allocation oracle and lifecycle/completion controls.
  This initial schedule included 697,313,280 bytes of pageable attention inputs;
  the qualified cropped-path change above removes that large mask. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/prefill-owners-integrated/`.
- **Baseline-first startup policy:** `5972594` separates a required execution
  floor from preferred reproducible graph-cache capacity. It preserves complete
  baseline residency by shrinking cache surplus first, and otherwise keeps the
  existing safe partial-baseline fallback. Small-budget boundaries, invalid
  geometry and near-maximum integer arithmetic pass the CPU test. The current
  loader still treats its existing execution reserve as required; no smaller
  production floor is enabled until complete owner/scratch coverage is ready.
- **MTP retained-owner aggregate:** `f973f4e` enumerates the reachable normal
  fixed-window projection and head shapes using the shared serving builders.
  The real target/draft header probe reports **344,330,844 bytes** of named
  graph and host-vector payload owners with both CPU and HIP sizing rules;
  it allocates no checkpoint or graph payload. The coherent main build passed
  that HIP probe under GDB, the sparse CPU fixture, and engine lifecycle and
  completion controls. Immutable draft weights, per-slot windows/request scratch,
  backend pools and allocator/control overhead remain separate. This is an
  input to final planning, not a complete admission bound. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/mtp-working-integrated/`
  (`official-hip-gdb.log`, `results.json`).
- **Current CPU suite:** all 78 registered CPU tests pass in 2.93 seconds at
  `2d30799`. The first invocation found seven test executables not yet built;
  building those targets and rerunning the suite resolved all seven without
  source changes. This covers the current registered component suite; GPU and
  full-model qualification remain separate. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/combined-2a7ba43/cpu-all-2d30799.log`.
- **Integrated prefill and MTP head sizing:** main-tree `30792ef` passed all
  eight GDB checks in 15.88 seconds: head and prefill allocation oracles on CPU
  and HIP, plus engine lifecycle, completion reuse, wide verification and WMMA
  controls. These use small fixtures and no model weights. Head sizing covers
  retained chain/correction owners and transient hidden-to-logits graphs;
  prefill sizing covers the shared production attention, FFN, HC and Engram
  definitions. This proves the tested graph slices and engine controls, not a
  complete memory bound or a new throughput result. Retained phase owners,
  reachable shape coverage and backend scratch accounting must be aggregated
  before replacing the production execution allowance. Evidence:
  `~/.cache/ds41-runs/workspace-sizing/combined-2a7ba43/results.json`
  (source commit, binary hashes, exit status and duration for every case).
- **Shared test exclusion:** `de4c057` makes the Python launch/test helper
  default to `~/.cache/ds41-gpu.lock` across worktrees. The former default was
  checkout-local, although explicit benchmark/build commands already used the
  shared lock. A two-checkout CPU regression now proves mutual exclusion;
  explicit paths and the environment override remain supported.
- **Generated KV reuse:** `312ad2d` adds completion-prefix capture to the
  paged HTTP scheduler using the existing cache transaction and engine-owned
  snapshot machinery. Only the exact consumed prefix matching delivered token
  IDs is eligible; the pending token is excluded. Stop/truncation, replacement,
  cancellation, disconnected clients and image requests are conservatively
  excluded when unsafe. The bounded engine fixture passes exact restored KV,
  feature, position and next-token comparisons against cold q1 execution;
  baseline/wide/WMMA controls also passed (four GPU checks in 14.38 s under GDB).
  The focused CPU eligibility test passes. The full-model HTTP follow-up above
  confirms generated-prefix reuse. Component evidence:
  `~/.cache/ds41-runs/completion-kv-gpu-312ad2d/`.
- **HTTP completion lifecycle:** `75b3573` adds a model-free test through the
  actual HTTP server, scheduler and prefix-cache transaction. It verifies
  completion capture, pending-token exclusion, restoration on the next request,
  and no publication after unsafe stop or TCP disconnect. All existing lifecycle
  checks and the new cases passed in the ABI-coherent isolated executable under
  GDB. Evidence: `~/.cache/ds41-runs/completion-http-fixture/oracle-gdb.log`.
- **Short q4 concurrent HTTP screen:** both 1K requests and their continuations
  passed marker isolation and actual speculation. The cold screen was accepted;
  the continuation qualifier was **not accepted**, because telemetry did not
  witness two simultaneously decoding sequences. This does not qualify concurrent
  decode throughput or establish a serving error. Evidence: `pair-1k/` and
  `pair-1k-continued/` under the q4 full-model run directory. The server then
  drained and exited normally under GDB (exit 0).
- **Wider-width investigation:** three actual native-MXFP8 projection shapes
  with synthetic weights were measured under the same production TLS overrides
  and executor defaults. All 12 q2–5 results were bit-exact to q1. Combined
  per-layer burst time was q3 = 0.600 ms, q4 = 1.044 ms and q5 = 1.575 ms; production q5
  uses 4+1 columns. This does not support blindly raising the cap from 3.
  The earlier run without production TLS is preserved separately and is not
  serving-qualified. Evidence: `~/.cache/ds41-runs/projection-qwidth/`.
- **q4 projection scheduling:** `99c86bb` changes native-MXFP8 loop unrolling
  only for q4 on gfx1151. Under production executor overrides, the three-shape
  combined q4 burst fell from 1.044 to 0.630 ms (about 40%); q5, which uses 4+1
  columns, fell from 1.575 to 1.178 ms. All 12 q2–5 comparisons remain bit-exact
  to ordinary q1. Completion, wide, WMMA and mixed-FFN engine fixtures passed
  under GDB. This is an operator improvement, not a measured server TPS gain.
  The full-model follow-up above did not establish a server TPS improvement.
  Evidence: `~/.cache/ds41-runs/guarded-q4-gpu-99c86bb/`.
- **Accepted-prefix commit:** `c2e9a80` replaces rejected-prefix target
  replay with admitted per-prefix numerical state images. Tiny GPU tests caught
  two integration errors before any model run: binding before graph reset
  (`5ea7b39`) and keeping rejected observation effects. `e7dd64b` fixes the
  latter with per-prefix route/sample journal images captured inside the
  existing row-capture kernel. Partial commit restores the accepted image;
  zero acceptance/cancellation restores the original journal. No accepted FFN
  is rerun. Journal images use q1 cadence and record replacement semantics.
  The coherent native rebuild passed all eight selected GPU fixtures under
  GDB, including q2–5/every retained prefix, an independent ordinary-q1
  byte-exact journal oracle, the synthetic 64K ratios 2/128 boundary, exact
  baseline/wide/WMMA engine controls and session ownership. The synthetic 64K
  one-row partial commit measured 0.130 ms; this is a component result, not
  server throughput. Three focused CPU geometry/rollback/width checks passed.
  Evidence: `~/.cache/ds41-runs/prefix-commit-gpu-e7dd64b/`.
  The completed full-model qualification is recorded above.
- **Single-stream performance:** an older official-artifact build completed cold
  64K at **512.28 prefill TPS / 10.753 decode TPS**, with all 256 outputs.
- **Earlier paged performance:** production mapped WMMA with per-lane eligibility
  completed cold 64K/256 at **494.64 prefill / 8.312 decode TPS**. All outputs
  completed; both targets remain unmet. Earlier mapped scalar measured
  483.57 / 5.469, so WMMA improved full decode by about 52%.
- **Mapped WMMA qualification:** production-default operator tests passed all 32
  numerical cases. The rebuilt engine passed baseline, bulk, LRU, lifecycle,
  long-to-short transition and wide speculative-verification fixtures. A
  per-lane eligibility fix prevents another request's history length from
  changing a sequence's attention arithmetic; exact token/KV/feature/sample
  comparisons pass without relaxed tolerances.
- **Resolved lifecycle failure:** immediately after the single cold 64K/256
  run, a fresh 112-token/40-output request triggered HIP illegal memory access
  in paged graph execution. Thus synthetic transition tests do not qualify the
  actual model/Engram path. Evidence is in
  `~/.cache/ds41-runs/paged-wmma/server/` (`cold-64k-256.json`,
  `post-64k-short.json`, `server-gdb.log`, source and binary/library hashes).
  That process was stopped and its subsequent two-stream checks were skipped;
  the fixed-build qualification below supersedes this failure.
- **Lifecycle root cause and fix:** marker-gated per-operation synchronization
  isolated the current-build fault to raw-KV `GET_ROWS`, before its current-row
  `SET_ROWS`. The reserved placeholder index was unwritten and could retain an
  old compressed-history index when graph upload storage was reused. Commit
  `27506d1` initializes reserved raw/empty-compressed/indexer dummy entries on
  every upload, without clearing the full history again. The old behavior fails
  a poisoned-buffer regression; fixed CPU and actual GPU gather-before-overwrite
  tests pass, as does the mapped-to-legacy transition. The normal full-model
  rerun in `paged-wmma/initialized-gathers/` completed cold 64K/256 at
  **469.10 prefill / 8.239 decode TPS**, then the previously failing fresh
  112-token/40-output request completed at 12.207 decode TPS. Both the single-long reproduction and the two-long/continuation/fresh-short
  lifecycle now pass on the fixed build.
  Both throughput targets remain unmet on this build.
- **Full-resident MTP diagnostic:** `fb7d77c` (12 GiB execution-cache allowance,
  otherwise current product fixes) completed cold 65,536/256 at
  **518.41 prefill / 7.810 decode TPS**, acceptance 0.698. All baseline groups
  remained resident, with zero expert demand loads/waits and zero swap. The
  following fresh 112/40 request completed at 12.070 decode TPS. This clears
  the prefill target for this diagnostic profile, not the decode target or the
  complete goal. Cold verification averaged approximately 214 ms per burst
  plus 56 ms of rejected-prefix apply/replay; eliminating expert I/O exposed
  those compute costs. Evidence: `paged-wmma/mtp-cache-12g/`.
  A normal 128-output continuation reused 65,535 prefix tokens and measured
  **7.611 decode TPS**, acceptance 0.683. Its 265-token suffix took 28.745 s:
  continued suffix prefill still uses the token-wise gathered path. This is a
  separate latency limitation, not cold-prefill throughput.
- **Decode operator profile:** a bounded eight-output continued request at 64K
  captured source/output shapes and event timings. Separating its 137-token
  suffix prefill at the speculative-loop start leaves 232 ms of matrix
  multiplication, 149 ms of attention, 116 ms of adaptive expert FFN and
  27 ms of indexer scoring. This short sample accepted every proposal and is
  not representative of the normal rejection rate. Per-node synchronization
  perturbs dispatch; these are diagnostic component totals, not a throughput
  benchmark. The next substantial change targets accepted-prefix replay after
  rejection, with exact synthetic cache/state proofs before another model run.
  Evidence: `paged-wmma/mtp-cache-12g/profile-64k-8.{scope,phases}.json`;
  the normal continuation is `continued-64k-128.json`.
- **Concurrent AR and lifecycle:** the fixed build completed two cold
  65,550-token requests in 273.94 seconds, then both continuations in 7.26
  seconds. Each continuation reused 65,549 tokens and computed only a
  32-token suffix. Both runtime and private-marker isolation screens passed;
  two simultaneous decoders were observed on continuation. A subsequent fresh
  112-token/32-output request completed. Readiness remained healthy, active
  requests returned to zero, and process swap stayed zero. Early EOS in marker
  requests leaves fixed-length concurrent decode throughput unqualified.
  Evidence: `paged-wmma/initialized-gathers/pair-64k`,
  `pair-64k-continued`, `post-pair-short.json`, `post-lifecycle-metrics.json`.
- **MTP:** normal two-stream startup, short requests and continued MTP now
  pass after `658a2b3` stopped legacy defaults from enabling a kernel which
  paged validation correctly rejects. The 1K/32 smoke completed with 85%
  acceptance but only 23.74 prefill / 5.934 decode TPS. Its demand path loaded
  25.3 GB and waited 39.8 seconds, mainly during prefill. Both 1K marker
  requests and both continuations passed actual speculation, isolation and
  prefix-reuse checks; early EOS does not qualify fixed-length decode.
  The two-stream cold phase loaded about 114 GB cumulatively. No current
  64K MTP speed claim is made from this memory-thrashing setup.
- **Learning:** the fixed build completed a 32-request observed-input cohort
  plus one owner-publication probe. Expert 0/237 improved current held-out NMSE
  0.128595→0.115883 and older held-out NMSE 0.100342→0.084892; candidate
  `a7043033…` was persisted and selected by the live owner. Strict reuse of IDs
  from a different prior process remains inconclusive; remaining idle observation
  was operator-stopped and recorded separately, not counted as successful restart
  qualification.
  A second 32-request cohort in the distinct full-resident MTP process
  observed sampling but no numerical evaluation, candidate acceptance,
  publication or prior-artifact revalidation. The idle workers reported
  insufficient held-out cohort support. Observation was deliberately stopped
  after traffic, rather than waiting out the remaining idle deadline;
  `learning-operator-stop.json` explains the injected observer alarm. The
  qualifier's `request_timeout` label is not a server request timeout.
  All 32 requests completed; strict cold reuse remains inconclusive. Evidence:
  `paged-wmma/mtp-cache-12g/learning-cold-reuse.json`.
- **Rollback:** full-model HTTP rollback of expert 0/237 completed durably in
  1.02 seconds, restoring the recorded baseline target and advancing owner
  version 1→2. The drained server then shut down normally (GDB exit 0).
- **Pressure:** real delegated user-service tests observed moderate reserve-only
  and severe decisions, restored `memory.high=max`, and completed a post-restore
  request with baseline holes: 19 groups / 378 MB demand-loaded, 16 waits
  totaling 0.575 seconds, healthy output and zero swap. Aggregate holes did not
  increase, and extra optional retirement was not observed during idle pressure.
  Commit `eec4806` fixes the idle-owner guard that blocked reclamation with
  incomplete baseline coverage. A real GPU regression released optional
  physical charge 106,496→0 bytes using idle ticks only. Full-model pressure
  acceptance of this fix remains pending.
  Quiet recovery was not established in the bounded 20-second observation.
  On the full-resident 12 GiB MTP diagnostic, a new 10-second moderate
  constraint plus 45-second recovery observation preserved all baseline groups,
  with zero demand loads and zero swap. No optional versions were resident, so
  this run cannot demonstrate optional retirement. Quiet recovery remained
  false because the unconstrained sample was already reserve-only: approximately
  15.06 GB available versus 15.37 GB required unallocated reserve, including
  6.78 GB of promised workspace. This is not evidence of a stuck kernel limit;
  `memory.high` was restored to `max`. Evidence:
  `paged-wmma/mtp-cache-12g/pressure-moderate.json`.
  A subsequent five-second severe constraint, explicit post-restore request,
  and 45-second recovery observed baseline holes, 31 worker-loaded groups
  (617 MB), and 27 waits totaling 1.014 s. The request completed, health remained
  ready, quiet recovery was observed, and swap stayed zero. No optional versions
  were resident, so this still does not establish optional-before-baseline
  retirement ordering. The native server then drained and exited normally
  (unit result SUCCESS/0). Evidence: `pressure-severe.json` and
  `final-metrics.json` in the same run directory.
- **Current CPU qualification:** **63/63** registered CPU tests passed after
  the sizing integration in 6.57 s. The subsequently added exec-separated
  candidate restart test passed separately in 1.77 s; the registered HTTP
  lifecycle test passed in 1.31 s. The coherent `21204f3` native build passed
  all six selected GDB checks in 14.59 s, including independent topology,
  native restart publication and exact completion/wide/WMMA controls.
  CPU evidence: `~/.cache/ds41-runs/workspace-sizing/root-cpu-tests.log`;
  GDB logs, binary hashes and per-case durations: `integrated-21204f3/results.json`.
  The initial native build exposed the metadata fixture inheriting C++20;
  `21204f3` explicitly selects production C++17 and the resumed build passed.

The confidence width controller now periodically probes one wider supported
width (`21dd3d7`). Previously an early bad depth estimate could suppress that
width indefinitely because it never received new outcomes. A deterministic CPU
regression fails on the old implementation and passes on the fix, including
low/high acceptance, stale calibration and context-bucket isolation. With the
measured 173/212 ms q2/q3 costs and modeled 68% independent acceptance, utility
improved 3.44% and reached 99.18% of the expected best rate. This is policy
correctness evidence, not an isolated measurement of server speedup. The
accepted-prefix benchmark includes this policy change.

Single-slot adaptive MTP now uses one multirow expert FFN per layer instead of
one per proposed token (`72c08a5`). All 24 actual-dimension native/compact/mixed
operator cases were bit-identical to independent q1 evaluation, with correct
route counters and retained sample identities. Compact/mixed q3–5 operator
speedups were approximately 1.19–1.32×; this is not an end-to-end TPS claim.
A separate diagnostic branch (`fb7d77c`) reduces execution-cache capacity from
16 to 12 GiB with the same hard pool bounds and 8 GiB host reserve. Startup
admits full baseline plus MTP on this machine. Its older result was 518.41
prefill / 7.810 decode TPS, superseded by the accepted-prefix measurement above.
The smaller allowance is not a production default or a universal shape bound.

## Implemented system

The feature lifecycle has real-server evidence: `feature-engram/server/` passed
cold and continued two-stream behavioral screens, continuation with two actual
decoders, cancellation followed by a fresh request, and strict shutdown. All
7,680 baseline groups remained resident, with no demand waits or swap. Separate
real-model evidence establishes observed-input learning, one cold-process
same-ID reuse, committed cold rollback recovery, and optional-before-baseline
severe reclamation followed by recovery. The pressure receipt was not proven to
overlap the active request; that pressure run did not exercise demand waits.
These limits remain distinct from the successful exceptional demand-path tests.

The current shared Engram/attention/FFN arena and largest-physical-tier policy
retain producer-derived ownership bounds and the 8 GiB host guard. All 88 CPU
checks, focused GPU fixtures and authenticated metadata sizing have passed.
The current normal 64K run also passed resident coverage, continued/concurrent
serving, cancellation and strict shutdown as recorded above. Broader pressure and
adaptive-quality evidence remains separate from this throughput run.

| Area | Implemented and qualified behavior | Remaining qualification or scope |
| --- | --- | --- |
| Standalone serving | Official-checkpoint preparation, native execution and HTTP serving are owned here. Framing, streaming, worker exception handling and cancellation have component tests; real two-stream cold/continued behavior and strict shutdown passed. | Shared-arena cold/continued/concurrent/cancel/shutdown checks passed; broader throughput at concurrency remains separate. |
| Preparation and precision | Official BF16/FP8 values and scales are preserved in supported layouts. Compact baseline uses IQ2_XXS gate/up and Q2_K down; native FP4 upgrades preserve scales. Engram stays on NVMe with bounded asynchronous readers. | Broad whole-model quality remains unqualified; expert-local NMSE and narrow behavioral screens establish narrower results. |
| Adaptive experts | Background promotion and per-invocation leases protect selected versions. Severe-pressure missing groups demand-load rather than skip computation. Real optional-before-baseline reclamation and baseline recovery passed in separate evidence. | One combined pressure case has not established receipt overlap with active execution plus routed demand waits. |
| Memory ownership | Admitted pinned/native owners and Linux MemAvailable, PSI and ancestor cgroup signals drive bounded residency. Real demand/recovery passed without swap. Current producer sizing, borrowed-arena ownership and pinned Engram metadata passed focused checks. | Normal shared-arena 64K residency and full-server teardown passed; combined pressure/demand scope remains separate. |
| KV and prefix reuse | Serial and paged continuation retain compatible KV independently of expert versions. Two-stream 64K AR continuation and later two-decoder MTP prefix/behavior screens passed. | Current-build concurrent performance is not qualified; very long restored suffixes still use gathered prefill. |
| Cold prefill | Dependency-cone planning and bulk checkpoint/resume reduce redundant rows. The existing 4096/3072/2048 tiers now select the largest physical fit while preserving all fixed reservations. | Complete cold 64K prefill must reach 500 TPS under normal production policy. |
| MTP | Per-slot sessions, bounded bursts, private touched pages, accepted-prefix commit, fair scheduling and final-q1 handoff are implemented. Resident normal 64K cold/continued decode passed at 11.163/13.110 TPS. | Shared-arena 64K decode and residency passed; configured concurrency is separate from concurrent throughput. |
| Idle learning | Real activations improved separate current/older held-outs, persisted and published a candidate, and passed one cold-process same-ID revalidation/reuse. Bounded discovery resumes during idle without more traffic. | Long-run adaptation and whole-model quality remain unqualified. |
| Rollback | Durable asynchronous rollback, version checks and quarantine recovery are implemented. One actual committed cold recovery passed; interrupted-intent paths have component tests. | Interrupted-intent recovery has no corresponding full-model qualification. |

## Learning and rollback evidence

The newer `d0f303e` process **passed cold artifact reuse** in 180.37 seconds
using 32 cohort prompts plus one owner probe. Its PID/start-ticks were
1112700/19066177, distinct from the producing process 1106667/18859317.
Artifact `1e3448fb22822b1e22ba3e15ffbbb0a75208630a5727b85da30c9421075893ed`
was authenticated before startup qualification, freshly revalidated using new
current/older held-outs, queued, and observed as expert 0/237's current resident
compact ID at version 1. This proves one real cold reuse lifecycle, not broad
quality or long-run adaptation. Evidence:
`paged-attention-batch/integrated/learning-cold-reuse.json` and matching GDB log.

The same process then completed an explicit rollback of that ID to canonical.
The qualifier recorded native listener identity, durable committed selection and
quarantine journal, and the resident version advance. Evidence:
`paged-attention-batch/integrated/rollback-0-237.json`. The new read-only cold
rollback verifier requires actual source-bound discovery diagnostics from a
different process; those diagnostics are implemented and CPU-tested, but the
next native build/restart supplied that proof: `a29af4c` PID 1118563/start-ticks
19201014 passed the GET-only verifier in 97.24 seconds. Actual source-bound
candidate discovery excluded the committed quarantined ID and recorded canonical
compact selection at version 0; no second rollback was sent. Evidence:
`paged-attention-batch/cost-persistence/rollback-restart.json`. This proves one
committed cold rollback recovery; interrupted-intent paths retain component tests.

The official-artifact cohort persisted six refinements and published a compact
version using real activations and separate current/older held-outs. A later
request-retention-fixed run improved layer 1/expert 85 current NMSE from
0.103209396 to 0.0707809323 and older NMSE from 0.117676687 to 0.0912096689,
then persisted, revalidated and published it. Revalidation in the producing
process does **not** establish cold-process reuse.

Authenticated saved payloads pass native decode/bulk arithmetic against independent
CPU decode on synthetic activations. This proves codec/layout execution, not
whole-model quality. Subsequent candidates compare against the current compact
incumbent; stale evaluations lose the version check. Native FP4 overlays remain
independent of the learned compact fallback.

Rollback component tests cover real device-table restoration, preserved native
overlays, stale owner CAS, durable commit retry and uncertain-intent abort before
terminal failure. Restart selection requires authentication and fresh local
revalidation; full historical lineage is not retained across cold restarts.
The strict restart qualifier requires a different verified process identity and
matching resident artifact/generation advance. One actual cold reuse and one
committed cold rollback recovery passed as recorded above.

## Remaining work, in order

1. Preserve the now-qualified resident decode path (11.163 cold / 13.110
   continued TPS at actual 64K). Common-case expert demand waits must remain zero.
2. Improve complete cold prefill from 490.605 TPS to at least 500 TPS. The
   remaining measured wall-time gap is 2.510 seconds. Engram now shares the
   serial attention/FFN arena on the qualified path, and startup selects the
   largest physically fitting supported batch. Focused ownership and sizing
   checks and normal 64K residency/lifecycle qualification passed; prefill still
   misses the throughput target.
   The host margin and producer-derived bounds remain unchanged.
3. Continue representative operator checks before expensive model runs, then
   qualify the final implementation's actual 64K throughput and affected
   lifecycle paths. The profiling report is complete; shared-map work is parked.

Current post-profile changes and their focused qualification are recorded in
[Current qualification boundary](#current-qualification-boundary) above.

The feature-complete notification has been sent. Preserve the existing failed
behavioral screens and the successful cold-reuse, rollback, pressure/recovery,
concurrency and shutdown evidence. Repeat checks when changes affect their paths.
Benchmarks remain capped at ten minutes; use small synthetic fixtures to iterate.

## Historical evidence index

Paths are relative to `~/.cache/ds41-runs/` unless explicitly absolute.

| Evidence | Exact location |
| --- | --- |
| Qualified official single stream | `official-integrated/engram-bf16/{cold-64k.json,continued-64k.json,smoke-1k.json,build-evidence.json,process.json,server-gdb.log}` |
| Completed cold AR2 / failed continuation | `official-integrated/concurrent-admitted/peer-retirement-fixed/` |
| Passed current AR2 cold/continuation | `official-integrated/concurrent-admitted/bank-lru-fixed/{server.toml,server.log,process.json,build-evidence.json}` |
| 43-round bank stress / bulk-to-MTP | `integrated-native-bank-lru/{lru-all-boundaries.log,bulk-all-boundaries.log}` |
| Bounded finish / standard CPU55 | `integrated-native-bank-lru/{bounded-finish.log,public-cpu-check.log,post-ar2-cpu-check.log}` |
| Real draft lifecycle component | `integrated-native-bank-lru/draft-lifecycle.log` |
| Actual engine sampled profiles | `integrated-native-lifetime/{engine.log,sampled-root.log}` |
| Startup and forced peer retirement | `integrated-native-startup/{results.json,forced-stager.log,engine.log,cpu-tests.log}` |
| Official learning / native saved payloads | `official-integrated/learning/{cohort-0.json,final-metrics.json}`; `official-integrated/candidate-native/` |
| Request-aware learning cohort | `official-integrated/concurrent-retry/restart-learning.json` |
| Earlier actual serial MTP | `official-integrated/mtp-stream-metadata/{smoke-1k.json,cold-64k.json,continued-cancelled.json}` |
| Integrated rollback GPU | `/tmp/ds41-rollback-gpu-publication-gdb.log` |

See [concurrent-mtp.md](concurrent-mtp.md), [paged-prefill-cone.md](paged-prefill-cone.md),
[native-dense-dispatch-audit.md](native-dense-dispatch-audit.md) and
[expert-rollback-api.md](expert-rollback-api.md) for focused contracts and limits.
