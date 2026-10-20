# DS4.1 serving runtime: current state, consolidation and completion plan

Written 2026-10-20 for review. This document proposes work; it does not authorize or report new implementation or benchmarking. Runtime work remains paused. Only this document is being added.

## 1. Assessment

We have a fast Lucebox-derived execution path and useful adaptive-expert components, but **not a completed, clearly organized adaptive serving engine**. The main failure has been integration discipline: too many alternative paths and flags survived, component qualification advanced ahead of end-to-end qualification, and historical results became difficult to distinguish from current behavior.

The most consequential known regression is in staged prefill. An existing optimization that avoids unnecessary upper-layer FFN rows was not preserved. This is not a requirement of mixed precision, asynchronous expert upgrades or activation sampling. The execution plan regressed during restructuring.

The next effort should consolidate around the known-fast executor, preserve its work reductions, and deliver one understandable serving path. It should not begin another kernel or framework exploration. No schedule estimate should assume that the latest integrated source already meets the throughput targets.

## 2. Intended product and invariants

A manually launched HTTP server for DeepSeek-V4.1-Flash-1017 on this AMD machine, supporting a small number of concurrent streams, continued-request KV reuse and adaptive expert precision.

- Every routed expert has an executable resident representation during normal operation. Inference uses that representation immediately; optional higher-quality versions load asynchronously. An incomplete upgrade never blocks expert execution.
- All three expert projections publish as one immutable version at a safe owner boundary. In-flight work retains its original version until GPU completion. Model routing is not changed to prefer cached experts.
- Expert codecs may differ. Each codec converts at a documented common activation/output interface. KV has its own explicitly documented representation and is not recoded whenever an expert changes precision. Attention produces activations; it is those activations, not the KV cache itself, that cross the expert boundary.
- Follow official released numerical encodings where practical. Any change of encoding or arithmetic must have a stated hardware/performance justification and quality evidence. Storage labels such as “FP2” must not obscure the actual codec or activation arithmetic.
- Numerical resident buffers must not silently become swappable. Admission accounts for physical memory shared by CPU/GPU, dense weights, experts, KV, workspaces, staging, MTP and host reserve. Failed pinning must not silently fall back to pageable numerical storage.
- Moderate host pressure stops upgrades and releases optional resources before resident baseline coverage. Fully unloading a rare/cold expert is an explicit severe-pressure degraded mode, with its latency consequences exposed.
- Idle work samples actual expert inputs, evaluates quantized versions on independent data and may build replacements. A candidate's lower local error alone is not sufficient evidence of good model output.
- HTTP requests support cancellation, bounded admission/backpressure and continued KV state. Multi-stream scheduling must protect that state and avoid starvation.
- MTP is an eventual feature, with accepted-output throughput measured including draft and verification cost. Reserving its memory does not mean it is running.
- Performance gates: first **at least 10 strict decode tokens/s after a real uncached 64K prompt**, then **at least 500 prefill tokens/s**. The complete adaptive configuration must pass; historical baseline results cannot substitute.

“Good enough” output quality matters more than reproducing every generated token. Quality thresholds nevertheless need to be fixed before evaluating candidates, and reported against a named reference with clear limitations.

## 3. What is current, and where it lives

| Location | Role now | Treatment going forward |
| --- | --- | --- |
| `~/ds41-lucebox-serving`, branch `ds41-adaptive-serving`, HEAD `4cacc9e` | Current C++ serving integration, graph/expert kernels and adaptive components; latest coherent build completed | Authoritative implementation to consolidate. Do not replace it with a third engine |
| `~/ds41-adaptive-runtime`, branch `decode-first` | Control scripts, evidence, planning, plus an older Python/native reference engine | Keep control/evaluation tools; clearly retire the Python engine from the serving product |
| `~/ds41-lucebox-combined/adaptive/build-combined-693305c6c6` | Preserved executable/libraries for the measured fast combined configuration | Immutable performance reference, not the current complete server |
| `~/ds41-lucebox-decode` and `~/ds41-lucebox-ffn` | Other preserved baselines still referenced by the historical launcher | Keep reproducible until needed assets are migrated; do not advertise as competing current engines |
| `~/ds41-lucebox-paged-reuse`, commits `d2eff9f` / `8d9677f` | Unmerged completed-turn paged KV reuse | Review and integrate only after the main execution checkpoint; not a supported feature yet |
| `~/ds41-lucebox-causal-cone` | Unfinished planner/journal WIP | Inspect for reusable work; no completion claim and no reason to finish a separate generalized planner before restoring the existing optimization |
| `~/llm-lab/src/ds41-review/lucebox/.git` | Common Git repository underlying the native worktrees | Preserve: deleting old working directories does not make this disposable |
| `~/llm-lab/archives/home-cleanup-2026-10-20` | Verified archives of 66 removed superseded worktrees, with patches and manifest | Historical recovery only; old absolute evidence paths may now resolve inside these archives |

The public native `adaptive/README.md` still contains historical “first integration” descriptions. It is not an accurate standalone description of current support. Fixing this is part of consolidation.

### Performance evidence and its limits

| Configuration / evidence | Measured result | What this establishes |
| --- | --- | --- |
| Preserved combined engine `693305c`, two fresh-server runs, 65,553 uncached prompt tokens | Prefill **513.51 / 520.29 TPS**; strict decode **11.77 / 11.93 TPS**, 511 / 127 actual decode forwards | Hardware and an earlier executor can meet both speed targets. Uses compact experts with bounded native FP4 upgrades; no active MTP |
| Latest adaptive sampling campaign, 32 requests | Median decode **12.85 TPS**, minimum **9.79 TPS** | Short-context diagnostic only: 512-token context and overlapping CPU compilation. Does not qualify 64K performance |
| Latest integrated source `4cacc9e` | Build completed; **no full-model throughput measurement** | Neither speed target is established for this source |
| Python/native reference | Approximately **2.57–2.60 decode TPS** in the previously recorded warm configuration | A different implementation. Do not present it as the measured speed of the current C++ server |
| Preferred FFN adapter fixture, 8,192 rows, 384 experts, six routes | Canonical **286.799 ms**; preferred **287.551 ms**; preferred plus capture **287.060 ms** | No substantial adapter penalty in that synthetic case. Does not test total model work or full-server speed |

The two fast 64K runs sampled zero process swap. That is evidence for those runs, not proof of every current allocation's pinning or behavior under pressure. Engram remains NVMe-backed and may wait for reads; “no ordinary expert-demand I/O” is not “no inference I/O.”

### The staged-prefill regression

For the recorded 65,553-token prompt:

| FFN work | Preserved fast path | Current staged plan |
| --- | ---: | ---: |
| Layers 0–19 | 65,553 rows per layer | Same |
| Layer 20 | 8,209 FFN rows; earlier bands build required KV without FFN | 65,553 FFN rows |
| Layers 21–39 | Shrinking suffixes: 2,577 through 273 rows | 65,553 rows per layer |
| Total FFN token-rows | **1,346,344** | **2,622,120** |

The staged plan performs **1.9476× the FFN row work**. It does not call every decode FFN twice; this is lost prompt-work elimination. Wall time has not been measured for the integrated path and must not be inferred directly from this ratio.

Source anchors: the old suffix/KV-only schedule remains in `server/src/deepseek4/deepseek4_graph.cpp` around lines 13667–13854. The new `adaptive_prefill_stager.cpp` chooses chunks and executes `rows_` through successive layers without the equivalent suffix selection. Restore the existing conservative schedule, correct residual/HC row views, required KV production and journal positions; do not start with a more ambitious compaction algorithm.

## 4. Feature inventory

“Implemented” below means code and the stated evidence exist. It does not mean the feature is fully qualified in the complete server.

| Feature | Implemented / observed | Work still required |
| --- | --- | --- |
| Fast resident compact expert execution | Existing Lucebox-derived graph/kernels; earlier real 64K runs exceed 10 decode TPS | Preserve this path through consolidation; benchmark latest integrated source |
| Mixed expert precision and native hot upgrades | Resident compact fallbacks, native FP4 versions, atomic projection descriptors, version leases and ready-only selection; live short-context evidence | Integrated 64K and concurrent qualification; verify no ordinary expert-demand waits with upgrades enabled |
| Async expert loading | Background preparation and owner-boundary publication exist | Demonstrate slow/failed upgrade does not stall inference and that old versions retire safely |
| Frequency/recency policy | Usage tracking, ranking, upgrade/demotion machinery exist | Establish bounded foreground cost, useful locality and correct policy after continued/concurrent requests |
| Pinning and memory admission | Explicit numerical owners, pinned control arenas, event-held allocations, workspace accounting and small lifecycle tests | One readable physical-memory ledger; full-run lock/pressure/recovery observations; audit latest exact allocation paths |
| Severe-pressure expert eviction | Individual ownership/VMM/reclaim building blocks and policy tests exist; older fast build cannot release individual baseline experts | End-to-end native pressure transition, cold selection, drain/free, degraded behavior and recovery. Do not claim complete behavior |
| Engram on NVMe | Existing lookup path retained; reusable scratch and background staged reads implemented | Full-model staged integration and bounded I/O concurrency; make unavoidable waits visible |
| Activation sampling | Actual captures, bounded retention, request identities and train/heldout cohorts in live campaigns | Broader independent data without duplicate activations; verify cadence and overhead in the shipping path |
| Idle expert requantization | CPU worker, existing codecs, cancellation, artifact validation and publication gates implemented | A real learned replacement passing all gates, publishing, improving/retaining output quality, and surviving restart/rollback |
| Quantization quality | Fifteen teacher positions: 11 top-1 matches; mismatched gold tokens ranked 196, 19, 58 and 8 | Much broader fixed teacher-forced screen, log-probability/rank/error summaries and representative generation tasks |
| EXL3 alternative | One real expert experiment: 10.65% smaller saved artifact and 59.4% lower local error on four heldout rows from two requests | Not integrated. Defer kernel/codec integration until the main server is qualified |
| KV and continued requests | Existing serial generated-turn reuse tested; new paged in-place reuse has CPU/syntax evidence | Merge only with GPU continuation/state tests and real continued HTTP requests; no unrelated-request state leakage |
| Resumable prefill | Stager, cancellation/restart, version snapshots, journals and device handoff; small GPU fixture evidence | Restore skipped-work optimization; full-model Engram/state integration, fairness and 64K speed |
| HTTP token API | Existing Lucebox server infrastructure reused | Document exact supported routes/options and qualify streaming, cancellation, admission and 1/2/4 streams with adaptive execution |
| Sampling modes | Initial bounded profile deliberately admits text/GPU-argmax-compatible execution | Explicitly qualify stochastic sampling/penalties and their workspace, or clearly reject unsupported settings |
| MTP | Artifact, draft/verification components, transaction work and memory reservation exist | Complete mixed-version/KV integration, acceptance and rollback tests, actual speed/quality measurement; not enabled in current qualified profile |

The intended resident mix is not yet demonstrated as an arbitrary FP1/FP2/FP4 distribution. Existing codecs, packed bytes and arithmetic must be named exactly. FP1 is not a free memory-budget assumption: quality, kernel support and full-model acceptance are separate requirements.

The numerical reference above is the **official released checkpoint encoding**, not a fully reconstructed all-BF16 DS model. No measured full-model quality equivalence is established. The small EXL3 result is not evidence of better end-to-end inference.

## 5. Code review findings and disposition

The external review is `~/ds41-runtime-review.md`. It primarily reviews the **older Python/native reference engine**, so its findings must be mapped to the code we actually retain. Fixing all reference-engine issues would be another detour if that engine is being retired.

| Finding | Assessment | Action in consolidation |
| --- | --- | --- |
| Failed expert version can be reacquired | Confirmed in Python pool; trim also skips failed entries | If retained, prevent reuse immediately. Quarantine until GPU completion can be established; do not blindly free possibly in-flight memory. Audit native equivalent |
| Double release path after HIP free failure | Confirmed ownership flaw; actual double-free outcome depends on HIP error | Give each allocation one release owner and truthful accounting; inspect retained native owners for equivalent patterns |
| Maintenance exception kills scheduler | Confirmed Python behavior | Recover from nonfatal telemetry/background failures; surface fault/backoff. Fatal GPU/integrity failures must still stop or reject safely |
| Close paths leak remaining resources after an exception | Confirmed Python behavior | Ordered, idempotent teardown with collected errors and an outstanding-lease audit in the supported engine |
| Route accounting includes rejected rows | Confirmed counter ordering; “accepted” semantics ambiguous | Separate observed, stored, committed and dropped counts; make contracts explicit and test cap/abort/commit cases |
| Unbounded shard FD cache and serialized first opens | Valid design concern, not proof of current FD exhaustion | Bound retained descriptors in the source reader actually used; move expensive work out of global locks |
| Nonfinite GPU/CPU policy differs | Valid numerical-contract concern | Validate immutable weights at ingestion; define activation failure policy without adding an indiscriminate synchronizing scan per inference |
| 16-row tile validation mismatch | Stock HIP builder lacks this tile, but Python explicitly permits it only with an experimental external library | Remove experiment-only option from product config; accurately validate capabilities if that research interface is retained |
| CTest omits CPU-testable modules | Valid test discoverability issue | Supported runtime tests must be in the default CPU suite; reference tests may remain a separate optional suite |
| Global patches, duplicated config and flag proliferation | Valid structural problem | Remove the Python reference from production routing; consolidate native config and dispatch rather than adding another compatibility layer |

Some review findings need contract clarification rather than automatic behavioral changes. For example, a close timeout is not inherently a bug if the API explicitly reports a still-draining worker; cancellation racing with completion also needs defined semantics. Static inspection does not establish the frequency or performance cost of these cases.

## 6. Concrete cleanup deliverable

The cleanup is part of completing the product, not a cosmetic follow-up. A reviewer must be able to answer “what starts, what runs, what is supported?” from the README and a small number of source modules.

### One product path

- Use the native Lucebox-derived server as the sole serving implementation. Preserve its third-party provenance and licenses. Keep HTTP/scheduling, graph construction, kernels, expert storage and policy as explicit modules within that implementation.
- Keep the known-fast executor's reductions and operator dispatch. Adapt it for ownership and resumability without introducing a second algorithm where the first can be reused.
- Retire the Python reference engine from normal launch/build paths. Preserve it in Git history or a clearly separate optional reference-tools area if required for numerical comparison; no duplicate “current server.”
- Preserve the fast immutable binary and a small manifest as an external comparison artifact, not as an implicit fallback that can make current tests pass using old code.

### One configuration contract

Create a typed configuration validated once at startup, with a small documented set of options: model/artifact locations, context and concurrency limits, memory/host reserve, hot-tier allowance, sampling/API settings, and supported adaptive/idle/MTP features as each becomes qualified.

Every existing flag gets an explicit disposition: retained public option, automatic backend dispatch, test-only injection, or deleted historical experiment. Remove obsolete branches rather than merely hiding their flags. Kernel selection belongs in capability/shape dispatch; users should not need dozens of environment variables to reproduce a supported configuration. Unsupported combinations fail before model allocation with a clear reason.

During migration, the historical launcher can be translated once into the typed config. It must not become a permanent second configuration system. A reproducibility record should emit the resolved config and actual loaded source/binary/artifact identities.

### Readable source and resource ownership

Use explicit interfaces for expert representation, ready publication/version leases, pressure policy, sampling/idle work and execution. Keep the policy out of kernels, artifact parsing out of foreground dispatch and transport out of model arithmetic. Split the large mixed registry by those responsibilities after its interfaces/tests are fixed; avoid an unrelated broad rewrite.

Use one allocation owner per resource and one accounted lifecycle through completion/free. Document graph-capture and owner-thread boundaries. Do not use “pinned” as a substitute for explaining who owns memory, how much it costs or when it can be reclaimed.

Replace dense, compressed production code with consistent formatting and ordinary names. Add a formatter/check configuration limited initially to owned code; avoid churning inherited GGML/Lucebox source. Centralize checkpoint geometry validation, but keep this a DS4.1 engine rather than designing a general model framework.

### Files, builds and evidence

Target a conventional layout inside the native repository:

```text
server/src/deepseek4/       model/execution integration
server/src/deepseek4/...    small named expert, memory and maintenance modules
server/deps/.../ggml-cuda/  existing GPU operator implementation
config/                    supported example configuration
scripts/                   manual start, stop and qualification commands
tests/                    registered CPU, GPU and integration tests
bench/                     small operator harnesses and explicit full-run driver
docs/                     current architecture, operation and status
```

Reuse existing build conventions rather than moving inherited upstream directories for appearance.

Move local `build-*` trees outside tracked source into one predictable build root. Keep only a small number of named immutable baseline/qualification bundles with manifests. Consolidate control/evaluation scripts where practical; if the control repo remains, its README must say it is tooling/evidence, with an explicit pointer to the one engine repo.

Keep canonical compact result JSON, fixture inputs and concise summaries in source control. Large traces, logs, model-derived artifacts and historical notebooks live in a separate artifact directory with hashes and an index. Removing already-tracked records does not shrink Git history; history rewriting is unnecessary and outside this plan.

### Required documentation and usability result

- Root README: one manual launch, supported features and direct links to architecture/status.
- Short `STATUS.md`: exact current source/artifact, latest matching integrated results, unsupported features and next gate. Historical numbers explicitly separate.
- Architecture: request → KV/execution → expert snapshot → kernels; worker → ready queue → owner publication; pressure → reclamation. Include precision boundaries and memory ledger.
- One configuration reference and one test/benchmark guide. Chronological investigation logs are historical, not competing status documents.
- Preserve manual launch only; do not install autostart or background services.

Cleanup acceptance: a fresh reviewer can build and launch using one documented path; defaults select the current binary; no supported behavior depends on undocumented historical flags; CPU tests discover automatically; evidence identifies the executable actually tested.

## 7. Execution order and gates

### Phase A — establish the product boundary and freeze interfaces

Inventory active entry points, environment variables and ownership relationships. Identify the minimal native configuration needed for the requested features and label every other path as reference, deferred or obsolete. Freeze preserved fast artifacts and record how the current executable differs.

Write the small config/module contracts and register the fast CPU regression suite. Remove or disconnect clearly obsolete launch routes. Keep behavior-changing refactors separate from algorithm changes so regressions are attributable. No large cleanup commit that simultaneously changes precision, scheduling and resource policy.

**Exit:** one authoritative launch/build/status path and a bounded backlog mapped to named modules. Worktree creation is limited to active tasks and removed after integration, with unique changes preserved.

### Phase B — preserve the decode gate in the consolidated adaptive engine

Qualify resident fallback, ready-only upgrades and graph/version lifetime using small deterministic fixtures and synthetic resident 64K KV for kernel/state tests. Then run the current real server after an uncached 64K prompt, at least 128 outputs, with strict decode forwards counted separately from the prefill-derived first token.

Use a matched current profile only if the result misses 10 TPS or exposes unexplained waits. Attribute device work, host gaps, expert waits/bytes and worker interference before choosing fixes. Do not use the older 2.6-TPS profile as the diagnosis of this engine. Require zero ordinary expert-demand I/O and measure pinning/swap/host reserve alongside throughput.

**Exit:** the current adaptive source achieves at least 10 strict decode TPS at 64K, confirmed on a fresh process, with declared quality and memory limitations. The historical pass does not satisfy this gate automatically.

### Phase C — restore prefill efficiency and qualify staging

Port the existing conservative suffix/KV-only plan into the resumable execution model, preferably through one shared work planner rather than copied scheduling logic. The port includes residual/HC views, layer-dependent executed-row counts, journal position mapping and KV validity. Do not collect samples or report expert usage for skipped rows.

First compare small numerical/state fixtures with the old plan, including chunk boundaries and cancellation; separately compare long-prompt work counts without needing a full weight load. Expected row count for the preserved example is 1,346,344, not 2,622,120, unless a documented correctness requirement changes that count. Then test a real 64K uncached prefill with decode continuation.

**Exit:** at least 500 prefill TPS and continued decode at least 10 TPS in the current configuration, under the inference-test cap. If restoring the old shortcut reveals missing state needed for general serving, explicitly document that requirement and compare valid equivalent workloads; never skip state required for future tokens to satisfy a speed target.

CPU planning work for this phase may happen alongside Phase B, but do not divert GPU tuning away from a failing decode gate.

### Phase D — complete serving, pressure and adaptive quality

Integrate continued KV reuse and validate ordinary independent requests, continued turns, cancellation and 1/2/4 streams. Verify adaptive version changes do not invalidate KV ownership or silently discard usable history. Define and test what prefix reuse is valid across model/expert-version changes; bit-identical regeneration is not required, but state compatibility and quality must be explicit.

Exercise moderate/severe pressure and recovery with real allocations. Verify numerical locks, no ordinary-coverage loss, bounded optional memory, safe severe-pressure eviction and complete accounting after drain. Test load failure, publication failure, shutdown and background-worker exceptions.

Complete a real idle requantization cycle: independent sampled inputs → candidate → local and sequence checks → safe publication → old-version retirement → restart revalidation and rollback/rejection. Do not manufacture successful publication by weakening gates or treating repeated inputs as independent data.

**Exit:** the feature matrix contains real integrated evidence rather than component-only claims. Recheck single-stream performance after these merges; report aggregate throughput and per-stream latency separately for concurrency.

### Phase E — add MTP as an explicit extension

Integrate the available draft artifact with the same version/KV transaction model. Measure draft acceptance, verified/rejected tokens, rollback cost, accepted tokens per complete cycle, memory and output quality. Keep strict non-MTP decode as a comparison. Enable by default only if it is beneficial and passes state/quality/pressure gates.

This is part of the requested eventual runtime but is not needed to recover the already-demonstrated 10-TPS baseline. A fully reserved draft model must not quietly consume memory as though MTP were qualified.

## 8. Delegation and parallel execution

Use at most three implementation agents plus one integration owner, with one active worktree per task and shared contracts. The manager integrates, reviews scope and runs end-to-end qualification; it does not start a fourth speculative subsystem. No agents are being started by this document.

| Owner | Bounded deliverable | Can run alongside | Dependencies / merge gate |
| --- | --- | --- | --- |
| Integration owner | Config contract, authoritative launcher/status, current 64K qualification and final review | All bounded source/CPU work | Owns shared interfaces and integration order; verifies exact binary/source |
| Agent 1: execution | Restore existing prefill work planner; preserve decode dispatch; compare executed work/KV state | Agent 2/3 CPU work | Config and snapshot interfaces frozen first; no new codec or speculative kernel project |
| Agent 2: expert/memory lifecycle | Audit retained native owners, publication/retirement, ordinary fallback and pressure recovery | Agent 1 and API/tests | Owns registry/allocator changes; quality work consumes its interfaces instead of editing same internals |
| Agent 3, first assignment | Cleanup test discovery, read-only flag inventory, API/KV fake-backend tests and docs/launch migration | Agent 1/2 | Does not independently redesign config or scheduler; GPU KV integration after execution/state interface settles |
| Agent 3, later assignment | Complete real idle-quality cycle and candidate lifecycle | Agent 1/2 after publication interface stable | Reuse codecs and existing gates; EXL3 integration deferred; no gate relaxation to force acceptance |

MTP is a later reassignment after the base path qualifies, not another concurrent engine. Divide by files/interfaces; where ownership overlaps, merge prerequisites first instead of letting agents edit the same registry/header independently.

Every assignment specifies: source base, owned files, hypothesis, measurable deliverable, fast test, integration gate and stop condition. A task is not done because a binary compiled or an operator matched random data. Agents report blockers and evidence, not only activity or lines changed.

GPU/model-I/O jobs use the existing shared lock `~/llm-lab/run/suite.lock`. CPU-only fixtures can run in parallel; large compilation/calibration must not overlap timed whole-model measurements. Respect the 32-thread host budget across workers, not per concurrent agent. Inference benchmark runs are capped at **10 minutes**; tuning/build generation may take longer only when necessary and reported. Prefer synthetic operator/state tests before loading a full model, but never label them end-to-end TPS or model-quality evidence.

If a task's measured effect cannot plausibly address the current failing budget, stop and return the evidence. Do not spend hours chasing a 2% kernel gain while the execution plan performs nearly twice the work. If a dependency blocks useful progress, narrow or suspend that assignment rather than inventing unrelated work.

## 9. Shared validation and completion checklist

### Numerical and quality

Use fixed teacher-forced positions against the official released checkpoint where feasible; report sample count, top-1 agreement, gold-token rank distribution (including worst mismatches), top-k coverage and log-probability/loss changes. Include representative generation tasks and long-context retrieval/continuation checks. Teacher forcing isolates numerical differences from diverging sampled histories.

Evaluate candidate and incumbent on the same independent inputs. Include current and frozen older cohorts and sequence-level checks before deployment. Set quality thresholds before measurement; user tolerance for nonidentical generations is not permission to declare a small local screen sufficient. Keep reference execution/probe tools separate from production serving.

### Performance and memory

Record exact source/build/artifact/config, clocks and contention, uncached token count, strict decode forward count, wall times and memory observations. For a regression, use a current matching trace and a per-component time budget. Report hot-tier bytes, publications/demotions, expert-demand waits, Engram I/O, memory pressure, lock failures and swap separately. MTP gets its own accepted-output metric.

### Product completion

- One clean supported native serving path, documented config and discoverable regression tests.
- Current integrated 64K decode and prefill gates passed and freshly confirmed.
- Ordinary routed experts never wait for disk while fallback coverage exists.
- Actual async upgrade, cancellation/failure, pinned admission, pressure/recovery and safe shutdown demonstrated.
- KV retained and reused correctly for continued requests; concurrent requests isolated and fairly served.
- Real idle candidate evaluation/publication and rollback/restart behavior demonstrated without changing quality gates after the fact.
- MTP either implemented and qualified, or explicitly left as a named incomplete requirement; the project is not called fully complete while it is omitted.
- Current output quality characterized honestly against a named reference; no claim of full-model equivalence from a handful of positions.
- Obsolete experiments absent from normal build/launch/config paths; historical evidence remains recoverable without obscuring current code.

## 10. Evidence index and limits of this document

This document is based on source inspection and existing records, not fresh execution:

- [Pause checkpoint and exact implementation limits](STATUS_AT_PAUSE_2026-10-20.md)
- [Measured earlier 64K target results](DECODE_PREFILL_TARGET_RESULTS.md)
- [Historical decode-first execution contract](DECODE_FIRST_EXECUTION.md)
- [External static review](/home/llm-server/ds41-runtime-review.md)
- [Native requantization implementation notes](/home/llm-server/ds41-lucebox-serving/adaptive/EXPERT_REQUANTIZATION.md)
- [Native workspace profile scope](/home/llm-server/ds41-lucebox-serving/adaptive/QUALIFIED_WORKSPACE_PROFILE.md)
- [Removed-worktree archive and recovery instructions](/home/llm-server/llm-lab/archives/home-cleanup-2026-10-20/README.md)

Some historical documents describe intermediate stages and contradict later progress. Use the source/artifact scope on each claim; do not combine unrelated successes into a claim that the complete current runtime passed. The first implementation phase must replace that ambiguity with a small authoritative status and feature matrix.
