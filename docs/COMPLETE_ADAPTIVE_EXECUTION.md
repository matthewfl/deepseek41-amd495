# Complete adaptive serving execution

Active objective (2026-10-20): implement the accepted complete design, including
server-owned idle expert requantization and quality evaluation against the released
DeepSeek reference, while preserving >=500 prefill and >=10 decode tokens/s at64K.
The previously qualified speed result is a baseline, not completion of this goal.

The authoritative detailed requirements remain `ADAPTIVE_RUNTIME_PLAN.md`. The
following table tracks integration work and required evidence without narrowing
that scope. A component pass never substitutes for a serving integration pass.

| Requirement | Current evidence / work | Completion evidence still needed |
| --- | --- | --- |
| All experts runnable without demand IO in ordinary serving | Compact baseline + async official FP4 upgrades qualified in native engine | Retain invariant with generated/requantized sidecars and concurrent streams |
| Actual-activation samples, bounded/pinned, no foreground stalls | Earlier live campaigns exercised evaluation; latest7f803fe campaign offered2,473records/727drops but evaluated0 | Fix idle-worker starvation, broader expert coverage, reduced capture drops, committed-token MTP sampling and integrated physical admission |
| Idle evaluation against canonical official experts | First campaign36–44% local error reductions; latest seven experts46–73%, one live paired sequence rollback | Retain quality under workload shifts and full-sequence publication gates |
| Server-owned requantization | Native IQ2/Q2 quantizers generated source-bound sidecars in both campaigns; true idle owner pump passes smallGPUfixture | Live autonomous idle publication/confirmation after new pump, broader expert coverage and restart reuse |
| Versioned persistence and rollback | Atomic source-bound sidecars and corruption fixtures pass; native restart discovery pending | Source/calibration/codec hashes, atomic crash-safe sidecars, restart reuse, invalidation and rollback exercised |
| Dynamic expert memory and severe pressure | VMM group-backed baseline integrated; small real physical refund/reload fixtures pass | Demonstrated physical baseline reclamation, frequency/recency policy, explicit degraded recovery; no ordinary disk-only misses |
| Fixed KV storage and continued requests | Actual7f803fe HTTP test:7semantic checks and4generated-turn cache hits, including A/B session switches and a native expert publication | Retain bounded non-swappable cache/reuse under concurrent streams, pressure and64K context |
| Native MTP speculation | Native-value7.913GiB artifact executed realHTTPrequests; sequential verifier functional, short strictdecode10.43/7.21TPS; committedsamplingGPUcomponent passes | Integrated committedsampling,64Krollback admission/performance and speed-worthy batching; actualone-layer32-head64Koracles pass but fullmodel batch unqualified |
| Standard HTTP serving and cancellation | Lucebox HTTP exists; fast path single-owner | Required endpoints/options, readiness/metrics, bounded queues/output, 1/2/4-stream fairness and resource tests |
| Full-sequence fidelity | Fresh7988657 cold15-position baseline passed with ticketed pool/private attribution,11/15top1; earlier paired assessment/rollback complete; practicalnative10/12 and official10/12,11/12 JSONanswersagree | Current-run candidate assessment, positive confirmation, workload-shift evaluation, independent postrollback numericalcheck |
| Precision fidelity | Native reference preserves official encodings; fast engine changes several paths | Inventory complete; isolated rawFP8/compressedFP4 CPUoracles and boundarysourcefixtures pass; GPU/emittedrow/livequality stillrequired beforeenablement |
| Performance | Two fresh65553-token runs:513.51–520.29prefill /11.77–11.93decode | Requalify integrated design with sampling enabled, maintenance interrupted by foreground and bounded cache/memory |

## Current integration work

Both7f803fe and7988657 campaigns are terminal. The latter's cold15-row baseline
passed;40requests generated3,840tokens at12.8625median strict short-context
decodeTPS. The fixed worker completed8idle evaluations/0errors, but all8banks
retained only1sample, insufficient for calibration or candidate decisions.
The server exited normally and GPU is released. Investigate capture/cohort
provenance before another long run. See`NATIVE_IDLE_WORKSPACE_LIVE_RESULTS.md`
and`records/native-idle-workspace-7988657-execution.json`.
The merged mandatory bank and two-layer resumable-prefill proofs are described
in `WORKSPACE_STAGER_INTEGRATION_STATUS.md`. Serving582d4f0 additionally closes
stager/prepaid allocation when previously declared coverage is withdrawn; root
reran its CPU accounting tests successfully. Native pool/graph/host callbacks
and the idle-worker regression repair passed component tests and are integrated
in this live build; full allocation coverage and live worker progress remain
unqualified. Newer pinned-bookkeeping/capture hooks are source-only additions
after the preserved build. Default-off
concurrent serving still needs complete bulk-prefill integration and actual
HTTP qualification. Previous64K performance must not be attributed to this
integration state.

## Parallel ownership

- Idle worker and existing EXL3 quantizer evaluation: `~/ds41-lucebox-exl3-calibration`.
- Shared physical workspace accounting: `~/ds41-lucebox-workspace-wiring`.
- Resumable bulk prefill and concurrent decode: `~/ds41-lucebox-adaptive-prefill`.
- Root integration, request lifecycle, cache and sequence quality: `~/ds41-lucebox-serving`
  plus this control/evidence repository.

Worktrees have distinct source manifests; the compiled fast baseline remains
immutable. GPU work shares `/home/llm-server/llm-lab/run/suite.lock`.
CPU/source work proceeds in parallel. Test relevant small operators first; full
requests remain bounded at600seconds. No automatic service startup.

## Reference interpretation

“Unquantized DeepSeek” means no **additional** quantization relative to the official
released checkpoint: official FP4 experts, FP8 components and BF16/F32 tensors are
already mixed precision. Do not imply an unavailable all-BF16 trained checkpoint
was used. The fresh reference exporter uses the official-encoding Python target
and records its revision and source identity; independent original-operator tests
and known remaining model-semantic differences must accompany that label.
Saved top256 teacher probabilities support limited coarsened comparisons, not
unreported full-vocabulary KL. Fresh full-logit references avoid that limitation.

Generated sequences need not be bitwise reproducible. Quality gates assess held-out
local errors, full-network distributions and practical answers. Expert-version
changes do not invalidate session KV by themselves. Exact kernel comparisons are
address/lifetime/arithmetic debugging tools, not a requirement to freeze precision.

## Historical checkpoints

The sections below retain the sequence of earlier findings. Later evidence and
the current integration table above supersede their pending/running statements.

### Draft preparation checkpoint

The released `mtp.*` namespace is the official DSpark draft architecture, already
supported structurally by the native loader; DSpark is not a different speculative
model here. A new value-preserving draft artifact has been generated: FP4 experts
are bit-exactly repacked to MXFP4, source BF16/F32 controls are retained, and FP8 dense
values are expanded exactly to BF16 with a representability check. This expansion
adds memory:79tensor allocations total7.913GiB, so the old7.4GiB unexecuted reserve
must be updated beforeloading. It has NOTbeen loaded or executed. See
`records/adaptive-native-mtp-artifact.json`. Converter tests cover BF16 exactness,
existing GGML MXFP4 decoding and atomic no-overwrite/interruption publication.

## Current integration boundary

The native serving tree includes canonical-source quantization, activation-content
deduplication and the callback-based incumbent reader. A direct CPU read of a HIP
VMM pointer was disproven by a tiny GDB probe; canonical incumbent bytes must be
read through a validated source FD into the admitted pinned arena. This is idle
background IO, never an ordinary inference expert miss. Actual server wiring is
still being completed; no live end-to-end adaptation success is claimed.

Serving commit `e52b0b4` records integrated CPU codec/candidate/arena qualification
and the budgeted pinned snapshot helper. The helper measures exact declared
tensor storage, borrows a page-rounded workspace loan and retains that loan until
after physical munlock/unmap. A real buffer blocks workspace reacquisition. The
backend has not yet installed this allocator or released verified workspace
credit, so this does not establish bounded production prefix caching.

The previously reported 513–520 prefill /11.8–11.9 decode results belong to the
preserved baseline. Sampling, VMM baseline ownership, learned preferred weights,
actual MTP execution and the integrated lifecycle still require a fresh full build
and serving qualification. Do not transfer those measurements to the new source.

## First live native adaptation evidence

See `NATIVE_ADAPTATION_FIRST_LIVE_RESULTS.md`:44 successful HTTP requests,
two locally improved sampled experts persisted and published, bounded pinned
capacity respected, same-process artifact reuse and clean server shutdown.
This supersedes the earlier statement that no live cycle has run. Full-sequence
quality, process-restart reuse and integrated64K performance remain unqualified.

## Incremental quality and MTP integration (2026-10-20)

The actual incremental baseline is recorded in NATIVE_INCREMENTAL_SEQUENCE_BASELINE.md: four seed prefills and twelve q1 continuations, normal exit and minimum28.685GiB available. The full-sequence owner monitor is now linked into the server, and thread-safe HTTP metrics expose reference-baseline readiness, pending update ID, confirmations and rollbacks. The small registry gate/rollback GPU fixture and real shared-HC CPU/GPU mirror lifetime fixture passed. Those component tests do not establish a live sequence-quality verdict.

The worker memory review found legacy160MiB seed graph metadata and retained thread-local graph arenas outside its original64MiB allowance. The diagnostic now separately admits512MiB and isolates private metadata. Five live attempts exposed a teacher allocator failure, stale graph/vector charges, and then intentionally oversized retained graph metadata. Lifetime fixes and seed scratch retirement progressed further but did not complete the512MiB sentinel. Source review identified48MiB per cached q1 attention graph (up to40layers); actual metadata-use measurement and right-sizing are the next action. All attempts used a512-token diagnostic context and a16GiB available-memory guard; no live server remains from these runs. This is not a64K qualification. See NATIVE_QUALITY_FIRST_STARTUP_FAILURE.md. Backend scratch/executable allocation coverage remains incomplete.

Native MTP now owns pinned journal and short rollback storage within its8GiB promise. Larger rollback requires an actual GPU-pool-free receipt against a256MiB subset of the already admitted inference workspace. Strong owner freezing and exact sequential verification are integrated. The first native-value MTP HTTP campaign completed: short requests measured10.43 and7.21 strict decodeTPS, establishing functionality but no speed advantage (NATIVE_MTP_FIRST_LIVE_RESULTS.md). Committed-token journal transactions subsequently passed an actual GPU component test; samples during a full-model MTP request and long-context rollback remain unqualified. Actual one-layer batched-verification state tests are in progress; production batch admission remains closed.

## Right-sized graph metadata and practical task screen

Native32b188f integrates cached attention/FFN metadata sizing (1,655,472B each instead of48/16MiB), quality-only combined host/device attention LRU, and retirement of private decode graphs before each new sentinel seed. Actual one-layer GPU outputs/HC/cache/rollback remained exact;16synthetic64K graph-build cases used at most117,936B attention metadata. The real GGML CPU transition fixture shows next-seed workspace fits after retirement, without touching foreground TLS or persistent cache state. The native32b188f live16-position baseline subsequently passed within512MiB; paired adaptation assessment and rollback also completed. See NATIVE_QUALITY_FIRST_LIVE_BASELINE.md and NATIVE_ADAPTATION_PAIRED_LIVE_RESULTS.md. Fresh0263827 testing uses the corrected15-position teacher, startup anchor, true idle publication pump and four pinned session slots; its result remains pending.

quality/practical provides12small generated-answer tasks with structural/semantic answer checks, independent saved-reference scoring, raw responses and source-bound dataset/evaluator identity. Its CPU checks pass; no model answers have yet been scored with it. This complements the16-position distribution sentinel and does not impose100% token agreement or establish broad model capability.

## First live paired verdict

NATIVE_ADAPTATION_PAIRED_LIVE_RESULTS.md records seven locally accepted proposals, one persisted whole-sequence paired assessment and one completed owner rollback under unchanged zero-tolerance per-case policy. MeanKL/NLL improved but TV and two per-caseKL scores regressed. Short-context median strictdecode12.776TPS; no64Kclaim. Autonomous quiet-server retirement/publication still needs the owner idle pump identified in this live test; source/smallGPUqualification is in progress. The original teacher post-EOS caveat remains explicit.

## Integration checkpoint after native7f803fe

- Native102f248 adds ordinary-chat generated-turn retention behind the explicit agent-turn option; actual HTTP function/continuation helpers pass4 selected CPU tests. The earlier0263827 live run proved only ancestor-prefix reuse. The current7f803fe run uses16slots/128MiB and the stronger generated-answer gate; result pending.
- Native76b15d1/029a22c integrates default-off gathered adaptive1/2/4-stream execution and whole-cohort foreground exclusion. Actual one-layer GPU states/logits and per-request journal/abort/reuse proofs pass; source review caught and fixed missing production activity ownership. Full-model HTTP and performance are NOT qualified. One-row prefill is an intermediate correctness path; it does not satisfy500TPS. A resumable qualified layer-major bulk path is in development.
- Backend physical-pool provenance and preallocation cap are integrated. Nineteen real-shape synthetic cases pass in one cold process, but cannot reproduce the observed>512MiB full-model delta. No quota was relaxed. A shared mandatory-workspace phase bank remains incomplete.
- Bounded opt-in idle activation export and strict request/content-disjoint loader are integrated. Open upstream EXL3 builds onROCm and a tinyK2 mechanics check passes. Real calibrated expert comparison remains pending; stock encoder scratch exceeds the current live64MiB allowance. No SAGE reproduction is claimed.
- Source/hash-bound current execution: records/native-cold-export-7f803fe-execution.json. Current diagnostic uses the monolithic noMTP profile,15-position teacher, unchanged512MiB quality cap, explicit session quota and l0/e29 sample export. It is not an integrated64K500/10 result.

The7f803fe run is now terminal: stronger generated-answer HTTPreuse passed7semantic/4cachechecks, but coldqualityfailed675.44MB (644.15MiB) cached backendpool attribution and40requests+60quiet produced0idle evaluations/exports. Actualsampleoffers2473 do not establish adaptiveworker progress. Phasebank attachment and idle-pump/worker starvation regression are current blockers being actively implemented, not completion claims. See NATIVE_GENERATED_TURN_LIVE_RESULTS.md.

## DeepInfer source review — 2026-10-20

Reviewed upstream [DeepInfer](https://github.com/deepseek-ai/DeepInfer) at commit `774ce244b87cc0eb8d4b94ab9f5de2ab22049f01`, cloned read-only for review at `/home/llm-server/llm-lab/src/DeepInfer-review`. This was source inspection, with no installation, model execution, or new performance measurement. Its published hardware targets are SM100 and Ascend950; there is no supported gfx1151 backend in this release. It is an Apache-2.0 reference worth selectively adapting, rather than an immediate replacement for our engine. Published multi-GPU throughput is not a single-APU forecast. The release also explicitly excludes a complete serving KV-cache system.

### Priorities and applicability

| Priority | Technique and upstream source | Application to our engine and required evidence |
| --- | --- | --- |
| High: correctness/reference first | Native checkpoint loading: `deepinfer/hugging_face/{config,weights}.py`, especially `_load_expert_params` | Official expert bytes are packed E2M1 FP4 with E8M0 scales. The loader joins gate/up projections and copies/reorders scales without requantizing. Compare our loader and expert test oracle against these exact layouts. An int8 storage tensor here holds two FP4 values; it does **not** imply integer Q8 arithmetic. Ordinary FP8, BF16, and expert FP4 must remain distinguished. |
| High: potentially large prefill work reduction | YoCo consumer compaction: `model_executor/models/v4_modules/yoco.py`; guards in `worker/model_runner.py` | After the producer/consumer boundary, compact retained query rows and HC state while preserving shared producer KV. The retained suffix must cover SWA plus speculative backtracking. Our monolithic graph already has a causal suffix path (`deepseek4_graph.cpp`, `required_suffix_rows`); this is an equivalence/gap audit, not a newly discovered optimization absent from our code. Determine whether shared-hidden/KV semantics permit a tighter suffix than our layer-dependent causal cone. Preserve absolute positions, compressed KV, top-k state and cache invalidation. Do not hardcode the example 140 rows across configurations. Compare logits/cache state against untruncated execution, continued requests and speculative rollback before timing. Audit requested from decode agent. |
| High after functional MTP | Confidence-budgeted verification: `layers/tilelang_ops/schedule_mtp_varlen.py`, `worker/worker.py`, sampler | Give every sequence a base query, then allocate extra verification queries by cumulative draft confidence. This supplies concrete scheduling logic and a PyTorch reference, rather than guessing a fixed draft length. Port the algorithm first, retaining ordinary target verification and rollback; confidence predicts useful work, it must not bypass verification. Measure accepted tokens per target pass and total draft+verify+sampling latency for 1/2/4 streams. Quantized adaptive experts may change acceptance and confidence calibration. No speedup claim until measured. |
| Medium: profile-led fusion | `models/v4_modules/{hc,hc_lazy,mlp}.py` | Carry lazy HC post state into the next pre operation; fuse normalization/casting where supported; grouped expert GEMMs surround fused SwiGLU+activation conversion. Compare against our existing fused HC and FFN paths before implementing duplicates. Target eliminated full-sized intermediates and launch/synchronization gaps. Reuse available AMD kernels where appropriate; NVIDIA DeepGEMM calls themselves are not portable kernels for our APU. |
| Medium: serving overhead | Deferred postprocessing in `worker/worker.py` | Overlap previous-step CPU bookkeeping with current GPU execution. Profile our owner loop and synchronizations first. Preserve request/version leases, cancellation and memory-pressure exclusion; asynchronous operation is not evidence of safety or fairness by itself. |

### Important limits

DeepInfer's Engram implementation (`models/v4_modules/engram.py`) uses distributed resident shards and DeepEP buffers, including FP8/BF16 table handling. It is not an implementation of our required NVMe lookup policy or asynchronous mixed-precision expert cache. Its expert placement/load balancing is likewise not a solution for keeping a runnable compact copy of every expert under host pressure. We must retain our pinned ownership, async upgrades, pressure handling, idle calibration and quality gates.

The most immediately reusable material is the official model semantics, loading contracts, scheduling reference and test structure. Large GEMM/attention kernels require a backend-specific feasibility check; TileLang syntax alone does not establish gfx1151 compatibility. No throughput gain, full engine port, or replacement of our serving API is claimed by this review.
