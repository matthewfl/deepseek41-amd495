# DeepSeek V4.1 adaptive expert runtime plan

> Current execution requirements are in [DECODE_FIRST_EXECUTION.md](DECODE_FIRST_EXECUTION.md):
> first achieve10decodeTPS, then500prefillTPS. Normal inference requires a pinned,
> runnable resident tier for every expert; preferred tiers load asynchronously.
> Disk-only experts are permitted only as an explicit severe-host-pressure mode.
> The earlier exact-FP4 demand-streaming experiments are diagnostic, not the
> intended common serving path.

Build a runtime for the AMD 495 with 192 GB RAM that preserves the official DeepSeek V4.1 Flash 1017 encodings, keeps Engram tables on NVMe, uses the native MTP draft, and assigns the remaining memory to a reclaimable expert cache. The eventual serving mode is live mixed precision: keep executing a resident lower-precision expert while a higher-precision version loads asynchronously, then switch safely within the same running sequence. The server also owns sampling, expert quality monitoring, quantization and idle-time refinement, and exposes a standard OpenAI-compatible HTTP token-serving API. Establish exact FP4 streaming as the correctness baseline, then implement this adaptive behavior. Optimize quality relative to the released checkpoint subject to memory and latency constraints.

The first decision is whether measured expert locality makes this practical. A small number of streams does not guarantee a small expert working set. Collect routing traces and replay candidate cache policies before implementing a complete serving engine or committing to another quantization.

## Precision policy

The reference is the official released 1017 model, already mixed precision, including FP4 routed experts. “Exact” below means no additional weight quantization relative to that release; it still requires validation of arithmetic, caches and model semantics. It does not mean matching an unavailable FP16 version of the trained model.

| Component | Default storage and execution policy |
| --- | --- |
| Routed experts | Preserve official packed FP4 bytes on disk; normal serving always uses a resident executable tier while better tiers load asynchronously. Exact demand-streaming is a separate diagnostic mode |
| Attention and shared experts | Preserve official FP8 plus scales; decode tiles into BF16 for matrix instructions where needed |
| Embeddings, output head, BF16 projections | Preserve BF16 |
| Routers, normalization, HC parameters | Preserve the official per-tensor BF16 or F32 representation; distinguish parameter storage from reduction accumulation |
| Engram tables | Preserve official FP8 and scales on NVMe; fetch bounded row batches and apply the reference decoding/rounding semantics |
| MTP draft | Reserve approximately 7.4 GiB for the native mixed-precision draft; preserve its official encodings as well |
| Accumulators and reductions | Keep F32 where required for accuracy; investigate output storage and fusion separately |
| KV and HC activations | Choose explicitly from reference semantics and measured quality; do not inherit all-F32 storage accidentally or silently downcast |

The quick dense GEMM benchmark found comparable BF16 and FP16 speeds, with BF16 about 3–5% faster at the tested Engram dimensions. It provides no reason to replace BF16 weights with FP16. A future exception needs a matched kernel benchmark, an explanation of any range/rounding change, and quality validation. The same rule applies to FP8 versus integer Q8.

Preserving FP8/FP4 storage does not require direct FP8/FP4 arithmetic instructions. Decode packed tiles and apply scales inside a BF16 matrix kernel, or use bounded BF16 staging if that is faster. Compare both against the official reference operator. Avoid expanding whole expert collections to BF16 in RAM. Do not reinterpret FP4 bytes as integer INT4, or assume the Lucebox FP2 codebook matches official FP4.

## Attention state and expert activation interfaces

KV cache precision is independent of expert weight precision. Attention reads cached keys/values and produces a hidden-state contribution; residual/HC mixing and normalization then produce the activation vector routed to the experts. Experts never directly consume the attention KV cache. Changing an expert from FP4 to FP2 does not require changing or recasting stored KV entries.

Use a common BF16 activation interface for expert dispatch where the reference permits it, with explicit F32 operations retained where needed. Each expert implementation accepts that interface, decodes its own packed weights/scales into the kernel's compute representation, and returns the agreed output representation for routing-weighted combination. BF16 activations can multiply decoded FP4, FP2 or other weights; the activation width need not match the stored weight bit width. Prefer fused tile decoding; any required activation casts or bounded weight staging belong inside the operator and its measured cost.

The official FP4 and FP8 linear operators internally quantize activations into per32 FP8 blocks with E8M0 scales. Preserve this step in the native baseline even with a BF16 external interface; direct BF16 multiplication is a separate arithmetic experiment. The official expert applies its routing weight before the down projection activation quantizer, so moving that multiply also needs validation. The implementation records these details in `~/ds41-adaptive-runtime/docs/NATIVE_OPERATOR_CONTRACT.md`.

For illustration, attention consumes its cache, produces a BF16 hidden vector, and the router can select one FP4 expert and one FP2 expert. Both receive the same BF16 vector. Their kernels interpret different weight formats, accumulate as specified, and return compatible output tensors. The shared KV cache remains untouched by that choice.

The official reference generator sets PyTorch's default dtype to BF16, and its window/compressed KV buffers are ordinary tensors allocated under that default. The FP4 expert configuration is not an FP4 KV-cache configuration. Verify the full cache write/rounding/attention path in the native-precision baseline before introducing any KV quantization. A later FP8/FP4 KV experiment is a separate accuracy/performance policy, with its own scale metadata and attention-kernel validation, not an automatic consequence of expert quantization. Different attention cache roles may need different representations; keep each role stable and independent of expert residency/tier changes.

## Known sizes and memory budget

Measured from the official safetensors headers and current GGUF:

- 40 main-model MoE layers, each with 384 routed experts and one shared expert.
- Six routed experts selected per token per layer; 15,360 independent routed experts in total.
- Every routed expert has gate/up matrices of 2304 by 5120 and a down matrix of 5120 by 2304: 35,389,440 weights.
- One official FP4 expert, including scales: 17.9297 MiB. One current Lucebox FP2S expert: 10.5469 MiB.
- All routed experts: 268.95 GiB official FP4, versus 158.20 GiB current FP2S.
- Official non-Engram, non-routed main-model parameters: approximately 9.17 GiB.
- Engram tables: 188.83 GiB on NVMe. They are not included in resident expert capacity.
- Official MTP payload: approximately 7.39 GiB, plus its runtime caches and workspace. The earlier 4.6 GiB draft uses additional quantization and is not the proposed default.
- Linux reports approximately 187.88 GiB usable physical RAM. The 160 GiB native GPU allocation limit is a placement constraint within the same physical memory, not extra memory.

Use two budgets: physical RAM and GPU-accessible placement/allocation limits. Account for pinned and native allocations, pageable buffers, driver overhead, staging, and file-cache effects without double-counting shared physical pages. Establish how HIP allocations are charged before relying solely on cgroup memory statistics.

An illustrative starting envelope, to be replaced by measured peaks:

| Reservation | GiB |
| --- | ---: |
| OS and other applications | 12.0 |
| Official main-model dense parameters | 9.17 |
| Native MTP weights | 7.4 |
| Target and draft KV, residuals, graph pools and compute workspace | 20.0 |
| Engram and expert IO staging, calibration samples and allocator margin | 2.0 |
| Remaining expert cache | about 137.3 |

The 20 GiB runtime reservation is an assumption for initial planning, not a measured multi-stream maximum. Reserve workspace before admitting a prefill or stream; reduce expert capacity as context/concurrency grows. The cache is the remainder after these requirements, not the whole machine after subtracting only MTP.

At this envelope approximately 7,840 of the 15,360 experts fit in official FP4, about half by count. All current FP2 experts already need 158.20 GiB, so keeping every cold expert in FP2 and adding FP4 upgrades cannot fit this envelope. Normal serving therefore needs a smaller resident base or mixed per-expert codecs and explicit runtime reservations. Disk-only experts are not an ordinary capacity policy; fully unloading an expert requires severe host pressure and frequency/recency selection. “FP1” would need a defined quantizer/codebook, scales, kernels and quality evidence; it is not an existing one-bit version of the official format.

## Runtime foundation

Use the current Lucebox fork as the preserved performance reference and initial integration host. Develop expert storage, caching and policy as a separate C++ library with component tests and a trace-replay executable. This can become the core of a separate runtime without rewriting a working model executor first.

Implementation repository: `~/ds41-adaptive-runtime`, with component evidence and remaining requirements in `docs/IMPLEMENTATION_STATUS.md`. The current `~/llm-lab` repository retains plans and measurement records; `~/llm-lab/src/ds41-review/lucebox` remains the reference and gets only isolated integration adapters on a new experimental branch. Do not replace the qualified launcher or change the established baseline during this work.

Useful existing Lucebox components include:

- `server/src/common/moe_hybrid_expert_cache.*`: fixed GPU expert slots, LRU recycling, loader threads, pinned staging, direct/buffered reads, warm starts and prefill bulk operation.
- `server/src/common/moe_expert_compute.*` and hybrid storage: expert execution and placement boundaries.
- `server/src/deepseek4`: model graph, Engram IO/apply, KV/indexer state and MTP support.
- GGML HIP kernels, existing vendor GEMM integration and our small component probes.

The existing cache is not already the proposed adaptive runtime: fixed tensor formats/slots and graph lifetime assumptions need redesign for heterogeneous representations and shrinking memory. Reuse its IO and synchronization where appropriate; retain licenses and attribution for reused code.

Make a standalone runtime the execution host if an integration spike shows that per-expert indirection, mixed formats, stable graph execution and live eviction require pervasive changes to Lucebox. The reusable library and tests survive that decision. Keep the internal runtime API small: model load/unload, generate/stream/cancel, cache budget/status and statistics. A standard OpenAI-compatible HTTP adapter is a required serving component, with a separate boundary from GPU execution and adaptive policy.

## Standard HTTP token serving API

Expose an OpenAI-compatible HTTP interface so existing clients can use the runtime through their normal base URL and model name. Reuse or adapt the existing Lucebox HTTP implementation rather than designing a new public protocol. The current source already implements `/v1/chat/completions`, `/v1/models`, `/health` and SSE streaming in `server/src/server/http_server.cpp`, with prompt normalization in `prompt_normalize.h`. It is a large implementation; extract the request/response, transport and template behavior behind an adapter instead of importing unrelated backend/global-state assumptions into the new core.

| Endpoint | Required behavior |
| --- | --- |
| `POST /v1/chat/completions` | Chat messages with the official DeepSeek template; normal JSON response or streamed token deltas |
| `POST /v1/completions` | Plain text prompt completion for compatible legacy clients; adapt/add this route if needed |
| `GET /v1/models` | Stable served model IDs and the normal model-list response |
| `GET /health` | Process liveness without a GPU inference request |
| `GET /ready` | Readiness to accept generation with the native core/draft, usable storage and admitted memory budget; report bootstrap/warming separately |
| `GET /metrics` | Serving, cache, IO, memory and maintenance metrics through a separate operational surface |

Support the common generation parameters deliberately: model, messages/prompt, maximum output tokens, temperature, top-p, stop sequences, stream and usage reporting; define seed behavior and reproducibility scope. Preserve the official chat template and tokenization. DeepSeek reasoning and tool-call formatting need explicit parsing and client tests; provide supported behavior or reject unsupported options clearly instead of silently ignoring them. Do not imply compatibility with every endpoint of the broader OpenAI API.

Streaming uses server-sent events with compatible completion chunks, request IDs, termination reasons and `[DONE]`. Report usage for actual accepted output, including defined reasoning-token accounting, not MTP proposals or rejected draft tokens. Streaming and non-streaming requests must use the same generation/sampling implementation. Optional operational metadata records the precision policy and request trace ID without forcing clients to understand expert tiers.

The HTTP adapter submits requests to one runtime scheduler; it does not instantiate a model or expert cache per connection. Support multiple simultaneous streams with bounded queues, fairness and backpressure. HTTP concurrency is not proof of efficient GPU batching: test both latency and aggregate throughput for 1/2/4 streams. Prompt/context limits and KV/workspace admission happen before work starts; update the expert cache budget accordingly. Use consistent JSON errors and appropriate status codes for invalid inputs, queue saturation, readiness failures and storage/runtime errors.

A client disconnect or cancellation stops drafting/prefetch for that request, removes queued work and releases its KV/expert references once GPU users finish. Slow clients get bounded output buffers and cannot exhaust RAM or indefinitely pin expert versions. Long expert loads may use transport keepalives without inventing generated tokens. Keep HTTP work off the GPU submission path so streaming cannot block cache maintenance or execution.

Keep model/cache/quantizer controls on a separate local or authenticated administrative interface: memory budget, inspect an expert, pause/resume idle calibration, invalidate sidecars and export policy statistics. Default the manual foreground launcher to localhost, with explicit bind/access settings for network use. Continue to run under `llm-server`; no automatic service startup is required.

Validate the adapter first with a deterministic fake runtime: request parsing, SSE framing, usage, errors, cancellation, queue limits and slow clients. Then run real standard-client smoke tests for streamed/non-streamed chat and completion, including reasoning/tool behavior once implemented. Reusing a server implementation does not replace testing its new scheduler/backend integration. Publish sample curl commands and a standard-client example with the launcher.

## Measure locality before choosing a cache

Collect routing IDs, layer, token/batch identity, routing weights, request/phase and timestamps on representative local workloads: prose, code, reasoning, unrelated prompts, topic changes, and 1/2/4 streams. Use bounded traces. Counts from an earlier low-precision run are useful initial evidence, but native-precision execution must ultimately validate them because changed activations can change routing.

Measure per-layer and global working sets, reuse distance, unique experts per microbatch, frequency decay, bytes fetched and cross-stream overlap. Compare LRU, frequency with aging, segmented admission policies and a future-aware oracle on the same traces. Report the oracle as an upper bound, not an implementable result. Sweep cache capacity instead of assuming the memory split.

Record logical lookups and physical loads separately: ten tokens selecting one expert can share one load. Report prefill and decode separately; a long prefill can touch nearly every expert and should not evict the decode working set indiscriminately. Use a scan-resistant or separate prefill staging region. Layer-major scheduling can reuse a whole layer's approximately 6.72 GiB expert set across prompt bands, at the cost of its residual/KV workspace.

An illustrative IO calculation shows why hit rate matters. Without speculation or cross-token reuse, six selections across 40 layers touch about 4.20 GiB of official FP4 expert payload per generated token. At 10 tokens/s, a 10% byte miss fraction implies about 4.2 GiB/s of expert reads alone. Engram traffic and latency are additional. This is a traffic bound, not a predicted throughput; measure this NVMe's combined Engram/expert workload. MTP verification changes reuse and rejected-token work, so also measure physical expert bytes per accepted output token.

Do not bias routing toward cached experts or drop cold experts to manufacture a cache hit. Exact mode must compute every selected contribution.

## Expert storage and loading

Keep a canonical immutable store derived from the official checkpoint. For each layer/expert/projection, record original dtype, packed shape, scale layout, byte ranges, source revision and checksums. Initial reads may use original safetensors ranges. For efficient streaming, optionally repack an expert's three matrices and scales into aligned contiguous records, preserving payload bits and recording a reversible mapping. This changes disk organization, not quantization.

The server creates and manages FP2/FP3/other representations as separate versioned sidecars; externally prepared files may be imported but are not required. Never quantize an already quantized sidecar to make a new tier; regenerate it from official source values. Preserve the official Engram representation and benchmark its random reads concurrently with larger expert transfers. NVMe capacity, duplicate sidecar storage and SSD writes belong in the implementation inventory before another large conversion.

A cache key includes source revision, layer, expert, representation and quantizer version. Deduplicate concurrent misses. Each selected expert gets a handle pinned until the relevant GPU work completes; asynchronous loads publish only complete, validated records. GPU events and ownership counts prevent evicting or overwriting in-flight slots. Cancellation releases references and drains/cancels IO safely.

Use bounded reusable allocations, indirection tables and separate pools per representation. Group work by format for kernel dispatch while restoring the original routing-weighted reduction order where possible. Changing summation order is a numerical change to validate. Maintain stable addresses or update graph indirection safely; an eviction must not leave a captured graph pointing at recycled weights. Temporary BF16 expansion is charged to workspace, including simultaneous FP4/FP2 copies during a promotion.

## Three execution policies

| Policy | Cache miss behavior | Numerical meaning |
| --- | --- | --- |
| Official precision | Fetch selected FP4 expert, wait if necessary | No additional expert weight quantization |
| Fixed mixed precision | Use a versioned per-expert tier assignment; load that tier when missing | Reproducible quantized target for quality evaluation |
| Adaptive mixed precision | Execute the resident lower tier while a better tier loads; publish promotions or validated replacements at execution boundaries within a running sequence | Intended eventual serving mode; changing target configuration with recorded policy epochs |

Start with official precision. It separates storage/locality problems from quantization quality. A mixed policy is useful only if its quality/latency tradeoff improves on both exact streaming and the existing uniform FP2 baseline.

For adaptive mode, rank upgrades by estimated quality benefit per incremental byte, with IO/compute costs as latency constraints. Frequency is one input; a rare but sensitive expert can matter more than a frequent insensitive one. A useful initial estimate is expected selection frequency times routing-weighted error reduction, divided by added resident bytes. Calibrate that estimate against end-to-end teacher divergence; layer errors and routing changes make it an imperfect proxy.

Use aging, minimum residency and separate promotion/demotion thresholds to avoid thrashing. Reserve per-layer minimum capacity so one hot layer cannot consume every slot. Evaluate global and per-layer allocation in trace replay. Admit an FP4 promotion only when budget exists for the transition; otherwise continue the current resident representation and defer that background promotion. If no usable representation is resident, perform a demand load or queue the step rather than dropping the selected contribution. Fixed and official-precision modes load their assigned bytes and do not substitute lower tiers.

## Live expert promotion and replacement

The product should adapt within an active sequence, rather than requiring the request to finish before a hot expert improves. For example, expert `(layer 12, id 87)` can continue executing its resident FP2 version while its official FP4 record streams from NVMe. Loading is opportunistic: the current token does not wait for this promotion while a usable resident version exists.

| State | Foreground execution | Background action |
| --- | --- | --- |
| Lower tier ready | Use immutable resident FP1/FP2 or other validated tier | Accumulate use, routing weight and quality evidence |
| Promotion pending | Continue the same resident version | Reserve transition memory; schedule and deduplicate official FP4 reads |
| Higher tier loading | Continue the resident version | Read, validate payload/scales and prepare GPU-accessible storage |
| Higher tier ready | Finish already submitted work using its pinned version | Queue an atomic publication at the next safe execution boundary |
| Higher tier active | New work uses FP4; earlier work retains its original handles | Release obsolete allocations after GPU completion; retain a lower fallback only if budget permits |
| Replacement under evaluation | Continue the active version | Build and validate a new low-tier quantization from official source values |

Treat all three matrices and their scales as one expert version. A partial load, failed read or cancelled promotion never changes the active expert. A single immutable handle identifies dtype, scales, source hash, quantizer version and device storage. Publish by replacing that handle; retire the old allocation only after all readers and GPU events complete. Graphs dereference valid slot/epoch tables rather than retaining pointers to recycled storage.

Reserve the complete transition footprint. Loading a 17.93 MiB FP4 expert while a 10.55 MiB FP2 expert is still live temporarily needs both copies, plus bounded IO and compute staging. Keeping both after promotion is a separate cache choice, not free redundancy. Under pressure, cancel pending promotions and reclaim unreferenced representations before changing active execution policy. Minimum residence times, promotion/demotion hysteresis and bounded IO prevent oscillation when several sequences want different experts.

Cache demand is shared across streams, but priority includes per-sequence recent usage and anticipated remaining work. An expert can be promoted due to one sequence and reused by another. Rejected MTP work and speculative prefetch are tracked separately from accepted foreground demand so they do not dominate hotness scores. Measure the tradeoff between speculative cache warming and actual useful reuse.

## Precision epochs and reproducibility

Changing an expert after earlier tokens were processed does not repair their KV state. The new precision improves subsequent computation relative to the available inputs; it cannot retrospectively make the conversation match an all-official-precision execution. This is an explicit property of adaptive mode, not a reason to forbid live upgrades. The KV storage dtype stays independent of the expert tier.

Publish updates between committed decode steps, prefill microbatches or MTP verification transactions. At each boundary, take a consistent snapshot of expert-version assignments for the work being dispatched. In-flight work retains that snapshot even if a higher tier becomes ready. Multiple requests may hold different snapshots of shared immutable expert versions; bound overlap and retire references promptly.

Record representation publications, per-expert quantizer versions and the boundary at which each sequence adopts them. Reproducible adaptive evaluation replays these events as well as sampling seeds and cache-policy inputs; identical prompts alone cannot reproduce wall-clock-dependent load completion. A fixed mixed mode remains available for deterministic comparisons and isolating quantization error, while live adaptation is the intended eventual serving mode.

Under pressure, adaptive mode may explicitly demote an expert to an available lower tier at one of these boundaries. Log the change and include it in quality evaluation. Never change precision invisibly inside a kernel or verification transaction. Official-precision and fixed modes instead evict/reload their assigned bytes and apply admission control if necessary.

## MTP speculation

Load the native three-stage MTP model, reserving its approximately 7.4 GiB weights plus KV/workspace before assigning expert capacity. First support the current checkpoint with speculation disabled, then add MTP behind the same model semantics and cache interfaces.

Measure lookahead 1/2/4/8 where supported, accepted tokens per verification, draft time, verification time, extra expert loads and accepted-output tokens/s. Tune lookahead by context and number of streams, rather than maximizing proposal length. A high cache miss rate or multiple streams can make a smaller lookahead faster.

MTP draft acceptance is agreement with the selected target runtime, not the target's 78.7% agreement with the official teacher. Correct speculative verification can preserve the target distribution; it does not undo target quantization. Verify greedy equivalence where the execution arithmetic is matched, and use proper rejection/correction rules for sampling. Rejected proposals must not contaminate KV, compressor/indexer state, Engram token history or expert policy accounting. Verify rollback around all relevant sequence boundaries. Freeze the target expert-version snapshot for each complete draft/verification/acceptance transaction, including any corrective target evaluation. If an update must interrupt that transaction, discard/restart its speculative work under a consistent snapshot. Ready promotions wait for the next transaction; never change the target underneath probabilities already used for acceptance.

The current fast 64K scheduler excludes draft feature capture. Combining it with MTP needs integration of the required target hidden features and caches; adding `--draft` alone is not the implementation. Measure any additional prefill feature-capture cost. Earlier short-context DSpark results used a different target representation and are not a 64K result for this design.

## Server owned calibration and quantization

Quantization is a runtime service, not a prerequisite set of scripts. On first startup the server inventories the official checkpoint and any existing sidecar cache, loads the native dense model and MTP, and allocates its expert budget. It can generate initial low-tier experts in a bounded bootstrap phase or progressively as experts are encountered. Expose bootstrap progress and time to readiness; do not conceal quantization as instantaneous model loading. If a selected expert has neither a resident version nor a prepared low-tier representation, load/execute official FP4 or queue the request while preparing it. The server cannot offer an immediate fallback that does not yet exist.

Persistent sidecars are the server's restart cache. Reuse a validated sidecar only when source revision/hash, quantizer algorithm/version, codebook/scales and shape match. Operator commands can inspect, invalidate or rebuild this cache, but ordinary serving does not depend on the user running conversion scripts. Generate every new candidate from the canonical official FP4 values, never by further quantizing a previous FP1/FP2 approximation. Prefer existing quantizer implementations behind this service; server ownership does not imply inventing all quantizers or kernels.

Use bounded reservoir samples of actual expert input vectors, selected IDs, routing weights and sequence/workload metadata. Start with a global sample budget around 256 MiB, inside the memory envelope, stratified across layers/experts/workloads. Do not allocate an independent large reservoir for every expert. Track coverage, age and distribution drift; low sample coverage is not evidence that aggressive quantization is safe. Keep samples local and avoid saving raw prompt text by default.

The idle maintenance loop is:

1. Select experts whose low-tier validation error has increased, whose activation distribution has shifted, or whose weighted use makes improvement valuable. Maintain a small exploration budget for rarely measured experts.
2. Fetch an official FP4 reference expert if needed, charging its temporary memory and reads against the same budget. Execute the official and current low-tier expert on identical sampled activations. Compare complete gated-FFN outputs, routing-weighted error, norm/cosine measures and timing.
3. Use separate calibration and validation samples. If the current version is performing poorly with sufficient confidence, schedule a new quantization using the updated activation distribution. Optimize its scales/codebook or try a different supported tier.
4. Validate the candidate against both the current version and official reference on held-out recent samples and a retained broader sample set. A gain on recent inputs must not conceal a severe regression on older or uncommon workloads. Include expected kernel cost and storage overhead in selection.
5. Keep serving the old immutable version throughout evaluation and quantization. Publish an accepted replacement atomically at a precision-epoch boundary; retain the previous sidecar for bounded rollback. Reject candidates that fail to improve the configured quality/latency objective, and back off repeated unsuccessful jobs.
6. If low precision cannot meet the quality target, prefer FP4 promotion or a higher supported tier rather than repeatedly tuning a failing FP1/FP2 representation. FP1 remains a format/quality experiment until its codebook, metadata and kernels are established.

Expose maintenance status through the runtime API: active tier/version per expert, recent weighted usage, sample coverage/age, reference error estimate, last validation, pending promotion or quantization job, decision reason and rollback history. Aggregate these into cache-tier occupancy, error/drift trends and foreground latency impact. This makes idle monitoring inspectable instead of merely reporting that optimization jobs ran.

Quantization and expert-error estimates are local signals, not proof of full-model quality. The running quantized model changes later activations and routing. Periodic held-out prompt/teacher evaluations and longer-context continuations assess whether updates improve the served model. Distinguish verified local improvement from estimated global benefit; never describe idle adaptation as guaranteed monotonic model improvement. Never select and score a quantizer on exactly the same examples.

Run reference evaluation, quantization and prefetch as cancellable low-priority work with separate RAM, IO, CPU and GPU budgets. Check for foreground work between bounded work units; already submitted GPU kernels cannot be assumed instantly preemptible. Pressure stops sampling, calibration and promotion first. Limit concurrent jobs, temporary expert copies, sample retention and SSD write rate. Persist sidecars atomically with checksums; interrupted jobs do not replace the active expert. Restart recovery uses the last completed versions and resumes maintenance only after foreground readiness.

## Responding to Linux memory pressure

The runtime owns eviction. Linux cannot simply reclaim live native GPU allocations or locked host memory as if they were ordinary clean file-cache pages. Dropping an expert means waiting for its GPU users, removing its mappings/handles and actually releasing the relevant allocation. A fixed giant pool with an internal free list does not return RAM to other applications; use releasable slabs and distinguish logically free bytes from bytes returned to the OS.

Monitor `MemAvailable`, process/driver allocation counters and memory/IO PSI. PSI supports threshold notification via poll; use supported unprivileged windows where available, or periodic reads if trigger registration is unavailable. With an appropriately delegated cgroup, also monitor its limit/events/pressure. `memory.high` can throttle a process; it is not a cooperative cache-eviction callback. `memory.reclaim` requests kernel reclamation and cannot substitute for releasing our pinned allocations. See the [Linux PSI interface](https://www.kernel.org/doc/html/latest/accounting/psi.html) and [cgroup v2 memory interfaces](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html).

Compute the target cache size from its current allocations, system headroom, external load and upcoming KV/workspace reservations. Do not use `MemAvailable` alone as the total cache budget: our own allocations reduce it, which would otherwise create an oscillating feedback loop.

Initial controller behavior, with thresholds measured and configurable:

1. Stop calibration, speculative prefetch and background promotion when available memory is falling or pressure rises.
2. Drop unreferenced sidecars/samples and evict low-value expert slabs until a recovery watermark is reached.
3. On sustained pressure, shrink expert capacity quickly, reduce draft lookahead and stop admitting additional streams or large prefills.
4. Rebuild capacity slowly after a quiet interval. Hysteresis avoids alternating reload/eviction storms.
5. Under a hard budget, adaptive mode may publish an explicitly recorded lower-tier fallback at a safe execution boundary. Official/fixed modes preserve their assigned representations. Queue or reject new work rather than overcommitting active KV and workspace; cancellation remains an explicit last-resort policy.

No machine-wide kernel setting or root package change is needed to write or simulate this design. Implementation may need an optional delegated cgroup for reliable server-specific limits/events. Keep launch manual; no system service/autostart is part of this plan.

## Quality and performance evaluation

Keep the existing uniform-FP2 Lucebox 64K configuration as a speed baseline: independently measured 501.25–502.76 prefill tokens/s and 11.41–11.64 actual decode steps/s on one frozen prompt. That is not a native-precision quality baseline or an expected speed guarantee for expert streaming.

Evaluate these axes separately:

- Kernel arithmetic: native FP4/FP8 decoding, scale handling, BF16/F16 paths, accumulation, mixed-format gathers and weighted reductions against independent references. Sampled comparisons alone cannot detect every address error; include full small tensors and adversarial expert IDs/tails.
- Cache correctness: exact-mode output independent of residency, eviction and reload; duplicate misses, cancellation, in-flight evictions, budget shrink, IO errors and epoch overlap. In adaptive mode, force a slow FP4 load and prove the lower-tier expert continues serving, publication happens only when complete, and no old version is freed while still in use.
- Model fidelity: reproduce the supplied held-out teacher distribution comparison; report top-1, KL definition/top-k truncation, perplexity and teacher baseline. Match source revision, context/prefix, rounding and tokenization. Save policy and per-expert representation versions with every run.
- Practical quality: coding, reasoning, retrieval and multi-turn tasks with verifiable answers, including long contexts and domain shifts. Track averages and failures caused by uncommon experts. Basic 20-case screens are regression checks, not a quality target.
- Serving: full uncached prefill, time to first token, accepted decode tokens/s at short/10K/64K contexts, p50/p95/p99 token gaps, 1/2/4 streams, aggregate throughput and fairness. Include cold cache and warmed cache separately.
- Resources: peak physical/pinned/native memory, actual bytes reclaimed, IO bandwidth/IOPS/tail latency, physical bytes read per accepted token, hit rates by phase/layer, MTP acceptance, and CPU/GPU activity. Record promotion completion time, lower-tier uses while loading, version churn, quantizer job cost, idle maintenance duty cycle, preemption delay and sidecar write volume.

Saved teacher probabilities already permit useful evaluation without keeping the full official model resident. For new test inputs, a slow layer/expert-streamed official execution or an independently verified remote teacher can provide references. Compare full-network quality as well as local expert error. The exact runtime needs to account for official indexer, HC and Engram semantics, not merely load identical expert bytes.

Benchmarks remain capped at ten minutes per request. Use routing replay, synthetic kernels and small correctness cases first. Autotuning or offline quantization may run longer when idle, with explicit resource limits. Report cold tuning/packing costs separately from steady serving and avoid treating a fastest isolated kernel as an end-to-end improvement.

## Implementation sequence and decisions

| Stage | Deliverable | Gate before expanding scope |
| --- | --- | --- |
| 1 Precision and storage inventory | Reproducible official tensor manifest, native-format operator references, measured memory envelope including MTP | All tensor roles/scales accounted for; no silent BF16/FP8 conversions |
| 2 Locality and IO feasibility | Bounded routing collector, trace replayer, cache-capacity curves, combined Engram/expert IO probe | Measured miss traffic and tail latency compatible with useful serving; publish negative result if locality is weak |
| 3 Exact expert cache | Immutable official FP4 store, asynchronous miss loading, GPU-safe eviction and shrinking slabs | Correct outputs through forced misses, eviction, cancellation and pressure; actual RAM returned |
| 4 Execution host and HTTP adapter | Small Lucebox integration exercise, native-format operators and required OpenAI-compatible HTTP adapter | Choose the host from integration evidence; fake-runtime HTTP tests and standard-client smoke tests pass |
| 5 Native target and MTP | Official-precision target plus native draft, state capture/rollback, adaptive lookahead | Teacher-fidelity checks and speculation verification pass; measure 64K prefill impact and accepted decode rates |
| 6 Mixed precision and live promotion | Server-generated sidecars, heterogeneous expert kernels and lower-tier execution during asynchronous FP4 loading | Correct publication/retirement and uninterrupted fallback; fixed mode isolates quality costs before adaptive policy tuning |
| 7 Adaptive policy and idle quantization | Server-owned initialization, bounded samples, error/drift monitoring, precision epochs and cancellable requantization | No external conversion prerequisite; validated updates during running sequences, restart/rollback support, and held-out quality/latency improvement |
| 8 Concurrent serving and pressure | Manual launcher, standard HTTP streaming API, memory-budget controls, 1/2/4-stream tests and pressure simulation | Cancellation/backpressure work, memory returns to the OS, active transactions remain consistent, and quality/performance traces are reproducible |

MTP, live precision changes within a sequence, server-owned quantization and the standard HTTP token-serving API are required parts of the eventual design. Fixed precision is a validation stage and evaluation mode, not a substitute for the adaptive runtime. The staging order establishes a correct target/cache before adding speculation and online adaptation.

Decide success using a quality versus latency versus memory frontier, not only whether one profile exceeds 500 prefill or 10 decode tokens/s. Exact FP4 streaming may be slower but more faithful; an adaptive mixed mode must justify its error with measured latency or capacity benefits. If locality is insufficient, retain the modular storage/kernel work and consider a static sensitivity-based mixture, lower concurrency, or more memory rather than hiding disk stalls or dropping expert contributions.

## Initial recommendation

Start with the official-precision manifest, native BF16/FP8/FP4 component probes, and routing/cache simulation. Reserve the full native MTP budget immediately. Reuse Lucebox's streamed-cache infrastructure where its ownership and IO behavior fit, but keep policy and storage in an independent library so the project can move to a small standalone executor cleanly.

The intended steady state is continuous foreground serving with mixed-precision experts, asynchronous promotion of hot or sensitive experts, and server-managed quality evaluation/requantization during idle periods. The central hypothesis is worth testing: workload-aware residency and precision can spend RAM on experts where it buys the most useful fidelity. The first experiments must establish the achievable locality, NVMe miss cost and per-expert sensitivity. Those measurements determine whether exact streaming, mixed precision or a hybrid is the best runtime for this machine.

## Evidence and reference files

- Official checkpoint and native inference sources: `models/DeepSeek-V4.1-Flash-1017/config.json`, `inference/model.py`, `inference/convert.py`; original tensor headers in `records/ds41-1017/source-headers/`.
- Official source repository: [DeepSeek V4.1 Flash 1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
- Existing runtime: `src/ds41-review/lucebox`; [upstream Lucebox](https://github.com/Luce-Org/lucebox).
- Hardware GEMM comparison: `experiments/ds41-1017/probe_bf16_fp16.cpp`, `records/ds41-64k/bf16-fp16-summary.json`.
- Current performance/reference limits: `results/DS41_64K_500_10.md`, `records/ds41-64k/parallel-embed-goal-audit.json`.
- Upstream quantization evaluation and saved teacher artifacts: `records/ds41-prefill350/lucebox-published1017/`. Its referenced quantizer toolkit was not present in the public repository when checked; do not depend on it being available for generating new expert sidecars.
