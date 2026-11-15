# Design of the DS4.1 adaptive runtime

This project is intended to make DeepSeek-V4.1-Flash useful on one AMD495 machine
with 192 GB of shared system memory. It should provide a normal HTTP inference
service while managing a model whose preferred representation does not fit in
available memory. The central idea is to keep a usable version of every expert
resident, spend additional memory on better versions of the experts that matter
most to the current workload, and improve those choices over time.

This document describes the system's design. [performance handoff](performance-handoff.md) records the
implemented behavior, qualified normal-policy 64K throughput and the limits of
the current evidence. Performance and lifecycle results are separate: a fast
kernel does not qualify a server, and functional qualification does not establish
broad whole-model quantization quality.

## What the server should deliver

The user should be able to point one program at an official checkpoint and start
serving. The server discovers usable memory and continually adjusts its footprint
in cooperation with Linux memory-pressure signals. A startup estimate or optional
initial hint can help it begin conservatively, but ongoing expert residency is
automatic rather than a fixed user-configured memory allocation. The program should prepare its own quantized
artifacts, retain reusable artifacts across restarts, and own the complete
inference lifecycle. It must not depend on a second serving repository, an old
experiment binary, or manually coordinated conversion scripts.

The qualified baseline targets **17 generated tokens per second pooled across
four 64K sequences** and at least **500 prefill tokens per second for each 64K
input**. Future 750/20 budgets are separate goals. Results must identify the checkpoint,
precision policy, actual context length, speculative acceptance, and concurrency.
A fast isolated kernel is useful evidence, but does not establish server throughput.
The acceptance workload uses one active sequence at a time, with
concurrency reported separately. Decode counts committed output tokens, never
rejected speculative proposals. Report end-to-end prefill including Engram I/O
and scheduling, alongside executor-only timing and client-observed latency.
The 500 TPS target applies to the complete cold 64K prompt. A final-chunk rate at
64K is a separate diagnostic and cannot substitute for whole-prompt throughput.

Good output quality matters more than reproducing exactly the same sampled text.
The server measures expert approximation error on inputs observed in actual
traffic and uses idle time to improve its compact representations. Progress means
better measured expert outputs for that workload as well as useful throughput;
it does not require exact token-stream reproduction.

## One project, with clear responsibilities

The repository owns checkpoint reading, quantization, native execution, HTTP
serving, and background maintenance. The existing Lucebox-derived execution code
and modified GGML operators are implementation components inside this project.
They are not separate services. Python currently provides configuration and
launch validation; the native process owns inference and its workers.

The responsibilities are:

| Component | Responsibility |
| --- | --- |
| Checkpoint and artifact store | Identify official tensors, read bounded ranges, validate cached representations, and retain their provenance. |
| Quantization service | Build initial expert representations and evaluate or rebuild them using observed inputs. |
| Expert registry | Track usage, resident versions, readiness, memory ownership, and safe version publication. |
| Model executor | Run attention, routing, selected expert computation, and the rest of the model. |
| Memory manager | Account for pinned weights, KV, workspaces and workers; react to host pressure. |
| Request scheduler and HTTP server | Admit requests, manage sequence state, stream tokens, and coordinate foreground work. |
| Background workers | Load upgrades, evaluate candidates and reclaim retired versions without blocking ordinary inference. |

These boundaries should remain useful even if individual kernels or the graph
implementation change. Hardware-specific operations belong behind executor and
codec interfaces; residency policy should not be scattered through GPU kernels.

## From an official checkpoint to a running service

On first startup the server validates the official checkpoint and builds a tensor
catalog. It determines which tensors can retain their official representation,
which expert representations suit currently available memory, and how much
memory must be reserved for execution. Preparation is a visible startup phase;
the server reports readiness once it can execute requests, including a working
demand-load path for any experts that cannot remain resident.

Initial quantization needs a deterministic bootstrap method that can operate
before any served activations exist. It may use weight-based quantization or
initial calibration samples; the exact method remains an implementation choice.
Those initial versions are a starting point. The ongoing adaptation loop uses
inputs observed by this server to improve them as its workload becomes known.
If memory cannot hold every compact expert, startup can establish partial
coverage and use demand loading, reporting the expected latency cost.

The server then creates and validates its initial quantized artifacts. This can
be substantial work, so preparation needs progress reporting, restartable output,
and atomic artifact publication. Artifacts are derived data: each records its
source checkpoint identity, tensor identity, codec and layout version, parameters,
and integrity information. A restart may reuse compatible artifacts rather than
repeat preparation. An artifact from a different checkpoint must not be accepted
merely because its shape matches.

The intended workflow is therefore:

**Official checkpoint → validated catalog → initial representations → admitted
resident coverage where memory permits → HTTP serving → observation and background refinement.**

The launcher connects this preparation workflow to native startup. Its prepared
official-checkpoint output has completed a cold 64K request and a serial
continuation; current-build and other lifecycle qualifications are recorded
separately in [performance handoff](performance-handoff.md). The explicit
prepared-model import remains a compatibility path, not the final user interface.

## Precision is a policy, not a global conversion

The default is to preserve the official checkpoint's numerical encodings where
possible: BF16 should remain BF16, and official FP8 or FP4 tensors should not be
expanded or converted to integer formats without a reason. A different execution
format is justified by measured hardware performance or an explicit memory/quality
tradeoff. The format stored on disk, the resident weight encoding, and the compute
and accumulation types are separate choices and should be reported separately.

The adaptive tiers concern expert weights. A frequently used expert may have its
official FP4 representation resident, while another has a smaller approximately
two-bit or one-bit representation. These names describe intended tiers; they do
not promise that every one-bit/two-bit codec is implemented or good enough.
Supported tiers must have working kernels and measured quality.

All expert implementations accept a defined activation interface and produce a
compatible output for the routed weighted sum. Dequantization, input conversion,
and accumulation belong at that interface. Different experts selected for the
same token can use different codecs without duplicating the FFN computation.
A normal invocation runs one chosen version of each selected expert, not both its
fallback and its upgraded version. Reference comparisons are bounded background
evaluation work, not extra foreground FFNs.

KV representation is a separate attention decision. There is one supported KV
representation for a cache instance, with any necessary conversion at its kernel
boundary. KV is not passed directly into MoE experts: attention produces hidden
activations that eventually reach the FFN. Changing an expert tier must neither
recode the KV cache nor change the attention precision. The actual cache encoding
must be established from the attention implementation and its quality/performance
requirements; this design does not assume that official weight FP4 implies FP4 KV.

The indexed WMMA attention path reads canonical F16 compressed KV through the
page map and rounds the small raw/current segment to F16 inside its tile loader.
It also uses F16 query operands and softmax weights, with F32 accumulation,
softmax state, and output. This is an explicit arithmetic precision choice,
independent of official weight encodings or expert tiers; it is not bitwise
equivalent to the scalar F32 attention path. The existing streaming-attention
switch retains that scalar reference/fallback for numerical qualification.

## Resident fallbacks and asynchronous upgrades

Serving requires a runnable resident version of **every** expert. Startup
admits complete compact fallback coverage together with the required execution
owners. It must not silently accept partial coverage and rely on demand loads.
The remaining dynamically available memory holds higher-quality versions
selected by observed usage, recency, measured approximation error and loading cost.

At each expert invocation, execution selects the best complete version currently
resident in RAM. Selection is local to that invocation; a sequence does not retain
an expert-precision history or a fixed set of expert versions. A lease protects
the selected allocation only for as long as the in-flight operation needs it.

For example, an expert can continue executing from its resident low-bit version
while a worker reads and prepares its FP4 version. Only after the replacement is
complete and validated does the registry publish it. Existing GPU work retains
its original version until completion; new work may use the new version. A failed
or cancelled upgrade leaves the previous usable version intact.

The ordinary steady state needs one resident payload per expert, not a compact
copy underneath every FP4 version. After publication, the previous payload is
released once its GPU readers finish. Downgrading follows the same order: prepare
a lower-bit replacement while FP4 remains usable, publish the replacement, then
retire FP4. Temporary overlap is explicitly budgeted. Grouped storage can retire
only after every expert in the group has a ready independent replacement; the
policy must finish partially replaced groups rather than leave unused original
allocations resident indefinitely.

The foreground path obtains ready resident versions. It does not synchronously
read an expert from NVMe because a preferred version is missing. Background
promotion is an optimization of quality and placement, not a prerequisite for
finishing the next token. Version leases and GPU completion tracking prevent
reclamation while an operation still references a buffer.

Usage and quality statistics belong to each expert, aggregated across the streams
being served. Track frequency, recency, observed approximation error and promotion
cost without storing per-sequence precision records. Relaxed atomic counters or
similarly lightweight updates should keep this accounting off the critical path;
policy workers can consume approximate snapshots rather than block inference.

The current promotion score starts with the existing decayed usage frequency.
It weights quality by the maximum measured NMSE across the current and older
heldout cohorts, bound to the preferred expert version. Successful native loads
supply elapsed time and physical bytes. Positive error and load-time moving
averages provide units for bounded quality weighting and loading-cost weighting;
missing measurements use neutral cohort defaults. With positive reference averages,
the score is frequency times `1 + error/(error + reference_error)`, divided by
`1 + load_time/reference_load_time`. A missing reference omits that factor;
a missing individual measurement uses its reference. The same score ranks promotion
candidates and native victims while retaining the existing replacement hysteresis.
A resident-tier change invalidates the previous tier's approximation error
unless the exact published candidate carries its own measurement. None of these estimates weaken candidate quality or memory guards.
The existing expert GET response exposes `promotion_policy` with the measured
error/version, load time/bytes, frequency/recency, reference averages and score.

A small number of streams may show useful locality, but this is a hypothesis to
measure. Promotion and eviction need hysteresis to avoid repeated disk transfers
when routing changes.

## Memory belongs to the host as well as the model

The automatically managed memory allowance must include non-expert weights, attention/KV state, the MTP model,
workspaces, background-worker scratch space, samples, and transient overlap during
replacement. The remainder is available for experts. The planned MTP component
adds roughly 7.4 GB before its execution overhead; it cannot be treated as free.
The machine's advertised GPU-usable capacity is not a safe allocation target by
itself. The OS and other applications need headroom.

At startup and as conditions change, the memory manager maintains a capacity
accounting view rather than requiring the user to fill in a fixed budget:

| Budget item | What must be measured or reserved |
| --- | --- |
| Fixed model state | Non-expert tensors in their actual resident encodings. |
| Baseline experts | The sum of runnable compact payloads and metadata for every expert. |
| Attention state | KV and attention workspace at 64K, multiplied by admitted concurrency where needed. |
| Speculation | MTP weights, its cache and verification workspace. |
| Adaptive overhead | Samples, worker scratch, new/old version overlap and pending I/O buffers. |
| Host reserve | OS and other programs, protected by the automatic pressure policy. |
| Optional upgrades | Only the capacity left after all mandatory reservations. |

Actual tensor and cache sizes populate this view. The server uses spare capacity
for better resident experts, grows when host conditions permit, and shrinks when
other programs need memory. An initial configuration hint does not replace this
feedback loop. The resident fallback set is a protected memory floor, not an
optional cache. Publish its coverage and expert disk-wait counters in metrics.

Inference-critical resident buffers should be pinned through explicit resource
owners so they cannot silently migrate to swap. Pinning must be verified and
accounted for; reserving an address range or mapping a file is not equivalent.
The memory manager should use Linux pressure information and available-memory
signals, including PSI and available-memory information and applicable cgroup
limits/events, with hysteresis. There is no single kernel callback that chooses
which expert to evict: the server interprets these signals and adjusts residency.
It should respond promptly to pressure and grow back cautiously after recovery.

Ordinary pressure first stops optional work and cancels pending upgrades.
Releasing a higher-tier version requires a ready lower-tier replacement; it must
not assume a second compact copy already exists underneath it. Admission must reserve
room before starting an upgrade; allocating first and discovering pressure later
is not a sound policy. Reclamation becomes effective only once the last user and
GPU operation have released the old allocation.

Severe pressure must not unload the last runnable version of an expert.
Release optional versions and shrink temporary workspaces at safe boundaries;
reduce legal text chunk sizes or defer for memory when necessary. Never turn
memory pressure into a foreground expert read from NVMe. The currently resident
version remains runnable throughout preparation, publication and retirement of
a replacement; coverage does not require permanent duplicate payloads. Engram reads remain a separate disk-backed
operation. The [live churn regression](expert-churn-test.md) enforces complete
fallback coverage, zero expert disk waits and an interactive decode TPS floor.

## Engram access is a separate disk path

The Engram lookup tables remain on NVMe rather than being fully resident. Carry
forward the Lucebox asynchronous loading approach: prepare known lookups ahead of
use, batch and deduplicate reads, and overlap loading with compute where the
execution schedule permits. Buffers and queued I/O remain bounded and included
in memory accounting. Expert promotion must not starve foreground Engram reads.

The current source retains graph read-ahead workers, parallel readers and Linux
`io_uring` batching. The executor preset enables `io_uring`; the separate
`madvise` prefetch hints are disabled. These are distinct mechanisms, and preserving
asynchronous I/O does not mean enabling every prefetch switch. Which overlaps are
actually exercised and how much latency they hide still require current-build
profiling. This document commits to retaining the asynchronous approach, not to
an unmeasured performance result.

Engram is a deliberate source of inference I/O, distinct from expert promotion.
Avoiding ordinary blocking expert loads does not make inference disk-free.
Report Engram latency and expert demand-load stalls separately.

## Learning better quantization from served traffic

The server should collect bounded samples of the actual activations entering an
expert, together with the metadata needed to evaluate them. Sampling must not
retain unbounded request state or materially delay inference. Samples and derived
artifacts stay local; retention and storage limits should be explicit.

When foreground work permits, the maintenance worker evaluates a compact expert
against its higher-fidelity checkpoint representation on those inputs. It tracks
whether an expert's current approximation has become poor for the observed
workload and can build a better compact version. Generation and evaluation use
separate samples so a candidate cannot pass merely by fitting its training data.

Evaluate the compact expert output against its higher-fidelity source on sampled
inputs using an explicit mismatch metric, such as normalized squared output error.
Compare the current and proposed versions on the same held-out samples; retain
sample counts and error trends per expert so improvements over time are visible.
Because the workload can change, distinguish improvement on a fixed comparison
set from a change caused by newly observed inputs. The exact metric and candidate
selection rule remain implementation choices, but must be recorded and consistent.

Publish candidates that improve the measured approximation while passing numerical
validity and artifact-integrity checks. If a candidate is worse, keep the current
version and continue serving. These are expert-local evaluations, not a requirement
to run the full official model before serving or publishing every candidate. Background evaluation can load one reference expert
at a time within its resource allowance.

Accepted candidates are persisted atomically, can be rolled back, and are checked
again on restart. Idle refinement is lower priority than serving. Its memory,
CPU, disk and GPU use must be bounded, and it must yield to foreground demand.
Maintenance shares the same pressure-driven memory policy as inference and
expert upgrades; it must yield resources when foreground or host demand rises.

## Requests, KV reuse, and MTP

The HTTP interface should provide familiar OpenAI-style model listing, chat
completion and streaming endpoints, plus health/readiness information. One
scheduler owns sequence state, admission and resource limits. Multiple streams
share weights and the expert registry, while each retains its own attention state,
sampling state and cancellation lifecycle.

Continued requests and compatible shared prefixes should reuse retained KV rather
than repeat prefill. Reuse checks tokens, positions, checkpoint identity and the
attention/cache representation. KV is independent of expert residency policy:
promoting or requantizing an expert does not rewrite, invalidate or recompute
already produced KV. Subsequent computation simply uses the best version resident
at the time. Small numerical changes from live expert updates are accepted by
this design; exact reproduction of a fixed-precision sequence is not its goal.
There is no per-sequence expert-precision ledger or version pinning for the life
of a conversation.

The configured context limit is a capacity bound, not an instruction to pin one
maximum-sized buffer per sequence. Physical KV storage grows with observed
history in bounded increments. Growth preserves existing pages and continuation
state; graph bindings must be retired or rebound when storage moves. Releasing
cold cache entries should return actual RAM for other sessions and expert
representations, while active inference state remains resident.

Scheduling must give decoding, prefill and queued clients bounded opportunities
to progress. A new long prompt must not monopolize the execution owner through
its whole prefill or through expensive metadata preparation. Fairness is measured
per request, including first-output waits and output stalls, rather than inferred
from aggregate throughput.

Idle compatible prefixes can outlive their active requests. Their retention TTL
is configurable, including 8- or 24-hour lifetimes. Cold state may spill to disk
when its RAM is useful elsewhere. Chunked prefix identity permits reuse of a
matching prefix without requiring an exact whole-request match. Only complete,
valid model state may be published as a resumable checkpoint: causal prefill
pruning and MTP feature tails must be accounted for. Async spill and restore must
not block unrelated decoding. Corrupt, incomplete or incompatible disk entries
are safe misses, and power-loss durability is best effort. Implementation and
qualification status is tracked in [serving acceptance](serving-acceptance.md).

MTP is intended to improve decode by proposing tokens and verifying them with the
main model. Its speedup depends on acceptance and verification cost, and must be
measured against strict decode. Rejected proposals must not leave committed KV,
stream output or learning samples. Each invocation still selects the best ready
resident expert, with allocation lifetime protected only until its GPU work
finishes. Speculation must not introduce a requirement to retain expert versions
per sequence. MTP preparation and execution are connected. An actual cold 64K speculative
request met both throughput targets after accepted-prefix commit eliminated
redundant verification replay. Continued and concurrent MTP, and production memory
sizing, retain separate qualification work recorded in [performance handoff](performance-handoff.md).
Allocating draft weights or observing acceptance alone
does not establish a useful speedup.

## Reliability and implementation boundaries

The second static review identifies implementation risks worth addressing within
these responsibilities. Request handlers and worker threads need exception
boundaries that complete or fail their own jobs deliberately rather than terminate
the process or leave waiters stuck. Shutdown must join workers and release their
resources safely. Checkpoint shards are immutable source data; their identity
must be validated and their open descriptors bounded, without serializing slow
verification under one global lock.

HTTP framing, streaming, disconnects and error responses need normal client
compatibility and focused tests with a fake backend. Scheduling, disk-cache
lifetimes and shutdown also need tests beyond operator fixtures. Model geometry
should come from validated metadata, with explicit guards for genuinely
shape-specific kernels. Launch and native validation must agree. These are
implementation obligations, not additional configuration modes.

The review also clarifies that the recorded doubled FFN-row count belongs to the
experimental adaptive prefill stager. It must not be described as a measured
regression of the default launch path. Any schedule should avoid redundant work
where its dependency structure allows, and current-build profiles must identify
the path actually executed before attributing a bottleneck.

## Image inputs and encoder residency

Image input belongs to the same server and preparation pipeline. The official
checkpoint supplies the BF16 image encoder, aligner, image markers and per-layer
image routing biases. Preparation retains a separate versioned vision artifact;
starting a text server validates it without making the encoder resident.

A request carries PNG/JPEG bytes through the HTTP chat content interface. The
server decodes and preprocesses the image, replaces the image marker with its
projected rows and delimiters, and uses those rows in image-aware layer-major
prefill. V4.1 keeps language attention causal; image rows use the image routing
bias and are excluded from both Engram history and its residual gate. Once
prefill has committed, ordinary sequence KV is sufficient for autoregressive
decode. The encoder does not need to remain resident for that sequence. Image
prefixes must not enter a token-only cross-request cache without image identity.

The execution owner serializes encoder loading, use and retirement. Actual
weights and scratch hold physical tickets in the mandatory workspace bank.
Text startup reserves zero encoder memory. The first image request must obtain
the image-capable prefill proof and fund the encoder allowance before loading
or encoding. Text and image graph workspaces have separate admission receipts;
retaining vision descriptors does not charge text for image-only masks or host
staging. Encoder scratch is released after use. Encoder weights can retire after an image-free idle interval
or severe host pressure, then reload on the next image request. Request-owned
encoded rows remain valid through that retirement. Optional expert upgrades can
be retired through the existing event/worker mechanism when physical admission
needs room; queued frees never count as already available memory.

Image-bearing sequences currently use autoregressive decoding while ordinary
text requests retain their MTP path. Separate-device asynchronous encoding and
image-aware cross-request prefix reuse require their own ownership and quality
qualification. [Vision usage and qualification](vision.md) records current
results and configuration limits; this design section does not claim every
context/concurrency profile has passed image serving.

## Why this approach is worth pursuing

Uniformly aggressive quantization spends the same quality budget on every expert.
Keeping everything at high precision exceeds this machine's memory. Synchronously
loading every missing expert makes token latency depend on storage. The adaptive
approach aims to retain a useful resident baseline, devote spare memory to the
experts that currently benefit from it, and use observed inputs to improve the
baseline itself.

This is worthwhile only if the compact baseline has acceptable quality, the
expert kernels are fast, and locality provides enough value to justify the
management overhead. These are empirical questions. Policy complexity must not
conceal a slow executor or unreliable quantization.

Development should use small synthetic operator tests to check correctness and
throughput quickly, followed by focused integration and real-model validation.
Profile the critical path before optimizing: expert GEMMs, attention/KV traffic,
Engram reads, scheduling gaps and maintenance overhead are different bottlenecks.
Decode must reach its target before prefill becomes the main optimization effort.
Prefill must avoid redundant FFN rows; mixed expert versions do not justify
performing the model twice.

The system is complete when one manual launch can initialize or reuse artifacts,
serve good-quality concurrent streams, adapt expert residency and quantization,
reuse compatible KV, survive pressure and restart safely, and demonstrate the
performance targets on the actual model. Until then, implemented components and
measured end-to-end behavior must remain clearly distinguished.
