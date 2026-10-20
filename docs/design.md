# Design of the DS4.1 adaptive runtime

This project is intended to make DeepSeek-V4.1-Flash useful on one AMD495 machine
with 192 GB of shared system memory. It should provide a normal HTTP inference
service while managing a model whose preferred representation does not fit in
available memory. The central idea is to keep a usable version of every expert
resident, spend additional memory on better versions of the experts that matter
most to the current workload, and improve those choices over time.

This document describes the intended system, including features that are not yet
finished. [STATUS.md](STATUS.md) records what is implemented and what has actually
been verified. In particular, automatic initialization from the official
checkpoint, integrated MTP, and the full adaptive serving lifecycle are unfinished.
This is a design for review, not a claim that the current server meets it.

## What the server should deliver

The user should be able to point one program at an official checkpoint, choose a
memory budget, and start serving. The program should prepare its own quantized
artifacts, retain reusable artifacts across restarts, and own the complete
inference lifecycle. It must not depend on a second serving repository, an old
experiment binary, or manually coordinated conversion scripts.

The immediate performance priorities are at least **10 generated tokens per
second with 64K tokens already in context**, then at least **500 prefill tokens per
second for a 64K input**. Decode comes first. Results must identify the checkpoint,
precision policy, actual context length, speculative acceptance, and concurrency.
A fast isolated kernel is useful evidence, but does not establish server throughput.
For review, the proposed acceptance workload is one active sequence first, with
concurrency reported separately. Decode counts committed output tokens, never
rejected speculative proposals. Report end-to-end prefill including Engram I/O
and scheduling, alongside executor-only timing and client-observed latency.
Whether 500 TPS must hold across the whole 64K prompt, the final chunk at 64K,
or both should be confirmed; publish both measurements to avoid ambiguity.

Good output quality matters more than reproducing exactly the same sampled text.
The system must nevertheless measure the loss caused by its representations and
reject changes that make inference unacceptably worse. Speed alone is not the
acceptance criterion.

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
which expert representations are needed to fit the selected budget, and how much
memory must be reserved for execution. Preparation is a visible startup phase;
the server must not report itself ready before it has runnable expert coverage.

Initial calibration must use an explicit representative dataset or another
documented initialization method: served activations do not exist yet. The
calibration dataset and minimum quality thresholds remain decisions for review.
If no baseline both fits and passes those thresholds, startup must explain the
shortfall rather than silently choose a worse tier.

The server then creates and validates its initial quantized artifacts. This can
be substantial work, so preparation needs progress reporting, restartable output,
and atomic artifact publication. Artifacts are derived data: each records its
source checkpoint identity, tensor identity, codec and layout version, parameters,
and integrity information. A restart may reuse compatible artifacts rather than
repeat preparation. An artifact from a different checkpoint must not be accepted
merely because its shape matches.

The intended workflow is therefore:

**Official checkpoint → validated catalog → initial representations → admitted
resident coverage → HTTP serving → observation and background refinement.**

Today the reader and quantization components exist, but this startup workflow is
not connected end to end. The explicit prepared-model import is a temporary
compatibility path, not the final user interface.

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

## Resident fallbacks and asynchronous upgrades

Under normal conditions there should be a runnable resident version of **every**
expert. The smallest acceptable versions establish baseline coverage. The
remaining expert budget holds higher-quality versions selected by observed usage,
recency, measured approximation error, and loading cost.

For example, an expert can continue executing from its resident low-bit version
while a worker reads and prepares its FP4 version. Only after the replacement is
complete and validated does the registry publish it. Existing GPU work retains
its original version until completion; new work may use the new version. A failed
or cancelled upgrade leaves the previous usable version intact.

The foreground path obtains ready resident versions. It does not synchronously
read an expert from NVMe because a preferred version is missing. Background
promotion is an optimization of quality and placement, not a prerequisite for
finishing the next token. Version leases and GPU completion tracking prevent
reclamation while an operation still references a buffer.

Routing statistics must be tracked per expert across the streams actually being
served. A small number of streams may show useful locality, but this is a
hypothesis to measure, not a guarantee. Policy should avoid repeatedly loading
and evicting experts when the workload shifts. If the budget cannot hold any
acceptable representation of every expert, the server must expose that condition
rather than claim ordinary no-wait coverage.

## Memory belongs to the host as well as the model

The budget must include non-expert weights, attention/KV state, the MTP model,
workspaces, background-worker scratch space, samples, and transient overlap during
replacement. The remainder is available for experts. The planned MTP component
adds roughly 7.4 GB before its execution overhead; it cannot be treated as free.
The machine's advertised GPU-usable capacity is not a safe allocation target by
itself. The OS and other applications need headroom.

Before choosing a baseline, preparation must produce a capacity worksheet:

| Budget item | What must be measured or reserved |
| --- | --- |
| Fixed model state | Non-expert tensors in their actual resident encodings. |
| Baseline experts | The sum of runnable compact payloads and metadata for every expert. |
| Attention state | KV and attention workspace at 64K, multiplied by admitted concurrency where needed. |
| Speculation | MTP weights, its cache and verification workspace. |
| Adaptive overhead | Samples, worker scratch, new/old version overlap and pending I/O buffers. |
| Host reserve | OS and other programs, outside the server allocation ceiling. |
| Optional upgrades | Only the capacity left after all mandatory reservations. |

Actual tensor and cache sizes must fill this worksheet; 192 GB alone does not
prove that baseline coverage plus 64K serving fits. This feasibility check is a
prerequisite for committing to a codec mix or concurrency level.

Inference-critical resident buffers should be pinned through explicit resource
owners so they cannot silently migrate to swap. Pinning must be verified and
accounted for; reserving an address range or mapping a file is not equivalent.
The memory manager should use Linux pressure information and available-memory
signals, with hysteresis, to reduce its footprint before the host becomes unstable.

Ordinary pressure first stops optional work, cancels pending upgrades, and releases
higher-tier versions while retaining baseline coverage. Admission must reserve
room before starting an upgrade; allocating first and discovering pressure later
is not a sound policy. Reclamation becomes effective only once the last user and
GPU operation have released the old allocation.

Under severe pressure, fully unloading an expert is an emergency option. Victims
should be rarely used and not recently used, based on the actual workload. This
explicitly gives up normal resident-coverage guarantees. If an unloaded expert
is subsequently routed, the server must either restore it before executing that
work or suspend/reject the affected work with a clear resource error. It must not
silently skip the expert. Recovery and any resulting disk stalls must be visible.

## Engram access is a separate disk path

The Engram lookup tables remain on NVMe rather than being fully resident. Their
lookup path needs bounded buffers, batching and overlap where practical. This is
a deliberate source of inference I/O, distinct from expert promotion. Avoiding
blocking expert loads does not imply that every inference operation is disk-free.
Engram latency and expert loading must therefore be reported separately.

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

A candidate must pass numerical validity, error and regression checks before
publication. Full-model checks remain necessary: low isolated expert error does
not guarantee good language-model behavior. Quality reporting should include
reference-token rank when top-1 differs, reference-token log probability or loss,
and representative task behavior. A top-1 mismatch at rank two differs greatly
from one at rank 500. Reference provenance matters; agreement against another
quantized runtime is not agreement against the full official model.

Expert-local checks can read one higher-fidelity expert at a time and run within
the maintenance budget. Full-model official-reference qualification is a separate,
more expensive activity and may need an external reference run or offline
reference outputs. The reference source, evaluation corpus, allowed quality loss
and promotion/rollback thresholds still need agreement. The serving worker must
not attempt an unbounded full-model reference run as ordinary idle maintenance.

Accepted candidates are persisted atomically, can be rolled back, and are checked
again on restart. Idle refinement is lower priority than serving. Its memory,
CPU, disk and GPU use must be bounded, and it must yield to foreground demand.
An idle GPU is not permission to allocate all remaining host memory.

## Requests, KV reuse, and MTP

The HTTP interface should provide familiar OpenAI-style model listing, chat
completion and streaming endpoints, plus health/readiness information. One
scheduler owns sequence state, admission and resource limits. Multiple streams
share weights and the expert registry, while each retains its own attention state,
sampling state and cancellation lifecycle.

Continued requests and compatible shared prefixes should reuse retained KV rather
than repeat prefill. Reuse requires matching tokens, positions, model identity,
attention/cache representation and the policy for adaptive version changes.
Changes to expert weights can change hidden states, so exact cache equivalence
cannot be assumed across arbitrary changes. The implementation needs an explicit
policy for retaining sequence versions, invalidating affected reuse, or accepting
measured approximation. That policy is unresolved; it must not be hidden behind
a generic claim of prefix-cache correctness.

MTP is intended to improve decode by proposing tokens and verifying them with the
main model. Its speedup depends on acceptance and verification cost, and must be
measured against strict decode. Speculative work needs a transaction boundary:
rejected tokens must not leave committed KV, stream output or learning samples.
There is also an unresolved sequence-consistency choice outside speculation:
whether active sequences retain fixed expert versions, adopt updates only at
defined boundaries, or tolerate measured approximation from live updates. Fixed
versions consume retention memory; live updates complicate reproducibility and
cache semantics. The chosen policy must satisfy the memory budget and be explicit.

Expert-version selection must stay coherent through proposal, verification and
commit. MTP is not yet integrated; allocating its weights alone would not implement
speculation.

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
