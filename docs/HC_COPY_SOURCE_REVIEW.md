# Source-correlated HC copies: about four seconds, two distinct lifetimes

This is review of the existing frozen64K trace and source, not a new profile or
implementation. Copy argument addresses/byte counts were not recorded; bytes
below are **inferred** from ROCTX query counts and F32 HC geometry, not measured
copy parameters. Grid10240 is a capped runtime copy launch and does not encode
copy size. These calls have kernel dispatch/HIP correlation records but no matching
SDMA memory-copy CSV row.

The71,645-kernel prefill trace contains29,767copy-kernel launches totaling6.079s.
Most tiny launches are irrelevant:25,464 grid512copies total only62.4ms.
The3,625 grid10240copies total6.014s. They are device copy kernels submitted via
hipMemcpyAsync, consistent with backend graph-to-graph tensor copies rather than
repeated disk weight loading.

## HC-pre input copy, immediate candidate

447copies immediately precede `ds4_hc_collapse_kernel`, totaling2.079359s;
353large copies account for almost all of it. Source-correlated input volume is
225,282,621,440B (209.811GiB). This aligns with HC-pre telemetry's roughly2.1s
non-build/non-compute overhead. The two repeated source sites copy hc_state_backend
into prefill_hc_pre_graph.sg.inp_embed before attention and FFN HC-pre.

`build_prefill_hc_pre_graph` rebuilds metadata on every call. A fresh opNONE input
bound to a retained external buffer **before** gallocr is safer than temporary
post-allocation pointer rebinding. Existing ggml_backend_tensor_alloc validates
freshness and bounds and initializes the backend tensor. Gallocr treats existing
data/buffer as external and explicitly refuses to reuse external parents in place.
The engine owner is auditing/implementing that narrow HC-pre path separately.

Do not blindly create a view of a producer tensor: if HCpost is not in place,
hc_state_backend is an HCpost output op, so graph expansion through a view may
traverse and recompute that previous producer. A new opNONE input header with
borrowed backend storage avoids such a dependency. Existing source ownership must
outlive all work and native graph retirement; graph teardown must not free the
borrowed buffer. Avoid aliasing graph input with HC-pre outputs/scratch.

## Layer-band entry and exit copies, possible extra margin

Source sites11557 and12829 (frozen graph.cpp) copy canonical band residual rows
into the HCpost graph's working residual and copy the final HC state back out.
A source-correlated adjacency classifier finds202entry copies before the second
HC-pre copy/collapse, totaling.906717s, and226last-leaf copies totaling1.061682s.
Combined1.968399s and inferred214,541,025,280B: use the JSON rows to retain
the scope of this source match, not a claim of captured copy arguments. These are retained semantic state transfers,
not expendable duplicates: removing their calls alone loses the next layer's
canonical residual or reads the wrong band's input.

They can only disappear if HCpost itself reads/writes the canonical band window.
The current `LUCE_DS41_HC_POST_INPLACE` updates its private residual buffer in
place; it does not already make that buffer the canonical full-prompt residual.
A construction-time borrowed canonical input plus explicitly in-place HCpost can
preserve that ownership while avoiding staging in/out.

Unlike HC-pre, **HCpost is cached across equal-size bands**. Its existing cache
key ignores input storage identity. Add the borrowed buffer/data window to its
cache key and rebuild/retire the old graph when that changes; do not silently
change input/output data pointers inside a cached capture. CUDA graph update has
an early return for an unchanged nonzero graph UID, before checking source
pointers, so relying on pointer-diff recapture is insufficient. HCpost's output
view must resolve from its newly bound input before graph allocation/capture.

The conservative first scope is single HIP backend, explicit inplace HCpost,
query count>=64, no owner join/cluster reduction, no asynchronous FFN pipeline,
no final logits output, and a validated contiguous canonical band view. Retain
small17-query, noninplace, host, cluster and pipeline fallback copies. The full
canonical source buffer remains owned throughout prefill; row windows must be
range-checked and disjoint across concurrently executable bands. Source residual
compaction/retirement must invalidate borrowed graph captures before freeing old
storage, not leave cached kernel pointers dangling. Same-stream ordering must
cover Engram residual updates, both HC-pre reads, attention/FFN consumers and
in-place HCpost writes.

A bounded oracle needs original HC input unchanged by HC-pre, exact HC-pre
hidden/split results, exact HCpost output in the correct canonical row window,
unchanged adjacent rows/canaries, repeated different offsets with equal shapes,
replay after capture, and fallback/rebuild/retirement cases. A model test follows
only after that complete lifetime validation; this review makes no speed claim.

Evidence:

- records/hc-pre-copy-adjacency.json: HIP IDs and durations before collapse.
- records/hc-pre-copy-summary.json: per-layer/query-count inferred byte totals.
- records/hc-boundary-copy-adjacency.json: entry/exit source-matched patterns.
- Original CSV and hashes are retained with the main64K profile artifacts.
