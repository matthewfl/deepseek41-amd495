# Opt-in HIP eager scratch arena

`GGML_CUDA_EAGER_POOL_ARENA=1` selects a bounded two-region scratch arena only for producer-qualified gfx1151 eager graphs. Unset/0 retains the legacy pool. This changes allocation placement, not kernels, arithmetic, graph topology, cache policy or model quality.

The backing allocation is exactly the existing admitted eager-pool budget, not an additional reserve. Each graph uses its existing sizing producer's maximum transient charge T and summed retained charge M; T+M must fit that budget. Requests retain the legacy 1.05/256-byte rounding and physical 4096-byte charge. Transient bump storage resets only after every transient owner frees; retained storage resets only at the next graph boundary after the existing q8 memo clear. All six q8 memo allocation sites explicitly request retained lifetime. Unsupported graph coverage fences and retires the arena before falling back to the legacy pool. Capture and concurrent streams are not newly enabled.

A provider-owned PMR map tracks live offsets. Metadata insertion precedes bump advancement; overflow and live-owner transitions fail closed. Physical reservation metadata is prepared before allocation; callback failure frees backing and releases scratch accounting. Accounting acquisition failure retires its planner record. Physical retirement synchronizes the existing stream0 guard. Idle budget changes retire the arena through the existing trim path. The pool virtual ABI and context layout stay unchanged.

Execution evidence appears as `[cuda-admitted-arena] graphs=...` first/every128 qualified graphs and `materialized_backing=... cap=...` on allocation. The latter proves actual backing rather than only a requested flag. This is an unpromoted optimization until normal HTTP performance is measured.

Model-free reproduction (hold the shared GPU lock; the reference build is read-only):

```
flock /home/llm-server/.cache/ds41-gpu.lock python3 tools/check_two_region_pool.py --reference-build /home/llm-server/ds41-adaptive-runtime/build/server --output build/arena17/gpu
```

The helper compiles the changed backend TU and links existing libraries without rewriting them. The fixture covers the real graph sizing producer's two Q8 matmul retained sum, actual producer memo creation/retirement, ten graph boundaries, retained/transient separation, same-address stream-ordered queued-reader reuse, region overflow, unchanged48MiB physical cap, unsupported fallback and idle budget removal. CPU planner coverage includes adversarial free order, invalid frees, live-owner boundary rejection, zero/overflow sizes and injected metadata allocation failure. Full native maintained fixtures are still required after integration because the isolated pool fixture does not execute the separately compiled MMVQ kernels.

## Integrated native validation

The root native build completed with32 build threads. The existing attention,
WMMA MTP state and eager-budget fixtures passed (16.23s total). Those tests
validate the reference paths; merely setting the arena flag does not install
an admitted pool budget in a fixture.

The new `ds41-gpu-admitted-arena` fixture installs that budget and exercises
actual graph execution with separately compiled Q8 MMVQ and MXFP8-to-BF16
conversion kernels. It passed in0.36s. Outputs match exactly across default
unset, enabled, repeated enabled, and disabled modes. Actual arena activation,
physical charge within the8MiB cap, retained memo sizing and unsupported-graph
fallback are asserted. The independent CPU planner test also passes.

Two fixture defects were corrected before this pass: private backend feature
definitions must match when inspecting its internal context, and the analytic
numeric reference must use the stored quantized weights rather than assuming
all-ones weights remain exactly one. The latter reference allows normal
activation quantization rounding; the arena-versus-reference comparison still
requires exact output equality.

Root logs are in `~/.cache/ds41-runs/decode17-arena-native-reference-tests.log`
and `decode17-arena-native-tests-oracle.log`.

The first normal64K q3 HTTP qualification in
`decode17-normal-arena-split5-draft1024-q3/` failed during its12-token warmup,
before any timed cases. The first arena graph reported transient4096B,
retained0B and materialized backing467173376B; the request then returned
`std::bad_alloc`. GDB recorded clean shutdown. This run establishes no serving
performance improvement.

Source review subsequently found a scope hole: arena allocation mode remains
enabled after graph execution, so direct backend helpers can inherit a previous
graph's small regions. A model-free graph-to-external-allocation reproducer and
scoped fix are described below. Allocation-failure diagnostics must distinguish
this case from an in-graph sizing omission before attributing the observed
failure. The arena remains unpromoted and default off.

## Graph-scope correction

The first full-model attempt exposed the need to isolate graph allocation scope. The old failure had no request diagnostic, so its precise location remains unproven. A separate HC fusion hypothesis was investigated and ruled out by eligibility checks, as explained below.

Arena allocation mode now has graph_compute scope. Its guard clears graph-local memo owners after all graph kernels enqueue, then requires no remaining planner owners and ends the allocation envelope, including on exception unwind. Idle physical backing stays available for the next graph. An external direct backend helper fences and retires this idle arena before allocating through the legacy pool; it cannot inherit the previous graph's T/M. Default-off memo lifetime stays unchanged.

Failure diagnostics include request, lifetime, region bounds/bumps, owner count, graph node names/operations/shapes and a backtrace, including physical-backing reservation failures. The updated actual-backend overlay passes Q8 MMVQ and MXFP8 conversion exact default/ON/ON/OFF comparisons, graph-to-external allocation regression, memo scope retirement, unsupported fallback. Evidence: `docs/evidence/arena17/model-free-scope-gpu.log`. The integrated native fixture subsequently passed in0.35s, including the external-helper regression. Full-model qualification remains required.

## HC eligibility check

A later eligibility audit ruled out the hypothesized HC owner as the cause of the qualified graph's failure: HC-boundary fusion requires F16 fn weights, while the current sizing producer rejects F16 dense matrices before its MMVF check. It also rejects fusion token width greater than MMVF_MAX_BATCH_SIZE=8. Such HC graphs therefore run through the legacy fallback, and a12-token graph cannot fuse that boundary as one batch. The conservative HC union was removed because it is unreachable under current arena qualification. A metadata fixture now explicitly verifies the F16 HC fn matrix makes coverage incomplete; no F16 admission was expanded. The demonstrated correction is graph scope and external-helper allocation isolation; the original full-model failure had insufficient diagnostics to prove its exact location. Request and graph diagnostics remain available for any future failure.

## Diagnosed unused producer memo and current qualification

The scoped width-4 retry also failed during warmup. Its diagnostics identified
an in-graph retained request of2880B againstM=0, with no existing owners. The
shared-FFN GLU produces2304 F32 values; the generic producer helper padded this
to2560 and allocated2560/32*36=2880B of Q8 data. The following native MXFP8
matrix product reads F32 directly and never consumes this memo. Thus the sizing
producer's zero retained charge was correct; the auxiliary allocation was not
needed. See [the independent source audit](arena-unused-q8-producer-audit.md).

A small actual-backend graph reproduced the exact failure before the fix. The
helper now skips MXFP8 consumers. Tests of widths1,3 and33 compare F32 GLU
outputs exactly with the original write-along implementation and require exact
final outputs with the arena disabled/enabled. The genuine Q8 MMVQ memo case
still passes. The integrated native fixture passed in0.47s; root evidence is
`~/.cache/ds41-runs/decode17-arena-unused-q8-native-tests.log`.

The early normal width-4 attempt subsequently failed in grouped-MXFP8 nested
scratch placement. Tail reclamation was corrected and validated with the actual
grouped matrix, followed by a successful full kernel profile and normal HTTP run.

## Completed normal qualification

The unprofiled normal run `~/.cache/ds41-runs/decode17-normal-arena-fixed-q4-final/`
completed with GDB exit0, no process swap, retained continuation KV and active
adaptive publication. Complete65,536-token prefill was512.3486TPS; sustained cold
decode was12.1663TPS and continuation16.7193TPS. Thus the arena configuration now
passes functionality and the500TPS prefill gate, but fails the joint17TPS decode
goal. It remains opt-in; no isolated arena speedup is claimed because proposal
acceptance and adaptive rosters differ across runs. The campaign and
[compact measurement](measurements/decode17-q4-arena-normal-2026-10-23.json)
record strict configuration, artifact hashes and owner/KV evidence. The separate
[kernel-profile audit](arena-successful-profile-audit.md) confirms one467173376-byte
backing materialization reused through at least2432 qualified graphs.
