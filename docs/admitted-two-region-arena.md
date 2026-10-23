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
scoped fix are being prepared. Allocation-failure diagnostics must distinguish
this case from an in-graph sizing omission before attributing the observed
failure. The arena remains unpromoted and default off; the next full-model load
waits for the focused regression test.
