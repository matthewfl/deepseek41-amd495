# Lightweight cohort CPU-wall timing (source gate only)

No runtime change, build, GPU execution, or new synchronization is proposed in this commit. Source checked against main `4a849e2e`; existing worktree production changes are unrelated. This is a prerequisite for an untraced remeasurement, not a rescaling of traced timings or clocks.

## Existing mechanisms and gap

`runtime/src/deepseek4/deepseek4_internal.h` defines `DeepSeek4StepTelemetry`, its additive merge, and an invocation-local accumulator. `deepseek4_backend.cpp:4900,5393` enables serial telemetry with `LUCE_DS4_TIMING`; its prefill/decode logger is not a cohort timing report. `adaptive_prefill_stager.cpp` currently passes no telemetry pointer to prepare/finish (approximately lines587/678), and the coordinator exposes no aggregate timing getter.

`deepseek4_roctx.h` explicitly says ranges never synchronize or measure elapsed time. Existing semantic names/metadata should be reused as labels only, not routed through a new callback, SDK loader, or per-kernel worker. Keep ROCTX/profiler selected-region controls disabled for this measurement.

The useful existing boundaries in `AdaptivePrefillCohortCoordinator::step` are prepare_member, packed_build, packed_allocate, packed_compute, finish_member and packed_retire (stager.cpp:957–1005). Prepare includes the existing step_impl fence and graph retirement; the underlying prepare also fences before publishing Prepared (graph.cpp:15894). Packed compute already ends in backend_synchronize. Finish has entry/exit fences and the stager then retires graphs (graph.cpp:15935+, stager.cpp:678). Time these existing scopes with steady_clock; add **no GPU events, fences, tensor reads, or kernel callbacks**.

## Minimal implementation shape for review

Use existing `LUCE_DS4_TIMING`, sampled once at cohort begin. Add one fixed owner-thread accumulator to coordinator Impl, not per-request dynamic records. Fixed uint64 counters hold elapsed nanoseconds and call counts for prepare, packed build, allocation, compute, finish, retirement, advance/commit, step wall, begin/setup and terminal cleanup. Record executed member rows, packed rows, prepared/joined calls, KV-only/pruned calls, yields, status and cancelled member mask; these denominators prevent interpreting pruned layers as forty full FFNs. Keep scalar min/max position and configured/member counts for scope. No per-layer/per-band logs or request identifiers are necessary for the first measurement.

Pass a **fresh** DeepSeek4StepTelemetry per prepare/serial-KV invocation and finish invocation, merge once into a single detail accumulator. The synchronous call owns this stack object; neither reader threads nor asynchronous GPU work retain its address. Detail counters are nested diagnostic CPU-wall spans, not an additive phase partition. In particular attn_compute_us measures the graph_compute host call and can exclude later queued execution, while prepare_wall includes completion and boundary copies. Finish hc_post_ffn_us starts after graph building and input copies, so it cannot substitute for finish_wall. Existing total_us and HC enclosing/detail counters overlap and must not be added together.

For mutually exclusive accounting, the coordinator step wall equals its measured nonoverlapping outer spans plus a residual control interval. Packed graph metadata setup, snapshot/admission, histogram diagnostics (normally disabled), and otherwise unclassified work belong to control, not silently to GEMM. Allocation and graph construction remain separate from compute. Begin/setup, terminal publication/cleanup, scheduler gaps, and request residency are separate scopes; sum(step_wall) is not HTTP wall time. Existing finish redundant entry fences remain unchanged.

## Engram readiness is not a blocking call

The cohort scans reader readiness before opening a layer scope and immediately returns Yielded on not-ready (stager.cpp:889). Timing that tiny ROCTX range only measures polling. Keep (a) polling-call wall/count and (b) one owner-thread readiness-delay interval, opened on first not-ready and closed when the next step finds **all** required readers ready. Repeated yields do not reopen it. This interval can include time spent serving other engine work and scheduler latency; label it `engram_readiness_delay_wall`, not disk time, GPU idle, or exclusive phase time. Do not add it to step-wall phase closure. On cancellation/failure close as censored readiness delay; do not infer a completed read. The asynchronous reader itself must not write the coordinator accumulator.

## Ownership, completion and output

The coordinator has one owner thread and one generation; no atomics or global registry are needed. Keep a fixed last-report value and a once-only finalized flag in Impl. Finalize on success/failure/cancellation before reset clears member/request state; preserve partial counts/status on error paths which call reset internally. A value-returning or const snapshot getter lets `deepseek4_seq_engine.cpp:900–912` publish one bounded report after terminal cleanup/publication; do not let destructor/reset print duplicate reports. No sink pointer may survive the synchronous call or retain leases, tensor owners, or a cohort generation. Report cancellation distinctly, not as successful throughput.

Adding fixed fields changes admitted CPU control bytes: `control_payload_bytes()` already includes sizeof(Impl) (stager.cpp:1039), so update/re-run the existing control-owner metadata proof in the later implementation gate. No new device/pinned allocation or graph workspace is required. The report should explicitly state `clock=steady CPU wall; GPU busy not measured; profiling disabled`; retain runtime/config hashes and request token counts in the external benchmark receipt.

This design does not establish why a profiled run uses more CPU or lower observed GPU clocks. The motivation is to measure coarse synchronous phases without rocprof queue interposition, not to infer causality from sampled clocks or normalize historical traced throughput.
