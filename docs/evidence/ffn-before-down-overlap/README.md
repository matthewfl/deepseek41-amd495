# Before-down delayed-attention control: negative

One bench-only event seam was added after native-hidden conversion and before compact down in the **actual complete mixed FFN host producer**. The same backend/binary records the same precreated event in every arm. Mode0 runs attention after complete FFN; mode1 starts immediately; mode2 waits on the before-down event, submitted after the whole FFN has been enqueued. Timing starts before the entire FFN and ends after both streams complete. No kernel arithmetic, tensor ownership, format tables, or routing journal semantics changed. The hook is absent unless the private compile macro is defined; it is not intended for serving integration.

| Attention members | Serial mean ms | Immediate mean ms | Delayed mean ms | Serial/delayed |
|---|---:|---:|---:|---:|
|1|316.528031|313.328018|316.617325|0.99972×|
|4|374.153290|382.393341|400.002625|0.93538×|

Two windows per arm, ordered serial/immediate/delayed/delayed/immediate/serial. All are unprofiled and exceed150ms. Four-member delayed windows394.385/405.620ms are both slower than serial373.822/374.484ms. Immediate timings are noisy. No confidence interval or universal optimal-scheduling claim is made. This **does not support the proposed down-phase overlap mechanism**; no further tuning, trace, or production integration follows this control.

All modes passed full bitwise output/shared/norm/routes/journal comparisons, finite/nonzero validation,128independent FP64 attention spots, and full source/weight immutability checks. Actual bank peak15,055,470,592bytes is identical to the previous control; all tickets returned to zero after actual free. No MAX credit or new scratch was used. Two separate backend contexts/streams and one provider/bank were retained; eager replay/capture remain disabled. Server-compatible blocking-wait policy was configured before initialization. No clock or power setting changed.

The paired current-main backend is from coherent build97382/source31c025ca; subsequent root changes are documentation/bench only. Relative to frozen bfb, existing runtime headers are unchanged; runtime deltas are timers/HC mirror names and default-off HC-Lt. `plan.json` pins every linked object and library. The fixture compiles its own bfb graph source and the link map excludes the archive graph object, as previously qualified. The private MMB device code has **identical complete .text and .note bytes** to the current baseline MMB object, proving unchanged device instructions/resources. The exported private setter resolves via dlsym; all four GGML DSOs resolve to the paired private runtime.

Authoritative build33614=0 and GDB11930=0; no retries. Both shared locks released. Artifact root `/home/llm-server/.cache/ds41-runs/ffn-before-down-overlap`. Reproduce preparation with `bench/prepare_ffn_before_down_overlap.py`, then execute generated build/run scripts under both shared locks; compilation is one MMB TU plus one host fixture. Do not run while another GPU/build owner holds the locks.

Scope remains synthetic learned routes (9425/49152native), official native weight payloads, deterministic compact/shared/router inputs, four distinct current fused64 attention graphs. It is not full PREP, not current whole-model version authentication, and not production admission/performance evidence. No delayed trace was collected, so the regression is not assigned to a particular memory/compute scheduling cause.

The private event-hook and three-mode fixture source checkpoint is `7503743d` on `perf/ffn-attention-frozen-current` in `/home/llm-server/ds41-ffn-attention-overlap`; it is deliberately absent from serving source. The preparation script expects that private source and the paired build objects described in plan.json. Preserve the qualified artifact directory; use a separate output directory for any future reproduction.
