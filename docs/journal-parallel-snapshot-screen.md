# No-due parallel journal snapshots: exact but rejected

This isolated prototype changes no production code. For valid enabled samples at the proper 5,120/6 geometry and **no due valid row**, the original serial capture computes final counts/counter but skips snapshots. A second multi-CTA kernel copies unchanged full-wire snapshot images from the final journal, subtracting later valid rows' count/counter increments modulo uint64. Duplicate routes and native-format count increments use the original ID/weight/format predicates. Invalid snapshot rows remain untouched, as in the original. Due, disabled/malformed sample and unsupported geometry cases retain the original snapshot path; the second launch returns without writing. Existing first_row/prefix bounds and stable invocation owners are assumed, with no new staging, format or allocation.

Independent source review found no arithmetic/order blocker: same-stream sequencing makes final journal values visible before reconstruction, and the no-due predicate leaves only the sample counter mutable in the tail. Production leases would have to cover both launches; this prototype does not change any lifetime mechanism.

## Correctness and timing

The model-free screen compares the **entire** final journal and all prefix-image bytes against the unchanged original kernel for 60 cases: q1–5 × twelve states. Coverage includes zero route weights, invalid/out-of-range IDs, duplicate routes, native/compact formats, UINT64_MAX count/counter wrap, disabled samples, wrong magic, unsupported dimensions/route count, any-due fallback, invalid rows/request/slot identity, and first_row/prefix boundaries. Chronological q2/q3 cohorts advance positions/counter at cadence32; full bytes agree for all rotated variants.

Variants: 0 current 1024-thread original; 1 prototype 1024-thread serial update **plus** parallel-copy launch; 2 old 256-thread original. Hot timings include forty ordered layer launches. Cold timings use external captured events bracketing the complete journal operation (both prototype launches included), with a 64/128 MiB coalesced read+write sweep separately timed before each layer. Thirty measured cohorts follow three warmups; order rotates. Events are not subtracted.

| q | Sweep MiB | Current1024 ms | Parallel candidate ms | Difference |
|---|---:|---:|---:|---:|
|2|64|.584881|.619280|+.034399|
|2|128|.734840|.699480|−.035360|
|3|64|.684441|.720601|+.036160|
|3|128|.858762|.793881|−.064881|

The candidate also regresses hot cases and due/unsupported fallback because of its extra launch. These paired results do not support a meaningful serving gain; **reject the candidate and retain production behavior**. Absolute timings differ from the preceding width-only screen, so they must not be combined across runs or interpreted as a new hardware-independent lower bound.

Build/run under `/home/llm-server/.cache/ds41-gpu.lock`:

```
/opt/rocm/bin/hipcc -O3 -UNDEBUG --offload-arch=gfx1151 -std=c++17 -Iruntime -Iruntime/deps/llama.cpp/ggml/src/ggml-cuda tests/runtime/screen_journal_parallel.cu -o /tmp/screen-journal-parallel
timeout 90s /tmp/screen-journal-parallel
```

Terminal status was 0. Sources are `tests/runtime/{journal_parallel_prototype.cuh,screen_journal_parallel.cu}`; raw output is `docs/evidence/journal-parallel/screen.log`. No model or server was loaded. No production integration or further tuning is proposed.
