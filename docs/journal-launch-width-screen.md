# Ordered journal launch-width screen

This standalone model-free screen invokes the **unchanged** production `ds41_capture_paged_rows` kernel with 256, 512 and 1024 threads. It captures forty sequential launches into HIP graphs, matching the forty layer ordering rather than letting forty layer CTAs execute concurrently. Each journal is 47,344 bytes (384 experts, two 5,120-F32 sample records). No production launch policy is changed.

All q1–5 cases compare the complete resulting journal and every prefix-image byte against the existing 256-thread kernel, including invalid/duplicate expert IDs, zero route weights, mixed formats, sampling disabled, an invalid row, cadence32 and every-row-due cadence1. Nine trials rotate launch width order; each event interval contains twenty forty-layer graph launches after three warmups.

| Forty-layer component | 256 threads ms | 1024 threads ms | Difference ms |
|---|---:|---:|---:|
| q2 cadence32 | .407108 | .260920 | .146188 |
| q3 cadence32 | .516094 | .331636 | .184458 |
| q3 every row due | .839529 | .485928 | .353601 |
| q4 cadence32 | .625343 | .402394 | .222949 |
| q5 every row due | 1.285417 | .729449 | .555968 |

Cadence32 uses fixed positions with one due row per cohort; it does not reproduce a real chronological request's sample frequency. Counters evolve during repeats, but positions are intentionally held fixed. The invalid q1 case has no valid row and regresses by about 4 microseconds over forty layers. Every other measured state improves with 1024 threads.

The ordinary q2/q3 savings do **not** establish a 0.5–1 ms per-round lever. The older profiled ~1.75 ms journal budget must not be treated as wholly removable or directly substituted for these unprofiled component timings. No serving forecast or production promotion is claimed.

Commands (compile/run held the shared GPU/build lock, no models or settings changes):

```
/opt/rocm/bin/hipcc -O3 -UNDEBUG --offload-arch=gfx1151 -std=c++17 -Iruntime tests/runtime/screen_journal_launch.cu -o /tmp/screen-journal-launch
timeout 60s /tmp/screen-journal-launch
```

Terminal status was 0; all twenty exact-state cases passed. Raw results: `docs/evidence/journal-launch-width/screen.log`.

## Cold-cache chronological follow-up

Before each of forty ordered journal launches, a distinct kernel reads and writes a full 64 or 128 MiB allocation. Independent **external** captured HIP events bracket only the journal kernel; another interval measures only the sweep. Sweep times are not subtracted from a combined interval. Each launch-width graph owns separate events. Ordinary captured events initially returned `invalid resource handle` for elapsed-time queries; only the corrected external-event run completed and supplies the results below.

q2/q3 row positions advance chronologically across 33 cohorts at cadence32 (three warmups, thirty measured). Each width starts each cohort from identical counts/records and the corresponding advanced sample counter, then full journal/prefix-image bytes are compared. This is chronological position/cadence coverage, not replay of real request activations or retained historical record contents. Width order rotates every cohort.

| q | Sweep MiB/layer | 256 journal ms | 512 journal ms | 1024 journal ms | 256→1024 saving |
|---|---:|---:|---:|---:|---:|
|2|64|1.210920|.975721|.748440|.462480|
|2|128|1.537361|1.317241|1.084643|.452718|
|3|64|1.486921|1.216561|.894560|.592361|
|3|128|1.816044|1.555681|1.217761|.598283|

Values sum forty journal-only event intervals and are medians over thirty cohorts. Forty sweep intervals separately sum approximately 24 ms (64 MiB) or 45 ms (128 MiB), excluded above. Cache eviction makes the component meaningfully slower than the original cache-resident screen; a ~.45–.60 ms improvement is now plausible. External event nodes themselves add experimental overhead, and synthetic sweeping is not real FFN work, so this still does not establish serving gain. A narrowly scoped launch dispatch followed by maintained transaction tests and an ordinary qualification is needed before promotion.

The bounded corrected run exited 0; all chronological journal/prefix comparisons and all original twenty q1–5 state cases passed. Raw output: `docs/evidence/journal-launch-width/cold-screen.log`. Compile and run use the same commands above; the screen now includes both resident and cold-cache phases. No production launch change was made in this evidence leaf.

## Narrow production candidate and transaction validation

On gfx1151 only, typed adaptive FFN paged journal capture launches 1024 threads **when the prefix-images input exists**. Both q1 and batched q2–5 paths use the same selector. Other devices, paged captures without prefix images, and contiguous prefill capture retain 256 threads. Device identity comes from existing cached backend information, with no per-launch HIP property query, environment parsing or new scratch owner. The journal kernel, row ordering, atomic updates, sample selection and wire layout are unchanged.

An isolated `ds41-adaptive-ffn.cu` object was compiled with root native compile definitions and linked into an overlay backend; all other objects and the fixture binaries were used read-only from the root build. Compilation and tests held the shared GPU/build lock. The actual maintained paged target fixture passed under GDB in both modes:

* `DS41_ENGRAM_PREFIX_TEST=1`: q1 unsplit plus q2–5 actual prefix submission, suffix capture/replay, accepted-state comparison, cancellation and injected I/O failure with exact journals/rollback; normal exit PID 1866808.
* `DS41_PAGED_TARGET_64K=1`: position65,535, q3, retain0/1/3 and cancel, ratios2/128; normal exit PID 1867614.

Both GDB commands returned 0. Logs and exact overlay build/run scripts are archived in the evidence directory. No model/server was loaded. This validates correctness of the candidate; the cold-cache component result remains a ~.45–.60 ms opportunity, not a serving throughput claim.
