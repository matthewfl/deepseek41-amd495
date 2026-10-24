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
