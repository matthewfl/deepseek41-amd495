# Decode-only SDK selected-region tracing

The existing local rocprofv3 supports `--selected-regions true`, controlled by
`roctxProfilerResume(0)` / `roctxProfilerPause(0)`. The qualifier's private
`--profile-decode-only` option requires `--profile-sdk SDK --profile-mode kernels`.
It adds `--marker-trace true --selected-regions true`, which preloads the correct
SDK ROCTX library, and sets `LUCE_DS41_PROFILE_DECODE_ONLY=1` after environment
sanitization. Ordinary marker ranges remain disabled, and HIP/HSA API tracing is
not enabled. SDK profiles remain ineligible for headline qualification.

The optional native region surrounds the existing synchronous DSpark session
step, including its cleanup. It admits only sessions whose initial committed
position is at least 65,536; warmup and all prefill are outside the selected
regions. It covers every step of cold 64K and continued 64K decode, plus any later
eligible diagnostic requests. Initial position is immutable session state,
not a token-count heuristic that changes mid-session. Exceptions and early
returns pair pause through RAII, after other step-local cleanup. Explicitly
requested profiling fails if control symbols cannot resolve, resume fails or
pause fails. Warmup validates symbols before the expensive 64K request. Normal
execution uses cached empty callbacks: no preload, environment mutation, file
polling, GPU synchronization or trace-control calls are introduced.

A model-free fixture executed three distinct kernels with synchronous completion:
prologue outside, middle inside, epilogue outside. The actual SDK kernel CSV
contains exactly `profile_selected(int*)`; all three executed (final integer 7).
The missing-preload case fails with the diagnostic
`decode-only profile requires SDK ROCTX control preload`. Separate CPU checks
cover disabled behavior, normal scope exit, early return, exception unwinding,
missing callback and failed resume. Qualifier policy tests reject unsupported
SDK/mode combinations; existing analyzer tests pass.

During a 2-second idle interval while collection was paused, process CPU was
0.000033 s with SDK versus 0.000036 s without SDK; wall times were 2.000410 s and
2.000391 s. These are single idle samples, not proof of zero overhead while
prefill kernels execute, nor a forecast of profiler effects during decode.
The SDK is loaded throughout the process; active selected regions still have
instrumentation overhead. A fresh trace must use actual native monotonic summary
bounds and inspect collection coverage. No full target was loaded for this test.

Reproduce against stable existing native libraries:

```sh
python3 tools/check_decode_profile_region.py --sdk SDK --build build/server \
  --output NEW_OUTPUT_DIRECTORY
```

The helper takes the campaign flock for its one-TU builds and bounded runs.
Exact commands, binary hash, selected kernel and idle samples are in `proof.json`;
raw logs remain in `~/.cache/ds41-runs/decode-only-region-smoke-v1/`.
