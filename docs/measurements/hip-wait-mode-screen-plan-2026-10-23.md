# Bounded HIP wait-policy diagnostic (initial preparation)

Subsequently executed: see [bounded screen results](hip-wait-mode-2026-10-23/README.md).

`bench/hip_wait_mode.cpp` is a standalone HIP source with no backend/model changes. Each fresh process calls `hipSetDeviceFlags` as its first HIP API, selecting Auto, Spin, Yield or BlockingSync, and records the flags returned by `hipGetDeviceFlags`. Installed HIP documentation says Auto uses a heuristic and BlockingSync is a Yield synonym on ROCm; source defaults alone do not establish actual CPU behavior.

The same64MiB two-buffer memory/ALU kernel runs32 times per stream-synchronized round,128 measured rounds by default. Optional third argument chooses exactly8 (default) or128 FMAs per element to contrast bandwidth and compute pressure; keep that value fixed across wait modes. Optional second argument permits up to512 rounds for longer power windows. Eight initial kernels warm the allocations before measurement. The measurement includes host submissions and stream waits, but excludes allocation/initialization. It records CLOCK_MONOTONIC bounds, process user/system CPU time, host wall time, summed HIP event time, and a validated result. Timing events do not themselves use BlockingSync flags. The fixture deliberately isolates wait behavior; its GPU work and CPU launch pattern are not a DS41 performance prediction.

If fresh full-model CPU profiling justifies the screen, compile once and run modes in separate serialized processes under the shared GPU lock. Use existing raw power monitoring over these monotonic bounds to compare socket/GFX/core power and clocks. Repeat in reversed mode order if an initial difference is material. Do not infer power saving from CPU-time reduction alone, or infer model TPS from this synthetic loop.

```sh
hipcc -O3 --offload-arch=gfx1151 bench/hip_wait_mode.cpp -o /tmp/ds41-hip-wait-mode
/tmp/ds41-hip-wait-mode auto
/tmp/ds41-hip-wait-mode spin
/tmp/ds41-hip-wait-mode yield
/tmp/ds41-hip-wait-mode blocking
```

The commands above must be wrapped in the shared exclusive GPU lock. As of this source leaf, compilation and execution are intentionally deferred until the active full-model profile is terminal. No timing or power outcome is claimed.
