# Current128K CPU wait/power attribution audit

Source-only/read-only audit during the ongoing four128K profile. No GPU execution, build, attach, profiler retry, settings change or interruption. Root retains validated power samples/perf-denial evidence in eac404ee. This audit does NOT identify the hot threads' functions or attribute power loss to production.

## Existing wait policy and prior control

`runtime/src/common/hip_wait_policy.h:31–49` applies and verifies `hipDeviceScheduleBlockingSync` before backend/model initialization when LUCE_DS41_HIP_BLOCKING_WAIT=1; preserves all other device flags. Its source explicitly does not change SDK/HSA polling policy. `tools/server.py:198` already enables this policy. Current native environment confirms it is1, with OMP_NUM_THREADS=32. The installed `/opt/rocm/include/hsa/hsa.h:2052–2056` documents wait state as a HINT: the runtime ultimately chooses the actual state, so blocking configuration alone does not prove all helper threads sleep.

Prior maintained `bench/{hip_wait_mode.cpp,run_hip_wait_modes.py}` executes16 fresh processes, paired auto/yield/spin/blocking controls at8/128FMAs,128rounds×32kernels, identical64MiB inputs, ordinary events and hipStreamSynchronize, finite output checks. Artifact: `~/.cache/ds41-runs/linear17-hipwait-abba/{runs.jsonl,summary.json,power-metrics.jsonl}`. Exact summary means:

|FMAs|mode|CPU core equivalents|HIP event seconds|
|---:|---|---:|---:|
|8|auto|1.834420|2.371224691|
|8|yield|1.831787|2.367056587|
|8|spin|1.833164|2.349078754|
|8|blocking|0.885706|2.319027088|
|128|auto|1.843914|3.313647668|
|128|yield|1.836928|3.154568346|
|128|spin|1.836417|3.094828492|
|128|blocking|0.889510|3.150059421|

This demonstrates reduced process CPU in that small unprofiled workload, not elimination of runtime CPU or a major GPU speedup. Runs are short and telemetry is temporally smoothed; no causal watt/frequency inference or full-serving comparison follows. Current server already uses the qualified blocking mode, so blindly repeating wait flags is not justified.

## Source paths that can own CPU time

- `ggml-cuda.cu:5350–5360` backend synchronization invokes HIP stream synchronization on compute/side-copy streams. Coordinator prepare, packed compute, finish and retirement use real completion fences; blocked inference is not evidence that all its CPU work is unnecessary.
- `runtime/src/engine/luce_engine.cpp:31–48` creates ONE serving thread for the concurrent scheduler. `scheduler.cpp:1465–1472` sleeps1ms when awaiting owned work without ready output. `deepseek4_seq_engine.cpp:988+` handles phase handoff/retirement rather than an unqualified polling loop.
- `expert_registry_worker.cpp:60–80` uses a100ms condition-variable wait. `common/tensor_file_reader.cpp:144–147` joins its temporary parallel loader threads before returning. Such joined threads cannot themselves explain persistent post-load TIDs.
- `common/blocking_row_pool.h:61–70` caller waits for actual row work using pause/yield; worker at94–108 polls65536 rounds then condition-variable waits. HC uses this pool (`deepseek4_graph.cpp:6000`), default up to8 workers; repeated real jobs can create CPU activity, but the four observed threads are NOT attributed to it.
- Actual build enables GGML_OPENMP; the custom GGML non-OpenMP polling loop at ggml-cpu.c:3390–3460 is excluded. OpenMP graph execution at3634+ and loaded libgomp are alternative worker owners; no libgomp spin-stack evidence was collected. Loader-created lifetime alone does not distinguish OpenMP, runtime or SDK helpers.

## Current observations and limits

Root's168s observation reports about5CPU cores: startup TID365453~0.998, inferred serving TID366096~0.994, and startup TIDs365542–545~0.726/0.721/0.711/0.696. All six `/proc/.../comm` values are simply ds41-server. Loaded maps include HIP/HSA, SDK and libgomp; maps establish presence, not ownership of particular threads. Exact function attribution remains UNKNOWN. In particular, the four early-created hot threads could be instrumentation or libraries; this is not evidence for a production engine defect or avoidable power expenditure.

Root's ABI-validated30sample window reports socket median53.925W, graphics22.754W, CPU-core14.393W and graphics1505.5MHz; longer process/GPU logging approximately53.946W/1.517GHz. These are observational, smoothed measures under unchanged balanced mode. Raw WMMA's43.5TF/s at reported~2.1GHz cannot be subtracted from serving kernel rates at~1.5GHz as a same-clock idle budget; neither clock sample establishes a new absolute hardware roof. CPU-core watts are not assigned to the engine or to polling without function/energy evidence. No power setting recommendation follows.

PMU attach attempts were already denied and are not retried. No current stack was obtained, and no CPU function percentages are claimed. Wait-environment tuning is closed pending the actual full-profile phase distribution and any separately justified future attribution. The current long run remains undisturbed.
