# Current-build four-fresh128K marker profile: ready, not launched

Prepared `/home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1`. No build or GPU/server launch. Main build18685 contains production Q2 repaird39802f; `git diff d39802f..HEAD -- runtime` was empty before snapshot. Copied immutable server and all four GGML shared libraries; hashes included. LD_LIBRARY_PATH/ldd verification resolves every GGML dependency inside this snapshot. System ROCm libraries remain unchanged. Scripts pass Python syntax checks, and ServerConfig.check_inputs passes. Original401408capacity/four slots/chunk2048 TOML is byte-identical to the completed128K baseline. No guard, cache, precision, expert, arena or power policy change.

One actual full HTTP run is planned: four diverse fresh131072-token prompts, prefill-only,3600s workload deadline AFTER900s readiness deadline; no ten-minute workload cap. Existing authenticated-native controller saves initial/final metrics, prompt completion results and maps, rejects ordinary fallback/non2048 preflight, requires actual four-member formation, then stops ONLY its authenticated native. Native and SDK/GDB wrappers must all reach terminal before another run. Profiled TPS is not an unprofiled improvement claim.

Installed SDK7.14 CLI source supports `--selected-regions` only around actual Resume/Pause calls and `--collection-period` by wall-clock delay/duration. Current runtime only supplies Resume/Pause for decode-only profiling, not absolute-position prefill windows. Kernel include/iteration filters concern counters/ATT, not a general position-qualified kernel trace. Avoid approximate startup-time windows or runtime feature changes: collect full `--kernel-trace --marker-trace`, with LUCE_DS4_ROCTX=1 and decode-only=0, then offline-slice marker work_id=position. Roster dump is explicitly OFF (existing hook captures only first layer8/position>=2048, not late distributions).

Prior16K output was134.8MB; crude8× extrapolation is1.08GB, not a bound. About256GiB disk was available at planning. Monitor process memory/disk without changing runtime policy; profiler allocation still participates in genuine physical admission. Any admission/trace failure is a failed diagnostic, not permission to bypass safeguards or truncate workload. No bulk/raw ATT or hardware counters are enabled during this whole-run trace.

Launch after parent releases the GPU/build window (do NOT rerun snapshot.py):

```sh
python /home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1/launch.py
```

In a separate controller process, concurrently:

```sh
python /home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1/control.py
```

Launch holds the inherited exclusiveGPUflock; controller intentionally shares that serving transaction, without taking a second lock. There is no timeout wrapper killing the server at ten minutes. Scripts preserve the proven v2 GDB/SDK launch and prior128K driver/corpus. Labels/output paths are128K throughout. Expected files: server.log, SDKcohort-prefill128k4_{kernel,marker_api}_trace.csv, control128k/summary.json, initial/final metrics and clean terminal receipts. Clock brackets calibrate SDK CLOCK_BOOTTIME versus HTTP CLOCK_MONOTONIC before/after.

Offline `analyze.py` is already adapted to control128k and128K trace names. Reuse phase attribution on markers and compare same-width bands at positions0,65536,126976; report final129024 separately because cone/tail work can differ. Preserve per-layer/membership/active rows, native/compact classes and Engram readiness. No linear16K→128K family scaling or inferred all40FFN layers. Marker-position attribution is available; route histograms/payload identities are NOT exported by this plan and require a bounded follow-up only if phase results make them necessary. Current-bin numerical operator fixes mean the new run is an updated instrumented baseline, not a causal A/B attribution of one microkernel patch.

The architecture decision and Amdahl bounds are in `docs/design/prefill1000-architecture-decision.md`. The present evidence gap is actual128K phase distribution. No optimization decision or1000TPS claim precedes this full measurement.
