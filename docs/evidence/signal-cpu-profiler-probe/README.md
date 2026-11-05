# Signal-based CPU profiler capability

`perf record -e cpu-clock:u` was denied even for a child process. Installed GNU gprofng clock sampling works without changing kernel settings: both a CPU probe and the actual GGML/HIP Q_B fixture completed normally, with all full-output and FP64 checks intact. The GPU probe ran under the shared lock and used the frozen backend libraries.

The short profile records quantization, libhsa/HIP and GGML synchronization stacks. It proves collection/unwinding is usable with this HIP fixture, not that these setup-dominated samples explain the server gaps. Next collect the actual server owner thread during bounded four-stream prefill, with API/marker timing to locate samples relative to inference rather than initialization. gprofng sampling perturbs CPU execution; results are diagnostic, not an uninstrumented TPS benchmark. No root package or permission change is needed for this path.

Receipt, function table and quality log are retained here. Raw experiment remains in `~/.cache/ds41-runs/parent-cpu-profile-probe/qb.er`.
