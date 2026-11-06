# Untraced CPU census closes the five-core lead

Read-only historical audit; no attach, model/GPU run, build or setting change. Both runs omit SDK and gprofng collection, retain GDB and sparse read-only sampling, and already use the qualified blocking HIP wait policy. This is not another wait-policy control.

Reproduce: `python bench/audit_untraced_cpu_load.py --output /tmp/untraced-cpu.json`. [audit.json](audit.json) records exact request/sample boundaries, all interval deltas, native process IDs, and SHA256 of each request summary, raw sampler output, launch receipt and sampler source.

| Run | Request monotonic start/end seconds | Samples | Covered seconds | Process CPU seconds | Mean cores | Median cores |
|---|---|---:|---:|---:|---:|---:|
| four128k-unprofiled-frozen-v1 | 181087.134834009–182004.529401928 | 61 | 900.199125 | 850.62 | 0.944924 | 0.943735 |
| four128k-selector-prepare-timing-v1 | 206188.004712304–207108.403771454 | 62 | 915.320508 | 877.60 | 0.958790 | 0.951880 |

Request bounds are earliest request start through latest request completion from the four-stream summary. Only samples fully within that window are retained; adjacent process samples provide `/proc/PID/stat` utime+stime increments, divided by Linux USER_HZ100 and elapsed monotonic time. No startup or child CPU is charged. Sample coverage is shorter than the request window because polling is approximately15s. Latest interval range is0.683798–1.050513 core equivalents. Its13–17 total threads are not a count of busy threads. Raw samples contain no per-TID counters, stacks or worker ownership.

The earlier [gprofng attribution](../profiler-cpu-attribution/README.md) provides a concrete instrumentation owner: 462.650 sampled CPU-seconds under `rocprofiler::internal_threading::TaskGroup::async → queue_interposition::write_interceptor → HSA`, about2.62746 core equivalents over176.082624s. The unresolved HSA internal function must not be assigned a precise wait implementation by nearest-symbol guesses. This was a different instrumented16K run, not an exact causal decomposition of either untraced run. It nonetheless supplies positive profiler-ownership evidence; the two untraced censuses independently show that the old roughlyfive-core load does not persist.

Native sparse request-window sysfs samples give medians: earlier97% GPUbusy /1.932GHz /53.896W `power1_average`; latest97% /1.949GHz /53.8295W. These are sparse, smoothed telemetry from the device's hwmon fields, not kernel-specific clocks or CPU-core power. Full counts/min/max and raw input hashes are retained. The sampler has **no decoded CPU-core power field**: the old traced14W CPU-core observation cannot be asserted to persist, nor can its absence be proven by device total power. No frequency/power correction, GPU hardware roof or throughput causal claim follows.

Decision: close the five-hot-core persistence hypothesis;14W CPU-core persistence remains unsupported rather than measured. Roughlyone process CPU core remains unattributed. Existing evidence cannot assign it to execution owner, embedding, Engram, OpenMP or HSA polling and does not establish avoidable work. A new host-spin campaign, wait-flag sweep or power change is not justified by these artifacts.
