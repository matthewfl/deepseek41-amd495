# Bounded fresh-process HIP wait-mode screen

BlockingSync reduced actual process CPU use by approximately one core, while Yield did not. No consistent wall-time/headroom gain was established, so no production wait-policy change is recommended from this screen alone.

The standalone fixture built once under the exclusive GPU lock and ran16 fresh processes in44.239s summed GPU event time (no model). For each8/128 FMA setting, the fixed order was Auto/Yield/Yield/Auto, then Spin/Blocking/Blocking/Spin. Each process measured128 batches of32 identical64MiB input/output kernels, with one stream synchronization per batch. Every process validated its output and exited0. Raw264-byte gpu_metrics data was sampled at1Hz; decoded power offsets match the existing local monitor. Power samples are joined to CLOCK_MONOTONIC bounds, excluding the first250ms of each measurement.

Means of two runs; power means have only4–6 samples per group:

| FMAs | Policy | Wall(s) | GPU events(s) | CPU core equivalents | Core power(W) | GFX clock(MHz) |
|---:|---|---:|---:|---:|---:|---:|
|8 | Auto |2.3730 |2.3712 |1.834 |8.25 |1877 |
|8 | Yield |2.3690 |2.3671 |1.832 |10.97 |2014 |
|8 | Spin |2.3507 |2.3491 |1.833 |9.53 |2165 |
|8 | Blocking |2.3369 |2.3190 |.886 |7.18 |2253 |
|128 | Auto |3.3160 |3.3136 |1.844 |6.38 |1800 |
|128 | Yield |3.1566 |3.1546 |1.837 |6.97 |1816 |
|128 | Spin |3.0967 |3.0948 |1.836 |7.01 |1895 |
|128 | Blocking |3.1776 |3.1501 |.890 |4.03 |1829 |

Blocking versus its paired Spin controls reduced measured core power by~2.35W/2.99W, but wall time changed−.6%/+2.6% for8/128 FMAs. Socket power stayed near53.6W in these pairs. Short windows, sensor averaging, startup/ramp effects (especially the first Auto8 run), and within-pair timing variation preclude a robust causal GPU power-gain claim. The installed HIP documentation describes BlockingSync as a Yield synonym, but the observed CPU behavior here distinguishes flags4 and2; the test uses observed behavior rather than treating documentation or returned flags as proof of waiting semantics.

Blocking also increases wall minus GPU-event time to~.140ms/.215ms per synchronization, versus~.013–.018ms for other policies. This is an observed synchronization-envelope difference, not an isolated API latency. Real DS41 performs many smaller waits/readbacks, so a CPU-power saving may trade against accumulated wake latency. The synthetic result does not predict model TPS and does not explain away SDK worker polling. A normal uninstrumented qualification with post-timing CPU profiling is the next useful evidence.

`runs.jsonl`, raw `power-metrics.jsonl`, `summary.json`, and source/binary digests are retained. No runtime, model, hardware mode or system power setting changed. The shared GPU lock was released immediately after all16 processes completed; analysis was CPU-only.

Reproduce using the compile command and lock-wrapped runner in `provenance.json`, selecting a fresh output directory. The runner refuses reused output, caps the aggregate process sequence at65wall seconds, and supports128 rounds by default (1..512 accepted for separate deliberately longer experiments).
