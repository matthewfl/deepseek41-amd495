# Physical DDR traffic: calibrated warm fixtures

The privileged run completed successfully. All six GPU children exited normally, their numerical/guard checks passed, all 48 programmed UMC slots were restored and read back successfully, and there were no journal errors. The calibration gate passed before any stage measurements were accepted.

The 64-byte/CAS interpretation reproduced known reads and writes at 512 MiB, 1 GiB and 2 GiB. The 8 MiB cache control produced only 0.0156% as much physical read traffic as logical reads, distinguishing cached requests from physical DDR traffic. System-wide idle traffic was at most 0.155 GB/s.

## Matched streaming control

|Control|Logical GB|GPU seconds|Logical GB/s|
|---|---:|---:|---:|
|read_512MiB|549.761|2.279820|241.14|
|read_1GiB|1099.517|4.573546|240.41|
|read_2GiB|2199.028|9.200573|239.01|
|write_512MiB|549.756|2.442071|225.12|
|write_1GiB|1099.512|4.891784|224.77|
|write_2GiB|2199.023|9.799330|224.41|

## What the stage results establish

See [measurements](measurements.md) for duration, separate read/write GB per call, combined GB/s and useful dot TF/s. The [raw receipt](receipt.json) retains snapshots, window bounds, child metadata, credentials, library identities and calibration evidence. The [analysis JSON](analysis.json) retains counter-window bandwidth bounds.

- FFN physical traffic is approximately 11–26 GB/s, far below the matched streaming-read control (239–241 GB/s). These warm fixtures do not saturate aggregate DDR bandwidth. Low bandwidth alone does not establish whether the limit is instruction issue, dependency latency, LDS delivery, occupancy or request concurrency.
- The real pinned, noncoherent expert allocation does not show a large traffic or timing penalty relative to ordinary GPU allocations. Differences in this single sequential pair are not an ABBA-qualified gain. Both payload banks were resident and immutable; activation scratch was held fixed.
- Q_B isolated GEMM uses about 41–42 GB/s and output-B about 27 GB/s, while attaining about 23 and 20 useful TF/s respectively. Charging conversions and result transport raises physical traffic and reduces useful TF/s. Changing the allocation backing does not resolve the dense gap.
- Existing instruction traces expose repeating packet-load/assembly and LDS dependencies in quantized FFN kernels. The new DDR evidence rules out aggregate streaming bandwidth saturation as the explanation for those warm-fixture delays. It does not rule out memory latency or cache/LDS delivery stalls.

## Limits and next decision

These are synthetic, repeated warm BIG-kernel fixtures with a fixed historical routing histogram. They are not a physical-traffic census of four real 128K streams, and do not include SMALL kernels, changing layers, adaptive publications or all server operations. UMC counters are system-wide and include host/background activity. No bandwidth rates are summed across stages. No production precision, power policy or implementation was changed.

The next experiment must target a measured dependency chain or wasted instruction work, not attempt to prefetch a hypothetically saturated DDR link. Candidate selection should use the retained instruction traces and charge codec/layout preparation plus output transport. A warm speedup requires a subsequent actual four-stream validation before changing the 569.632-TPS untraced baseline.

Reproduce analysis:

```sh
python3 tools/analyze_umc_profile.py docs/evidence/umc-calibrated-profile-v1/receipt.json --output /tmp/ds41-umc-analysis.json
```

The output must not already exist. No root access is needed to analyze the saved receipt.

## Review decision

Independent FFN and dense reviews agree that the measurement does not justify
a DDR-prefetch rewrite, an allocation-backing change or another default GEMM
algorithm sweep. The FFN review also rejected a proposed decoder-free replay
because existing held-K16/bypass traces already answer that causal question.
No additional GPU test was queued merely to reproduce known headroom.

A source-level dense dataflow opportunity remains: Q_B currently produces a
canonically rounded BF16 result, promotes it to an F32 graph edge, then the
attention packer performs F32 RoPE and stores F16. DS4.1 query-head RMS is
disabled on this path. A BF16 carrier with BF16-to-F32 register loads in the
packer could remove global promotion while preserving the current arithmetic
boundaries. This is a candidate, not an implemented speedup. Output-B differs:
its consumer performs F32 HC/residual arithmetic and cannot simply be converted
to BF16 math. Source ownership, type propagation and complete operator cost
must be checked before either change.

This opportunity alone cannot close the throughput gap. Conversion kernels
collectively occupy about 6.1% of the instrumented full-server wall time,
and eliminating all of them is not feasible merely by changing Q_B. The large
quantized FFN scheduling problem remains unresolved; measured headroom is not
a demonstrated deployable architecture.
