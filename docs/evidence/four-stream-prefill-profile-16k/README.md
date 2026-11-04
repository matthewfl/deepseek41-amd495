# Actual four-stream 16K prefill profile

Four fresh 16,384-token prompts, one output token each, configured capacity
401,408 per slot and four slots. The sequential 512-row stager remains the
execution path. This is an instrumented diagnostic, not 128K goal qualification.

The shared client interval was **300.866 s**, giving **217.824 fresh tokens/s**
for 65,536 tokens, with zero prefix-cache credit. All four requests completed.
The matching unprofiled control has not been measured; do not attribute the
throughput difference from the longer 128K baseline to a regression.

| Source-name category | Kernel seconds | Fraction of client wall |
|---|---:|---:|
| Compact expert gate/up |75.260|25.01%|
| Compact expert down |51.431|17.09%|
| Native FP4 expert kernels |50.862|16.91%|
| Expert grouping/input/combine |3.058|1.02%|
| Dense GEMMs, including shared/Engram roles |38.689|12.86%|
| Attention |35.425|11.77%|
| Conversions/dequantization |14.605|4.85%|
| Copy/fill |5.824|1.94%|
| Hyperconnections |5.566|1.85%|
| Normalization |3.605|1.20%|
| Indexer and selection |2.053|0.68%|

The union of GPU kernel intervals is **287.647 s (95.61% of wall)**; uncovered
wall is 13.219 s. This is occupied time, not arithmetic utilization or an
inferred critical path. Kernel-family sums can overlap. There are 1,200,708
kernel records in the clipped interval. Source names cannot cleanly separate
shared-expert, ordinary dense and Engram GEMMs.

This supports changing kernel geometry and shared weight work, rather than
expecting CPU dispatch cleanup alone to deliver a several-fold gain. Even an
idealized 3.2x acceleration of all expert FFN work would leave about 177 seconds
before other changes. That is only an Amdahl sketch, not a throughput forecast.

## Precision and lifetime finding

The native FP4 kernels perform real work: their source guards require active
format 4, and active higher-precision experts are published during the run.
The bulk operator reads the active mixed-format tables. However, the old
prefill lease tracks only preferred compact versions, and its capture kernel
hardcodes format 16 and does not count native routes. Consequently the saved
zero native-route counter does **not** prove compact-only execution. A follow-up
fix must retain the active versions and record the formats actually used.
Switching to compact-only arithmetic would change the served quality policy
and is not the proposed fix.

## Provenance and reproduction

`trace-receipt.json` records raw CSV hashes and the observed native library
paths. The corrected launcher preserves `/opt/rocm/lib` before SDK libraries;
the process maps confirm host HIP/HSA and the frozen GGML libraries. The first
SDK attempt omitted that ordering, failed baseline allocation before readiness,
and yielded no inference measurement.

The frozen runtime was built from `25bfd5f`; later source work cannot alter
its copied executable/libraries. `launch-receipt.json` distinguishes the build
source from the later launch checkout. Raw files remain under the receipt's
`raw_run` directory. Reproduce classification with:

```
python3 docs/evidence/four-stream-prefill-profile-16k/analyze.py RAW_RUN_DIRECTORY
```

`analysis.json` retains the exact top kernel names and family counts. The SDK
clock is assumed to be CLOCK_MONOTONIC using the platform convention; no fresh
clock-bracketing calibration was performed in this run. Treat fine boundary
attribution accordingly. No ROCTX graph callbacks were installed. Final replay
counters show zero captures/replays; configuration flags alone are not proof
that bulk prefill replay occurred.
