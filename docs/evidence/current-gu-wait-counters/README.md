# Current production GU: warmed wait-state counter sample

A bounded counter capture completed normally on one warmed production GU
dispatch. No candidate kernel, model load or runtime integration was added.
The counter sample is from the equal eight-expert synthetic fixture, with the
exact c382 production code object, randomized source-row gathers and the
canonical BF16 hidden edge. Complete CPU output checks,188,743,680 exact decoded
weight checks, immutable-input checks, repeated outputs and all redzones pass.

The CSV has672 matching production dispatches; the selected dispatch104 is
matching ordinal64. It has144 CTAs (grid4608×8×1 threads),256 threads/CTA,
55,296B LDS and zero scratch. All four counter rows join to that dispatch's
kernel, correlation ID and exact timestamp interval. This is a whole-dispatch
counter observation, distinct from the earlier four-wave sampled ATT trace.

|Counter|Raw value|Ratio to SQ_WAVE_CYCLES|
|---|---:|---:|
|SQ_WAVE_CYCLES|1,181,489,683|denominator|
|SQ_WAIT_IFETCH|17,055,115|1.4435%|
|SQ_WAIT_BARRIER|81,359,272|6.8862%|
|SQ_WAIT_CNT_ANY|201,628,609|17.0656%|

Ratios use the cached AMD rocprofiler-compute gfx115x wait-state formulas.
Their scope is aggregate wave lifetime, **not global GPU wall utilization**.
Categories are not summed, their complement is not called arithmetic busy,
and wait-counter values are not assigned exclusively to DDR, LDS or codec work.
The2.86636ms profiled dispatch is not an untraced performance sample.

Instruction-fetch wait is small in this fixture and does not supply a credible
large instruction-cache-prefetch opportunity. Barrier/dependency observations
remain consistent with the retained operand/stage-frontier traces, but do not
identify a safe independently removable stall or justify another barrier patch.
Counter/dependency wait may coexist with work in other waves and previously
issued operations. The existing negative prefetch/producer controls remain
relevant; no new geometry sweep follows from these numbers.

## Capability and runtime limits

The SDK defines these four counters for gfx1151. Its specifically named
`SQ_INST_CYCLES_VALU_WMMA` and `SQ_INSTS_VEC32_VALU_WMMA` counters apply only
to gfx1250; generic MFMA and active-VALU counters do not fill that gap here.
Thus this capture does not measure WMMA-pipeline utilization. No unsupported
counter IDs were programmed or inferred from another architecture.

Actual mapped runtime identities and hashes are retained: HIP is the installed
7.2 library, while HSA, profiler and AQL provider come from the cached7.14 SDK
overlay. This is the recorded profiling environment, not a claim of identical
runtime libraries to every historical untraced result. All numerical checks
passed in this environment; timing is not transferred to the serving baseline.
The generated comparison arm also runs in the surrounding fixture, but its
profile-perturbed timings are not reused as new performance evidence.

The shared GPU lock and120-second deadline enclosed the run; GDB inferior
1039118 exited normally and the driver returned0. Full trace/log hashes are in
analysis.json; original files remain in
`~/.cache/ds41-runs/current-gu-wait-counters-v1`. No root action was needed.
Production remains569.632TPS and the1000TPS goal remains unmet.

Reproduce integrity/ratios offline:

```sh
python3 bench/analyze_gu_wait_counters.py ~/.cache/ds41-runs/current-gu-wait-counters-v1
```
