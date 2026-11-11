# Equal grouped GU: compiler control loses

The bounded equal-work eight-expert control completed normally under GDB and
the shared GPU lock. Production remains unchanged. This rejects this specific
generated schedule, not Triton as a whole or every future grouped algorithm.

Both arms consume the same eight distinct IQ2 gate/up payload pairs, BF16 input,
per-expert randomized source-row permutation, destination order and128 routes
per expert. Both produce the complete clamped SwiGLU/BF16 hidden edge. No
intermediate global BF16 weight materialization is used by either timed arm.
All source, oracle, output and module owners remain resident for both arms.
The baseline loads the exact c382 production code object through HIP's module
API; no production source recompilation or substitute kernel is involved.

|Arm|Median complete GU ms|Useful dot TF/s|
|---|---:|---:|
|Production cached-selector,128×128 tile|2.45461|19.6848|
|Triton generated,64×64 tile|5.35358|9.0254|

Eight windows use ABBA/BAAB order with160 calls each after30 alternating warm
calls. Recorded windows last0.371–0.870seconds; none are claimed as a multi-second
thermal steady-state control. The large slowdown occurs in every paired window;
no GPU ATT pass, tuning sweep or full model run follows from it.

All188,743,680 decoded BF16 words match independent CPU decoding. Each arm's
2,359,296 hidden words passes a full finite/NMSE comparison before and after
timing (both approximately7.962e-8); repeated results are bitwise stable within
each arm. Every allocation has256-byte prefix/suffix redzones. All guards and
all immutable input/metadata payloads pass. The shared fixture builder reuses
the independently FP64-screened CPU reference from the single-expert control;
this grouped test does not claim a new full FP64 matrix oracle.

## What this says about scheduling

The64×64 generated grouped tile has no private memory or spills, but it covers
one-quarter the output area per CTA. At N128, it repeats gate/up decode for two
query tiles instead of one. Its smaller register/LDS allocation therefore did
not yield a useful throughput advantage. This is source-level repetition,
not a physical DDR traffic or causal attribution measurement.

One compile-only control restores128×128 output reuse with the same BF16/F32
arithmetic and single-stage compiler settings. That lowering requires1004
private bytes/thread and434 VGPR spills. It was not launched. This provides
a concrete resource obstacle to restoring production reuse in this direct
Triton expression; it is not a measured performance result or proof that a
different compiler layout cannot solve it.

The next architecture needs both reuse and a bounded decoder/operand live set.
Simply switching to a compiler-generated fused expression has not provided
that combination, despite preserving the numerics. No production integration
or further parameter sweep is justified by these results. The actual four128K
HTTP baseline remains569.632TPS and the1000TPS objective remains unmet.

The driver is `bench/check_triton_grouped_gu.py`; it reuses the direct HIP module
loader and independent fixture builder in `bench/check_triton_iq2_gu.py`.
Numerical/timing receipts, resource counts and normal GDB termination are
retained here. The server service remained inactive throughout.

```sh
OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 flock ~/.cache/ds41-gpu.lock \
  timeout 120s gdb --return-child-result --batch -ex run \
  -ex 'thread apply all bt' --args ~/llm-lab/envs/vllm/bin/python \
  bench/check_triton_grouped_gu.py /tmp/gu-grouped-unique
```
