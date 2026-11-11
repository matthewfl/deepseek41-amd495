# Reassessing producer overlap after the selector change

One fixed compile-first control, not a tile/role sweep. The previous repaired
four-producer/eight-consumer common-barrier kernel lost to its paired reference,
and ATT showed consumers waiting for weight delivery. Those producers still used
the original eight-magnitude IQ2 decoder. Current production instead constructs
three BF16 magnitudes and selects/signs packed words. The prior producer issue
budget therefore cannot be treated as a measurement of the current decoder.

The new private fixture retains the previous repaired raw-packet prefetch,
384 threads, two K32 staging banks (61,440 bytes), common barriers and fused G/U
matrix accumulation. Only the producer's magnitude/selector implementation
changes. The matched K64 raw-G/U baseline now explicitly selects the **current**
cached-scale selector, current short-A matrix schedule and current compiler
flags. Comparing to an old canonical baseline would overstate any gain.

Generate with `bench/prepare_compact_gu_wave_specialized.py --build build/server
--output NEW --producer-prefetch --selector-producer`. Generation and compilation
do not launch GPU kernels. Artifact: `~/.cache/ds41-runs/current-selector-specialized-v1`.
The new option rejects combinations with other architecture variants.

## Gates before any GPU execution

Inspect both generated functions and resource metadata: no spills/private
storage, candidate LDS <=65,536 bytes and <=240 allocated VGPR words (the previous
qualified producer repair used 240). Establish that selector loads/permutes and
three magnitude constructions actually replace eight scalar weight rounds, and
that independent raw G/U packets precede dependent decode. No artificial resource
metadata, operand-precision change, aliasing hint or altered compiler target.
If lowering fails these gates, stop without a kernel run.

If those gates pass, preserve N97/64/128 full raw-G/U comparisons, finite outputs,
64 independent CPU-decoded FP64 spots per case and original error bounds. Make
all numerical cases complete before timing. Snapshot inputs/weights/IDs and guard
outputs before introducing a new runner. Run under GDB and the shared GPU flock,
with a bounded process timeout. A performance eligibility gate is >=1.25x
complete raw-G/U speedup against the current-selector arm, positive in both
ABBA round directions after matched warmup and >=one-second windows. Do not
integrate or run a full model on the basis of old 150-ms harness windows.

Even passing raw-G/U timing would require final DS4 clamp/SwiGLU/BF16 output,
complete mixed FFN and actual four-stream validation. Production stays unchanged.
The experiment's purpose is to test a known producer imbalance with a materially
changed decoder, not to infer performance from occupancy or low DDR traffic.

## Compile result

The complete private translation unit compiled successfully in 45.94 seconds.
Both arms have zero private allocation and zero spills. Candidate logical VGPRs
are 232 versus baseline 254; using the gfx1151 physical allocation granularity
these correspond to 240 and 264 words. See AMD's
[RDNA3 register-allocation description](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf).
This does not establish achieved occupancy.

Generated initial producer code issues eight raw b64 G/U packets and eight b32
headers before its first VMEM completion wait. Across initial and loop producer
bodies it contains 48 rounding add3 operations with the RNE constant and 64
packed permutes: the intended three-magnitude representation is emitted.
Candidate shared memory remains 61,440 bytes versus baseline 55,296. The frozen
module SHA256 is `320b95762695dabf6aaae66ca7039a64bd9f82b18089035334de40664a317940`.
[Resource receipt](resource-gate.json) records source/module identity and scope.

**No GPU kernels have run for this candidate.** Before execution, the small host
must enforce all numerical cases before any timing, guard/snapshot owners and use
longer matched timing windows as specified above. The generated historical host
is only a source for the oracle; its default interleaved 150-ms timing protocol
is not qualified for this experiment. No model load, production edit, new TPS
result or further architecture variant follows from compilation.

## Completed small numerical and sustained timing result

The guarded module-only host loads the frozen paired code object directly. All
N97, N64 and N128 numerical cases complete before any timing: each compares both
4,194,304-word raw output planes bit for bit, checks finite written elements and
untouched poisoned tails, and evaluates 64 independently CPU-decoded FP64 spots.
Worst normalized squared error is 6.258e-11 and worst absolute spot error
1.068e-5, within the original bounds. All eight guarded allocations and four
input/weight/ID snapshots pass. Numerical-only GDB and the later timed GDB
inferiors exit normally. Actual library mappings and pinned files pass; the
server service remains stopped. No model load or power-mode change occurs.

After three-second warmup per arm, both ABBA rounds regress. Every event window
lasts at least one second; some repeat a batch to meet that duration. Arithmetic
means of the four per-arm window rates are used for the receipt below, preserving
the historical host's separate median summary in the raw log.

|Fixed 256-tile raw paired GU|Current-selector K64|Selector producer K32|
|---|---:|---:|
|Mean window ms/call|3.9514|5.7968|
|Useful dot TF/s|21.74|14.82|
|Baseline / candidate|1.0000|0.68165|

The two round ratios are **0.67322** and **0.69020**. The >=1.25x eligibility gate
fails decisively. Rechecking complete outputs and all owners after timing also
passes. The original host's median reports 3.9346/5.7593 ms; that small estimator
difference does not change the conclusion. Telemetry raw bytes and timestamped
stdout are retained under the host artifact; they are not hardware-ready or
matrix-utilization counters.

**Close this fixed candidate without another geometry, full FFN, or full-model
run.** The selector change made this a legitimate missing control, but does not
rescue the old dedicated-producer organization. The newer baseline also benefits
from that decoder. This is evidence against this particular common-barrier
pipeline, not every asynchronous algorithm or a universal hardware ceiling.
No production kernel changes are integrated. The qualified server baseline
remains **569.632 total fresh prefill TPS**, with the 1000-TPS target unmet.

Reproduce preparation with `bench/prepare_current_selector_specialized_host.py
DEVICE_ARTIFACT --output NEW_HOST --compile`, then run
`bench/run_current_selector_specialized.py NEW_HOST`. The runner holds the GPU
flock, caps each GDB process at 120 seconds, executes numerical-only qualification
first and validates the original numerical/ownership gates before timing. All
inputs are generated locally. The original fixture's `total_device_bytes` print
is tensor payload accounting; add 4,096 bytes for eight guard pairs, and do not
mistake it for measured driver/module/library allocation highwater.
