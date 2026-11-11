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
