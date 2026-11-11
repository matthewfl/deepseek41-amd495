# Fixed-capacity versus ideal trimmed Q2 launch grid

The retained warm ATT contains many sentinel-return waves. This bounded control
tests whether that launch-capacity overhead supports a persistent scheduler
rewrite, rather than inferring its cost from sampled wave populations.

**It does not pass the materiality gate.** The same production c382 Q2 BIG kernel
executes identical useful descriptors, operands and scatter writes in both arms.
Baseline launches Y769; the ideal-trim arm launches Y10 for eight useful Q128
descriptors, or Y26 for 24 useful Q341 descriptors. Two sentinel descriptors
remain in the tight grid. Both use X40,256 threads, the same LDS/register code
and the same descriptor allocation. This avoids confounding a source rewrite,
resource change, geometry change or altered useful matrix work.

| Queries per expert | Full Y769, mean ms | Tight Y10/26, mean ms | Ratio | Two ABBA round ratios |
| --- | ---: | ---: | ---: | --- |
| 128 | 1.56718 | 1.52670 | 1.02652x | 1.02630 / 1.02674 |
| 341 | 3.94813 | 3.87966 | 1.01765x | 0.99167 / 1.04385 |

These are means of four sustained event-window means per arm, following three
seconds of warmup per arm. The frozen gate requires at least1.20x at both sizes
and positive direction in both rounds. Neither size passes. The larger case
has one regressing round; no confidence interval or exact active-clock control
is claimed. There is no full-server speedup result.

## Qualification and scope

All four numerical/timing GDB processes exit normally, under the shared GPU
lock with the user service inactive. Both sizes pass poisoned full F32 equality,
independent canonical BF16-decoded CPU GEMM and FP64 spots, output/source guards,
source/pointer/descriptor immutability before and after timing. Binary/module/
runtime hashes remain unchanged. Actual GDB mappings contain the pinned HIP,
HSA and base DSO paths. No device kernel is compiled; the two loaded module
files are byte-identical c382 binaries. No model is loaded.

Compact weights, BF16 activations and routes are synthetic. The sparse eight-
expert roster is deliberately favorable to an empty-grid hypothesis, not a
full-server roster. The tight arm gets its count for free from the host fixture;
a real captured graph would need a safe GPU-side scheduler or another means of
avoiding empty blocks without adding a host readback. Such costs are excluded
here because this is an idealized opportunity screen, not an implementation.
Its ratio is not a universal upper bound on every persistent architecture.

## Decision

Do not build a persistent descriptor queue solely to eliminate these sentinel
blocks. Their visually large trace population does not translate into a large
complete-kernel cost in this matched control. A future persistent engine would
need a different evidenced benefit, such as substantial reusable operand work,
not these counts alone. Keep the current scheduling and production libraries.
The last qualified untraced four-stream result remains569.632TPS.

Reproduce preparation with `bench/prepare_q2_grid_trim_control.py --output NEW`,
then run the generated `run.py` during an exclusive GPU interval. Preparation
uses the retained qualified Q2 fixture and preserves its full independent
oracles. Raw artifact: `~/.cache/ds41-runs/q2-grid-trim-control-v1/`.
