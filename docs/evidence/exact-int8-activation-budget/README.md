# Integer MMQ transfer: exact activation budget

The cached Gufo DS4.1 source at754954760ad6d139c44329a145f188ec00cc60e3
uses its vendored MMQ IQ2 gate/up path for eligible prompt chunks. The launcher
explicitly identifies integer matrix cores as its distinction from the native
WMMA path. `ds4_mmq.hip.cpp` supplies `ds4_quantize_mmq_q8_1_hip(X_f32, ...)`
for the non-native-FP4 branch. Thus its activation path includes Q8_1
quantization; it does not preserve arbitrary existing compact BF16 values.
Source pins are adjacent. No external checkout was modified.

This CPU-only experiment asks a narrower exact question: how many signed INT8
digit planes would preserve the actual BF16 activations under a shared binary
unit per32 values? Each value is expressed as signed base128 digits, each in
[-127,127], with a power-of-two scale per plane. The shared unit uses the
smallest nonzero binary bit in the block. There is no rounding. This is one
explicit encoding, not a proof of minimality over all possible factorizations.

The input is the retained real layer8/position2048 snapshot:8192×5120 values
per input plane,1,310,720 blocks each. It is not a full-model census. The native
input already has its original FP8-restoration boundary, whereas the compact
input retains BF16 values. Before/after file hashes match; process-local weight
pointers are never dereferenced.

|Exact INT8 planes per block|Compact BF16 blocks|Native-restored blocks|
|---|---:|---:|
|1|0%|3.9383%|
|2|64.0720%|93.2688%|
|3|35.5759%|2.7929%|
|4 or more|0.3520%|0%|
|Mean planes|2.36282|1.98855|

The compact sample's rare widest block needs six planes in this encoding.
No finite compact block fits one plane. Independent scalar reconstructions of
4096 sampled values per input match exactly, including their signs. Additional
checks cover zero blocks, constant blocks, adjacent BF16 values and the range
from the smallest subnormal to largest finite value. Nonfinite inputs fail.

## Architectural consequence

An exact implementation cannot assign a single-Q8 GEMM's timing to these
unchanged inputs. This encoding needs multiple digit products and reconstruction
scales, or an independently efficient residual correction. Each K32 block has
its own binary unit, so it also cannot simply run one whole-K integer GEMM per
plane and apply one scalar afterward. Products must respect those scale
boundaries. The canonical IQ2-to-BF16 weight rounding remains an additional
obligation: moving the original IQ2 scale outside a dot is not automatically
equivalent to rounding each weight first.

These counts alone are not a hardware throughput prediction, a universal
integer lower bound or evidence that every exact integer engine loses. They
do reject treating Gufo's single-Q8 path as a free exact2x replacement. No
integer kernel, activation-policy change or GPU test is justified by that
assumption. A separate approximate Q8 experiment would answer a different
precision/quality question.

The same source's native-prefill headline is one2048-token pass at depth0,
with its decoder suffix replay; it is not a four-stream128K measurement.
Do not compare that headline directly with our569.632TPS full-context baseline.
The1000TPS objective remains active and unmet.

The preparation audit also confirmed that Engram projection alone occupies
only approximately2% of current traced wall, and output-A grouping has existing
qualified controls. Neither supplied a new large-gain implementation; no GPU
run or speculative cache/scheduler rewrite followed those source checks.

Reproduce the new census without GPU access:

```sh
OPENBLAS_NUM_THREADS=1 ~/llm-lab/envs/vllm/bin/python \
  bench/audit_exact_int8_activation_planes.py \
  ~/.cache/ds41-runs/actual-prefill-roster-v1/snapshot/layer8-position2048
```
