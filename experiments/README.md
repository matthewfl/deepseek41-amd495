# Isolated kernel experiments

`fp8_vector_projection.hip` includes the runtime source of the adjacent-byte FP8
projection. Build the opt-in runtime library with
`cmake --build build --target fp8-vector -j32`, then run
`experiments/check_fp8_vector.py --library build/libds41_fp8_vector.so` under the
shared GPU lock and a 600-second timeout using `scripts/native-python.sh`.
The probe sweeps four register tiles, requires bitwise output equality, and reports
preallocated GPU-event projection times without quantization or model IO.
`check_fp8_vector_target.py --runtime-dispatch` exercises the actual profile in a
matched two-prompt warm target replay and requires nonzero dense dispatch counts.
Small-matrix regressions are retained in the records and excluded by runtime guards.

These are not serving backends. Do not rebuild a shared library while a probe
process has loaded it. The production native FFI library is unchanged.

`fp4_wmma.hip` tries rocWMMA BF16 matrix primitives on raw packed E2M1 weights
and raw E4M3 activation codes. It applies the original per-32-value scales and
ordered group FMA afterward. Weights are unpacked into a small LDS tile rather
than persistently expanded. WMMA changes within-group accumulation association,
so matching formats alone does not establish numerical equivalence.

Build against the existing local rocWMMA checkout (revision
`48b7db12a9ade97f0b7ab2ff9321ba0cbb4e5b77`):

```bash
/opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 -shared -fPIC \
  -I src/hip \
  -I /home/llm-server/llm-lab/src/ds41-review/rocWMMA/library/include \
  experiments/fp4_wmma.hip -o build/libds41_fp4_wmma_probe.so
```

Run the synthetic component check without loading a model:

```bash
flock /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh experiments/check_fp4_wmma.py
```

The check first requires an exact all-ones result, then reports mismatched
values, NMSE and GPU-event times for actual expert projection dimensions.
Quantization is excluded from both timings. No source weight formats, activation
formats or runtime dispatch are changed. Compilation and component checks completed; mixed results are summarized below
and recorded in `records/fp4-wmma-component.json`.

The initial probe completed but regressed single-row expert projections.
Packed-word loads plus integer FP4-to-BF16 decoding improve it substantially;
select that entry point with `--packed`. A third entry point (`--repacked`)
uses unchanged nibble codes rearranged into contiguous N16/G32/half tiles. Its
packing cost is reported separately and excluded from steady-state projection
timing; the source and repacked buffers coexist in this diagnostic, which is
not a production memory-accounting strategy.

Build the current variants to a separate filename and select the entry point:

```bash
/opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 -shared -fPIC \
  -I src/hip \
  -I /home/llm-server/llm-lab/src/ds41-review/rocWMMA/library/include \
  experiments/fp4_wmma.hip -o build/libds41_fp4_wmma_repacked_probe.so
flock /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh experiments/check_fp4_wmma.py \
  --library build/libds41_fp4_wmma_repacked_probe.so --repacked
```

All variants pass the exact all-ones and finite/NMSE checks; the large gate/up
cases can differ in one BF16 output. Packed loads improve single-row down
projection about 1.47x, but single-row gate/up still regresses. Repacking does
not repair that result. These probes do not justify a serving dispatch change.

## Exact finite FP8/FP4 integer decomposition

`check_fp4_integer_group.py` checks the arithmetic on CPU, including signed zero.
Represent E4M3 as integer/512 and E2M1 as integer/2. Four products fit exactly
within FP32's integer precision (maximum integer sum 11,010,048 < 2^24).
Combine the strided four entries matching the first two native reduction levels,
then preserve the remaining FP32 tree and ascending scaled group FMAs. Three
signed seven-bit activation limbs permit signed int8 dot4 instructions without
changing activation precision. This differs from the existing Q8 activation path.

`fp4_integer_exact.hip` implements the finite-input experiment in a separate
library. It has no serving dispatch and is not qualified for nonfinite inputs.
The CPU check is arithmetic evidence, not a substitute for GPU qualification.

```bash
.venv-reference/bin/python experiments/check_fp4_integer_group.py
/opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 -shared -fPIC \
  -I src/hip experiments/fp4_integer_exact.hip \
  -o build/libds41_fp4_integer_probe.so
flock /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh experiments/check_fp4_integer_exact.py
```

All six synthetic GPU cases match native BF16 outputs bitwise, including a raw
finite-code case with signed zeros/subnormals and an unaligned output count.
At actual expert dimensions, single-row gate/up and down are approximately
1.36x/1.81x faster than the ordinary native call including preparation. Existing
preallocated subgroup/dot2 alternatives are also reported; the candidate beats
both at these dimensions. Small-case timing is launch/host sensitive, and the
alternative native timing differs from the allocating native call. These are
component measurements, not model TPS or broad quality qualification.

`check_sdot4.hip` separately checks 65,536 packed signed-byte dots. gfx1151
requires `__builtin_amdgcn_sudot4` with signed operands, as used by the existing
runtime Q8 path; `__builtin_amdgcn_sdot4` requires an unavailable target feature.
Records: `fp4-integer-group-proof.json`, `sdot4-component.json`, and
`fp4-integer-component.json`, with adjacent build/error logs.

`check_fp4_integer_ffn.py` loads one actual layer-36 expert plus saved routed
inputs from `cache/gate36-replay-case.pt`, not a complete model. Captured inputs
(repeated where needed) and random inputs pass bitwise at 1/3/9/32 rows. Complete
FFN wall-time speedups are 1.60x/1.86x/1.86x/1.92x on captured inputs; this includes
quantization, preparation, allocations, SwiGLU and routing. Evidence is
`records/fp4-integer-ffn.json`. This is one expert, not broad model quality.

`check_fp4_integer_target.py` uses a test-local FP4 adapter for a short native
model A/B/B/A replay with stable routing. It compares complete logits and reports
expert loads separately from warm timings. Run either with the native Python
wrapper under the shared GPU lock and `timeout 600`. Neither changes production
runtime options or the loaded native FFI library.

The short model replay passes all six logits exactly in A/B/B/A. Both candidates
and the final reference have zero expert loads; the cold first reference is not
used for the comparison. Decode is 1.86–1.87 versus 1.62 TPS; ten-token prefill
3.46–3.49 versus 2.77 TPS. This validates this short target replay only, and the
absolute throughput remains poor. Evidence: `records/fp4-integer-target.jsonl`.

## Known-route expert lookahead

`check_expert_lookahead.py` compares serial demand loading with a two-expert
lookahead window using eight actual source experts and single-row complete
FFNs. Every run starts with fresh logical CPU/GPU caches; two untimed warmups
precede A/B/B/A measurements, with the OS page cache left intact. Outputs must
match exactly, eight loads must occur and pending slots stay within the window.
The first run measures about 2.19x wall-time speedup, with zero physical storage
reads in the measured runs. This demonstrates CPU-cache/read/copy/compute
overlap on warm pages, not cold NVMe bandwidth or model throughput. Run under
the shared GPU lock with the native Python wrapper and `timeout 600`.
Evidence: `records/expert-lookahead-component.json`.

## Source expert upload synchronization

`check_expert_upload.py` compares six blocking pageable CPU-to-GPU copies with
six nonblocking copies and one completion wait. Random buffers match the main
expert's source part shapes; all CPU owners are retained through completion.
Two warmups precede A/B/B/A wall timings, including allocations, with byte-exact
checks. Run with the native Python wrapper, GPU lock and `timeout 600`.
The initial probe passes byte checks but shows no useful gain: blocking copies
take about 0.415/0.421 ms per expert, nonblocking about 0.412/0.432 ms (0.990x
aggregate speedup). No runtime copy change is justified by this result. This
does not test checkpoint IO or external/native owner lifetime management.
Evidence: `records/expert-upload-component.json`.

## Parallel K32 integer groups

`fp4_integer_grouped.hip` reuses the source integer preparation and exposes
two-group (`ds41_fp4_integer_project2`), four-group (default symbol), and serial
entry points in one standalone library. Build with the strict flags used by
`integer-fp4`, outputting `build/libds41_integer_parallel_probe.so`.
Run `check_fp4_integer_exact.py --library PATH --serial-comparison`, optionally
adding `--project-symbol ds41_fp4_integer_project2`. This runs paired A/B/B/A
timings and checks each output against native BF16 bits. Both variants pass
correctness but regress down projection, so neither is integrated. Records:
`integer-parallel2-component.json` and `integer-parallel4-component.json`.

## Existing low-tier codec comparison

`check_low_tier_codecs.py` calls existing ggml IQ1/IQ2 CPU quantizers through
ctypes and compares them with the current ROCmFP2S codec. It reads only eight
rows from each of nine actual source FP4 matrices (three experts/layers), uses
uniform feature importance and measures weight reconstruction NMSE. It reuses
the installed ggml-base CPU library; its binary hash is recorded. No code from
that library is copied or modified, and no GPU/model is loaded.

Run with `PYTHONPATH=python timeout 600 .venv-reference/bin/python
experiments/check_low_tier_codecs.py`. The expanded screen is saved in
`records/low-tier-codec-expanded-screen.json`. It is not a full-expert quality
screen, calibrated-input study, GPU backend or serving approval. IQ1 is an
existing codebook quantization family, not an official/native FP1 format.

`check_low_tier_ffn.py` extends this to complete actual layer-36 expert 76.
It uses four captured rows for feature importance and five other rows for the
screen, retaining the native FP8 activation quantizer and BF16 output boundaries.
Decoded F32 projections are an offline oracle, not an IQ GPU serving backend.
The decoded-native control must first agree closely with the native FFN (the
current case is exact). Existing IQ encoders run with up to 32 CPU workers.
Run with the native Python wrapper and shared GPU lock under `timeout 600`.
`records/low-tier-ffn-ablation.jsonl` contains six codec/fitting combinations and
single/two-projection ablations. Single-request coverage is insufficient for
quality approval, and there are no inference TPS claims.

## HC projection arithmetic and latency

`check_hc_only_target.py` tests isolated main-block HC variants with stable
routing and the combined native kernel profile. Its `--variant ordered` selects
the ordered HIP projection and preserves original normalization/Sinkhorn.
Later runs stop at reference EOS. Full compiled HC changes distributions; the
ordered variant matches logits exactly on two short prompts and improves warm
decode to roughly 2.22–2.23 TPS. Neither is a production runtime integration.

`check_hc_numeric_parts.py` isolates projection and strict compiled Sinkhorn
using saved real layer-36 inputs, with no model load. The standalone
`hc_ordered_projection.hip` exposes scalar and vector load widths 4/16/64, all
retaining ascending FP32 FMAs. Build a separate library with strict HIP FP flags
and gfx1151; `check_hc_ordered_projection.py --library PATH --symbol SYMBOL`
compares against source F.linear. Width 64 uses symbol
`ds41_hc_ordered_projection64`. Saved-input and short model qualification do not
prove every shape, GPU library version or downstream serving mode.
