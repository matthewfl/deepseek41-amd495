# Isolated kernel experiments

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
