# Profile-selected wider Q_B tile: correct reuse, modest complete gain

**No integration.** A single existing upstream configuration reduces operand
loads per matrix instruction and improves raw useful dot throughput, but the
complete adapter is only1.0374x the same-run vendor path. It fails the1.20x gate.
The last qualified untraced server baseline remains569.632TPS.

## Mechanism chosen from the previous ATT

The unchanged original external kernel's qualified576-wave trace records
2.333LDS loads/WMMA. Its1×6 output fragments per wave have less register operand
reuse than the retained vendor's4×4 path. After the coalesced BF16 output control
made the open kernel approximately vendor-competitive, this one followup tests
an already-registered upstream configuration with **3×6 fragments per wave**.
It is selected from the pinned F32-accumulator config for M65536,N2048,K2048;
no automatic search, random parameter sweep or additional geometry follows.

The original nearest-K selector chose the8192-square/K1024 reference, not an
entry tuned for the actual M32768,N2048,K1280 geometry. The new choice is a
profile-supported different reuse schedule, not a claim that the upstream
selector or the prior complete-adapter negative was incorrect.

| Property | Prior tile | Selected reuse tile |
| --- | ---: | ---: |
| CTA M×N×K |128×96×64|192×192×64|
| Waves: M×N |8×1|4×2|
| Output fragments per wave |1×6|3×6|
| Threads |256|256|
| CTAs |5632|1881|
| Source matrix LDS loads / WMMA |2.333|1.000|
| Logical VGPR, BF16-output kernel |180|245|
| LDS bytes |32256|55296|
| Private/spills |0|0|

The compiled repeating body contains72LDS-load and72WMMA instructions in both
new output variants. This proves the intended static operand-reuse mechanism,
excluding C-epilogue reads, without claiming a measured global issue percentage.
Larger register/LDS allocation is a real cost, potentially reducing residency;
no achieved occupancy multiplier is inferred.

This configuration also changes copy width256→128bits and partial-M coverage.
The comparison is of a coupled upstream tile, **not an isolated LDS-only causal
experiment**. It retains original BF16 inputs/F32 accumulation and the previously
qualified coalesced F32/BF16 output helper.

## Bytes and useful work

Under a once-per-CTA valid-main-operand model, N weight tile rereads fall22→11
and M input tile rereads256→171. Main BF16 read payload falls3.187671GB→1.819279GB,
about42.93%. This omits instruction/lane duplication, metadata, cache lines,
output and all cache effects. It is **not observed DDR traffic or bandwidth**;
prior calibrated production DDR data cannot be substituted for this kernel.

Useful dots remain171.79869184GF. Issued padded geometry changes from
32768×2112 to32832×2112, or177.16740096→177.51343104GF. The rate numerator stays
useful work, not padded work. The new64-row M tail is explicitly covered by full
output and guard checks. Host metadata now records each geometry's actual
issued work rather than repeating the old tile's value.

## Same-process full-adapter comparison

| Arm | Raw kernel ms | Useful TF/s | Complete adapter ms |
| --- | ---: | ---: | ---: |
| rocBLAS |6.96519|24.665|8.96900|
| Fixed Lt1078 |7.18653|23.906|9.03044|
| Original external F32 output |8.27274|20.767|11.79687|
| Reuse tile, coalesced F32 output |6.65548|25.813|10.22049|
| Reuse tile, coalesced BF16 output |6.31208|27.217|8.64533|

The BF16-output raw kernel includes canonical result rounding; F32-output raw
kernels do not include their separate conversion. Complete costs include original
MXFP8→BF16 weight decode, F32→BF16 activation conversion and final BF16→F32 graph
promotion. The typed BF16 kernel alone omits the now-internal result conversion.
The F32 temporary remains allocated identically in all arms for residency;
the typed BF16 kernel never receives/accesses it. This is not production owner
or memory-admission qualification.

Against the original slower external adapter, the complete ratio is1.3645x.
Against the faster vendor path it is only**1.0374x**; six paired window ratios
are1.0351/1.0393/1.0386/1.0388/1.0360/1.0362. Direction is consistent, but the
size fails the predeclared1.20x requirement. No gain relative to the prior tile
is causally assigned from noninterleaved runs; the primary decision uses current
same-process vendor controls.

## Qualification and efficiency

Both new arms match the original external adapter's entire67,108,864-word
promoted-BF16 output **bit for bit**, before and after timing. Original full
finite/NMSE,64independent FP64 spots, F32/BF16 guards and original/converted input
immutability checks pass. Full error against rocBLAS remains5.18518e-10NMSE;
FP64 including BF16 rounding is2.92703e-6, below the unchanged1e-5 threshold.
No activation precision, six-expert routing or adaptive policy changes.

Device compile takes2.1seconds and host/control builds about5seconds. One host
preparation path had a NameError before compilation/GPU use; v2 built but did
not run while issued-work/scope metadata was corrected. Only v3 performs GPU
execution; prior artifacts remain distinct. No failed GPU run was retried.
The maintained builder now accepts the candidate's declared include directory
and LDS size and pins every compiled header.

One bounded GDB run uses the shared GPU lock and coherent7.14 math/HIP/HSA.
The serving service stays inactive. It has30seconds of five-arm warmup, three
raw and six complete rotating windows per arm, targeting600ms by repeat estimates;
actual totals are retained rather than asserting a false minimum. GDB exits
normally, runtime/binary identities remain unchanged, and read-only firmware
telemetry shows the maintained approximately54W mode. No active-cycle clock
normalization, full-model quality or server throughput claim follows.

## Decision

Retain the code and evidence as a correct profile-driven reuse control, but do
not integrate it or launch another tile sweep. The larger arithmetic reuse is
real; its register/LDS cost and complete conversion/transport path still matter.
The data does not establish a large improvement over the current engine, a hard
hardware ceiling, or a demonstrated route to1000TPS.

Reproduce device preparation with `bench/prepare_external_qb_reuse_tile.py`
and offline analysis with `bench/analyze_external_qb_tile_reuse.py`.
`bench/prepare_external_qb_output_host.py` prepares the unchanged full oracle/
complete-cost suite, and `bench/analyze_external_qb_outputs.py` analyzes its
saved run. Raw directories are `~/.cache/ds41-runs/external-qb-reuse-tile-v1/`
and `~/.cache/ds41-runs/external-qb-reuse-host-v3/`. No model/binary payloads are
committed. Upstream code remains MIT-pinned toea3aa74fc984b9d1ef7c48b86cdcc45c93b732b2.
