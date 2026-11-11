# Exact shared lookup for native FP4 weight pairs

The decoder is exact and improves the complete native-heavy fixture modestly,
but **fails the predeclared materiality screen**. No production change or server
benchmark follows. The last qualified untraced four-stream baseline remains
**569.632 TPS**; this is not a new server result.

## Profile-derived mechanism

Native GU's retained ATT shows repeated level-table dependencies and12.87
other-VALU entries/WMMA before raw-prefetch integration; the current raw-prefetch
path preserves the reconstruction arithmetic. The earlier direct-exponent
construction removed floating operations but added enough integer work to fail
its compile gate. This control instead precomputes every E8M0 exponent and
signed FP4 code pair once:256×256×4=262,144bytes, plus512guard bytes.
Four packed lookup loads replace reconstruction of one eight-value packet.
Original payloads, BF16 weight values, FP8-restored BF16 activation/hidden edges,
WMMA arithmetic, routes and output semantics remain unchanged. There is no
per-expert expanded model or new quantization.

This differs from the closed8MiB IQ2 magnitude lookup: native FP4 has a smaller
finite input domain and a larger measured reconstruction instruction population.
It still adds dependent global accesses, so reduced source work is not assumed
to translate into a large gain. Native GU+down occupy about101s of the current
instrumented1043s trace; even a2x improvement there alone would not reach1000TPS.

## Compile and independent decode gates

A template-prefix build takes about4s per arm. All four baseline native kernel
instruction sequences match current c382 exactly after local-label normalization.
The candidate has no scratch/private storage and unchanged LDS. Logical VGPRs:

| Native role | Baseline | Candidate | Whole-function instruction entries, baseline→candidate |
| --- | ---: | ---: | ---: |
| GU BIG |190|191|6383→5366|
| GU SMALL |102|102|3400→3012|
| Down BIG |115|109|1906→1711|
| Down SMALL |85|77|1372→1188|

These static counts include masks/prologue/epilogue and are not dynamic cycle
estimates or occupancy measurements. The initial v1 preparation accidentally
instantiated SMALL WTM32; its baseline geometry check identified that mistake
before GPU execution. V2 corrects it to production WTM16. V3 adds only an
exhaustive decode probe, retaining the same consumers. None of these is a
geometry-tuning sweep or a production edit.

All65,536 table entries match independent CPU IEEE F32 multiplication and the
original unsigned BF16 rounding, including exceptional values and signed zero.
The GPU compares2,097,152 BF16 results against the unchanged canonical decoder,
exercising every code pair/exponent in each of four packet positions with mixed
other bytes. Every bit matches; output/table guards and table immutability pass.
Initialization costs0.03072ms in this probe, fenced before consumers. This is
startup cost, not charged once per layer or expert.

The private full-TU build takes47.64s. Relinking all234 unchanged current HIP
objects reproduces the production DSO byte for byte. Replacing only MMB adds
the initializer; all four native bodies match the qualified prefix candidate.
Of255 other existing functions,151 are raw-identical and104 differ only through
proven PC-relative data relocations: target offset, complete-object size and
full bytes match. All other instructions and operands must remain identical.
This is code-isolation proof, not owner/admission proof.

## Complete FFN results

Eight GDB processes execute two ABBA rounds, seven event repetitions per case.
Each process tests split, packed and captured replay paths across three rosters.
The heavy mode routes entirely to48authentic native experts, or eight in the hot
case; unused compact owners remain allocated. Inputs/routes are synthetic.
All288 cached native payload hashes are checked before and after the batch.

| Roster | Baseline packed ms | Lookup packed ms | Ratio | Round ratios |
| --- | ---: | ---: | ---: | --- |
| uniform | 30.44622 | 28.62269 | 1.06371x | 1.04263 / 1.08562 |
| common_hot_skew | 31.58819 | 28.82296 | 1.09594x | 1.06523 / 1.12761 |
| disjoint_stream96 | 32.49335 | 29.04429 | 1.11875x | 1.11207 / 1.12554 |

The primary uniform case has128 routes/expert. Full packed hidden BF16 and final
F32 output hashes match the baseline exactly across every process and roster.
Independent16 native-GU FP64 spots pass for each process. GPU source immutability,
split/packed/replay checks, expected runtime mappings and all frozen file pins
pass. All eight processes exit normally; the shared GPU lock is released.
Redundant generated output dumps are deleted after their full hashes/FP64
checks, while receipts remain. These short complete-graph controls do not claim
sustained clock normalization, confidence intervals or a current adaptive-roster
server speedup. Balanced mode remains unchanged.

The declared screen requires1.20x complete uniform FFN at q128 andq341, with both
ABBA rounds positive. q128 fails, so the larger q341 and mixed384-expert tests
are not run. Native-stage1.25x, admission, publication/capture lifetime, actual
model quality and server TPS remain unqualified. No gate is relaxed afterward.

## Decision and reproduction

Retain this as a correct modest research option; do not integrate or tune table
layouts/sizes in pursuit of the1000TPS target. The result confirms reconstruction
work is partly removable, but this mechanism does not provide the needed large
complete-path gain. No runtime option or default changes.

Maintained drivers are `bench/prepare_native_pair_lookup.py`,
`bench/analyze_native_pair_lookup_compile.py`, `bench/check_native_pair_lookup.cpp`,
`bench/run_native_pair_decode_probe.py`, `bench/prepare_native_pair_ffn.py`,
`bench/analyze_native_pair_ffn_compile.py` and `bench/run_native_pair_ffn.py`.
Preparation requires new output directories and never overwrites an artifact.
Use the shared GPU lock for numerical/timing execution. The full-FFN diagnostic
explicitly initializes its262,656-byte module-owned table before graph capture;
that private test owner is not production memory-admission implementation.
Raw artifacts: `~/.cache/ds41-runs/native-pair-lookup-v3/` and
`~/.cache/ds41-runs/native-pair-ffn-v1/`. Model bytes and binaries are not committed.
