# Original IQ2 codebook in per-CTA LDS: qualified negative control

Moving only the original grid/sign tables into per-CTA LDS produced no material
hidden-GU gain in the bounded matched fixture. Both q128 and q341 numerical runs
completed normally under one shared-flock scope (handle58091; inferiors554290
and554324). No serving code, precision, power mode or adaptive policy changed.

|Routes per expert|Baseline mean ms|LDS-table mean ms|Baseline/LDS|
|---|---:|---:|---:|
|128|2.824930|2.833190|0.9971x|
|341|7.623960|7.551600|1.0096x|

These are arithmetic means of two window means per arm in one ABBA sequence.
Each window lasts at least300ms and pays table initialization. Both candidate
windows lie between the earlier and later baseline measurements at each size;
substantial baseline drift and absent per-arm clocks preclude calling the1%
difference a robust gain. No further trace, tile/configuration sweep or serving
integration follows this result.

## Controlled source and actual compiled mechanism

The [private generator](../../../bench/prepare_compact_gu_lds_codebook.py) copies
canonical current W32 BM128/BN128/WTM32/WTN64/NT256 IQ2 GU with real production
compile flags. It changes only decoder grid/sign bases to shared arrays.
Original`iq2xxs_grid[256]`uint64 and`ksigns_iq2xs[128]`uint8 contain2176bytes
of unchanged bits. Every CTA cooperatively loads those original global arrays
and publishes them to LDS, then pays one additional initial barrier. Raw IQ2
packet/half-scale prefetch, F32 scale/sign arithmetic, BF16 rounding, ascending
K16 WMMA, stage barriers and output contract remain canonical. No expanded,
repacked or persistent model-weight owner is introduced.

Actual compile/link gate passed before GPU authorization:253logicalVGPR,
44SGPR, zero private/spills,57,472B LDS, wave32,256threads, WGP mode. Baseline
has253logicalVGPR and55,296B LDS. Two candidate CTA LDS allocations sum114,944B,
below128KiB as a necessary resource condition; this does not prove placement or
actual residency. Cooperative copy lowers to one global64-bit grid load/store
per thread and a byte sign load/store in the first128threads, followed by the
initial barrier. Decoder lookups lower to `ds_load_b64` and`ds_load_u8_d16`;
global grid/sign symbol references occur only in the prologue. The grid did
not degrade to eight LDS byte reads. Raw-weight and activation VMEM loads remain.
Static16WMMA encodings in the shared ascending-K16 loop are retained.

The LDS table accesses can conflict: each8-byte grid entry spans two dwords,
and four sign entries share a dword. Random grid/sign indexes do not imply
conflict-free banking or broadcast. No bank-service measurement or latency
promise is inferred. This is distinct from prior signed-grid/nibble/BF16-table
controls, which changed representation or replaced more decoder operations;
no prior retained original-grid/sign-to-LDS-only test was found in the source
and evidence search.

## Correctness, scope and frozen artifacts

The existing [wave64 fixture](../compact-gu-wave64/README.md) was reused with
only its candidate launch replaced by this W32 kernel; no wave64 object is
linked. Each run independently checks188,743,680 expanded BF16 words against
CPU canonical IQ2 decoding. All q128/q341 F32 outputs and BF16 hidden outputs
match both canonical GU and independently expanded-BF16 GEMM bitwise. Full
F32 comparisons cover9,437,184/25,141,248bytes; BF16 comparisons cover
4,718,592/12,570,624bytes.32 FP64 spot checks have NMSE3.13e-10/2.52e-10.
Outputs are finite/nonzero, and all weight, activation and routing-input bytes
remain unchanged before and after timing. Timed outputs use production BF16
hidden-only stores; table copy and the initial barrier are included.

This fixture uses eight synthetic random IQ2 experts,5120K/2304M and varying
BF16 activation rows, with exactly128 or341 routes per expert. It does not
represent a real full384-expert roster, native/compact mixture or complete FFN.
The original codebook was moved, but the raw-packet half-register packing wait
and most decode arithmetic remain. A negative whole-operation result does not
prove lookups free or every future architecture optimal.

[Compile gate](compile-gate.json), [exact plan](plan.json), [run status](run-result.json),
[analysis](analysis.json) and both normal-exit GDB logs preserve the result.
Immutable generated source, fixture, assembly, code object, executable and
copied DSOs remain under`~/.cache/ds41-runs/compact-gu-lds-codebook-v1` with
SHA256 hashes. No candidate source or binary was changed after timing began.
